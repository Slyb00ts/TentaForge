// =============================================================================
// File: models.rs
// Description: The state behind groups 4, 13, 15 and 16: source parent registrations, model loads and their
//              sealed models, workspaces with their seats, executables and their bindings. The ABI words of
//              `model_tables.rs` call these; the load logic is `model_load.rs`, the seats and steps are
//              `seats.rs` and `serving.rs`, and the engine is `crate::engine`.
// Example: models().begin_model_load(&device, &context, manifest, hash, &snapshot, &policy)?
// =============================================================================

//! One process-global behind a mutex ([`models`]), like the executor's. A handle is `(raw, generation)` where the
//! generation is the live one of the backend the device was opened under; a handle of another generation is
//! stale. Every record remembers the security envelope and device incarnation it was opened under and a call that
//! names another is refused.
//!
//! **Lock order.** Each sealed model's [`ServedModel`] sits behind a lock of its own ([`ServedCell`]), so models on
//! different cards step at the same time. The map lock ([`models`]) is taken first and held only to find a record,
//! check the call against it and clone the model's cell; it is dropped before the model's lock is taken
//! ([`on_model`], [`on_served`]), so a step, a park or any other model word never holds the map lock while the card
//! works. Never the reverse: no code takes the map lock while it holds a model's lock, and no call holds two models'
//! locks (`attach_drafter` touches the target's cell only; the drafter is a host image in the map, taken out
//! under the map lock and put back only if the attach is refused). The executor's lock (`executor::backend()`) is
//! never held together with either: each word takes and drops it before or after the model's work. Released models
//! are retired under their own lock after the map has forgotten them ([`ServedCell::retire`]), so a word that cloned
//! the cell before the release is refused as an unknown model instead of stepping freed state, and the engine is
//! freed before `release_model` answers.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use crate::driver::{Card, DeviceBuffer};
use crate::engine::EngineLimits;
use crate::plugin::error::{NvidiaHandleKind, NvidiaRefusal, NvidiaResult, load_peak};
use crate::plugin::executor::ModelDevice;
use crate::plugin::model_load::{
    CONSTANTS_SPAN_ORDINAL, DraftShape, NvidiaArena, NvidiaModelLoad, SpanBytes,
    admit_drafter_manifest, admit_manifest, capability_row, span_of,
};
use crate::plugin::placement;
use crate::plugin::serving::{ExecutableBindings, ServedModel, StepEngine};
use crate::plugin::span::NvidiaResidentEngine;
use tenta_device::plugin::api::BindInfoRepr;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ContentHashRepr, ExecutableHandle, ExecutionBufferRepr, ModelHandle, ModelLoadContextRepr,
    ModelLoadHandle, ModelLoadWorkspacePairRepr, ModelSnapshotRepr, ProfileRefRepr,
    SeatContextRepr, SecurityEnvelope, SourceOperationContext, SourceParentEndpoint,
    WorkspaceCapacityRepr, WorkspaceHandle, WorkspacePolicyRepr,
};
use tenta_pool_runtime::tickets::{TicketAnswer, TicketKey};

/// The model arena: in device memory, or in host memory when the card cannot hold it beside the engine's own copy
/// of the weights (a 27B on a 24 GiB card, a tensor group's loading card); or, for a load that places its weights in
/// the engine's buffers as they arrive, its constants span alone.
pub(crate) enum DeviceArena {
    Card(DeviceBuffer),
    Host(Vec<u8>),
    Constants(SpanBytes),
}

impl NvidiaArena for DeviceArena {
    fn arena_len(&self) -> u64 {
        match self {
            Self::Card(buffer) => buffer.len() as u64,
            Self::Host(bytes) => bytes.arena_len(),
            Self::Constants(span) => span.arena_len(),
        }
    }

    fn write_at(&mut self, offset: u64, bytes: &[u8]) -> NvidiaResult<()> {
        let buffer = match self {
            Self::Card(buffer) => buffer,
            Self::Host(host) => return host.write_at(offset, bytes),
            Self::Constants(span) => return span.write_at(offset, bytes),
        };
        let offset = usize::try_from(offset).map_err(|_| NvidiaRefusal::TooLarge)?;
        buffer.view(offset, bytes.len())?.write(bytes)?;
        Ok(())
    }

    fn read_at(&self, offset: u64, destination: &mut [u8]) -> NvidiaResult<()> {
        let buffer = match self {
            Self::Card(buffer) => buffer,
            Self::Host(host) => return host.read_at(offset, destination),
            Self::Constants(span) => return span.read_at(offset, destination),
        };
        let offset = usize::try_from(offset).map_err(|_| NvidiaRefusal::TooLarge)?;
        buffer.view(offset, destination.len())?.read(destination)?;
        Ok(())
    }
}

struct SourceRegistration {
    installation: SourceOperationContext,
    admitted: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LoadState {
    Loading,
    Poisoned,
    Aborted,
    Sealed { model: u64, released: bool },
}

struct LoadRecord {
    dev: ModelDevice,
    session: Option<NvidiaModelLoad<DeviceArena>>,
    state: LoadState,
    workspace: u64,
    card: Arc<Card>,
    security: SecurityEnvelope,
    incarnation: u64,
    source: SourceOperationContext,
    /// The cards of a tensor group (`span_tensor`, group 25), rank zero this load's; `None` for one card.
    tensor: Option<Vec<Arc<Card>>>,
    /// **The stages of a span by layers** (`span_model`, group 23): each stage's card and the layer its range ends at,
    /// stage zero this load's card; `None` for one card or a tensor group.
    span: Option<Vec<(Arc<Card>, u32)>>,
    /// **The residency rule's model of a dense group's manifest**, read at `span_tensor` (the sealed model keeps no
    /// manifest); `None` for one card or the hybrid engine.
    dense_model: Option<tenta_tensor_parallel::residency::ShardModel>,
    /// Whether a chunk has been written (a span is declared before the first).
    chunked: bool,
    /// How the plan set on this load stores the recurrent state (`f32` unless the plan lowered it).
    state_store: crate::emitter::kernels::recurrence::StateFormat,
    /// Which prompt attention the plan wants (the half-probability one is the default).
    prompt_attention: crate::plugin::precision::PromptAttention,
    /// Whether the plan set the E4M3 key/value cache (`kv-cache-key` and `kv-cache-value` in E4M3).
    kv_e4m3: bool,
    /// The scope of the load-time `Q8_0` copy the plan's honoured `weight-copy` names (role 26), zero for none.
    weight_copy: u64,
    /// Whether the plan named the one-budget accounting (`pool-accounting`, ABI 50): the workspace's pool kind must be
    /// `POOL_ONE_BUDGET` and the other way round, checked at the seal.
    one_budget: bool,
    /// The host KV store's bytes the plan granted (`kv-host-store`, ABI 50), `None` when it named none.
    kv_host_store: Option<u64>,
    /// The key/value disk tier the plan asked below the host store (`kv-disk-store`, ABI 66 role 21): `(bytes, sealed)`,
    /// `None` when it named none.
    kv_disk_store: Option<(u64, bool)>,
    /// The directory the load makes its own unnamed disk files in (group 46 `set_disk_directory`, before its first
    /// write and once), `None` until set.
    disk_directory: Option<std::path::PathBuf>,
    /// The move pool's bytes the plan named (`move-pool`), `None` when it named none.
    move_pool: Option<u64>,
    /// The cap on the model's own account of the device's budget (`pool-accounting`'s `parameters[1]`, ABI 52), `None` for
    /// none.
    account_cap: Option<u64>,
    /// The verify lanes the plan named (`verify-lanes`), `None` when it named none.
    verify_lanes: Option<u64>,
    /// The widest prompt word the plan offers a seat (`prompt-pass` `parameters[2]`), `None` when it named none.
    offered_word: Option<u64>,
    /// The width the plan asked the attention's products to accumulate in and whether it required it, `None` when it named
    /// none.
    attention_accumulate: Option<(
        crate::emitter::kernels::paged_flash::AttentionAccumulate,
        bool,
    )>,
    /// The wire the plan asked a tensor group's exchange for, and whether it required it.
    exchange_wire: Option<(crate::tp::ExchangeWire, bool)>,
    /// What the plan can choose for the load's activations (the manifest's tensor encodings).
    activations: crate::plugin::precision::ActivationChoice,
    /// The format an encoder computes its products in (the plan's, else the native choice); `None` for every other model.
    activation: Option<crate::encoder::Activation>,
    /// Whether one-card Gemma 4 NVFP4 runs the BF16 intermediate activation road (default true on `Gemma4Nvfp4`).
    bf16_activations: bool,
    /// Whether the plan explicitly required `BF16` prompt activations (refused on a tensor group).
    bf16_activations_required: bool,
    /// Whether the load places its weights in the engine's buffers as they arrive (its arena its constants alone): every
    /// one-card engine but Gemma 4's program; a tensor group declared on the load reads them whole from an arena.
    streams: bool,
    /// The engine cut at the load's first weights write, and the placing of its writes; `None` before it.
    streamed: Option<Streamed>,
    /// NemoChonk Nano's load, whose upload takes every chunk past the metadata; `None` for every other model.
    nano: Option<crate::plugin::nano::CudaNanoLoad>,
}

impl LoadRecord {
    /// One chunk past the metadata of NemoChonk Nano's load.
    fn put_nano(
        &mut self,
        workspace: &WorkspaceRecord,
        (component, offset, bytes, hash): (u32, u64, &[u8], ContentHashRepr),
    ) -> NvidiaResult<()> {
        let hash = hash
            .to_hash()
            .map_err(|_| NvidiaRefusal::ArtifactHashMismatch)?;
        let (Some(session), Some(nano)) = (self.session.as_ref(), self.nano.as_mut()) else {
            return Err(NvidiaRefusal::ModelLoadPoisoned);
        };
        nano.put(
            session,
            &self.card,
            &workspace.limits,
            (component, offset, bytes, &hash),
        )
    }
}

/// **A load's engine cut at its first weights write**, its writes placed into it as they arrive.
struct Streamed {
    cut: crate::weight_fill::EngineCut<NvidiaResidentEngine>,
    placing: crate::plugin::placing::Placing,
    /// The tensor each run of the placing fills, by the run's index; `None` for a record the engine reads nothing of.
    names: Vec<Option<String>>,
}

struct WorkspaceRecord {
    dev: ModelDevice,
    policy: WorkspacePolicyRepr,
    limits: EngineLimits,
    served_window: u64,
    model: Option<u64>,
    /// The lanes a seat's pool is laid out by (Gemma 4's, [`crate::plugin::placement::layered_kv_lanes`]), zero for a
    /// pool of one region a seat: the seal cuts an E4M3 pool over the same regions the workspace was planned by.
    lanes: u64,
}

struct ModelRecord {
    dev: ModelDevice,
    shape: crate::engine::EngineShape,
    limits: EngineLimits,
    weights: u64,
    served: SharedServed,
    workspace: u64,
    security: SecurityEnvelope,
    state: crate::emitter::kernels::recurrence::StateFormat,
    /// Whether the engine runs the half-precision prompt attention.
    half_prompt: bool,
    /// Whether the engine's pool holds E4M3 rows.
    kv_e4m3: bool,
    /// The scopes of the load-time `Q8_0` copy the load made (role 26; what was copied, not what was asked), zero for
    /// none: echoed in the effective plan.
    weight_copy: u64,
    /// Whether the model's pool is the one byte budget (ABI 50): the effective plan names `pool-accounting` then.
    one_budget: bool,
    /// The host KV store's bytes the pool took of the plan's grant (ABI 50; [`crate::plugin::span::served_for_seal`]),
    /// `None` for a model that streams nothing or took none: the effective plan names `kv-host-store` only then.
    kv_host_store: Option<u64>,
    /// The key/value disk tier the pool opened below its store, `(bytes, sealed)` (ABI 66 role 21), `None` for none:
    /// the effective plan names `kv-disk-store` only then.
    kv_disk_store: Option<(u64, bool)>,
    /// **Whether the effective plan names `verify-lanes`**: where the engine holds verify lanes
    /// (`ServedModel::holds_verify_lanes`: an engine with recurrent state), or where the plan wrote none (`verify-lanes 0`,
    /// the operator's word, answered as written). A model whose seats rewind verifies any number of runs at once, as AMD's
    /// dense engine does, so the host limits none of its rounds to the lanes.
    names_verify_lanes: bool,
    /// The move pool's bytes the plan named, echoed in the effective plan's `move-pool`.
    move_pool: Option<u64>,
    /// The cap on the model's own account of the device's budget (ABI 52), echoed in the effective plan's
    /// `pool-accounting`.
    account_cap: Option<u64>,
    /// What the exchange of the engine's tensor group carries; `None` on one card.
    exchange_wire: Option<crate::tp::ExchangeWire>,
    /// Whether the model is a vision tower (ABI 38: what `attach_tower` lends rows from).
    tower: bool,
    /// The format an encoder computes its products in; `None` for every other model.
    activation: Option<crate::encoder::Activation>,
    /// What the load's plan could choose for its activations: Muse Glimmer's per-token INT8 road is echoed from it.
    activations: crate::plugin::precision::ActivationChoice,
    /// Whether this sealed Gemma 4 NVFP4 engine runs the BF16 intermediate activation road (echoed in `prompt-activation`).
    bf16_activations: bool,
    /// The width the engine's split attention accumulates in and the blocks its split rule fills; `None` for an engine
    /// without split attention.
    accumulate: Option<(
        crate::emitter::kernels::paged_flash::AttentionAccumulate,
        u32,
    )>,
    /// What the effective plan's `prompt-pass` answers: the prefill chunk the workspace was cut for and the grid a reused
    /// prefix may end on (ADR-0052 amendment), the engine's [`StepEngine::prompt_cut_grid`], zero (none) for every model but
    /// Gemma 4's program.
    prompt_pass: crate::plugin::precision::PromptPassAnswer,
    /// What NemoChonk Nano holds from its seal on; `None` for every other model.
    nano: Option<crate::plugin::nano::NanoHolding>,
}

/// A sealed drafter: its shape and its whole image, read out of the arena (which is given back) into host
/// memory until a target attaches it.
struct DrafterRecord {
    dev: ModelDevice,
    security: SecurityEnvelope,
    workspace: u64,
    shape: DraftShape,
    /// **The sealed image, held until its first attach**: the attach writes it to the card (on a tensor group
    /// every rank's share is cut from it there) and the host copy is then given back, so the drafter's bytes are held
    /// once, by the card. `None` once given back: a second attach is refused
    /// ([`NvidiaRefusal::DrafterImageGivenBack`]); a refused attach puts it back.
    image: Option<Vec<u8>>,
}

/// A sealed Piper voice (ABI 35 group 34): no seat, no pool; the engine behind its own lock, and what `get_voice` answers.
struct VoiceRecord {
    dev: ModelDevice,
    security: SecurityEnvelope,
    voice: std::sync::Arc<Mutex<crate::piper::NvidiaVoice>>,
    facts: crate::piper::NvidiaVoiceFacts,
}

/// The voice engine a group 34 word runs, and its facts.
pub(crate) type VoiceCell = (
    std::sync::Arc<Mutex<crate::piper::NvidiaVoice>>,
    crate::piper::NvidiaVoiceFacts,
);

struct ExecutableRecord {
    dev: ModelDevice,
    security: Option<SecurityEnvelope>,
    buffers: Vec<ExecutionBufferRepr>,
}

/// Everything the model groups remember.
#[derive(Default)]
pub(crate) struct Models {
    next_raw: u64,
    sources: BTreeMap<u64, SourceRegistration>,
    loads: BTreeMap<u64, LoadRecord>,
    workspaces: BTreeMap<u64, WorkspaceRecord>,
    models: BTreeMap<u64, ModelRecord>,
    /// Sealed drafters by raw model handle, and which drafter each target model has lent (target -> drafter).
    drafters: BTreeMap<u64, DrafterRecord>,
    drafter_links: BTreeMap<u64, u64>,
    /// Sealed voices by raw model handle (ABI 35 group 34).
    voices: BTreeMap<u64, VoiceRecord>,
    /// The rows each text model's seats have consumed of their tower seats, shared with the tower (ABI 38).
    consumed_views: BTreeMap<u64, std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>>>,
    /// Which tower each text model has been paired with (text -> tower), ABI 38.
    tower_links: BTreeMap<u64, u64>,
    executables: BTreeMap<u64, ExecutableRecord>,
    bindings: ExecutableBindings,
    /// Every live ticket of ABI 36 group 35 (ADR-0064) and ABI 44 group 41, by executable and number: the shared book
    /// (ADR-0069 step 5).
    tickets: crate::plugin::async_step::NvidiaTicketBook,
}

/// **Where a live ticket's answer is, read under the map's lock** so the word can take the model's lock without it: a
/// ticket on a model carries the model's cell, `None` once the model was released.
pub(crate) enum LiveTicket {
    /// A decode step: on the model's cell, in its one flight.
    OnModel(Option<SharedServed>),
    /// A chained greedy round (ABI 44 group 41): on the model's cell, in its chained rounds.
    Chained(Option<SharedServed>),
    /// An encode, run at enqueue: the cross positions it wrote.
    Staged(u64),
    /// A word that failed after it was accepted: the status its poll answers.
    Failed(tenta_device::plugin::status::Status),
}

/// **The window a workspace serves**: the one it was cut for, held to the longest input its sealed model encodes where
/// it encodes (`encodes` zero: no encoder, nothing narrowed).
pub(crate) fn served_window_of(window: u64, encodes: usize) -> u64 {
    match u64::try_from(encodes) {
        Ok(0) | Err(_) => window,
        Ok(encodes) => window.min(encodes),
    }
}

/// One served model behind its own lock; `None` once the model is released.
pub(crate) struct ServedCell<E: crate::plugin::serving::StepEngine>(
    Arc<Mutex<Option<ServedModel<E>>>>,
);

/// The cell of a model this plugin serves.
pub(crate) type SharedServed = ServedCell<NvidiaResidentEngine>;

impl<E: crate::plugin::serving::StepEngine> Clone for ServedCell<E> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<E: crate::plugin::serving::StepEngine> ServedCell<E> {
    pub(crate) fn new(served: ServedModel<E>) -> Self {
        Self(Arc::new(Mutex::new(Some(served))))
    }

    /// `body` on the model under its own lock; a released model is an unknown handle. **A step the model holds in
    /// flight (ABI 36 group 35) is completed first**: the word may use the engine whose scratch the pass reads and
    /// writes, and its rows go to the model's staging until `collect_step`. Its spill jobs settle ahead of need where
    /// the model settles ahead (`ServedModel::settle_flight`, every word that reaches the engine).
    pub(crate) fn with<T>(
        &self,
        body: impl FnOnce(&mut ServedModel<E>) -> NvidiaResult<T>,
    ) -> NvidiaResult<T> {
        self.with_word(WordSettle::Ahead, body)
    }

    /// [`Self::with`] **settled as `settle` names** ([`word_settle`]): a pure read settles without spilling or filling
    /// ahead of need (`ServedModel::settle_flight_for_a_read`).
    pub(crate) fn with_word<T>(
        &self,
        settle: WordSettle,
        body: impl FnOnce(&mut ServedModel<E>) -> NvidiaResult<T>,
    ) -> NvidiaResult<T> {
        self.with_unsettled(|served| {
            match settle {
                WordSettle::Ahead => served.settle_flight(),
                WordSettle::Reads => served.settle_flight_for_a_read(),
            }
            body(served)
        })
    }

    /// [`Self::with`] **leaving a step in flight on the card**: the words that observe records the host's last
    /// collect left (ADR-0064 §2), `poll_step` and `collect_step`. Every word comes through here, so a model whose parked copy may
    /// still run is refused here, before the word settles or moves anything
    /// ([`ServedModel::stands_behind_its_parked_copies`]). Only [`Self::retire`] goes past it.
    pub(crate) fn with_unsettled<T>(
        &self,
        body: impl FnOnce(&mut ServedModel<E>) -> NvidiaResult<T>,
    ) -> NvidiaResult<T> {
        let mut guard = lock(&self.0);
        let served = guard
            .as_mut()
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))?;
        served.stands_behind_its_parked_copies()?;
        let depth = WordDepth::enter();
        let answered = body(served);
        // the word's own host copies are done: the pool's jobs advance at the card's feed point where no model on the card
        // holds a step in flight (an enqueue word left one; its collect feeds), and only at the outermost word's end (a
        // tower's rows read inside its text model's word, `TowerRows`, are not that word's end); a refused or nested word
        // still writes its step
        if answered.is_ok() && depth.outermost() {
            served.feed_the_pool_jobs_at_the_words_end();
        } else {
            served.note_steps_on_the_card();
        }
        answered
    }

    /// The model as it stands, for a test that looks at one which answers no word any more.
    #[cfg(test)]
    pub(crate) fn beside_its_words<T>(&self, look: impl FnOnce(&mut ServedModel<E>) -> T) -> T {
        look(
            lock(&self.0)
                .as_mut()
                .expect("a model that was not released"),
        )
    }

    /// Frees the model: waits for a word running on it and for a step it holds in flight, then drops its engine,
    /// weights and pool.
    pub(crate) fn retire(&self) {
        let mut guard = lock(&self.0);
        if let Some(served) = guard.as_mut() {
            served.settle_flight_for_a_read();
            served.leave_the_card();
        }
        drop(guard.take());
    }
}

thread_local! {
    /// How many model words run nested on this thread now ([`WordDepth`]).
    static WORD_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// **One model word's place in the words running on this thread**: a tower's word read inside its text model's word
/// (`TowerRows::windows`, `TowerRows::rows`) is nested, the text model's word the outermost. Left on drop, a panic
/// included.
struct WordDepth(usize);

impl WordDepth {
    fn enter() -> Self {
        Self(WORD_DEPTH.with(|depth| {
            let entered = depth.get();
            depth.set(entered + 1);
            entered
        }))
    }

    /// Whether this is the outermost word on the thread.
    const fn outermost(&self) -> bool {
        self.0 == 0
    }
}

impl Drop for WordDepth {
    fn drop(&mut self) {
        WORD_DEPTH.with(|depth| depth.set(self.0));
    }
}

/// A lock taken whole: a poisoned lock is a word that panicked while holding it (the guard of the C surface caught
/// it); its state is still readable, as the map's always was.
fn lock<T>(cell: &Mutex<T>) -> MutexGuard<'_, T> {
    match cell.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn state() -> &'static Mutex<Models> {
    static STATE: OnceLock<Mutex<Models>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(Models::default()))
}

/// The one instance of the model groups' state.
pub(crate) fn models() -> MutexGuard<'static, Models> {
    lock(state())
}

/// Forgets every record of the model groups; the records are dropped after the map's lock is given back, since an
/// engine's drop may take it, and each served model is retired first (a step it holds in flight settled before its
/// buffers go).
#[cfg(test)]
pub(crate) fn reset() {
    let held = std::mem::take(&mut *models());
    for record in held.models.values() {
        record.served.retire();
    }
    drop(held);
}

/// **One model word in lock order**: `resolve` runs under the map lock and names the model's cell (with whatever
/// else the word needs of the map); the map lock is dropped, then `body` runs under the model's own lock.
pub(crate) fn on_model<M, E: crate::plugin::serving::StepEngine, R, T>(
    map: &Mutex<M>,
    settle: WordSettle,
    resolve: impl FnOnce(&mut M) -> NvidiaResult<(ServedCell<E>, R)>,
    body: impl FnOnce(&mut ServedModel<E>, R) -> NvidiaResult<T>,
) -> NvidiaResult<T> {
    let (cell, resolved) = {
        let mut map = lock(map);
        resolve(&mut map)?
    };
    cell.with_word(settle, |served| body(served, resolved))
}

/// [`on_served`] for a word that observes what the host's last collect left, so a step in flight stays on the card.
pub(crate) fn on_served_observing<R, T>(
    resolve: impl FnOnce(&mut Models) -> NvidiaResult<(SharedServed, R)>,
    body: impl FnOnce(&mut ServedModel<NvidiaResidentEngine>, R) -> NvidiaResult<T>,
) -> NvidiaResult<T> {
    let (cell, resolved) = {
        let mut map = lock(state());
        resolve(&mut map)?
    };
    cell.with_unsettled(|served| body(served, resolved))
}

/// **How a word settles its model before it runs**: ahead of need (`ServedModel::settle_flight`) or as a pure read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WordSettle {
    /// Every word that reaches the engine: its spill jobs settle ahead of need where the model settles ahead.
    Ahead,
    /// A word that only reads: no spill or fill ahead of need (`SeatPool::settle`'s own rule).
    Reads,
}

/// **The one table of how each word settles** (AMD's `settle_in_flight` at every word that reaches the engine, its
/// report word the one read): every word settles ahead but the pure reads, which answer a figure or a record and move
/// nothing. [`on_served`] reads it for every word it carries.
pub(crate) const fn word_settle(function: GroupFunction) -> WordSettle {
    match function {
        GroupFunction::GetSeatCapacity
        | GroupFunction::GetSeatSupply
        | GroupFunction::GetSeatImageLimits
        | GroupFunction::GetWorkspaceCapacity
        | GroupFunction::GetPlacementLedger
        | GroupFunction::GetStageLedger
        | GroupFunction::GetTensorComposition
        | GroupFunction::GetTensorLinks
        | GroupFunction::GetTensorPlacement
        | GroupFunction::GetPrefixHolding
        | GroupFunction::GetSnapshotStore
        | GroupFunction::GetCrossRegion
        | GroupFunction::GetSpeechPatches
        | GroupFunction::GetTransferAsyncLimits
        | GroupFunction::GetPrecisionCapabilities
        | GroupFunction::GetPrecisionPlan
        | GroupFunction::GetRefusalReason
        | GroupFunction::GetModelLoadCapability
        | GroupFunction::LastStepOccupancy
        | GroupFunction::PlanWorkingSetBytes => WordSettle::Reads,
        _ => WordSettle::Ahead,
    }
}

/// [`on_model`] over this plugin's map, the model settled as [`word_settle`] names `function`.
pub(crate) fn on_served<R, T>(
    function: GroupFunction,
    resolve: impl FnOnce(&mut Models) -> NvidiaResult<(SharedServed, R)>,
    body: impl FnOnce(&mut ServedModel<NvidiaResidentEngine>, R) -> NvidiaResult<T>,
) -> NvidiaResult<T> {
    on_model(
        state(),
        word_settle(function),
        resolve,
        |served, resolved| {
            // a speech model speaks group 51 alone: a text road's word is refused before it touches a seat
            if matches!(served.engine(), NvidiaResidentEngine::VoxCpm2(_))
                && takes_text_steps(function)
            {
                return Err(NvidiaRefusal::InvalidCall(
                    "a speech model takes no text step, prompt, verification or draft: group 51 speaks it",
                ));
            }
            body(served, resolved)
        },
    )
}

/// **The words of the text road** (groups 17, 22, 31, 33, 35, 41, 42, 48 and 50): what a speech model refuses as
/// `INVALID` before any effect, where its engine would answer a lost device.
pub(crate) const fn takes_text_steps(function: GroupFunction) -> bool {
    matches!(
        function,
        GroupFunction::Execute
            | GroupFunction::DecodeBatched
            | GroupFunction::StepRows
            | GroupFunction::PrefillRows
            | GroupFunction::VerifyRows
            | GroupFunction::AttachDrafter
            | GroupFunction::Draft
            | GroupFunction::StepGreedy
            | GroupFunction::PrefillGreedy
            | GroupFunction::VerifyGreedy
            | GroupFunction::EnqueueStepRows
            | GroupFunction::EnqueueStepGreedy
            | GroupFunction::EnqueueStepPicks
            | GroupFunction::StepSampled
            | GroupFunction::VerifySampled
            | GroupFunction::VerifySpeculative
            | GroupFunction::DraftSampled
            | GroupFunction::PrefillChunkRun
            | GroupFunction::StageSideRows
            | GroupFunction::StageSideRowsBehind
    )
}

/// A well-formed call this backend refuses for what it carries: `INVALID`.
fn malformed(what: &'static str) -> NvidiaRefusal {
    NvidiaRefusal::InvalidCall(what)
}

/// A struct of a size or version this build does not define: `VERSION_MISMATCH`.
fn malformed_struct(what: &'static str) -> NvidiaRefusal {
    NvidiaRefusal::MalformedStruct(what)
}

fn stale(expected: u64, observed: u64) -> NvidiaRefusal {
    NvidiaRefusal::StaleGeneration { expected, observed }
}

/// **The most blocks a pool of one model may hold**, the smaller of two bounds:
///
/// - the block table's: `BlockTable::MOST_ADDRESSABLE_BLOCKS` (2^17), the most ids `tenta-cache`'s table hands out;
/// - this backend's kernels': the attention reads a key at `((block * kv_heads + head) * 16 + position) * head_dim` in
///   one 32-bit word (`emitter/kernels/paged_flash_decode.rs`), so a block index stays under
///   `2^32 / (kv_heads * 16 * head_dim)`; the pool holds one block more than its count (the scratch block a padded row
///   writes), so the count stays one under that. 524,287 for the Qwen 3.5 0.8B; under the table's bound only for a
///   model whose keys are wider than 2,048 values a position.
///
/// `kv_values` is `kv_heads * head_dim`; zero (a model with no attention pool of this layout, a vision tower) leaves
/// the table's bound. A key too wide for any block's offset answers zero.
#[must_use]
pub fn addressable_pool_blocks(kv_values: u64) -> u64 {
    let table = tenta_cache::capacity::BlockTable::MOST_ADDRESSABLE_BLOCKS as u64;
    if kv_values == 0 {
        return table;
    }
    table.min(kernel_block_indices(kv_values).saturating_sub(1))
}

/// **The block indices the attention kernels address in one 32-bit word** for keys of `kv_values` (`kv_heads *
/// head_dim`) values a position: `2^32 / (kv_values * 16)`, every index a kernel multiplies (a pool's blocks and its scratch
/// block; a streamed pool's ring slots and its spare, numbered from zero in the ring's own buffer) below it. A key so wide
/// that no block's offset fits the word addresses no block: zero, which the plan refuses by name.
#[must_use]
pub fn kernel_block_indices(kv_values: u64) -> u64 {
    kv_values
        .max(1)
        .checked_mul(u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS))
        .map_or(0, |values| (1_u64 << 32) / values)
}

/// **A load's staging arena in host memory**: `arena_bytes` zeroed, or a refusal by name, never an abort
/// ([`NvidiaRefusal::HostArenaShort`]). The allocation is a zeroed one, so its pages arrive as the chunks are written:
/// nothing is touched at the begin. Whether the load's peak fits the card is the workspace plan's check
/// ([`plan_workspace`], an integrated card); a drafter's and a voice's arenas are made here with no card figure held.
fn host_arena(arena_bytes: u64) -> NvidiaResult<Vec<u8>> {
    let length = usize::try_from(arena_bytes.max(16)).map_err(|_| NvidiaRefusal::TooLarge)?;
    crate::driver::zeroed_host_bytes(length)
        .ok_or(NvidiaRefusal::HostArenaShort { bytes: arena_bytes })
}

/// **What the card has left for a pool that takes as much as fits**: its room less the engine's copy of the weights
/// (taken at the arena's bytes), less the staging arena too where the arena lies in the card's memory while the engine
/// is built (`arena_in_the_cards_memory`: a card buffer, or a host buffer on a card that shares the host's memory, which
/// is the same memory), less the working set.
const fn pool_spare(
    room: u64,
    arena_bytes: u64,
    arena_in_the_cards_memory: bool,
    working: u64,
) -> u64 {
    let copies = if arena_in_the_cards_memory { 2 } else { 1 };
    room.saturating_sub(arena_bytes.saturating_mul(copies))
        .saturating_sub(working)
}

/// The blocks of the pool a policy asks for, over `seats` seats of `per_seat` blocks each (the pair), `block`
/// positions and `block_bytes` a block, with `spare` bytes left on the card for the pool, of a model whose pool may hold
/// `addressable` blocks ([`addressable_pool_blocks`]). A pool smaller than one seat's
/// window is a legal pool (the host serves the window the pool holds and a request that outgrows it waits), so a
/// declared, budgeted or fitted pool is never raised to a window; it holds at least one prefill chunk of the policy, which
/// a server answers nothing in without. A pool no seat could
/// address (more than every seat's whole window together) is cut to that. **A pool that takes as much as fits**
/// (`POOL_ONE_BUDGET`, `POOL_FIT_BUDGET`, `POOL_FIT_DEVICE`) **is also cut at `addressable`**: the bytes of a budget past
/// it back no block and are not taken. **A pool the host named** (`POOL_WHOLE`, `POOL_POSITIONS`) is answered as named,
/// for the caller to refuse by name past `addressable` (`plan_workspace`), never made smaller.
/// `None` for a pool kind this ABI does not name.
pub fn workspace_pool_blocks(
    policy: &WorkspacePolicyRepr,
    (seats, per_seat): (u64, u64),
    block: u64,
    block_bytes: u64,
    spare: u64,
    addressable: u64,
) -> Option<u64> {
    let floor = policy.prefill_chunk_tokens.div_ceil(block).max(1);
    let blocks = match policy.pool_kind {
        WorkspacePolicyRepr::POOL_WHOLE => seats.saturating_mul(per_seat),
        WorkspacePolicyRepr::POOL_POSITIONS => policy.pool_value.div_ceil(block).max(floor),
        // the one budget: the address range a pool may grow to is what `P` could back whole; the budget's own ledger (the seat
        // pool's block limit) holds the blocks to what the records leave
        WorkspacePolicyRepr::POOL_FIT_BUDGET | WorkspacePolicyRepr::POOL_ONE_BUDGET => {
            (policy.pool_value / block_bytes)
                .max(floor)
                .min(addressable)
        }
        WorkspacePolicyRepr::POOL_FIT_DEVICE => (spare / block_bytes).max(floor).min(addressable),
        _ => return None,
    };
    Some(blocks.min(seats.saturating_mul(per_seat)))
}

/// **A policy over a pool laid out by `lanes`** (Gemma 4's ring lanes, ADR-0069 amendment of 2026-12-05, decisions 2 and
/// 5), answered as the regions (a lane of each of `seats` seats of `per_seat` blocks a region) and the policy over them, for
/// [`workspace_pool_blocks`] in blocks of `block` positions. Both kinds the host names are cut at the blocks the regions and
/// the programs address (`addressable`), the bytes past them memory no claim can reach:
/// - **named positions** (`POOL_POSITIONS`) are `L` lane positions a position (`tenta_pool_runtime::lane_pool`);
/// - **every seat's whole window** (`POOL_WHOLE`) is what a seat's request at its window is promised, the shared
///   definition `SeatLanes::reserve` promises by (`KvLanes::request_blocks`: a full lane its window, a ring its ring for
///   the prompt word the seal binds, the policy's chunk under the engine's widest pass `widest`), named in lane positions.
///   Every lane's whole window priced E2B's rings as full lanes, so a 131,072-position window passed the table's reach
///   from six seats.
///
/// # Errors
/// [`NvidiaRefusal::NotComputed`] for a prompt word the rings cannot be cut for (the seal's refusal, by name);
/// [`NvidiaRefusal::TooLarge`] for a figure past the address space.
fn lane_pool_policy(
    policy: &WorkspacePolicyRepr,
    lanes: &tenta_pool_runtime::KvLanes,
    (seats, per_seat): (u64, u64),
    (block, addressable): (u64, u64),
    widest: usize,
) -> NvidiaResult<(u64, WorkspacePolicyRepr)> {
    let count = lanes.lanes().len();
    let regions = seats.saturating_mul(count as u64);
    let most_blocks = regions.saturating_mul(per_seat).min(addressable);
    let most =
        usize::try_from(most_blocks.saturating_mul(block)).map_err(|_| NvidiaRefusal::TooLarge)?;
    let positions_of = |value: u64| usize::try_from(value).map_err(|_| NvidiaRefusal::TooLarge);
    let mut asked = *policy;
    match policy.pool_kind {
        WorkspacePolicyRepr::POOL_POSITIONS => {
            let tenta_placement_host::KvPoolSize::Positions(lane_positions) =
                tenta_pool_runtime::lane_pool(
                    tenta_placement_host::KvPoolSize::Positions(positions_of(policy.pool_value)?),
                    count,
                    most,
                )
                .map_err(|_| NvidiaRefusal::TooLarge)?
            else {
                return Err(NvidiaRefusal::TooLarge);
            };
            asked.pool_value = lane_positions as u64;
        }
        WorkspacePolicyRepr::POOL_WHOLE => {
            let word = tenta_pool_runtime::ring_word_rows(
                count,
                positions_of(policy.prefill_chunk_tokens)?,
                widest,
            )
            .map_err(|error| NvidiaRefusal::NotComputed(error.to_string()))?;
            let seat_blocks = lanes
                .request_blocks(
                    positions_of(per_seat.saturating_mul(block))?,
                    word,
                    positions_of(block)?,
                )
                .total() as u64;
            asked.pool_kind = WorkspacePolicyRepr::POOL_POSITIONS;
            asked.pool_value = seats
                .saturating_mul(seat_blocks)
                .min(most_blocks)
                .saturating_mul(block);
        }
        _ => {}
    }
    Ok((regions, asked))
}

/// **The pool the seal builds**: the workspace's (`limits.pool_blocks`), but for a decoder's (a profile `seal_engine` builds
/// the hybrid or the dense engine for: no Whisper, vision tower or encoder) E4M3 pool under one budget, which
/// holds what [`workspace_pool_blocks`] answers `policy` at its E4M3 block's bytes over every attention layer of `shape`,
/// under the same caps (the blocks `shape`'s kernels address, every seat's whole window of `limits.max_blocks` blocks).
/// The workspace is planned before the precision plan, at half-precision blocks. A pool laid out by `lanes` (Gemma 4's:
/// a region a lane of each seat, its blocks placed in 64 bits) is cut as [`plan_workspace`] cut it, over every seat's
/// lanes and the blocks [`crate::dense::LAYERED_BLOCK_OFFSET`] addresses; zero `lanes` is a region a seat.
fn sealed_pool_blocks(
    policy: &WorkspacePolicyRepr,
    shape: &crate::engine::EngineShape,
    limits: &EngineLimits,
    (kv_e4m3, lanes): (bool, u64),
    profile: &str,
) -> NvidiaResult<usize> {
    use crate::plugin::model_load::{
        ENCODER_PROFILE_NAMES, NVIDIA_POST_NORM_PROFILE, NVIDIA_VISION_PROFILE,
        NVIDIA_WHISPER_PROFILE,
    };
    let decoder = ![
        NVIDIA_WHISPER_PROFILE,
        NVIDIA_VISION_PROFILE,
        NVIDIA_POST_NORM_PROFILE,
    ]
    .contains(&profile)
        && !ENCODER_PROFILE_NAMES.contains(&profile);
    if !(kv_e4m3 && decoder && policy.pool_kind == WorkspacePolicyRepr::POOL_ONE_BUDGET) {
        return Ok(limits.pool_blocks);
    }
    let block_bytes = crate::plugin::seats::pool_block_bytes_in(shape, true)?;
    let seats = u64::from(policy.seats);
    let (regions, addressable) = if lanes > 0 {
        (
            seats.saturating_mul(lanes),
            crate::dense::LAYERED_BLOCK_OFFSET.addressable_blocks(&[]) as u64,
        )
    } else {
        (
            seats,
            addressable_pool_blocks(u64::from(shape.kv_heads) * u64::from(shape.head_dim)),
        )
    };
    let blocks = workspace_pool_blocks(
        policy,
        (regions, limits.max_blocks as u64),
        u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS),
        block_bytes,
        0,
        addressable,
    )
    .ok_or_else(|| malformed_struct("WorkspacePolicyRepr pool kind"))?;
    usize::try_from(blocks).map_err(|_| NvidiaRefusal::TooLarge)
}

/// **The blocks of image rows a tower's seat names at the most, and those its largest picture leaves**, the fewest a pool holds. A
/// seat holds the rows of all of a request's pictures, so it may hold the whole pool that the host plans: two of Qwen3-VL's
/// largest pictures, whose most patches are `context`, and five of NemoChonk Nano's.
const fn tower_blocks(nano: bool, context: u64, block: u64) -> (u64, u64) {
    if nano {
        (
            crate::nano_vision::SEAT_BLOCKS as u64,
            crate::nano_vision::IMAGE_BLOCKS as u64,
        )
    } else {
        let image = (context / placement::VISION_PATCHES_PER_ROW).div_ceil(block);
        (2 * image, image)
    }
}

/// The workspace plan of a policy: the engine's limits, the window a request may hold, and whether the arena stays
/// on the card while the engine is built. The arena is offered the card (`arena_on_card`) when it fits there twice;
/// it keeps the card only if the engine's copy of the weights, the pool and the step buffers fit beside it under the
/// driver's headroom too, since the engine allocates all three while the arena is still held (an 11B model's arena
/// beside its weights and a pool of 80% of the room left after one copy does not). `staging` is the host memory the
/// streamed weights hold beside their planes while they arrive (Muse Glimmer's gate|up halves,
/// `dense::muse_glimmer::muse_glimmer_gate_up_staging`; zero for any other load), the card's own on a card that shares
/// the host's memory and priced in the load's peak there.
fn plan_workspace(
    device: &ModelDevice,
    snapshot: &ModelSnapshotRepr,
    policy: &WorkspacePolicyRepr,
    (arena_bytes, arena_on_card, streams, staging): (u64, bool, bool, u64),
    speech_patches: bool,
) -> NvidiaResult<(EngineLimits, u64, bool)> {
    // a load that places its weights as they arrive holds no arena beside them: only the engine's copy is priced
    let arena_held = if streams { 0 } else { arena_bytes };
    let shape = placement::engine_shape(&snapshot.shape)?;
    let chunk = policy.prefill_chunk_tokens;
    if chunk == 0 || chunk > placement::NVIDIA_LONGEST_PROMPT_PASS {
        return Err(NvidiaRefusal::PlacementUnanswered(
            "a prefill chunk of zero or longer than the engine's longest prompt pass",
        ));
    }
    // a recurrent model's prompt rule groups a pass's rows by 16 from its first: every chunk must end on a group origin
    // so the next one starts on one (the engine's `admit_group_origin`)
    if shape.width > 0
        && shape.value_heads > 0
        && !chunk.is_multiple_of(tenta_schedule::DELTA_GROUP_TOKENS as u64)
    {
        return Err(NvidiaRefusal::PlacementUnanswered(
            "group-origin: a recurrent model's prefill chunk must be a multiple of 16 tokens",
        ));
    }
    let seats = u64::from(policy.seats);
    let window = policy.selected_context;
    if seats == 0 || window == 0 {
        return Err(NvidiaRefusal::PlacementUnanswered("no seat or no context"));
    }
    let block = u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS);
    let profile = snapshot.profile.name();
    let post_norm = profile
        .as_ref()
        .is_ok_and(|name| crate::plugin::post_norm_profile(name));
    let nano_tower = profile
        .as_ref()
        .is_ok_and(|name| *name == crate::plugin::model_load::NVIDIA_NANO_TOWER_PROFILE);
    let vision = profile.is_ok_and(crate::plugin::model_load::is_tower);
    // A tower's pool is its region: blocks of image rows.
    let (tower_seat, tower_image) = tower_blocks(nano_tower, snapshot.shape.context, block);
    let (per_seat, block_bytes) = if vision {
        (tower_seat, block * snapshot.shape.vocabulary * 2)
    } else {
        (
            window.div_ceil(block) + 1,
            shape.kv_block_bytes_per_layer() * shape.attention_layers() as u64,
        )
    };
    // the same rows the working-set words answer for this card (`placement::packed_prompt_rows`)
    let rows = placement::packed_prompt_rows(
        &shape,
        Some(device.card.info().total_memory),
        Some(device.card.info().compute_capability),
        1,
    );
    let mut limits = placement::with_state_pool(
        placement::engine_limits_rows(seats, window, chunk, rows, None)?,
        &shape,
        Some(device.card.info().total_memory),
    );
    limits.max_blocks = usize::try_from(per_seat).map_err(|_| NvidiaRefusal::TooLarge)?;
    let one_budget = policy.pool_kind == WorkspacePolicyRepr::POOL_ONE_BUDGET;
    if one_budget {
        // every id may take a recurrent page: the pages are address space until a seat takes one (acquire_seat)
        limits.state_pages = 0;
    }
    // the dense engine's working set, and for a speech model its encoder's window buffers and the rows' logits
    // (a Gemma 4 shape's working set is its program's, a layout of no size refused by the shared sentence)
    let working = |limits: &EngineLimits| -> NvidiaResult<u64> {
        // **VoxCPM2 keeps no dense decoder's buffers**: its engine is priced from its metadata, which arrives with the
        // constants, and its load's peak is held to that price at its cut (`span::cut_engine`), never to the dense
        // decoder's estimate of its base LM's shape
        if speech_patches {
            return Ok(0);
        }
        if post_norm {
            return Ok(placement::post_norm_working_bytes(
                &snapshot.shape,
                device.card.info().integrated,
            ));
        }
        if vision {
            return Ok(placement::vision_working_bytes(&snapshot.shape));
        }
        if let Some(bytes) = placement::stream_working_bytes(
            &snapshot.shape,
            limits,
            (device.card.info().integrated, one_budget),
        ) {
            return bytes;
        }
        if let Some(bytes) = placement::layered_working_bytes(
            &snapshot.shape,
            limits,
            crate::engine::target_of(&device.card).ok(),
            device.card.info().integrated,
        ) {
            return bytes;
        }
        Ok(shape
            .working_bytes_in_mode(
                limits,
                4,
                (
                    if one_budget {
                        tenta_cache::one_budget::PoolMode::OneBudget
                    } else {
                        tenta_cache::one_budget::PoolMode::Seats
                    },
                    crate::engine::target_of(&device.card).ok(),
                    crate::engine::GraphWeights::of_profile(snapshot.profile.name().ok()),
                ),
                device.card.info().integrated,
            )
            .saturating_add(placement::speech_extra_bytes(&snapshot.shape, limits)))
    };
    let report = placement::report(&crate::plugin::card::CardFacts::of_card(&device.card))?;
    let room = report.device_free.saturating_sub(report.driver_headroom);
    // on a card that shares the host's memory the arena is a host buffer of that same memory, held through the seal
    let integrated = device.card.info().integrated;
    // the working set at the seal's rows: a Gemma 4 program's riders past its widest pass (`engine_limits`), what the
    // pool's spare, the load's peak and the arena's place all read (the seal allocates those rows)
    let riders = placement::rider_rows(&snapshot.shape, 1);
    let sealed_working = |limits: &EngineLimits| working(&placement::with_riders(limits, riders));
    let spare = pool_spare(
        room,
        arena_bytes,
        !streams && (arena_on_card || integrated),
        sealed_working(&limits)?,
    );
    // a layered pool's blocks (Gemma 4's, Muse Glimmer's) are placed in 64 bits: the table's reach
    let layered = matches!(tenta_pool_runtime::layered_of(&snapshot.shape), Ok(Some(_)));
    let addressable = if layered {
        crate::dense::LAYERED_BLOCK_OFFSET.addressable_blocks(&[]) as u64
    } else {
        addressable_pool_blocks(if vision {
            0
        } else {
            u64::from(shape.kv_heads) * u64::from(shape.head_dim)
        })
    };
    // **a Gemma 4 pool laid out by lanes** (ADR-0069 amendment of 2026-12-05, decision 2) holds a table region a lane of
    // each seat, its block one lane's rows (`block_bytes` over the engine shape's lane width): its policy is asked in lane
    // terms ([`lane_pool_policy`]). Every other model's pool is asked as it is.
    let lanes = crate::plugin::placement::layered_kv_lanes(&snapshot.shape);
    let (regions, asked) = match &lanes {
        Some(lanes) => lane_pool_policy(
            policy,
            lanes,
            (seats, per_seat),
            (block, addressable),
            limits.max_rows,
        )?,
        None => (seats, *policy),
    };
    let mut blocks = workspace_pool_blocks(
        &asked,
        (regions, per_seat),
        block,
        block_bytes,
        spare,
        addressable,
    )
    .ok_or_else(|| malformed_struct("WorkspacePolicyRepr pool kind"))?;
    // only a pool the host named reaches here past the bound, or a model no block of which the kernels address:
    // refused by name, with both figures
    if !vision && (blocks > addressable || addressable == 0) {
        let named = match policy.pool_kind {
            _ if addressable == 0 => "a model whose keys are too wide for a block's offset",
            WorkspacePolicyRepr::POOL_WHOLE => "every seat's whole window (POOL_WHOLE)",
            _ => "the positions the host named (POOL_POSITIONS)",
        };
        return Err(NvidiaRefusal::PoolPastTheAddressable {
            named,
            blocks,
            most: addressable,
        });
    }
    if vision {
        // A pool left whole (the host named none) is the default of two maximal images, the same for any number of seats;
        // whatever the pool, it holds at least one image of the most rows, so an idle tower can take any image it is sent,
        // and no more than the seats could ever address.
        if policy.pool_kind == WorkspacePolicyRepr::POOL_WHOLE {
            blocks = placement::VISION_DEFAULT_POOL_BLOCKS;
        }
        blocks = (blocks.max(tower_image)).min(seats.saturating_mul(per_seat));
    }
    limits.pool_blocks = usize::try_from(blocks).map_err(|_| NvidiaRefusal::TooLarge)?;
    if integrated {
        // **the load's peak is held to the card's room before anything is allocated**: the arena, and beside it the
        // weights (at the arena's bytes), this plan's working set and the pool the seal allocates (under one budget
        // the pool is a reservation the seal maps nothing of but its scratch block; every other kind is allocated
        // whole), and the host memory the streamed weights stage beside their planes while they arrive
        let seal_pool = if one_budget {
            0
        } else {
            blocks.saturating_mul(block_bytes)
        };
        let beside = arena_bytes
            .saturating_add(sealed_working(&limits)?)
            .saturating_add(seal_pool)
            .saturating_add(staging);
        // the check's figures, one line a load: what a refusal would name
        eprintln!(
            "tenta-backend-nvidia load_peak={} arena={arena_held} beside={beside} gate_up_staging={staging} room={room}",
            load_peak(arena_held, beside)
        );
        if load_peak(arena_held, beside) > room {
            return Err(NvidiaRefusal::LoadPeakShort {
                arena: arena_held,
                beside,
                staging,
                room,
            });
        }
    }
    let arena_on_card = arena_on_card
        && arena_bytes
            .saturating_mul(2)
            .saturating_add(blocks.saturating_mul(block_bytes))
            .saturating_add(sealed_working(&limits)?)
            <= room;
    Ok((limits, window, arena_on_card))
}

/// **What a load's seal plan names of its engine's limits**: the plan's accounting, cache, verify lanes and attention
/// width.
#[derive(Clone, Copy)]
struct SealPlan {
    one_budget: bool,
    kv_e4m3: bool,
    lanes: Option<u64>,
    offered: Option<u64>,
    accumulate: Option<(
        crate::emitter::kernels::paged_flash::AttentionAccumulate,
        bool,
    )>,
    /// The program runs a mixed pass (Gemma 4 with no per-layer inputs), so one card's engine holds its riders.
    mixes: bool,
}

impl SealPlan {
    fn of(record: &LoadRecord, metadata: &tenta_execution_artifact::ResidentMetadata) -> Self {
        Self {
            one_budget: record.one_budget,
            kv_e4m3: record.kv_e4m3,
            lanes: record.verify_lanes,
            offered: record.offered_word,
            accumulate: record.attention_accumulate,
            mixes: mixes_of(metadata),
        }
    }
}

/// **The limits a load's engine is built under**: the workspace's, its pool cut at the seal ([`sealed_pool_blocks`]), its
/// lanes and attention width the plan's, a tensor group's pass the one its ranks' bytes admit; and the one-budget pool's
/// value and the workspace's policy, and the pass scratch's floor word ([`placement::pass_scratch_floor`]: one card under
/// the one budget whose plan offers a word wider than its chunk). The same at a load's first weights write as at its seal:
/// nothing it reads changes after the first chunk. **A Gemma 4 group's ranks lay their pools out by their own rows' lanes** (`rank_lanes`,
/// `crate::tp::gemma4_group::rank_lanes`), which may be fewer than the model's the workspace was planned by (the 12B's
/// eleven against twenty-one): a pool the host named (`POOL_POSITIONS`, `POOL_WHOLE`) is asked again in their terms
/// ([`lane_pool_policy`]), as the workspace asked it, so its blocks are the bytes the host priced. A lane's block is the
/// same bytes either way, so a pool fitted to bytes keeps its blocks.
/// Whether a model of `metadata` runs a mixed pass ([`placement::dense_mixed_pass`]): Gemma 4 with no per-layer inputs.
fn mixes_of(metadata: &tenta_execution_artifact::ResidentMetadata) -> bool {
    metadata
        .gemma4
        .as_ref()
        .is_some_and(|block| block.per_layer_input == 0)
}

/// **A Gemma 4 group's rank lanes and the slices its table block holds** ([`engine_limits`]).
type RankLanes<'a> = Option<(&'a tenta_pool_runtime::KvLanes, usize)>;

fn engine_limits(
    workspace: &WorkspaceRecord,
    plan: SealPlan,
    shape: &crate::engine::EngineShape,
    profile: &str,
    (tensor, card, rank_lanes): (Option<&[Arc<Card>]>, &Card, RankLanes<'_>),
) -> NvidiaResult<(EngineLimits, Option<u64>, Option<usize>)> {
    let slices = rank_lanes.map_or(1, |(_, slices)| slices.max(1));
    let rank_lanes = rank_lanes.map(|(lanes, _)| lanes);
    let (mut limits, pool_budget, policy) = {
        let one_budget_pool = workspace.policy.pool_kind == WorkspacePolicyRepr::POOL_ONE_BUDGET;
        // the pool kind and the plan's accounting are one statement (ABI 50): a load of one without the other prices
        // its working set by the wrong accounting
        if one_budget_pool != plan.one_budget {
            return Err(NvidiaRefusal::NotComputed(if one_budget_pool {
                "a POOL_ONE_BUDGET load set no plan naming pool-accounting (role 18)".to_owned()
            } else {
                "the plan names pool-accounting (role 18) beside a pool kind that is not POOL_ONE_BUDGET".to_owned()
            }));
        }
        (
            workspace.limits,
            one_budget_pool.then_some(workspace.policy.pool_value),
            workspace.policy,
        )
    };
    limits.pool_blocks = sealed_pool_blocks(
        &policy,
        shape,
        &limits,
        (plan.kv_e4m3, workspace.lanes),
        profile,
    )?;
    // **a group cut in `s` sequence slices counts its pool in table blocks of `16 · s` positions** (ADR-0049 amendment
    // of 2026-12-12): positions the host named are asked in them, and a pool of bytes the host priced at `1/s` of a table
    // block's rows a block of sixteen positions (`plugin::span`'s `cache_bytes_per_block`) holds `1/s` of the blocks
    let named = matches!(
        policy.pool_kind,
        WorkspacePolicyRepr::POOL_POSITIONS | WorkspacePolicyRepr::POOL_WHOLE
    );
    if !(named && rank_lanes.is_some()) {
        limits.pool_blocks /= slices;
    }
    if let Some(lanes) = rank_lanes.filter(|_| named) {
        let block = u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS) * slices as u64;
        let addressable = crate::dense::LAYERED_BLOCK_OFFSET.addressable_blocks(&[]) as u64;
        let per_seat = (limits.max_blocks as u64).div_ceil(slices as u64);
        let (regions, asked) = lane_pool_policy(
            &policy,
            lanes,
            (u64::from(policy.seats), per_seat),
            (block, addressable),
            limits.max_rows,
        )?;
        let blocks = workspace_pool_blocks(&asked, (regions, per_seat), block, 1, 0, addressable)
            .ok_or_else(|| malformed_struct("WorkspacePolicyRepr pool kind"))?;
        limits.pool_blocks = usize::try_from(blocks).map_err(|_| NvidiaRefusal::TooLarge)?;
    }
    // The lanes the plan named, at most the workspace's: `plan_workspace` ran before the plan and sized the
    // workspace (and so a fitted pool) with the lanes it knew then, the default (a lane an id, at most 32), so a
    // plan can only take lanes back at the seal, never add them.
    if let Some(lanes) = plan.lanes {
        limits.verify_lanes = limits
            .verify_lanes
            .min(crate::engine::honoured_verify_lanes(
                limits.seats,
                Some(usize::try_from(lanes).unwrap_or(usize::MAX)),
            ));
    }
    limits.attention_accumulate = plan.accumulate.map(|(width, _)| width);
    // **the passes are cut to the widest word the plan offers a seat** (ADR-0050 amendment of 2026-12-08): the packed
    // pass no wider, so the pass scratch is the offered word's
    if let Some(offered) = plan.offered {
        limits.max_rows =
            placement::offered_pass_rows(limits.max_rows, policy.prefill_chunk_tokens, offered)?;
    }
    // the workspace was planned before the group was declared: a tensor group's pass is the one its ranks' own bytes admit
    if let Some(cards) = tensor {
        limits.max_rows = limits.max_rows.max(
            usize::try_from(placement::packed_prompt_rows(
                shape,
                Some(card.info().total_memory),
                Some(card.info().compute_capability),
                cards.len() as u64,
            ))
            .unwrap_or(0),
        );
    }
    // the stream engine's pass is at most its routed group kernel's rows; its verify lanes are shadow pages of its arenas
    // (group 22, `stream::verify`)
    if profile == crate::plugin::model_load::NVIDIA_STREAM_PROFILE {
        limits.max_rows = limits.max_rows.min(crate::stream::STREAM_MAX_ROWS);
    }
    // **a Gemma 4 program on one card holds the decode rows a mixed pass carries past a whole chunk** (ADR-0062's riders)
    let riders = placement::gemma4_rider_rows(
        plan.mixes && profile == crate::plugin::model_load::NVIDIA_GEMMA4_PROFILE,
        if tensor.is_none() { 1 } else { 2 },
    );
    limits = placement::with_riders(&limits, riders);
    let floor = placement::pass_scratch_floor(
        (plan.one_budget && tensor.is_none(), card.info().integrated),
        plan.offered,
        limits.max_rows,
        policy.prefill_chunk_tokens + riders,
    )?;
    Ok((limits, pool_budget, floor))
}

/// **The engine cut at a load's first weights write** ([`crate::plugin::span::cut_engine`]), over the load's metadata and
/// constants, which come before it: the destinations of its constants filled from them at once, each weights record's
/// layout laid on its destinations, and the placing of the weights span's records.
fn cut_streamed(record: &LoadRecord, workspace: &WorkspaceRecord) -> NvidiaResult<Streamed> {
    use crate::plugin::model_load::{WEIGHTS_SPAN_ORDINAL, source_named};
    let not_computed = |error: crate::engine::EngineError| NvidiaRefusal::NotComputed(error.0);
    let place = |refusal: crate::plugin::placing::PlaceRefusal| {
        NvidiaRefusal::ModelManifest(refusal.to_string())
    };
    let session = record
        .session
        .as_ref()
        .ok_or(NvidiaRefusal::ModelLoadPoisoned)?;
    let view = session.view()?;
    let (limits, _, scratch_floor) = engine_limits(
        workspace,
        SealPlan::of(record, &view.metadata),
        &view.shape,
        view.profile.name,
        (None, &record.card, None),
    )?;
    let attention = if record.prompt_attention == crate::plugin::precision::PromptAttention::F32 {
        crate::encoder::EncoderAttention::F32
    } else {
        crate::encoder::EncoderAttention::Half
    };
    let (mut cut, pull) = crate::plugin::span::cut_engine(
        &record.card,
        &view,
        limits,
        record.state_store,
        (
            record.kv_e4m3,
            record.one_budget,
            scratch_floor,
            record.weight_copy,
            record.bf16_activations,
        ),
        record.activation,
        attention,
    )?;
    let sources = &view.metadata.sources;
    let mut weights = crate::plugin::resident_weights::ResidentWeights::of(&view);
    cut.fill
        .fill_these(
            &mut |name, wanted| pull.read(&mut weights, name, wanted),
            &|name| {
                source_named(sources, name)
                    .is_some_and(|source| source.destination_span == CONSTANTS_SPAN_ORDINAL)
            },
        )
        .map_err(not_computed)?;
    for source in sources
        .iter()
        .filter(|source| source.destination_span == WEIGHTS_SPAN_ORDINAL)
    {
        if !cut.fill.names_tensor(&source.name) {
            continue;
        }
        // Gemma 4's program reads its records row-major as they lie, whatever their encoding, but an affine matrix's
        // interleaved steps (a release's)
        // (and the qwen4-exp stream engine reads a GGUF member's records as the file stores them, every one row-major;
        // VoxCPM2's engine reads every plane of its weights span as the arena lays it, its Q8 steps interleaved)
        let layout = if ((view.profile.name == crate::plugin::model_load::NVIDIA_GEMMA4_PROFILE
            || view.profile.name == crate::plugin::model_load::NVIDIA_MUSE_GLIMMER_PROFILE
            || view.profile.name == crate::plugin::model_load::NVIDIA_STREAM_PROFILE)
            && source.destination_group_shift == 0)
            || view.profile.name == crate::plugin::model_load::NVIDIA_VOXCPM2_PROFILE
        {
            crate::weight_fill::RowLayout::Rows
        } else {
            crate::plugin::resident_weights::layout_of(source).map_err(not_computed)?
        };
        cut.fill
            .lay_out(&source.name, layout, &source.source_dimensions)
            .map_err(not_computed)?;
    }
    let placing = crate::plugin::placing::Placing::new(
        crate::plugin::placing::runs_of(sources, WEIGHTS_SPAN_ORDINAL).map_err(place)?,
    )
    .map_err(place)?;
    let names = placing
        .runs()
        .map(|run| {
            let name = &sources[run.source].name;
            cut.fill.names_tensor(name).then(|| name.clone())
        })
        .collect();
    Ok(Streamed {
        cut,
        placing,
        names,
    })
}

impl Models {
    /// The device a load, workspace, model or executable handle belongs to.
    pub(crate) fn device_of_load(&self, load: ModelLoadHandle) -> NvidiaResult<ModelDevice> {
        self.loads
            .get(&load.0.raw)
            .map(|r| r.dev.clone())
            .inspect(|dev| crate::plugin::reason::set_current(dev.raw))
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))
    }

    pub(crate) fn device_of_workspace(
        &self,
        workspace: WorkspaceHandle,
    ) -> NvidiaResult<ModelDevice> {
        self.workspaces
            .get(&workspace.0.raw)
            .map(|r| r.dev.clone())
            .inspect(|dev| crate::plugin::reason::set_current(dev.raw))
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))
    }

    pub(crate) fn device_of_model(&self, model: ModelHandle) -> NvidiaResult<ModelDevice> {
        self.models
            .get(&model.0.raw)
            .map(|r| r.dev.clone())
            .or_else(|| self.drafters.get(&model.0.raw).map(|r| r.dev.clone()))
            .or_else(|| self.voices.get(&model.0.raw).map(|r| r.dev.clone()))
            .inspect(|dev| crate::plugin::reason::set_current(dev.raw))
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))
    }

    pub(crate) fn device_of_executable(
        &self,
        executable: ExecutableHandle,
    ) -> NvidiaResult<ModelDevice> {
        self.executables
            .get(&executable.0.raw)
            .map(|r| r.dev.clone())
            .inspect(|dev| crate::plugin::reason::set_current(dev.raw))
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Executable))
    }

    fn raw(&mut self) -> u64 {
        self.next_raw += 1;
        self.next_raw
    }

    fn fence(live: u64, handle: u64) -> NvidiaResult<()> {
        if handle == live {
            Ok(())
        } else {
            Err(stale(live, handle))
        }
    }

    // ---- group 13 -----------------------------------------------------------------------------

    /// `install_source_parent`: once per device; a malformed endpoint is recorded refused.
    pub(crate) fn install_source_parent(
        &mut self,
        device: &ModelDevice,
        endpoint: &SourceParentEndpoint,
        context: &SourceOperationContext,
    ) -> NvidiaResult<()> {
        if self.sources.contains_key(&device.raw) {
            return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Device));
        }
        let admitted = endpoint
            .admit_for_installation(context, GroupFunction::InstallSourceParent)
            .is_ok();
        self.sources.insert(
            device.raw,
            SourceRegistration {
                installation: *context,
                admitted,
            },
        );
        if admitted {
            Ok(())
        } else {
            Err(malformed_struct("SourceParentEndpoint"))
        }
    }

    /// `get_model_load_capability` under the installed source parent.
    pub(crate) fn model_load_capability(
        &self,
        device: &ModelDevice,
        profile: &ProfileRefRepr,
        source: &SourceOperationContext,
    ) -> NvidiaResult<tenta_device::plugin::repr::ModelArtifactLoadCapabilityRepr> {
        source
            .admit_operation(GroupFunction::GetModelLoadCapability)
            .map_err(|_| malformed_struct("SourceOperationContext"))?;
        let registration = self
            .sources
            .get(&device.raw)
            .ok_or(NvidiaRefusal::LifecycleOutOfOrder)?;
        if !registration.admitted
            || registration.installation.endpoint_id != source.endpoint_id
            || registration.installation.parent_incarnation != source.parent_incarnation
            || registration.installation.transport_incarnation != source.transport_incarnation
        {
            return Err(NvidiaRefusal::LifecycleOutOfOrder);
        }
        profile
            .admit()
            .map_err(|_| malformed_struct("ProfileRefRepr"))?;
        if crate::plugin::graph::is_graph_profile(profile) {
            return crate::plugin::graph::capability(profile)
                .map_err(|_| malformed("graph capability"));
        }
        capability_row(profile)
    }

    fn admit_context(
        device: &ModelDevice,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> NvidiaResult<()> {
        context
            .admit(function)
            .map_err(|_| malformed_struct("ModelLoadContextRepr"))?;
        if context.security != device.security {
            return Err(NvidiaRefusal::Identity(
                crate::plugin::error::NvidiaIdentityDefect::SecurityContext,
            ));
        }
        if context.device_incarnation != device.generation {
            return Err(stale(device.generation, context.device_incarnation));
        }
        Ok(())
    }

    /// `begin_model_load`: the manifest admitted, the workspace planned and the arena allocated.
    pub(crate) fn begin_model_load(
        &mut self,
        device: &ModelDevice,
        context: &ModelLoadContextRepr,
        manifest_bytes: &[u8],
        artifact_hash: ContentHashRepr,
        snapshot: &ModelSnapshotRepr,
        policy: &WorkspacePolicyRepr,
    ) -> NvidiaResult<ModelLoadWorkspacePairRepr> {
        Self::admit_context(device, context, GroupFunction::BeginModelLoad)?;
        snapshot
            .admit()
            .map_err(|_| malformed_struct("ModelSnapshotRepr"))?;
        policy
            .admit()
            .map_err(|_| malformed_struct("WorkspacePolicyRepr"))?;
        let drafter = snapshot
            .profile
            .name()
            .is_ok_and(crate::plugin::model_load::is_drafter);
        let admitted = if drafter {
            admit_drafter_manifest(manifest_bytes, artifact_hash, snapshot)?
        } else {
            admit_manifest(manifest_bytes, artifact_hash, snapshot)?
        };
        // Gemma 4's program is sm_86's alone: another card refuses it by name before anything is allocated or uploaded
        if admitted
            .profile
            .is_some_and(|profile| profile.name == crate::plugin::model_load::NVIDIA_GEMMA4_PROFILE)
            && let Some(why) = placement::gemma4_card_refusal(device.card.info().compute_capability)
        {
            return Err(NvidiaRefusal::NotComputed(why.to_owned()));
        }
        // Muse Glimmer's program runs on a card of a target its per-token INT8 product is built for
        if admitted.profile.is_some_and(|profile| {
            profile.name == crate::plugin::model_load::NVIDIA_MUSE_GLIMMER_PROFILE
        }) && let Some(why) =
            placement::muse_glimmer_card_refusal(device.card.info().compute_capability)
        {
            return Err(NvidiaRefusal::NotComputed(why.to_owned()));
        }
        let voice = admitted
            .profile
            .is_some_and(|profile| profile.name == crate::plugin::model_load::NVIDIA_VOICE_PROFILE);
        // The arena is offered the card only while the card holds it twice (the arena and the engine's weights);
        // `plan_workspace` keeps it there only if the pool and the step buffers fit beside both.
        // On a card that shares the host's memory the arena is always the host's: a card buffer there is the same
        // memory behind a driver round trip, and whatever reads the card would count the staging copy as held.
        let integrated = device.card.info().integrated;
        // every one-card engine (Gemma 4's program included) places its weights as they arrive, its arena its constants
        // alone; a drafter, a voice and a load spanned over cards keep a whole arena
        let nano = admitted
            .profile
            .is_some_and(|profile| profile.name == crate::plugin::model_load::NVIDIA_NANO_PROFILE);
        let streams = !drafter
            && !voice
            && admitted
                .profile
                .is_some_and(|profile| crate::plugin::span::streams(profile.name));
        let arena_on_card = !streams
            && !integrated
            && (drafter
                || admitted.arena_bytes.saturating_mul(2) < device.card.info().total_memory);
        let (limits, window, arena_on_card) = if voice {
            // A voice has no seat, no window and no pool (ADR-0016 amendment of 2026-11-01): the policy is not read
            // past its admission, and its constants are read on the host into the engine's own buffers at the seal.
            (
                EngineLimits {
                    seats: 1,
                    pool_blocks: 0,
                    max_blocks: 0,
                    max_rows: 1,
                    verify_lanes: 0,
                    state_pages: 0,
                    attention_accumulate: None,
                },
                0,
                false,
            )
        } else if nano {
            (
                crate::plugin::nano::limits(policy)?,
                policy.selected_context,
                false,
            )
        } else if drafter {
            // A drafter cuts no pool: its seats are the target's (the target's workspace holds their state).
            (
                EngineLimits {
                    seats: policy.seats as usize,
                    pool_blocks: 1,
                    max_blocks: 1,
                    max_rows: 1,
                    verify_lanes: 0,
                    state_pages: 0,
                    attention_accumulate: None,
                },
                policy.selected_context,
                arena_on_card,
            )
        } else {
            // a streamed Muse Glimmer load stages a layer's gate|up halves on the host until both have arrived: priced by
            // the file's order before anything is allocated
            let staging = if streams
                && admitted.profile.is_some_and(|profile| {
                    profile.name == crate::plugin::model_load::NVIDIA_MUSE_GLIMMER_PROFILE
                }) {
                crate::dense::muse_glimmer::muse_glimmer_gate_up_staging(&admitted.manifest.tensors)
            } else {
                0
            };
            plan_workspace(
                device,
                snapshot,
                policy,
                (admitted.arena_bytes, arena_on_card, streams, staging),
                admitted.profile.is_some_and(|profile| {
                    profile.name == crate::plugin::model_load::NVIDIA_VOXCPM2_PROFILE
                }),
            )?
        };
        let arena_len =
            usize::try_from(admitted.arena_bytes).map_err(|_| NvidiaRefusal::TooLarge)?;
        let arena = if nano {
            // its upload holds every span: the session keeps the metadata alone
            DeviceArena::Constants(SpanBytes {
                base: 0,
                bytes: Vec::new(),
                arena_len: admitted.arena_bytes,
            })
        } else if streams {
            let (base, length) = span_of(&admitted.manifest, CONSTANTS_SPAN_ORDINAL)?;
            DeviceArena::Constants(SpanBytes {
                base,
                bytes: vec![0; usize::try_from(length).map_err(|_| NvidiaRefusal::TooLarge)?],
                arena_len: admitted.arena_bytes,
            })
        } else if arena_on_card {
            // a driver out-of-memory here crosses as the ordinary `BUSY` with a memory record (`OutOfDeviceMemory`)
            DeviceArena::Card(device.card.alloc(arena_len.max(16))?)
        } else {
            DeviceArena::Host(host_arena(admitted.arena_bytes)?)
        };
        let load_raw = self.raw();
        let workspace_raw = self.raw();
        let (activations, activation) = {
            use crate::plugin::precision::ActivationChoice;
            let activations = admitted.profile.map_or(ActivationChoice::Fixed, |profile| {
                crate::plugin::model_load::activations_of(&admitted.manifest, profile)
            });
            let activation = match activations {
                ActivationChoice::Encoder { integer } => Some(if integer {
                    crate::encoder::Activation::Q8Blocks
                } else {
                    crate::encoder::Activation::Half
                }),
                ActivationChoice::Fixed
                | ActivationChoice::Gemma4Nvfp4
                | ActivationChoice::MuseGlimmerToken
                | ActivationChoice::Priced => None,
            };
            (activations, activation)
        };
        let session = NvidiaModelLoad::begin(
            device.raw,
            context.security,
            context.device_incarnation,
            workspace_raw,
            snapshot,
            admitted,
            arena,
        )?;
        self.loads.insert(
            load_raw,
            LoadRecord {
                dev: device.clone(),
                session: Some(session),
                state: LoadState::Loading,
                workspace: workspace_raw,
                card: device.card.clone(),
                security: context.security,
                incarnation: context.device_incarnation,
                source: context.source_operation,
                tensor: None,
                span: None,
                dense_model: None,
                chunked: false,
                state_store: crate::plugin::precision::default_state(),
                prompt_attention: crate::plugin::precision::PromptAttention::Default,
                kv_e4m3: false,
                weight_copy: 0,
                one_budget: false,
                kv_host_store: None,
                kv_disk_store: None,
                disk_directory: None,
                move_pool: None,
                account_cap: None,
                verify_lanes: None,
                offered_word: None,
                attention_accumulate: None,
                exchange_wire: None,
                bf16_activations: activations
                    == crate::plugin::precision::ActivationChoice::Gemma4Nvfp4,
                bf16_activations_required: false,
                activations,
                activation,
                streams,
                streamed: None,
                nano: nano.then(crate::plugin::nano::CudaNanoLoad::default),
            },
        );
        self.workspaces.insert(
            workspace_raw,
            WorkspaceRecord {
                dev: device.clone(),
                policy: *policy,
                limits,
                served_window: window,
                model: None,
                lanes: crate::plugin::placement::layered_kv_lanes(&snapshot.shape)
                    .map_or(0, |lanes| lanes.lanes().len() as u64),
            },
        );
        Ok(ModelLoadWorkspacePairRepr {
            struct_size: std::mem::size_of::<ModelLoadWorkspacePairRepr>(),
            load: ModelLoadHandle::new(load_raw, device.generation),
            workspace: WorkspaceHandle::new(workspace_raw, device.generation),
        })
    }

    fn load_record(
        &mut self,
        device: &ModelDevice,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> NvidiaResult<&mut LoadRecord> {
        Self::admit_context(device, context, function)?;
        Self::fence(device.generation, load.generation())?;
        let record = self
            .loads
            .get_mut(&load.0.raw)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))?;
        if record.security != context.security
            || record.incarnation != context.device_incarnation
            || record.source.endpoint_id != context.source_operation.endpoint_id
            || record.source.parent_incarnation != context.source_operation.parent_incarnation
        {
            return Err(NvidiaRefusal::Identity(
                crate::plugin::error::NvidiaIdentityDefect::SecurityContext,
            ));
        }
        Ok(record)
    }

    /// `write_model_chunk`: a refusal poisons the load and frees its arena.
    pub(crate) fn write_model_chunk(
        &mut self,
        device: &ModelDevice,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        chunk: (u32, u64, &[u8], ContentHashRepr),
    ) -> NvidiaResult<()> {
        let (component, offset, bytes, chunk_hash) = chunk;
        let record = self.load_record(device, load, context, GroupFunction::WriteModelChunk)?;
        if record.state != LoadState::Loading {
            return Err(NvidiaRefusal::ModelLoadPoisoned);
        }
        let workspace_raw = record.workspace;
        let Self {
            loads, workspaces, ..
        } = self;
        let record = loads
            .get_mut(&load.0.raw)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))?;
        let weights = component == tenta_execution_artifact::COMPONENT_WEIGHTS;
        if component != tenta_execution_artifact::COMPONENT_METADATA && record.nano.is_some() {
            let taken = workspaces
                .get(&workspace_raw)
                .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))
                .and_then(|workspace| record.put_nano(workspace, chunk));
            record.chunked = true;
            if taken.is_err() {
                record.session = None;
                record.nano = None;
                record.state = LoadState::Poisoned;
            }
            return taken;
        }
        // a load that places its weights as they arrive cuts its engine at its first weights write
        let cut = if weights && record.streams && record.streamed.is_none() {
            workspaces
                .get(&workspace_raw)
                .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))
                .and_then(|workspace| cut_streamed(record, workspace))
                .map(|streamed| record.streamed = Some(streamed))
        } else {
            Ok(())
        };
        let result = cut.and_then(|()| {
            let session = record
                .session
                .as_mut()
                .ok_or(NvidiaRefusal::ModelLoadPoisoned)?;
            match record.streamed.as_mut() {
                Some(Streamed {
                    cut,
                    placing,
                    names,
                }) if weights => session.write_chunk_into(
                    component,
                    offset,
                    bytes,
                    chunk_hash,
                    Some(&mut |at, run| {
                        placing
                            .write(at, run, &mut |tensor, at, units| match &names[tensor] {
                                Some(name) => cut.fill.place(name, at, units),
                                None => Ok(()),
                            })
                            .map_err(|error| match error {
                                crate::plugin::placing::PlaceError::Refused(refusal) => {
                                    NvidiaRefusal::ModelManifest(refusal.to_string())
                                }
                                crate::plugin::placing::PlaceError::Placer(error) => {
                                    NvidiaRefusal::NotComputed(error.0)
                                }
                            })
                    }),
                ),
                _ => session.write_chunk(component, offset, bytes, chunk_hash),
            }
        });
        record.chunked = true;
        if result.is_err() {
            // the session's arena and the cut engine's buffers are given back at once
            record.session = None;
            record.streamed = None;
            record.state = LoadState::Poisoned;
        }
        result
    }

    /// `seal_model`: the arena is read back into the engine's own layout and the arena freed.
    pub(crate) fn seal_model(
        &mut self,
        device: &ModelDevice,
        load: ModelLoadHandle,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> NvidiaResult<ModelHandle> {
        let generation = device.generation;
        let record = self.load_record(device, load, context, GroupFunction::SealModel)?;
        if record.workspace != workspace.0.raw {
            return Err(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model));
        }
        Self::fence(generation, workspace.generation())?;
        match record.state {
            LoadState::Sealed {
                model,
                released: false,
            } => return Ok(ModelHandle::new(model, generation)),
            LoadState::Sealed { released: true, .. } => {
                return Err(NvidiaRefusal::ModelLoadPoisoned);
            }
            LoadState::Loading => {}
            LoadState::Poisoned | LoadState::Aborted => {
                return Err(NvidiaRefusal::ModelLoadPoisoned);
            }
        }
        let session = record
            .session
            .take()
            .ok_or(NvidiaRefusal::ModelLoadPoisoned)?;
        record.state = LoadState::Poisoned;
        if let Some(nano) = record.nano.take() {
            return self.seal_nano(device, load, session, nano);
        }
        let streamed = record.streamed.take();
        let streams = record.streams;
        let tensor = record.tensor.take();
        let span = record.span.take();
        let dense_model = record.dense_model.take();
        // a tensor group computes its state in f32 (a written lower one was refused with the plan)
        let state_format = if tensor.is_some() {
            crate::emitter::kernels::recurrence::StateFormat::F32
        } else {
            record.state_store
        };
        let wanted = record.prompt_attention;
        let kv_e4m3 = record.kv_e4m3;
        let weight_copy = record.weight_copy;
        let planned_exchange = record.exchange_wire;
        let planned_lanes = record.verify_lanes;
        let planned_offered = record.offered_word;
        let planned_one_budget = record.one_budget;
        let planned_store = record.kv_host_store;
        // the disk tier below the store (ABI 66 role 21), its file in the directory group 46 named
        let stream_waits = record.card.stream_wait_gate().is_ok();
        let planned_disk = match (record.kv_disk_store, record.disk_directory.clone()) {
            (Some((bytes, _)), _) if !stream_waits => {
                eprintln!(
                    "tenta-backend-nvidia kv_disk_store asked={bytes} slots=0 cut=\"the card's copy stream does not \
                     wait on a host word (kv_stage_gate refused)\""
                );
                None
            }
            (Some((bytes, sealed)), Some(directory)) => {
                Some(tenta_pool_runtime::deep_queue::DiskStoreAsk {
                    bytes,
                    sealed,
                    directory,
                })
            }
            (Some((bytes, _)), None) => {
                eprintln!(
                    "tenta-backend-nvidia kv_disk_store asked={bytes} slots=0 cut=\"the load was told no disk \
                     directory (group 46)\""
                );
                None
            }
            (None, _) => None,
        };
        let planned_move_pool = record.move_pool;
        let planned_cap = record.account_cap;
        let planned_accumulate = record.attention_accumulate;
        let planned_activation = record.activation;
        let planned_activations = record.activations;
        let planned_bf16_activations = record.bf16_activations;
        let planned_bf16_activations_required = record.bf16_activations_required;
        let weights = session.arena_bytes();
        // a routed stream group's ranks are held to the weights its placement priced from the manifest
        let stream_tensors =
            (tensor.is_some() && session.runs_stream()).then(|| session.manifest().tensors.clone());
        let card = record.card.clone();
        let workspace_raw = record.workspace;
        if session.is_drafter() {
            let sealed = session.seal_drafter()?;
            let (offset, length) = sealed.image;
            let length = usize::try_from(length).map_err(|_| NvidiaRefusal::TooLarge)?;
            // The pages are written before the driver copies into them (a copy into untouched pages is slow).
            let mut image = Vec::with_capacity(length);
            image.resize(length, 0xA5);
            sealed.arena.read_at(offset, &mut image)?;
            let record = DrafterRecord {
                dev: device.clone(),
                security: sealed.security,
                workspace: workspace_raw,
                shape: sealed.shape,
                image: Some(image),
            };
            drop(sealed.arena);
            let model_raw = self.raw();
            if let Some(workspace) = self.workspaces.get_mut(&workspace_raw) {
                workspace.model = Some(model_raw);
            }
            self.drafters.insert(model_raw, record);
            if let Some(load_record) = self.loads.get_mut(&load.0.raw) {
                load_record.state = LoadState::Sealed {
                    model: model_raw,
                    released: false,
                };
            }
            return Ok(ModelHandle::new(model_raw, generation));
        }
        let mut sealed = session.seal()?;
        if sealed.profile.name == crate::plugin::model_load::NVIDIA_VOICE_PROFILE {
            let (base, length) = sealed.constants_span;
            let mut constants =
                vec![0_u8; usize::try_from(length).map_err(|_| NvidiaRefusal::TooLarge)?];
            sealed.arena.read_at(base, &mut constants)?;
            let voice =
                crate::piper::NvidiaVoice::from_resident(&card, &sealed.metadata, &constants)
                    .map_err(|error| {
                        crate::piper::input_refusal(&error)
                            .unwrap_or(NvidiaRefusal::NotComputed(error.0))
                    })?;
            let facts = *voice.facts();
            let security = sealed.security;
            drop(sealed);
            // the voice holds no seat of its workspace, which the host may release before the voice (its order)
            let model_raw = self.raw();
            self.voices.insert(
                model_raw,
                VoiceRecord {
                    dev: device.clone(),
                    security,
                    voice: std::sync::Arc::new(Mutex::new(voice)),
                    facts,
                },
            );
            if let Some(record) = self.loads.get_mut(&load.0.raw) {
                record.state = LoadState::Sealed {
                    model: model_raw,
                    released: false,
                };
            }
            return Ok(ModelHandle::new(model_raw, generation));
        }
        let plan = SealPlan {
            one_budget: planned_one_budget,
            kv_e4m3,
            lanes: planned_lanes,
            offered: planned_offered,
            accumulate: planned_accumulate,
            mixes: mixes_of(&sealed.metadata),
        };
        let layered = sealed.metadata.gemma4.is_some() || sealed.metadata.muse_glimmer.is_some();
        let rank_lanes = match (&tensor, &dense_model) {
            (Some(cards), Some(model)) if layered => Some((
                crate::tp::layered_group::rank_lanes(model, &sealed.metadata, cards.len())
                    .map_err(|error| NvidiaRefusal::NotComputed(error.0))?,
                tenta_tensor_parallel::residency::layered_slices(&model.shape, cards.len()),
            )),
            _ => None,
        };
        let (limits, pool_budget, scratch_floor) = engine_limits(
            self.workspaces
                .get(&workspace_raw)
                .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))?,
            plan,
            &sealed.shape,
            sealed.profile.name,
            (
                tensor.as_deref(),
                &card,
                rank_lanes.as_ref().map(|(lanes, slices)| (lanes, *slices)),
            ),
        )?;
        // a span by layers and the routed stream's tensor group verify nothing (`stream::span`, `tp::stream_group`): they
        // hold no verify lanes, whether or not the plan named the role, and their effective plan answers `verify-lanes 0`,
        // so the host speculates nothing on them
        let mut limits = limits;
        if span.is_some() || stream_tensors.is_some() {
            limits.verify_lanes = 0;
        }
        let engine = if let Some(stages) = &span {
            // a span by layers (group 23): every stage cut for its range on its card and filled from the host arena
            crate::plugin::span::seal_stream_span(stages, &sealed, (limits, kv_e4m3), state_format)?
        } else if streams {
            // the engine was cut at the first weights write and its weights placed as they arrived
            let Streamed { cut, placing, .. } = streamed.ok_or_else(|| {
                NvidiaRefusal::ModelManifest("the load wrote no weights".to_owned())
            })?;
            placing
                .finish()
                .map_err(|refusal| NvidiaRefusal::ModelManifest(refusal.to_string()))?;
            cut.finished()
                .map_err(|error| NvidiaRefusal::NotComputed(error.0))?
        } else {
            crate::plugin::span::seal_engine(
                &card,
                tensor.as_deref().map(|cards| (cards, dense_model.as_ref())),
                &sealed,
                limits,
                state_format,
                kv_e4m3,
                (
                    planned_one_budget,
                    scratch_floor,
                    weight_copy,
                    planned_bf16_activations,
                ),
                planned_exchange.map(|(wire, _)| wire),
                planned_activation,
                if wanted == crate::plugin::precision::PromptAttention::F32 {
                    crate::encoder::EncoderAttention::F32
                } else {
                    crate::encoder::EncoderAttention::Half
                },
            )?
        };
        // each rank's weights on its card are what the placement priced for it, or the seal is refused by name
        if let (crate::plugin::span::NvidiaResidentEngine::StreamGroup(group), Some(tensors)) =
            (&engine, &stream_tensors)
        {
            crate::plugin::span::stream_group_holds_its_placement(group, &sealed, tensors)?;
        }
        // the ledger names what the engine's weights hold on the card, not the manifest's rows (padded to its tile)
        let weights = match &engine {
            crate::plugin::span::NvidiaResidentEngine::Card(engine) => {
                engine.weights_on_card_bytes()
            }
            crate::plugin::span::NvidiaResidentEngine::Encoder(engine) => {
                engine.weights_on_card_bytes()
            }
            crate::plugin::span::NvidiaResidentEngine::PostNorm(engine) => {
                engine.held_on_card_bytes().0
            }
            crate::plugin::span::NvidiaResidentEngine::Dense(engine) if engine.runs_layered() => {
                engine.held_on_card_bytes().0
            }
            crate::plugin::span::NvidiaResidentEngine::Stream(engine) => {
                engine.held_on_card_bytes().0
            }
            // a group's weights are every rank's, as its rank ledgers answer them
            crate::plugin::span::NvidiaResidentEngine::StreamGroup(group) => group
                .stream_ranks()
                .iter()
                .map(|rank| rank.held_on_card_bytes().0)
                .sum(),
            // a span's weights are every stage's, as its stage ledgers answer them
            crate::plugin::span::NvidiaResidentEngine::StreamSpan(span) => span
                .stages()
                .iter()
                .map(|stage| stage.held_on_card_bytes().0)
                .sum(),
            _ => weights,
        };
        let exchange_wire = engine.exchange_wire();
        // one card exchanges nothing
        if let (Some((wanted, true)), Some(ran)) = (planned_exchange, exchange_wire)
            && ran != wanted
        {
            return Err(NvidiaRefusal::NotComputed(format!(
                "the plan requires the tensor group's exchange as {}, and this group's exchange carries {}",
                wanted.name(),
                ran.name()
            )));
        }
        let shape = sealed.shape;
        let suppressed = std::mem::take(&mut sealed.suppressed);
        drop(sealed);
        let mut engine = engine;
        // The same admitted activation choice that token_int8_echo reports.
        // Required exact selections were refused by muse_glimmer_plan_refusal.
        if let crate::plugin::span::NvidiaResidentEngine::DenseGroup(group) = &mut engine {
            group.set_muse_prompt_precision(planned_activations);
        }
        // **the model's suppressed tokens** (ABI 85): every engine that answers rows of the model's vocabulary masks them
        // out of each row its head answers, before any pick reads one
        {
            use crate::plugin::span::NvidiaResidentEngine as Resident;
            let vocabulary = shape.vocabulary;
            let set = match &mut engine {
                Resident::Card(hybrid) => hybrid.set_suppressed(&suppressed, 0),
                Resident::Dense(dense) => dense.set_suppressed(&suppressed, vocabulary),
                Resident::Stream(stream) => stream.set_suppressed(&suppressed, vocabulary),
                Resident::StreamSpan(span) => span.set_suppressed(&suppressed, vocabulary),
                Resident::StreamGroup(group) => group.set_suppressed(&suppressed, vocabulary),
                Resident::Group(group) => group.set_suppressed(&suppressed),
                Resident::DenseGroup(group) => group.set_suppressed(&suppressed, vocabulary),
                Resident::Encoder(_)
                | Resident::PostNorm(_)
                | Resident::Whisper(_)
                | Resident::VoxCpm2(_)
                // its engine masks them itself
                | Resident::Nano(_)
                | Resident::Vision(_) => Ok(()),
            };
            set.map_err(|error| NvidiaRefusal::NotComputed(error.0))?;
        }
        // The half-probability prompt attention is the default (owner decision of 2026-10-30); an engine without it
        // (a head width, a span, an E4M3 cache on a tensor rank) keeps the f32-probability one unless the plan
        // required half precision. What runs is what the effective plan reports.
        let mut half_prompt = false;
        let always_half = match &engine {
            crate::plugin::span::NvidiaResidentEngine::Dense(dense) => dense.has_flash_decode(),
            crate::plugin::span::NvidiaResidentEngine::Card(hybrid) => {
                hybrid.half_prompt_attention()
            }
            crate::plugin::span::NvidiaResidentEngine::Group(group) => {
                group.half_prompt_attention()
            }
            crate::plugin::span::NvidiaResidentEngine::DenseGroup(group) => {
                group.half_prompt_attention()
            }
            // the routed stream's QSA attention is the half-probability one at every length, on a card, a span and a group
            crate::plugin::span::NvidiaResidentEngine::Stream(_)
            | crate::plugin::span::NvidiaResidentEngine::StreamSpan(_)
            | crate::plugin::span::NvidiaResidentEngine::StreamGroup(_) => true,
            _ => false,
        };
        if wanted == crate::plugin::precision::PromptAttention::F32 && always_half {
            return Err(NvidiaRefusal::NotComputed(
                "the f32 prompt attention is not computed: every row takes the decode attention's order".to_owned(),
            ));
        }
        if wanted != crate::plugin::precision::PromptAttention::F32 {
            let required = wanted == crate::plugin::precision::PromptAttention::Half;
            let turned_on = match &mut engine {
                crate::plugin::span::NvidiaResidentEngine::Dense(dense) => dense
                    .set_half_prompt_attention(true)
                    .map_err(|error| error.0),
                crate::plugin::span::NvidiaResidentEngine::Card(hybrid) => hybrid
                    .set_half_prompt_attention(true)
                    .map_err(|error| error.0),
                crate::plugin::span::NvidiaResidentEngine::Group(group) => group
                    .set_half_prompt_attention(true)
                    .or_else(|error| {
                        // ranks turned on before the refusing one go back to the exact attention
                        group.set_half_prompt_attention(false)?;
                        Err(error)
                    })
                    .map_err(|error| error.0),
                // every rank or none ([`crate::tp::TensorGroup::set_half_prompt_attention`])
                crate::plugin::span::NvidiaResidentEngine::DenseGroup(group) => group
                    .set_half_prompt_attention(true)
                    .map_err(|error| error.0),
                crate::plugin::span::NvidiaResidentEngine::Stream(_)
                | crate::plugin::span::NvidiaResidentEngine::StreamSpan(_)
                | crate::plugin::span::NvidiaResidentEngine::StreamGroup(_) => Ok(()),
                crate::plugin::span::NvidiaResidentEngine::Encoder(encoder) => {
                    if encoder.attention() == crate::encoder::EncoderAttention::Half {
                        Ok(())
                    } else {
                        Err("the half-precision attention is built for head widths 64, 80, 128, 256 and 512"
                            .to_owned())
                    }
                }
                _ => Err(
                    "the half-precision prompt attention is built for the dense engine, the hybrid engine on one card, a tensor group and the encoders"
                        .to_owned(),
                ),
            };
            match turned_on {
                Ok(()) => half_prompt = true,
                Err(why) if required => return Err(NvidiaRefusal::NotComputed(why)),
                Err(_) => {}
            }
        }
        let tower = matches!(
            &engine,
            crate::plugin::span::NvidiaResidentEngine::Vision(_)
        );
        // the width the split attention kernels accumulate in: the plan's, else the architecture's rule
        let accumulate = match &engine {
            crate::plugin::span::NvidiaResidentEngine::Dense(dense) => dense.split_accumulate(),
            crate::plugin::span::NvidiaResidentEngine::Card(hybrid) => hybrid.split_accumulate(),
            crate::plugin::span::NvidiaResidentEngine::Group(group) => group.split_accumulate(),
            crate::plugin::span::NvidiaResidentEngine::DenseGroup(group) => {
                group.split_accumulate()
            }
            crate::plugin::span::NvidiaResidentEngine::Stream(stream) => stream.split_accumulate(),
            crate::plugin::span::NvidiaResidentEngine::StreamSpan(span) => span.split_accumulate(),
            crate::plugin::span::NvidiaResidentEngine::StreamGroup(group) => {
                group.stream_split_accumulate()
            }
            _ => None,
        };
        if let Some((width, true)) = planned_accumulate
            && accumulate != Some(width)
        {
            return Err(NvidiaRefusal::NotComputed(
                "the plan requires the attention's accumulation width, which this engine's attention does not compute"
                    .to_owned(),
            ));
        }
        let activation = match &engine {
            crate::plugin::span::NvidiaResidentEngine::Encoder(encoder) => {
                Some(encoder.activation())
            }
            _ => None,
        };
        // **what the load copied, never what the plan asked** (plan role 26): the effective plan echoes it, and a plan that
        // requires the layers' copy (the operator's `q8-copy`) of a release that keeps no `BF16` layer matrix is refused
        let (copied, bf16_activations) = match &engine {
            crate::plugin::span::NvidiaResidentEngine::Dense(dense) => {
                (dense.weight_copied(), dense.bf16_activations())
            }
            _ => (0, false),
        };
        let layers = tenta_device::plugin::repr::precision_role::WEIGHT_COPY_LAYER_MATRICES;
        if weight_copy & layers != 0 && copied & layers == 0 {
            return Err(NvidiaRefusal::NotComputed(
                "the plan requires the layers' load-time Q8_0 copy (plan role 26), and this model's program holds no \
                 BF16 layer matrix to copy"
                    .to_owned(),
            ));
        }
        if planned_bf16_activations_required && !bf16_activations {
            return Err(NvidiaRefusal::NotComputed(
                "the plan requires BF16 intermediate activations (prompt-activation), and this sealed program does not \
                 compute them"
                    .to_owned(),
            ));
        }
        let reuse_grid = StepEngine::prompt_cut_grid(&engine);
        // the host's prompt word of one seat, what a ring pool's rings are cut for
        let word_rows = self
            .workspaces
            .get(&workspace_raw)
            .map_or(placement::NVIDIA_PROMPT_PASS, |workspace| {
                workspace.policy.prefill_chunk_tokens
            });
        let (served, taken_store) = crate::plugin::span::served_for_seal(
            engine,
            &shape,
            (&limits, (word_rows, planned_offered)),
            pool_budget,
            planned_store.map(|granted| (granted, kv_e4m3)),
            planned_cap,
            planned_disk.as_ref(),
        )?;
        let opened_disk = served.disk_tier();
        let names_verify_lanes = served.holds_verify_lanes() || planned_lanes == Some(0);
        let model_raw = self.raw();
        let security = self
            .loads
            .get(&load.0.raw)
            .map(|r| r.security)
            .unwrap_or(device.security);
        let mut prompt_pass = placement::NVIDIA_PROMPT_PASS;
        if let Some(workspace) = self.workspaces.get_mut(&workspace_raw) {
            workspace.model = Some(model_raw);
            workspace.limits.pool_blocks = limits.pool_blocks;
            prompt_pass = workspace.policy.prefill_chunk_tokens;
        }
        self.models.insert(
            model_raw,
            ModelRecord {
                dev: device.clone(),
                shape,
                limits,
                weights,
                served: ServedCell::new(served),
                workspace: workspace_raw,
                security,
                state: state_format,
                half_prompt,
                kv_e4m3,
                weight_copy: copied,
                one_budget: planned_one_budget,
                kv_host_store: taken_store,
                kv_disk_store: opened_disk,
                names_verify_lanes,
                move_pool: planned_move_pool,
                account_cap: planned_cap,
                exchange_wire,
                tower,
                activation,
                activations: planned_activations,
                bf16_activations,
                accumulate: accumulate.map(|width| {
                    (
                        width,
                        crate::engine::target_of(&card).map_or(0, |target| {
                            crate::emitter::kernels::paged_flash_decode::flash_split_rule(target)
                                .split_blocks
                        }),
                    )
                }),
                prompt_pass: crate::plugin::precision::PromptPassAnswer {
                    pass: prompt_pass,
                    reuse_grid,
                    offered: planned_offered.unwrap_or(0),
                },
                nano: None,
            },
        );
        if let Some(record) = self.loads.get_mut(&load.0.raw) {
            record.state = LoadState::Sealed {
                model: model_raw,
                released: false,
            };
        }
        Ok(ModelHandle::new(model_raw, generation))
    }

    /// [`Self::seal_model`] of NemoChonk Nano: its upload binds the engine of its seats.
    fn seal_nano(
        &mut self,
        device: &ModelDevice,
        load: ModelLoadHandle,
        session: NvidiaModelLoad<DeviceArena>,
        nano: crate::plugin::nano::CudaNanoLoad,
    ) -> NvidiaResult<ModelHandle> {
        let record = self
            .loads
            .get(&load.0.raw)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))?;
        let (workspace_raw, security) = (record.workspace, record.security);
        let (one_budget, account_cap) = (record.one_budget, record.account_cap);
        let lanes = record.verify_lanes;
        let workspace = self
            .workspaces
            .get(&workspace_raw)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))?;
        let (mut limits, policy) = (workspace.limits, workspace.policy);
        limits.verify_lanes = crate::engine::honoured_verify_lanes(
            limits.seats,
            lanes.map(|lanes| usize::try_from(lanes).unwrap_or(usize::MAX)),
        );
        // the pool kind and the plan's accounting are one statement (ABI 50)
        if one_budget != (policy.pool_kind == WorkspacePolicyRepr::POOL_ONE_BUDGET) {
            return Err(NvidiaRefusal::NotComputed(
                "the plan's pool-accounting (role 18) and the workspace's pool kind name different accountings"
                    .to_owned(),
            ));
        }
        let shape = crate::plugin::nano::engine_shape(&session.snapshot().shape)?;
        let suppressed = session.snapshot().shape.suppressed;
        let copied = nano.copies_spans();
        let engine = nano.finish(session.manifest(), &limits, suppressed.ids())?;
        // a span's own words answer its later stages
        let held = *engine
            .held()
            .first()
            .ok_or(NvidiaRefusal::ModelLoadPoisoned)?;
        let (served, _) = crate::plugin::span::served_for_seal(
            NvidiaResidentEngine::Nano(Box::new(engine)),
            &shape,
            (&limits, (policy.prefill_chunk_tokens, None)),
            one_budget.then_some(policy.pool_value),
            None,
            account_cap,
            None,
        )?;
        let model_raw = self.raw();
        if let Some(workspace) = self.workspaces.get_mut(&workspace_raw) {
            workspace.model = Some(model_raw);
        }
        self.models.insert(
            model_raw,
            ModelRecord {
                dev: device.clone(),
                shape,
                limits,
                weights: held.weights,
                served: ServedCell::new(served),
                workspace: workspace_raw,
                security,
                state: crate::emitter::kernels::recurrence::StateFormat::F32,
                half_prompt: false,
                kv_e4m3: true,
                // what the load copied, never what the plan asked, as every other model's record says
                weight_copy: if copied {
                    tenta_device::plugin::repr::precision_role::WEIGHT_COPY_PROMPT
                } else {
                    0
                },
                one_budget,
                kv_host_store: None,
                kv_disk_store: None,
                names_verify_lanes: true,
                move_pool: None,
                account_cap,
                exchange_wire: None,
                tower: false,
                activation: None,
                activations: crate::plugin::precision::ActivationChoice::Fixed,
                bf16_activations: false,
                accumulate: None,
                prompt_pass: crate::plugin::precision::PromptPassAnswer {
                    pass: policy.prefill_chunk_tokens,
                    reuse_grid: 0,
                    offered: held.run_rows,
                },
                nano: Some(held),
            },
        );
        if let Some(record) = self.loads.get_mut(&load.0.raw) {
            record.state = LoadState::Sealed {
                model: model_raw,
                released: false,
            };
        }
        Ok(ModelHandle::new(model_raw, device.generation))
    }

    /// `span_tensor` (group 25): the load runs as a tensor group over the ranks' cards, declared once, before its
    /// first chunk; a refusal changes nothing.
    pub(crate) fn span_tensor(
        &mut self,
        device: &ModelDevice,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        ranks: &[ModelDevice],
    ) -> NvidiaResult<()> {
        let record = self.load_record(device, load, context, GroupFunction::SpanTensor)?;
        if record.state != LoadState::Loading
            || record.chunked
            || record.tensor.is_some()
            || record.span.is_some()
        {
            return Err(NvidiaRefusal::NotComputed(
                "a span after the load's first chunk, a second span, or a tensor group beside a span by layers"
                    .to_owned(),
            ));
        }
        let session = record
            .session
            .as_ref()
            .ok_or(NvidiaRefusal::ModelLoadPoisoned)?;
        // its upload writes every rank's card as the chunks arrive
        if let Some(nano) = record.nano.as_mut() {
            if nano.spans() {
                return Err(NvidiaRefusal::NotComputed(
                    "a second span of a NemoChonk Nano load".to_owned(),
                ));
            }
            let ranks = crate::plugin::span::admit_ranks(device, ranks)?;
            let cards = ranks.len();
            nano.share(session.manifest(), ranks)?;
            let workspace = record.workspace;
            if let Some(workspace) = self.workspaces.get_mut(&workspace) {
                let (limits, policy) = (&mut workspace.limits, &workspace.policy);
                limits.pool_blocks = crate::plugin::nano::group_pool_blocks(limits, policy, cards);
            }
            return Ok(());
        }
        // Gemma 4's and Muse Glimmer's programs are the dense engine's: their groups cut their ranks by the same residency
        // model of the manifest
        let dense = session.runs_dense() || session.runs_gemma4() || session.runs_muse_glimmer();
        // the routed stream's group cuts its K-quant experts whole (design A): no K-quant row is split
        crate::plugin::span::admit_weights(
            session.has_k_quant_weights(),
            dense || session.runs_stream(),
        )?;
        if session.runs_stream() && record.kv_host_store.is_some() {
            return Err(NvidiaRefusal::NotComputed(
                placement::STREAM_SPREAD_NO_HOST_STORE.to_owned(),
            ));
        }
        let dense_model = dense.then(|| session.dense_shard_model()).transpose()?;
        let tensor = crate::plugin::span::admit_ranks(device, ranks)?;
        if record.bf16_activations_required {
            return Err(NvidiaRefusal::NotComputed(
                "BF16 intermediate activations run on one card; a tensor group keeps f32 activations"
                    .to_owned(),
            ));
        }
        // a tensor group's ranks read their shards whole: the load takes a whole arena in host memory
        if record.streams {
            let session = record
                .session
                .as_mut()
                .ok_or(NvidiaRefusal::ModelLoadPoisoned)?;
            session.replace_arena(DeviceArena::Host(host_arena(session.arena_bytes())?))?;
            record.streams = false;
        }
        record.bf16_activations = false;
        record.tensor = Some(tensor);
        record.dense_model = dense_model;
        Ok(())
    }

    /// `span_model` (group 23): the load runs as a span of layer stages over the stages' cards, declared once, before its
    /// first chunk; the routed stream engine and NemoChonk Nano run one. A refusal changes nothing.
    pub(crate) fn span_model(
        &mut self,
        device: &ModelDevice,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        stages: &[(ModelDevice, u32)],
    ) -> NvidiaResult<()> {
        let record = self.load_record(device, load, context, GroupFunction::SpanModel)?;
        if record.state != LoadState::Loading
            || record.chunked
            || record.tensor.is_some()
            || record.span.is_some()
            || record
                .nano
                .as_ref()
                .is_some_and(crate::plugin::nano::CudaNanoLoad::spans)
        {
            return Err(NvidiaRefusal::NotComputed(
                "a span after the load's first chunk, a second span, or a span beside a tensor group".to_owned(),
            ));
        }
        let session = record
            .session
            .as_ref()
            .ok_or(NvidiaRefusal::ModelLoadPoisoned)?;
        if !session.runs_stream() && !session.runs_nano() {
            return Err(NvidiaRefusal::NotComputed(
                "a span of layer stages: the routed stream engine (qwen4-exp) and NemoChonk Nano run one; every other \
                 model splits by heads across cards (span_tensor)"
                    .to_owned(),
            ));
        }
        let span = crate::plugin::span::admit_stages(device, stages)?;
        if record.kv_host_store.is_some() {
            return Err(NvidiaRefusal::NotComputed(
                placement::STREAM_SPREAD_NO_HOST_STORE.to_owned(),
            ));
        }
        if record.one_budget {
            return Err(NvidiaRefusal::NotComputed(
                "a span by layers runs outside the one byte budget (a counted exception, as a tensor group)"
                    .to_owned(),
            ));
        }
        // its upload writes every stage's card as the chunks arrive
        if let Some(nano) = record.nano.as_mut() {
            return nano.spread(&span);
        }
        // the stages read their layers whole from the load: a whole arena in host memory
        if record.streams {
            let session = record
                .session
                .as_mut()
                .ok_or(NvidiaRefusal::ModelLoadPoisoned)?;
            session.replace_arena(DeviceArena::Host(host_arena(session.arena_bytes())?))?;
            record.streams = false;
        }
        record.span = Some(span);
        Ok(())
    }

    /// **`set_disk_directory` (group 46)**: the directory the load makes its own unnamed disk files in (the key/value
    /// disk tier below its host store, plan role 21), set between `begin_model_load` and the first chunk, once; a
    /// refusal changes nothing.
    pub(crate) fn set_disk_directory(
        &mut self,
        device: &ModelDevice,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        directory: std::path::PathBuf,
    ) -> NvidiaResult<()> {
        let record = self.load_record(device, load, context, GroupFunction::SetDiskDirectory)?;
        if record.state != LoadState::Loading || record.chunked {
            return Err(NvidiaRefusal::LifecycleOutOfOrder);
        }
        if record.disk_directory.is_some() {
            return Err(NvidiaRefusal::InvalidCall(
                "the disk directory: a load is told its directory once",
            ));
        }
        record.disk_directory = Some(directory);
        Ok(())
    }

    /// `abort_model_load`.
    pub(crate) fn abort_model_load(
        &mut self,
        device: &ModelDevice,
        load: ModelLoadHandle,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> NvidiaResult<()> {
        let record = self.load_record(device, load, context, GroupFunction::AbortModelLoad)?;
        if record.workspace != workspace.0.raw {
            return Err(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model));
        }
        if matches!(record.state, LoadState::Sealed { .. }) {
            return Err(NvidiaRefusal::ModelLoadPoisoned);
        }
        // the session's arena and a streamed load's cut engine, every buffer it placed, go back now
        record.session = None;
        record.streamed = None;
        record.state = LoadState::Aborted;
        Ok(())
    }

    /// **`set_precision_plan`**: the plan of a load, resolved; the recurrent state's storage it names is kept for the
    /// seal. Between `begin_model_load` and the first chunk. `Ok(Err(why))` is a required entry not computed, with
    /// nothing changed.
    pub(crate) fn set_precision_plan(
        &mut self,
        device: &ModelDevice,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    ) -> NvidiaResult<Result<Vec<tenta_device::plugin::repr::PrecisionRoleRepr>, String>> {
        let record = self.load_record(device, load, context, GroupFunction::SetPrecisionPlan)?;
        if record.chunked || !matches!(record.state, LoadState::Loading) {
            return Err(NvidiaRefusal::LifecycleOutOfOrder);
        }
        if let Some(nano) = record.nano.as_mut() {
            let target = Some(record.card.info().compute_capability);
            let session = record
                .session
                .as_ref()
                .ok_or(NvidiaRefusal::ModelLoadPoisoned)?;
            let answers = match nano.resolve(session.manifest(), plan, target) {
                Ok(answers) => answers,
                Err(why) => return Ok(Err(why)),
            };
            nano.plan(&answers);
            record.verify_lanes = crate::plugin::precision::verify_lanes(&answers);
            record.one_budget = crate::plugin::precision::one_budget(plan);
            record.account_cap = crate::plugin::precision::account_cap(plan);
            return Ok(Ok(answers));
        }
        // **Gemma 4's program takes no disk tier below the card, and an E4M3 cache on a card the backend builds** (ADR-0016
        // amendment of 2026-12-02; the coordinator's ruling of 2026-12-03 on role 21; the host store, role 19, taken since
        // 2026-12-08; the E4M3 pool, ADR-0050 amendment of 2026-12-15): a plan naming another is refused by name, nothing
        // changed
        let codes_built = crate::engine::target_of(&record.card).is_ok();
        if record
            .session
            .as_ref()
            .is_some_and(NvidiaModelLoad::runs_gemma4)
            && let Some(why) = placement::gemma4_plan_refusal(plan, codes_built)
        {
            return Ok(Err(why.to_owned()));
        }
        // **the stream engine takes no disk tier below the card** (its host store, role 19, is read in place): a plan
        // naming one is refused by name, nothing changed
        if record
            .session
            .as_ref()
            .is_some_and(NvidiaModelLoad::runs_stream)
            && let Some(why) = placement::stream_plan_refusal(
                plan,
                record.tensor.is_some() || record.span.is_some(),
            )
        {
            return Ok(Err(why.to_owned()));
        }
        // **Muse Glimmer's one road** (TF-P02-141, phase A): the exact road, an E4M3 cache and a store below the card are
        // refused by name, nothing changed
        if record
            .session
            .as_ref()
            .is_some_and(NvidiaModelLoad::runs_muse_glimmer)
            && let Some(why) = placement::muse_glimmer_plan_refusal(plan)
        {
            return Ok(Err(why.to_owned()));
        }
        // **the products of Nano's tower are the INT8 ones**: the exact prompt is refused by name, nothing changed
        if record
            .session
            .as_ref()
            .is_some_and(NvidiaModelLoad::runs_nano_tower)
            && let Some(why) = placement::nano_tower_plan_refusal(plan)
        {
            return Ok(Err(why.to_owned()));
        }
        // **VoxCPM2's one GPU road** (ADR-0050 amendment of 2026-12-18): the exact road is refused by name, and so is a
        // pool outside the one byte budget (its seats' keys, values and stream records are records of P), nothing changed
        if record
            .session
            .as_ref()
            .is_some_and(NvidiaModelLoad::runs_voxcpm2)
            && let Some(why) = placement::voxcpm2_plan_refusal(plan)
        {
            return Ok(Err(why.to_owned()));
        }
        let (state, mut answers) = match crate::plugin::precision::resolve(
            plan,
            crate::plugin::precision::flash_attention(&record.card),
            record.activations,
        ) {
            Ok(resolved) => resolved,
            Err(why) => return Ok(Err(why)),
        };
        if record
            .session
            .as_ref()
            .is_some_and(NvidiaModelLoad::runs_gemma4)
        {
            placement::gemma4_cache_falls_back(plan, &mut answers, codes_built);
        }
        if record
            .session
            .as_ref()
            .is_some_and(NvidiaModelLoad::runs_voxcpm2)
        {
            placement::voxcpm2_cache_falls_back(plan, &mut answers);
        }
        // a preferred E4M3 cache is answered half precision: Muse Glimmer's pool holds no codes
        if record
            .session
            .as_ref()
            .is_some_and(NvidiaModelLoad::runs_muse_glimmer)
        {
            placement::gemma4_cache_falls_back(plan, &mut answers, false);
        }
        // a tensor group takes the default state, which for it is f32; a written lower one is refused
        let state = if record.tensor.is_some() && !crate::plugin::precision::state_written(plan) {
            crate::emitter::kernels::recurrence::StateFormat::F32
        } else {
            state
        };
        if record.tensor.is_some() && state != crate::emitter::kernels::recurrence::StateFormat::F32
        {
            return Ok(Err(
                "a tensor group keeps the recurrent state exact (its ranks compute the state in f32)".to_owned(),
            ));
        }
        let one_budget = crate::plugin::precision::one_budget(plan);
        if one_budget && record.span.is_some() {
            return Ok(Err(
                "a span by layers runs outside the one byte budget (a counted exception, as a tensor group)"
                    .to_owned(),
            ));
        }
        if one_budget && record.tensor.is_some() && record.nano.is_none() {
            return Ok(Err(
                "a tensor group runs under the one byte budget for NemoChonk Nano alone".to_owned(),
            ));
        }
        // **a key/value disk tier lies below the one byte budget's host store** (ABI 66 role 21): asked of a plan
        // without the one budget it is refused, with no effect
        let kv_disk_store = crate::plugin::precision::kv_disk_store_of(plan);
        if kv_disk_store.is_some() && !one_budget {
            return Ok(Err(
                "the plan names a key/value disk store (kv-disk-store) for a pool that is not under the one byte \
                 budget (pool-accounting)"
                    .to_owned(),
            ));
        }
        let bf16_choice = match record.activations {
            crate::plugin::precision::ActivationChoice::Gemma4Nvfp4 => {
                let (enabled, required) =
                    crate::plugin::precision::gemma4_bf16_activations(plan, &answers);
                if required && record.tensor.is_some() {
                    return Ok(Err(
                        "BF16 intermediate activations run on one card; a tensor group keeps f32 activations"
                            .to_owned(),
                    ));
                }
                Some((enabled && record.tensor.is_none(), required))
            }
            _ => None,
        };
        // Every conflict is validated above before any field on `record` is mutated.
        record.state_store = state;
        record.one_budget = one_budget;
        record.kv_host_store = crate::plugin::precision::kv_host_store(plan);
        record.kv_disk_store = kv_disk_store;
        record.move_pool = crate::plugin::precision::move_pool(plan);
        record.account_cap = crate::plugin::precision::account_cap(plan);
        record.verify_lanes = crate::plugin::precision::verify_lanes(plan);
        record.offered_word = crate::plugin::precision::offered_prompt_word(plan);
        record.attention_accumulate =
            crate::plugin::precision::attention_accumulate(plan, &answers);
        // only an entry the answers honoured is a request the engine will run
        record.prompt_attention = crate::plugin::precision::prompt_attention(plan, &answers);
        record.exchange_wire = crate::plugin::precision::exchange_wish(plan, &answers);
        match record.activations {
            crate::plugin::precision::ActivationChoice::Encoder { integer } => {
                record.activation = Some(crate::plugin::precision::encoder_activation(
                    plan, &answers, integer,
                ));
            }
            crate::plugin::precision::ActivationChoice::Gemma4Nvfp4 => {
                if let Some((enabled, required)) = bf16_choice {
                    record.bf16_activations = enabled;
                    record.bf16_activations_required = required;
                }
            }
            crate::plugin::precision::ActivationChoice::Fixed
            | crate::plugin::precision::ActivationChoice::MuseGlimmerToken
            | crate::plugin::precision::ActivationChoice::Priced => {}
        }
        record.weight_copy = crate::plugin::precision::weight_copy(plan, &answers);
        record.kv_e4m3 = crate::plugin::precision::kv_e4m3(plan)
            && answers.iter().zip(plan).all(|(answer, entry)| {
                entry.encoding != crate::plugin::precision::PLAN_E4M3 || answer.honoured()
            });
        Ok(Ok(answers))
    }

    /// **`get_precision_plan`**: a sealed model's effective plan.
    pub(crate) fn precision_plan(
        &mut self,
        device: &ModelDevice,
        seat: &SeatContextRepr,
    ) -> NvidiaResult<Vec<tenta_device::plugin::repr::PrecisionRoleRepr>> {
        let record = self.seat_model(device, seat, GroupFunction::GetPrecisionPlan)?;
        let mut plan = crate::plugin::precision::effective(
            record.state,
            record.half_prompt,
            record.limits.verify_lanes,
            record.kv_e4m3,
            (record.one_budget, record.kv_host_store, record.move_pool),
            record.kv_disk_store,
            record.exchange_wire,
            record.activation,
            record.accumulate,
            record.prompt_pass,
        );
        // Muse Glimmer's per-token INT8 road, the only one its program runs (ADR-0050 amendment of 2026-12-19)
        crate::plugin::precision::token_int8_echo(record.activations, &mut plan);
        // an engine that holds no verify lanes names none (its runs need none, and the host limits no round to them),
        // unless the plan wrote none itself
        if !record.names_verify_lanes {
            plan.retain(|entry| {
                entry.role != tenta_device::plugin::repr::precision_role::VERIFY_LANES
            });
        }
        // a role the card does not list is no row of its plan (role 21 on a one-memory card)
        if !crate::plugin::precision::lists_kv_disk_store(
            record.dev.card.stream_wait_gate().is_ok(),
        ) {
            plan.retain(|entry| {
                entry.role != tenta_device::plugin::repr::precision_role::KV_DISK_STORE
            });
        }
        // Gemma 4 NVFP4's BF16 intermediate activation road (ADR-0050 amendment of 2026-12-13) is echoed in
        // `prompt-activation` so the host reports `prompt=bf16` (and `prompt=exact` under `--prompt-precision exact`)
        if record.bf16_activations
            && let Some(entry) = plan.iter_mut().find(|entry| {
                entry.role == tenta_device::plugin::repr::precision_role::PROMPT_ACTIVATION
            })
        {
            entry.encoding = crate::plugin::precision::PLAN_BF16;
        }
        // Nano's INT8 prompt products and the 16-bit codes of its decode rows (both ADR-0050 amendments of 2026-12-23) are
        // echoed the same way
        if let Some(nano) = record.nano {
            use crate::plugin::precision::{PLAN_INT16, PLAN_Q8_BLOCKS};
            use tenta_device::plugin::repr::precision_role::{
                DECODE_ACTIVATION, PROMPT_ACTIVATION,
            };
            for (role, coded, encoding) in [
                (PROMPT_ACTIVATION, nano.coded_prompt, PLAN_Q8_BLOCKS),
                (DECODE_ACTIVATION, nano.coded_turns, PLAN_INT16),
            ] {
                let entry = plan.iter_mut().find(|entry| coded && entry.role == role);
                if let Some(entry) = entry {
                    entry.encoding = encoding;
                }
            }
        }
        // the load-time `Q8_0` copy the load honoured (role 26) is echoed with its scope, so the host reads what the
        // sealed model computes (the operator's `q8-copy` names the layers' copy a lossy decode)
        if record.weight_copy != 0
            && let Some(entry) = plan
                .iter_mut()
                .find(|entry| entry.role == tenta_device::plugin::repr::precision_role::WEIGHT_COPY)
        {
            entry.encoding = crate::plugin::precision::PLAN_Q8_BLOCKS;
            let from = match record.weight_copy {
                tenta_device::plugin::repr::precision_role::WEIGHT_COPY_PROMPT => {
                    crate::plugin::precision::PLAN_Q8_BLOCKS
                }
                _ => crate::plugin::precision::PLAN_BF16,
            };
            entry.parameters = [u64::from(from), record.weight_copy, 0, 0];
        }
        // the account cap the plan named (ABI 52) is echoed beside the accounting
        if let Some(cap) = record.account_cap
            && let Some(entry) = plan.iter_mut().find(|entry| {
                entry.role == tenta_device::plugin::repr::precision_role::POOL_ACCOUNTING
                    && entry.parameters[0] == 1
            })
        {
            entry.parameters[1] = cap;
        }
        Ok(plan)
    }

    /// `release_model`: the model forgotten; a served model's cell is answered for the caller to
    /// [`ServedCell::retire`] once the map lock is dropped, which gives the engine, its weights and its pool back.
    pub(crate) fn release_model(
        &mut self,
        device: &ModelDevice,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> NvidiaResult<Option<SharedServed>> {
        Self::admit_context(device, context, GroupFunction::ReleaseModel)?;
        Self::fence(device.generation, model.generation())?;
        let mut retired = None;
        if self.drafters.contains_key(&model.0.raw) {
            // A drafter a target still holds stays.
            if let Some((target, _)) = self
                .drafter_links
                .iter()
                .find(|(_, lent)| **lent == model.0.raw)
            {
                return Err(NvidiaRefusal::DrafterLent { target: *target });
            }
            self.drafters.remove(&model.0.raw);
        } else if self.voices.remove(&model.0.raw).is_some() {
            // the engine and its buffers go with the last holder of its cell (a word running on it keeps it)
        } else if let Some(record) = self.models.remove(&model.0.raw) {
            retired = Some(record.served);
            self.drafter_links.remove(&model.0.raw);
            self.forget_pairing(model.0.raw);
        } else {
            return Err(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model));
        }
        self.bindings.forget_model(model.0.raw);
        for record in self.loads.values_mut() {
            if let LoadState::Sealed { model: m, released } = &mut record.state
                && *m == model.0.raw
            {
                *released = true;
            }
        }
        for workspace in self.workspaces.values_mut() {
            if workspace.model == Some(model.0.raw) {
                workspace.model = None;
            }
        }
        Ok(retired)
    }

    /// **The voice a group 34 word names** (ABI 35): the context admitted for `function` on the voice's device, the
    /// handle's generation fenced and the envelope the voice was sealed under held. A sealed model that is not a voice is
    /// refused `INVALID` by name.
    pub(crate) fn voice(
        &self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> NvidiaResult<VoiceCell> {
        let Some(record) = self.voices.get(&model.0.raw) else {
            // a model or a drafter: its device is known, and this refusal is that device's, once the caller is
            // admitted to it (a stale or a foreign-context caller never writes that card's record)
            if let Some(dev) = self
                .models
                .get(&model.0.raw)
                .map(|r| &r.dev)
                .or_else(|| self.drafters.get(&model.0.raw).map(|r| &r.dev))
            {
                Self::admit_context(dev, context, function)?;
                Self::fence(dev.generation, model.generation())?;
                crate::plugin::reason::set_current(dev.raw);
                return Err(NvidiaRefusal::NotComputed(
                    "the model is not a voice: group 34 runs a sealed piper-vits model".to_owned(),
                ));
            }
            return Err(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model));
        };
        Self::admit_context(&record.dev, context, function)?;
        Self::fence(record.dev.generation, model.generation())?;
        if record.security != context.security {
            return Err(NvidiaRefusal::Identity(
                crate::plugin::error::NvidiaIdentityDefect::SecurityContext,
            ));
        }
        // the word has resolved its device and its caller is admitted to it: its refusals are that device's
        // (group 39). Not before: a stale or a foreign-context caller never writes that card's record
        crate::plugin::reason::set_current(record.dev.raw);
        Ok((std::sync::Arc::clone(&record.voice), record.facts))
    }

    /// **The served model `model` names, under its load context** (group 51's model words): admitted to its device and
    /// its incarnation and held to its security context, its refusals then that device's (group 39).
    pub(crate) fn model_served(
        &self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> NvidiaResult<SharedServed> {
        let record = self
            .models
            .get(&model.0.raw)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))?;
        Self::admit_context(&record.dev, context, function)?;
        Self::fence(record.dev.generation, model.generation())?;
        if record.security != context.security {
            return Err(NvidiaRefusal::Identity(
                crate::plugin::error::NvidiaIdentityDefect::SecurityContext,
            ));
        }
        crate::plugin::reason::set_current(record.dev.raw);
        Ok(record.served.clone())
    }

    /// `attach_workspace`: one workspace a model, the one its load cut.
    pub(crate) fn attach_workspace(&mut self) -> NvidiaResult<WorkspaceHandle> {
        Err(NvidiaRefusal::NotComputed(
            "a second workspace on a resident model: this engine cuts one pool with its load"
                .to_owned(),
        ))
    }

    /// `get_workspace_capacity`, with the cell of the model sealed on the workspace: the caller narrows the window by it
    /// ([`served_window_of`]) once the map's lock is dropped, as every model's lock is taken.
    pub(crate) fn workspace_capacity(
        &self,
        device: &ModelDevice,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> NvidiaResult<(WorkspaceCapacityRepr, Option<SharedServed>)> {
        Self::admit_context(device, context, GroupFunction::GetWorkspaceCapacity)?;
        Self::fence(device.generation, workspace.generation())?;
        let record = self
            .workspaces
            .get(&workspace.0.raw)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))?;
        let sealed = record
            .model
            .and_then(|raw| self.models.get(&raw))
            .map(|model| model.served.clone());
        Ok((
            WorkspaceCapacityRepr {
                struct_size: std::mem::size_of::<WorkspaceCapacityRepr>(),
                served_window: record.served_window,
                seats: record.policy.seats,
                seats_reserved: 0,
                admission_padding: u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS),
                pool_blocks: record.limits.pool_blocks as u64,
            },
            sealed,
        ))
    }

    /// `release_workspace`: the workspace given back, its model resident or not (the host's order is the workspace,
    /// then the model, as AMD takes it): the model keeps its pool and seats until `release_model`. Refused only for a
    /// handle this backend does not hold (unknown, or already released) and a context it does not admit; this backend
    /// moves nothing asynchronously (no group 44), so no transfer can be in flight.
    pub(crate) fn release_workspace(
        &mut self,
        device: &ModelDevice,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> NvidiaResult<()> {
        Self::admit_context(device, context, GroupFunction::ReleaseWorkspace)?;
        Self::fence(device.generation, workspace.generation())?;
        self.workspaces
            .remove(&workspace.0.raw)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))?;
        Ok(())
    }

    // ---- group 4 ------------------------------------------------------------------------------

    /// `compile_region` of the null artifact: the resident model's step.
    pub(crate) fn compile_region(
        &mut self,
        device: &ModelDevice,
        hash_zero: bool,
        len: u64,
    ) -> NvidiaResult<ExecutableHandle> {
        if len != 0 || !hash_zero {
            return Err(NvidiaRefusal::NotComputed(
                "a compiled region: this backend's region is the resident model's step, compiled from no artifact"
                    .to_owned(),
            ));
        }
        let raw = self.raw();
        self.executables.insert(
            raw,
            ExecutableRecord {
                dev: device.clone(),
                security: None,
                buffers: Vec::new(),
            },
        );
        Ok(ExecutableHandle::new(raw, device.generation))
    }

    fn executable(
        &self,
        generation: u64,
        executable: ExecutableHandle,
    ) -> NvidiaResult<&ExecutableRecord> {
        Self::fence(generation, executable.generation())?;
        self.executables
            .get(&executable.0.raw)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Executable))
    }

    /// `unload_region`. The tickets live on the executable are dropped with it; the model cells of its steps in flight
    /// are answered, to be told ([`ServedModel::abandon_flight`]) once no lock is held.
    pub(crate) fn unload_region(
        &mut self,
        generation: u64,
        executable: ExecutableHandle,
    ) -> NvidiaResult<Vec<(TicketKey, SharedServed)>> {
        self.executable(generation, executable)?;
        self.executables.remove(&executable.0.raw);
        self.bindings.forget_executable(executable.0.raw);
        let mut cells = Vec::new();
        for (key, answer) in self.tickets.0.retire_executable(executable.0.raw) {
            if let TicketAnswer::OnModel(raw) | TicketAnswer::Chained(raw) = answer
                && let Some(cell) = self.cell_of(raw)
            {
                cells.push((key, cell));
            }
        }
        Ok(cells)
    }

    /// **Whether a new ticket may be accepted on `executable`**, before any effect (the shared book's rule, in NVIDIA's
    /// words: [`crate::plugin::async_step::ticket_refusal`]): a number live on it is `INVALID`; a plain ticket (group 35)
    /// beside any live ticket of the executable is `BUSY` (retryable after a collect); a chained ticket (ABI 44 group 41)
    /// beside a live plain ticket, or as a third, is `BUSY`: at most two chained tickets are live.
    pub(crate) fn admit_ticket(&self, key: TicketKey, chained: bool) -> NvidiaResult<()> {
        if chained {
            self.tickets.0.admit_chained(key)
        } else {
            self.tickets.0.admit(key)
        }
        .map_err(crate::plugin::async_step::ticket_refusal)
    }

    /// Records an accepted ticket.
    pub(crate) fn note_ticket(&mut self, key: TicketKey, answer: TicketAnswer<NvidiaRefusal, u64>) {
        self.tickets.0.insert(key, answer);
    }

    /// Where a live ticket's answer is, the cell of its model read now; `None` for an unknown or collected ticket.
    pub(crate) fn ticket(&self, key: TicketKey) -> Option<LiveTicket> {
        Some(match self.tickets.0.get(key)? {
            TicketAnswer::OnModel(raw) => LiveTicket::OnModel(self.cell_of(*raw)),
            TicketAnswer::Chained(raw) => LiveTicket::Chained(self.cell_of(*raw)),
            TicketAnswer::Staged(positions) => LiveTicket::Staged(*positions),
            TicketAnswer::Failed(refusal) => LiveTicket::Failed(refusal.status()),
        })
    }

    /// Retires a ticket, answering where its answer was.
    pub(crate) fn retire_ticket(
        &mut self,
        key: TicketKey,
    ) -> Option<TicketAnswer<NvidiaRefusal, u64>> {
        self.tickets.0.remove(key)
    }

    /// The cell of the resident model `raw`; `None` once it was released.
    fn cell_of(&self, raw: u64) -> Option<SharedServed> {
        self.models.get(&raw).map(|record| record.served.clone())
    }

    /// `bind`: the constraint's security envelope and the allocation windows the executable may name.
    pub(crate) fn bind(
        &mut self,
        generation: u64,
        executable: ExecutableHandle,
        info: &BindInfoRepr,
        buffers: &[ExecutionBufferRepr],
        expected: SecurityEnvelope,
    ) -> NvidiaResult<()> {
        self.executable(generation, executable)?;
        if info.struct_size != std::mem::size_of::<BindInfoRepr>() {
            return Err(malformed_struct("BindInfoRepr"));
        }
        if info.carries_exact_requirement != 0 {
            return Err(NvidiaRefusal::NotComputed(
                "a bind that carries an exact requirement".to_owned(),
            ));
        }
        if info.security != expected {
            return Err(NvidiaRefusal::Identity(
                crate::plugin::error::NvidiaIdentityDefect::SecurityContext,
            ));
        }
        if let Some(record) = self.executables.get_mut(&executable.0.raw) {
            record.security = Some(info.security);
            record.buffers = buffers.to_vec();
        }
        Ok(())
    }

    // ---- group 15 -----------------------------------------------------------------------------

    fn seat_model(
        &mut self,
        device: &ModelDevice,
        seat: &SeatContextRepr,
        function: GroupFunction,
    ) -> NvidiaResult<&mut ModelRecord> {
        seat.admit(function)
            .map_err(|_| malformed_struct("SeatContextRepr"))?;
        if seat.security != device.security {
            return Err(NvidiaRefusal::Identity(
                crate::plugin::error::NvidiaIdentityDefect::SecurityContext,
            ));
        }
        if seat.device_incarnation != device.generation {
            return Err(stale(device.generation, seat.device_incarnation));
        }
        Self::fence(device.generation, seat.model.generation())?;
        Self::fence(device.generation, seat.workspace.generation())?;
        // a released workspace names its model no more, though the model stays resident until its own release
        if !self
            .workspaces
            .get(&seat.workspace.0.raw)
            .is_some_and(|workspace| workspace.model == Some(seat.model.0.raw))
        {
            return Err(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model));
        }
        let record = self
            .models
            .get_mut(&seat.model.0.raw)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))?;
        if record.workspace != seat.workspace.0.raw || record.security != seat.security {
            return Err(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model));
        }
        Ok(record)
    }

    /// `bind_model`.
    pub(crate) fn bind_model(
        &mut self,
        device: &ModelDevice,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
    ) -> NvidiaResult<()> {
        self.seat_model(device, seat, GroupFunction::BindModel)?;
        self.executable(device.generation, executable)?;
        self.bindings
            .bind(executable.0.raw, seat.model.0.raw, seat.workspace.0.raw);
        Ok(())
    }

    /// The shape, limits and weight bytes a seat's model was cut with, for the placement ledger.
    pub(crate) fn ledger_inputs(
        &mut self,
        device: &ModelDevice,
        seat: &SeatContextRepr,
    ) -> NvidiaResult<(
        crate::engine::EngineShape,
        EngineLimits,
        u64,
        bool,
        bool,
        u32,
    )> {
        let record = self.seat_model(device, seat, GroupFunction::GetPlacementLedger)?;
        Ok((
            record.shape,
            record.limits,
            record.weights,
            record.kv_e4m3,
            record.tower,
            record.state.bytes(),
        ))
    }

    /// Whether the model a seat names is NemoChonk Nano.
    pub(crate) fn runs_nano(
        &mut self,
        device: &ModelDevice,
        seat: &SeatContextRepr,
    ) -> NvidiaResult<bool> {
        let model = self.seat_model(device, seat, GroupFunction::GetPlacementLedger)?;
        Ok(model.nano.is_some())
    }

    /// The cell of the served model a seat names.
    pub(crate) fn served(
        &mut self,
        device: &ModelDevice,
        seat: &SeatContextRepr,
        function: GroupFunction,
    ) -> NvidiaResult<SharedServed> {
        Ok(self.seat_model(device, seat, function)?.served.clone())
    }

    /// **`attach_drafter`**, the part under the map lock: the drafter the second context names is to be lent to the
    /// target the first names (slot zero of both); a drafter context whose model handle is null takes the drafter
    /// away. Every check of the map is made here and the link recorded (the drafter is then held, so no other target
    /// takes it); [`attach_drafter`] does the rest on the target's cell and puts the link back if that refuses.
    fn plan_drafter(
        &mut self,
        target: &SeatContextRepr,
        drafter: &SeatContextRepr,
    ) -> NvidiaResult<DrafterChange> {
        if target.slot != 0 || drafter.slot != 0 {
            return Err(malformed(
                "attach_drafter names slot zero of both workspaces",
            ));
        }
        let dev = self.device_of_model(target.model)?;
        let model = target.model.0.raw;
        let served = self
            .seat_model(&dev, target, GroupFunction::AttachDrafter)?
            .served
            .clone();
        if drafter.model.0.raw == 0 {
            let lent = self.drafter_links.remove(&model);
            return Ok(DrafterChange::Detach {
                served,
                model,
                lent,
            });
        }
        let Some(lent) = self.lend_drafter(model, target.security, drafter)? else {
            return Ok(DrafterChange::Unchanged);
        };
        Ok(DrafterChange::Attach {
            served,
            link: (model, drafter.model.0.raw),
            lent: Box::new(lent),
        })
    }

    /// **The drafter's half of [`Self::plan_drafter`]**: the drafter `drafter` names checked against its record and the
    /// target model `model` (raw) of security `target_security`, the link recorded and the drafter's image taken out of
    /// the map with its shape; `None` when the target already holds this drafter. The image leaves the map with the
    /// attach: given back once the card holds it ([`attach_drafter`]), put back if the attach is refused
    /// ([`Self::restore_drafter`]), and an image already given back refuses the attach by name
    /// ([`NvidiaRefusal::DrafterImageGivenBack`]) with nothing changed.
    fn lend_drafter(
        &mut self,
        model: u64,
        target_security: SecurityEnvelope,
        drafter: &SeatContextRepr,
    ) -> NvidiaResult<Option<LentDrafter>> {
        drafter
            .admit(GroupFunction::AttachDrafter)
            .map_err(|_| malformed_struct("SeatContextRepr"))?;
        let draft_model = drafter.model.0.raw;
        let record = self
            .drafters
            .get_mut(&draft_model)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))?;
        if record.workspace != drafter.workspace.0.raw
            || record.security != drafter.security
            || drafter.security != target_security
        {
            return Err(NvidiaRefusal::Identity(
                crate::plugin::error::NvidiaIdentityDefect::SecurityContext,
            ));
        }
        Self::fence(record.dev.generation, drafter.model.generation())?;
        if self.drafter_links.get(&model) == Some(&draft_model) {
            return Ok(None);
        }
        if let Some((target, _)) = self
            .drafter_links
            .iter()
            .find(|(_, lent)| **lent == draft_model)
        {
            return Err(NvidiaRefusal::DrafterLent { target: *target });
        }
        let image = record
            .image
            .take()
            .ok_or(NvidiaRefusal::DrafterImageGivenBack)?;
        let shape = record.shape.clone();
        let previous = self.drafter_links.insert(model, draft_model);
        Ok(Some(LentDrafter {
            shape,
            image,
            previous,
        }))
    }

    /// **`attach_tower`**, the part under the map lock (ABI 38, ADR-0013 attach_tower amendment): the tower the second
    /// context names is paired with the text model the first names, seat for seat. Both name slot zero; a null tower
    /// model detaches. Every check of the map is made here, by name; [`attach_tower`] does the rest on the two cells.
    fn plan_tower(
        &mut self,
        text: &SeatContextRepr,
        tower: &SeatContextRepr,
    ) -> NvidiaResult<TowerChange> {
        if text.slot != 0 || tower.slot != 0 {
            return Err(malformed("attach_tower names slot zero of both workspaces"));
        }
        let dev = self.device_of_model(text.model)?;
        let text_raw = text.model.0.raw;
        let (text_served, text_hidden, text_seats, pad) = {
            let record = self.seat_model(&dev, text, GroupFunction::AttachTower)?;
            (
                record.served.clone(),
                record.shape.hidden,
                record.limits.seats,
                image_pad_token(&record.shape),
            )
        };
        if tower.model.0.raw == 0 {
            let previous = self.tower_links.get(&text_raw).copied();
            let tower_served = previous
                .and_then(|raw| self.models.get(&raw))
                .map(|record| record.served.clone());
            return Ok(TowerChange::Detach {
                text: text_served,
                tower: tower_served,
                text_raw,
            });
        }
        tower
            .admit(GroupFunction::AttachTower)
            .map_err(|_| malformed_struct("SeatContextRepr"))?;
        let tower_raw = tower.model.0.raw;
        if tower_raw == text_raw || tower.workspace.0.raw == text.workspace.0.raw {
            return Err(malformed(
                "attach_tower names one model as both the text model and the tower",
            ));
        }
        if tower.security != text.security {
            return Err(NvidiaRefusal::Identity(
                crate::plugin::error::NvidiaIdentityDefect::SecurityContext,
            ));
        }
        let tower_dev = self.device_of_model(tower.model)?;
        let (tower_served, tower_hidden, tower_seats, is_tower) = {
            let record = self.seat_model(&tower_dev, tower, GroupFunction::AttachTower)?;
            (
                record.served.clone(),
                record.shape.vocabulary,
                record.limits.seats,
                record.tower,
            )
        };
        if !is_tower {
            return Err(malformed("tower-not-a-tower"));
        }
        let Some(pad) = pad else {
            return Err(malformed("text-without-images"));
        };
        if tower_hidden != text_hidden {
            return Err(malformed(
                "tower-mismatch: the rows are not the text model's width",
            ));
        }
        if tower_seats < text_seats {
            return Err(malformed("tower-seats"));
        }
        match self.tower_links.get(&text_raw) {
            // the same pairing again is answered as it was (AMD's rule)
            Some(paired) if *paired == tower_raw => {
                return Ok(TowerChange::Unchanged { text: text_served });
            }
            Some(_) => return Err(malformed("attach-busy: the text model has another tower")),
            None => {}
        }
        if self.tower_links.values().any(|lent| *lent == tower_raw) {
            return Err(malformed(
                "attach-busy: the tower is attached to another model",
            ));
        }
        self.tower_links.insert(text_raw, tower_raw);
        Ok(TowerChange::Attach {
            text: text_served,
            tower: tower_served,
            text_raw,
            hidden: text_hidden as usize,
            seats: text_seats,
            pad,
        })
    }

    /// **Forgets the pairings of a released model**: a text model's tower, and the rows its seats consumed (zeroed where the
    /// tower reads them, so the tower takes windows again); a tower's text models keep reads that answer no window.
    fn forget_pairing(&mut self, model: u64) {
        self.tower_links.remove(&model);
        self.tower_links.retain(|_, tower| *tower != model);
        if let Some(counts) = self.consumed_views.remove(&model) {
            for count in counts.iter() {
                count.store(0, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// **Undoes what a refused attach took**: the drafter's image goes back to its record (a refused attach has no
    /// effect, so the drafter can be attached again), and the link the attach recorded is put back, unless something
    /// since changed it.
    fn restore_drafter(
        &mut self,
        model: u64,
        draft_model: u64,
        previous: Option<u64>,
        image: Vec<u8>,
    ) {
        if let Some(record) = self.drafters.get_mut(&draft_model) {
            record.image.get_or_insert(image);
        }
        if self.drafter_links.get(&model) != Some(&draft_model) {
            return;
        }
        match previous {
            Some(lent) => self.drafter_links.insert(model, lent),
            None => self.drafter_links.remove(&model),
        };
    }

    /// The policy of the workspace a seat names.
    pub(crate) fn policy_of(
        &self,
        workspace: WorkspaceHandle,
    ) -> NvidiaResult<WorkspacePolicyRepr> {
        self.workspaces
            .get(&workspace.0.raw)
            .map(|record| record.policy)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))
    }

    /// The pair an executable is bound to, checked against the seat that names it.
    pub(crate) fn admit_binding(
        &self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
    ) -> NvidiaResult<()> {
        self.bindings
            .admit(executable.0.raw, seat.model.0.raw, seat.workspace.0.raw)
    }

    /// The bound output window of an executable (its first writable buffer).
    pub(crate) fn output_window(
        &self,
        generation: u64,
        executable: ExecutableHandle,
    ) -> NvidiaResult<ExecutionBufferRepr> {
        self.executable(generation, executable)?
            .buffers
            .iter()
            .copied()
            .find(|b| {
                b.access == ExecutionBufferRepr::ACCESS_WRITE
                    || b.access == ExecutionBufferRepr::ACCESS_READ_WRITE
            })
            .ok_or(NvidiaRefusal::InvalidCall(
                "an executable bound with no writable buffer",
            ))
    }

    /// The model an unbound executable steps: the one resident model on the device.
    pub(crate) fn the_one_model(&self, device: u64) -> NvidiaResult<u64> {
        let mut found = self
            .models
            .iter()
            .filter(|(_, record)| record.dev.raw == device)
            .map(|(model, _)| *model);
        match (found.next(), found.next()) {
            (Some(model), None) => Ok(model),
            _ => Err(NvidiaRefusal::InvalidCall(
                "not exactly one resident model on the device",
            )),
        }
    }

    /// The cell of the model an unbound `execute` steps, and of the model a bound one names.
    pub(crate) fn model_by_raw(&self, model: u64) -> NvidiaResult<SharedServed> {
        self.models
            .get(&model)
            .map(|r| r.served.clone())
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))
    }

    /// The pair an executable is bound to.
    pub(crate) fn binding_of(&self, executable: ExecutableHandle) -> Option<(u64, u64)> {
        self.bindings.bound(executable.0.raw)
    }
}

/// A drafter taken out of the map for an attach ([`Models::lend_drafter`]): its shape, its image and the drafter the
/// target held before, if any.
struct LentDrafter {
    shape: DraftShape,
    image: Vec<u8>,
    previous: Option<u64>,
}

/// What `attach_drafter` does on the target's cell once the map lock is dropped.
enum DrafterChange {
    Unchanged,
    /// `lent` is the drafter that `model` held, both raw.
    Detach {
        served: SharedServed,
        model: u64,
        lent: Option<u64>,
    },
    /// The drafter lent to the target: `link` is (target, drafter), both raw.
    Attach {
        served: SharedServed,
        link: (u64, u64),
        lent: Box<LentDrafter>,
    },
}

/// The token a prompt writes once per image row, by what the text model's vocabulary and width say it is: `<|image_pad|>` of
/// the Qwen 3.5 family (248,320 entries), `[IMG]` of NemoChonk Nano. The host reads the id by spelling and cross-checks it
/// (ADR-0065 implementation note).
fn image_pad_token(shape: &crate::engine::EngineShape) -> Option<u32> {
    use tenta_schedule::image_rows::{NEMOCHONK_IMAGE_PAD_TOKEN, QWEN35_IMAGE_PAD_TOKEN};
    let nano = tenta_core_types::ModelShape::nemochonk_nano();
    let is_nano =
        [shape.vocabulary, shape.hidden].map(|n| n as usize) == [nano.vocabulary, nano.hidden];
    match shape.vocabulary {
        248_320 => Some(QWEN35_IMAGE_PAD_TOKEN),
        _ if is_nano => Some(NEMOCHONK_IMAGE_PAD_TOKEN),
        _ => None,
    }
}

/// What `attach_tower` does on the two cells once the map lock is dropped.
enum TowerChange {
    /// The same pairing again: answered on empty seats, refused `attach-busy` while a seat holds positions.
    Unchanged { text: SharedServed },
    Detach {
        text: SharedServed,
        tower: Option<SharedServed>,
        text_raw: u64,
    },
    Attach {
        text: SharedServed,
        tower: SharedServed,
        text_raw: u64,
        hidden: usize,
        seats: usize,
        pad: u32,
    },
}

/// The rows of a tower model, read under its own lock, and the memory they lie in: a text model that reads them there keeps
/// it for as long as the tower is attached, whatever becomes of the tower.
pub(crate) struct TowerRows {
    served: SharedServed,
    memory: Option<Arc<DeviceBuffer>>,
}

impl TowerRows {
    /// # Errors
    /// A tower that was released.
    pub(crate) fn of(served: SharedServed) -> NvidiaResult<Self> {
        let memory = served.with(|served| Ok(served.engine().region_memory()))?;
        Ok(Self { served, memory })
    }
}

impl crate::plugin::image_runs::RowSource for TowerRows {
    fn windows(&self, slot: usize) -> NvidiaResult<Vec<(u32, u32)>> {
        match self
            .served
            .with(|served| Ok(served.engine().region_windows(slot)))
        {
            // a tower released since holds no window: the text model goes on as a text model
            Err(NvidiaRefusal::UnknownHandle(_)) => Ok(Vec::new()),
            other => other,
        }
    }

    fn rows(&self, slot: usize, first: usize, count: usize) -> NvidiaResult<Vec<u16>> {
        self.served.with(|served| {
            served
                .engine()
                .region_read(slot, first, count)
                .map_err(|_| malformed("rows-mismatch: the tower seat holds fewer rows"))
        })
    }

    fn places(&self, slot: usize, first: usize, count: usize) -> NvidiaResult<Vec<u64>> {
        self.served.with(|served| {
            served
                .engine()
                .region_places(slot, first, count)
                .map_err(|_| malformed("rows-mismatch: the tower seat holds fewer rows"))
        })
    }

    fn card(&self) -> Option<u32> {
        let memory = self.memory.as_ref()?;
        Some(memory.card().info().ordinal)
    }
}

/// **`attach_tower`** (ABI 38 group 36): the map checked and the pairing recorded under the map lock
/// ([`Models::plan_tower`]), then the tower marked paired and the text model handed its rows, each under its own lock,
/// one after the other (never together). A refused attach changes nothing.
pub(crate) fn attach_tower(text: &SeatContextRepr, tower: &SeatContextRepr) -> NvidiaResult<()> {
    // the plan first, so the map lock is dropped before either cell's lock is taken
    let change = models().plan_tower(text, tower)?;
    match change {
        TowerChange::Unchanged { text } => text.with(|served| served.ensure_no_positions()),
        TowerChange::Detach {
            text,
            tower,
            text_raw,
        } => {
            // refused (and the pairing kept) while a seat holds positions
            text.with(|served| served.attach_images(None, 0))?;
            if let Some(tower) = tower {
                let _ = tower.with(|served| served.set_consumed_view(None));
            }
            let mut map = models();
            map.tower_links.remove(&text_raw);
            map.forget_pairing(text_raw);
            Ok(())
        }
        TowerChange::Attach {
            text,
            tower,
            text_raw,
            hidden,
            seats,
            pad,
        } => {
            let counts = std::sync::Arc::new(
                (0..seats)
                    .map(|_| std::sync::atomic::AtomicUsize::new(0))
                    .collect::<Vec<_>>(),
            );
            let attached = tower
                .with(|served| served.set_consumed_view(Some(std::sync::Arc::clone(&counts))))
                .and_then(|()| {
                    let link = crate::plugin::image_runs::ImageLink {
                        source: std::sync::Arc::new(TowerRows::of(tower.clone())?),
                        pad,
                        consumed: std::sync::Arc::clone(&counts),
                        placed: false,
                    };
                    text.with(|served| served.attach_images(Some(link), hidden))
                });
            if attached.is_err() {
                let _ = tower.with(|served| served.set_consumed_view(None));
                models().tower_links.remove(&text_raw);
            } else {
                models().consumed_views.insert(text_raw, counts);
            }
            attached
        }
    }
}

/// **`attach_drafter`**: the map checked, the link recorded and the drafter's image taken out under the map lock
/// ([`Models::plan_drafter`]), then the image written to (or the drafter taken from) the target under the target's own
/// lock alone. **The image is given back once the attach wrote it**: the card holds the drafter's only copy, so this
/// drafter attaches no second time ([`NvidiaRefusal::DrafterImageGivenBack`]; a detach is followed by its release,
/// and a drafter that must attach again is loaded again). A refused attach changes nothing: the target's engine keeps
/// what it had, and the image and the link are put back.
pub(crate) fn attach_drafter(
    target: &SeatContextRepr,
    drafter: &SeatContextRepr,
) -> NvidiaResult<()> {
    let change = models().plan_drafter(target, drafter)?;
    match change {
        DrafterChange::Unchanged => Ok(()),
        DrafterChange::Detach {
            served,
            model,
            lent,
        } => detach_lent(state(), (model, lent), || {
            served.with(|served| {
                served.detach_drafter();
                Ok(())
            })
        }),
        DrafterChange::Attach { served, link, lent } => {
            attach_lent(state(), link, *lent, |shape, image| {
                served.with(|served| served.attach_drafter(shape, image))
            })
        }
    }
}

/// **The detach of the drafter `lent` from the target `model`, outside the map lock**, its link taken out under it. A target that
/// takes no word keeps its drafter: the link goes back, and the refusal crosses.
fn detach_lent(
    map: &Mutex<Models>,
    (model, lent): (u64, Option<u64>),
    detach: impl FnOnce() -> NvidiaResult<()>,
) -> NvidiaResult<()> {
    match detach() {
        // A target released since has nothing to take back.
        Ok(()) | Err(NvidiaRefusal::UnknownHandle(_)) => Ok(()),
        Err(refusal) => {
            if let Some(lent) = lent {
                lock(map).drafter_links.entry(model).or_insert(lent);
            }
            Err(refusal)
        }
    }
}

/// **The attach of a lent drafter, outside the map lock** ([`Models::lend_drafter`] took it out under the lock):
/// `attach` writes the image to the target; a refusal puts the image and the link `link` (target, drafter) back into
/// `map` ([`Models::restore_drafter`]), so it has no effect, and an attach that took gives the image back here, when
/// `lent` is dropped: the card holds the drafter's only copy.
fn attach_lent(
    map: &Mutex<Models>,
    (model, draft_model): (u64, u64),
    lent: LentDrafter,
    attach: impl FnOnce(&DraftShape, &[u8]) -> NvidiaResult<()>,
) -> NvidiaResult<()> {
    let LentDrafter {
        shape,
        image,
        previous,
    } = lent;
    let attached = attach(&shape, &image);
    if attached.is_err() {
        lock(map).restore_drafter(model, draft_model, previous, image);
    }
    attached
}

#[cfg(test)]
mod tests {
    //! The lock order of [`on_model`] over a host engine whose step waits at a gate: two models step at once, the map
    //! lock is free while they do, a third model answers meanwhile, and a retired model is refused.

    use super::*;
    use crate::engine::{EngineError, SpeculativeRun, StepRow};

    /// **A tower's seat may hold the pool the host plans for its largest pictures**: 512 blocks for Qwen3-VL's two, 965 for Nano's five.
    ///
    /// **Mutation.** Cut Qwen3-VL's seat at one picture: the second picture of a request that was promised both is refused.
    #[test]
    fn a_towers_seat_may_hold_the_whole_pool() {
        let qwen = tower_blocks(false, 16_384, 16);
        assert_eq!(qwen, (placement::VISION_DEFAULT_POOL_BLOCKS, 256));
        let (seat, image) = tower_blocks(true, 12_100, 16);
        assert!(seat >= 5 * image && image == 193);
    }

    /// **A speech model takes no text step**: group 17, 22, 41, 42, 48 and 50 calls are refused before any effect, the
    /// words of group 51 and the seat words are not.
    ///
    /// **Mutation.** Leave `StepRows` out of the list: a speech seat steps on the text road and reads its record as a
    /// key/value pool.
    #[test]
    fn a_speech_model_takes_no_text_step() {
        for function in [
            GroupFunction::Execute,
            GroupFunction::StepRows,
            GroupFunction::PrefillRows,
            GroupFunction::VerifyRows,
            GroupFunction::StepGreedy,
            GroupFunction::EnqueueStepPicks,
            GroupFunction::PrefillChunkRun,
            GroupFunction::StageSideRowsBehind,
        ] {
            assert!(takes_text_steps(function), "{function:?}");
        }
        for function in [
            GroupFunction::GetSpeechPatches,
            GroupFunction::PrefillSpeech,
            GroupFunction::StepSpeechRows,
        ] {
            assert!(!takes_text_steps(function), "{function:?}");
        }
    }

    /// **A workspace's window is held to what its sealed encoder takes**: a bidirectional encoder's one pass, a causal
    /// encoder's pool bound, the window itself for a model that does not encode or encodes past it.
    ///
    /// **Mutation.** Answer the workspace's window alone: a Nemotron input of 9K and a reranker input past its pool are
    /// admitted by the host and refused by the encode word as a fault, never by name.
    #[test]
    fn a_workspaces_window_is_its_encoders_bound() {
        assert_eq!(served_window_of(40_960, 0), 40_960);
        assert_eq!(served_window_of(32_768, 8_192), 8_192);
        assert_eq!(served_window_of(40_960, 21_000), 21_000);
        assert_eq!(served_window_of(4_096, 8_192), 4_096);
    }

    /// **A released text model gives its tower back its windows**: the pairing is forgotten and the rows its seats consumed
    /// are zeroed where the tower reads them (a tower released instead drops only the link).
    ///
    /// **Mutation.** Leave the counts alone in `forget_pairing`: the tower refuses new windows for the seats the released
    /// model had consumed.
    #[test]
    fn a_released_text_model_zeroes_the_consumed_counts_its_tower_reads() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let counts = Arc::new(vec![
            AtomicUsize::new(7),
            AtomicUsize::new(0),
            AtomicUsize::new(3),
        ]);
        let mut map = Models::default();
        map.tower_links.insert(10, 20);
        map.tower_links.insert(11, 21);
        map.consumed_views.insert(10, Arc::clone(&counts));
        map.forget_pairing(10);
        assert!(counts.iter().all(|c| c.load(Ordering::Acquire) == 0));
        assert!(!map.tower_links.contains_key(&10) && map.tower_links.contains_key(&11));
        assert!(map.consumed_views.is_empty());
        // a released tower drops the link of its text model and leaves that model's counts to it
        let kept = Arc::new(vec![AtomicUsize::new(5)]);
        map.consumed_views.insert(11, Arc::clone(&kept));
        map.forget_pairing(21);
        assert!(!map.tower_links.contains_key(&11));
        assert_eq!(kept[0].load(Ordering::Acquire), 5);
    }

    use crate::plugin::seats::tests::small_shape;
    use crate::plugin::serving::StepEngine;
    use std::sync::Condvar;
    use std::time::Duration;
    use tenta_device::plugin::repr::BatchedStepRepr;
    use tenta_execution_artifact::DFlashShape;

    /// How long anything waits at the gate before it gives up: long enough for a loaded machine, short enough that a
    /// serialized step fails the test instead of hanging it.
    const PATIENCE: Duration = Duration::from_secs(10);

    /// The steps inside the engine (`.0`) and whether the gate is open (`.1`).
    #[derive(Default)]
    struct Gate {
        state: Mutex<(usize, bool)>,
        moved: Condvar,
    }

    impl Gate {
        /// A step arrives and waits for the gate to open; a gate that never opens fails the step.
        fn pass(&self) -> Result<(), EngineError> {
            let mut state = lock(&self.state);
            state.0 += 1;
            self.moved.notify_all();
            let (state, waited) = self
                .moved
                .wait_timeout_while(state, PATIENCE, |state| !state.1)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            drop(state);
            if waited.timed_out() {
                return Err("the gate never opened".into());
            }
            Ok(())
        }

        /// Whether `count` steps are inside the engine at once before the patience runs out.
        fn reached(&self, count: usize) -> bool {
            let state = lock(&self.state);
            let (state, _) = self
                .moved
                .wait_timeout_while(state, PATIENCE / 2, |state| state.0 < count)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.0 >= count
        }

        fn open(&self) {
            lock(&self.state).1 = true;
            self.moved.notify_all();
        }
    }

    /// A host engine that answers a row's seat and token; with a gate, every step waits at it.
    struct GatedEngine {
        tables: Vec<Vec<u32>>,
        last: Vec<Vec<f32>>,
        gate: Option<Arc<Gate>>,
    }

    impl StepEngine for GatedEngine {
        fn card_steps(&self) -> Option<&crate::driver::CardSteps> {
            None
        }

        fn set_table_row(&mut self, slot: usize, row: &[u32]) -> Result<(), EngineError> {
            *self.tables.get_mut(slot).ok_or("slot")? = row.to_vec();
            Ok(())
        }

        fn reset_slot(&self, _slot: usize) -> Result<(), EngineError> {
            Ok(())
        }

        fn step(&mut self, rows: &[StepRow], _per_seat: usize) -> Result<(), EngineError> {
            if let Some(gate) = &self.gate {
                gate.pass()?;
            }
            self.last = rows
                .iter()
                .map(|row| {
                    let mut logits = vec![0.0; small_shape().vocabulary as usize];
                    logits[0] = row.slot as f32;
                    logits[1] = row.token as f32;
                    logits
                })
                .collect();
            Ok(())
        }

        fn logits(&self, row: usize) -> Result<Vec<f32>, EngineError> {
            self.last.get(row).cloned().ok_or_else(|| "row".into())
        }

        fn snapshot_page_bytes(&self) -> u64 {
            0
        }

        fn snapshot_slot(&self, _slot: usize) -> Result<Vec<u8>, EngineError> {
            Err("no snapshots".into())
        }

        fn snapshot_slot_window(
            &self,
            _slot: usize,
            _offset: usize,
            _window: &mut [u8],
        ) -> Result<(), EngineError> {
            Err("no snapshots".into())
        }

        fn restore_slot(&self, _slot: usize, _page: &[u8]) -> Result<(), EngineError> {
            Err("no snapshots".into())
        }

        fn kv_image_bytes(&self, blocks: usize) -> u64 {
            blocks as u64
        }

        fn export_blocks(
            &self,
            _blocks: &[u32],
            _start: usize,
            _window: &mut [u8],
        ) -> Result<(), EngineError> {
            Err("no transfer".into())
        }

        fn spill_blocks(&mut self, _moves: &[(u32, u32)]) -> Result<(), EngineError> {
            Err("no streaming".into())
        }

        fn enable_verify(&mut self, _lanes: usize) -> Result<(), EngineError> {
            Err("no verify".into())
        }

        fn verify_step(&mut self, _runs: &[SpeculativeRun]) -> Result<(), EngineError> {
            Err("no verify".into())
        }

        fn commit_verified(&mut self, _commits: &[(u32, usize)]) -> Result<(), EngineError> {
            Err("no verify".into())
        }

        fn cancel_verify(&mut self, _slot: u32) {}

        fn attach_dflash(
            &mut self,
            _shape: &DFlashShape,
            _projections: tenta_execution_artifact::DFlashEncoding,
            _image: &[u8],
        ) -> Result<(), EngineError> {
            Err("no drafter".into())
        }

        fn detach_dflash(&mut self) {}

        fn dflash_can_draft(&self, _slot: usize, _positions: usize) -> bool {
            false
        }

        fn dflash_block(&self) -> usize {
            1
        }

        fn dflash_start_at(&mut self, _slot: usize, _position: usize) {}

        fn dflash_draft(
            &mut self,
            _seat: u32,
            _anchor: u32,
            _want: usize,
            _held: &[usize],
        ) -> Result<Vec<u32>, EngineError> {
            Err("no drafter".into())
        }
    }

    type Map = Mutex<BTreeMap<u64, ServedCell<GatedEngine>>>;

    fn cell(gate: Option<Arc<Gate>>) -> ServedCell<GatedEngine> {
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: 4,
            max_blocks: 4,
            max_rows: 4,
            verify_lanes: 1,
            state_pages: 0,
            attention_accumulate: None,
        };
        let engine = GatedEngine {
            tables: vec![Vec::new(); 1],
            last: Vec::new(),
            gate,
        };
        ServedCell::new(ServedModel::new(engine, &small_shape(), &limits).expect("served"))
    }

    /// One decode step of `token` on seat zero of model `model`, in lock order.
    fn step_on(map: &Map, model: u64, token: u32) -> NvidiaResult<Vec<f32>> {
        let step = BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot: 0,
            token,
            position: 0,
        };
        on_model(
            map,
            WordSettle::Ahead,
            |map| {
                let cell = map
                    .get(&model)
                    .cloned()
                    .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))?;
                Ok((cell, ()))
            },
            |served, ()| {
                let row = served.row_bytes();
                served.decode_batched(&[step], &mut [0], row)
            },
        )
    }

    /// **Two models step at the same time**: both steps are inside their engines at once, the map lock is free while
    /// they are, and a third model steps and answers meanwhile; then both answer their own rows.
    ///
    /// **Mutation.** Hold the map lock across `body` in [`on_model`] (the old serialization): the second step never
    /// reaches its engine while the first waits at the gate, and this fails (after the gate's patience, no hang).
    #[test]
    fn two_models_step_at_the_same_time() {
        let gate = Arc::new(Gate::default());
        let map: Arc<Map> = Arc::new(Mutex::new(BTreeMap::from([
            (1, cell(Some(Arc::clone(&gate)))),
            (2, cell(Some(Arc::clone(&gate)))),
            (3, cell(None)),
        ])));
        let stepping: Vec<_> = [(1_u64, 1_u32), (2, 2)]
            .into_iter()
            .map(|(model, token)| {
                let map = Arc::clone(&map);
                std::thread::spawn(move || step_on(&map, model, token))
            })
            .collect();
        let overlapped = gate.reached(2);
        let map_free = map.try_lock().is_ok();
        let third = step_on(&map, 3, 3);
        gate.open();
        let answers: Vec<_> = stepping
            .into_iter()
            .map(|thread| thread.join().expect("a stepping thread"))
            .collect();
        assert!(
            overlapped,
            "both steps inside their engines at once: {answers:?}"
        );
        assert!(map_free, "the map lock is free while two models step");
        assert_eq!(third.expect("a third model's step")[..2], [0.0, 3.0]);
        assert_eq!(answers[0].as_ref().expect("model 1")[..2], [0.0, 1.0]);
        assert_eq!(answers[1].as_ref().expect("model 2")[..2], [0.0, 2.0]);
    }

    /// **A retired model is refused, and retiring waits for the word running on it**: a step that cloned the cell
    /// before the release finishes first, and a word after it answers an unknown model.
    ///
    /// **Mutation.** Drop the cell without taking its model (`retire` a no-op): the late step runs on the released
    /// model and this fails.
    #[test]
    fn a_retired_model_is_refused_after_the_word_running_on_it() {
        let gate = Arc::new(Gate::default());
        let map: Arc<Map> = Arc::new(Mutex::new(BTreeMap::from([(
            1,
            cell(Some(Arc::clone(&gate))),
        )])));
        let held = lock(&map).get(&1).cloned().expect("the cell");
        let running = {
            let map = Arc::clone(&map);
            std::thread::spawn(move || step_on(&map, 1, 5))
        };
        assert!(gate.reached(1), "the step is inside the engine");
        let removed = lock(&map).remove(&1).expect("released from the map");
        let retiring = std::thread::spawn(move || removed.retire());
        gate.open();
        let answered = running.join().expect("the step").expect("the running step");
        assert_eq!(answered[1], 5.0, "the running step finishes");
        retiring.join().expect("retire");
        let late = held.with(|served| Ok(served.row_bytes()));
        assert!(matches!(
            late,
            Err(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model))
        ));
    }

    fn bielik_file() -> &'static str {
        tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf")
    }

    /// The dense Bielik 7B served on `card`, one seat; `None` without the file.
    fn bielik_on(
        card: &Arc<crate::driver::Card>,
        limits: EngineLimits,
    ) -> Option<ServedCell<crate::dense::DenseEngine>> {
        let mut file = crate::loader::GgufFile::open(bielik_file()).ok()?;
        let dense = crate::dense::DenseShape::of(&file).expect("a llama shape");
        let shape = crate::engine::EngineShape {
            layers: dense.layers,
            hidden: dense.hidden,
            q_heads: dense.q_heads,
            kv_heads: dense.kv_heads,
            head_dim: dense.head_dim,
            rotary_dim: dense.head_dim as usize,
            rope_base: dense.rope_base,
            eps: dense.eps,
            width: 0,
            key_heads: 0,
            value_heads: 0,
            taps: 0,
            interval: 1,
            vocabulary: dense.vocabulary,
            feed_forward: dense.feed_forward,
        };
        let engine = crate::dense::DenseEngine::from_gguf(card, &mut file, limits, None)
            .expect("the dense engine");
        Some(ServedCell::new(
            ServedModel::new(engine, &shape, &limits).expect("served"),
        ))
    }

    /// `count` decode steps from position zero on seat zero of `model`, each word in lock order; every row's logits.
    fn decode_on<E: StepEngine>(
        map: &Mutex<BTreeMap<u64, ServedCell<E>>>,
        model: u64,
        count: u64,
    ) -> Vec<Vec<f32>> {
        (0..count)
            .map(|position| {
                let step = BatchedStepRepr {
                    struct_size: std::mem::size_of::<BatchedStepRepr>(),
                    slot: 0,
                    token: 1 + (position as u32 * 7_919) % 30_000,
                    position,
                };
                on_model(
                    map,
                    WordSettle::Ahead,
                    |map| Ok((map.get(&model).cloned().expect("the model"), ())),
                    |served, ()| {
                        let row = served.row_bytes();
                        served.decode_batched(&[step], &mut [0], row)
                    },
                )
                .expect("a decode step")
            })
            .collect()
    }

    /// On cards 3 and 4 of this machine (`CUDA_VISIBLE_DEVICES=3,4 CUDA_DEVICE_ORDER=PCI_BUS_ID`), one Bielik 7B on
    /// each: 96 decode steps on both models from two threads take about the wall time of one model's, not the sum of
    /// both, and every row is the same bits as when the models stepped one after the other.
    #[test]
    #[ignore = "a GPU process on two cards: run with CUDA_VISIBLE_DEVICES=3,4 CUDA_DEVICE_ORDER=PCI_BUS_ID; reads the Bielik 7B file"]
    fn two_cards_step_at_the_same_time_with_the_same_bits() {
        let Some(ordinals) = crate::plugin::test_cards_or_skip(&[0, 1], 2) else {
            return;
        };
        let driver = crate::driver::Driver::load().expect("libcuda loads");
        let cards = [
            driver.open(ordinals[0]).expect("the first card"),
            driver.open(ordinals[1]).expect("the second card"),
        ];
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: 8,
            max_blocks: 8,
            max_rows: 32,
            verify_lanes: 1,
            state_pages: 0,
            attention_accumulate: None,
        };
        let Some(first) = bielik_on(&cards[0], limits) else {
            skipped!("{bielik_file} is not here", bielik_file = bielik_file());
            return;
        };
        let second = bielik_on(&cards[1], limits).expect("the second model");
        let map = Arc::new(Mutex::new(BTreeMap::from([(1, first), (2, second)])));
        let steps = 96;
        // warm both (kernels loaded, pages touched), then one after the other
        decode_on(&map, 1, 4);
        decode_on(&map, 2, 4);
        let started = std::time::Instant::now();
        let alone = [decode_on(&map, 1, steps), decode_on(&map, 2, steps)];
        let sequential = started.elapsed();
        let started = std::time::Instant::now();
        let threads: Vec<_> = [1_u64, 2]
            .into_iter()
            .map(|model| {
                let map = Arc::clone(&map);
                std::thread::spawn(move || decode_on(&map, model, steps))
            })
            .collect();
        let together: Vec<_> = threads
            .into_iter()
            .map(|thread| thread.join().expect("a stepping thread"))
            .collect();
        let concurrent = started.elapsed();
        eprintln!(
            "{steps} decode steps on each of two cards: one after the other {sequential:?}, at the same time {concurrent:?} ({:.2}x)",
            sequential.as_secs_f64() / concurrent.as_secs_f64()
        );
        for (model, (alone, together)) in alone.iter().zip(&together).enumerate() {
            assert!(
                alone
                    .iter()
                    .flatten()
                    .zip(together.iter().flatten())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "model {} answers the same bits stepping beside the other",
                model + 1
            );
        }
        assert!(
            concurrent.as_secs_f64() < 0.75 * sequential.as_secs_f64(),
            "two cards stepping at once overlap: {concurrent:?} against {sequential:?}"
        );
    }

    fn pool_policy(kind: u32, value: u64) -> WorkspacePolicyRepr {
        WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: kind,
            pool_reserved: 0,
            pool_value: value,
            weights_on_card_kind: 0,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 10,
            seats_reserved: 0,
            selected_context: 262_144,
            prefill_chunk_tokens: 256,
        }
    }

    /// **A pool smaller than one window is the pool asked for** (a 24 GB 3090, Qwen 3.8 27B with no `--positions`: a window
    /// of 262,144 positions, 16,385 blocks a seat, 1 MiB a block, and the server's default pool of 3,279 blocks). Before,
    /// every kind but the whole pool was raised to one seat's window, so the load declared 16,385 blocks (17.2 GB) on a
    /// card that holds 3.4 GB of them and was refused at the seal.
    #[test]
    fn a_pool_below_one_window_is_not_raised_to_it() {
        const BLOCK_BYTES: u64 = 1 << 20;
        let seats = (10, 16_385);
        let spare = 3_279 * BLOCK_BYTES + 12_345;
        let blocks = |kind, value| {
            workspace_pool_blocks(
                &pool_policy(kind, value),
                seats,
                16,
                BLOCK_BYTES,
                spare,
                u64::MAX,
            )
            .expect("a pool")
        };
        assert_eq!(
            blocks(WorkspacePolicyRepr::POOL_POSITIONS, 3_279 * 16),
            3_279
        );
        assert_eq!(
            blocks(WorkspacePolicyRepr::POOL_POSITIONS, 3_279 * 16 - 1),
            3_279
        );
        assert_eq!(
            blocks(WorkspacePolicyRepr::POOL_FIT_BUDGET, 3_000 * BLOCK_BYTES),
            3_000
        );
        assert_eq!(blocks(WorkspacePolicyRepr::POOL_FIT_DEVICE, 0), 3_279);
        assert_eq!(blocks(WorkspacePolicyRepr::POOL_WHOLE, 0), 163_850);
        // a pool of no room still holds a prefill chunk's blocks, and one no seat could address is cut to every seat's window
        assert_eq!(blocks(WorkspacePolicyRepr::POOL_FIT_BUDGET, 0), 16);
        assert_eq!(
            blocks(WorkspacePolicyRepr::POOL_POSITIONS, 1 << 40),
            163_850
        );
        assert_eq!(
            workspace_pool_blocks(&pool_policy(99, 0), seats, 16, BLOCK_BYTES, spare, u64::MAX),
            None
        );
    }

    /// **The seal cuts a decoder's E4M3 pool under one budget at its own block** (`sealed_pool_blocks`): Bielik 7B's 40
    /// layers under `P` = 6 GiB, which the workspace cut at 2,457 half-precision blocks of 2,621,440 bytes, hold 4,766 E4M3
    /// blocks of 1,351,680 bytes; every seat's whole window still caps them (ten seats of 300 blocks: 3,000). A
    /// half-precision pool, a vision tower's, Whisper's, an encoder's and an E4M3 pool of another kind keep the workspace's blocks.
    /// **Mutations.** The recut read at half-precision blocks, or its guard dropped: this fails.
    #[test]
    fn the_seal_cuts_a_decoders_e4m3_pool_at_its_own_block() {
        let shape = crate::engine::EngineShape {
            layers: 40,
            hidden: 4_096,
            q_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rotary_dim: 128,
            rope_base: 1_000_000.0,
            eps: 1e-5,
            width: 0,
            key_heads: 0,
            value_heads: 0,
            taps: 0,
            interval: 1,
            vocabulary: 32_128,
            feed_forward: 14_336,
        };
        let policy = pool_policy(WorkspacePolicyRepr::POOL_ONE_BUDGET, 6 << 30);
        let window = 32_768 / 16 + 1;
        let planned = |max_blocks: usize| EngineLimits {
            seats: 10,
            pool_blocks: usize::try_from(
                workspace_pool_blocks(
                    &policy,
                    (10, max_blocks as u64),
                    16,
                    shape.kv_block_bytes_per_layer() * 40,
                    0,
                    addressable_pool_blocks(1_024),
                )
                .expect("the workspace's cut"),
            )
            .expect("blocks"),
            max_blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let decoder = crate::plugin::model_load::NVIDIA_DENSE_PROFILE_NAME;
        let sealed = |policy: &WorkspacePolicyRepr, limits: &EngineLimits, e4m3, profile| {
            sealed_pool_blocks(policy, &shape, limits, (e4m3, 0), profile).expect("a pool")
        };
        assert_eq!(planned(window).pool_blocks, 2_457, "the workspace's cut");
        assert_eq!(sealed(&policy, &planned(window), true, decoder), 4_915);
        assert_eq!(sealed(&policy, &planned(300), true, decoder), 3_000);
        // **a pool laid out by lanes** (Gemma 4's) is cut over every seat's lanes and the blocks its programs place in 64
        // bits: one seat of a 8,192-position window over eleven lanes holds eleven windows, not one; a budget past the
        // 32-bit cut of a 4,096-value key reaches past its 65,535 blocks.
        let one_seat = WorkspacePolicyRepr {
            seats: 1,
            ..pool_policy(WorkspacePolicyRepr::POOL_ONE_BUDGET, 64 << 30)
        };
        let lanes_of = |lanes, max_blocks| {
            sealed_pool_blocks(
                &one_seat,
                &shape,
                &planned(max_blocks),
                (true, lanes),
                decoder,
            )
            .expect("a pool")
        };
        assert_eq!(lanes_of(0, 513), 513);
        assert_eq!(lanes_of(11, 513), 11 * 513);
        let big = WorkspacePolicyRepr {
            seats: 16,
            ..pool_policy(WorkspacePolicyRepr::POOL_ONE_BUDGET, 1 << 40)
        };
        let wide = sealed_pool_blocks(&big, &shape, &planned(window), (true, 11), decoder)
            .expect("a pool");
        assert_eq!(
            wide as u64,
            crate::dense::LAYERED_BLOCK_OFFSET.addressable_blocks(&[]) as u64
        );
        assert!(wide > 65_535, "the lanes' pool past the 32-bit cut: {wide}");
        for (policy, e4m3, profile) in [
            (policy, false, decoder),
            (
                policy,
                true,
                crate::plugin::model_load::NVIDIA_VISION_PROFILE,
            ),
            (
                policy,
                true,
                crate::plugin::model_load::NVIDIA_WHISPER_PROFILE,
            ),
            (
                policy,
                true,
                crate::plugin::model_load::ENCODER_PROFILE_NAMES[0],
            ),
            (
                pool_policy(WorkspacePolicyRepr::POOL_FIT_BUDGET, 6 << 30),
                true,
                decoder,
            ),
        ] {
            assert_eq!(
                sealed(&policy, &planned(window), e4m3, profile),
                2_457,
                "{profile} e4m3={e4m3} kind={}: the workspace's blocks",
                policy.pool_kind
            );
        }
    }

    /// **A staging arena in the card's memory comes off the room a fitting pool is cut from, whichever side allocated
    /// it**: a card buffer on a discrete card and a host buffer on a card that shares the host's memory both leave the
    /// pool the room less two copies of the weights and the working set, so a fit-device pool on an integrated card is
    /// the pool it was when the arena was a card buffer there; a host arena beside a discrete card leaves one copy
    /// more. And the load's peak is one sum.
    ///
    /// **Mutation caught:** the arena dropped from an integrated card's spare (the pool grows by the arena and the seal
    /// holds the room and an arena more), or the peak's sum changed.
    #[test]
    fn an_arena_in_the_cards_memory_comes_off_a_fitting_pools_room() {
        let (room, arena, working) = (114_000_000_000_u64, 19_004_889_838_u64, 1_483_091_968_u64);
        let in_card_memory = pool_spare(room, arena, true, working);
        assert_eq!(in_card_memory, room - 2 * arena - working);
        assert_eq!(in_card_memory, 74_507_128_356);
        assert_eq!(
            pool_spare(room, arena, false, working),
            in_card_memory + arena
        );
        // a fitting pool cut from that spare, with the arena, the weights and the working set, is the room at most
        let block_bytes = 1_048_576_u64;
        let pool = in_card_memory / block_bytes * block_bytes;
        assert!(load_peak(arena, arena + working + pool) <= room);
        assert!(load_peak(arena, arena + working + pool + block_bytes) > room);
        // the arena left out, the same pool cut is past the room by an arena
        let grown = pool_spare(room, arena, false, working) / block_bytes * block_bytes;
        assert!(load_peak(arena, arena + working + grown) > room);
        // nothing wraps on a room smaller than the arena
        assert_eq!(pool_spare(arena, arena, true, working), 0);
        assert_eq!(load_peak(u64::MAX, 1), u64::MAX);
    }

    /// **A pool that takes as much as fits is cut at the blocks the table addresses, and a pool the host named is not**
    /// (the GB10, 2026-11-19: the Qwen 3.5 0.8B at the default ceiling, `P` 90,162,766,950 B over blocks of 196,608 B
    /// and 128 ids of 16,385 blocks, asked 458,591 blocks; the table refuses a pool past 131,072 and the model did
    /// not seal, "the range is past what the allocation holds").
    ///
    /// **Mutation caught:** the ceiling left off any of the three fitting kinds, or put on a pool the host named.
    #[test]
    fn a_fitting_pool_is_cut_at_the_blocks_the_table_addresses() {
        const BLOCK_BYTES: u64 = 196_608;
        const MOST: u64 = tenta_cache::capacity::BlockTable::MOST_ADDRESSABLE_BLOCKS as u64;
        let seats = (128, 16_385);
        let budget = 90_162_766_950;
        assert_eq!(budget / BLOCK_BYTES, 458_591);
        let blocks = |kind, value, spare| {
            workspace_pool_blocks(
                &pool_policy(kind, value),
                seats,
                16,
                BLOCK_BYTES,
                spare,
                addressable_pool_blocks(512),
            )
            .expect("a pool")
        };
        assert_eq!(MOST, 131_072);
        // the two bounds: the table's for the 0.8B (512 key values a position: the kernels' is 524,287), the kernels'
        // for keys wider than 2,048 values, and one under it at exactly 2,048 (the scratch block)
        assert_eq!(addressable_pool_blocks(512), MOST);
        assert_eq!(addressable_pool_blocks(2_048), MOST - 1);
        assert_eq!(addressable_pool_blocks(4_096), (1 << 16) - 1);
        assert_eq!(addressable_pool_blocks(0), MOST);
        // keys too wide for any block's offset, and a width whose product overflows: no block, never a wrap
        assert_eq!(addressable_pool_blocks(1 << 28), 0);
        assert_eq!(addressable_pool_blocks(u64::MAX), 0);
        // a streamed pool's ring, its own buffer numbered from zero, is held to the same bound: keys of 2,048 values
        // address 2^17 indices, so a ring of 2^17 - 1 slots and its spare fit and one slot more does not
        assert_eq!(kernel_block_indices(2_048), 1 << 17);
        assert_eq!(
            crate::engine::ring_past_the_kernels((1 << 17) - 1, 2_048),
            None
        );
        assert_eq!(
            crate::engine::ring_past_the_kernels(1 << 17, 2_048),
            Some(1 << 17)
        );
        assert_eq!(crate::engine::ring_past_the_kernels(4_096, 4_096), None);
        for kind in [
            WorkspacePolicyRepr::POOL_ONE_BUDGET,
            WorkspacePolicyRepr::POOL_FIT_BUDGET,
        ] {
            assert_eq!(blocks(kind, budget, 0), MOST);
            // a budget under the ceiling is the budget's blocks, as before
            assert_eq!(blocks(kind, 8 << 30, 0), (8 << 30) / BLOCK_BYTES);
            assert_eq!(blocks(kind, MOST * BLOCK_BYTES, 0), MOST);
        }
        assert_eq!(
            blocks(WorkspacePolicyRepr::POOL_FIT_DEVICE, 0, budget),
            MOST
        );
        assert_eq!(
            blocks(WorkspacePolicyRepr::POOL_FIT_DEVICE, 0, 8 << 30),
            (8 << 30) / BLOCK_BYTES
        );
        // a pool the host named is answered whole, for the table to hold or refuse by name
        assert_eq!(blocks(WorkspacePolicyRepr::POOL_WHOLE, 0, 0), 128 * 16_385);
        assert_eq!(
            blocks(WorkspacePolicyRepr::POOL_POSITIONS, 458_591 * 16, 0),
            458_591
        );
    }

    /// **A whole pool of ring lanes is every seat's promise, at most the table's reach** (decision 5): E2B (two rings of
    /// 512 positions beside one full lane) at a 131,072-position window was priced at every lane's whole window, 3 × 8,193
    /// blocks a seat, so six seats passed the table's 131,072 blocks and the plan refused `PoolPastTheAddressable`; a seat
    /// now costs its full lane's 8,193 blocks and two rings of 49 (a 256-row prompt word), so eight seats take exactly
    /// their promises and sixteen are admitted at the table's reach (their full lanes alone are 131,088 blocks). A word the
    /// rings cannot be cut for is the seal's refusal, by name. **Mutation.** Price every lane at its whole window, or drop
    /// the cap: this fails.
    #[test]
    fn a_whole_pool_of_ring_lanes_is_every_seats_promise() {
        let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .into_iter()
            .next()
            .expect("E2B");
        let lanes = tenta_pool_runtime::KvRows::of(&shape)
            .expect("rows")
            .lanes();
        assert_eq!(lanes.lanes().len(), 3);
        let addressable = crate::dense::LAYERED_BLOCK_OFFSET.addressable_blocks(&[]) as u64;
        assert_eq!(addressable, 131_072);
        let per_seat = 131_072 / 16 + 1;
        let ring = tenta_pool_runtime::ring_blocks(512, 256, 16) as u64;
        assert_eq!(ring, 49);
        let blocks = |seats: u32, chunk: u64| {
            let mut policy = pool_policy(WorkspacePolicyRepr::POOL_WHOLE, 0);
            policy.seats = seats;
            policy.selected_context = 131_072;
            policy.prefill_chunk_tokens = chunk;
            let (regions, asked) = lane_pool_policy(
                &policy,
                &lanes,
                (u64::from(seats), per_seat),
                (16, addressable),
                512,
            )?;
            assert_eq!(regions, 3 * u64::from(seats));
            Ok::<_, NvidiaRefusal>(
                workspace_pool_blocks(&asked, (regions, per_seat), 16, 1, 0, addressable)
                    .expect("a pool"),
            )
        };
        assert!(
            6 * 3 * per_seat > addressable,
            "every lane's window refused"
        );
        assert_eq!(blocks(8, 256).expect("eight"), 8 * (per_seat + 2 * ring));
        let sixteen = blocks(16, 256).expect("sixteen");
        assert!(16 * per_seat > addressable);
        assert_eq!(sixteen, addressable, "admitted at the table's reach");
        assert!(matches!(blocks(16, 8), Err(NvidiaRefusal::NotComputed(_))));
    }

    /// **A drafter's image is lent to one attach and given back with it** (TF-P02-104, 2026-11-16), through the
    /// wiring `attach_drafter` runs (`lend_drafter` under the map lock, then `attach_lent`): an attach the engine
    /// refuses puts the image and the link back, so the next attach takes it; an attach that took drops the image, so
    /// the record holds no copy; the same pairing again is answered unchanged; and after a detach a second attach is
    /// refused by name, `INVALID`, nothing changed, its sentence saying the drafter must be loaded again. On card 0 of
    /// the process only because a drafter record's device holds an opened card (its drop releases the primary
    /// context); nothing runs on it.
    ///
    /// **Mutation.** Clone the image in `lend_drafter` instead of taking it, or skip the restore in `attach_lent`: the
    /// second attach succeeds, or the attach after a refused one is refused.
    #[test]
    #[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES for the drafter record's device"]
    fn a_drafter_image_is_lent_once_and_a_second_attach_is_refused_by_name() {
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(0)
            .expect("a card");
        let security = SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        };
        let dev = ModelDevice {
            raw: 1,
            card,
            security,
            generation: 1,
        };
        let (target, draft_model, workspace) = (10_u64, 20_u64, 21_u64);
        let shape = tenta_execution_artifact::DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 256,
            hidden_dim: 256,
            block_size: 8,
            mask_token: 0,
            target_layers: vec![1],
            layers: 2,
            heads: 8,
            kv_heads: 2,
            head_dim: 32,
            rope_base: 10_000.0,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 16,
            windows: Vec::new(),
            vocabulary: 1000,
            selector: None,
        };
        let shape = DraftShape::DFlash(shape, tenta_execution_artifact::DFlashEncoding::Q4K);
        let image: Vec<u8> = (0..4096_u32).map(|at| (at * 7 + 3) as u8).collect();
        let map = Mutex::new(Models::default());
        lock(&map).drafters.insert(
            draft_model,
            DrafterRecord {
                dev,
                security,
                workspace,
                shape: shape.clone(),
                image: Some(image.clone()),
            },
        );
        let drafter = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security,
            device_incarnation: 1,
            model: ModelHandle::new(draft_model, 1),
            workspace: WorkspaceHandle::new(workspace, 1),
            slot: 0,
            waiting: 0,
        };
        let link = (target, draft_model);
        let lend = || lock(&map).lend_drafter(target, security, &drafter);
        // the engine refuses the attach: the image and the link go back
        let lent = lend()
            .expect("the first attach")
            .expect("a drafter to lend");
        assert!(
            lock(&map).drafters[&draft_model].image.is_none(),
            "lent, not copied"
        );
        assert_eq!(lock(&map).drafter_links.get(&target), Some(&draft_model));
        // the encoding the load sealed reaches the engine with the image
        let refused_by_engine = attach_lent(&map, link, lent, |lent_shape, bytes| {
            assert_eq!((lent_shape, bytes), (&shape, image.as_slice()));
            Err(NvidiaRefusal::NotComputed("the engine refused".to_owned()))
        });
        assert!(refused_by_engine.is_err());
        assert_eq!(
            lock(&map).drafters[&draft_model].image.as_deref(),
            Some(image.as_slice())
        );
        assert!(!lock(&map).drafter_links.contains_key(&target));
        // the engine takes it: the image is given back with the attach
        let lent = lend()
            .expect("an attach after a refused one")
            .expect("a drafter");
        attach_lent(&map, link, lent, |_, bytes| {
            assert_eq!(bytes, image.as_slice());
            Ok(())
        })
        .expect("attached");
        assert!(
            lock(&map).drafters[&draft_model].image.is_none(),
            "no copy is held"
        );
        assert_eq!(lock(&map).drafter_links.get(&target), Some(&draft_model));
        // A failed replacement returns its image and restores the original
        // link. A retry of that link will not rebuild any rank.
        let replacement = 30;
        let dev = lock(&map).drafters[&draft_model].dev.clone();
        lock(&map).drafters.insert(
            replacement,
            DrafterRecord {
                dev,
                security,
                workspace,
                shape: shape.clone(),
                image: Some(image.clone()),
            },
        );
        let other = SeatContextRepr {
            model: ModelHandle::new(replacement, 1),
            ..drafter
        };
        let lent = lock(&map)
            .lend_drafter(target, security, &other)
            .expect("replacement")
            .expect("new link");
        assert!(
            attach_lent(&map, (target, replacement), lent, |_, _| Err(
                NvidiaRefusal::NotComputed("second rank refused".into())
            ))
            .is_err()
        );
        assert_eq!(
            lock(&map).drafters[&replacement].image.as_ref(),
            Some(&image)
        );
        assert_eq!(lock(&map).drafter_links.get(&target), Some(&draft_model));
        // the same pairing again is answered unchanged, never refused
        assert!(lend().expect("unchanged").is_none());
        // a detach lets the drafter go; an attach after it is refused, and the refusal changes nothing
        lock(&map).drafter_links.remove(&target);
        let refused = lend().err().expect("an attach after a detach is refused");
        // its status, record and sentence are held by the model-free
        // `reason::tests::a_refusal_names_its_rule_and_a_callers_error_names_none`
        assert!(matches!(refused, NvidiaRefusal::DrafterImageGivenBack));
        assert!(
            !lock(&map).drafter_links.contains_key(&target),
            "nothing changed"
        );
        assert!(lock(&map).drafters[&draft_model].image.is_none());
    }

    /// **A target that takes no word keeps its drafter, and the detach says so**: the link goes back, and the refusal crosses. A
    /// target that was released since has nothing to take back, and a detach that is done leaves no link.
    ///
    /// **Mutation.** Answer a refused detach as done, or leave its link out: this fails.
    #[test]
    fn a_detach_that_the_target_refuses_keeps_the_link() {
        const TARGET: u64 = 10;
        const DRAFTER: u64 = 20;
        let map = Mutex::new(Models::default());
        let detach = |answer: NvidiaResult<()>| {
            lock(&map).drafter_links.insert(TARGET, DRAFTER);
            let held = lock(&map).drafter_links.remove(&TARGET);
            let said = detach_lent(&map, (TARGET, held), || answer);
            (said, lock(&map).drafter_links.get(&TARGET).copied())
        };
        let lost = NvidiaRefusal::Driver {
            call: "engine-parked-copy-lost",
            code: -1,
        };
        let (said, link) = detach(Err(lost));
        assert!(matches!(said, Err(NvidiaRefusal::Driver { code: -1, .. })));
        assert_eq!(link, Some(DRAFTER));
        let released = NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Model);
        assert!(matches!(detach(Err(released)), (Ok(()), None)));
        assert!(matches!(detach(Ok(())), (Ok(()), None)));
    }
}
