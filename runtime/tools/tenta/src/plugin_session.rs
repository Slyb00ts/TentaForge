// =============================================================================
// File: plugin_session.rs
// Description: Loads a resident model through the plugin ABI — registration, the admitted
//              manifest, the chunk stream, the seal — and hands the serving composition what it
//              needs to build an `AdapterModelStepExecutor` over it.
// Example: let session = PluginHost::opened(&mut opening)?.seal(source, &plan)?;
//              let (executor, kept) = session.into_executor(declarations, versions, attestation)?;
// =============================================================================

//! **The binary's ABI load (ADR-0034 Stage 3, slice S3).**
//!
//! **Every command loads its model here**, and since ADR-0034 Stage 3 S8 there is no other road:
//! the backend is registered in a registry this session owns and hosted in this process
//! (`crate::backend`'s one door), the file is admitted with the manifest produced in the same pass
//! (ADR-0035), the resident metadata, constants and weights are streamed as the writes the
//! manifest describes and checked by the backend leaf by leaf, and the model is sealed into the
//! workspace the policy below cut. Nothing here decides a placement: the policy carries the fit
//! the command line asked for (`--vram-budget`, `--kv-positions`, `--weights-on-card`,
//! `--kv-in-host`, the seats and the window), and the backend fits the pool and the weights to the
//! card exactly as the deleted engines did (TF-P02-068).
//!
//! **The seal attaches the workspace.** `begin_model_load` hands back the workspace cut for the
//! policy and `seal_model` makes the model resident in it; ABI 9's `attach_workspace` only
//! re-attaches that same workspace under the same policy, so there is no separate attach step.
//!
//! **What leaves here** is a [`PluginSession`]: the typed fronts of one sealed model, its binding,
//! and the capacity figures the command line fits its served window to. Only
//! [`PluginSession::into_executor`] turns it into an executor, because the pinned versions the
//! executor serves are the composition's, and the composition is built after the window is known.
//!
//! The load itself ([`PluginSession::over_fronts`]) takes the model port and the artifact as
//! parameters, so the same code loads the conforming fixture in the tests below, without a card.

use std::io;
use std::num::NonZeroUsize;
use std::path::Path;
use std::rc::Rc;
use tenta_serving::RequestSlotId;
use tenta_serving::ServingRefusal;
use tenta_serving::execute::{
    AdapterModelStepExecutor, AdapterModelStepExecutorOptions, AttestationProvider,
    BackendDeclarations, ModelBinding,
};
use tenta_serving::model::{AdmittedModel, AdmittedModelSnapshot};
use tenta_serving::plugin::{
    AllocationFront, ArtifactRepr, BackendCreateInfo, BackendFront, BindInfoRepr, ContentHashRepr,
    DeviceFront, EventRetentionPolicy, ExecutableFront, ExecutionBufferBinding,
    ExecutionBufferRepr, ExecutionFront, ExecutionResourceOwner, KvBlockBytesRepr, ModelCall,
    ModelFront, ModelLoadFront, ModelLoadWorkspacePairFront, ModelOperation, ModelPort,
    ModelShapeRepr, ModelSnapshotRepr, PLUGIN_ABI_VERSION, PlacementCapabilitiesRepr,
    PlacementReportRepr, PluginResult, ProfileRefRepr, SeatCapacityRepr, SecurityEnvelope,
    SliceRepr, WorkingSetRepr, WorkspaceFront, WorkspacePolicyRepr,
};
use tenta_serving::producer::{ManifestProducer, ProducerPass, SequentialCause};

/// The body every original source row of this binary holds: the command's own prepared source
/// slot (ADR-0035 source-parent decision, "the same concrete row-body type").
pub(crate) type SourceBody = Rc<OriginalPreparedSourceSlot>;

/// This binary's command-owned source parent over its prepared source slots.
pub(crate) type SourceParent = tenta_serving::plugin::OriginalSourceParent<SourceBody>;

/// A refused source-parent construction, retained whole with its first cause.
type RefusedSourceParent =
    Option<Box<tenta_serving::plugin::OriginalSourceParentConstruction<SourceBody>>>;

/// One synchronous source operation of this binary's parent.
type SourceOperation<'a> = tenta_serving::plugin::CurrentSourceOperation<'a, SourceBody>;

/// The envelope every call of this process's one load and its executor carries.
///
/// One process, one local tenant and one security context, which is what the direct path's
/// `single_context` isolation declaration says too.
const SECURITY: SecurityEnvelope = SecurityEnvelope {
    security_context: 1,
    tenant: 1,
};

/// The input allocation one step's payload is written into: a prefill chunk of the configured
/// width is a few kilobytes, and the payload framing refuses one that does not fit by name.
pub(crate) const INPUT_BYTES: u64 = 64 * 1024;

/// **What the device probe holds, at least**: a mebibyte, in whole granules of the device's own
/// report — the amount conformance check 24 holds, so the line and the check ask the same question
/// (TF-P02-068 slice S6; the review's R1-4 and R2-4).
const PROBE_BYTES: u64 = 1 << 20;

/// **The staging slots this host asks a streaming window for** (ADR-0040): the backend stages
/// through two and refuses any other count.
const STREAMING_SLOTS: u64 = 2;

/// How many live event records the host session may hold at once (ADR-0026, ADR-0036). A waited
/// record is not retained, so this bounds what is in flight, which is a handful per step.
const EVENT_RECORDS: usize = 1 << 16;

/// **A backend's prompt pass, held to admit the one this binary's serving composition cuts**
/// (`read_placement` says which three places read the compiled chunk, and why): the composition's
/// chunk must not be longer than the backend's pass, or the load is refused before it begins,
/// naming both.
///
/// **Not longer, rather than equal** (TF-P02-077 slice S1): ABI 19's `prefill_chunk_positions` is
/// the longest pass a backend runs, and the policy's prefill chunk is any pass within it — AMD's is
/// exactly the composition's 256, Metal's is 512 and runs passes of 256 as well. The pass this host
/// then asks for, sizes the working set for and pads the window by is the composition's
/// ([`PlacementReports::serving_pass`]), so nothing is sized for a pass the composition never cuts.
pub(crate) fn admit_backend_pass(reported: u64) -> io::Result<()> {
    if reported >= crate::serve::chunk_tokens_per_prefill_chunk() {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "the backend reports a prompt pass of {reported} positions and this binary's serving \
             composition cuts passes of {}; it loads no model on a backend whose pass is shorter",
            crate::serve::chunk_tokens_per_prefill_chunk()
        ),
    ))
}

/// **What the command line decided the workspace is**, before anything is loaded.
///
/// The same five decisions the direct roots hand `DenseEngine::open_with_pool` and
/// `MixedEngine::open_with_cache`, in the backend's own vocabulary, so the ABI workspace is cut
/// from the numbers the direct engine would have been cut from.
#[derive(Clone)]
pub(crate) struct WorkspacePlan {
    pub seats: u32,
    pub context: u64,
    pub pool: tenta_serving::placement::KvPoolSize,
    pub weights_on_card: tenta_serving::placement::WeightsOnCard,
    pub kv_in_host: u64,
    /// **The weight tiers set on the load before its first write** (ADR-0040): a disk tier the host
    /// decided before the load, or `None`, which places the weights as every load before ABI 15.
    pub tiers: Option<tenta_serving::plugin::WeightTiersRepr>,
    /// **The prompt pass the backend is cut for** (ABI 19, ADR-0039 amendment of 2026-10-06): its
    /// own `prefill_chunk_positions`, read before the load, sent back as the policy's prefill chunk.
    pub prefill_chunk: u64,
    /// **The cards this model is spanned across** (ABI 21 group 23), or `None` for one card.
    pub span: Option<SpanPlan>,
}

/// **A model's layers divided between cards** (ABI 21 group 23), or **run on every card as a
/// tensor-parallel group** (ABI 23 group 25): the cards after the one the load begins on, by the
/// ordinal each is opened at, and either the layer each stage's range ends at — one end a card,
/// the first card's included, the last the model's layer count — or what the backend answered each
/// rank holds.
#[derive(Clone)]
pub(crate) struct SpanPlan {
    pub peers: Vec<u64>,
    /// **The byte budget of each rank's own card** (ABI 94), in rank order: zero, or none at all, for the load's pool.
    pub rank_pools: Vec<u64>,
    /// The layer ends of a span of stages; empty for a tensor group.
    pub ends: Vec<u32>,
    /// **Each stage's cached layers**, a span of stages, the share of the pool its card holds (empty for a tensor group).
    pub stage_cached: Vec<u64>,
    /// **The group's ranks as the backend's `get_tensor_placement` answered them** (ABI 23 group
    /// 25), rank by rank, for a span declared `--span tensor`; `None` for a span of stages. The
    /// load declares the group with `span_tensor`, and each rank's ledger is held to its answer.
    pub tensor: Option<Vec<tenta_serving::plugin::TensorPlacementRepr>>,
    /// **The span's plan, as the planner was asked it before the load** (ADR-0049 slice S24-11):
    /// asked again after the load with the links the backend measured (`get_tensor_links`).
    pub replan: Option<SpanReplan>,
    /// **The one pool every stage cuts**: a pool asked to fit the card becomes the positions the
    /// smallest stage's card holds, because the stages share one block table; a declared pool is
    /// sent as declared.
    pub pool: tenta_serving::placement::KvPoolSize,
    /// The first card's placement report, which the served window is read off.
    pub first_reports: Rc<PlacementReports>,
    /// **This process as one member of a group across processes** (`--member`, ABI 25 group 27):
    /// the relay its plugin connects to, held for the model's life, and the member the load joins
    /// with in place of `span_tensor`. `None` for a model one process runs.
    pub member: Option<MemberRun>,
}

/// **A member of a tensor group across processes, as a load joins it** (ABI 25 group 27, ADR-0049
/// slice S24-13a).
#[derive(Clone)]
pub(crate) struct MemberRun {
    /// The host's relay and its connections to the other members, held open while the model is:
    /// dropped, the member's link ends and its group is fenced.
    pub _relay: Rc<tenta_serving::member::GroupRelay>,
    /// What `join_tensor_group` names: the group, this member's first rank, the relay and its key.
    pub member: tenta_serving::plugin::TensorMemberRepr,
    /// **The ranks this member runs**: one a card, or — an emulated member (ADR-0049 slice
    /// S24-13b, `--diagnostics tp-emulate=k` beside `--member`, bug-finding only) — `k` on its one card.
    pub local: usize,
    /// **The slot count every member cuts** (TF-P02-026): the least the members derived on their
    /// own cards, as they agreed at the mesh, so every rank holds the same slots.
    pub slots: usize,
}

/// **What the span's plan was computed from, kept to be asked again with measured links** (ABI 23
/// group 25): the topology, the model, the context and the declaration, and the card index each
/// rank runs on, in rank order.
#[derive(Clone)]
pub(crate) struct SpanReplan {
    pub topology: tenta_serving::stages::TopologyDescription,
    pub model: tenta_serving::stages::ModelSpec,
    pub context: tenta_serving::stages::ContextTarget,
    pub declared: tenta_serving::stages::Declared,
    pub ranks: Vec<u32>,
}

impl WorkspacePlan {
    /// The plan as the ABI carries it.
    pub(crate) fn policy(&self) -> io::Result<WorkspacePolicyRepr> {
        use tenta_serving::placement::{KvPoolSize, WeightsOnCard};
        let (pool_kind, pool_value) = match self.pool {
            KvPoolSize::Whole => (WorkspacePolicyRepr::POOL_WHOLE, 0),
            KvPoolSize::Positions(positions) => (
                WorkspacePolicyRepr::POOL_POSITIONS,
                u64::try_from(positions)
                    .map_err(|_| io::Error::other("a pool of positions this host cannot name"))?,
            ),
            KvPoolSize::FitDevice => (WorkspacePolicyRepr::POOL_FIT_DEVICE, 0),
            // under the one-budget accounting the byte budget is `P`, one budget for everything a sequence holds
            KvPoolSize::FitBudget(bytes) if crate::precision::names_pool_accounting() => {
                (WorkspacePolicyRepr::POOL_ONE_BUDGET, bytes)
            }
            KvPoolSize::FitBudget(bytes) => (WorkspacePolicyRepr::POOL_FIT_BUDGET, bytes),
        };
        let (weights_on_card_kind, weights_on_card_value) = match self.weights_on_card {
            WeightsOnCard::Fit => (WorkspacePolicyRepr::WEIGHTS_FIT, 0),
            WeightsOnCard::Whole => (WorkspacePolicyRepr::WEIGHTS_WHOLE, 0),
            WeightsOnCard::AtMost(bytes) => (WorkspacePolicyRepr::WEIGHTS_AT_MOST, bytes),
        };
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind,
            pool_reserved: 0,
            pool_value,
            weights_on_card_kind,
            weights_on_card_value,
            kv_in_host: self.kv_in_host,
            seats: self.seats,
            seats_reserved: 0,
            selected_context: self.context,
            prefill_chunk_tokens: self.prefill_chunk,
        };
        policy.admit().map_err(|refusal| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("the workspace policy the command line built was refused: {refusal}"),
            )
        })?;
        Ok(policy)
    }
}

/// What a load begins with: the encoded manifest, its content address, the admitted snapshot, and
/// every destination encoding the manifest's tensors name — what the host holds the backend's
/// capability row to before the load begins (ADR-0012 amendment).
pub(crate) struct LoadArtifact {
    pub manifest: Vec<u8>,
    pub hash: ContentHashRepr,
    pub snapshot: ModelSnapshotRepr,
    pub destinations: Vec<u32>,
}

/// **The destinations of a manifest's tensors, each once, in increasing order.**
pub(crate) fn destination_encodings(encodings: impl Iterator<Item = u32>) -> Vec<u32> {
    let mut codes: Vec<u32> = encodings.collect();
    codes.sort_unstable();
    codes.dedup();
    codes
}

/// **Every destination the manifest names is one the backend's capability row advertises**
/// (ADR-0012 amendment: "A manifest whose destination the capability row does not advertise is
/// refused before `begin_model_load`"). Nothing is decoded on a guess and nothing is transcoded to
/// a format the backend has: the load is refused, naming the first code it does not compute.
pub(crate) fn admit_destinations(
    capability: &tenta_serving::plugin::ModelArtifactLoadCapabilityRepr,
    destinations: &[u32],
) -> io::Result<()> {
    match destinations
        .iter()
        .find(|code| !capability.advertises(**code))
    {
        None => Ok(()),
        Some(code) => Err(io::Error::other(format!(
            "the backend does not advertise destination encoding {code}, which the manifest names; \
             the load is refused before it begins"
        ))),
    }
}

/// **Asks the backend which encodings it computes for the load's profile.**
fn load_capability(
    port: &ModelPort,
    source: &SourceOperation<'_>,
    device: &DeviceFront,
    profile: ProfileRefRepr,
) -> io::Result<tenta_serving::plugin::ModelArtifactLoadCapabilityRepr> {
    let begun = port
        .try_begin_call(ModelOperation::GetModelLoadCapability)
        .map_err(|refusal| refused("asking the load capability", &refusal))?;
    let ModelCall::GetModelLoadCapability(call) = begun else {
        return Err(wrong_call(ModelOperation::GetModelLoadCapability, &begun));
    };
    let mut prepared = call
        .prepare(source, SECURITY, device, profile)
        .map_err(|refusal| refused("asking the load capability", &refusal))?;
    prepared
        .check_authenticated_owner()
        .map_err(|refusal| refused("asking the load capability", &refusal))?;
    prepared
        .dispatch()
        .settle_with(|result| result)
        .map_err(|refusal| refused("asking the load capability", &refusal))
}

/// One write of a load, as the model port takes it.
pub(crate) struct LoadChunk<'bytes> {
    pub component: u32,
    pub offset: u64,
    pub bytes: &'bytes [u8],
    pub hash: ContentHashRepr,
}

/// A refusal on the way through the producer's upload, which speaks `ServingRefusal`.
struct LoadFailure(io::Error);

impl From<ServingRefusal> for LoadFailure {
    fn from(refusal: ServingRefusal) -> Self {
        Self(io::Error::other(refusal.to_string()))
    }
}

/// The typed fronts of one sealed model. Held for as long as the model serves: the binding names
/// these handles, and a front dropped early would retire the child the binding points at.
struct Sealed {
    _load: ModelLoadFront,
    workspace: WorkspaceFront,
    /// The sealed model itself. Read as well as held: a failure after the seal releases it rather
    /// than dropping the front and leaving the model resident on the card.
    front: ModelFront,
    binding: ModelBinding,
}

/// **What an executor's session keeps beside it** ([`PluginSession::into_executor`]): the drafter, the sealed model, the
/// peer devices, the port, the registration and the source, dropped in that order (fields drop in declaration order),
/// and the model words a served model still asks while its executor runs.
pub(crate) struct KeptSession {
    _drafter: Option<HeldDrafter>,
    sealed: Sealed,
    _peer_devices: Vec<DeviceFront>,
    port: Rc<ModelPort>,
    _registration: Rc<dyn std::any::Any>,
    _source: Option<Rc<OriginalPreparedSourceSlot>>,
    source_parent: Rc<SourceParent>,
    source_row: usize,
    _member_relay: Option<Rc<tenta_serving::member::GroupRelay>>,
    _tower: Option<HeldTower>,
}

impl KeptSession {
    /// **A reference recording's latent patches** (ABI 87, group 51 `encode_reference`): `samples` whole patches at the
    /// model's reference rate, `latents` their patches frame-major; answers the patch count.
    pub(crate) fn encode_reference(&self, samples: &[f32], latents: &mut [f32]) -> io::Result<u64> {
        let doing = "encoding a reference recording";
        sourced(&self.source_parent, self.source_row, doing, |source| {
            let call = self
                .port
                .try_begin_call(ModelOperation::EncodeReference)
                .map_err(|refusal| refused(doing, &refusal))?;
            let ModelCall::EncodeReference(call) = call else {
                return Err(wrong_call(ModelOperation::EncodeReference, &call));
            };
            let mut prepared = call
                .prepare(source, SECURITY, &self.sealed.front)
                .map_err(|refusal| refused(doing, &refusal))?;
            prepared
                .check_authenticated_owner()
                .map_err(|refusal| refused(doing, &refusal))?;
            prepared
                .dispatch_encode_reference(samples, latents)
                .settle_with(|result| result)
                .map_err(|refusal| refused(doing, &refusal))
        })
    }
}

pub(crate) struct OriginalPublicationBody {
    execution: Option<ExecutionFront>,
    port: Option<Rc<ModelPort>>,
    registration: Option<Rc<dyn std::any::Any>>,
    backend: Option<BackendFront>,
    device: Option<DeviceFront>,
    load: Option<ModelLoadFront>,
    workspace: Option<WorkspaceFront>,
    model_front: Option<ModelFront>,
    writes_entered: usize,
    writes_returned: usize,
    written: usize,
    seal_entered: bool,
    abort_entered: bool,
    abort_reply: Option<io::Result<()>>,
    entered: bool,
    returned: bool,
    first_plugin_refusal: Option<tenta_serving::plugin::PluginRefusal>,
    first_io_refusal: Option<io::Error>,
    first_write_diagnostic: Option<io::Error>,
    load_reply_refusal: Option<io::Error>,
    returned_io_refusal: Option<io::Error>,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

impl OriginalPublicationBody {
    const fn prepare() -> Self {
        Self {
            execution: None,
            port: None,
            registration: None,
            backend: None,
            device: None,
            load: None,
            workspace: None,
            model_front: None,
            writes_entered: 0,
            writes_returned: 0,
            written: 0,
            seal_entered: false,
            abort_entered: false,
            abort_reply: None,
            entered: false,
            returned: false,
            first_plugin_refusal: None,
            first_io_refusal: None,
            first_write_diagnostic: None,
            load_reply_refusal: None,
            returned_io_refusal: None,
            panic: None,
        }
    }
}

/// **A drafter that yielded its room** (TF-P02-132): the model, its count beside the drafter (zero:
/// the pool is refused beside it), its count without, and the reason word its lines name.
pub(crate) type DrafterYield = (String, usize, usize, &'static str);

/// **One model, resident through the plugin ABI, and not yet an executor.**
/// **What the seal noted of a model's pool** (`note_pool_held_by_rank`'s arguments): the cards, the rank costs the pool was
/// shared by, and its mapped bytes at the seal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PoolNoted {
    pub(crate) cards: Vec<u64>,
    pub(crate) costs: Vec<u64>,
    pub(crate) bytes: u64,
}

pub(crate) struct PluginSession {
    /// The backend this session's model was sealed on (`PluginHost`'s): its executor attests and
    /// stamps measurements against this one.
    chosen: crate::backend::Backend,
    source: Option<Rc<OriginalPreparedSourceSlot>>,
    /// The command's source parent and this model's row in it: every later model call of this
    /// session runs under a fresh loan of that row (ADR-0035).
    source_parent: Rc<SourceParent>,
    source_row: usize,
    execution: ExecutionFront,
    backend: BackendFront,
    device: DeviceFront,
    sealed: Sealed,
    model: Option<Rc<AdmittedModel>>,
    vocabulary: u32,
    seats: u32,
    prefix_store_budget: Option<u64>,
    /// The host bytes a hybrid model's recurrent snapshot store may hold (ADR-0053), set once the
    /// executor is bound; `None` asks nothing.
    snapshot_budget: Option<u64>,
    /// Who is told what the executor built from this session did. See
    /// [`AdapterModelStepExecutorOptions::observer`].
    observer: Option<tenta_serving::execute::ExecutorObserver>,
    /// **The DFlash drafter model loaded beside this one and attached to it** (TF-P02-021, ABI 20
    /// group 22), or `None`. Held with the session and then with the executor's resources.
    drafter: Option<HeldDrafter>,
    /// **The other cards a spanned model's stages run on** (ABI 21 group 23), opened on this
    /// session's backend and held for the model's life.
    peer_devices: Vec<DeviceFront>,
    /// **The port the fronts were issued by**, kept by name rather than inside the box below,
    /// because a failed load has to give the backend its session back: `abort_model_load` and
    /// `release_model` are calls, and a call needs the port. Declared after the fronts and before
    /// the registration, which is the order these are dropped in.
    ///
    /// Shared since S7: several models resident in one process are sealed through **one** port, so
    /// the last session to be dropped is the one that lets go of it.
    port: Rc<ModelPort>,
    /// Whatever the caller registered the port through (the registration and its registry, or a
    /// test's host): what the fronts need to keep naming a live plugin, in no particular type,
    /// because nothing reads it again. Shared for the reason the port is.
    registration: Rc<dyn std::any::Any>,
    /// **The relay of a member of a group across processes** (ABI 25 group 27), held with the
    /// model and dropped after it, so the member's link outlives every word its model runs; and
    /// the mark that this executor's every word decision must be the other members' too.
    member_relay: Option<Rc<tenta_serving::member::GroupRelay>>,
    /// **The words this session's executor states to the other members** (ADR-0049 slice
    /// S24-13b): set on the leading member of a server across processes, taken by the serving
    /// composition that wraps the executor (`member_words::MirroredExecutor`).
    leading_words: Option<tenta_serving::member::MemberWords>,
    /// **The card a replica of a group runs on** (ADR-0061 prerequisite P1), whose context the
    /// serving composition attests its answers against; `None` for every other model, which is
    /// attested against the selected card (`--devices <card>`), as before.
    attested_card: Option<u64>,
    /// **The vision tower loaded beside this model** (TF-P02-136, ADR-0065, `--mmproj`), or
    /// `None`: a model of its own on its own source row, paired with this one by `attach_tower`
    /// once the serving runtime is built. Declared last, so it is dropped after every front of
    /// this model: the tower is given back after the text model that reads it.
    tower: Option<HeldTower>,
    /// **The pool the seal noted on each card** (`cards`, the rank costs it was shared by, the bytes), read again once the
    /// serving composition took its anchor seat ([`crate::note_the_pool_grown`]): under one budget the anchor's state
    /// record is mapped from `P` after the seal's note (AMD's vram_parts gap of 2026-11-21).
    pool_noted: Option<PoolNoted>,
    /// **What the start-up lines said of this model** ([`Self::with_start_figures`]), handed to its
    /// serving composition for `GET /v1/stats`; `None` until the seal's lines are printed.
    start_figures: Option<tenta_serving::StartFigures>,
    /// **The bytes one block of this model's pool costs by its plan** (group 18's block report, the key and value bytes
    /// a block over every cached layer), read at the seal for a model whole on one card and handed to its executor,
    /// which converts a shortfall in bytes to blocks through it ([`pool_block_bytes`]: a group's ranks and a span's
    /// stages summed). `None` where the word did not answer.
    kv_block_bytes: Option<u64>,
    /// **The same block's bytes on each card that holds it**, in order ([`pool_block_bytes_by_card`]: a group's ranks,
    /// a span's stages, or the one card); empty where the word did not answer. What a drafter ring's ask is counted
    /// by, card by card ([`crate::backend::ring_blocks_by_card`]).
    kv_block_bytes_by_card: Vec<u64>,
    /// **The positions a block of a sliced group's table holds** (ADR-0049 amendment of 2026-12-12,
    /// `tenta_serving::slots::table_block_positions`): `16 · s` where an in-process tensor group of a layered shape is
    /// cut in sequence slices, handed to its executor; `None` otherwise (the device's own block).
    table_block: Option<usize>,
}

impl std::fmt::Debug for PluginSession {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PluginSession")
            .field("vocabulary", &self.vocabulary)
            .field("seats", &self.seats)
            .field("binding", &self.sealed.binding)
            .finish_non_exhaustive()
    }
}

/// A plugin refusal in this binary's error type, naming what was being done.
fn refused(doing: &str, refusal: &dyn std::fmt::Display) -> io::Error {
    io::Error::other(format!("{doing}: {refusal}"))
}

/// The port answered a call that is not the one it was asked to begin.
fn wrong_call(asked: ModelOperation, answered: &ModelCall<'_>) -> io::Error {
    io::Error::other(format!(
        "the model port was asked to begin {asked:?} and answered {:?}",
        answered.operation()
    ))
}

/// **Begins the load**, answering the load and workspace pair the backend cut for `policy`.
///
/// A function of its own for the reason [`seal`] is one: the call it begins borrows the port, and
/// the port has to be moved into the session that keeps it once the load is over.
fn begin(
    port: &ModelPort,
    source: &SourceOperation<'_>,
    device: &DeviceFront,
    artifact: &LoadArtifact,
    policy: &WorkspacePolicyRepr,
) -> io::Result<ModelLoadWorkspacePairFront> {
    let begun = port
        .try_begin_call(ModelOperation::BeginModelLoad)
        .map_err(|refusal| refused("beginning the model load", &refusal))?;
    // **A `let … else` over the one variant, not a `_` arm.** `ModelCall` is a closed enum of nine
    // and a wildcard would silently swallow a port that answered another call — the arm a critic
    // reaches for first (CRITIC-PROTOCOL lens 1). The refusal names both operations.
    let ModelCall::BeginModelLoad(call) = begun else {
        return Err(wrong_call(ModelOperation::BeginModelLoad, &begun));
    };
    let mut prepared = call
        .prepare(
            source,
            SECURITY,
            device,
            &artifact.manifest,
            artifact.hash,
            &artifact.snapshot,
            policy,
        )
        .map_err(|refusal| refused("beginning the model load", &refusal))?;
    prepared
        .check_authenticated_owner()
        .map_err(|refusal| refused("beginning the model load", &refusal))?;
    prepared
        .dispatch()
        .settle_with(|result| result)
        .map_err(|refusal| refused("beginning the model load", &refusal))
}

/// **One write of the load**, the manifest's own leaf grid checked by the backend.
fn write_chunk(
    port: &ModelPort,
    source: &SourceOperation<'_>,
    load: &ModelLoadFront,
    chunk: &LoadChunk<'_>,
) -> io::Result<()> {
    let begun = port
        .try_begin_call(ModelOperation::WriteModelChunk)
        .map_err(|refusal| refused("writing a model chunk", &refusal))?;
    let ModelCall::WriteModelChunk(call) = begun else {
        return Err(wrong_call(ModelOperation::WriteModelChunk, &begun));
    };
    let mut prepared = call
        .prepare(
            source,
            SECURITY,
            load,
            chunk.component,
            chunk.offset,
            chunk.bytes,
            chunk.hash,
        )
        .map_err(|refusal| refused("writing a model chunk", &refusal))?;
    prepared
        .check_authenticated_owner()
        .map_err(|refusal| refused("writing a model chunk", &refusal))?;
    prepared
        .dispatch()
        .settle_with(|result| result)
        .map_err(|refusal| refused("writing a model chunk", &refusal))
}

/// **Sets the load's weight tiers** (ADR-0040), between its begin and its first write.
fn set_weight_tiers(
    port: &ModelPort,
    source: &SourceOperation<'_>,
    load: &ModelLoadFront,
    tiers: &tenta_serving::plugin::WeightTiersRepr,
) -> io::Result<()> {
    let begun = port
        .try_begin_call(ModelOperation::SetWeightTiers)
        .map_err(|refusal| refused("setting the load's weight tiers", &refusal))?;
    let ModelCall::SetWeightTiers(call) = begun else {
        return Err(wrong_call(ModelOperation::SetWeightTiers, &begun));
    };
    let mut prepared = call
        .prepare(source, SECURITY, load, tiers)
        .map_err(|refusal| refused("setting the load's weight tiers", &refusal))?;
    prepared
        .check_authenticated_owner()
        .map_err(|refusal| refused("setting the load's weight tiers", &refusal))?;
    prepared
        .dispatch()
        .settle_with(|result| result)
        .map_err(|refusal| refused("setting the load's weight tiers", &refusal))
}

/// **Sets the load's own disk directory** (ABI 66 group 46), between its begin and its first write: where the backend
/// makes the load's own unnamed disk files (the key/value disk tier's, plan role `kv-disk-store`).
fn set_disk_directory(
    port: &ModelPort,
    source: &SourceOperation<'_>,
    load: &ModelLoadFront,
    directory: &tenta_serving::plugin::DiskDirectoryRepr,
) -> io::Result<()> {
    let begun = port
        .try_begin_call(ModelOperation::SetDiskDirectory)
        .map_err(|refusal| refused("setting the load's disk directory", &refusal))?;
    let ModelCall::SetDiskDirectory(call) = begun else {
        return Err(wrong_call(ModelOperation::SetDiskDirectory, &begun));
    };
    let mut prepared = call
        .prepare(source, SECURITY, load, directory)
        .map_err(|refusal| refused("setting the load's disk directory", &refusal))?;
    prepared
        .check_authenticated_owner()
        .map_err(|refusal| refused("setting the load's disk directory", &refusal))?;
    prepared
        .dispatch()
        .settle_with(|result| result)
        .map_err(|refusal| refused("setting the load's disk directory", &refusal))
}

/// **Declares the load's stages** (ABI 21 group 23), between its begin and its first write:
/// each stage's device and the layer its range ends at.
fn span_model(
    port: &ModelPort,
    source: &SourceOperation<'_>,
    load: &ModelLoadFront,
    stages: &[(&DeviceFront, u32)],
) -> io::Result<()> {
    let begun = port
        .try_begin_call(ModelOperation::SpanModel)
        .map_err(|refusal| refused("spanning the load across devices", &refusal))?;
    let ModelCall::SpanModel(call) = begun else {
        return Err(wrong_call(ModelOperation::SpanModel, &begun));
    };
    let mut prepared = call
        .prepare(source, SECURITY, load, stages)
        .map_err(|refusal| refused("spanning the load across devices", &refusal))?;
    prepared
        .check_authenticated_owner()
        .map_err(|refusal| refused("spanning the load across devices", &refusal))?;
    prepared
        .dispatch()
        .settle_with(|result| result)
        .map_err(|refusal| refused("spanning the load across devices", &refusal))
}

/// **Runs the load as a tensor-parallel group** (ABI 23 group 25), between its begin and its first
/// write: every rank's device, in rank order, the loading device first.
fn span_tensor(
    port: &ModelPort,
    source: &SourceOperation<'_>,
    load: &ModelLoadFront,
    ranks: &[(&DeviceFront, u64)],
    policy: &WorkspacePolicyRepr,
) -> io::Result<()> {
    let begun = port
        .try_begin_call(ModelOperation::SpanTensor)
        .map_err(|refusal| refused("running the load as a tensor-parallel group", &refusal))?;
    let ModelCall::SpanTensor(call) = begun else {
        return Err(wrong_call(ModelOperation::SpanTensor, &begun));
    };
    let mut prepared = call
        .prepare(source, SECURITY, load, ranks, policy)
        .map_err(|refusal| refused("running the load as a tensor-parallel group", &refusal))?;
    prepared
        .check_authenticated_owner()
        .map_err(|refusal| refused("running the load as a tensor-parallel group", &refusal))?;
    prepared
        .dispatch()
        .settle_with(|result| result)
        .map_err(|refusal| refused("running the load as a tensor-parallel group", &refusal))
}

/// **Joins the load to a tensor group across plugin instances** (ABI 25 group 27), between its begin
/// and its first write: this member's devices, in rank order, the loading device first.
fn join_tensor_group(
    port: &ModelPort,
    source: &SourceOperation<'_>,
    load: &ModelLoadFront,
    member: &tenta_serving::plugin::TensorMemberRepr,
    ranks: &[&DeviceFront],
) -> io::Result<()> {
    let what = "joining the load to a tensor-parallel group across processes";
    let begun = port
        .try_begin_call(ModelOperation::JoinTensorGroup)
        .map_err(|refusal| refused(what, &refusal))?;
    let ModelCall::JoinTensorGroup(call) = begun else {
        return Err(wrong_call(ModelOperation::JoinTensorGroup, &begun));
    };
    let mut prepared = call
        .prepare(source, SECURITY, load, member, ranks)
        .map_err(|refusal| refused(what, &refusal))?;
    prepared
        .check_authenticated_owner()
        .map_err(|refusal| refused(what, &refusal))?;
    prepared
        .dispatch()
        .settle_with(|result| result)
        .map_err(|refusal| refused(what, &refusal))
}

/// **Whether the backend behind `device` writes a step's rows into buffers the host hands it** (ABI 17 group 17
/// `model-step-rows`): its declaration carries the predicate.
fn declares_step_rows(execution: &ExecutionFront, device: &DeviceFront) -> bool {
    execution.capabilities(device).is_ok_and(|blob| {
        blob.predicates & (1 << tenta_serving::plugin::CapabilityPredicate::ModelStepRows.bit())
            != 0
    })
}

/// **Whether the backend behind `device` runs a model as a tensor-parallel group** (ABI 23 group
/// 25): its declaration carries the predicate.
fn declares_tensor_span(execution: &ExecutionFront, device: &DeviceFront) -> bool {
    execution.capabilities(device).is_ok_and(|blob| {
        blob.predicates & (1 << tenta_serving::plugin::CapabilityPredicate::TensorSpan.bit()) != 0
    })
}

/// Whether the backend answers what a sealed model is composed as (ABI 24 group 26).
fn declares_tensor_composition(execution: &ExecutionFront, device: &DeviceFront) -> bool {
    execution
        .capabilities(device)
        .is_ok_and(|blob| composition_predicates_declared(blob.predicates))
}

/// **Whether a declaration makes group 26 present**: all five predicates its presence names
/// (`model-artifact-load`, `model-execution-state`, `device-span`, `tensor-span`,
/// `tensor-composition`), read off the one group table, not bit 27 alone — a declaration missing
/// one of them offers no table to call.
fn composition_predicates_declared(predicates: u64) -> bool {
    tenta_serving::plugin::FunctionGroup::TensorComposition
        .entry()
        .presence()
        .holds_for(|predicate| predicates & (1 << predicate.bit()) != 0)
}

/// **Requests the load's compute-precision plan** (ABI 22 group 24), between its begin and its
/// first write, and answers the backend's answer: one entry per request, what it will compute.
fn set_precision_plan(
    port: &ModelPort,
    source: &SourceOperation<'_>,
    load: &ModelLoadFront,
    plan: &[tenta_serving::plugin::PrecisionRoleRepr],
) -> io::Result<Vec<tenta_serving::plugin::PrecisionRoleRepr>> {
    let begun = port
        .try_begin_call(ModelOperation::SetPrecisionPlan)
        .map_err(|refusal| refused("requesting the load's precision plan", &refusal))?;
    let ModelCall::SetPrecisionPlan(call) = begun else {
        return Err(wrong_call(ModelOperation::SetPrecisionPlan, &begun));
    };
    let mut prepared = call
        .prepare(source, SECURITY, load, plan)
        .map_err(|refusal| refused("requesting the load's precision plan", &refusal))?;
    prepared
        .check_authenticated_owner()
        .map_err(|refusal| refused("requesting the load's precision plan", &refusal))?;
    // a resident load's answer carries no arena (ABI 69: zero for any load but a graph's)
    prepared
        .dispatch()
        .settle_with(|result| result)
        .map(|answer| answer.roles)
        .map_err(|refusal| refused("requesting the load's precision plan", &refusal))
}

/// **Whether the backend behind `device` offers the compute-precision plan** (ABI 22 group 24):
/// its declaration carries the predicate. A backend that does not computes the native path only.
fn declares_precision_plan(execution: &ExecutionFront, device: &DeviceFront) -> bool {
    execution.capabilities(device).is_ok_and(|blob| {
        blob.predicates & (1 << tenta_serving::plugin::CapabilityPredicate::ComputePrecision.bit())
            != 0
    })
}

/// **The plan of a load, asked of the backend that loads it** (ABI 22): requested and its answer
/// printed where the backend offers the group; held to the native path where it does not, which
/// refuses a required lossy part before anything is written. `what` names the load on the line.
fn plan_the_load(
    execution: &ExecutionFront,
    device: &DeviceFront,
    port: &ModelPort,
    sources: (&SourceParent, usize),
    load: &ModelLoadFront,
    plan: &[tenta_serving::plugin::PrecisionRoleRepr],
    what: &str,
) -> io::Result<()> {
    if !declares_precision_plan(execution, device) {
        crate::precision::native_only(plan).map_err(io::Error::other)?;
        detail!("tenta precision_plan load={what} source=native-backend");
        return Ok(());
    }
    let (parent, row) = sources;
    let answer = sourced(
        parent,
        row,
        "requesting the load's precision plan",
        |source| set_precision_plan(port, source, load, plan),
    )?;
    detail!(
        "tenta precision_plan load={what} source=abi22 answer=\"{}\"",
        crate::precision::plan_fields(&answer)
    );
    Ok(())
}

/// **Seals the model into its workspace**, the last call of a load.
fn seal(
    port: &ModelPort,
    source: &SourceOperation<'_>,
    load: &ModelLoadFront,
    workspace: &WorkspaceFront,
) -> io::Result<ModelFront> {
    let call = port
        .try_begin_call(ModelOperation::SealModel)
        .map_err(|refusal| refused("sealing the model", &refusal))?;
    let ModelCall::SealModel(call) = call else {
        return Err(wrong_call(ModelOperation::SealModel, &call));
    };
    let mut prepared = call
        .prepare(source, SECURITY, load, workspace)
        .map_err(|refusal| refused("sealing the model", &refusal))?;
    prepared
        .check_authenticated_owner()
        .map_err(|refusal| refused("sealing the model", &refusal))?;
    prepared
        .dispatch()
        .settle_with(|result| result)
        .map_err(|refusal| refused("sealing the model", &refusal))
}

/// **Whether the backend behind `device` says why it refused** (ABI 42 group 39): its declaration
/// carries `refusal-reason`.
fn declares_refusal_reason(execution: &ExecutionFront, device: &DeviceFront) -> bool {
    execution.capabilities(device).is_ok_and(|blob| {
        blob.predicates & (1 << tenta_serving::plugin::CapabilityPredicate::RefusalReason.bit())
            != 0
    })
}

/// **Whether the backend behind `device` speaks several voice requests in one call** (ABI 43 group 40): its declaration carries `speech-batch`.
fn declares_speech_batch(execution: &ExecutionFront, device: &DeviceFront) -> bool {
    execution.capabilities(device).is_ok_and(|blob| {
        blob.predicates & (1 << tenta_serving::plugin::CapabilityPredicate::SpeechBatch.bit()) != 0
    })
}

/// **A refusal of the backend, with the reason it recorded** (ABI 42): where the backend declares
/// `refusal-reason` and recorded one for `device`, the error ends `(reason <code>: <detail>)`, the
/// text an operator and the HTTP client are told. Anything else leaves the error as it was, so a
/// backend without the group still reports the bare status.
fn explain_refusal(
    execution: &ExecutionFront,
    device: &DeviceFront,
    error: io::Error,
) -> io::Error {
    match recorded_reason(execution, device) {
        Some(reason) => io::Error::other(format!("{error} ({reason})")),
        None => error,
    }
}

/// **The reason the backend recorded for its last refusal on `device`** (ABI 42 group 39), as a line prints it:
/// `reason <code>: <detail>`; `None` where the backend declares no `refusal-reason` or recorded none. Read it right after
/// the refused word: the device's next word writes the next record.
fn recorded_reason(execution: &ExecutionFront, device: &DeviceFront) -> Option<String> {
    use tenta_serving::plugin::RefusalReasonRepr as Reason;
    if !declares_refusal_reason(execution, device) {
        return None;
    }
    let record = execution.refusal_reason(device).ok()?;
    match (Reason::code_name(record.code), record.text()) {
        (Some(name), Some(detail)) if record.code != Reason::NONE => {
            Some(format!("reason {name}: {}", quoted_detail(detail)))
        }
        _ => None,
    }
}

/// The models whose backend refused a streaming window, each with the backend's reason where it recorded one.
static NO_STREAMING_WINDOW: std::sync::Mutex<Vec<(String, Option<String>)>> =
    std::sync::Mutex::new(Vec::new());

/// Notes that the backend gave model `name` no streaming window, and why where it said.
fn note_no_streaming_window(name: &str, reason: Option<String>) {
    if let Ok(mut noted) = NO_STREAMING_WINDOW.lock() {
        noted.retain(|(known, _)| known != name);
        noted.push((name.to_owned(), reason));
    }
}

/// **A host-tier refusal of model `name` with the backend's own reason for giving it no streaming window**, where it
/// gave one: ` The backend streams no weights for it: <reason>.` after the refusal; otherwise the refusal as it was.
pub(crate) fn with_the_streaming_refusal(name: &str, error: io::Error) -> io::Error {
    let reason = NO_STREAMING_WINDOW.lock().ok().and_then(|noted| {
        noted
            .iter()
            .find(|(known, _)| known == name)
            .and_then(|(_, reason)| reason.clone())
    });
    match reason {
        Some(reason) if error.kind() == io::ErrorKind::InvalidInput => io::Error::new(
            error.kind(),
            format!("{error} The backend streams no weights for it: \"{reason}\"."),
        ),
        _ => error,
    }
}

/// **A reason record's detail as a line prints it**: the backend's own text, with control characters made spaces and
/// a double quote made a single one, so it cannot break out of the line or of the quotes it is printed in.
fn quoted_detail(detail: &str) -> String {
    detail
        .chars()
        .map(|c| match c {
            '"' => '\'',
            c if c.is_control() || matches!(c, '\u{2028}' | '\u{2029}') => ' ',
            c => c,
        })
        .collect()
}

/// **Gives a begun load back to the backend, and says so when it cannot.**
///
/// Best effort by construction: it runs on the way out of a failure, and the failure that brought
/// us here is the one the caller is told about. A refused abort is not swallowed — it is the case
/// where memory really is stranded — so it goes to standard error with the reason.
fn abort_the_load(
    port: &ModelPort,
    sources: (&SourceParent, usize),
    load: &ModelLoadFront,
    workspace: &WorkspaceFront,
    original: &mut Option<io::Result<()>>,
) {
    let (parent, row) = sources;
    let aborted = sourced(parent, row, "aborting the model load", |source| {
        let call = port
            .try_begin_call(ModelOperation::AbortModelLoad)
            .map_err(|refusal| refused("aborting the model load", &refusal))?;
        {
            let ModelCall::AbortModelLoad(call) = call else {
                return Err(wrong_call(ModelOperation::AbortModelLoad, &call));
            };
            let mut prepared = call
                .prepare(source, SECURITY, load, workspace)
                .map_err(|refusal| refused("aborting the model load", &refusal))?;
            prepared
                .check_authenticated_owner()
                .map_err(|refusal| refused("aborting the model load", &refusal))?;
            prepared
                .dispatch()
                .settle_with(|result| result)
                .map_err(|refusal| refused("aborting the model load", &refusal))
        }
    })
    .and_then(|()| {
        parent
            .retire_row(row)
            .map_err(|refusal| refused("retiring the aborted load's source row", &refusal))
    });
    *original = Some(aborted);
    if let Some(Err(error)) = original.as_ref() {
        eprintln!(
            "tenta plugin_load warning: the backend kept this load's session and whatever it cut \
             for it: {error}"
        );
    }
}

/// **Gives a sealed model back: its workspace first, then the model itself.**
///
/// **The order is this side's rule, not a refusal either backend makes.** ADR-0026 says
/// `release_model` answers `BUSY` while a workspace reference is live, and neither backend enforces
/// it for the workspace a load cut: AMD's `release_model` clears the reference and removes the
/// model, and the fixture answers `BUSY` only for a workspace `attach_workspace` made. The order is
/// kept because the workspace is what the seats and the pool belong to and a workspace naming a
/// model that is gone is a record of nothing — not because anything would stop us.
///
/// Best effort, for [`abort_the_load`]'s reason, and just as loudly.
fn release_the_sealed(port: &ModelPort, sources: (&SourceParent, usize), sealed: &Sealed) {
    let (parent, row) = sources;
    let workspace = release_the_workspace(port, sources, &sealed.workspace);
    let model = release_the_model(port, sources, &sealed.front);
    // **The row goes back only after both releases were answered `OK`** (ADR-0035): then the
    // device holds no source row and can close. A refused release keeps the row, and with it the
    // device, which is the case where memory really is stranded.
    if workspace
        && model
        && let Err(refusal) = parent.retire_row(row)
    {
        eprintln!(
            "tenta plugin_load warning: the source row of this released model was kept: \
                 {refusal}"
        );
    }
}

/// **Gives a drafter model and its workspace back** (TF-P02-021). The source row is the target's
/// and stays with it.
fn release_the_drafter(port: &ModelPort, sources: (&SourceParent, usize), sealed: &Sealed) {
    let workspace = release_the_workspace(port, sources, &sealed.workspace);
    let model = release_the_model(port, sources, &sealed.front);
    if !(workspace && model) {
        eprintln!("tenta plugin_load warning: the drafter model was not released whole");
    }
}

/// **A converted drafter, whichever kind**: the image its load writes and the destination encoding
/// that image declares. A DFlash image is converted from its pinned download, a MTP image is cut
/// from the served target file, NemoChonk Nano's from its pinned sidecar; all load through the same words.
pub(crate) enum DrafterImage {
    DFlash(tenta_serving::dflash::DFlashImage),
    DSpine(tenta_serving::dspine::DSpineImage),
    Mtp(tenta_serving::mtp::MtpImage),
    NanoMtp(tenta_serving::mtp::NanoMtpImage),
    NanoMixer(tenta_serving::dflash::NanoMixerImage),
}

impl DrafterImage {
    /// **The image of a pinned download**, by the entry's kind: every file of `directory` is held to its pin in the
    /// read that feeds the conversion.
    fn of_download(
        entry: &'static tenta_serving::dflash::DrafterEntry,
        directory: &Path,
    ) -> tenta_serving::ServingResult<Self> {
        let threads = std::thread::available_parallelism()
            .map_or(4, NonZeroUsize::get)
            .min(16);
        match entry.kind {
            tenta_serving::dflash::DrafterKind::DFlash
                if matches!(
                    entry.id,
                    tenta_serving::dflash::NANO_MIXER_DFLASH
                        | tenta_serving::dflash::NANO_MIXER_AFFINE
                ) =>
            {
                tenta_serving::dflash::NanoMixerImage::prepare(directory, entry.id)
                    .map(Self::NanoMixer)
            }
            tenta_serving::dflash::DrafterKind::DFlash => {
                tenta_serving::dflash::load_pinned(entry, directory, threads).map(Self::DFlash)
            }
            tenta_serving::dflash::DrafterKind::DSpine => {
                tenta_serving::dspine::load_pinned(entry, directory, threads).map(Self::DSpine)
            }
            tenta_serving::dflash::DrafterKind::Mtp => {
                tenta_serving::mtp::NanoMtpImage::load_pinned(entry, directory).map(Self::NanoMtp)
            }
        }
    }

    /// The image's bytes.
    fn bytes(&self) -> &[u8] {
        match self {
            Self::DFlash(image) => &image.bytes,
            Self::DSpine(image) => &image.bytes,
            Self::Mtp(image) => &image.bytes,
            Self::NanoMtp(image) => &image.bytes,
            Self::NanoMixer(image) => image.bytes(),
        }
    }

    /// The destination encoding the image's one weights tensor declares.
    const fn destination(&self) -> u32 {
        match self {
            Self::DFlash(image) => image.destination_encoding(),
            Self::DSpine(_) => tenta_serving::dflash::DFLASH_IMAGE_ENCODING,
            Self::Mtp(_) => tenta_serving::mtp::MTP_IMAGE_ENCODING,
            Self::NanoMtp(image) => image.head.encoding(),
            Self::NanoMixer(image) => image.encoding(),
        }
    }

    /// The load this image is written through, for a seat context of `context` positions.
    fn load(
        &self,
        context: u64,
    ) -> tenta_serving::ServingResult<tenta_serving::dflash::DFlashLoad> {
        match self {
            Self::DFlash(image) => image.load(context),
            Self::DSpine(image) => image.load(context),
            Self::Mtp(image) => image.load(context),
            Self::NanoMtp(image) => image.load(context),
            Self::NanoMixer(image) => image.load(context),
        }
    }

    /// The start-up line that says what was loaded.
    fn describe(&self, entry: &tenta_serving::dflash::DrafterEntry) -> String {
        match self {
            Self::DFlash(image) => format!(
                "tenta drafter={} kind=dflash revision={} image_bytes={} transformation={} \
                 block={} selector={} largest_reencode_error={:e}",
                entry.id,
                entry.revision,
                image.bytes.len(),
                image.transformation,
                image.shape.block_size,
                image.shape.selector.is_some(),
                image.largest_reencode_error,
            ),
            Self::DSpine(image) => format!(
                "tenta drafter={} kind=dspine revision={} image_bytes={} transformation={} \
                 block={} mlp={:?} largest_reencode_error={:e}",
                entry.id,
                entry.revision,
                image.bytes.len(),
                image.transformation,
                image.shape.block_size,
                image.shape.mlp,
                image.largest_reencode_error,
            ),
            Self::Mtp(image) => format!(
                "tenta drafter={} kind=mtp block={} image_bytes={} transformation={} \
                 source_digest={}",
                entry.id,
                image.block,
                image.bytes.len(),
                image.transformation,
                image
                    .source_digest
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>(),
            ),
            Self::NanoMixer(image) => format!(
                "tenta drafter={} kind=dflash revision={} image_bytes={} transformation={} block=16 selector=true weights={}",
                entry.id,
                entry.revision,
                image.bytes().len(),
                image.transformation(),
                if image.is_affine() {
                    "af4g64+bf16"
                } else {
                    "bf16"
                },
            ),
            Self::NanoMtp(image) => format!(
                "tenta drafter={} kind=mtp revision={} image_bytes={} transformation={}",
                entry.id,
                if entry.pins_files() {
                    entry.revision
                } else {
                    "embedded"
                },
                image.bytes.len(),
                image.transformation(),
            ),
        }
    }
}

/// **A DFlash drafter loaded on its own source row and device and attached to a model**
/// (TF-P02-021). Dropping it detaches nothing explicitly — the model it drafts for is released
/// first, or keeps the image alive until it is — and gives back, in the ABI's order, the drafter
/// model and its workspace, its source row, its device and its backend.
pub(crate) struct HeldDrafter {
    sealed: Sealed,
    port: Rc<ModelPort>,
    execution: ExecutionFront,
    opened: Option<OpenedSourceRow>,
    entry: &'static tenta_serving::dflash::DrafterEntry,
    /// **Its block when it drafts the block whole** wherever a round's verify calls hold it (a
    /// DSpine drafter, TF-P02-104); zero for every other drafter.
    whole_block: usize,
    /// **Whether it is a DFlash 2 drafter** (a DFlash drafter with the top-16 candidate selector).
    selector: bool,
    /// **What `tenta drafter_plan` said of it**, from the plan it was loaded by
    /// ([`DrafterPlan::figures`]), for `GET /v1/stats`.
    figures: tenta_serving::DrafterFigures,
    /// **What one drafting seat's records take of its card's one byte budget**
    /// ([`crate::backend::drafter_seat_record_bytes`]); `None` where its rings are allocated at its attach (a pool of
    /// seats) or the backend states no figure. One figure is the record on the drafter's own card; a drafter its
    /// group split holds one a rank.
    seat_record_bytes: Option<Vec<u64>>,
    /// **What its plan said it holds on the loading card and what its load took there**
    /// (`(planned, load_taken)`), `None` where the card could not be read: the attach adds what it
    /// takes and prints one `tenta drafter_held` line ([`PluginHost::attach_held_drafter`]).
    held_bytes: Option<(u64, u64)>,
    /// **The target it is attached to now** (its seat context, slot zero), `None` before its attach and after its
    /// detach. Read by [`Self::detach`], which every road that gives the drafter back goes through, its drop
    /// included: a backend refuses to release a drafter a target still drafts with (NVIDIA's `DrafterLent`).
    lent_to: Option<tenta_serving::plugin::SeatContextRepr>,
}

impl HeldDrafter {
    /// What its attach is planned to add on its card past what its load was measured to take: what the reading after
    /// the load is compared with ([`PluginHost::note_load_seen`]).
    pub(crate) fn attach_planned(&self) -> u64 {
        self.held_bytes
            .map_or(0, |(planned, taken)| planned.saturating_sub(taken))
    }

    /// **What its plan holds on its card, whole**: the term the attach instant of its target's load adds
    /// ([`crate::memory_ceiling::LoadPeak::at_attach`]). Not the plan less what its load took: on NVIDIA the load takes
    /// the sealed image, the attach then allocates the whole card part while the image still stands, and netting the
    /// one against the other came to zero (Spark's GB10 start of 2026-11-19), leaving the attach instant short by up to
    /// the whole card part. What the load took is already in the device's reading, so this counts it again where it
    /// was not the image: the instant errs high by that much, never low.
    pub(crate) fn card_planned(&self) -> u64 {
        self.held_bytes.map_or(0, |(planned, _)| planned)
    }

    /// **Loads `image` as a drafter model on `opened` and attaches it to `session`'s model**:
    /// begin, write, seal under the drafter profile, then `attach_drafter`. A refusal releases
    /// what was loaded and gives the row, the device and the backend back. **The host's converted
    /// image is given back once its last chunk is written, before the seal**: from the seal the
    /// plugin holds its own copy (NVIDIA's sealed image, until the attach), so the two never stand
    /// together past the plan's load peak.
    fn load(
        execution: &ExecutionFront,
        port: Rc<ModelPort>,
        opened: OpenedSourceRow,
        image: DrafterImage,
        seats: u32,
        context: u64,
        (entry, figures): (
            &'static tenta_serving::dflash::DrafterEntry,
            tenta_serving::DrafterFigures,
        ),
    ) -> io::Result<Self> {
        let whole_block = match &image {
            DrafterImage::DSpine(image) => image.shape.block_size,
            DrafterImage::NanoMixer(_)
            | DrafterImage::DFlash(_)
            | DrafterImage::Mtp(_)
            | DrafterImage::NanoMtp(_) => 0,
        };
        let selector = matches!(&image, DrafterImage::NanoMixer(_))
            || matches!(&image, DrafterImage::DFlash(image) if image.shape.selector.is_some());
        let mut unloaded = UnloadedRow {
            execution: execution.clone(),
            opened: Some(opened),
        };
        let (parent, row) = {
            let opened = unloaded
                .opened
                .as_ref()
                .ok_or_else(|| io::Error::other("the drafter row is absent"))?;
            (Rc::clone(&opened.parent), opened.row)
        };
        // **A refusal gives the row back retired** (its device and backend close with
        // `unloaded`), so the command goes on without a drafter.
        let loaded_sealed = (|| -> io::Result<Sealed> {
            let load = image
                .load(context)
                .map_err(|refusal| refused("describing the drafter load", &refusal))?;
            let artifact = LoadArtifact {
                manifest: load.manifest.clone(),
                hash: load.hash,
                snapshot: load.snapshot,
                destinations: vec![image.destination()],
            };
            // under its target's one byte budget the drafter's load names the same pool kind and accounting
            let (pool_kind, pool_value) = match crate::precision::drafter_budget() {
                Some(bytes) => (WorkspacePolicyRepr::POOL_ONE_BUDGET, bytes),
                None => (WorkspacePolicyRepr::POOL_WHOLE, 0),
            };
            let policy = WorkspacePolicyRepr {
                struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
                pool_kind,
                pool_reserved: 0,
                pool_value,
                weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_WHOLE,
                weights_on_card_value: 0,
                kv_in_host: 0,
                seats,
                seats_reserved: 0,
                selected_context: context,
                prefill_chunk_tokens: 16,
            };
            let device = &unloaded
                .opened
                .as_ref()
                .ok_or_else(|| io::Error::other("the drafter row is absent"))?
                .device;
            let (loaded, workspace) =
                sourced(&parent, row, "beginning the drafter load", |source| {
                    begin(&port, source, device, &artifact, &policy)
                })?
                .split();
            // **The drafter's plan** (ABI 22): its target's prompt pass, which its captures are cut
            // for; the rest of the drafter is its own arithmetic.
            let planned = if crate::precision::load_plan().is_some() {
                plan_the_load(
                    execution,
                    device,
                    &port,
                    (parent.as_ref(), row),
                    &loaded,
                    &crate::precision::drafter_plan_of(crate::precision::serving_pass()),
                    "drafter",
                )
            } else {
                Ok(())
            };
            if let Err(error) = planned {
                let mut reply = None;
                abort_the_load(&port, (&parent, row), &loaded, &workspace, &mut reply);
                return Err(error);
            }
            let written = load
                .chunks(image.bytes())
                .map_err(|refusal| refused("cutting the drafter writes", &refusal))
                .and_then(|chunks| {
                    for chunk in &chunks {
                        sourced(&parent, row, "writing a drafter chunk", |source| {
                            write_chunk(
                                &port,
                                source,
                                &loaded,
                                &LoadChunk {
                                    component: chunk.component,
                                    offset: chunk.offset,
                                    bytes: chunk.bytes,
                                    hash: chunk.hash,
                                },
                            )
                        })?;
                    }
                    Ok(())
                });
            // the plugin holds every byte now: the host's converted copy goes before the seal
            drop(image);
            let written = written.and_then(|()| {
                sourced(&parent, row, "sealing the drafter", |source| {
                    seal(&port, source, &loaded, &workspace)
                        .map_err(|error| explain_refusal(execution, device, error))
                })
            });
            let front = match written {
                Ok(front) => front,
                Err(error) => {
                    let mut reply = None;
                    abort_the_load(&port, (&parent, row), &loaded, &workspace, &mut reply);
                    return Err(error);
                }
            };
            let binding = ModelBinding {
                model: front.handle(),
                workspace: workspace.handle(),
                device_incarnation: front.retained_owner().device_incarnation(),
            };
            Ok(Sealed {
                _load: loaded,
                workspace,
                front,
                binding,
            })
        })();
        let sealed = match loaded_sealed {
            Ok(sealed) => sealed,
            Err(error) => {
                if let Err(refusal) = parent.retire_row(row) {
                    eprintln!(
                        "tenta plugin_load warning: the drafter's source row was kept: {refusal}"
                    );
                }
                return Err(error);
            }
        };
        Ok(Self {
            sealed,
            port,
            execution: execution.clone(),
            opened: unloaded.opened.take(),
            entry,
            figures,
            whole_block,
            selector,
            held_bytes: None,
            seat_record_bytes: None,
            lent_to: None,
        })
    }

    /// [`Self::seat_record_bytes`] as pool blocks counted card by card over `block_bytes`
    /// ([`crate::backend::ring_blocks_by_card`]), and its rings by count beside `seats` seats
    /// ([`crate::backend::drafter_rings`]).
    pub(crate) fn seat_ask(
        &self,
        backend: crate::backend::Backend,
        seats: usize,
        block_bytes: &[u64],
    ) -> Option<(usize, usize)> {
        Some((
            crate::backend::ring_blocks_by_card(self.seat_record_bytes.as_deref()?, block_bytes)?,
            crate::backend::drafter_rings(backend, Some(self.entry.kind), seats),
        ))
    }

    /// What `tenta drafter_plan` said of this drafter.
    pub(crate) const fn figures(&self) -> &tenta_serving::DrafterFigures {
        &self.figures
    }

    /// Its block when it drafts the block whole, zero otherwise.
    pub(crate) const fn whole_block(&self) -> usize {
        self.whole_block
    }

    /// Whether it is a DFlash 2 drafter (its candidate selector).
    pub(crate) const fn selector(&self) -> bool {
        self.selector
    }

    /// **Takes this drafter away from the target it is attached to** (`attach_drafter` naming a null drafter, ABI
    /// 20); nothing is sent where it is attached to none. A detach the backend refuses leaves it attached.
    fn detach(&mut self) -> tenta_serving::plugin::PluginResult<()> {
        let Some(target) = self.lent_to else {
            return Ok(());
        };
        let nobody = tenta_serving::plugin::SeatContextRepr {
            model: tenta_serving::plugin::ModelHandle::NULL,
            workspace: tenta_serving::plugin::WorkspaceHandle::NULL,
            ..target
        };
        self.execution.attach_drafter(&target, &nobody)?;
        self.lent_to = None;
        Ok(())
    }

    /// **Attaches this drafter to `session`'s model**: `attach_drafter`, naming slot zero of both.
    fn attach(&mut self, execution: &ExecutionFront, session: &PluginSession) -> io::Result<()> {
        let context_of = |binding: &ModelBinding| tenta_serving::plugin::SeatContextRepr {
            struct_size: std::mem::size_of::<tenta_serving::plugin::SeatContextRepr>(),
            security: SECURITY,
            device_incarnation: binding.device_incarnation,
            model: binding.model,
            workspace: binding.workspace,
            slot: 0,
            waiting: 0,
        };
        let target = context_of(&session.sealed.binding);
        execution
            .attach_drafter(&target, &context_of(&self.sealed.binding))
            .map_err(|refusal| {
                // the backend's record of why (ABI 42), where it keeps one
                explain_refusal(
                    execution,
                    &session.device,
                    refused("attaching the drafter", &refusal),
                )
            })?;
        self.lent_to = Some(target);
        Ok(())
    }
}

impl Drop for HeldDrafter {
    /// **The detach goes before the release, on every road** (the 3090's warning of 2026-11-19 at every exit of a
    /// drafting server: the drafter was released while its target still drafted with it, and NVIDIA's
    /// `release_model` answers `DrafterLent`): a drafter dropped while attached is first taken away from its target,
    /// so it goes before the model it drafts for wherever both are given back. A detach the backend refuses is said,
    /// and the release is still asked (a backend that refuses it keeps the drafter, and says so).
    fn drop(&mut self) {
        if let Err(refusal) = self.detach() {
            eprintln!(
                "tenta plugin_load warning: the drafter was not detached before its release: {refusal}"
            );
        }
        if let Some(opened) = self.opened.as_ref() {
            release_the_drafter(&self.port, (&opened.parent, opened.row), &self.sealed);
            if let Err(refusal) = opened.parent.retire_row(opened.row) {
                eprintln!(
                    "tenta plugin_load warning: the drafter's source row was kept: {refusal}"
                );
            }
        }
        drop(UnloadedRow {
            execution: self.execution.clone(),
            opened: self.opened.take(),
        });
    }
}

/// **A side model's encoded manifest and resident metadata, each under its address** (ABI 57 and 58): a vision tower's
/// or a Whisper model's, as the working-set word is asked beside them ([`PluginHost::tower_window`],
/// [`PluginHost::whisper_working_set`]).
pub(crate) struct ResidentArtifacts {
    manifest: Vec<u8>,
    address: ContentHashRepr,
    metadata: Vec<u8>,
    named: ContentHashRepr,
}

/// [`ResidentArtifacts`] borrowed: the manifest and the metadata, each beside its address.
pub(crate) type ResidentArtifactsRef<'a> =
    ((&'a [u8], ContentHashRepr), (&'a [u8], ContentHashRepr));

impl ResidentArtifacts {
    fn borrowed(&self) -> ResidentArtifactsRef<'_> {
        ((&self.manifest, self.address), (&self.metadata, self.named))
    }
}

/// **A side model's manifest encoded under its content address, and its resident metadata under the address the
/// manifest's resident-metadata section names**: `$artifact` is a vision tower's or a Whisper model's artifact (each
/// carries its `manifest` and its `metadata_bytes`; a macro, since this binary names neither manifest type), answering
/// `Result<ResidentArtifacts, String>`.
macro_rules! resident_artifacts {
    ($artifact:expr) => {{
        let artifact = $artifact;
        (|| -> Result<ResidentArtifacts, String> {
            let manifest = artifact
                .manifest
                .encode()
                .map_err(|error| error.to_string())?;
            let address = artifact
                .manifest
                .content_address()
                .map_err(|error| error.to_string())
                .and_then(|address| {
                    ContentHashRepr::of(&address).map_err(|error| error.to_string())
                })?;
            let section = artifact
                .manifest
                .sections
                .iter()
                .find(|section| section.kind == 1)
                .ok_or_else(|| "the manifest names no resident metadata".to_owned())?;
            let named = ContentHashRepr::of(&section.hash).map_err(|error| error.to_string())?;
            Ok(ResidentArtifacts {
                manifest,
                address,
                metadata: artifact.metadata_bytes.clone(),
                named,
            })
        })()
    }};
}

/// **A vision tower file, read and admitted before anything is placed** (TF-P02-136, `--mmproj`):
/// its resident artifact, the file's bytes its chunks are cut from, and the name its lines say.
pub(crate) struct PlannedTower {
    artifact: tenta_serving::vision_artifact::VisionArtifact,
    file: Vec<u8>,
    name: String,
}

/// **A vision tower loaded on its own source row and device** (TF-P02-136, ADR-0065), sealed under
/// its file's profile with a seat for every slot of the text model it serves, and not yet an
/// executor: the serving composition makes it one ([`Self::into_executor`]) and pairs it with the
/// text model by `attach_tower`. Held by the text model's session, after every front of it, so it
/// is given back after the text model; as an executor it gives back, in the ABI's order, its
/// model and workspace, its executable, its device, its backend and its source row, as every
/// executor built from a session does.
pub(crate) struct HeldTower {
    session: Box<PluginSession>,
    versions: tenta_serving::PinnedVersions,
    seats: u32,
    name: String,
    reader: tenta_serving::image_input::ImageReader,
}

impl HeldTower {
    /// **The tower's executor and what must outlive it**: the ordinary adapter executor over the
    /// sealed tower, one seat a slot, its pins the artifact's snapshot.
    pub(crate) fn into_executor(
        self,
    ) -> io::Result<(AdapterModelStepExecutor, Box<dyn std::any::Any>)> {
        let Self {
            session,
            versions,
            seats,
            name: _,
            reader: _,
        } = self;
        crate::serve::tower_executor(*session, seats, versions)
    }

    /// The tower file's name, as its lines say it.
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// How a client's images are read for this tower.
    pub(crate) const fn reader(&self) -> tenta_serving::image_input::ImageReader {
        self.reader
    }
}

/// **What a planned vision tower holds as one card's placement report reads it** (TF-P02-136):
/// `(device, host)` bytes at `seats` seats on the tower's own card (`tower_card`), and nothing on
/// any other — beside a model over several cards the tower is a one-card model on the first, so the
/// others' reports are read as they stand.
pub(crate) fn tower_held_on(
    tower: crate::backend::TowerSizing,
    tower_card: u64,
    ordinal: u64,
    seats: u64,
) -> (u64, u64) {
    if ordinal == tower_card {
        tower.at(seats.max(1))
    } else {
        (0, 0)
    }
}

/// Why `backend` refuses the tower file `name` of `profile`, before anything is placed.
fn tower_not_run(name: &str, profile: &str, backend: crate::backend::Backend) -> String {
    format!(
        "--mmproj {name}: no engine of the `{}` backend runs a vision tower of profile {profile}; `tenta serve` refuses \
         rather than serve without images",
        backend.as_str()
    )
}

/// Why a span of layers on `backend` refuses the tower file `name` of `profile`, before anything is placed.
fn tower_not_spanned(name: &str, profile: &str, backend: crate::backend::Backend) -> String {
    format!(
        "--mmproj {name}: a model the `{}` backend cuts by its layers over several cards reads no image rows of a tower \
         of profile {profile}; serve it on one card, or as a tensor group (--span tensor) where the model has one",
        backend.as_str()
    )
}

/// **The start-up line of a loaded vision tower** (TF-P02-136), in the shape of `tenta drafter=`:
/// what was loaded, the seats, the most rows one image may leave and the bytes a seat's region
/// holds (the backend's `get_cross_region`), what the plan counted as held and what the card
/// measured, and the time. `card` is the card the tower is on: the model's own, or the first of a
/// model over several.
fn tower_line(
    (name, profile): (&str, &str),
    card: u64,
    seats: u32,
    (rows, region_bytes): (u32, u64),
    (planned_device, planned_host, pictures): (u64, u64, u64),
    measured: Option<u64>,
    loaded_s: f64,
) -> String {
    format!(
        "tenta vision_tower={name} profile={profile} card={card} seats={seats} rows_per_image_max={rows} \
         region_bytes_per_seat={region_bytes} planned_device_bytes={planned_device} \
         planned_host_bytes={planned_host} pictures_bytes_max={pictures} measured_device_bytes={} \
         loaded_s={loaded_s:.1}",
        measured.map_or_else(|| "unread".to_owned(), |bytes| bytes.to_string()),
    )
}

/// **A source row's device and backend, given back when dropped** (the row itself is the
/// caller's to retire).
struct UnloadedRow {
    execution: ExecutionFront,
    opened: Option<OpenedSourceRow>,
}

impl Drop for UnloadedRow {
    fn drop(&mut self) {
        if let Some(opened) = self.opened.take() {
            // read before the close: while a source row is live on the device the host itself answers `BUSY` without
            // calling the plugin (ADR-0035), and the device's reason record is then certainly an earlier word's
            let by_host = opened.device.host_refuses_close();
            if let Err(refusal) = self.execution.close_device(&opened.device) {
                // **who refused, said** (the 3090's tensor-group start of 2026-11-19, `close_device answered busy`
                // with nothing to say what held the device): the host for its live rows, with their count and no
                // record; or the plugin, with the device's last reason record, marked as that since a close that wrote
                // none leaves an earlier word's
                let why = if let Some(cause) = by_host {
                    format!(" refused_by=host {cause}")
                } else {
                    use tenta_serving::plugin::RefusalReasonRepr as Reason;
                    let last = declares_refusal_reason(&self.execution, &opened.device)
                        .then(|| self.execution.refusal_reason(&opened.device).ok())
                        .flatten()
                        .filter(|record| record.code != Reason::NONE)
                        .and_then(|record| {
                            Some(format!(
                                " last_record_on_device=\"{}: {}\"",
                                Reason::code_name(record.code)?,
                                quoted_detail(record.text()?)
                            ))
                        })
                        .unwrap_or_default();
                    format!(" refused_by=plugin{last}")
                };
                eprintln!(
                    "tenta plugin_load warning: the backend kept the drafter's device: {refusal}{why}"
                );
            }
            if let Err(refusal) = self.execution.destroy(&opened.backend) {
                eprintln!(
                    "tenta plugin_load warning: the backend kept the drafter's backend: {refusal}"
                );
            }
        }
    }
}

/// **One model call under a fresh loan of `row`**, settled after it (ADR-0035 source parent).
///
/// The call's own refusal is the answer when there is one; a loan that cannot settle after a
/// successful call is a refusal of its own, because its row now retains a first cause.
fn sourced<T>(
    parent: &SourceParent,
    row: usize,
    doing: &str,
    operation: impl FnOnce(&SourceOperation<'_>) -> io::Result<T>,
) -> io::Result<T> {
    let (answer, settled) = parent
        .with_operation(row, operation)
        .map_err(|refusal| refused(doing, &refusal))?;
    let answer = answer?;
    settled.map_err(|refusal| refused(doing, &refusal))?;
    Ok(answer)
}

/// **The window a sealed model's workspace serves, as its backend reports it** (ABI 9's
/// `get_workspace_capacity`; TF-P02-079 review MEDIUM-1): the longest input the model answers in
/// one request, which a bidirectional encoder holds to what one pass of its engine reads.
fn workspace_served_window(
    port: &ModelPort,
    (parent, row): (&SourceParent, usize),
    workspace: &WorkspaceFront,
) -> io::Result<u64> {
    let doing = "reading the workspace's served window";
    sourced(parent, row, doing, |source| {
        let call = port
            .try_begin_call(ModelOperation::GetWorkspaceCapacity)
            .map_err(|refusal| refused(doing, &refusal))?;
        let ModelCall::GetWorkspaceCapacity(call) = call else {
            return Err(wrong_call(ModelOperation::GetWorkspaceCapacity, &call));
        };
        let mut prepared = call
            .prepare(source, SECURITY, workspace)
            .map_err(|refusal| refused(doing, &refusal))?;
        prepared
            .check_authenticated_owner()
            .map_err(|refusal| refused(doing, &refusal))?;
        prepared
            .dispatch()
            .settle_with(|result| result)
            .map(|capacity| capacity.served_window)
            .map_err(|refusal| refused(doing, &refusal))
    })
}

/// Releases the workspace a sealed model was attached to. See [`release_the_sealed`].
fn release_the_workspace(
    port: &ModelPort,
    (parent, row): (&SourceParent, usize),
    workspace: &WorkspaceFront,
) -> bool {
    let released = sourced(parent, row, "releasing the workspace", |source| {
        let call = port
            .try_begin_call(ModelOperation::ReleaseWorkspace)
            .map_err(|refusal| refused("releasing the workspace", &refusal))?;
        {
            let ModelCall::ReleaseWorkspace(call) = call else {
                return Err(wrong_call(ModelOperation::ReleaseWorkspace, &call));
            };
            let mut prepared = call
                .prepare(source, SECURITY, workspace)
                .map_err(|refusal| refused("releasing the workspace", &refusal))?;
            prepared
                .check_authenticated_owner()
                .map_err(|refusal| refused("releasing the workspace", &refusal))?;
            prepared
                .dispatch()
                .settle_with(|result| result)
                .map_err(|refusal| refused("releasing the workspace", &refusal))
        }
    });
    if let Err(error) = released.as_ref() {
        eprintln!(
            "tenta plugin_load warning: the backend kept this model's workspace and the pool it \
             cut: {error}"
        );
    }
    released.is_ok()
}

/// Releases a sealed model. See [`release_the_sealed`], which is what calls it.
fn release_the_model(
    port: &ModelPort,
    (parent, row): (&SourceParent, usize),
    model: &ModelFront,
) -> bool {
    let released = sourced(parent, row, "releasing the sealed model", |source| {
        let call = port
            .try_begin_call(ModelOperation::ReleaseModel)
            .map_err(|refusal| refused("releasing the sealed model", &refusal))?;
        {
            let ModelCall::ReleaseModel(call) = call else {
                return Err(wrong_call(ModelOperation::ReleaseModel, &call));
            };
            let mut prepared = call
                .prepare(source, SECURITY, model)
                .map_err(|refusal| refused("releasing the sealed model", &refusal))?;
            prepared
                .check_authenticated_owner()
                .map_err(|refusal| refused("releasing the sealed model", &refusal))?;
            prepared
                .dispatch()
                .settle_with(|result| result)
                .map_err(|refusal| refused("releasing the sealed model", &refusal))
        }
    });
    if let Err(error) = released.as_ref() {
        eprintln!(
            "tenta plugin_load warning: the backend kept this model resident on the card: {error}"
        );
    }
    released.is_ok()
}

type LayeredHostDemand = Box<
    dyn Fn(
        tenta_serving::placement::PlannedSplit,
        tenta_serving::placement::WeightsOnCard,
        &tenta_serving::plugin::PlacementCapabilitiesRepr,
        bool,
    ) -> io::Result<tenta_serving::placement::PlannedSplit>,
>;

/// **One model admitted and its manifest produced, before anything is on the card** (S7).
///
/// The split exists because the memory a model needs has to be known **before** the first model is
/// sealed: the manifest states the resident weight arena exactly, and the snapshot states the shape
/// a key-and-value position costs. `tenta serve --model a=… --model b=…` admits every model first,
/// divides the card by the owner's rule, and only then seals any of them.
pub(crate) struct PreparedModel {
    host_demand: std::cell::OnceCell<LayeredHostDemand>,
    source: tenta_serving::producer::OriginalModelProductionReady,
    artifact: LoadArtifact,
    vocabulary: u32,
    resident_weight_bytes: u64,
    weight_arena_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SourceSlotCause {
    Admission,
    Schema,
    Producer,
    Encode,
    Hash,
    Snapshot,
    SnapshotRepresentation,
    Vocabulary,
    Allocation,
    Capacity,
    ControlLayout,
    Reentry,
    Association,
    Borrow,
    Panic,
}

pub(crate) struct PreparedModelConstruction {
    publication: OriginalPublicationBody,
    pending_session: Option<PluginSession>,
    production: Option<tenta_serving::producer::OriginalModelProduction>,
    pending_source: Option<tenta_serving::producer::OriginalModelProductionReady>,
    schema: Option<tenta_serving::producer::BindingSchema>,
    schema_entered: bool,
    schema_returned: bool,
    schema_refusal: Option<ServingRefusal>,
    preparation_entered: bool,
    /// Whether the admission and the overlapped production already ran (see `admit_and_produce_stage`).
    stage_done: bool,
    preparation_returned: bool,
    encoded: Option<Vec<u8>>,
    encode_entered: bool,
    encode_returned: bool,
    encode_refusal: Option<tenta_serving::producer::ExecutionArtifactRefusal>,
    hash: Option<ContentHashRepr>,
    hash_refusal: Option<tenta_serving::plugin::PluginRefusal>,
    snapshot: Option<AdmittedModelSnapshot>,
    snapshot_refusal: Option<ServingRefusal>,
    snapshot_repr: Option<ModelSnapshotRepr>,
    snapshot_repr_refusal: Option<io::Error>,
    vocabulary_refusal: Option<ServingRefusal>,
    pending_ready: Option<PreparedModel>,
    ready: Option<Rc<PreparedModel>>,
    share_entered: bool,
    share_returned: bool,
    first_cause: Option<SourceSlotCause>,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

impl PreparedModelConstruction {
    pub(crate) const fn prepare(
        routed: tenta_serving::moe_artifact::RoutedEngine,
        products: tenta_serving::products::ProductTable,
    ) -> Self {
        Self {
            publication: OriginalPublicationBody::prepare(),
            pending_session: None,
            production: Some(tenta_serving::producer::OriginalModelProduction::prepare(
                routed, products,
            )),
            pending_source: None,
            schema: None,
            schema_entered: false,
            schema_returned: false,
            schema_refusal: None,
            preparation_entered: false,
            stage_done: false,
            preparation_returned: false,
            encoded: None,
            encode_entered: false,
            encode_returned: false,
            encode_refusal: None,
            hash: None,
            hash_refusal: None,
            snapshot: None,
            snapshot_refusal: None,
            snapshot_repr: None,
            snapshot_repr_refusal: None,
            vocabulary_refusal: None,
            pending_ready: None,
            ready: None,
            share_entered: false,
            share_returned: false,
            first_cause: None,
            panic: None,
        }
    }

    fn refuse(&mut self, cause: SourceSlotCause) {
        if self.first_cause.is_none() {
            self.first_cause = Some(cause);
        }
    }

    pub(crate) fn model(&self) -> Option<&Rc<AdmittedModel>> {
        if let Some(source) = self.production.as_ref() {
            source.model()
        } else if let Some(source) = self.pending_source.as_ref() {
            source.model()
        } else {
            self.ready.as_ref().and_then(|ready| ready.source.model())
        }
    }

    pub(crate) fn ready(&self) -> Option<&Rc<PreparedModel>> {
        self.ready.as_ref()
    }

    #[cfg(test)]
    pub(crate) const fn preparation_entered(&self) -> bool {
        self.preparation_entered
    }

    #[cfg(test)]
    pub(crate) const fn schema_entered(&self) -> bool {
        self.schema_entered
    }

    #[cfg(test)]
    pub(crate) fn production(&self) -> Option<&tenta_serving::producer::OriginalModelProduction> {
        self.production.as_ref()
    }

    pub(crate) fn declared_context_original(&mut self, path: &Path) -> io::Result<usize> {
        if !self.admit_and_produce_stage(path) {
            // the admission's own refusal first, then the producer's (a profile admitted as a
            // frozen identity whose resident profile is refused names it here), then the gap
            return Err(io::Error::other(self.admission_refusal().map_or_else(
                || {
                    self.production
                        .as_ref()
                        .and_then(|source| source.refusal())
                        .map_or_else(
                            || "the original admission did not complete".to_owned(),
                            |cause| cause.to_string(),
                        )
                },
                |cause| cause.to_string(),
            )));
        }
        let Some(production) = self.production.as_mut() else {
            self.refuse(SourceSlotCause::Association);
            return Err(io::Error::other("the original admission body is absent"));
        };
        if !AdmittedModel::declared_context_of(production.admission_mut()) {
            return Err(io::Error::other(
                production.admission().refusal().map_or_else(
                    || "the original context did not complete".to_owned(),
                    |cause| cause.to_string(),
                ),
            ));
        }
        let Some(context) = production.admission().declared_context() else {
            self.refuse(SourceSlotCause::Association);
            return Err(io::Error::other("the original context reply is absent"));
        };
        usize::try_from(context).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "the model declares a context this host cannot address",
            )
        })
    }

    /// **The positions one block key of the model's sparse attention pools** (`StreamShape::index_block`), or `None` for
    /// a model with no sparse attention or one not yet admitted: what [`crate::backend::longest_selected_window`] reads
    /// to hold an unwritten `--positions` to a backend's reach.
    pub(crate) fn declared_sparse_block_original(&self) -> Option<usize> {
        let model = self.production.as_ref()?.model()?;
        let shape = model.declared_shape().ok()?;
        shape
            .stream
            .map(|stream| stream.index_block)
            .filter(|block| *block > 0)
    }

    pub(crate) fn admission_refusal(&self) -> Option<tenta_serving::ServingRefusalView<'_>> {
        self.production
            .as_ref()
            .and_then(|source| source.admission().refusal())
    }

    fn diagnostic_original(&self) -> io::Error {
        match self.first_cause {
            Some(SourceSlotCause::Schema) => self
                .schema_refusal
                .as_ref()
                .map(|cause| io::Error::other(cause.to_string())),
            Some(SourceSlotCause::Admission | SourceSlotCause::Producer) => self
                .production
                .as_ref()
                .and_then(|source| source.refusal())
                .map(|cause| io::Error::other(cause.to_string())),
            Some(SourceSlotCause::Encode) => self
                .encode_refusal
                .as_ref()
                .map(|cause| io::Error::other(format!("encoding the manifest: {cause}"))),
            Some(SourceSlotCause::Hash) => self
                .hash_refusal
                .as_ref()
                .map(|cause| refused("the manifest's content address", cause)),
            Some(SourceSlotCause::Snapshot) => self
                .snapshot_refusal
                .as_ref()
                .map(|cause| io::Error::other(cause.to_string())),
            Some(SourceSlotCause::Vocabulary) => self
                .vocabulary_refusal
                .as_ref()
                .map(|cause| io::Error::other(cause.to_string())),
            Some(SourceSlotCause::SnapshotRepresentation) => self
                .snapshot_repr_refusal
                .as_ref()
                .map(|cause| io::Error::new(cause.kind(), cause.to_string())),
            _ => None,
        }
        .unwrap_or_else(|| {
            io::Error::other(format!(
                "the original preparation did not complete: {:?}",
                self.first_cause
            ))
        })
    }

    /// **The first stage of the preparation: the admission and the producer's one pass over the
    /// tensors, overlapped** (ADR-0035). Idempotent: the window query (`declared_context_original`)
    /// runs it so that reading the model's context is the admission the production overlaps rather
    /// than an admission that completes first and forces the sequential pass; the preparation then
    /// finds it done.
    fn admit_and_produce_stage(&mut self, path: &std::path::Path) -> bool {
        if self.stage_done {
            return true;
        }
        if self.first_cause.is_some() {
            return false;
        }
        let stage = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.schema_entered = true;
            match ManifestProducer::decoder_binding_schema() {
                Ok(schema) => self.schema = Some(schema),
                Err(refusal) => {
                    self.schema_refusal = Some(refusal);
                    self.schema_returned = true;
                    self.refuse(SourceSlotCause::Schema);
                    return false;
                }
            }
            self.schema_returned = true;
            let (Some(production), Some(schema)) = (self.production.as_mut(), self.schema.as_ref())
            else {
                self.refuse(SourceSlotCause::Reentry);
                return false;
            };
            if !ManifestProducer::admit_and_produce(production, path, schema) {
                self.refuse(SourceSlotCause::Producer);
                return false;
            }
            if let Some(ProducerPass::Sequential(cause)) = production.pass().filter(|pass| {
                !matches!(
                    **pass,
                    ProducerPass::Sequential(
                        SequentialCause::RoutedExperts
                            | SequentialCause::PostNormEncoder
                            | SequentialCause::Gemma4Text
                            | SequentialCause::MuseGlimmerText
                            | SequentialCause::NemoChonkNano
                            | SequentialCause::Qwen4Exp
                    )
                )
            }) {
                eprintln!("tenta load warning: the manifest was produced sequentially ({cause:?})");
            }
            true
        }));
        match stage {
            Ok(true) => {
                self.stage_done = true;
                true
            }
            Ok(false) => false,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    pub(crate) fn produce_original(&mut self, path: &std::path::Path) -> bool {
        if self.admission_refusal().is_some() {
            self.refuse(SourceSlotCause::Admission);
            return false;
        }
        if self.first_cause.is_some() {
            return false;
        }
        if self.preparation_entered {
            self.refuse(SourceSlotCause::Reentry);
            return false;
        }
        self.preparation_entered = true;
        let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if !self.admit_and_produce_stage(path) {
                return false;
            }
            let Some(production) = self.production.take() else {
                self.refuse(SourceSlotCause::Reentry);
                return false;
            };
            match production.into_ready() {
                Ok(source) => self.pending_source = Some(source),
                Err(source) => {
                    self.production = Some(source);
                    self.refuse(SourceSlotCause::Producer);
                    return false;
                }
            }
            let Some(source) = self.pending_source.as_ref() else {
                self.refuse(SourceSlotCause::Reentry);
                return false;
            };
            let (Some(model), Some(produced)) = (source.model(), source.produced()) else {
                self.refuse(SourceSlotCause::Reentry);
                return false;
            };
            // Every destination the manifest names, held to the backend's capability row before
            // the load begins (ADR-0012 amendment).
            let destinations = destination_encodings(
                produced
                    .manifest()
                    .tensors
                    .iter()
                    .map(|tensor| tensor.encoding),
            );
            self.encode_entered = true;
            match produced.manifest().encode() {
                Ok(encoded) => self.encoded = Some(encoded),
                Err(refusal) => {
                    self.encode_refusal = Some(refusal);
                    self.encode_returned = true;
                    self.refuse(SourceSlotCause::Encode);
                    return false;
                }
            }
            self.encode_returned = true;
            match ContentHashRepr::of(produced.content_address()) {
                Ok(hash) => self.hash = Some(hash),
                Err(refusal) => {
                    self.hash_refusal = Some(refusal);
                    self.refuse(SourceSlotCause::Hash);
                    return false;
                }
            }
            if model.recognised().family.routes_experts() {
                // a routed-experts load begins with its resident metadata's snapshot, the one
                // `produce_routed`'s manifest names
                match tenta_serving::moe_artifact::routed_load_snapshot(model) {
                    Ok(snapshot) => self.snapshot_repr = Some(snapshot),
                    Err(refusal) => {
                        self.snapshot_refusal = Some(refusal);
                        self.refuse(SourceSlotCause::Snapshot);
                        return false;
                    }
                }
            } else if model.recognised().family == tenta_serving::ModelFamily::RobertaPostNorm {
                // a post-norm load begins with its resident metadata's snapshot, the one
                // `produce_post_norm`'s manifest names
                match tenta_serving::post_norm_artifact::post_norm_load_snapshot(model) {
                    Ok(snapshot) => self.snapshot_repr = Some(snapshot),
                    Err(refusal) => {
                        self.snapshot_refusal = Some(refusal);
                        self.refuse(SourceSlotCause::Snapshot);
                        return false;
                    }
                }
            } else if model.recognised().family == tenta_serving::ModelFamily::Gemma4Text {
                // a Gemma 4 text load begins with its resident metadata's snapshot, the one
                // `produce_gemma4`'s manifest names
                match tenta_serving::gemma4_artifact::gemma4_load_snapshot(model) {
                    Ok(snapshot) => self.snapshot_repr = Some(snapshot),
                    Err(refusal) => {
                        self.snapshot_refusal = Some(refusal);
                        self.refuse(SourceSlotCause::Snapshot);
                        return false;
                    }
                }
            } else if model.recognised().family == tenta_serving::ModelFamily::MuseGlimmerText {
                // a Muse Glimmer text load begins with its resident metadata's snapshot, the one
                // `produce_muse_glimmer`'s manifest names
                match tenta_serving::muse_glimmer_artifact::muse_glimmer_load_snapshot(model) {
                    Ok(snapshot) => self.snapshot_repr = Some(snapshot),
                    Err(refusal) => {
                        self.snapshot_refusal = Some(refusal);
                        self.refuse(SourceSlotCause::Snapshot);
                        return false;
                    }
                }
            } else if model.recognised().family == tenta_serving::ModelFamily::Qwen4Exp {
                // a `qwen4exp` load begins with its resident metadata's snapshot, the one
                // `produce_qwen4exp`'s manifest names
                match tenta_serving::qwen4exp_artifact::qwen4exp_load_snapshot(model) {
                    Ok(snapshot) => self.snapshot_repr = Some(snapshot),
                    Err(refusal) => {
                        self.snapshot_refusal = Some(refusal);
                        self.refuse(SourceSlotCause::Snapshot);
                        return false;
                    }
                }
            } else {
                match decoder_snapshot(model) {
                    Ok(snapshot) => self.snapshot = Some(snapshot),
                    Err(refusal) => {
                        self.snapshot_refusal = Some(refusal);
                        self.refuse(SourceSlotCause::Snapshot);
                        return false;
                    }
                }
                let Some(snapshot) = self.snapshot.as_ref() else {
                    self.refuse(SourceSlotCause::Reentry);
                    return false;
                };
                match snapshot_repr(snapshot) {
                    Ok(snapshot) => self.snapshot_repr = Some(snapshot),
                    Err(refusal) => {
                        self.snapshot_repr_refusal = Some(refusal);
                        self.refuse(SourceSlotCause::SnapshotRepresentation);
                        return false;
                    }
                }
            }
            let vocabulary = match model.vocabulary_size() {
                Ok(vocabulary) => vocabulary,
                Err(refusal) => {
                    self.vocabulary_refusal = Some(refusal);
                    self.refuse(SourceSlotCause::Vocabulary);
                    return false;
                }
            };
            let resident_weight_bytes = produced.resident_bytes();
            let weight_arena_bytes = produced.weight_arena_bytes();
            let parts = (
                self.pending_source.take(),
                self.encoded.take(),
                self.hash.take(),
                self.snapshot_repr.take(),
            );
            match parts {
                (Some(source), Some(manifest), Some(hash), Some(snapshot)) => {
                    self.pending_ready = Some(PreparedModel {
                        host_demand: std::cell::OnceCell::new(),
                        source,
                        artifact: LoadArtifact {
                            manifest,
                            hash,
                            snapshot,
                            destinations,
                        },
                        vocabulary,
                        resident_weight_bytes,
                        weight_arena_bytes,
                    });
                }
                (source, encoded, hash, snapshot) => {
                    self.pending_source = source;
                    self.encoded = encoded;
                    self.hash = hash;
                    self.snapshot_repr = snapshot;
                    self.refuse(SourceSlotCause::Reentry);
                    return false;
                }
            }
            let Some(ready) = self.pending_ready.take() else {
                self.refuse(SourceSlotCause::Reentry);
                return false;
            };
            self.share_entered = true;
            self.ready = Some(Rc::new(ready));
            self.share_returned = true;
            true
        }));
        match reply {
            Ok(completed) => {
                self.preparation_returned = true;
                completed
            }
            Err(payload) => {
                self.panic = Some(payload);
                self.preparation_returned = true;
                self.refuse(SourceSlotCause::Panic);
                false
            }
        }
    }
}

impl PreparedModel {
    #[cfg(test)]
    pub(crate) fn model_handle(&self) -> Option<&Rc<AdmittedModel>> {
        self.source.model()
    }

    #[cfg(test)]
    pub(crate) fn production_pass(&self) -> Option<&ProducerPass> {
        self.source.pass()
    }

    pub(crate) const fn resident_weight_bytes(&self) -> u64 {
        self.resident_weight_bytes
    }

    pub(crate) const fn weight_arena_bytes(&self) -> u64 {
        self.weight_arena_bytes
    }

    /// The recognised family used by the host planner, independent of shape.
    pub(crate) fn plan_family(&self) -> Option<tenta_serving::ModelFamily> {
        self.source.model().map(|model| model.recognised().family)
    }

    pub(crate) const fn shape(&self) -> ModelShapeRepr {
        self.artifact.snapshot.shape
    }

    /// **The produced manifest and its resident records**, held by the production: a backend prices its weights on the
    /// card from them ([`crate::backend::weights_the_split_reads`]).
    pub(crate) fn produced(&self) -> Option<&tenta_serving::producer::ProducedManifest> {
        self.source.produced()
    }

    pub(crate) fn manifest(&self) -> (&[u8], ContentHashRepr) {
        (&self.artifact.manifest, self.artifact.hash)
    }

    /// **The encoded resident metadata and the address the manifest's resident-metadata section names** (ABI 58): what
    /// the working-set words are asked beside the manifest, so a backend can price the geometry the manifest does not
    /// carry; `None` where the production holds no metadata.
    pub(crate) fn metadata(&self) -> Option<(&[u8], ContentHashRepr)> {
        let produced = self.produced()?;
        let address = ContentHashRepr::of(&produced.metadata_address()?).ok()?;
        Some((produced.metadata(), address))
    }

    pub(crate) fn kv_bytes_per_position(&self) -> u64 {
        kv_bytes_per_position_of(&self.artifact.snapshot.shape)
    }
}

pub(crate) struct OriginalPreparedSourceSlot {
    body: std::cell::RefCell<PreparedModelConstruction>,
    first_borrow_cause: std::cell::Cell<Option<SourceSlotCause>>,
    expected_declaration: usize,
}

impl OriginalPreparedSourceSlot {
    fn prepare(
        expected_declaration: usize,
        routed: tenta_serving::moe_artifact::RoutedEngine,
        products: tenta_serving::products::ProductTable,
    ) -> Self {
        Self {
            body: std::cell::RefCell::new(PreparedModelConstruction::prepare(routed, products)),
            first_borrow_cause: std::cell::Cell::new(None),
            expected_declaration,
        }
    }

    fn refuse(&self, cause: SourceSlotCause) -> SourceSlotCause {
        if let Some(original) = self.first_borrow_cause.get() {
            original
        } else {
            self.first_borrow_cause.set(Some(cause));
            cause
        }
    }

    /// **The family of the file at `path`**: the admitted model's where the slot holds one (whatever has since become of
    /// the path), else the family its header names (ADR-0070: read from the file, never looked up by its length).
    pub(crate) fn family_original(&self, path: &Path) -> io::Result<tenta_serving::ModelFamily> {
        let body = self.borrow_original()?;
        if let Some(model) = body.model() {
            return Ok(model.recognised().family);
        }
        drop(body);
        tenta_serving::ModelClass::read(path)
            .map(|class| class.family)
            .map_err(io::Error::other)
    }

    pub(crate) fn prepare_original(&self, path: &Path) -> io::Result<Rc<PreparedModel>> {
        let mut body = self.borrow_original_mut()?;
        if !body.produce_original(path) {
            return Err(body.diagnostic_original());
        }
        body.ready()
            .map(Rc::clone)
            .ok_or_else(|| io::Error::other("the original prepared reply is absent"))
    }

    pub(crate) fn borrow_original(
        &self,
    ) -> io::Result<std::cell::Ref<'_, PreparedModelConstruction>> {
        if let Some(cause) = self.first_borrow_cause.get() {
            return Err(io::Error::other(format!(
                "the original source slot is fenced: {cause:?}"
            )));
        }
        self.body.try_borrow().map_err(|_| {
            let cause = self.refuse(SourceSlotCause::Borrow);
            io::Error::other(format!(
                "the original source slot refused its body borrow: {cause:?}"
            ))
        })
    }

    pub(crate) fn borrow_original_mut(
        &self,
    ) -> io::Result<std::cell::RefMut<'_, PreparedModelConstruction>> {
        if let Some(cause) = self.first_borrow_cause.get() {
            return Err(io::Error::other(format!(
                "the original source slot is fenced: {cause:?}"
            )));
        }
        self.body.try_borrow_mut().map_err(|_| {
            let cause = self.refuse(SourceSlotCause::Borrow);
            io::Error::other(format!(
                "the original source slot refused its body borrow: {cause:?}"
            ))
        })
    }
}

pub(crate) struct OriginalCommandSources {
    slots: Vec<Rc<OriginalPreparedSourceSlot>>,
    /// **The rows the pinned drafters load under, each beside the model row it drafts for**
    /// (TF-P02-021): `(model row, drafter row)`, one for every model row whose served file has a
    /// catalogue entry the backend runs while speculation with a drafter is on — the one model's,
    /// every replica's (ADR-0061 prerequisite P1), or every served model's on a server of several
    /// (AMD's order of 2026-11-17: a drafter a served model). A model load is one begin per source
    /// row (ADR-0035), so a drafter has a row of its own; the drafter rows follow the model rows in
    /// model-row order, and a row no load takes is retired with the parent's unloaded rows.
    drafters: Vec<(usize, Rc<OriginalPreparedSourceSlot>)>,
    /// **How many replica model rows the command reserved** (ADR-0061 prerequisite P1): `tenta serve
    /// --span replicas` loads one copy of its one model per card, each a load of its own and so a
    /// source row of its own, the first slots in replica order. Zero for every other command.
    replica_models: usize,
    /// **The row the vision tower loads under** (TF-P02-136, `--mmproj`): a model load is one begin
    /// per source row (ADR-0035), so the tower has a row of its own, the last slot, after the
    /// drafter's. `None` for every command that pairs no tower.
    tower: Option<Rc<OriginalPreparedSourceSlot>>,
    original_declarations: Option<(usize, usize)>,
    entered: bool,
    returned: bool,
    completed: bool,
    requested_slot_layout: Option<std::alloc::Layout>,
    layout_refusal: Option<std::alloc::LayoutError>,
    actual_capacity: Option<usize>,
    slot_share_entered: Option<usize>,
    slot_share_returned: usize,
    allocator_refusal: Option<std::collections::TryReserveError>,
    first_cause: Option<SourceSlotCause>,
}

impl OriginalCommandSources {
    pub(crate) const fn prepare() -> Self {
        Self {
            slots: Vec::new(),
            drafters: Vec::new(),
            replica_models: 0,
            tower: None,
            original_declarations: None,
            entered: false,
            returned: false,
            completed: false,
            requested_slot_layout: None,
            layout_refusal: None,
            actual_capacity: None,
            slot_share_entered: None,
            slot_share_returned: 0,
            allocator_refusal: None,
            first_cause: None,
        }
    }

    pub(crate) fn initialize_original(&mut self, arguments: &super::Arguments) -> io::Result<()> {
        let drafted = super::drafted_model_rows(arguments);
        self.initialize(arguments, &drafted)
    }

    /// [`Self::initialize_original`] with a drafter row beside each model row `drafted` names (the
    /// rows [`super::drafted_model_rows`] derives from the served files).
    pub(crate) fn initialize(
        &mut self,
        arguments: &super::Arguments,
        drafted: &[usize],
    ) -> io::Result<()> {
        if let Some(cause) = self.first_cause {
            return Err(io::Error::other(format!(
                "the original source slots are fenced: {cause:?}"
            )));
        }
        if self.entered {
            self.first_cause = Some(SourceSlotCause::Reentry);
            return Err(io::Error::other(
                "the original source slots were already entered",
            ));
        }
        // **A replica group's rows**: one model row per card, each the one declaration's.
        let replicas = if arguments.replicas && arguments.models.len() == 1 {
            arguments.devices.len()
        } else {
            0
        };
        let count = arguments.models.len().max(replicas);
        let routed = super::backend::routed_engine(arguments.backend);
        let products = super::backend::product_table(arguments.backend);
        self.original_declarations = Some((arguments.models.as_ptr() as usize, count));
        self.entered = true;
        match std::alloc::Layout::array::<Rc<OriginalPreparedSourceSlot>>(count) {
            Ok(layout) => self.requested_slot_layout = Some(layout),
            Err(cause) => {
                self.layout_refusal = Some(cause);
                self.first_cause = Some(SourceSlotCause::ControlLayout);
                return Err(io::Error::other(
                    "the original source slot layout is not representable",
                ));
            }
        }
        if let Err(refusal) = self.slots.try_reserve_exact(count) {
            self.allocator_refusal = Some(refusal);
            self.returned = true;
            self.first_cause = Some(SourceSlotCause::Allocation);
            return Err(io::Error::other(
                "the original source slot reservation refused",
            ));
        }
        self.actual_capacity = Some(self.slots.capacity());
        self.returned = true;
        if self.slots.capacity() != count {
            self.first_cause = Some(SourceSlotCause::Capacity);
            return Err(io::Error::other(
                "the original source slot capacity differs from its original count",
            ));
        }
        for (index, declared) in arguments.models.iter().cycle().take(count).enumerate() {
            self.slot_share_entered = Some(index);
            self.slots.push(Rc::new(OriginalPreparedSourceSlot::prepare(
                declared as *const super::DeclaredModel as usize,
                routed,
                products,
            )));
            self.slot_share_returned = index + 1;
        }
        self.replica_models = replicas;
        let drafted: Vec<usize> = drafted
            .iter()
            .copied()
            .filter(|model| *model < count)
            .collect();
        if self.slots.try_reserve_exact(drafted.len()).is_ok()
            && self.drafters.try_reserve_exact(drafted.len()).is_ok()
        {
            for model in drafted {
                let slot = Rc::new(OriginalPreparedSourceSlot::prepare(0, routed, products));
                self.slots.push(Rc::clone(&slot));
                self.drafters.push((model, slot));
            }
        }
        // **The vision tower's row** (TF-P02-136): `serve --mmproj` over its one text model, the
        // parser having refused the flag everywhere else.
        if arguments.mmproj.is_some()
            && arguments.command == super::Command::Serve
            && replicas == 0
            && self.slots.try_reserve_exact(1).is_ok()
        {
            let slot = Rc::new(OriginalPreparedSourceSlot::prepare(0, routed, products));
            self.slots.push(Rc::clone(&slot));
            self.tower = Some(slot);
        }
        self.completed = true;
        Ok(())
    }

    /// **The drafter row of the model row `model`** (its index among the slots, and the row), when
    /// the command reserved one for it. See [`Self::drafters`].
    pub(crate) fn drafter_slot(
        &self,
        model: usize,
    ) -> Option<(usize, &Rc<OriginalPreparedSourceSlot>)> {
        let (_, slot) = self.drafters.iter().find(|(drafts, _)| *drafts == model)?;
        let row = self
            .slots
            .iter()
            .position(|other| Rc::ptr_eq(other, slot))?;
        Some((row, slot))
    }

    /// Whether the command reserved a drafter row for any model row.
    pub(crate) fn reserves_drafter_rows(&self) -> bool {
        !self.drafters.is_empty()
    }

    /// Every drafter row's index among the slots, in model-row order.
    fn drafter_rows(&self) -> impl Iterator<Item = usize> + '_ {
        self.drafters
            .iter()
            .filter_map(|(_, slot)| self.slots.iter().position(|other| Rc::ptr_eq(other, slot)))
    }

    /// The vision tower's source row, when the command reserved one. See [`Self::tower`].
    pub(crate) const fn tower_slot(&self) -> Option<&Rc<OriginalPreparedSourceSlot>> {
        self.tower.as_ref()
    }

    /// **The index of the vision tower's row among the slots**: the last.
    fn tower_row(&self) -> Option<usize> {
        let tower = self.tower.as_ref()?;
        self.slots.iter().position(|slot| Rc::ptr_eq(slot, tower))
    }

    /// Every original slot, in declaration order: the bodies of the command's source rows.
    pub(crate) fn slots(&self) -> &[SourceBody] {
        &self.slots
    }

    /// **How many replica model rows the command reserved** (ADR-0061 prerequisite P1): the
    /// cards of `--span replicas`, zero for every other command.
    pub(crate) const fn replica_rows(&self) -> usize {
        self.replica_models
    }

    pub(crate) fn original(
        &self,
        index: usize,
        declared: &super::DeclaredModel,
    ) -> io::Result<Rc<OriginalPreparedSourceSlot>> {
        if let Some(cause) = self.first_cause {
            return Err(io::Error::other(format!(
                "the original source slots are fenced: {cause:?}"
            )));
        }
        if !self.completed {
            return Err(io::Error::other(
                "the original finite source construction did not complete",
            ));
        }
        let Some(slot) = self.slots.get(index) else {
            return Err(io::Error::other(
                "the original source ordinal is outside its finite slots",
            ));
        };
        if slot.expected_declaration != declared as *const super::DeclaredModel as usize {
            let cause = slot.refuse(SourceSlotCause::Association);
            return Err(io::Error::other(format!(
                "the original source declaration changed: {cause:?}"
            )));
        }
        Ok(Rc::clone(slot))
    }
}

/// [`PreparedModel::kv_bytes_per_position`] over a shape, so a test holds its value without a
/// model file: it feeds the several-model split and, since TF-P02-068 phase C item 2 (slice D2),
/// the room the default host allowance leaves the prefix store.
fn kv_bytes_per_position_of(shape: &ModelShapeRepr) -> u64 {
    shape
        .layers
        .saturating_mul(shape.kv_elements)
        .saturating_mul(2)
        .saturating_mul(2)
}

/// **The one registration, registry and card every model in this process is sealed through** (S7).
///
/// Stage 2 proved two models resident on one card in one process through **one** session and one
/// port, with a backend and a device per model (`plugin-two-models-real`). This is that shape: the
/// registration and the model port are shared, and [`PluginHost::seal`] creates a backend and opens
/// the device once per model, so each model's executor owns its own resources exactly once.
pub(crate) struct OriginalPluginHostOpening {
    registry: Option<tenta_serving::plugin::AdapterRegistry>,
    original: Option<Rc<tenta_serving::plugin::HostedBackendConstruction>>,
    entered: bool,
    returned: bool,
    ordinal: Option<u64>,
    ordinal_cause: Option<String>,
    /// The command's original startup construction, moved here from the entry frame before
    /// dispatch and on into the opened host.
    startup: Option<tenta_serving::plugin::StartupConstruction>,
}

impl OriginalPluginHostOpening {
    pub(crate) const fn prepare() -> Self {
        Self {
            registry: None,
            original: None,
            entered: false,
            returned: false,
            ordinal: None,
            ordinal_cause: None,
            startup: None,
        }
    }

    /// Whether a host was opened from this opening (a backend registered).
    #[cfg(test)]
    pub(crate) const fn entered(&self) -> bool {
        self.entered
    }

    /// Retains the entry frame's startup construction for the host this opening will open.
    pub(crate) fn retain_startup(
        &mut self,
        startup: &mut Option<tenta_serving::plugin::StartupConstruction>,
    ) {
        if self.startup.is_none() {
            self.startup = startup.take();
        }
    }
}

pub(crate) struct PluginHost {
    execution: ExecutionFront,
    port: Rc<ModelPort>,
    ordinal: std::cell::Cell<u64>,
    /// The backend this host registered (`amd`, `cpu`, `apple-gpu`): the refusals name it, and the
    /// sessions it seals attest and stamp their measurements against it.
    chosen: crate::backend::Backend,
    /// The first group a model road needs that the registration did not admit, if any
    /// ([`Self::admit_model_roads`]).
    missing_serving_group: Option<tenta_serving::plugin::FunctionGroup>,
    registration: Rc<dyn std::any::Any>,
    /// The original startup construction, until [`Self::publish_sources`] completes a parent
    /// with it.
    startup: std::cell::RefCell<Option<tenta_serving::plugin::StartupConstruction>>,
    /// The published parent and each row's opened device, or the refused construction retained.
    sources: std::cell::RefCell<Option<PublishedSources>>,
    refused_sources: std::cell::RefCell<RefusedSourceParent>,
    /// A parent that was built but not published, kept with its first causes.
    refused_parent: std::cell::RefCell<Option<Rc<SourceParent>>>,
    /// **The pinned drafters this command will load, each planned for its served model before any
    /// placement is read** (TF-P02-021; a drafter a served model, AMD's order of 2026-11-17):
    /// `(model name, plan)`, at most one a name: its entry, its directory, its shape and the device
    /// bytes it takes, which every placement report this host reads counts as already held, every
    /// plan on its own card ([`Self::planned_drafter_on`] the sum of a card's).
    drafter_plans: std::cell::RefCell<Vec<(String, DrafterPlan)>>,
    /// **What the other models of a server of several hold on the card beside the model whose
    /// drafter is being planned** (their weights and working sets): a drafter is planned only where
    /// the card, less them, still holds its own target beside it ([`Self::plan_beside`]).
    drafter_beside: std::cell::Cell<u64>,
    /// **The card the drafter loads on, when it is not the first card of the load** (multi-GPU
    /// slice E2): a spanned model's drafter sits on its last stage's card, beside the head.
    drafter_ordinal: std::cell::Cell<Option<u64>>,
    /// **The cards the drafter's target spans as one tensor group** (one otherwise): its attach
    /// builds a copy of its card's share of the target's head (TF-P02-026).
    drafter_ranks: std::cell::Cell<u64>,
    /// **The cards of that tensor group, in rank order** (empty otherwise): a plan that charges its ranks
    /// unequally ([`DrafterPlan::rank_bytes`]) is counted as held on the card of each rank.
    drafter_cards: std::cell::RefCell<Vec<u64>>,
    /// **What the operator wrote of `--drafter-split`** (TF-P02-104 S4): `Some(true)` `group`, `Some(false)`
    /// `one-card`, `None` nothing, which is the split where the group and the drafter take it (the owner's
    /// decision of 2026-11-09). A split charges every rank of the group its share before the pool is cut
    /// ([`Self::planned_drafter`]).
    drafter_split: std::cell::Cell<Option<bool>>,
    /// **The catalogue entry the operator named** (`--drafter-id`, TF-P02-095): among the entries
    /// that draft for the model, only this one; `None` takes the first.
    drafter_choice: std::cell::Cell<Option<&'static str>>,
    /// **Whether that entry drafts only for the served files it names** (a server of several
    /// models, AMD's order of 2026-11-17): every other model takes its own catalogue entry
    /// ([`Self::drafter_choice_for`]). One served model keeps the entry or drafts with none.
    drafter_choice_per_file: std::cell::Cell<bool>,
    /// The command's own default entry, taken when no `--drafter-id` names one (TF-P02-095 S10).
    drafter_preference: std::cell::Cell<Option<&'static [&'static str]>>,
    /// **The models whose drafter yielded its room to concurrency** (TF-P02-132, ADR-0057 §4):
    /// `(model name, slots beside the drafter, slots without it, reason word)`, set by the slot derivation, a
    /// count of none beside it where the pool is refused beside the drafter (TF-P02-132b);
    /// [`Self::plan_pinned_drafter`] plans no drafter for them and says why.
    drafter_yielded: std::cell::RefCell<Vec<DrafterYield>>,
    /// **The source rows that open on another card than [`Self::ordinal`]** (ADR-0061
    /// prerequisite P1): a replica group's, `(row, card)`, set before [`Self::publish_sources`].
    row_ordinals: std::cell::RefCell<Vec<(usize, u64)>>,
    /// **The host bytes the models already planned on this host will hold** (ADR-0061 §6): a
    /// replica group plans its replicas one after another before any of them is loaded, so every
    /// reading after the first sees the host tier less what the replicas before it will take.
    held_host: std::cell::Cell<u64>,
    /// **The part of those bytes in ordinary process memory** (TF-P02-125): a planned replica's
    /// prefix cache memory tier (its heap images), which only the system's reading counts, never
    /// the reported host tier (pinned memory the driver hands out).
    held_pageable: std::cell::Cell<u64>,
    /// **The vision tower this command will load, planned before any placement is read**
    /// (TF-P02-136, `--mmproj`): every placement report of the loading card counts its bytes at the
    /// report's seats as held, until the tower is loaded and the card holds them itself.
    tower_plan: std::cell::Cell<Option<crate::backend::TowerSizing>>,
    /// **The card the vision tower loads on, when it is not the loading card** (TF-P02-136): the
    /// first or the last of a model over several cards, set before the tower is planned, so that card's
    /// reports alone count the tower and its row opens there. `None`: the card loads begin on.
    tower_ordinal: std::cell::Cell<Option<u64>>,
    /// **The ceiling over everything this server holds on each device** (`--vram`, owner
    /// decision of 2026-11-12): set by `serve` before its first reading; every placement report
    /// read after it sees the device's free memory held under it ([`crate::memory_ceiling::free_under_holding`]).
    memory_ceiling: std::cell::Cell<Option<crate::memory_ceiling::MemoryCeiling>>,
    /// **Each device's first and latest reading under the ceiling**, `(ordinal, free at the first,
    /// total, free at the latest, the process's overhead there, unified)`: what the device had free before
    /// this server held anything there, so what it holds since comes off the ceiling, and what the
    /// device's free memory fell by past the bytes a probe held there (a CUDA context made at the
    /// first allocation), which the server holds at the least once it loads.
    first_readings: std::cell::RefCell<Vec<FirstReading>>,
    /// The default share of each discrete card read under an unwritten `--vram` ([`Self::note_default_share`]).
    default_shares: std::cell::RefCell<Vec<(u64, u64)>>,
    /// **The seat state each card's loaded models still cut at `acquire_seat`**, `(ordinal, bytes)`:
    /// a seat's measured cost times the seats the model counts, which no reading at load shows
    /// ([`Self::charge_seat_state`]).
    seat_states: std::cell::RefCell<Vec<(u64, u64)>>,
    /// **What one more seat costs of the working set each card's plan priced** (`(card, bytes)`, the
    /// start line's `seat_working_set`): seat state the backend prices as a slope of its working-set
    /// answer is not charged again when the seat probe measures it at acquire.
    seat_slopes: std::cell::RefCell<Vec<(u64, u64)>>,
}

/// **Whether a drafter of `drafter_bytes` fits beside the target** (TF-P02-021): the target's floor
/// on the card — the same floor a `--vram-budget` is held to (`budget_floor_of_reports`: its
/// working set as a budget is charged for it, the driver's headroom, the smallest cache a server
/// answers in, one prompt pass of window and one of padding per seat, each charged at the granule,
/// and its weight arena `arena` resident) — plus the drafter and the slack its load is held to
/// ([`DRAFTER_ALLOCATIONS`] granules), against the room: the card's free bytes, or the operator's
/// budget when one was written and is smaller. **The cache is at least `lone_prompt`**: the bytes a
/// lone prompt the pool beside the drafter must still hold on the card ([`lone_prompt_on_the_card`];
/// zero where no such prompt is asked). Answers `(needed, room)`; the drafter fits when
/// `needed <= room`.
pub(crate) fn drafter_room(
    reports: &PlacementReports,
    arena: u64,
    seats: usize,
    drafter_bytes: u64,
    budget: Option<u64>,
    lone_prompt: u64,
) -> io::Result<(u64, u64)> {
    let (blocks, working) = reports
        .models
        .first()
        .ok_or_else(|| io::Error::other("no placement report for the drafter's target"))?;
    let floor = tenta_serving::placement::budget_floor_of_reports(
        &reports.capabilities,
        blocks,
        working,
        reports.floor_seats(seats),
        reports.window()?,
        Some(arena),
        0,
    )?
    .with_cache_at_least(lone_prompt);
    let slack = reports
        .capabilities
        .allocation_granule
        .max(1)
        .saturating_mul(DRAFTER_ALLOCATIONS);
    let needed = floor
        .bytes()
        .saturating_add(drafter_bytes)
        .saturating_add(slack);
    let free = reports.capabilities.device_free;
    let room = budget.map_or(free, |budget| budget.min(free));
    Ok((needed, room))
}

/// **The positions of the lone prompt an unwritten drafter leaves room for on the card** (the coordinator's prefill-first
/// rule of 2026-12-11, every backend's): a drafter the operator did not write is planned only where the pool beside it
/// still holds a 32K prompt (or the whole window, where it is shorter) on the card. Gemma 4 31B's default start on one
/// 3090 attached its drafter into a pool of 1,160 blocks: an 8K prompt streamed through the host store at 2.4 times its
/// time and a 32K one was refused, where the start without the drafter served them at 5.8 and 31.1 s.
pub(crate) const LONE_PROMPT_ON_THE_CARD: u64 = 32_768;

/// **The card bytes of the lone prompt an unwritten drafter leaves room for** ([`LONE_PROMPT_ON_THE_CARD`] positions, at
/// most `window`, promised as a request is: its prefill padding and the top-up quantum, `crate::window_reach`): over the
/// lanes of a pool of rings where the backend lays the model out by them (`prefix-at-own-end`), its prompt word the
/// start's prefill chunk; one lane's every block otherwise (`tenta_serving::execute::lone_prompt_bytes`).
///
/// # Errors
/// The backend's declaration unread.
pub(crate) fn lone_prompt_on_the_card(
    readings: &impl PlanReadings,
    shape: &ModelShapeRepr,
    blocks: &tenta_serving::plugin::KvBlockBytesRepr,
    window: u64,
) -> io::Result<u64> {
    let positions = usize::try_from(window.min(LONE_PROMPT_ON_THE_CARD)).unwrap_or(usize::MAX);
    let lanes = if readings.declares_prefix_at_own_end()? {
        tenta_serving::execute::placement_lanes(shape)
    } else {
        None
    };
    Ok(tenta_serving::execute::lone_prompt_bytes(
        lanes.as_ref(),
        crate::backend::prefill_chunk_tokens(),
        crate::window_reach(positions),
        blocks,
    ))
}

/// **What a drafter room needs where the target's weights may stream** (the review of 9e7e0dd2d, its High): `needed` (the
/// target's floor with the weights it keeps, the drafter and its slack) and, where those weights are fewer than the
/// arena (`kept < arena`: they stream), the drafter's converted image in flight and what the host already holds in the
/// same memory, which the plan's unified arm keeps beside them (the arm keeps the larger of the image and the smallest
/// cache, so this is at most one cache over); `needed` alone where every weight stays. **The image is read only there**
/// (the review of fb5557a6e: reading it settles, joins, the prefetched conversion, so a start that never streams waited
/// out a conversion that used to overlap the target's admission and load).
pub(crate) fn streamed_drafter_room_needs(
    needed: u64,
    (kept, arena): (u64, u64),
    image_in_flight: impl FnOnce() -> u64,
    host_held: u64,
) -> u64 {
    if kept < arena {
        needed
            .saturating_add(image_in_flight())
            .saturating_add(host_held)
    } else {
        needed
    }
}

/// **The host bytes a drafter's tables may take** (TF-P02-095): the host tier off the reports and
/// the system's reading, less the headroom the driver keeps — the room the target's own host
/// weights are later divided from, with the tables counted as held.
pub(crate) fn drafter_host_room(
    reports: &PlacementReports,
    memory: &tenta_serving::placement::SystemMemory,
) -> u64 {
    tenta_serving::placement::host_tier_of_report(&reports.capabilities, memory)
        .usable()
        .saturating_sub(reports.capabilities.driver_headroom)
}

/// **The host bytes a drafter's image in this process's heap may take**: the system's reading less
/// the host tier's reserve and the driver's headroom, whatever host tier the backend reports (none
/// on NVIDIA); an unread system reading leaves no room.
pub(crate) fn drafter_pageable_room(
    reports: &PlacementReports,
    memory: &tenta_serving::placement::SystemMemory,
) -> u64 {
    if memory.available().is_none() {
        return 0;
    }
    let unbounded = PlacementCapabilitiesRepr {
        host_free: u64::MAX,
        ..reports.capabilities
    };
    tenta_serving::placement::host_tier_of_report(&unbounded, memory)
        .usable()
        .saturating_sub(reports.capabilities.driver_headroom)
}

/// The device allocations a drafter makes, at most: the slack its load is held to its plan with,
/// in granules (TF-P02-021).
const DRAFTER_ALLOCATIONS: u64 = 64;

/// **What a drafter's load may take on its card before it is given back as took-more-than-planned**: its plan's bytes
/// on that card (`planned`), the load's peak the plan keeps past the ceiling until the attach (`load_peak`, NVIDIA's
/// sealed image on a unified card, [`DrafterPlan::load_peak`]) and [`DRAFTER_ALLOCATIONS`] granules an allocation could
/// round to.
fn load_allowance(planned: u64, load_peak: u64, granule: u64) -> u64 {
    planned
        .saturating_add(load_peak)
        .saturating_add(granule.max(1).saturating_mul(DRAFTER_ALLOCATIONS))
}

/// **What a drafter's load took on its card**: the fall of the card's free memory from `before` to `after`, plus the
/// host's own converted copy (`freed` bytes) the load gave back in between where the card's free memory is the host's
/// (a unified card; zero elsewhere), so that copy counts neither for nor against the drafter.
fn load_taken(before: u64, after: u64, freed: u64) -> u64 {
    before.saturating_add(freed).saturating_sub(after)
}

/// **Whether a drafter's load peak is charged to the ceiling**: where the memory past the ceiling (`past_ceiling`)
/// cannot hold it, and where no ceiling was set (`None`: `run`, `bench` and `gate` plan the card's free memory, so the
/// peak has no room set apart and is counted with the steady part).
fn load_peak_charged(peak: u64, past_ceiling: Option<u64>) -> bool {
    match past_ceiling {
        Some(room) => peak > room,
        None => peak > 0,
    }
}

/// **The memory past a card's ceiling**: what was available at the start less the ceiling's bytes and the driver's
/// headroom; `None` where the card has no ceiling ([`PluginHost::ceiling_on`]).
fn card_past_ceiling(ceiling: Option<CeilingOnDevice>, headroom: u64) -> Option<u64> {
    ceiling
        .map(|(_, bytes, available, _, _)| available.saturating_sub(bytes).saturating_sub(headroom))
}

/// **The host memory past the `--ram` ceiling**: what was available at the start less the ceiling's bytes; `None` where
/// no ceiling was set or the host's available memory was not read.
fn ram_past_ceiling(state: Option<crate::memory_ceiling::RamState>) -> Option<u64> {
    let state = state?;
    let (started, _) = state.figures();
    if started == 0 {
        return None;
    }
    state.bytes().map(|bytes| started.saturating_sub(bytes))
}

/// **A card's load peak into the plan**: a `charged` peak is added to the plan's bytes and, on a group whose shares sum
/// to them, to the loading rank's (rank zero, where the image is read out) so they still sum; answers the peak the plan
/// keeps past the ceiling instead (zero when charged).
fn charge_card_peak(
    peak: u64,
    charged: bool,
    device_bytes: &mut u64,
    rank_bytes: &mut [u64],
) -> u64 {
    if !charged {
        return peak;
    }
    if let Some(loading) = rank_bytes.first_mut() {
        *loading = loading.saturating_add(peak);
    }
    *device_bytes = device_bytes.saturating_add(peak);
    0
}

/// **A pinned drafter's conversion running on its own thread** while the target is admitted:
/// the conversion reads and verifies the drafter's files against their pins in the same read that
/// feeds it, whatever runs beside it, so only the time moves.
struct DrafterPrefetch {
    entry: &'static tenta_serving::dflash::DrafterEntry,
    directory: std::path::PathBuf,
    conversion: DrafterConversion,
}

/// **A prefetch is settled before it goes** (the review of 4e3b6131d, its M1: a `Running` conversion dropped detached its
/// thread, which kept the drafter's source and its partial image in host memory, uncounted by
/// [`drafter_image_in_flight`], until it exited): every road that drops one (an image no plan names, a drafter set aside
/// and dropped, the prefetches no load took) joins its thread first, so what it read and built is freed here.
impl Drop for DrafterPrefetch {
    fn drop(&mut self) {
        self.conversion.settle();
    }
}

impl DrafterPrefetch {
    /// The settled conversion's image, for the load that takes it ([`DrafterConversion::into_image`]).
    fn into_image(mut self) -> Option<tenta_serving::ServingResult<DrafterImage>> {
        std::mem::replace(
            &mut self.conversion,
            DrafterConversion::Settled(Box::new(None)),
        )
        .into_image()
    }
}

/// **Where a prefetched conversion stands**: still running on its thread, or settled
/// ([`drafter_image_in_flight`]) with the thread's answer kept for the load; `None` where the thread
/// panicked, so the load converts again.
enum DrafterConversion {
    Running(std::thread::JoinHandle<tenta_serving::ServingResult<DrafterImage>>),
    Settled(Box<Option<tenta_serving::ServingResult<DrafterImage>>>),
}

impl DrafterConversion {
    fn settle(&mut self) {
        if let Self::Running(_) = self {
            let Self::Running(handle) = std::mem::replace(self, Self::Settled(Box::new(None)))
            else {
                unreachable!("matched above")
            };
            *self = Self::Settled(Box::new(handle.join().ok()));
        }
    }

    fn into_image(mut self) -> Option<tenta_serving::ServingResult<DrafterImage>> {
        self.settle();
        match self {
            Self::Settled(image) => *image,
            Self::Running(_) => None,
        }
    }
}

/// **Every served model's prefetched drafter conversion** (AMD's per-model rule of 2026-11-17: each model's pinned
/// drafter is fetched), at most one an entry and directory.
static DRAFTER_PREFETCH: std::sync::Mutex<Vec<DrafterPrefetch>> = std::sync::Mutex::new(Vec::new());

/// The upload must fit while other models and their conversions are already held.
/// Its host image is gone when the target and the cache take the same memory.
/// A transient host copy is never slack for a measured device allocation.
fn with_drafter_upload(
    serving: u64,
    upload: u64,
    (headroom, granule): (u64, u64),
    other_host: impl FnOnce() -> u64,
) -> u64 {
    if upload == 0 {
        return serving;
    }
    let peak = load_allowance(upload, 0, granule)
        .saturating_add(headroom)
        .saturating_add(other_host());
    serving.max(peak)
}

/// **The host bytes of the prefetched drafter's converted image, once its conversion is settled**
/// (zero with none): the RAM ceiling's split reads what the host fell by since the start, and a
/// conversion still running put a racy share of the drafter's source and image into that reading
/// (2.07 GB of the M4's 11.36 GB at Bielik 7B's default start, every byte of it gone before the pool
/// was allocated, so 1.45 GB stood unused under the ceiling after the start). This joins the
/// conversion first, so the source it read is freed and the reading holds the image alone, and
/// answers the image's bytes: the load copies them to the device as the drafter's charged part
/// (or drops an image nobody loads) and frees them before the key and value pool is allocated.
pub(crate) fn drafter_image_in_flight() -> u64 {
    let mut prefetches = DRAFTER_PREFETCH
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut bytes = 0_u64;
    for prefetch in prefetches.iter_mut() {
        prefetch.conversion.settle();
        if let DrafterConversion::Settled(settled) = &prefetch.conversion
            && let Some(Ok(image)) = settled.as_ref()
        {
            bytes = bytes.saturating_add(image.bytes().len() as u64);
        }
    }
    bytes
}

/// **Takes the prefetched conversion of `entry` from `directory` out**, for the load whose plan names them.
fn take_drafter_prefetch(
    entry: &'static tenta_serving::dflash::DrafterEntry,
    directory: &Path,
) -> Option<DrafterPrefetch> {
    let mut prefetches = DRAFTER_PREFETCH
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let at = prefetches
        .iter()
        .position(|held| std::ptr::eq(held.entry, entry) && held.directory == directory)?;
    Some(prefetches.swap_remove(at))
}

/// **Drops every prefetched conversion no drafter plan of `plans` names** (the Mac's Bielik 7B served at `--vram 3GiB
/// --ram 3GiB` on ba9cbff51: its DFlash drafter was planned `none`, its converted image, about 1.09 GB, stayed in host
/// memory through the target's load, and the one budget's weight move made room for it, so that much more of the
/// weights streamed from disk at every token): called once the drafters are planned and before any pool is cut, so
/// [`drafter_image_in_flight`] then counts only images a load will take.
fn drop_drafter_prefetches_unnamed_by(plans: &[(String, DrafterPlan)]) {
    let named = |prefetch: &DrafterPrefetch| {
        plans.iter().any(|(_, plan)| {
            std::ptr::eq(plan.entry, prefetch.entry)
                && plan.directory.as_deref() == Some(prefetch.directory.as_path())
        })
    };
    // taken out under the lock and dropped after it (the review of a59c1d026, its L1: a drop joins a conversion still
    // running, which must not hold the prefetch list meanwhile)
    let unnamed: Vec<DrafterPrefetch> = {
        let mut prefetches = DRAFTER_PREFETCH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (kept, unnamed) = std::mem::take(&mut *prefetches)
            .into_iter()
            .partition(named);
        *prefetches = kept;
        unnamed
    };
    drop(unnamed);
}

/// **A served model's drafter set aside while the plan is asked without it** ([`crate::DrafterAside`], the owner's
/// ruling of 2026-11-21, "measure and choose"): its plan and the prefetched conversions it names, out of the host, so
/// the plan asked meanwhile reads neither its device charge nor its image in flight. Put back, both return as they
/// were; dropped, the image goes with it.
pub(crate) struct SetAsideDrafter {
    name: String,
    plan: Option<DrafterPlan>,
    prefetches: Vec<DrafterPrefetch>,
    /// The image bytes it holds, counted in [`drafter_image_set_aside`] until it is put back or dropped.
    image: u64,
}

/// **The image bytes of the drafters set aside now** ([`SetAsideDrafter`]; the review of a59c1d026, its H1): they are still
/// in host memory while the plan without the drafter is asked, so every reading of what the server holds there takes them
/// off as it takes an image in flight off ([`crate::host_held_terms`], the stores' add-backs); unlike an image in flight
/// they need no room, since the order that leaves the drafter out drops them before anything is loaded.
static SET_ASIDE_IMAGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The image bytes of the drafters set aside now ([`SET_ASIDE_IMAGE`]).
pub(crate) fn drafter_image_set_aside() -> u64 {
    SET_ASIDE_IMAGE.load(std::sync::atomic::Ordering::SeqCst)
}

impl SetAsideDrafter {
    /// **A drafter set aside, its `image` bytes counted** in [`drafter_image_set_aside`] until it is put back or dropped.
    fn holding(
        name: &str,
        plan: DrafterPlan,
        prefetches: Vec<DrafterPrefetch>,
        image: u64,
    ) -> Self {
        SET_ASIDE_IMAGE.fetch_add(image, std::sync::atomic::Ordering::SeqCst);
        Self {
            name: name.to_owned(),
            plan: Some(plan),
            prefetches,
            image,
        }
    }
}

impl Drop for SetAsideDrafter {
    fn drop(&mut self) {
        SET_ASIDE_IMAGE.fetch_sub(self.image, std::sync::atomic::Ordering::SeqCst);
        // the prefetches it still holds settle (and free what their threads built) in their own drop
    }
}

impl crate::DrafterAside for PluginHost {
    type Aside = SetAsideDrafter;

    fn drafter_id(&self, name: &str) -> Option<&'static str> {
        self.drafter_plans
            .borrow()
            .iter()
            .find(|(planned, _)| planned == name)
            .map(|(_, plan)| plan.entry.id)
    }

    fn drafter_device_bytes(&self, name: &str) -> u64 {
        self.drafter_plans
            .borrow()
            .iter()
            .filter(|(planned, _)| planned == name)
            .fold(0, |sum, (_, plan)| sum.saturating_add(plan.device_bytes))
    }

    fn set_aside(&self, name: &str) -> Option<SetAsideDrafter> {
        let plan = self.take_drafter_plan(name)?;
        let mut named: Vec<DrafterPrefetch> = {
            let mut held = DRAFTER_PREFETCH
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (named, rest): (Vec<_>, Vec<_>) =
                std::mem::take(&mut *held)
                    .into_iter()
                    .partition(|prefetch| {
                        std::ptr::eq(plan.entry, prefetch.entry)
                            && plan.directory.as_deref() == Some(prefetch.directory.as_path())
                    });
            *held = rest;
            named
        };
        // settled outside the list's lock, so its bytes are the image alone
        let mut image = 0_u64;
        for prefetch in &mut named {
            prefetch.conversion.settle();
            if let DrafterConversion::Settled(settled) = &prefetch.conversion
                && let Some(Ok(converted)) = settled.as_ref()
            {
                image = image.saturating_add(converted.bytes().len() as u64);
            }
        }
        Some(SetAsideDrafter::holding(name, plan, named, image))
    }

    fn put_back(&self, mut aside: SetAsideDrafter) {
        let prefetches = std::mem::take(&mut aside.prefetches);
        let plan = aside.plan.take();
        let name = std::mem::take(&mut aside.name);
        // (back in the prefetch list first, then the set-aside count goes with `aside`: the image is counted once)
        DRAFTER_PREFETCH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend(prefetches);
        drop(aside);
        self.restore_drafter_plan(&name, plan);
    }
}

/// **Drops every prefetched conversion no load took** (a model whose drafter was not planned, or another entry was), so
/// its image is not held for the server's life.
pub(crate) fn drop_unclaimed_drafter_prefetches() {
    let unclaimed = std::mem::take(
        &mut *DRAFTER_PREFETCH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    );
    drop(unclaimed);
}

/// **Starts the pinned drafter's conversion beside the target's admission** (the whole-file
/// hash of a 17 GB target is a sequential 5 s the CPU otherwise idles through): the entry the
/// planner will choose first for `model`, when its directory is already complete in the cache and
/// `backend` runs it. Nothing is fetched here and nothing is decided: the plan, the placement and
/// every refusal are the planner's, and a conversion nobody takes is dropped. The load takes the
/// result when the plan names the same entry and directory.
pub(crate) fn prefetch_pinned_drafter(
    backend: crate::backend::Backend,
    model: &Path,
    choice: Option<&'static str>,
    preference: Option<&'static [&'static str]>,
) {
    let target = draft_target_of(model);
    let Some(entry) = drafter_candidates(target.as_ref(), choice, preference)
        .into_iter()
        .next()
    else {
        return;
    };
    if matches!(
        entry.id,
        tenta_serving::dflash::NANO_MIXER_DFLASH | tenta_serving::dflash::NANO_MIXER_AFFINE
    ) && !backend.is_apple_gpu()
    {
        return;
    }
    // a head cut from the target's own file has no download to convert
    if entry.files.is_empty() || !crate::backend::runs_drafter_kind(backend, entry.kind) {
        return;
    }
    let Some(directory) = crate::drafter_cache::cached(entry) else {
        return;
    };
    // one conversion an entry: two models drafted by the same pinned drafter share it until the first load takes it
    if DRAFTER_PREFETCH
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .any(|held| std::ptr::eq(held.entry, entry) && held.directory == directory)
    {
        return;
    }
    let source = directory.clone();
    let handle = std::thread::spawn(move || DrafterImage::of_download(entry, &source));
    DRAFTER_PREFETCH
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(DrafterPrefetch {
            entry,
            directory,
            conversion: DrafterConversion::Running(handle),
        });
}

/// **The device bytes a drafter not yet planned will hold on a spanned model's cards** ([`PluginHost::drafter_hold_at`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DrafterHold {
    /// All on the one card the drafter's rule names (zero: no drafter).
    Whole(u64),
    /// Each rank of a tensor group its own share, in rank order.
    PerRank(Vec<u64>),
}

/// **A pinned drafter a command will load**: what placement counts for it before anything is on
/// the card, and what its load reads.
#[derive(Debug)]
pub(crate) struct DrafterPlan {
    entry: &'static tenta_serving::dflash::DrafterEntry,
    /// The cache directory of the pinned download: `None` for a drafter cut from the target file.
    directory: Option<std::path::PathBuf>,
    device_bytes: u64,
    /// **What each rank of an in-process tensor group holds of it**, in rank order, where the backend gives the ranks
    /// unequal shares (NVIDIA: the body and the rings on rank 0, the head half on the others;
    /// [`crate::backend::drafter_group_device_bytes`]); empty otherwise, and `device_bytes` is then held whole on the
    /// card the drafter loads on. With the shares set, `device_bytes` is their sum.
    rank_bytes: Vec<u64>,
    /// **What its attach adds on its card** ([`crate::backend::drafter_attach_bytes`]): the append's
    /// rows beside a target that lends none and the lossy decode head's copy of the card's share of the
    /// target's head, made after the target's pool is fitted, so every report of that card counts it as
    /// held beside `device_bytes` (TF-P02-026); zero for a drafter on one whole card at exact decode.
    attach_bytes: u64,
    /// The host bytes it holds ([`crate::backend::drafter_host_bytes`]), which every placement
    /// report this host reads counts as held on the host.
    host_bytes: u64,
    /// **Its page-locked tables the card reads in place** ([`crate::backend::drafter_mapped_host_bytes`], every rank's
    /// own), at the window of `priced_at`: registered memory, counted on the host tier whichever way `host_bytes` is.
    mapped_host_bytes: u64,
    /// **What its load holds on its card past `device_bytes` until the attach** and the plan keeps in the memory past
    /// the card's ceiling ([`crate::backend::drafter_load_peak_bytes`]: NVIDIA's sealed image on a unified card; an AMD split
    /// DSpine's whole drafter beside its share on the drafter's card, AMD's H4 of 2026-11-16), so
    /// the load is held to `device_bytes` and this; zero where there is none, or where that memory could not hold it
    /// and `device_bytes` charges it to the ceiling instead.
    load_peak: u64,
    /// **What a recurrent snapshot page carries of its context** ([`crate::backend::drafter_snapshot_section_bytes`]),
    /// zero for a drafter whose context no snapshot carries: what a one-shot's snapshot page is estimated at beside it.
    snapshot_section: u64,
    /// **One drafting seat's ring on the drafter's card**, a record of the one budget where the backend states one
    /// ([`crate::backend::drafter_seat_record_bytes`]), zero otherwise.
    seat_ring: u64,
    /// **The pool every card of the model keeps beside it, without which it never drafts** beside a lone prompt
    /// ([`crate::backend::pool_a_drafter_drafts_in`]), zero where its backend states none.
    drafting_pool: u64,
    /// **The window and the seats its device bytes were priced at** ([`PluginHost::reprice_drafter_at`]).
    priced_at: (u64, u32),
}

impl DrafterPlan {
    /// **What `tenta drafter_plan` says of this plan**: its id, kind, device bytes and per-rank
    /// shares. The line is printed from these figures ([`drafter_plan_line`]) and `GET /v1/stats`
    /// answers them, so the two cannot disagree. The room (embedding, rings) is the slot count's
    /// line's and is joined at the seal ([`drafter_room`]).
    pub(crate) fn figures(&self) -> tenta_serving::DrafterFigures {
        tenta_serving::DrafterFigures {
            id: self.entry.id.to_owned(),
            kind: self.entry.kind.name().to_owned(),
            device_bytes: self.device_bytes,
            rank_bytes: self.rank_bytes.clone(),
            embedding: None,
            rings: None,
        }
    }

    /// **The device bytes counted as held on card `ordinal`**: on a tensor group of `cards` whose ranks hold unequal
    /// shares ([`Self::rank_bytes`]) each card's own rank share (a card outside the group none), the attach on the
    /// card the drafter loads on (`drafter_card`), or on every card of the group when no card was named (a split
    /// DSpine drafter: every card builds the copy of its share of the head); otherwise the whole plan on that card,
    /// or on every card when no card was named.
    fn held_on(&self, ordinal: u64, cards: &[u64], drafter_card: Option<u64>) -> u64 {
        let on_drafter_card = drafter_card.is_none_or(|card| card == ordinal);
        if self.rank_bytes.is_empty() {
            return if on_drafter_card {
                self.device_bytes.saturating_add(self.attach_bytes)
            } else {
                0
            };
        }
        let Some(rank) = cards.iter().position(|card| *card == ordinal) else {
            return 0;
        };
        let share = self.rank_bytes.get(rank).copied().unwrap_or(0);
        share.saturating_add(if on_drafter_card {
            self.attach_bytes
        } else {
            0
        })
    }

    /// The host bytes the planned drafter holds.
    pub(crate) const fn host_bytes(&self) -> u64 {
        self.host_bytes
    }
}

/// The speculation decision of each served model, as the startup line spells it. Written by the
/// planner and corrected by the attach, read once by `tenta serve` to print
/// `tenta defaults model=<name> drafter=...`.
static DRAFTER_DECISIONS: std::sync::Mutex<Vec<(String, String)>> =
    std::sync::Mutex::new(Vec::new());

/// **What a drafter's refused attach becomes** (a refused attach has no effect on the target, ABI
/// 20): the decision the command serves under without it, `none reason="attach refused: .."`,
/// for a drafter the operator did not write, which never makes a start fail; **the start's
/// refusal for one they wrote** (`--drafter on`), which is never left out quietly: the model, the
/// backend's own sentence and the two ways out.
///
/// # Errors
/// The written drafter's refusal, of the attach's own kind.
pub(crate) fn refused_attach(
    model_name: &str,
    written: bool,
    refusal: &io::Error,
) -> io::Result<String> {
    if written {
        return Err(io::Error::new(
            refusal.kind(),
            format!(
                "model `{model_name}`: the drafter `--drafter on` asks for was refused at its \
                 attach: {refusal}; drop `--drafter on` to serve without it, or give the model \
                 the room the refusal names"
            ),
        ));
    }
    Ok(format!("none reason=\"attach refused: {refusal}\""))
}

/// **What a planned drafter that did not load becomes** (its source row, its conversion, a
/// backend that declares no draft, a load past its plan, a model that is not its target): left
/// out under its `tenta drafter=none` line for a drafter the operator did not write, which never
/// makes a start fail; **the start's refusal for one they wrote** (`--drafter on`), which is
/// never left out quietly, as a refused attach is not ([`refused_attach`]): the model, the reason
/// and the way out.
///
/// # Errors
/// The written drafter's refusal, of the reason's own kind.
pub(crate) fn unloaded_drafter(
    model_name: &str,
    written: bool,
    refusal: &io::Error,
) -> io::Result<()> {
    if written {
        return Err(io::Error::new(
            refusal.kind(),
            format!(
                "model `{model_name}`: the drafter `--drafter on` asks for did not load: \
                 {refusal}; drop `--drafter on` to serve without it"
            ),
        ));
    }
    Ok(())
}

/// **What a model the catalogue names no drafter for becomes** (`reason`: no entry drafts for its file under this
/// composition, or `--drafter-id` names none for it): served without one under its `tenta drafter=none` line where the
/// operator did not write `--drafter on`; **the start's refusal where they wrote it for a server of this one model**
/// (`written`), as CLAUDE.md's "a written `--drafter on` keeps its refusal" asks: an NVIDIA Gemma 4 pair, whose group
/// carries no drafter and is catalogued none (`backend::serving_drafters`), had refused at the attach and would
/// otherwise have started without it. A server of several models takes `--drafter on` for the models a drafter is
/// catalogued for, and serves the others without one.
///
/// # Errors
/// The written drafter's refusal ([`unloaded_drafter`], of kind `Unsupported`).
pub(crate) fn uncatalogued_drafter(
    model_name: &str,
    written: bool,
    reason: &str,
) -> io::Result<()> {
    unloaded_drafter(
        model_name,
        written,
        &io::Error::new(io::ErrorKind::Unsupported, reason.to_owned()),
    )
}

/// **What a drafter no candidate's plan placed becomes** (`skipped`: each candidate the catalogue
/// names for the file and why its plan did not place it; `kind`: the last refusal's): the reason
/// its `tenta drafter=none` line says for one the operator did not write, **the start's refusal
/// for one they wrote** ([`unloaded_drafter`]). An entry with no profile for the file is no
/// candidate, so with none skipped nothing was asked for and nothing is refused.
///
/// # Errors
/// The written drafter's refusal.
fn unplanned_drafter(
    model_name: &str,
    written: bool,
    skipped: &[String],
    kind: io::ErrorKind,
) -> io::Result<String> {
    let reason = skipped.join("; ");
    if !skipped.is_empty() {
        let unplanned = io::Error::new(kind, format!("no plan places it: {reason}"));
        unloaded_drafter(model_name, written, &unplanned)?;
    }
    Ok(reason)
}

/// Records (replacing any earlier record) what drafts for the model called `name`.
pub(crate) fn record_drafter_decision(name: &str, text: String) {
    if let Ok(mut all) = DRAFTER_DECISIONS.lock() {
        all.retain(|(known, _)| known != name);
        all.push((name.to_owned(), text));
    }
}

/// **The line `tenta drafter_plan` prints for the served model called `model`**, from the figures
/// `GET /v1/stats` answers: one a served model (a drafter a served model, AMD's order of 2026-11-17).
pub(crate) fn drafter_plan_line(
    figures: &tenta_serving::DrafterFigures,
    attach_bytes: u64,
    seats: u32,
    model: &str,
) -> String {
    let per_rank = if figures.rank_bytes.is_empty() {
        String::new()
    } else {
        format!(
            " rank_bytes={}",
            figures
                .rank_bytes
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",")
        )
    };
    format!(
        "tenta drafter_plan={} kind={} device_bytes={} attach_bytes={attach_bytes} seats={seats}{per_rank} \
         model={model}",
        figures.id, figures.kind, figures.device_bytes,
    )
}

/// **The drafter room `tenta serve drafter_room=kept` printed per model**: where the target's
/// embedding the drafter reads is held (`host` or `device`) and the rings of its pool, kept by the
/// line that prints them so `GET /v1/stats` answers the same words.
static DRAFTER_ROOMS: std::sync::Mutex<Vec<(String, &'static str, u64)>> =
    std::sync::Mutex::new(Vec::new());

/// Records (replacing any earlier record) the drafter room printed for the model called `name`.
pub(crate) fn record_drafter_room(name: &str, embedding: &'static str, rings: u64) {
    if let Ok(mut all) = DRAFTER_ROOMS.lock() {
        all.retain(|(known, ..)| known != name);
        all.push((name.to_owned(), embedding, rings));
    }
}

/// The drafter room printed for the model called `name`, if one was: `(embedding, rings)`.
pub(crate) fn printed_drafter_room(name: &str) -> Option<(&'static str, u64)> {
    DRAFTER_ROOMS
        .lock()
        .ok()?
        .iter()
        .find(|(known, ..)| known == name)
        .map(|&(_, embedding, rings)| (embedding, rings))
}

/// What was decided for the model called `name`, if anything was.
pub(crate) fn drafter_decision(name: &str) -> Option<String> {
    DRAFTER_DECISIONS
        .lock()
        .ok()?
        .iter()
        .find(|(known, _)| known == name)
        .map(|(_, text)| text.clone())
}

/// **One row of the command's published source parent, with the device opened for it.**
pub(crate) struct OpenedSourceRow {
    parent: Rc<SourceParent>,
    row: usize,
    backend: BackendFront,
    device: DeviceFront,
}

/// **The command's source parent, published over a device per model** (ADR-0035 source parent;
/// the proposed 2026-10-03 unenforced local profile).
///
/// The contract's order is followed exactly: the parent's finite rows exist and its session is
/// associated, then every model's backend and device are created and the parent's endpoint is
/// installed on each, then the parent is published LAST, and only then is each row admitted on
/// its device. A load takes its opened row once.
pub(crate) struct PublishedSources {
    execution: ExecutionFront,
    parent: Rc<SourceParent>,
    slots: Vec<SourceBody>,
    opened: Vec<Option<(BackendFront, DeviceFront)>>,
    admitted: Vec<bool>,
}

/// Why the command's source parent was not published, with everything it had built retained: the
/// refused construction whole, or the completed parent with its registration, installation frames
/// and first causes. Every device and backend opened for it was closed before this was returned.
pub(crate) struct SourcePublicationRefusal {
    pub(crate) error: io::Error,
    pub(crate) construction: RefusedSourceParent,
    pub(crate) parent: Option<Rc<SourceParent>>,
}

impl SourcePublicationRefusal {
    fn before_parent(error: io::Error) -> Self {
        Self {
            error,
            construction: None,
            parent: None,
        }
    }
}

impl PublishedSources {
    /// Completes, installs, publishes and admits the parent over `slots`, one row and one device
    /// each. A refusal keeps the refused construction or the built parent, and closes every device
    /// and backend it had opened.
    pub(crate) fn publish(
        execution: &ExecutionFront,
        port: &ModelPort,
        ordinal: u64,
        // The rows that open on another card: the drafter's of a spanned model (multi-GPU slice
        // E2), and every replica's and its drafter's (ADR-0061 prerequisite P1), as `(row, card)`.
        elsewhere: &[(usize, u64)],
        startup: tenta_serving::plugin::StartupConstruction,
        slots: &[SourceBody],
    ) -> Result<Self, SourcePublicationRefusal> {
        let mut bodies = Vec::new();
        if bodies.try_reserve_exact(slots.len()).is_err() {
            return Err(SourcePublicationRefusal::before_parent(io::Error::other(
                "the original source bodies could not be reserved",
            )));
        }
        bodies.extend(slots.iter().map(Rc::clone));
        let mut retained_slots = Vec::new();
        if retained_slots.try_reserve_exact(slots.len()).is_err() {
            return Err(SourcePublicationRefusal::before_parent(io::Error::other(
                "the original source slots could not be reserved",
            )));
        }
        retained_slots.extend(slots.iter().map(Rc::clone));
        let parent =
            match tenta_serving::plugin::OriginalSourceParentConstruction::holding(startup, bodies)
                .complete_unenforced(port)
            {
                Ok(parent) => Rc::new(parent),
                Err(construction) => {
                    let error = io::Error::other(format!(
                        "the original source parent was refused: {:?} (gate {:?}, row {:?})",
                        construction.cause(),
                        construction.gate_cause(),
                        construction.row_cause()
                    ));
                    return Err(SourcePublicationRefusal {
                        error,
                        construction: Some(construction),
                        parent: None,
                    });
                }
            };
        let mut published = Self {
            execution: execution.clone(),
            parent,
            slots: retained_slots,
            opened: Vec::new(),
            admitted: Vec::new(),
        };
        // From here every refusal keeps the parent and closes what was opened for it: dropping
        // `published` closes its rows (see `Drop`), and the parent itself is handed back.
        let fail = |published: Self, error: io::Error| {
            let parent = Rc::clone(&published.parent);
            drop(published);
            Err(SourcePublicationRefusal {
                error,
                construction: None,
                parent: Some(parent),
            })
        };
        if published.opened.try_reserve_exact(slots.len()).is_err()
            || published.admitted.try_reserve_exact(slots.len()).is_err()
        {
            return fail(
                published,
                io::Error::other("the original opened rows could not be reserved"),
            );
        }
        for index in 0..slots.len() {
            let ordinal = elsewhere
                .iter()
                .rev()
                .find(|(row, _)| *row == index)
                .map_or(ordinal, |(_, other)| *other);
            let backend = match execution.create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: 1,
                security: SECURITY,
            }) {
                Ok(backend) => backend,
                Err(refusal) => {
                    return fail(published, refused("creating the backend", &refusal));
                }
            };
            let device = match execution.open_device(&backend, ordinal, SECURITY) {
                Ok(device) => device,
                Err(refusal) => {
                    if let Err(destroyed) = execution.destroy(&backend) {
                        eprintln!(
                            "tenta plugin_load warning: the backend kept a backend whose device \
                             did not open: {destroyed}"
                        );
                    }
                    return fail(published, refused("opening the device", &refusal));
                }
            };
            let installed = published.parent.install_device(port, &device);
            published.opened.push(Some((backend, device)));
            published.admitted.push(false);
            if let Err(refusal) = installed {
                return fail(
                    published,
                    refused("installing the source parent on the device", &refusal),
                );
            }
        }
        let published_devices = {
            let devices: Vec<&DeviceFront> = published
                .opened
                .iter()
                .flatten()
                .map(|(_, device)| device)
                .collect();
            published.parent.publish(port, &devices)
        };
        if let Err(refusal) = published_devices {
            return fail(published, refused("publishing the source parent", &refusal));
        }
        for row in 0..published.opened.len() {
            let admitted = match published.opened.get(row).and_then(Option::as_ref) {
                Some((_, device)) => published.parent.admit_row(row, port, device, SECURITY),
                None => {
                    return fail(
                        published,
                        io::Error::other("an original opened row is absent"),
                    );
                }
            };
            if let Err(refusal) = admitted {
                return fail(
                    published,
                    refused("admitting the model's source row", &refusal),
                );
            }
            if let Some(admitted) = published.admitted.get_mut(row) {
                *admitted = true;
            }
        }
        Ok(published)
    }

    /// Takes the opened row of `source`, once.
    pub(crate) fn take(&mut self, source: &SourceBody) -> io::Result<OpenedSourceRow> {
        let row = self
            .slots
            .iter()
            .position(|slot| Rc::ptr_eq(slot, source))
            .ok_or_else(|| io::Error::other("this source is not a row of the published parent"))?;
        let (backend, device) = self
            .opened
            .get_mut(row)
            .and_then(Option::take)
            .ok_or_else(|| io::Error::other("this source row was already loaded"))?;
        Ok(OpenedSourceRow {
            parent: Rc::clone(&self.parent),
            row,
            backend,
            device,
        })
    }
}

impl Drop for PublishedSources {
    /// **Rows never taken by a load are given back**, newest first: the admitted row is retired,
    /// then its device is closed and its backend destroyed. A refusal is said, not swallowed; a
    /// device that cannot close stays open, and its installation keeps the parent's gate alive.
    fn drop(&mut self) {
        while let Some(opened) = self.opened.pop() {
            let row = self.opened.len();
            let Some((backend, device)) = opened else {
                continue;
            };
            if self.admitted.get(row).copied().unwrap_or(false)
                && let Err(refusal) = self.parent.retire_row(row)
            {
                eprintln!(
                    "tenta plugin_load warning: an unloaded model's source row was kept: {refusal}"
                );
            }
            if let Err(refusal) = self.execution.close_device(&device) {
                eprintln!(
                    "tenta plugin_load warning: the backend kept an unloaded model's device: \
                     {refusal}"
                );
            }
            if let Err(refusal) = self.execution.destroy(&backend) {
                eprintln!(
                    "tenta plugin_load warning: the backend kept an unloaded model's backend: \
                     {refusal}"
                );
            }
        }
    }
}

/// **The one device every graph model of a CPU server runs on, with the source row its loads and
/// runs are lent** (S4d E1, E6).
///
/// Several graphs share one device, one account and one row (S4-C32): the row is the device's
/// source registration, and each graph's loan is issued from it. The order is the source parent's
/// contract, as [`PublishedSources::publish`] follows it: the parent's finite row exists and its
/// session is associated, the backend and the device are created and the parent's endpoint is
/// installed on the device, the parent is published last, and only then is the row admitted.
/// Dropping it gives the row back, then the device, then the backend; a refusal is said, not
/// swallowed.
pub(crate) struct GraphDevice {
    execution: ExecutionFront,
    port: Rc<ModelPort>,
    parent: tenta_serving::plugin::OriginalSourceParent<()>,
    opened: Option<(BackendFront, DeviceFront)>,
    /// The physical device the graph device was opened on (`open_device`'s ordinal).
    card: u64,
    admitted: bool,
}

impl GraphDevice {
    /// The physical device the graph device was opened on, the card its graph loads run on.
    pub(crate) const fn card(&self) -> u64 {
        self.card
    }

    /// The execution front the graph sessions borrow.
    pub(crate) const fn execution(&self) -> &ExecutionFront {
        &self.execution
    }

    /// The model port the graph sessions borrow.
    pub(crate) fn port(&self) -> &ModelPort {
        &self.port
    }

    /// The opened device.
    pub(crate) fn device(&self) -> io::Result<&DeviceFront> {
        self.opened
            .as_ref()
            .map(|(_, device)| device)
            .ok_or_else(|| io::Error::other("the graph device is not open"))
    }

    /// The security envelope every graph session on this device runs under.
    pub(crate) const fn security() -> SecurityEnvelope {
        SECURITY
    }

    /// A fresh operation loan on the device's admitted row.
    pub(crate) fn loan(&self) -> io::Result<tenta_serving::plugin::SourceOperationLoan<()>> {
        self.parent
            .issue(0)
            .map_err(|refusal| io::Error::other(format!("the graph source row: {refusal:?}")))
    }

    /// **The device's placement report, read once** (S4-4): the graph account's limit is read
    /// off it before any load.
    pub(crate) fn capabilities(&self) -> io::Result<PlacementCapabilitiesRepr> {
        self.execution
            .placement_capabilities(self.device()?)
            .map_err(|refusal| refused("reading the device's placement figures", &refusal))
    }
}

impl Drop for GraphDevice {
    fn drop(&mut self) {
        if self.admitted
            && let Err(refusal) = self.parent.retire_row(0)
        {
            eprintln!("tenta graph warning: the graph source row was kept: {refusal:?}");
        }
        if let Some((backend, device)) = self.opened.take() {
            if let Err(refusal) = self.execution.close_device(&device) {
                eprintln!("tenta graph warning: the backend kept the graph device: {refusal}");
            }
            if let Err(refusal) = self.execution.destroy(&backend) {
                eprintln!("tenta graph warning: the backend kept the graph backend: {refusal}");
            }
        }
    }
}

/// **One card's readings under the ceiling**: `(ordinal, available at the first reading, total, free
/// at the latest, the process's overhead there, whether the device's memory is the host's own, the
/// device's own free figure at the first reading)` ([`PluginHost::ceiling_on`]). The available figure
/// is the ceiling's base (on the Apple GPU the smaller of the device's figure and the host's
/// reclaimable memory, [`crate::backend::unified_available`]); what the server holds is the device's
/// own figure fallen since its first reading, read the same way at both ends (the Mac session's
/// M5 Max, 2026-11-13: the min of the two at the start against the device's figure now read 11.04 GB
/// held beside 16.58 GB of weights).
type FirstReading = (u64, u64, u64, u64, u64, bool, u64);

/// **The cache pair a sealed model runs, as the placement ABI's tags**: its effective plan's key and value cache roles
/// (ABI 22 `get_precision_plan`) where they name FP16 or FP8 E4M3, else the `declared` pair's tag for that half (no
/// plan group, a role the plan does not list, `NATIVE`, or an encoding with no tag here).
fn effective_cache_pair(
    plan: Option<&[tenta_serving::plugin::PrecisionRoleRepr]>,
    declared: (u32, u32),
) -> (u32, u32) {
    use tenta_serving::plugin::KvBlockBytesRepr as Kv;
    use tenta_serving::plugin::precision_role as role;
    let tag = |wanted: u32, declared: u32| {
        plan.and_then(|plan| plan.iter().find(|entry| entry.role == wanted))
            .and_then(|entry| match entry.encoding {
                tenta_serving::plugin::PLAN_FP16 => Some(Kv::ENCODING_FP16),
                tenta_serving::plugin::PLAN_FP8_E4M3 => Some(Kv::ENCODING_FP8_E4M3),
                _ => None,
            })
            .unwrap_or(declared)
    };
    (
        tag(role::KV_CACHE_KEY, declared.0),
        tag(role::KV_CACHE_VALUE, declared.1),
    )
}

/// **What a refused voice request is, where the device's record is its own**, as the error of a refused `synthesize`
/// carries it to the speech route (`piper_road::speech_refusal`): a typed value, read back by a downcast, so the
/// verdict does not travel in an error kind. Its text is the refusal with the backend's record.
#[derive(Debug)]
pub(crate) struct SpeechRefused {
    pub(crate) kind: SpeechKind,
    pub(crate) text: String,
}

impl std::fmt::Display for SpeechRefused {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.text)
    }
}

impl std::error::Error for SpeechRefused {}

/// What a refused `synthesize` is answered as ([`speech_verdict`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpeechKind {
    /// The device has no room for the request now: `429`, to be retried.
    NoRoom,
    /// The request is at fault, as the backend read it: `400`.
    RequestAtFault,
    /// Anything else: the executor's refusal, `500`.
    Executor,
}

/// How the plugin answered a refused `synthesize`, as [`speech_verdict`] reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpeechStatus {
    /// The plugin's ordinary `BUSY`.
    Busy,
    /// The plugin's `INVALID`.
    Invalid,
    /// Any other status of the plugin's.
    Other,
    /// Not the plugin's answer at all: the host's adapter refused before it.
    NotThePlugins,
}

/// What [`speech_verdict`] decided of a refused voice request.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SpeechVerdict {
    /// The refusal's text, with the backend's record only where it is the request's own.
    pub(crate) text: String,
    pub(crate) kind: SpeechKind,
}

/// **What a refused `synthesize` is read as**, from the refusal's own text `bare`, how the plugin answered and the
/// device's reason record as read once after the word (`(its code is memory, its code's name, its detail)`, `None`
/// for none).
///
/// **A record belongs to a word the backend was sent** (the shared rule of 2026-11-19: every backend's word guard
/// sets the device's record at every refused word, its own or none; the table that kept this off for every backend
/// until each had a card test is deleted, since the guard makes it so by construction, and the off-table was a
/// second name for the rule).
///
/// - **A refusal the plugin answered**: the record is the request's own, and the text ends `(reason <name>:
///   <detail>)` where there is one, which the client is told. `BUSY` with a memory record is the device having no
///   room now (`429`, retried); `INVALID` is the client's request at fault (`400`: outside the voice's bounds, or
///   past what its working set can ever hold, whose sentence ends `: no retry serves it`; the status says it, no
///   sentence is matched); a `BUSY` with any other record, or none, and every other status are the executor's
///   (`500`).
/// - **A refusal the host's adapter made before the plugin** (a destination below the bound, an id past the voice's
///   alphabet, a length scale past the range: the backend was never asked, Spark's reading of 2026-11-20): the record
///   on the device is an earlier word's, another request's or another model's. It is never relayed and decides
///   nothing: the text is the status alone, the executor's refusal.
pub(crate) fn speech_verdict(
    bare: &str,
    status: SpeechStatus,
    record: Option<(bool, &str, &str)>,
) -> SpeechVerdict {
    if status == SpeechStatus::NotThePlugins {
        return SpeechVerdict {
            text: bare.to_owned(),
            kind: SpeechKind::Executor,
        };
    }
    let text = match record {
        Some((_, name, detail)) => format!("{bare} (reason {name}: {detail})"),
        None => bare.to_owned(),
    };
    let kind = match (status, record) {
        (SpeechStatus::Busy, Some((true, ..))) => SpeechKind::NoRoom,
        (SpeechStatus::Invalid, _) => SpeechKind::RequestAtFault,
        _ => SpeechKind::Executor,
    };
    SpeechVerdict { text, kind }
}

/// **What one logical block of a model's pool costs over everything that holds it**, the figure its executor turns a
/// shortfall in bytes into blocks by (`AdapterModelStepExecutor::with_kv_block_bytes`); `None` where it is not known.
///
/// - **A tensor group** (`ranks`, group 25's `cache_bytes_per_block` a rank, what the block costs it in one cached
///   layer): the sum over the ranks, since every rank holds its key heads' share of every block, times the cached
///   layers the answer is priced over (`one_layer.1`).
/// - **A span by layers** (`stages`, each stage's cached layers): one layer's key and value bytes a block
///   (`one_layer.0`) times the cached layers of every stage, since each stage holds its own layers' part of the block.
/// - **One card**: one layer's bytes times the shape's cached layers (`one_layer.1`).
pub(crate) fn pool_block_bytes(
    ranks: Option<&[u64]>,
    stages: Option<&[u64]>,
    one_layer: Option<(u64, u64)>,
) -> Option<u64> {
    let sum = |parts: &[u64]| {
        parts
            .iter()
            .fold(0_u64, |sum, part| sum.saturating_add(*part))
    };
    let bytes = match (ranks, stages) {
        (Some(ranks), _) => sum(ranks).saturating_mul(one_layer?.1),
        (None, Some(stages)) => one_layer?.0.saturating_mul(sum(stages)),
        (None, None) => {
            let (layer, layers) = one_layer?;
            layer.saturating_mul(layers)
        }
    };
    (bytes > 0).then_some(bytes)
}

/// **[`pool_block_bytes`] card by card**, in the order the model's cards hold it: a tensor group's ranks each their
/// own figure times the cached layers, a span's stages each one layer's bytes times their cached layers, one card the
/// whole block. Empty where the figure is not known, so nothing is counted by it.
pub(crate) fn pool_block_bytes_by_card(
    ranks: Option<&[u64]>,
    stages: Option<&[u64]>,
    one_layer: Option<(u64, u64)>,
) -> Vec<u64> {
    match (ranks, stages, one_layer) {
        (Some(ranks), _, Some((_, layers))) => ranks
            .iter()
            .map(|rank| rank.saturating_mul(layers))
            .collect(),
        (None, Some(stages), Some((layer, _))) => stages
            .iter()
            .map(|cached| layer.saturating_mul(*cached))
            .collect(),
        (None, None, Some((layer, layers))) => vec![layer.saturating_mul(layers)],
        _ => Vec::new(),
    }
}

/// **What a load was planned to keep and what the server held on its card before it** ([`PluginHost::admit_load_peak`]),
/// for the reading after it ([`PluginHost::note_load_seen`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LoadSeen {
    /// A stage on the card: what the server held there before the load, and what the load was planned to keep.
    card: Option<(u64, u64)>,
    card_stage: u64,
    host_stage: u64,
    /// The host's available memory before the load, where it was read.
    host_before: Option<u64>,
}

/// **What a load keeps on its card under its plan**: the weights the plan leaves there (all of them for a fit or a
/// whole placement, at most the operator's bytes under `AtMost`) and its working set's charge. The review of
/// fb0342a71: the whole model's weights were held to the card whatever the plan placed elsewhere.
fn steady_on_card(
    weights: u64,
    on_card: tenta_serving::placement::WeightsOnCard,
    working: u64,
) -> u64 {
    let kept = match on_card {
        tenta_serving::placement::WeightsOnCard::AtMost(bytes) => weights.min(bytes),
        _ => weights,
    };
    kept.saturating_add(working)
}

/// **The host's available memory when a load's last chunk was written**, before its seal ([`PluginHost::seal`]);
/// `u64::MAX` where no load asked for it, [`HOST_READING_WANTED`] where a staged load armed it and it is not read yet.
/// One load at a time writes it, on the thread that loads.
static HOST_AFTER_CHUNKS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);

/// [`HOST_AFTER_CHUNKS`] armed by a load whose backend stages ([`PluginHost::admit_load_peak`]) and not yet read.
const HOST_READING_WANTED: u64 = u64::MAX - 1;

/// **What the host's own upload holds while a load's chunks are written** (`ProducedManifest::upload`: sixteen
/// buffers of 16 MiB at most, eight workers' two each, and the constants span of at most 64 MiB), which the reading
/// after the last chunk carries beside a backend's staging.
const UPLOAD_HOST_BYTES: u64 = 16 * 16 * 1024 * 1024 + 64 * 1024 * 1024;

/// **How far a reading after a load may stand past its plan before the line names it**: a granule a part, taken as
/// 64 MiB (the memory contract's bound on a card's unattributed part).
const LOAD_SEEN_SLACK: u64 = 64 * 1024 * 1024;

/// **The readings a load leaves, as the words the line prints** ([`PluginHost::note_load_seen`]), worded for what each
/// can prove; none sees the instant itself, which lies inside the seal word.
///
/// - **A stage in host memory or on the card** (a discrete card: the backend keeps it on the card where the card holds
///   it twice, said `side=host-or-card reading=host-memory`): `staged_seen`, the fall of the host's available memory
///   from before the load to the write of its last chunk, named `staged_past_plan` where it is past the planned stage,
///   the upload's own buffers and the slack. **`staged_past_plan` is advisory**: the reading is the whole host's, right
///   only on a quiet machine (the 3090's 27B read 1,084,204,306 B past its plan while another load overlapped it), so
///   it names something to look at, never an excess by itself; and `host_after_seal`, the fall once the model is sealed and its drafter
///   attached (the stage is gone; what remains is what the load keeps in host memory, unpriced here). **Both are the
///   host's memory**: they mean the stage only where the stage was in host memory, and where it was on the card they
///   show the host's own movement (the 3090's 0.8B: a stage of 526 MB on the card, a host fall of 771 MB).
/// - **A stage on the card** (the card's memory is the host's): `staged_seen=unmeasured`, since the reading carries the
///   weights and the page cache; `after_seal`, what the server holds on the card past what it held before, named
///   `after_seal_past_plan` where it is past the plan and the slack (a stage that outlived its seal, or a part nobody
///   priced).
fn load_seen_words(
    seen: &LoadSeen,
    (host_after_chunks, host_now): (Option<u64>, Option<u64>),
    taken: Option<u64>,
    drafter_attach: u64,
) -> String {
    let Some((_, steady)) = seen.card else {
        let fall = |after: Option<u64>| {
            seen.host_before
                .zip(after)
                .map(|(before, after)| before.saturating_sub(after))
        };
        let staged = match fall(host_after_chunks) {
            Some(fell) => {
                let past = fell.saturating_sub(
                    seen.host_stage
                        .saturating_add(UPLOAD_HOST_BYTES)
                        .saturating_add(LOAD_SEEN_SLACK),
                );
                if past > 0 {
                    format!("staged_seen={fell} staged_past_plan={past}")
                } else {
                    format!("staged_seen={fell}")
                }
            }
            None => "staged_seen=unmeasured reason=host-memory-unread".to_owned(),
        };
        let after = fall(host_now).map_or_else(
            || "host_after_seal=unmeasured reason=host-memory-unread".to_owned(),
            |fell| format!("host_after_seal={fell}"),
        );
        // `host-or-card`, as the line before the load says it: the backend keeps the stage on the card where the card
        // holds it twice, and the two readings here are the host's memory, which then show the host's own movement
        return format!(
            "stage={} side=host-or-card reading=host-memory {staged} {after}",
            seen.host_stage
        );
    };
    let planned = steady.saturating_add(drafter_attach);
    let after = match taken {
        Some(taken) => {
            let past = taken.saturating_sub(planned.saturating_add(LOAD_SEEN_SLACK));
            if past > 0 {
                format!("after_seal={taken} after_seal_past_plan={past}")
            } else {
                format!("after_seal={taken}")
            }
        }
        None => "after_seal=unmeasured reason=card-unread".to_owned(),
    };
    format!(
        "stage={} side=card planned={planned} staged_seen=unmeasured reason=device-free-is-host-memory {after}",
        seen.card_stage
    )
}

/// **The device ceiling on one card** ([`PluginHost::ceiling_on`]): the ceiling, its bytes, what
/// the card had available at the server's first reading, its total, and what the server held there
/// at the latest reading.
pub(crate) type CeilingOnDevice = (crate::memory_ceiling::MemoryCeiling, u64, u64, u64, u64);

/// **What the placement plan reads of its host** (`one_model_plan` and the functions it calls, in `main.rs`): the
/// reports, the ceilings, the cards' holdings and the declarations a plan is cut from, and the one note a plan leaves
/// on its host. A seam and nothing more: [`PluginHost`] answers every word with its own method of the same name, so
/// the plan computes what it computed before the seam existed, and a test answers them from scripted readings and
/// RUNS the plan (the review of 4e69c087d: a plan that takes a real host and a produced model could only be read,
/// and a one-shot command's refusals went through `serve`'s arms unseen).
pub(crate) trait PlanReadings {
    /// [`PluginHost::ceiling`].
    fn ceiling(&self) -> Option<crate::memory_ceiling::MemoryCeiling>;
    /// [`PluginHost::ceiling_on`].
    fn ceiling_on(&self, ordinal: u64) -> Option<CeilingOnDevice>;
    /// [`PluginHost::declares_one_budget_pool`].
    fn declares_one_budget_pool(&self) -> io::Result<bool>;
    /// [`PluginHost::declares_prefix_transfer_async`].
    fn declares_prefix_transfer_async(&self) -> io::Result<bool>;
    /// [`PluginHost::declares_seat_lifecycle`].
    fn declares_seat_lifecycle(&self) -> io::Result<bool>;
    /// [`PluginHost::declares_prefix_at_own_end`].
    fn declares_prefix_at_own_end(&self) -> io::Result<bool>;
    /// [`PluginHost::device_probe`].
    fn device_probe(
        &self,
    ) -> io::Result<(PlacementCapabilitiesRepr, u64, PlacementCapabilitiesRepr)>;
    /// [`PluginHost::held_on_unified_devices`].
    fn held_on_unified_devices(&self) -> u64;
    /// [`PluginHost::holds_a_ceiling`].
    fn holds_a_ceiling(&self) -> bool;
    /// [`PluginHost::lists_precision_role`].
    fn lists_precision_role(&self, role: u32) -> io::Result<bool>;
    /// [`PluginHost::loading_card`].
    fn loading_card(&self) -> u64;
    /// [`PluginHost::note_seat_slope`].
    fn note_seat_slope(&self, ordinal: u64, bytes: u64);
    /// [`PluginHost::placement_reports`].
    fn placement_reports(
        &self,
        models: &[PlacementQuestion<'_>],
        encodings: (u32, u32),
    ) -> io::Result<PlacementReports>;
    /// [`PluginHost::planned_drafter_attach_bytes`].
    fn planned_drafter_attach_bytes(&self) -> u64;
    /// [`PluginHost::planned_drafter_host`].
    fn planned_drafter_host(&self) -> u64;
    /// [`PluginHost::planned_drafter_on`].
    fn planned_drafter_on(&self, ordinal: u64) -> u64;
    /// [`PluginHost::planned_drafter_seat_ring`].
    fn planned_drafter_seat_ring(&self, name: &str) -> u64;
    /// [`PluginHost::planned_drafter_snapshot_section`]; none on a host that plans no drafter's context.
    fn planned_drafter_snapshot_section(&self, _name: &str) -> u64 {
        0
    }
    /// [`PluginHost::planned_tower_on`].
    fn planned_tower_on(&self, ordinal: u64, seats: u64) -> u64;
    /// [`PluginHost::process_overhead_charged`].
    fn process_overhead_charged(&self, ordinal: u64) -> u64;
    /// [`PluginHost::unified_card`].
    fn unified_card(&self, ordinal: u64) -> bool;
    /// **The row of `backend::MAPPED_HOST_COST_BY_TARGET` for card `ordinal`** ([`crate::backend::mapped_host_cost`]): bytes
    /// the host's kernel holds a 4 KiB page a one-memory device maps, zero none.
    fn mapped_host_cost(&self, ordinal: u64) -> u64;
    /// [`PluginHost::read_the_loading_card_under_the_ceiling`].
    ///
    /// # Errors
    ///
    /// As the host's.
    fn read_the_loading_card_under_the_ceiling(&self) -> io::Result<()>;
    /// [`PluginHost::process_resident_for_other`].
    fn process_resident_for_other(&self) -> Option<u64>;
    /// [`PluginHost::bytes_inside_the_process_figure`].
    fn bytes_inside_the_process_figure(&self, device_held: u64) -> u64;
    /// [`PluginHost::device_is_inside_the_process_figure`].
    fn device_is_inside_the_process_figure(&self) -> bool;
    /// **The RAM ceiling as it was read at the start** ([`crate::memory_ceiling::ram`], a process static): `None`
    /// with no ceiling held. A reading of the process the plan takes, behind the host so a plan can be run over
    /// stated figures.
    fn ram_ceiling(&self) -> Option<crate::memory_ceiling::RamState>;
    /// **The host's memory now** ([`crate::backend::cpu_system_memory`]).
    fn host_memory(&self) -> tenta_serving::placement::SystemMemory;
    /// **The drafter image still held between its seal and its attach** ([`drafter_image_in_flight`], a process
    /// static).
    fn drafter_image_in_flight(&self) -> u64;
    /// **The image bytes of a drafter set aside while the plan is asked without it** ([`drafter_image_set_aside`]): taken
    /// off the readings of what the server holds, never given room.
    fn drafter_image_set_aside(&self) -> u64;
}

impl PlanReadings for PluginHost {
    fn ceiling(&self) -> Option<crate::memory_ceiling::MemoryCeiling> {
        Self::ceiling(self)
    }
    fn declares_prefix_transfer_async(&self) -> io::Result<bool> {
        Self::declares_prefix_transfer_async(self)
    }
    fn ceiling_on(&self, ordinal: u64) -> Option<CeilingOnDevice> {
        Self::ceiling_on(self, ordinal)
    }
    fn declares_one_budget_pool(&self) -> io::Result<bool> {
        Self::declares_one_budget_pool(self)
    }
    fn declares_seat_lifecycle(&self) -> io::Result<bool> {
        Self::declares_seat_lifecycle(self)
    }
    fn declares_prefix_at_own_end(&self) -> io::Result<bool> {
        Self::declares_prefix_at_own_end(self)
    }
    fn device_probe(
        &self,
    ) -> io::Result<(PlacementCapabilitiesRepr, u64, PlacementCapabilitiesRepr)> {
        Self::device_probe(self)
    }
    fn held_on_unified_devices(&self) -> u64 {
        Self::held_on_unified_devices(self)
    }
    fn holds_a_ceiling(&self) -> bool {
        Self::holds_a_ceiling(self)
    }
    fn lists_precision_role(&self, role: u32) -> io::Result<bool> {
        Self::lists_precision_role(self, role)
    }
    fn loading_card(&self) -> u64 {
        Self::loading_card(self)
    }
    fn note_seat_slope(&self, ordinal: u64, bytes: u64) {
        Self::note_seat_slope(self, ordinal, bytes);
    }
    fn placement_reports(
        &self,
        models: &[PlacementQuestion<'_>],
        encodings: (u32, u32),
    ) -> io::Result<PlacementReports> {
        Self::placement_reports(self, models, encodings)
    }
    fn planned_drafter_attach_bytes(&self) -> u64 {
        Self::planned_drafter_attach_bytes(self)
    }
    fn planned_drafter_host(&self) -> u64 {
        Self::planned_drafter_host(self)
    }
    fn planned_drafter_on(&self, ordinal: u64) -> u64 {
        Self::planned_drafter_on(self, ordinal)
    }
    fn planned_drafter_seat_ring(&self, name: &str) -> u64 {
        Self::planned_drafter_seat_ring(self, name)
    }
    fn planned_drafter_snapshot_section(&self, name: &str) -> u64 {
        Self::planned_drafter_snapshot_section(self, name)
    }
    fn planned_tower_on(&self, ordinal: u64, seats: u64) -> u64 {
        Self::planned_tower_on(self, ordinal, seats)
    }
    fn process_overhead_charged(&self, ordinal: u64) -> u64 {
        Self::process_overhead_charged(self, ordinal)
    }
    fn unified_card(&self, ordinal: u64) -> bool {
        Self::unified_card(self, ordinal)
    }
    fn mapped_host_cost(&self, ordinal: u64) -> u64 {
        crate::backend::mapped_host_cost(self.chosen, ordinal)
    }
    fn read_the_loading_card_under_the_ceiling(&self) -> io::Result<()> {
        Self::read_the_loading_card_under_the_ceiling(self)
    }
    fn process_resident_for_other(&self) -> Option<u64> {
        Self::process_resident_for_other(self)
    }
    fn bytes_inside_the_process_figure(&self, device_held: u64) -> u64 {
        Self::bytes_inside_the_process_figure(self, device_held)
    }
    fn device_is_inside_the_process_figure(&self) -> bool {
        Self::device_is_inside_the_process_figure(self)
    }
    fn ram_ceiling(&self) -> Option<crate::memory_ceiling::RamState> {
        crate::memory_ceiling::ram()
    }
    fn host_memory(&self) -> tenta_serving::placement::SystemMemory {
        crate::backend::cpu_system_memory()
    }
    fn drafter_image_in_flight(&self) -> u64 {
        drafter_image_in_flight()
    }
    fn drafter_image_set_aside(&self) -> u64 {
        drafter_image_set_aside()
    }
}

/// **What the placement plan reads of a model**: its encoded manifest and address, its resident metadata, its shape
/// and its two weight figures. [`PreparedModel`] answers each with its own method; a test answers them from a model it
/// describes, since a produced model cannot be made without a real file ([`PlanReadings`]).
pub(crate) trait PlanModel {
    /// The production binds its layer geometry once across seat and window trials.
    fn layered_demand(&self) -> io::Result<&LayeredHostDemand> {
        Err(io::Error::other("no production for layered host placement"))
    }

    /// [`PreparedModel::manifest`].
    fn manifest(&self) -> (&[u8], ContentHashRepr);
    /// [`PreparedModel::metadata`].
    fn metadata(&self) -> Option<(&[u8], ContentHashRepr)>;
    /// [`PreparedModel::shape`].
    fn shape(&self) -> ModelShapeRepr;
    /// [`PreparedModel::resident_weight_bytes`].
    fn resident_weight_bytes(&self) -> u64;
    /// [`PreparedModel::weight_arena_bytes`].
    fn weight_arena_bytes(&self) -> u64;
    /// [`PreparedModel::plan_family`].
    fn plan_family(&self) -> Option<tenta_serving::ModelFamily>;
    /// **The model's key/value lanes on each rank of a group of `ranks`** (`AdmittedModel::kv_lanes`): its rows grouped
    /// by window, a rank's cut by the shared rule past one card; `None` for a model whose shape states none.
    ///
    /// # Errors
    ///
    /// The shared rule's refusal of a rank's cut.
    fn kv_lanes(&self, ranks: usize) -> io::Result<Option<tenta_serving::execute::KvLanes>>;
}

impl PlanModel for PreparedModel {
    fn layered_demand(&self) -> io::Result<&LayeredHostDemand> {
        if let Some(demand) = self.host_demand.get() {
            return Ok(demand);
        }
        let produced = self
            .produced()
            .ok_or_else(|| io::Error::other("missing layered production"))?;
        let demand = tenta_serving::placement::layered_host_demand(produced, self.manifest())?;
        Ok(self.host_demand.get_or_init(|| Box::new(demand)))
    }

    fn manifest(&self) -> (&[u8], ContentHashRepr) {
        Self::manifest(self)
    }
    fn metadata(&self) -> Option<(&[u8], ContentHashRepr)> {
        Self::metadata(self)
    }
    fn shape(&self) -> ModelShapeRepr {
        Self::shape(self)
    }
    fn resident_weight_bytes(&self) -> u64 {
        Self::resident_weight_bytes(self)
    }
    fn weight_arena_bytes(&self) -> u64 {
        Self::weight_arena_bytes(self)
    }
    fn plan_family(&self) -> Option<tenta_serving::ModelFamily> {
        Self::plan_family(self)
    }
    fn kv_lanes(&self, ranks: usize) -> io::Result<Option<tenta_serving::execute::KvLanes>> {
        self.source
            .model()
            .map_or(Ok(None), |model| model.kv_lanes(ranks))
            .map_err(|refusal| io::Error::new(io::ErrorKind::InvalidInput, refusal.to_string()))
    }
}

/// A shared model is read as the model it shares: the plan holds its models behind `Rc`.
impl<M: PlanModel> PlanModel for std::rc::Rc<M> {
    fn layered_demand(&self) -> io::Result<&LayeredHostDemand> {
        M::layered_demand(self)
    }

    fn manifest(&self) -> (&[u8], ContentHashRepr) {
        M::manifest(self)
    }
    fn metadata(&self) -> Option<(&[u8], ContentHashRepr)> {
        M::metadata(self)
    }
    fn shape(&self) -> ModelShapeRepr {
        M::shape(self)
    }
    fn resident_weight_bytes(&self) -> u64 {
        M::resident_weight_bytes(self)
    }
    fn weight_arena_bytes(&self) -> u64 {
        M::weight_arena_bytes(self)
    }
    fn plan_family(&self) -> Option<tenta_serving::ModelFamily> {
        M::plan_family(self)
    }
    fn kv_lanes(&self, ranks: usize) -> io::Result<Option<tenta_serving::execute::KvLanes>> {
        M::kv_lanes(self, ranks)
    }
}

/// **One model a host asks the placement words about** (ADR-0039, ADR-0040): its name, its shape,
/// the seats and positions its pool declares, the encoded manifest and content address its load
/// will begin with, and its encoded resident metadata under the address the manifest names (ABI 58,
/// [`PreparedModel::metadata`]; `None` where the production holds none).
pub(crate) type PlacementQuestion<'a> = (
    &'a str,
    ModelShapeRepr,
    u64,
    u64,
    &'a [u8],
    ContentHashRepr,
    Option<(&'a [u8], ContentHashRepr)>,
);

/// **What the model file at `path` says of itself for a drafter's match** (ADR-0070, its header alone), `None` for a
/// file whose header does not read or that its metadata does not recognise (admission refuses it by name later).
fn draft_target_of(path: &Path) -> Option<tenta_serving::dflash::DraftTarget> {
    tenta_serving::ModelClass::read_draft_target(path).ok()
}

// Only a sidecar has a directory. The release's types and offsets follow from its schema.
// Do not read the target's payloads, synthesize a source digest or consult the download cache here.
fn nano_head_layout(
    entry: &'static tenta_serving::dflash::DrafterEntry,
) -> io::Result<(Option<std::path::PathBuf>, tenta_serving::mtp::NanoMtpHead)> {
    if entry.id == tenta_serving::dflash::EMBEDDED_NEMOCHONK_MTP {
        let head = tenta_serving::mtp::NanoMtpHead::from_release()
            .map_err(|error| refused("planning the embedded Nano head", &error))?;
        return Ok((None, head));
    }
    let directory = crate::drafter_cache::ensure(entry)?;
    let head = tenta_serving::mtp::pinned_nano_head(entry, &directory)
        .map_err(|error| refused("reading the pinned head", &error))?;
    Ok((Some(directory), head))
}

/// **What the card is, for placement, and what each admitted model would cost on it** — read
/// through the plugin ABI before anything is loaded (ADR-0039, ABI 14 group 18).
#[derive(Debug)]
pub(crate) struct PlacementReports {
    /// The card's tiers, granule, alignment, headroom and pool block.
    pub(crate) capabilities: PlacementCapabilitiesRepr,
    /// For each model asked about, in order: what a block of its pool costs in the cache encoding
    /// this run declared, and the working set its engine opens.
    pub(crate) models: Vec<(KvBlockBytesRepr, WorkingSetRepr)>,
    /// For each model, in the same order: what a streaming window costs for its shape and what of
    /// its manifest's arena never streams (ADR-0040, group 19), or `None` for a backend that does
    /// not stream weights.
    pub(crate) windows: Vec<Option<tenta_serving::plugin::StreamingWindowRepr>>,
    /// **The host bytes this host will hold that the system cannot see yet**: a planned drafter's
    /// (TF-P02-095) and the replicas planned before this reading (ADR-0061 §6). The system's
    /// reading is lowered by all of them (`SystemMemory::less`) wherever the host tier is divided
    /// off these reports; the pinned part of them ([`Self::hold_on_host`]) is also already taken
    /// off `capabilities.host_free`, and the pageable part ([`Self::hold_pageable`]) is not.
    pub(crate) host_held: u64,
    /// **Whether the backend hands seats out on demand** (ABI 41 group 38, ADR-0067): then the
    /// workspace's seat count is an id range and a server needs the smallest cache of one seat to
    /// answer, never of every id ([`Self::floor_seats`]).
    pub(crate) on_demand_seats: bool,
}

impl PlacementReports {
    /// **The seats the smallest serving cache is counted over** (ADR-0067): one on a backend that
    /// hands seats out on demand, whatever the id range; `seats` where every seat is provisioned.
    /// Counting the id range charged a 1,024-seat floor to a 7B model on a 16 GB card and refused
    /// its weight tiers.
    pub(crate) const fn floor_seats(&self, seats: usize) -> usize {
        if self.on_demand_seats { 1 } else { seats }
    }

    /// **Counts `bytes` of host memory as held** (TF-P02-095): a planned drafter's host tables,
    /// charged to the reported host tier as its device bytes are charged to the card, and recorded
    /// so the system's reading is lowered by them too.
    pub(crate) const fn hold_on_host(&mut self, bytes: u64) {
        self.capabilities.host_free = self.capabilities.host_free.saturating_sub(bytes);
        self.host_held = self.host_held.saturating_add(bytes);
    }

    /// **Counts `bytes` of ordinary process memory as held** (TF-P02-125): memory the system's
    /// reading will lose — a planned replica's prefix cache memory tier, images in this process's
    /// heap (ADR-0054) — and the reported host tier does not count, since the driver pins none of
    /// those images (the pinned image an export or an import stages is held as pinned).
    pub(crate) const fn hold_pageable(&mut self, bytes: u64) {
        self.host_held = self.host_held.saturating_add(bytes);
    }
}

impl PluginHost {
    /// **The card's placement figures, and each model's, before any of them is loaded** (ADR-0039).
    ///
    /// Opens a backend and the card through this host's registration, asks the three words of group
    /// 18 — the card's report once, and for each `(shape, seats, positions)` the block cost in the
    /// encoding pair `encodings` names and the working set — and gives the device and the backend
    /// back before it answers. This is the reading `NativeContext::open_primary` was called for
    /// directly until slice S5: the binary reads the card through the ABI now, and a refused word
    /// is a refusal here, naming the model.
    pub(crate) fn placement_reports(
        &self,
        models: &[PlacementQuestion<'_>],
        encodings: (u32, u32),
    ) -> io::Result<PlacementReports> {
        self.placement_reports_on(self.ordinal.get(), models, encodings)
    }

    /// **The split's load-time peak goes past the ceiling only where the card holds it there** (2026-11-14): while a
    /// drafter is split over a group the drafter's card holds the whole drafter beside its share, freed down to the
    /// share at the attach; the plan charges the share to the ceiling and keeps the peak to the memory the card had past
    /// its ceiling, else charges it too (onto the last of `shares`). Under the one byte budget the peak comes at the
    /// drafter's load and split, before the pool maps a byte, so the card has the room then and `P` is charged the
    /// steady share alone. Answers the room past the ceiling and whether the peak is kept beside the shares.
    fn charge_split_peak(
        &self,
        question: PlacementQuestion<'_>,
        encodings: (u32, u32),
        shares: &mut [u64],
        peak: u64,
    ) -> io::Result<(u64, bool)> {
        let card = self.drafter_cards.borrow().last().copied();
        let headroom = self
            .placement_reports(&[question], encodings)?
            .capabilities
            .driver_headroom;
        let past_ceiling = card
            .and_then(|card| self.ceiling_on(card))
            .map_or(0, |(_, bytes, available, _, _)| {
                available.saturating_sub(bytes).saturating_sub(headroom)
            });
        let peak_beside = peak <= past_ceiling || crate::precision::names_pool_accounting();
        if !peak_beside && let Some(last) = shares.last_mut() {
            *last = last.saturating_add(peak);
        }
        Ok((past_ceiling, peak_beside))
    }

    /// **Holds every placement report this host reads afterwards under `ceiling`** (`--vram`,
    /// owner decision of 2026-11-12): the most this server holds on each device it uses.
    pub(crate) fn hold_under(&self, ceiling: crate::memory_ceiling::MemoryCeiling) {
        self.memory_ceiling.set(Some(ceiling));
    }

    /// **`ceiling` as card `ordinal` holds it**: a written one as it is, an unwritten one at the card's own default share.
    fn ceiling_of_card(
        &self,
        ceiling: crate::memory_ceiling::MemoryCeiling,
        ordinal: u64,
    ) -> crate::memory_ceiling::MemoryCeiling {
        self.default_shares
            .borrow()
            .iter()
            .find(|(card, _)| *card == ordinal)
            .map_or(ceiling, |(_, percent)| {
                ceiling.defaulting_to_percent(*percent)
            })
    }

    /// **Settles discrete card `ordinal`'s default share at its first reading** and says it with its reason
    /// ([`crate::memory_ceiling::default_share`]): each card its own, so one of a pair may drive a monitor.
    fn note_default_share(&self, ordinal: u64) {
        let Some(facts) = crate::backend::discrete_card(self.chosen, ordinal) else {
            return;
        };
        let devices = std::path::Path::new("/sys/bus/pci/devices");
        let outputs = crate::memory_ceiling::outputs_of(devices, &facts.address);
        let (percent, why) = crate::memory_ceiling::default_share(facts.row, &outputs);
        detail!(
            "tenta vram_default card={ordinal} address={} target={} percent={percent} reason={why}",
            facts.address,
            facts.target
        );
        self.default_shares.borrow_mut().push((ordinal, percent));
    }

    /// **The ceiling on device `ordinal`**, `(ceiling, its bytes, what the device had available at
    /// this server's first reading, the device's total, what this server held there at its latest
    /// reading)`, or `None` with no ceiling or no reading of that device yet.
    pub(crate) fn ceiling_on(&self, ordinal: u64) -> Option<CeilingOnDevice> {
        let ceiling = self.memory_ceiling.get()?;
        let (started, total, latest, overhead, unified, device_started) = self
            .first_readings
            .borrow()
            .iter()
            .find(|(card, ..)| *card == ordinal)
            .map(
                |(_, started, total, latest, overhead, unified, device_started)| {
                    (
                        *started,
                        *total,
                        *latest,
                        *overhead,
                        *unified,
                        *device_started,
                    )
                },
            )?;
        let ceiling = self.ceiling_of_card(ceiling, ordinal);
        let bytes = crate::memory_ceiling::device_bytes(ceiling, (started, total), unified).ok()?;
        // (the ceiling as it binds: on a unified device an unwritten --vram beside a written --ram N% is its share)
        let ceiling = if unified {
            crate::memory_ceiling::unified_device_ceiling(
                ceiling,
                crate::memory_ceiling::ram(),
                started,
            )
        } else {
            ceiling
        };
        Some((
            ceiling,
            bytes,
            started,
            total,
            crate::memory_ceiling::held_since(device_started, latest, overhead),
        ))
    }

    /// **What the first reading of device `ordinal` charged for this process past its allocations** (the device probe's
    /// overhead, a CUDA context on NVIDIA; the memory contract's C1.6 `driver_overhead`), zero before a reading.
    pub(crate) fn process_overhead_charged(&self, ordinal: u64) -> u64 {
        self.first_readings
            .borrow()
            .iter()
            .find(|(card, ..)| *card == ordinal)
            .map_or(0, |(_, _, _, _, overhead, ..)| *overhead)
    }

    /// **Reads the loading card once under the ceiling, for the ceiling's own sake** (a one-shot command's
    /// conditional ceiling, [`crate::memory_ceiling::MemoryCeiling::device_where_unified`]): whether the device's
    /// memory is the host's own is known only at its first reading, and a written `--vram` or `--ram` on a discrete
    /// card must be refused by name before a manifest is hashed or a drafter ensured, as the first thing the card
    /// says. On a discrete card with no flag written it records nothing and changes nothing; on a unified device it
    /// is the first reading the plan's own would have been, taken earlier.
    ///
    /// # Errors
    ///
    /// The refusal of a written flag on a discrete card, or the device's report refused.
    pub(crate) fn read_the_loading_card_under_the_ceiling(&self) -> io::Result<()> {
        let ordinal = self.ordinal.get();
        let report = self.on_card(ordinal, |device| {
            self.execution
                .placement_capabilities(device)
                .map_err(|refusal| refused("reading the device for its ceiling", &refusal))
        })?;
        self.free_under_ceiling(
            ordinal,
            (
                report.device_free,
                report.device_total,
                report.driver_headroom,
            ),
            report.tier_count == tenta_serving::plugin::PlacementCapabilitiesRepr::ONE_TIER,
        )
        .map(|_| ())
    }

    /// **A graph device's report with its free memory held under this host's ceiling** (`--vram`; the ADR-0047
    /// amendment of 2026-12-01): the reading the graph account's limits are read off, as a text server's plan reads
    /// every report ([`Self::free_under_ceiling`] on the loading card's ordinal). The report as it is with no ceiling set,
    /// and a card that is not the host's memory read with two tiers ([`graph_tiers_of`]).
    ///
    /// # Errors
    ///
    /// A written ceiling past the device's total memory, naming both.
    pub(crate) fn graph_report_under_the_ceiling(
        &self,
        report: tenta_serving::plugin::PlacementCapabilitiesRepr,
    ) -> io::Result<tenta_serving::plugin::PlacementCapabilitiesRepr> {
        let mut report = graph_tiers_of(
            report,
            crate::backend::discrete_by_architecture(self.chosen),
            crate::memory_ceiling::host_memory_total(),
            crate::backend::cpu_system_memory().available(),
        );
        report.device_free = self.free_under_ceiling(
            self.ordinal.get(),
            (
                report.device_free,
                report.device_total,
                report.driver_headroom,
            ),
            report.tier_count == tenta_serving::plugin::PlacementCapabilitiesRepr::ONE_TIER,
        )?;
        Ok(report)
    }

    /// **What the loading card leaves this server under its ceiling, at its first reading**, for a decision made before
    /// the plan reads it (a withdrawn prompt given back, `give_back_withdrawn_prompts`): the reading
    /// [`Self::read_the_loading_card_under_the_ceiling`] takes, answered; none where the card's memory is the host's own.
    ///
    /// # Errors
    ///
    /// As [`Self::read_the_loading_card_under_the_ceiling`].
    pub(crate) fn loading_card_room_under_the_ceiling(&self) -> io::Result<Option<u64>> {
        let ordinal = self.ordinal.get();
        let report = self.on_card(ordinal, |device| {
            self.execution
                .placement_capabilities(device)
                .map_err(|refusal| refused("reading the device for its ceiling", &refusal))
        })?;
        let room = self.free_under_ceiling(
            ordinal,
            (
                report.device_free,
                report.device_total,
                report.driver_headroom,
            ),
            report.tier_count == tenta_serving::plugin::PlacementCapabilitiesRepr::ONE_TIER,
        )?;
        Ok((!self.unified_card(ordinal)).then_some(room))
    }

    /// Whether a ceiling holds this host ([`Self::hold_under`]): `serve`'s always; a one-shot command's
    /// ([`crate::memory_ceiling::MemoryCeiling::device_where_unified`]) once a device whose memory is the host's own
    /// was read under it, and never on a discrete card.
    pub(crate) fn holds_a_ceiling(&self) -> bool {
        self.ceiling().is_some()
    }

    /// The ceiling that holds this host, if any ([`Self::holds_a_ceiling`]).
    pub(crate) fn ceiling(&self) -> Option<crate::memory_ceiling::MemoryCeiling> {
        self.memory_ceiling.get().filter(|ceiling| {
            !ceiling.only_where_unified() || !self.first_readings.borrow().is_empty()
        })
    }

    /// The card this host's loads begin on.
    pub(crate) fn loading_card(&self) -> u64 {
        self.ordinal.get()
    }

    /// **The card the drafter loads on**: a span's drafter stage ([`Self::draft_on`]), else the loading card.
    fn drafter_card(&self) -> u64 {
        self.drafter_ordinal
            .get()
            .unwrap_or_else(|| self.loading_card())
    }

    /// **The free memory a reading of device `ordinal` leaves this server under its ceiling**:
    /// the reading itself with no ceiling set; otherwise [`crate::memory_ceiling::free_under_holding`] from
    /// the device's first reading, recorded here the first time the device is read.
    ///
    /// # Errors
    ///
    /// A written ceiling past the device's total memory, naming both.
    fn free_under_ceiling(
        &self,
        ordinal: u64,
        (free, total, headroom): (u64, u64, u64),
        one_tier: bool,
    ) -> io::Result<u64> {
        let Some(ceiling) = self.memory_ceiling.get() else {
            return Ok(free);
        };
        let known = self
            .first_readings
            .borrow()
            .iter()
            .find(|(card, ..)| *card == ordinal)
            .map(|(_, started, _, _, overhead, unified, device_started)| {
                (*started, *overhead, *unified, *device_started)
            });
        let (started, overhead, unified, device_started) = match known {
            Some(known) => known,
            None => {
                let unified = crate::memory_ceiling::device_is_unified(
                    crate::backend::discrete_by_architecture(self.chosen),
                    one_tier,
                    total,
                    crate::memory_ceiling::host_memory_total(),
                );
                // **a one-shot command's ceiling holds only a device whose memory is the host's own** (owner decision
                // of 2026-11-19): on a discrete card it is no ceiling at all, the reading answered as it is and
                // nothing recorded (so no probe of the device either, and every reader of the ceiling finds none);
                // a written flag is refused here, at the device's first reading, before anything is loaded
                if ceiling.only_where_unified() && !unified {
                    return match ceiling.refused_on_a_discrete_card() {
                        Some(refusal) => Err(io::Error::new(io::ErrorKind::InvalidInput, refusal)),
                        None => Ok(free),
                    };
                }
                // **a unified device's memory is the device's** (the owner's three tiers of 2026-11-21): from its first
                // reading an unwritten --ram is no host tier, and a written --vram and --ram may not pass the memory
                // together
                if unified {
                    // **said where it is known** (the coordinator's check of b00460ca0: keyed on the reading, so the GB10 says
                    // it too; the start line comes before any device is read): an unwritten --ram is no host tier from here
                    if !crate::memory_ceiling::unified_device_read()
                        && crate::memory_ceiling::ram().is_some_and(|ram| !ram.ceiling().written())
                    {
                        detail!(
                            "tenta ram_ceiling=0 card={ordinal} reason=one-memory-device-read (no host tier where the device's memory is the host's own; write --ram for one)"
                        );
                    }
                    crate::memory_ceiling::note_unified_device_read();
                } else if !ceiling.written() {
                    self.note_default_share(ordinal);
                }
                let overhead = self.process_overhead_on(ordinal);
                // **a unified device's percentage ceiling is a share of the host's memory at the server's start**
                // ([`crate::memory_ceiling::unified_base`]); the device's holding is still counted from its own
                // first reading, `free`
                let host_at_start = crate::memory_ceiling::ram()
                    .map(|ram| ram.figures().0)
                    .filter(|&available| available > 0);
                let started = match (unified, host_at_start) {
                    (true, Some(_)) => {
                        let base = crate::memory_ceiling::unified_base(free, total, host_at_start);
                        if base != free {
                            detail!(
                                "tenta memory_first_reading card={ordinal} first_reading={free} base={base} \
                                 source=host-available-at-start"
                            );
                        }
                        base
                    }
                    // no RAM ceiling was read (a command that is not `serve`): the device's figure, held to the
                    // host's now where the backend's device figure is not the host's own
                    (true, None) => crate::backend::unified_available(self.chosen, free),
                    (false, _) => free,
                };
                (started, overhead, unified, free)
            }
        };
        {
            let mut readings = self.first_readings.borrow_mut();
            match readings.iter_mut().find(|(card, ..)| *card == ordinal) {
                Some((_, _, _, latest, ..)) => *latest = free,
                None => {
                    readings.push((
                        ordinal,
                        started,
                        total,
                        free,
                        overhead,
                        unified,
                        device_started,
                    ));
                }
            }
        }
        let ceiling = self.ceiling_of_card(ceiling, ordinal);
        // a share of what the device had available before this server took anything (`--vram` alone: on a device whose
        // memory is the host's own the host tiers are --ram's and the two never sum past the memory)
        let bytes = crate::memory_ceiling::device_bytes(ceiling, (started, total), unified)
            .map_err(|refusal| io::Error::new(io::ErrorKind::InvalidInput, refusal))?;
        if unified
            && let Some(ram) = crate::memory_ceiling::ram()
            && let Some(host) = ram.bytes()
            && let Some(refusal) = crate::memory_ceiling::unified_pair_refused(
                (bytes, ceiling.written()),
                (host, ram.ceiling().written()),
                started,
            )
        {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, refusal));
        }
        // what the server holds: the device's own figure fallen since its first reading
        Ok(crate::memory_ceiling::free_under_holding(
            bytes,
            headroom,
            (device_started, free),
            overhead,
        ))
    }

    /// **What this process costs card `ordinal` past the bytes it allocates there** (owner decision
    /// of 2026-11-12, the 4090 session's field result: a CUDA context of about 1 GB, made at the
    /// first allocation, which no named part counted): the device probe's fall in free memory
    /// around the bytes it held, less those bytes ([`Self::device_probe_on`]), less what the
    /// backend's working-set answer already prices of it ([`crate::backend::priced_runtime_overhead`],
    /// the GB10's double count of 2026-11-13: the context charged as held and priced in the working
    /// set); zero where the probe is refused or the device counts every byte it hands out.
    fn process_overhead_on(&self, ordinal: u64) -> u64 {
        let probed = self
            .device_probe_on(ordinal)
            .map_or(0, |(idle, held, while_held)| {
                idle.device_free
                    .saturating_sub(while_held.device_free)
                    .saturating_sub(held)
            });
        crate::memory_ceiling::unpriced_overhead(
            probed,
            crate::backend::priced_runtime_overhead(self.chosen),
        )
    }

    /// **This process's resident memory, where the remainder of the RAM line is read from it**
    /// ([`crate::backend::other_is_the_processes`]: the backend's unified device, as measured): `None` on every
    /// other road and where the platform gives no figure.
    pub(crate) fn process_resident_for_other(&self) -> Option<u64> {
        (self.unified_card(self.loading_card())
            && crate::backend::other_is_the_processes(self.chosen))
        .then(crate::backend::process_resident_bytes)
        .flatten()
    }

    /// Whether this host's backend keeps its unified device inside the process's resident figure
    /// ([`crate::backend::device_is_inside_the_process_figure`]).
    pub(crate) const fn device_is_inside_the_process_figure(&self) -> bool {
        crate::backend::device_is_inside_the_process_figure(self.chosen)
    }

    /// **What of the device is inside the process's resident figure** ([`Self::process_resident_for_other`]), given
    /// what the unified devices hold (`device_held`): that and the host memory a device's price already charges
    /// where the backend's device is the process's own pages (the Apple GPU), nothing elsewhere (the GB10).
    pub(crate) fn bytes_inside_the_process_figure(&self, device_held: u64) -> u64 {
        if self.device_is_inside_the_process_figure() {
            // the device's own counter at this instant where it gives one: that is the figure inside the footprint,
            // where the host's is the holding since the device's first reading with the driver's overhead as its
            // floor (5,505,024 B at a plan where the counter read 458,752)
            crate::backend::device_allocated_now()
                .unwrap_or(device_held)
                .saturating_add(crate::backend::host_bytes_priced_on_device())
        } else {
            0
        }
    }

    /// **What this server holds on its unified devices since their first readings** (a GB10, an
    /// Apple GPU): their memory is the host's, so the host's own fall in available memory shows the
    /// same bytes, which the host split counts once ([`crate::memory_ceiling::host_held_beside`]).
    pub(crate) fn held_on_unified_devices(&self) -> u64 {
        self.cards_under_the_ceiling()
            .into_iter()
            .filter(|card| self.unified_card(*card))
            .filter_map(|card| self.ceiling_on(card))
            .map(|(.., held)| held)
            .fold(0, u64::saturating_add)
    }

    /// **Notes what one more seat costs of the working set card `ordinal`'s plan priced**
    /// ([`Self::seat_slope_on`]).
    pub(crate) fn note_seat_slope(&self, ordinal: u64, bytes: u64) {
        let mut slopes = self.seat_slopes.borrow_mut();
        match slopes.iter_mut().find(|(card, _)| *card == ordinal) {
            Some((_, held)) => *held = bytes,
            None => slopes.push((ordinal, bytes)),
        }
    }

    /// What one more seat costs of the working set card `ordinal`'s plan priced, zero unread.
    pub(crate) fn seat_slope_on(&self, ordinal: u64) -> u64 {
        self.seat_slopes
            .borrow()
            .iter()
            .find(|(card, _)| *card == ordinal)
            .map_or(0, |(_, bytes)| *bytes)
    }

    /// **Charges `bytes` of seat state card `ordinal` will cut at `acquire_seat`** (the Mac audit of
    /// 2026-11-12): what a loaded model's counted seats take beyond what the load held.
    pub(crate) fn charge_seat_state(&self, ordinal: u64, bytes: u64) {
        let mut states = self.seat_states.borrow_mut();
        match states.iter_mut().find(|(card, _)| *card == ordinal) {
            Some((_, held)) => *held = held.saturating_add(bytes),
            None => states.push((ordinal, bytes)),
        }
    }

    /// **Whether the backend on the card this host's loads begin on lists the compute-precision
    /// role `role`** (ABI 22 `get_precision_capabilities`): `false` for a backend without the plan
    /// group.
    pub(crate) fn lists_precision_role(&self, role: u32) -> io::Result<bool> {
        self.on_card(self.ordinal.get(), |device| {
            if !declares_precision_plan(&self.execution, device) {
                return Ok(false);
            }
            Ok(self
                .execution
                .precision_capabilities(device)
                .is_ok_and(|rows| rows.iter().any(|row| row.role == role)))
        })
    }

    /// The seat state charged on card `ordinal` ([`Self::charge_seat_state`]).
    pub(crate) fn seat_state_on(&self, ordinal: u64) -> u64 {
        self.seat_states
            .borrow()
            .iter()
            .find(|(card, _)| *card == ordinal)
            .map_or(0, |(_, bytes)| *bytes)
    }

    /// **Whether card `ordinal`'s memory is the host's own** (a unified-memory device: Apple's GPU,
    /// a GB10, the CPU), as its first reading under the ceiling found it.
    pub(crate) fn unified_card(&self, ordinal: u64) -> bool {
        self.first_readings
            .borrow()
            .iter()
            .any(|(card, .., unified, _)| *card == ordinal && *unified)
    }

    /// **The cards this server read under its ceiling** (`--vram`), each a device the post-load
    /// check holds to it.
    pub(crate) fn cards_under_the_ceiling(&self) -> Vec<u64> {
        self.first_readings
            .borrow()
            .iter()
            .map(|(card, ..)| *card)
            .collect()
    }

    /// **Whether the backend hands seats out on demand** (ABI 41 group 38 `SeatLifecycle`,
    /// ADR-0067), read on the card this host's loads begin on. Absent means every seat is
    /// provisioned at load and the count of requests in flight is derived from memory.
    pub(crate) fn declares_seat_lifecycle(&self) -> io::Result<bool> {
        self.declares_on_card(
            self.ordinal.get(),
            tenta_serving::plugin::CapabilityPredicate::SeatLifecycle,
        )
    }

    /// **Whether the backend takes one byte budget for everything a sequence holds** (ABI 50 predicate
    /// `one-budget-pool`), read on the card this host's loads begin on.
    /// **Each stage's working set of a span by layers, as the backend prices it** (ABI 56 `plan_stage_working_set`, AMD's
    /// decision of 2026-11-17): stage `i` on card `ordinals[i]` ending at `ends[i]`, under the load plan, before anything
    /// is loaded; `None` where the backend declares no `stage-working-set` (or no plan), so the host charges every card the
    /// model-wide working set as before. The model's manifest is asked beside the shape (ABI 57), and its resident
    /// metadata beside the manifest (ABI 58), both `artifact`'s.
    pub(crate) fn stage_working_sets(
        &self,
        ordinals: &[u64],
        shape: &tenta_serving::plugin::ModelShapeRepr,
        artifact: &PreparedModel,
        (seats, positions): (u64, u64),
        ends: &[u32],
    ) -> io::Result<Option<Vec<tenta_serving::plugin::WorkingSetRepr>>> {
        let Some(first) = ordinals.first().copied() else {
            return Ok(None);
        };
        if ordinals.len() != ends.len()
            || !self.declares_on_card(
                first,
                tenta_serving::plugin::CapabilityPredicate::StageWorkingSet,
            )?
        {
            return Ok(None);
        }
        let Some(plan) = crate::precision::load_plan() else {
            return Ok(None);
        };
        self.on_cards(ordinals, |devices| {
            let stages: Vec<(&DeviceFront, u32)> =
                devices.iter().zip(ends.iter().copied()).collect();
            self.execution
                .plan_stage_working_set(
                    &devices[0],
                    shape,
                    Some(artifact.manifest()),
                    artifact.metadata(),
                    (seats, positions),
                    plan,
                    &stages,
                )
                .map(Some)
                .map_err(|refusal| refused("pricing the span's stages", &refusal))
        })
    }

    /// **Whether the backend moves prefix images asynchronously** (ABI 54 predicate `prefix-transfer-async`, declared only
    /// beside `prefix-transfer`), read on the card this host's loads begin on: without it no move pool is reserved.
    pub(crate) fn declares_prefix_transfer_async(&self) -> io::Result<bool> {
        self.declares_on_card(
            self.ordinal.get(),
            tenta_serving::plugin::CapabilityPredicate::PrefixTransferAsync,
        )
    }

    /// **Whether the backend lays a windowed model's pool out by lanes, its sliding lanes rings** (ABI 73 predicate
    /// `prefix-at-own-end`, ADR-0069 amendment of 2026-12-05), read on the card this host's loads begin on.
    pub(crate) fn declares_prefix_at_own_end(&self) -> io::Result<bool> {
        self.declares_on_card(
            self.ordinal.get(),
            tenta_serving::plugin::CapabilityPredicate::PrefixAtOwnEnd,
        )
    }

    pub(crate) fn declares_one_budget_pool(&self) -> io::Result<bool> {
        self.declares_on_card(
            self.ordinal.get(),
            tenta_serving::plugin::CapabilityPredicate::OneBudgetPool,
        )
    }

    /// **Where this host's loads begin** (ABI 21 group 23): the first card a span names, in place
    /// of the one the environment selected.
    pub(crate) fn span_on(&self, ordinal: u64) {
        self.ordinal.set(ordinal);
    }

    /// **Where the vision tower loads** (TF-P02-136): the first card of a model over several, or its last
    /// ([`crate::backend::tower_on_the_last_card`]). Only that card's reports count the planned tower, and its row
    /// opens there.
    fn tower_on(&self, ordinal: u64) {
        self.tower_ordinal.set(Some(ordinal));
    }

    /// The card [`Self::tower_on`] named, if any.
    pub(crate) fn tower_card(&self) -> Option<u64> {
        self.tower_ordinal.get()
    }

    /// Whether a vision tower is planned and not yet loaded.
    pub(crate) fn plans_a_tower(&self) -> bool {
        self.tower_plan.get().is_some()
    }

    /// The card the vision tower loads on: the one [`Self::tower_on`] named, else the card loads
    /// begin on.
    fn tower_card_or_loading(&self) -> u64 {
        self.tower_ordinal
            .get()
            .unwrap_or_else(|| self.ordinal.get())
    }

    /// **The rows of a replica group and the cards they open on** (ADR-0061 prerequisite P1),
    /// `(row, card)`: read by [`Self::publish_sources`], so set before it.
    pub(crate) fn rows_on(&self, rows: &[(usize, u64)]) {
        self.row_ordinals.borrow_mut().extend_from_slice(rows);
    }

    /// **Counts `bytes` of host memory as held by a model planned on this host and not yet loaded**
    /// (ADR-0061 §6): every placement report read after this sees the host tier without them.
    pub(crate) fn hold_host(&self, bytes: u64) {
        self.held_host
            .set(self.held_host.get().saturating_add(bytes));
    }

    /// **Counts `bytes` of ordinary process memory as held by a model planned on this host and
    /// not yet loaded** (TF-P02-125): every placement report read after this sees the system's
    /// reading without them, and the reported host tier as it was ([`PlacementReports::hold_pageable`]).
    pub(crate) fn hold_host_pageable(&self, bytes: u64) {
        self.held_pageable
            .set(self.held_pageable.get().saturating_add(bytes));
    }

    /// **Takes the drafter planned for the model called `name` out of this host** (ADR-0061
    /// prerequisite P1): a replica group plans one drafter per replica, each on its own card, and
    /// keeps each until that replica's load; a plan taken out is no longer counted as held by any
    /// reading. A load takes its model's plan the same way.
    pub(crate) fn take_drafter_plan(&self, name: &str) -> Option<DrafterPlan> {
        let mut plans = self.drafter_plans.borrow_mut();
        let at = plans.iter().position(|(planned, _)| planned == name)?;
        Some(plans.remove(at).1)
    }

    /// The pool a card keeps beside the drafter planned for the model called `name` before that drafts, zero with none
    /// planned or stated ([`DrafterPlan::drafting_pool`]).
    pub(crate) fn planned_drafters_pool(&self, name: &str) -> u64 {
        let plans = self.drafter_plans.borrow();
        let mut plans = plans.iter().filter(|(planned, _)| planned == name);
        plans.next().map_or(0, |(_, plan)| plan.drafting_pool)
    }

    /// **Puts a drafter plan [`Self::take_drafter_plan`] took back** for the model called `name`,
    /// for the load that follows (replacing any plan the name holds).
    pub(crate) fn restore_drafter_plan(&self, name: &str, plan: Option<DrafterPlan>) {
        let mut plans = self.drafter_plans.borrow_mut();
        plans.retain(|(planned, _)| planned != name);
        if let Some(plan) = plan {
            plans.push((name.to_owned(), plan));
        }
    }

    /// **Prices the drafter planned for `name` at `window` positions** (a default start's window cut below the one its
    /// drafter was planned at, `widest_planned_window`): its device bytes, and each rank's share, move by what the backend
    /// prices the drafter at the two windows, and everything the plan added beside them stays, so every plan the cut asks
    /// holds the drafter its attach will build. The 31B beside its drafter on one 3090 (2026-12-11), priced at 262,144
    /// positions and attached at 2,560, held 147,922,944 B less than its `vram_parts` line priced. A DFlash drafter's
    /// buffers alone follow the window (its block table on the card, its rotary tables in page-locked host memory where the
    /// backend keeps them there); any other plan keeps its price.
    pub(crate) fn reprice_drafter_at(
        &self,
        name: &str,
        window: u64,
        target: &tenta_serving::plugin::ModelShapeRepr,
    ) {
        let mut plans = self.drafter_plans.borrow_mut();
        let Some((_, plan)) = plans.iter_mut().find(|(planned, _)| planned == name) else {
            return;
        };
        let (priced, seats) = plan.priced_at;
        if priced == window || plan.entry.kind != tenta_serving::dflash::DrafterKind::DFlash {
            return;
        }
        let Some(shape) = plan
            .directory
            .as_ref()
            .and_then(|directory| tenta_serving::dflash::pinned_shape(plan.entry, directory).ok())
        else {
            return;
        };
        let sizing = crate::backend::DrafterSizing::DFlash(
            &shape,
            crate::backend::DFlashProducts::of(plan.entry),
        );
        let seats = usize::try_from(seats).unwrap_or(usize::MAX);
        let unified = crate::backend::card_shares_host_memory(self.chosen, self.drafter_card());
        let at = |window| crate::backend::DrafterTarget {
            window,
            shape: target,
            unified,
        };
        let moved = |old: u64, new: u64, bytes: u64| bytes.saturating_sub(old).saturating_add(new);
        if plan.rank_bytes.is_empty() {
            let price = |window| {
                crate::backend::drafter_device_bytes(self.chosen, &sizing, seats, at(window))
                    .and_then(Result::ok)
            };
            let (Some(old), Some(new)) = (price(priced), price(window)) else {
                return;
            };
            plan.device_bytes = moved(old, new, plan.device_bytes);
        } else {
            let ranks = plan.rank_bytes.len();
            let shares = |window| {
                crate::backend::drafter_group_device_bytes(
                    self.chosen,
                    &sizing,
                    seats,
                    ranks,
                    at(window),
                )
                .filter(|shares| shares.len() == ranks)
            };
            let (Some(old), Some(new)) = (shares(priced), shares(window)) else {
                return;
            };
            for (share, (old, new)) in plan.rank_bytes.iter_mut().zip(old.into_iter().zip(new)) {
                *share = moved(old, new, *share);
            }
            plan.device_bytes = plan.rank_bytes.iter().sum();
        }
        plan.mapped_host_bytes =
            crate::backend::drafter_mapped_host_bytes(self.chosen, &sizing, window)
                .saturating_mul(plan.rank_bytes.len().max(1) as u64);
        plan.priced_at.0 = window;
        detail!(
            "tenta drafter_priced model={name} window={window} device_bytes={} mapped_host_bytes={} \
             priced_window={priced}",
            plan.device_bytes,
            plan.mapped_host_bytes
        );
    }

    /// **Why the in-process tensor group the drafter's target runs as attaches no drafter yet** (a group of `ranks`
    /// cards, or [`Self::draft_over`]'s, of a model of `target`; [`crate::backend::group_drafter_gap`]), `None` on one
    /// card, a span by layers, a member and a group that attaches one.
    fn group_drafter_gap(&self, target: &ModelShapeRepr, ranks: u64) -> Option<String> {
        if ranks.max(self.drafter_ranks.get()) < 2 {
            return None;
        }
        crate::backend::group_drafter_gap(self.chosen, target)
    }

    /// Whether a drafter is planned for the model called `name`.
    pub(crate) fn plans_a_drafter_for(&self, name: &str) -> bool {
        self.drafter_plans
            .borrow()
            .iter()
            .any(|(planned, _)| planned == name)
    }

    /// **The device bytes the other models of a server of several hold on the card** beside the
    /// model whose drafter [`Self::plan_pinned_drafter`] plans next (zero after it, and on every
    /// other server): its room leaves them ([`Self::drafter_beside`]).
    pub(crate) fn plan_beside(&self, bytes: u64) {
        self.drafter_beside.set(bytes);
    }

    /// **Where the drafter loads** (multi-GPU slice E2): the last card of a span, which runs the
    /// head the drafter proposes through. Only that card's reports count the drafter as held.
    pub(crate) fn draft_on(&self, ordinal: u64) {
        self.drafter_ordinal.set(Some(ordinal));
    }

    /// **The tensor group the drafter's target runs as** (TF-P02-026): the `cards` share its head, in rank order.
    pub(crate) fn draft_over(&self, cards: &[u64]) {
        self.drafter_ranks.set((cards.len() as u64).max(1));
        *self.drafter_cards.borrow_mut() = cards.to_vec();
    }

    /// **What the operator wrote of `--drafter-split`** for the tensor group's drafter (TF-P02-104 S4).
    pub(crate) fn split_drafter(&self, split: Option<bool>) {
        self.drafter_split.set(split);
    }

    /// **The device bytes the planned drafters' attaches will build on their cards** (TF-P02-026),
    /// zero with none planned: counted as held by every report of those cards, so a fitted pool
    /// leaves them.
    pub(crate) fn planned_drafter_attach_bytes(&self) -> u64 {
        self.drafter_plans
            .borrow()
            .iter()
            .fold(0, |sum, (_, plan)| sum.saturating_add(plan.attach_bytes))
    }

    /// **The device bytes the planned drafters hold on card `ordinal`** (each one's weights, rings
    /// and the attach's copy of the head where they are on that card), summed over every served
    /// model's plan, zero with none planned: the part the start line names `drafter=` under the
    /// ceiling.
    /// **What model `name`'s planned drafter holds on card `ordinal`**, zero with none (its share of
    /// [`Self::planned_drafter_on`]).
    pub(crate) fn planned_drafter_of(&self, name: &str, ordinal: u64) -> u64 {
        let cards = self.drafter_cards.borrow();
        self.drafter_plans
            .borrow()
            .iter()
            .filter(|(model, _)| model == name)
            .fold(0, |sum, (_, plan)| {
                sum.saturating_add(plan.held_on(ordinal, &cards, self.drafter_ordinal.get()))
            })
    }

    /// **Drops the prefetched drafter conversions no drafter plan of this host names** ([`drop_drafter_prefetches_unnamed_by`]),
    /// once the drafters are planned and before a pool is cut.
    pub(crate) fn drop_unplanned_drafter_prefetches(&self) {
        drop_drafter_prefetches_unnamed_by(&self.drafter_plans.borrow());
    }

    pub(crate) fn planned_drafter_on(&self, ordinal: u64) -> u64 {
        let cards = self.drafter_cards.borrow();
        self.drafter_plans
            .borrow()
            .iter()
            .fold(0, |sum, (_, plan)| {
                sum.saturating_add(plan.held_on(ordinal, &cards, self.drafter_ordinal.get()))
            })
    }

    /// **What a snapshot page carries of model `name`'s planned drafter's context** ([`DrafterPlan::snapshot_section`]),
    /// zero with none planned.
    /// **One drafting seat's ring a planned drafter of model `name` takes of the one budget** (`DrafterPlan::seat_ring`),
    /// zero with none planned or a ring that is no record of the budget.
    pub(crate) fn planned_drafter_seat_ring(&self, name: &str) -> u64 {
        self.drafter_plans
            .borrow()
            .iter()
            .filter(|(planned, _)| planned == name)
            .fold(0, |sum, (_, plan)| sum.saturating_add(plan.seat_ring))
    }

    pub(crate) fn planned_drafter_snapshot_section(&self, name: &str) -> u64 {
        self.drafter_plans
            .borrow()
            .iter()
            .filter(|(planned, _)| planned == name)
            .fold(0, |sum, (_, plan)| {
                sum.saturating_add(plan.snapshot_section)
            })
    }

    /// **The host bytes the planned drafters hold** (their tables, the embedding where it is kept
    /// in host memory), summed over every served model's plan, zero with none planned: the part the
    /// RAM line names `drafter=`.
    pub(crate) fn planned_drafter_host(&self) -> u64 {
        self.drafter_plans
            .borrow()
            .iter()
            .fold(0, |sum, (_, plan)| {
                sum.saturating_add(plan.host_bytes)
                    .saturating_add(plan.mapped_host_bytes)
            })
    }

    /// **The page-locked host bytes of the planned drafters' tables the card reads in place**, part of
    /// [`Self::planned_drafter_host`].
    fn planned_drafter_mapped_host(&self) -> u64 {
        self.drafter_plans
            .borrow()
            .iter()
            .fold(0, |sum, (_, plan)| {
                sum.saturating_add(plan.mapped_host_bytes)
            })
    }

    /// **The device bytes a planned vision tower holds on card `ordinal` at `seats` seats**, zero
    /// with none planned or on another card. The decoded pictures the process keeps are among them where the device is the
    /// host's own memory ([`crate::backend::TowerSizing::pictures`]).
    pub(crate) fn planned_tower_on(&self, ordinal: u64, seats: u64) -> u64 {
        self.tower_plan.get().map_or(0, |tower| {
            let device = tower_held_on(tower, self.tower_card_or_loading(), ordinal, seats).0;
            if self.unified_card(ordinal) {
                device.saturating_add(self.planned_pictures_on(ordinal))
            } else {
                device
            }
        })
    }

    /// **The most bytes of decoded pictures the process keeps for a planned tower** on card `ordinal`, zero on another.
    fn planned_pictures_on(&self, ordinal: u64) -> u64 {
        let here = self.tower_card_or_loading() == ordinal;
        let tower = self.tower_plan.get().filter(|_| here);
        tower.map_or(0, |tower| tower.pictures)
    }

    /// **Which catalogue entry drafts** (TF-P02-095): the one `id` names, or with `None` the
    /// command's `preferred` entry when it drafts for the model, else the first that names it.
    /// `per_file`: the id drafts only for the served files it names, every other model taking its
    /// own entry (a server of several models, AMD's order of 2026-11-17).
    pub(crate) fn choose_drafter(
        &self,
        id: Option<&'static str>,
        preferred: Option<&'static [&'static str]>,
        per_file: bool,
    ) {
        self.drafter_choice.set(id);
        self.drafter_preference.set(preferred);
        self.drafter_choice_per_file.set(per_file);
    }

    /// **The entry the operator named, for the served file `target` describes**: `--drafter-id`,
    /// except on a server of several models where it names no drafter for this file, which then
    /// takes its own catalogue entry ([`Self::drafter_choice_per_file`]).
    fn drafter_choice_for(
        &self,
        target: Option<&tenta_serving::dflash::DraftTarget>,
    ) -> Option<&'static str> {
        let id = self.drafter_choice.get()?;
        let names_the_file =
            !drafter_candidates(target, Some(id), self.drafter_preference.get()).is_empty();
        (names_the_file || !self.drafter_choice_per_file.get()).then_some(id)
    }

    /// **The drafters that yield their room** (TF-P02-132): for each model called `name`, beside
    /// its drafter the card serves `with` slots and without it `without`, fewer than half, so the
    /// count was derived without it and [`Self::plan_pinned_drafter`] plans none; a `with` of
    /// zero is a pool the card refuses beside the drafter (TF-P02-132b). The yields of the last
    /// slot derivation replace any before.
    pub(crate) fn set_drafter_yields(&self, yields: Vec<DrafterYield>) {
        *self.drafter_yielded.borrow_mut() = yields;
    }

    /// **What every rank of a tensor-parallel group holds, for each group size in `degrees`**
    /// (ABI 23 group 25 `get_tensor_placement`), asked of the device `ordinal` names before anything
    /// is loaded: the model's shape and manifest beside its resident metadata (ABI 83, `None` where the
    /// production holds none), the cache pair this run declared, its seats and
    /// positions, and the working set's pass — the process's load plan where the backend offers
    /// one (ABI 22), the composition's pass otherwise. The device and the backend are given back
    /// before it answers. Each size is answered or refused on its own (a size the model's units
    /// cannot give every rank a share of is the backend's refusal by name); `None` for a backend
    /// that runs no tensor group, which offers no such word.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tensor_placements_on(
        &self,
        ordinal: u64,
        shape: &tenta_serving::plugin::ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: ContentHashRepr,
        metadata: Option<(&[u8], ContentHashRepr)>,
        encodings: (u32, u32),
        (seats, positions): (u64, u64),
        degrees: &[usize],
    ) -> io::Result<Option<Vec<io::Result<Vec<tenta_serving::plugin::TensorPlacementRepr>>>>> {
        let backend = self
            .execution
            .create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: 1,
                security: SECURITY,
            })
            .map_err(|refusal| refused("creating the backend", &refusal))?;
        let answered = self
            .execution
            .open_device(&backend, ordinal, SECURITY)
            .map_err(|refusal| refused("opening the device", &refusal))
            .and_then(|device| {
                let read = (|| {
                    if !declares_tensor_span(&self.execution, &device) {
                        return Ok(None);
                    }
                    let planned = crate::precision::load_plan()
                        .filter(|_| declares_precision_plan(&self.execution, &device));
                    let chunk = if planned.is_some() {
                        0
                    } else {
                        crate::serve::chunk_tokens_per_prefill_chunk()
                    };
                    let plan = planned.unwrap_or_default();
                    let answers = degrees
                        .iter()
                        .copied()
                        .map(|ranks| {
                            let query = tenta_serving::plugin::TensorPlacementQueryRepr::new(
                                u32::try_from(ranks)
                                    .map_err(|_| io::Error::other("a group past u32"))?,
                                encodings,
                                seats,
                                positions,
                                chunk,
                            );
                            self.execution
                                .tensor_placement(
                                    &device,
                                    shape,
                                    manifest,
                                    manifest_hash,
                                    metadata,
                                    &query,
                                    plan,
                                )
                                .map_err(|refusal| {
                                    refused(
                                        &format!(
                                            "asking what each card of a tensor group of {ranks} \
                                             holds"
                                        ),
                                        &refusal,
                                    )
                                })
                        })
                        .collect::<Vec<_>>();
                    Ok(Some(answers))
                })();
                let closed = self
                    .execution
                    .close_device(&device)
                    .map_err(|refusal| refused("closing the device", &refusal));
                read.and_then(|answers| closed.map(|()| answers))
            });
        let destroyed = self
            .execution
            .destroy(&backend)
            .map_err(|refusal| refused("destroying the backend", &refusal));
        answered.and_then(|answers| destroyed.map(|()| answers))
    }

    /// [`Self::placement_reports`] of the device `ordinal` names: one stage's card of a span.
    pub(crate) fn placement_reports_on(
        &self,
        ordinal: u64,
        models: &[PlacementQuestion<'_>],
        encodings: (u32, u32),
    ) -> io::Result<PlacementReports> {
        let backend = self
            .execution
            .create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: 1,
                security: SECURITY,
            })
            .map_err(|refusal| refused("creating the backend", &refusal))?;
        let answered = self
            .execution
            .open_device(&backend, ordinal, SECURITY)
            .map_err(|refusal| refused("opening the device", &refusal))
            .and_then(|device| {
                let read = self.read_placement(&device, models, encodings);
                // The device goes back whatever the reading answered, and a refusal to give it
                // back is the answer only when the reading itself succeeded.
                let closed = self
                    .execution
                    .close_device(&device)
                    .map_err(|refusal| refused("closing the device", &refusal));
                read.and_then(|reports| closed.map(|()| reports))
            });
        let destroyed = self
            .execution
            .destroy(&backend)
            .map_err(|refusal| refused("destroying the backend", &refusal));
        let mut reports = answered.and_then(|reports| destroyed.map(|()| reports))?;
        // **The device's free memory, held under the server's ceiling** (`--vram`, owner decision
        // of 2026-11-12): every split, budget, floor and count read off this report places the
        // weights, the working sets, the drafter and the tower under the ceiling, and the pool is
        // what it leaves. Before the planned holdings below, which the ceiling counts as well.
        reports.capabilities.device_free = self.free_under_ceiling(
            ordinal,
            (
                reports.capabilities.device_free,
                reports.capabilities.device_total,
                reports.capabilities.driver_headroom,
            ),
            reports.capabilities.tier_count == PlacementCapabilitiesRepr::ONE_TIER,
        )?;
        // **And the host tier it reports, under the server's RAM ceiling** (`--ram`, owner decision
        // of 2026-11-12): what host memory leaves the server now, read off the system.
        // (a host tier, so never on one memory, where the host's memory is the device's: the review of 3a1874c4e)
        if let Some(ram) = crate::memory_ceiling::ram()
            && !crate::memory_ceiling::unified_device_read()
            && let Some(now) = crate::backend::cpu_system_memory().available()
        {
            reports.capabilities.host_free = reports.capabilities.host_free.min(ram.room(now));
        }
        // **Every planned drafter is counted as held** (TF-P02-021; every served model's, AMD's
        // order of 2026-11-17): every split, budget and floor read off this report sees the card
        // without the bytes the drafters planned on it will take.
        reports.capabilities.device_free = reports
            .capabilities
            .device_free
            .saturating_sub(self.planned_drafter_on(ordinal));
        // **And their host tables are counted as held on the host** (TF-P02-095), whichever card a
        // drafter loads on: the host tier is one memory for every card. A backend that keeps them in
        // this process's heap has them held against the system's reading alone.
        let mapped_tables = self.planned_drafter_mapped_host();
        let host_tables = self.planned_drafter_host().saturating_sub(mapped_tables);
        if crate::backend::drafter_host_is_pageable(self.chosen) {
            reports.hold_pageable(host_tables);
        } else {
            reports.hold_on_host(host_tables);
        }
        reports.hold_on_host(mapped_tables);
        // **And a planned vision tower, at the seats this reading asks for** (TF-P02-136): the
        // tower has a seat for every slot, so each count probed leaves it that count's regions.
        // Only the tower's own card counts it (rank zero's beside a tensor group).
        if let Some(tower) = self.tower_plan.get() {
            let seats = models.iter().map(|question| question.2).max().unwrap_or(1);
            let (_, host) = tower_held_on(tower, self.tower_card_or_loading(), ordinal, seats);
            reports.capabilities.device_free = reports
                .capabilities
                .device_free
                .saturating_sub(self.planned_tower_on(ordinal, seats));
            reports.hold_on_host(host);
            if !self.unified_card(ordinal) {
                reports.hold_pageable(self.planned_pictures_on(ordinal));
            }
        }
        // **And what the replicas planned before this one will hold** (ADR-0061 §6).
        reports.hold_on_host(self.held_host.get());
        reports.hold_pageable(self.held_pageable.get());
        Ok(reports)
    }

    /// **The device's placement report, read around allocations this host holds on it** (TF-P02-068
    /// phase C, slice S6): the report with nothing held, the bytes held — at least a mebibyte in
    /// the device's own allocation granules, through the memory group — and the report read while
    /// they were held. Loads nothing and executes nothing; the device and the backend are given
    /// back before it answers, and the allocation before the device.
    ///
    /// What the two reports and the held bytes mean is `tenta_serving::placement::
    /// device_probe_of_reports`'s to say; this only reads them through the ABI.
    pub(crate) fn device_probe(
        &self,
    ) -> io::Result<(PlacementCapabilitiesRepr, u64, PlacementCapabilitiesRepr)> {
        self.device_probe_on(self.ordinal.get())
    }

    /// [`Self::device_probe`] of card `ordinal`.
    pub(crate) fn device_probe_on(
        &self,
        ordinal: u64,
    ) -> io::Result<(PlacementCapabilitiesRepr, u64, PlacementCapabilitiesRepr)> {
        let backend = self
            .execution
            .create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: 1,
                security: SECURITY,
            })
            .map_err(|refusal| refused("creating the backend", &refusal))?;
        let answered = self
            .execution
            .open_device(&backend, ordinal, SECURITY)
            .map_err(|refusal| refused("opening the device", &refusal))
            .and_then(|device| {
                let read = self.probe_device(&device);
                let closed = self
                    .execution
                    .close_device(&device)
                    .map_err(|refusal| refused("closing the device", &refusal));
                read.and_then(|reports| closed.map(|()| reports))
            });
        let destroyed = self
            .execution
            .destroy(&backend)
            .map_err(|refusal| refused("destroying the backend", &refusal));
        answered.and_then(|reports| destroyed.map(|()| reports))
    }

    /// The report; at least a mebibyte held in whole granules of the device's own report, as check
    /// 24 holds it; the report again; everything given back.
    fn probe_device(
        &self,
        device: &DeviceFront,
    ) -> io::Result<(PlacementCapabilitiesRepr, u64, PlacementCapabilitiesRepr)> {
        let idle = self
            .execution
            .placement_capabilities(device)
            .map_err(|refusal| refused("reading the device's placement figures", &refusal))?;
        // At least [`PROBE_BYTES`], in whole granules: one allocation where the backend serves one
        // that large, as check 24 holds it, and otherwise allocations halved — each still a whole
        // number of granules — until it serves one (the CPU backend serves at most 64 KiB).
        let granule = idle.allocation_granule.max(1);
        let target = PROBE_BYTES.div_ceil(granule).saturating_mul(granule);
        let mut size = target;
        let mut held = Vec::new();
        let mut holding = Ok(());
        loop {
            match self.execution.alloc(device, size) {
                Ok(allocation) => {
                    held.push(allocation);
                    break;
                }
                Err(_) if size > granule => {
                    size = (size / 2).div_ceil(granule).saturating_mul(granule);
                }
                Err(refusal) => {
                    holding = Err(refused("holding memory on the device", &refusal));
                    break;
                }
            }
        }
        let count = target.div_ceil(size);
        while holding.is_ok() && (held.len() as u64) < count {
            match self.execution.alloc(device, size) {
                Ok(allocation) => held.push(allocation),
                Err(refusal) => holding = Err(refused("holding memory on the device", &refusal)),
            }
        }
        let while_held = holding.and_then(|()| {
            self.execution
                .placement_capabilities(device)
                .map_err(|refusal| {
                    refused(
                        "reading the device's placement figures while holding granules",
                        &refusal,
                    )
                })
        });
        let mut freed = Ok(());
        for allocation in &held {
            if let Err(refusal) = self.execution.free(allocation) {
                freed = Err(refused("giving a granule back", &refusal));
            }
        }
        let while_held = while_held?;
        freed?;
        Ok((idle, count.saturating_mul(size), while_held))
    }

    /// **A refused placement word, said with its cause** ([`placement_refusal_cause`]): for an
    /// `INVALID` answer, the shape is asked alone in fp16/fp16 to tell a shape the backend runs no
    /// engine for from a pair or a working set it does not cut for a shape it runs.
    fn placement_refusal(
        &self,
        device: &DeviceFront,
        doing: &str,
        shape: &ModelShapeRepr,
        asked: PlacementAsked,
        refusal: &tenta_serving::plugin::PluginRefusal,
    ) -> io::Error {
        use tenta_serving::plugin::KvBlockBytesRepr as Kv;
        // **the plugin's own sentence** (group 39), read before the shape is asked alone below, whose word writes the next
        // record; only for a refusal the plugin answered (one the host's adapter made left an earlier word's record)
        let reason = matches!(
            refusal,
            tenta_serving::plugin::PluginRefusal::PluginRefused { .. }
        )
        .then(|| recorded_reason(&self.execution, device))
        .flatten();
        let invalid = matches!(
            refusal,
            tenta_serving::plugin::PluginRefusal::PluginRefused {
                status: tenta_serving::plugin::Status::INVALID,
                ..
            }
        );
        let shape_alone = invalid.then(|| {
            self.execution
                .kv_block_bytes(device, shape, Kv::ENCODING_FP16, Kv::ENCODING_FP16)
                .map(|_| ())
        });
        placement_refusal_cause(
            self.chosen.as_str(),
            doing,
            shape,
            asked,
            refusal,
            shape_alone.as_ref(),
            reason.as_deref(),
        )
    }

    /// The three words, on a device this host opened.
    fn read_placement(
        &self,
        device: &DeviceFront,
        models: &[PlacementQuestion<'_>],
        (key_encoding, value_encoding): (u32, u32),
    ) -> io::Result<PlacementReports> {
        let capabilities = self
            .execution
            .placement_capabilities(device)
            .map_err(|refusal| refused("reading the card's placement figures", &refusal))?;
        // **ABI 19** (ADR-0039 amendment of 2026-10-06): the pass the working set is sized for is
        // the backend's own, and the cache pair this run declared must be one the backend's row
        // names — refused here, before anything is loaded, naming the pair.
        let chunk_tokens = capabilities.prefill_chunk_positions;
        // **And the pass the serving composition cuts.** Three places of this binary read the
        // AMD engine's compiled chunk rather than this report: the serving configuration's
        // `prefill-chunk-tokens` and its verifier bound (`serve::configuration`), the
        // instrument's prompt cut (`prefill_whole`) and the start-up `--positions` check, which
        // runs before any backend is open (`backend::chunk_shape`). A backend whose pass is that
        // chunk or longer runs every pass the composition cuts — AMD's equals it, Metal's is twice
        // it (TF-P02-077 slice S1) — and a shorter one is refused here, before the load, rather
        // than handed passes it did not report (TF-P02-077 review round 3). Threading the
        // backend's own pass into the composition, so Metal prefills in passes of 512, is a later
        // step.
        admit_backend_pass(chunk_tokens)?;
        let row = self
            .execution
            .cache_encodings(device)
            .map_err(|refusal| refused("reading the backend's cache encodings", &refusal))?;
        row.admit_beside(&capabilities)
            .map_err(|refusal| refused("admitting the backend's cache encodings", &refusal))?;
        if !row.names(key_encoding, value_encoding) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "the backend computes no key cache encoded {key_encoding} beside values encoded \
                     {value_encoding} (its row is {:#b} over the ABI's tags: 1 fp16, 2 int4, \
                     3 fp8-e4m3); declare a pair it names",
                    row.pairs
                ),
            ));
        }
        let mut answers = Vec::with_capacity(models.len());
        let mut windows = Vec::with_capacity(models.len());
        let mut host_resident = 0_u64;
        // **each model is read under its own precision** (AMD's decision of 2026-11-17): its pass, its plan and its cache
        // pair, the selection put back after
        let selection = crate::precision::selection();
        // put back on every exit, a refused word's `?` among them
        let _held = crate::precision::hold_selection();
        let several = models.len() > 1;
        for (name, shape, seats, positions, manifest, manifest_hash, metadata) in models {
            // **a model asked about alone is read under its own precision too** (the review of 3a65cc895: one
            // question was answered under whatever model was selected and the pair it was handed, so a model whose
            // cache was written by name, or whose declared default differs, was sized at another model's block cost)
            // **its precision alone**: the host-embedding decision is re-selected only where several models are
            // asked about (the review of 909973b86: `server_seats` sets the embedding in host and reads one model's
            // report as its probe; re-selecting there put the decision back to what was recorded, none yet, so the
            // probe read the same room twice and the drafter never got the room the host embedding would give it)
            let own = several || crate::precision::names_a_model(name);
            if own {
                crate::precision::select(name);
            }
            if several {
                // and its own host-embedding decision (AMD's per-model rule of 2026-11-17)
                crate::select_host_embedding(self.chosen, name);
            }
            // The pass the composition cuts, which the report admits: the working set is sized for it.
            let chunk_tokens = crate::serve::chunk_tokens_per_prefill_chunk();
            let (key_encoding, value_encoding) = if own {
                match crate::backend::declared_cache_encodings(self.chosen) {
                    Ok(pair) => pair,
                    Err(error) => {
                        crate::precision::restore_selection(selection);
                        return Err(error);
                    }
                }
            } else {
                (key_encoding, value_encoding)
            };
            if own && !row.names(key_encoding, value_encoding) {
                crate::precision::restore_selection(selection);
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "model `{name}`: the backend computes no key cache encoded {key_encoding} beside values \
                         encoded {value_encoding}; declare a pair it names"
                    ),
                ));
            }
            let blocks = self
                .execution
                .kv_block_bytes(device, shape, key_encoding, value_encoding)
                .map_err(|refusal| {
                    self.placement_refusal(
                        device,
                        &format!("sizing a pool block of model `{name}`"),
                        shape,
                        PlacementAsked::Pair(key_encoding, value_encoding),
                        &refusal,
                    )
                })?;
            // **Under the plan where the backend offers one** (ABI 22): the working set its loads
            // will cut — the plan's pass, and the buffers a lossy role adds — asked beside the model's manifest (ABI 57)
            // and its resident metadata (ABI 58), so the backend can price what the shape does not carry (an encoder's
            // geometry) and the weights as it uploads them.
            let planned = crate::precision::load_plan()
                .filter(|_| declares_precision_plan(&self.execution, device));
            let working = match planned {
                Some(plan) => self.execution.plan_working_set(
                    device,
                    shape,
                    Some((&manifest[..], *manifest_hash)),
                    *metadata,
                    *seats,
                    *positions,
                    plan,
                ),
                None => self
                    .execution
                    .working_set(device, shape, *seats, *positions, chunk_tokens),
            }
            .map_err(|refusal| {
                self.placement_refusal(
                    device,
                    &format!("sizing the working set of model `{name}`"),
                    shape,
                    PlacementAsked::WorkingSet {
                        seats: *seats,
                        positions: *positions,
                        chunk: chunk_tokens,
                    },
                    &refusal,
                )
            })?;
            // **The weights the backend keeps in host memory** (ABI 33): counted as far as the manifest's BF16
            // embedding holds them, off the card's weights (the planner reads the report) and on this host as
            // ordinary process memory.
            let mut working = working;
            let counted = tenta_serving::placement::host_resident_of_report(&working, manifest)?;
            working.host_resident_weight_bytes = counted;
            host_resident = host_resident.saturating_add(counted);
            answers.push((blocks, working));
            // **Group 19 where it answers** (ADR-0040): a backend without weight streaming, or one
            // that refuses to stream this shape, has no disk tier for the model — which only
            // matters for a model card and host memory cannot hold, and that one is then refused
            // by the division with every figure. A server that fits never needs the word. Only a
            // refusal of the question (`INVALID`, `UNSUPPORTED`) or an absent group means that;
            // any other failure (a busy, draining or lost device, a panic, a transport fault) stops
            // the start with what it was.
            windows.push(
                match self.execution.streaming_window(
                    device,
                    shape,
                    manifest,
                    *manifest_hash,
                    STREAMING_SLOTS,
                ) {
                    Ok(window) => Some(window),
                    Err(refusal) if no_disk_tier(&refusal) => {
                        // **the backend's own reason, kept for the refusal that would follow** (the review of
                        // 4b2c4eba2: the Apple hybrid engine refuses by name, and the host's refusal said a
                        // generic sentence): read at once, the device's last record being this word's
                        let reason = declares_refusal_reason(&self.execution, device)
                            .then(|| self.execution.refusal_reason(device).ok())
                            .flatten()
                            .and_then(|record| record.text().map(quoted_detail));
                        note_no_streaming_window(name, reason);
                        None
                    }
                    Err(refusal) => {
                        return Err(refused(
                            &format!("sizing the streaming window of model `{name}`"),
                            &refusal,
                        ));
                    }
                },
            );
        }
        crate::precision::restore_selection(selection);
        Ok(PlacementReports {
            capabilities,
            models: answers,
            windows,
            host_held: host_resident,
            on_demand_seats: self.execution.capabilities(device).is_ok_and(|blob| {
                blob.predicates
                    & (1 << tenta_serving::plugin::CapabilityPredicate::SeatLifecycle.bit())
                    != 0
            }),
        })
    }

    /// **Registers `backend` and names the device it is asked to open** — the card the environment
    /// selected, the system default Metal device, or the machine the CPU backend runs on. Every
    /// command that loads a model comes in here with its own `--backend` (`amd` unless it names
    /// `apple-gpu`, TF-P02-077 slice S1); the device
    /// probe may name either (TF-P02-068 phase C, slice S6).
    pub(crate) fn opened_on(
        original: &mut OriginalPluginHostOpening,
        backend: crate::backend::Backend,
    ) -> io::Result<Self> {
        if original.entered {
            return Err(io::Error::other(
                "the original backend opening was already entered",
            ));
        }
        original.entered = true;
        original.registry = Some(tenta_serving::plugin::AdapterRegistry::new());
        original.original = Some(Rc::new(
            tenta_serving::plugin::HostedBackendConstruction::prepare(),
        ));
        let retention = EventRetentionPolicy::new(
            NonZeroUsize::new(EVENT_RECORDS).ok_or_else(|| io::Error::other("no event records"))?,
        );
        let registry = original
            .registry
            .as_mut()
            .ok_or_else(|| io::Error::other("the original registry is absent"))?;
        let owner = original
            .original
            .as_mut()
            .and_then(Rc::get_mut)
            .ok_or_else(|| io::Error::other("the original host frame is not uniquely held"))?;
        crate::backend::hosted_backend(backend, registry, retention, owner);
        original.returned = true;
        if let Some(cause) = owner.cause() {
            return Err(refused("registering the backend", cause));
        }
        if owner.replayed() {
            return Err(io::Error::other("the original host frame refused reentry"));
        }
        match crate::backend::device_ordinal(backend) {
            Ok(ordinal) => original.ordinal = Some(ordinal),
            Err(cause) => original.ordinal_cause = Some(cause),
        }
        if let Some(cause) = original.ordinal_cause.as_ref() {
            return Err(io::Error::other(cause.clone()));
        }
        let ordinal = original
            .ordinal
            .ok_or_else(|| io::Error::other("the original device ordinal is absent"))?;
        // **The groups a model road steps a model through, as the registration admitted them**
        // (TF-P02-077 slice S1): a backend that loads models but runs no seats is refused by name
        // before any load, rather than after a whole upload at the first seat word.
        let serving_groups = [
            tenta_serving::plugin::FunctionGroup::ModelArtifactLoad,
            tenta_serving::plugin::FunctionGroup::ModelExecutionState,
            tenta_serving::plugin::FunctionGroup::ServingSupport,
        ];
        let missing_serving_group = owner.plugin().and_then(|plugin| {
            serving_groups
                .into_iter()
                .find(|group| !plugin.admits(*group))
        });
        let registered = owner
            .take_host()
            .ok_or_else(|| io::Error::other("the original registered host is incomplete"))?;
        let (execution, port) = registered.split();
        // **the call that fences the session is said where it happens** (the 3090's start of 2026-11-24: an effective
        // plan the host's admission refused fenced the session and the only line printed was a later word's "the
        // backend lifecycle is poisoned"); every later refusal of a fenced session names no cause
        execution.on_first_fence(Box::new(|function, refusal| {
            use std::io::Write as _;
            let why = refusal.map_or_else(
                || "the adapter fenced itself behind its answer".to_owned(),
                ToString::to_string,
            );
            // a line the process may no longer be able to write is not a reason to stop
            let _ = writeln!(
                io::stderr(),
                "tenta plugin_session fenced function={} refusal={why:?}",
                function.name()
            );
        }));
        let registration = Rc::clone(
            original
                .original
                .as_ref()
                .ok_or_else(|| io::Error::other("the original host owner is absent"))?,
        );
        Ok(Self {
            execution,
            port: Rc::new(port),
            ordinal: std::cell::Cell::new(ordinal),
            chosen: backend,
            missing_serving_group,
            registration,
            startup: std::cell::RefCell::new(original.startup.take()),
            sources: std::cell::RefCell::new(None),
            refused_sources: std::cell::RefCell::new(None),
            refused_parent: std::cell::RefCell::new(None),
            drafter_plans: std::cell::RefCell::new(Vec::new()),
            drafter_beside: std::cell::Cell::new(0),
            drafter_ordinal: std::cell::Cell::new(None),
            drafter_ranks: std::cell::Cell::new(1),
            drafter_cards: std::cell::RefCell::new(Vec::new()),
            drafter_split: std::cell::Cell::new(None),
            drafter_choice: std::cell::Cell::new(None),
            drafter_choice_per_file: std::cell::Cell::new(false),
            drafter_preference: std::cell::Cell::new(None),
            drafter_yielded: std::cell::RefCell::new(Vec::new()),
            row_ordinals: std::cell::RefCell::new(Vec::new()),
            held_host: std::cell::Cell::new(0),
            held_pageable: std::cell::Cell::new(0),
            tower_plan: std::cell::Cell::new(None),
            tower_ordinal: std::cell::Cell::new(None),
            memory_ceiling: std::cell::Cell::new(None),
            first_readings: std::cell::RefCell::new(Vec::new()),
            default_shares: std::cell::RefCell::new(Vec::new()),
            seat_states: std::cell::RefCell::new(Vec::new()),
            seat_slopes: std::cell::RefCell::new(Vec::new()),
        })
    }

    /// **Refuses a model road on a backend that does not run the groups it steps through**, by
    /// name and before any load (TF-P02-077 slice S1): model loading (13), seats (15) and serving
    /// support (16). The probe takes none of them and never asks.
    pub(crate) fn admit_model_roads(&self) -> io::Result<()> {
        match self.missing_serving_group {
            None => Ok(()),
            Some(group) => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "the `{}` backend declares no {} group, which `run` and `serve` step a model \
                     through: it is refused before any load",
                    self.chosen.as_str(),
                    group.name()
                ),
            )),
        }
    }

    /// **Publishes the command's source parent over every declared model, before any load**
    /// (ADR-0035): one row and one opened, installed device per model. Called once, by a command
    /// that seals models, before its first [`Self::seal`].
    pub(crate) fn publish_sources(&self, sources: &OriginalCommandSources) -> io::Result<()> {
        if self.sources.borrow().is_some()
            || self.refused_sources.borrow().is_some()
            || self.refused_parent.borrow().is_some()
        {
            return Err(io::Error::other(
                "the original source parent was already published",
            ));
        }
        let startup = self
            .startup
            .borrow_mut()
            .take()
            .ok_or_else(|| io::Error::other("the original startup construction is absent"))?;
        // The drafter rows open on the drafter's card where one is named (multi-GPU slice E2); a
        // replica group's rows open on their replicas' cards (ADR-0061 prerequisite P1). A vision
        // tower's row, after the drafters', opens where the model loads, or beside a tensor group
        // on rank zero's card (TF-P02-136).
        let mut elsewhere: Vec<(usize, u64)> =
            self.drafter_ordinal.get().map_or_else(Vec::new, |ordinal| {
                sources.drafter_rows().map(|row| (row, ordinal)).collect()
            });
        elsewhere.extend(
            self.tower_ordinal
                .get()
                .and_then(|ordinal| sources.tower_row().map(|row| (row, ordinal))),
        );
        elsewhere.extend(self.row_ordinals.borrow().iter().copied());
        match PublishedSources::publish(
            &self.execution,
            &self.port,
            self.ordinal.get(),
            &elsewhere,
            startup,
            sources.slots(),
        ) {
            Ok(published) => {
                *self.sources.borrow_mut() = Some(published);
                Ok(())
            }
            Err(refusal) => {
                *self.refused_sources.borrow_mut() = refusal.construction;
                *self.refused_parent.borrow_mut() = refusal.parent;
                Err(refusal.error)
            }
        }
    }

    /// **Plans the pinned drafter of `model`, before any placement is read** (TF-P02-021): when
    /// drafting is `enabled`, a catalogue entry names the model's file, and this host's backend runs
    /// drafters, the drafter is fetched into its cache if it is not there, its verified
    /// `config.json` gives its shape, and the backend's own sizing gives the device bytes it takes
    /// with `seats` seats. From here every placement report this host reads counts them as held,
    /// so the target's weight split and pool are cut for the card the drafter leaves.
    ///
    /// **The target comes first.** The drafter is planned only when the card, less the drafter,
    /// still holds the target's whole weight arena (`arena` bytes), its working set, the driver's
    /// headroom and its smallest serving cache — read off the target's own report (`question`,
    /// [`drafter_room`]), within the operator's `budget` when one was written. A drafter that would
    /// push any of it off the card is not planned, and the
    /// command runs with prompt lookup. **Nothing here stops the command for a drafter the
    /// operator did not write**: an offline fetch, a cache that does not verify or a refused
    /// reading each print `tenta drafter=none reason=…`. **One they wrote (`written`, `--drafter
    /// on`) that the catalogue names for the file and no candidate's plan places ends the start by
    /// name** ([`unloaded_drafter`]), as its load and its attach do.
    ///
    /// # Errors
    /// The written drafter's refusal.
    // Eight: the drafter's three (model, seats, enabled) and the target's placement question,
    // arena, cache pair and budget, each read off a different source at the call.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_pinned_drafter(
        &self,
        model: &Path,
        seats: u32,
        drafting: (bool, bool),
        question: PlacementQuestion<'_>,
        arena: u64,
        encodings: (u32, u32),
        budget: Option<u64>,
    ) -> io::Result<()> {
        self.plan_drafter_for(
            draft_target_of(model),
            seats,
            drafting,
            question,
            arena,
            encodings,
            budget,
        )
    }

    /// [`Self::plan_pinned_drafter`] for the file `target` describes (its header, read there).
    // Eight, as `plan_pinned_drafter`.
    #[allow(clippy::too_many_arguments)]
    fn plan_drafter_for(
        &self,
        target: Option<tenta_serving::dflash::DraftTarget>,
        seats: u32,
        (enabled, written): (bool, bool),
        question: PlacementQuestion<'_>,
        arena: u64,
        encodings: (u32, u32),
        budget: Option<u64>,
    ) -> io::Result<()> {
        let name = question.0;
        let choice = self.drafter_choice_for(target.as_ref());
        if !enabled {
            record_drafter_decision(
                name,
                "none reason=\"--drafter off or --speculation off\"".to_owned(),
            );
            return Ok(());
        }
        // **A drafter that yielded its room to concurrency is not planned** (TF-P02-132): the
        // count was derived without it, and the line names both counts so the choice is visible.
        let yielded = self
            .drafter_yielded
            .borrow()
            .iter()
            .find(|(known, ..)| known == name)
            .map(|&(_, with, without, reason)| (with, without, reason));
        if let Some((with, without, reason)) = yielded {
            // a count of none beside the drafter: the pool is refused beside it (TF-P02-132b)
            let reason = if with == 0 {
                format!("{reason} slots_with=none slots_without={without}")
            } else {
                format!("{reason} slots_with={with} slots_without={without}")
            };
            detail!("tenta drafter=none reason={reason} model={name}");
            record_drafter_decision(name, format!("none reason={reason}"));
            return Ok(());
        }
        // (a server of several models takes `--drafter-id` where it drafts for the model's file and
        // every other model its own entry, [`Self::drafter_choice_for`]; the start says which by name)
        let candidates = drafter_candidates(target.as_ref(), choice, self.drafter_preference.get());
        if candidates.is_empty() {
            let reason = match choice {
                // An id that names no drafter for this file must not look like a run that wanted
                // none.
                Some(id) => format!("--drafter-id {id} names no drafter for this model file"),
                None => match target.as_ref().and_then(|target| {
                    tenta_serving::dflash::CATALOGUE.iter().find(|entry| {
                        entry.drafts_for(target)
                            && crate::backend::drafter_written_only(self.chosen, entry.id)
                    })
                }) {
                    // a measured row keeps it out of a default start (`backend::DRAFTERS_WRITTEN_ONLY`)
                    Some(entry) => format!(
                        "{} attaches here only under a written --drafter on: a measured cell shows it a loss",
                        entry.id
                    ),
                    None => "no pinned drafter is catalogued for this model file".to_owned(),
                },
            };
            detail!("tenta drafter=none reason=\"{reason}\" model={name}");
            uncatalogued_drafter(
                name,
                written && !self.drafter_choice_per_file.get(),
                &reason,
            )?;
            record_drafter_decision(name, format!("none reason=\"{reason}\""));
            return Ok(());
        }
        // **A tensor group whose engine attaches no drafter yet plans none** (NVIDIA's routed stream group, an open gap
        // and no refusal): nothing is charged to any rank for it, and a written `--drafter on` starts without one, as the
        // group's attach left it before
        if let Some(reason) = self.group_drafter_gap(&question.1, 1) {
            detail!("tenta drafter=none reason=\"{reason}\" model={name}");
            record_drafter_decision(name, format!("none reason=\"{reason}\""));
            return Ok(());
        }
        if self.plans_a_drafter_for(name) {
            return Ok(());
        }
        let mut skipped: Vec<String> = Vec::new();
        let mut kind = io::ErrorKind::Unsupported;
        for entry in candidates.iter().copied() {
            let Some(target) = target.as_ref() else {
                continue;
            };
            match self.planned_drafter(
                entry, target, seats, question, arena, encodings, budget, written,
            ) {
                Ok(Some(plan)) => {
                    detail!(
                        "{}",
                        drafter_plan_line(&plan.figures(), plan.attach_bytes, seats, name)
                    );
                    detail!(
                        "tenta drafter_choice={} id={} reason={} model={name}",
                        entry.kind.name(),
                        entry.id,
                        drafter_choice_reason(entry, choice, self.drafter_preference.get())
                    );
                    let because = if skipped.is_empty() {
                        String::new()
                    } else {
                        format!(" (not {})", skipped.join("; "))
                    };
                    record_drafter_decision(
                        name,
                        format!(
                            "{}({}) reason=detected{because}",
                            entry.kind.name(),
                            entry.id
                        ),
                    );
                    self.restore_drafter_plan(name, Some(plan));
                    return Ok(());
                }
                Ok(None) => {
                    skipped.push(format!(
                        "{}: not placed on this card/backend (see the line above)",
                        entry.id
                    ));
                }
                Err(error) => {
                    detail!("tenta drafter=none reason=\"{error}\" model={name}");
                    kind = error.kind();
                    skipped.push(format!("{}: {error}", entry.id));
                }
            }
        }
        let reason = unplanned_drafter(name, written, &skipped, kind)?;
        detail!("tenta drafter=none reason=\"{reason}\" model={name}");
        record_drafter_decision(name, format!("none reason=\"{reason}\""));
        Ok(())
    }

    /// **Which catalogue entry drafts for the model file `target` describes**: the first of
    /// [`drafter_candidates`] — the one `--drafter-id` names, or the command's preferred entry, else
    /// the first that names the file. The one [`Self::plan_pinned_drafter`] tries first, so the slot
    /// count a server derives counts the drafter it would plan when it fits.
    /// **The kind of the drafter planned for the served model `declared`**, or of the one that would be planned (the
    /// start line names the backend's rings by it); `None` where no entry drafts for the model.
    pub(crate) fn drafter_kind_for(
        &self,
        declared: &super::DeclaredModel,
    ) -> Option<tenta_serving::dflash::DrafterKind> {
        let planned = self
            .drafter_plans
            .borrow()
            .iter()
            .find(|(name, _)| *name == declared.name)
            .map(|(_, plan)| plan.entry.kind);
        if planned.is_some() {
            return planned;
        }
        self.drafter_entry_for(draft_target_of(&declared.path).as_ref())
            .map(|entry| entry.kind)
    }

    fn drafter_entry_for(
        &self,
        target: Option<&tenta_serving::dflash::DraftTarget>,
    ) -> Option<&'static tenta_serving::dflash::DrafterEntry> {
        drafter_candidates(
            target,
            self.drafter_choice_for(target),
            self.drafter_preference.get(),
        )
        .into_iter()
        .next()
    }

    /// **What the drafter [`Self::plan_pinned_drafter`] would plan for `model` holds at `seats` seats on each card of a
    /// spanned model** (the slot count a server derives counts it): on an in-process tensor group of `ranks` cards
    /// whose backend cuts the drafter by rank, each rank's own ([`DrafterHold::PerRank`], every rank its share of the
    /// drafter split over the group on NVIDIA); otherwise [`Self::drafter_bytes_at`] whole
    /// ([`DrafterHold::Whole`], put on the card the drafter's rule names). Nothing is printed and nothing is planned.
    pub(crate) fn drafter_hold_at(
        &self,
        declared: &super::DeclaredModel,
        enabled: bool,
        (window, target, ranks): (u64, &tenta_serving::plugin::ModelShapeRepr, u64),
        seats: usize,
    ) -> DrafterHold {
        if self.group_drafter_gap(target, ranks).is_some() {
            return DrafterHold::Whole(0);
        }
        if enabled && ranks > 1 && !self.plans_a_drafter_for(&declared.name) {
            let shares_of = |sizing: &crate::backend::DrafterSizing<'_>| {
                crate::backend::drafter_group_device_bytes(
                    self.chosen,
                    sizing,
                    seats,
                    usize::try_from(ranks).unwrap_or(usize::MAX),
                    crate::backend::DrafterTarget {
                        window,
                        shape: target,
                        unified: crate::backend::card_shares_host_memory(
                            self.chosen,
                            self.drafter_card(),
                        ),
                    },
                )
            };
            let shares = self
                .drafter_entry_for(draft_target_of(&declared.path).as_ref())
                .filter(|entry| crate::backend::runs_drafter_kind(self.chosen, entry.kind))
                .and_then(|entry| {
                    use tenta_serving::dflash::DrafterKind;
                    let directory = || crate::drafter_cache::ensure(entry).ok();
                    match entry.kind {
                        DrafterKind::DFlash
                            if matches!(
                                entry.id,
                                tenta_serving::dflash::NANO_MIXER_DFLASH
                                    | tenta_serving::dflash::NANO_MIXER_AFFINE
                            ) =>
                        {
                            None
                        }
                        DrafterKind::DFlash => {
                            let shape =
                                tenta_serving::dflash::pinned_shape(entry, &directory()?).ok()?;
                            let products = crate::backend::DFlashProducts::of(entry);
                            shares_of(&crate::backend::DrafterSizing::DFlash(&shape, products))
                        }
                        DrafterKind::Mtp if entry.pins_files() => {
                            let head =
                                tenta_serving::mtp::pinned_nano_head(entry, &directory()?).ok()?;
                            shares_of(&crate::backend::DrafterSizing::NanoMtp {
                                window,
                                image_bytes: head.image_bytes(),
                                head: Some(&head),
                                embedded: false,
                            })
                        }
                        _ => None,
                    }
                });
            if let Some(shares) = shares {
                return DrafterHold::PerRank(shares);
            }
        }
        DrafterHold::Whole(self.drafter_bytes_at(declared, enabled, (window, target, ranks), seats))
    }

    /// **The device bytes the drafter [`Self::plan_pinned_drafter`] would plan for `model` holds at
    /// `seats` seats of `window` positions, with what its attach builds on its card beside a target
    /// of shape `target` over `ranks` cards** (TF-P02-026: the slot count a server derives counts
    /// the drafter of every slot it would cut), or zero when no drafter would be planned —
    /// speculation or the drafter off, no catalogue entry for the file, or a backend that runs no
    /// drafter of its kind. A drafter whose shape cannot be read here plans none later either, so
    /// it is counted as none. Nothing is printed and nothing is planned.
    pub(crate) fn drafter_bytes_at(
        &self,
        declared: &super::DeclaredModel,
        enabled: bool,
        (window, target, ranks): (u64, &tenta_serving::plugin::ModelShapeRepr, u64),
        seats: usize,
    ) -> u64 {
        let (device, attach) =
            self.drafter_parts_at(declared, enabled, (window, target, ranks), seats);
        device.saturating_add(attach)
    }

    /// **[`Self::drafter_bytes_at`] in its two parts**: the drafter's own device bytes at `seats`
    /// seats — what its plan holds against the card's room ([`drafter_room`]) — and what its
    /// attach builds beside them.
    pub(crate) fn drafter_parts_at(
        &self,
        declared: &super::DeclaredModel,
        enabled: bool,
        (window, target, ranks): (u64, &tenta_serving::plugin::ModelShapeRepr, u64),
        seats: usize,
    ) -> (u64, u64) {
        // a model whose drafter is planned is counted by every reading already, and a group that attaches none holds
        // none
        if !enabled
            || self.plans_a_drafter_for(&declared.name)
            || self.group_drafter_gap(target, ranks).is_some()
        {
            return (0, 0);
        }
        let Some(drafted) = draft_target_of(&declared.path) else {
            return (0, 0);
        };
        let Some(entry) = self.drafter_entry_for(Some(&drafted)) else {
            return (0, 0);
        };
        if !crate::backend::drafts_for_target(self.chosen, entry.kind, drafted.class.kind) {
            return (0, 0);
        }
        // **Only one whole card lends the drafter's append its rows** (owner decision of 2026-11-13):
        // a drafter on a card of a span or a group (the card `draft_on` named) allocates them at attach
        let own_rows = self.drafter_ordinal.get().is_some();
        let bytes = match entry.kind {
            tenta_serving::dflash::DrafterKind::DFlash
                if matches!(
                    entry.id,
                    tenta_serving::dflash::NANO_MIXER_DFLASH
                        | tenta_serving::dflash::NANO_MIXER_AFFINE
                ) =>
            {
                crate::backend::drafter_device_bytes(
                    self.chosen,
                    &crate::backend::DrafterSizing::NanoMixer {
                        affine: entry.id == tenta_serving::dflash::NANO_MIXER_AFFINE,
                    },
                    seats,
                    crate::backend::DrafterTarget {
                        window,
                        shape: target,
                        unified: crate::backend::card_shares_host_memory(
                            self.chosen,
                            self.drafter_card(),
                        ),
                    },
                )
                .map(|bytes| bytes.map(|bytes| (bytes, 0)))
            }
            tenta_serving::dflash::DrafterKind::DFlash => crate::drafter_cache::ensure(entry)
                .ok()
                .and_then(|directory| tenta_serving::dflash::pinned_shape(entry, &directory).ok())
                .and_then(|shape| {
                    let sizing = crate::backend::DrafterSizing::DFlash(
                        &shape,
                        crate::backend::DFlashProducts::of(entry),
                    );
                    let attach = crate::backend::drafter_attach_bytes(
                        self.chosen,
                        &sizing,
                        (target.vocabulary, target.hidden, ranks),
                        own_rows,
                    );
                    crate::backend::drafter_device_bytes(
                        self.chosen,
                        &sizing,
                        seats,
                        crate::backend::DrafterTarget {
                            window,
                            shape: target,
                            unified: crate::backend::card_shares_host_memory(
                                self.chosen,
                                self.drafter_card(),
                            ),
                        },
                    )
                    .map(|bytes| bytes.map(|bytes| (bytes, attach)))
                }),
            tenta_serving::dflash::DrafterKind::DSpine => crate::drafter_cache::ensure(entry)
                .ok()
                .and_then(|directory| tenta_serving::dspine::pinned_shape(entry, &directory).ok())
                .and_then(|shape| {
                    let sizing = crate::backend::DrafterSizing::DSpine(&shape);
                    // a split DSpine group's shares under the one budget already hold the append rows the drafter's
                    // card allocates (`split_one_budget_charges`: image, append, draft buffers and slot region)
                    let rows_in_the_share = crate::precision::names_pool_accounting()
                        && ranks > 1
                        && self.drafter_split.get() != Some(false);
                    let attach = crate::backend::drafter_attach_bytes(
                        self.chosen,
                        &sizing,
                        (target.vocabulary, target.hidden, ranks),
                        own_rows && !rows_in_the_share,
                    );
                    crate::backend::drafter_device_bytes(
                        self.chosen,
                        &sizing,
                        seats,
                        crate::backend::DrafterTarget {
                            window,
                            shape: target,
                            unified: crate::backend::card_shares_host_memory(
                                self.chosen,
                                self.drafter_card(),
                            ),
                        },
                    )
                    .map(|bytes| bytes.map(|bytes| (bytes, attach)))
                }),
            tenta_serving::dflash::DrafterKind::Mtp
                if entry.pins_files()
                    || entry.id == tenta_serving::dflash::EMBEDDED_NEMOCHONK_MTP =>
            {
                nano_head_layout(entry)
                    .ok()
                    .and_then(|(directory, head)| {
                        crate::backend::drafter_device_bytes(
                            self.chosen,
                            &crate::backend::DrafterSizing::NanoMtp {
                                window,
                                image_bytes: head.image_bytes(),
                                head: Some(&head),
                                embedded: directory.is_none(),
                            },
                            seats,
                            crate::backend::DrafterTarget {
                                window,
                                shape: target,
                                unified: crate::backend::card_shares_host_memory(
                                    self.chosen,
                                    self.drafter_card(),
                                ),
                            },
                        )
                    })
                    .map(|bytes| bytes.map(|bytes| (bytes, 0)))
            }
            tenta_serving::dflash::DrafterKind::Mtp => {
                tenta_serving::mtp::planned(&drafted).ok().and_then(|plan| {
                    crate::backend::drafter_device_bytes(
                        self.chosen,
                        &crate::backend::DrafterSizing::Mtp {
                            shape: &plan.shape,
                            image_bytes: plan.image_bytes,
                            window,
                        },
                        seats,
                        crate::backend::DrafterTarget {
                            window,
                            shape: target,
                            unified: crate::backend::card_shares_host_memory(
                                self.chosen,
                                self.drafter_card(),
                            ),
                        },
                    )
                    .map(|bytes| bytes.map(|bytes| (bytes, 0)))
                })
            }
        };
        bytes.and_then(Result::ok).unwrap_or((0, 0))
    }

    /// The plan for `entry`, `None` when this backend runs no drafter of its kind or the target
    /// would not fit beside it. **Nothing is fetched for a backend that cannot run the drafter**:
    /// the kind is asked of the backend first, and an entry that pins no file has no download at all (a MTP
    /// head cut from the target file `target` describes).
    /// A drafter the operator did not write (`written` false) is planned only where the pool beside it holds a lone
    /// prompt of [`LONE_PROMPT_ON_THE_CARD`] positions on the card.
    // Nine, as `plan_pinned_drafter`: the entry and its identity, plus that method's own and whether it was written.
    #[allow(clippy::too_many_arguments)]
    fn planned_drafter(
        &self,
        entry: &'static tenta_serving::dflash::DrafterEntry,
        target: &tenta_serving::dflash::DraftTarget,
        seats: u32,
        question: PlacementQuestion<'_>,
        arena: u64,
        encodings: (u32, u32),
        budget: Option<u64>,
        written: bool,
    ) -> io::Result<Option<DrafterPlan>> {
        let name = question.0;
        if !crate::backend::runs_drafter_kind(self.chosen, entry.kind) {
            detail!("tenta drafter=none reason=backend-runs-no-drafter model={name}");
            return Ok(None);
        }
        // **A drafter the backend cannot attach to this file is not planned**, so nothing is charged for it
        // (AMD's DSpine drafter over the frozen Q4_K_M's `Q6_K` head, window a49-dsone)
        if !crate::backend::drafts_for_target(self.chosen, entry.kind, target.class.kind) {
            detail!(
                "tenta drafter=none id={} reason=the-backend's-{}-drafter-cannot-read-this-file's-head \
                 model={name}",
                entry.id,
                entry.kind.name()
            );
            return Ok(None);
        }
        // The positions of one seat's context, which a MTP head's own cache holds.
        let window = question.3;
        let dflash_shape;
        let dspine_shape;
        let mtp_plan;
        let nano_head;
        let (directory, sizing) = match entry.kind {
            tenta_serving::dflash::DrafterKind::DFlash
                if matches!(
                    entry.id,
                    tenta_serving::dflash::NANO_MIXER_DFLASH
                        | tenta_serving::dflash::NANO_MIXER_AFFINE
                ) =>
            {
                if !self.chosen.is_apple_gpu() || self.drafter_choice.get() != Some(entry.id) {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "the Nano mixer needs its explicit --drafter-id and Apple GPU",
                    ));
                }
                (
                    Some(crate::drafter_cache::ensure(entry)?),
                    crate::backend::DrafterSizing::NanoMixer {
                        affine: entry.id == tenta_serving::dflash::NANO_MIXER_AFFINE,
                    },
                )
            }
            tenta_serving::dflash::DrafterKind::DFlash => {
                let directory = crate::drafter_cache::ensure(entry)?;
                dflash_shape = tenta_serving::dflash::pinned_shape(entry, &directory)
                    .map_err(|refusal| refused("reading the pinned drafter's shape", &refusal))?;
                (
                    Some(directory),
                    crate::backend::DrafterSizing::DFlash(
                        &dflash_shape,
                        crate::backend::DFlashProducts::of(entry),
                    ),
                )
            }
            tenta_serving::dflash::DrafterKind::DSpine => {
                let directory = crate::drafter_cache::ensure(entry)?;
                dspine_shape = tenta_serving::dspine::pinned_shape(entry, &directory)
                    .map_err(|refusal| refused("reading the pinned drafter's shape", &refusal))?;
                (
                    Some(directory),
                    crate::backend::DrafterSizing::DSpine(&dspine_shape),
                )
            }
            tenta_serving::dflash::DrafterKind::Mtp
                if entry.pins_files()
                    || entry.id == tenta_serving::dflash::EMBEDDED_NEMOCHONK_MTP =>
            {
                let (directory, head) = nano_head_layout(entry)?;
                nano_head = head;
                let sizing = crate::backend::DrafterSizing::NanoMtp {
                    window,
                    image_bytes: nano_head.image_bytes(),
                    head: Some(&nano_head),
                    embedded: directory.is_none(),
                };
                (directory, sizing)
            }
            tenta_serving::dflash::DrafterKind::Mtp => {
                mtp_plan = tenta_serving::mtp::planned(target)
                    .map_err(|refusal| refused("planning the MTP head", &refusal))?;
                (
                    None,
                    crate::backend::DrafterSizing::Mtp {
                        shape: &mtp_plan.shape,
                        image_bytes: mtp_plan.image_bytes,
                        window,
                    },
                )
            }
        };
        let snapshot_section = crate::backend::drafter_snapshot_section_bytes(self.chosen, &sizing);
        // one drafting seat's ring on the drafter's own card (the last figure), a record of the one budget where the
        // backend states one: what a recurrent model's smallest pool keeps beside its seat's records
        let seat_ring = crate::backend::drafter_seat_record_bytes(self.chosen, &sizing, None)
            .and_then(|records| records.last().copied())
            .unwrap_or(0);
        let Some(bytes) = crate::backend::drafter_device_bytes(
            self.chosen,
            &sizing,
            usize::try_from(seats).unwrap_or(usize::MAX),
            crate::backend::DrafterTarget {
                window,
                shape: &question.1,
                unified: crate::backend::card_shares_host_memory(self.chosen, self.drafter_card()),
            },
        ) else {
            detail!("tenta drafter=none reason=backend-runs-no-drafter model={name}");
            return Ok(None);
        };
        let mut device_bytes = bytes?;
        // **A tensor group whose backend gives its ranks unequal shares charges each rank its own**: the sum is the
        // plan's bytes, the shares are what each card's reports count as held
        let target = question.1;
        // the lossy decode head's copy every other card of an AMD group builds of its share of the
        // head at the attach (the 2x R9700 pair's first card held its 337.7 MB, 2026-11-13); the
        // drafter's card counts it with the attach
        let head_copy = crate::backend::drafter_attach_bytes(
            self.chosen,
            &sizing,
            (target.vocabulary, target.hidden, self.drafter_ranks.get()),
            false,
        );
        // **The split's load-time peak the plan keeps beside its shares** (AMD's H4 of 2026-11-16): the load is held to
        // its share and this peak, else a split DSpine is given back as taking more than planned
        let mut split_peak = 0_u64;
        let mut rank_bytes = match &sizing {
            crate::backend::DrafterSizing::DFlash(..)
            | crate::backend::DrafterSizing::NanoMtp { .. } => crate::backend::drafter_group_device_bytes(
                self.chosen,
                &sizing,
                usize::try_from(seats).unwrap_or(usize::MAX),
                usize::try_from(self.drafter_ranks.get()).unwrap_or(usize::MAX),
                crate::backend::DrafterTarget {
                    window,
                    shape: &question.1,
                    unified: crate::backend::card_shares_host_memory(
                        self.chosen,
                        self.drafter_card(),
                    ),
                },
            )
            .filter(|shares| self.drafter_cards.borrow().len() == shares.len() && shares.len() > 1)
            .map(|mut shares| -> io::Result<Vec<u64>> {
                let last = shares.len() - 1;
                for share in &mut shares[..last] {
                    *share = share.saturating_add(head_copy);
                }
                // **Gemma 4's drafter split by key heads** (AMD's pair): the drafter's card holds the whole drafter
                // from its load to the attach that cuts it, its peak kept as a split DSpine's is
                if let crate::backend::DrafterSizing::DFlash(shape, products) = &sizing {
                    let peak = crate::backend::drafter_split_load_peak(
                        self.chosen,
                        (shape, products.projections),
                        usize::try_from(seats).unwrap_or(usize::MAX),
                        last + 1,
                        usize::try_from(window).unwrap_or(usize::MAX),
                    );
                    if peak > 0 {
                        let (past_ceiling, peak_beside) =
                            self.charge_split_peak(question, encodings, &mut shares, peak)?;
                        if peak_beside {
                            split_peak = peak;
                        }
                        detail!(
                            "tenta drafter_split=key-heads ranks={} rank_bytes={} load_peak={peak} \
                             past_ceiling={past_ceiling} load_peak_charged={}",
                            last + 1,
                            shares
                                .iter()
                                .map(u64::to_string)
                                .collect::<Vec<_>>()
                                .join(","),
                            !peak_beside
                        );
                    }
                }
                Ok(shares)
            })
            .transpose()?
            .unwrap_or_default(),
            // **A DSpine drafter split over the group** (TF-P02-104 S4, written `--drafter-split group`): every rank
            // its share, the last also the whole drafter it is lent, charged before the pool is cut; a group the
            // drafter does not cut is refused by name
            crate::backend::DrafterSizing::DSpine(_)
                if self.drafter_split.get() != Some(false) && self.drafter_ranks.get() > 1 =>
            {
                let written = self.drafter_split.get() == Some(true);
                let ranks = usize::try_from(self.drafter_ranks.get()).unwrap_or(usize::MAX);
                match crate::backend::drafter_split_device_bytes(
                    self.chosen,
                    &sizing,
                    usize::try_from(seats).unwrap_or(usize::MAX),
                    ranks,
                ) {
                    Some(Ok((mut shares, peak)))
                        if shares.len() > 1
                            && self.drafter_cards.borrow().len() == shares.len() =>
                    {
                        // **Every helper card builds the lossy decode head's copy of its share too**
                        // (2026-11-14, window a49-amdmem: the pair's helper card held its 346 MB past
                        // the plan); the drafter's card counts it with the attach, as a DFlash group's
                        // does
                        let helpers = shares.len() - 1;
                        for share in &mut shares[..helpers] {
                            *share = share.saturating_add(head_copy);
                        }
                        let (past_ceiling, peak_beside) =
                            self.charge_split_peak(question, encodings, &mut shares, peak)?;
                        if peak_beside {
                            split_peak = peak;
                        }
                        detail!(
                            "tenta drafter_split=group ranks={ranks} rank_bytes={} load_peak={peak} \
                             past_ceiling={past_ceiling} load_peak_charged={}",
                            shares
                                .iter()
                                .map(u64::to_string)
                                .collect::<Vec<_>>()
                                .join(","),
                            !peak_beside
                        );
                        shares
                    }
                    Some(Err(error)) if written => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("--drafter-split group: {error}"),
                        ));
                    }
                    // **The default keeps the drafter on its card where the split cannot be made**, and
                    // says why; only a written `group` is refused
                    Some(Err(error)) => {
                        println!(
                            "tenta drafter_split=one-card reason={}",
                            error.to_string().replace(' ', "-")
                        );
                        Vec::new()
                    }
                    _ if !written => {
                        println!(
                            "tenta drafter_split=one-card reason=the-backend-splits-no-such-drafter"
                        );
                        Vec::new()
                    }
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!(
                                "--drafter-split group: the {:?} backend splits no {} drafter over a group of {ranks}",
                                self.chosen, entry.id
                            ),
                        ));
                    }
                }
            }
            crate::backend::DrafterSizing::NanoMixer { .. } |
            crate::backend::DrafterSizing::DSpine(_)
            | crate::backend::DrafterSizing::Mtp { .. } => Vec::new(),
        };
        // **A tensor group of a backend that cuts the drafter by rank is never charged whole to the last card**: every NVIDIA rank holds its
        // share, so the whole drafter put on the last rank would charge one card for all of them. With no per-rank shares (the drafter or the head cannot be cut, or the
        // cards do not match the ranks) the server is planned without the drafter, which a start never fails for.
        if rank_bytes.is_empty()
            && self.chosen.is_nvidia()
            && self.drafter_ranks.get() > 1
            && matches!(sizing, crate::backend::DrafterSizing::DFlash(..))
        {
            println!("tenta drafter=none reason=tensor-group-rank-shares-unavailable model={name}");
            return Ok(None);
        }
        // **A drafter whose key heads do not cover the group is left out** (the coordinator's rule of 2026-12-12, the
        // drafter split by key heads as the target): a group of more cards than its key heads has no share to give a
        // rank, and no slice program is written for a drafter nothing would run; the target serves alone
        if let crate::backend::DrafterSizing::DFlash(shape, _) = &sizing
            && crate::backend::drafter_key_heads_short(
                self.chosen,
                shape,
                usize::try_from(self.drafter_ranks.get()).unwrap_or(usize::MAX),
            )
        {
            println!(
                "tenta drafter=none reason=the-drafters-{}-key-heads-do-not-cover-a-group-of-{} model={name}",
                shape.kv_heads,
                self.drafter_ranks.get()
            );
            return Ok(None);
        }
        if !rank_bytes.is_empty() {
            device_bytes = rank_bytes
                .iter()
                .fold(0_u64, |sum, bytes| sum.saturating_add(*bytes));
        }
        // a drafter split over the group carries its append's rows in its rank shares; a DFlash
        // drafter's group shares do not (its rows are the drafter's card's, with the attach)
        let split_dspine = !rank_bytes.is_empty()
            && match &sizing {
                crate::backend::DrafterSizing::DSpine(_) => true,
                // (Gemma 4's drafter split by key heads: each rank's share holds its contexts)
                crate::backend::DrafterSizing::DFlash(shape, _) => {
                    crate::backend::drafter_splits_by_key_heads(
                        self.chosen,
                        shape,
                        usize::try_from(self.drafter_ranks.get()).unwrap_or(usize::MAX),
                    )
                }
                _ => false,
            };
        let attach_bytes = crate::backend::drafter_attach_bytes(
            self.chosen,
            &sizing,
            (target.vocabulary, target.hidden, self.drafter_ranks.get()),
            self.drafter_ordinal.get().is_some() && !split_dspine,
        );
        let mut host_bytes = crate::backend::drafter_host_bytes(
            self.chosen,
            &sizing,
            usize::try_from(seats).unwrap_or(usize::MAX),
        )
        .transpose()?
        .unwrap_or(0);
        // (a DFlash drafter split by key heads holds its host tables, a selector's codebooks, on every rank)
        if split_dspine && matches!(sizing, crate::backend::DrafterSizing::DFlash(..)) {
            host_bytes = host_bytes.saturating_mul(rank_bytes.len() as u64);
        }
        let mapped_host_bytes =
            crate::backend::drafter_mapped_host_bytes(self.chosen, &sizing, window)
                .saturating_mul(rank_bytes.len().max(1) as u64);
        let lone = usize::try_from(window.min(LONE_PROMPT_ON_THE_CARD)).unwrap_or(usize::MAX);
        let drafting_pool = crate::backend::pool_a_drafter_drafts_in(
            self.chosen,
            &sizing,
            crate::window_reach(lone),
        )?;
        // **The load's peak goes past the ceiling only where the memory past it holds it** (2026-11-16, as AMD's split
        // DSpine's): NVIDIA's sealed image stands from the drafter's seal through the target's load to the attach
        // beside everything the attach allocates, then it is given back; the plan charges the steady part to the
        // ceiling and keeps the peak to the memory past it (the card's, or on a discrete card the host's past `--ram`),
        // else charges it too
        let (card_peak, host_peak) = crate::backend::drafter_load_peak_bytes(self.chosen, &sizing);
        // one reading of the reports serves the peak's headroom and the room below
        let mut reports = None;
        let mut load_peak = split_peak;
        if card_peak > 0 {
            let read = self.placement_reports(&[question], encodings)?;
            let past_ceiling = card_past_ceiling(
                self.ceiling_on(self.drafter_card()),
                read.capabilities.driver_headroom,
            );
            reports = Some(read);
            let charged = load_peak_charged(card_peak, past_ceiling);
            load_peak = load_peak.saturating_add(charge_card_peak(
                card_peak,
                charged,
                &mut device_bytes,
                &mut rank_bytes,
            ));
            detail!(
                "tenta drafter_load_peak=card bytes={card_peak} past_ceiling={} \
                 load_peak_charged={charged}",
                past_ceiling.map_or_else(|| "none".to_owned(), |bytes| bytes.to_string())
            );
        }
        if host_peak > 0 {
            let past_ceiling = ram_past_ceiling(crate::memory_ceiling::ram());
            let charged = load_peak_charged(host_peak, past_ceiling);
            if charged {
                host_bytes = host_bytes.saturating_add(host_peak);
            }
            detail!(
                "tenta drafter_load_peak=host bytes={host_peak} past_ram_ceiling={} \
                 load_peak_charged={charged}",
                past_ceiling.map_or_else(|| "none".to_owned(), |bytes| bytes.to_string())
            );
        }
        // **A spanned model's drafter is held to its stage's card by the span's own split**
        // (multi-GPU slice E2): every report of that card counts it as held, so the split leaves
        // it room; the whole target's floor on one card is not the question there.
        if self.drafter_ordinal.get().is_some() {
            return Ok(Some(DrafterPlan {
                entry,
                directory,
                device_bytes,
                rank_bytes,
                attach_bytes,
                host_bytes,
                mapped_host_bytes,
                load_peak,
                snapshot_section,
                seat_ring,
                drafting_pool,
                priced_at: (window, seats),
            }));
        }
        let reports = match reports {
            Some(reports) => reports,
            None => self.placement_reports(&[question], encodings)?,
        };
        // **an unwritten drafter leaves the pool a lone prompt on the card** (the prefill-first rule)
        let lone_prompt = match (written, reports.models.first()) {
            (false, Some((blocks, _))) => {
                lone_prompt_on_the_card(self, &question.1, blocks, question.3)?
            }
            _ => 0,
        };
        // (where the target's weights may stream past a one-memory device beside a drafter, only what must stay)
        let kept = crate::backend::weights_a_drafter_room_keeps(
            (self.chosen, &question.1),
            reports.capabilities.tier_count
                == tenta_serving::plugin::PlacementCapabilitiesRepr::ONE_TIER
                && self.unified_card(self.drafter_card()),
            reports.windows.first().copied().flatten().as_ref(),
            arena,
        );
        let (needed, room) = drafter_room(
            &reports,
            kept,
            usize::try_from(seats).unwrap_or(usize::MAX),
            device_bytes,
            budget,
            lone_prompt,
        )?;
        // **where the weights may stream, the room reads what the plan's unified arm keeps beside them** (the review of
        // 9e7e0dd2d, its High: the room counted the window and the resident tail alone, the plan then kept the
        // drafter's converted image in flight and the host's parts in the same memory and refused the start): the image
        // in flight (the arm keeps the larger of it and the smallest cache, so this is at most a cache over) and what
        // the host already holds there
        let needed = streamed_drafter_room_needs(
            needed,
            (kept, arena),
            drafter_image_in_flight,
            reports.host_held,
        );
        // **beside the other models of a server of several** (AMD's order of 2026-11-17): their weights and
        // working sets are on the same card, so the drafter's room leaves them too
        let needed = with_drafter_upload(
            needed,
            crate::backend::drafter_upload_bytes(self.chosen, &sizing),
            (
                reports.capabilities.driver_headroom,
                reports.capabilities.allocation_granule,
            ),
            || reports.host_held.saturating_add(drafter_image_in_flight()),
        );
        let room = room.saturating_sub(self.drafter_beside.get());
        if needed > room {
            println!(
                "tenta drafter=none reason=the-target-fills-the-card needed_bytes={needed} \
                 room_bytes={room} drafter_bytes={device_bytes} lone_prompt_bytes={lone_prompt} beside={} \
                 model={name}",
                self.drafter_beside.get()
            );
            return Ok(None);
        }
        // The system's reading less what this host already holds unseen (a planned replica's
        // bytes, both parts), as every other division off these reports reads it (TF-P02-125).
        // (on one memory the drafter's host tables are the device's, under --vram: the review of 3a1874c4e, its second High)
        let memory =
            crate::memory_ceiling::under_the_device_or_ram(crate::backend::system_memory_or_os())
                .less(reports.host_held);
        let host_room = if crate::backend::drafter_host_is_pageable(self.chosen) {
            drafter_pageable_room(&reports, &memory)
        } else {
            drafter_host_room(&reports, &memory)
        };
        if host_bytes.saturating_add(mapped_host_bytes) > host_room {
            println!(
                "tenta drafter=none reason=the-host-tier-cannot-hold-its-tables \
                 host_bytes={host_bytes} mapped_host_bytes={mapped_host_bytes} host_room_bytes={host_room} model={name}"
            );
            return Ok(None);
        }
        Ok(Some(DrafterPlan {
            entry,
            directory,
            device_bytes,
            rank_bytes,
            attach_bytes,
            host_bytes,
            mapped_host_bytes,
            load_peak,
            snapshot_section,
            seat_ring,
            drafting_pool,
            priced_at: (window, seats),
        }))
    }

    /// **Loads the planned drafter on its own source row, before the model is sealed**
    /// (TF-P02-021, ABI 20 group 22): read and verified against its pins in the same read that
    /// feeds the conversion, loaded through the model words under the drafter profile on the
    /// drafter's own row and device, cut for `seats` seats of `context` positions, and held to its
    /// plan. [`Self::attach_held_drafter`] attaches it once the model is sealed.
    ///
    /// **A drafter the operator did not write can only cost speed, so no failure here stops the
    /// command**: every one prints `tenta drafter=none reason=…`, gives the drafter's row back
    /// (retired) with its device and backend, and the command runs with prompt lookup. With no
    /// plan the reserved row is given back the same way. **One they wrote (`written`, `--drafter
    /// on`) ends the start by name instead** ([`unloaded_drafter`]), before the target loads.
    ///
    /// **Each served model's own drafter** (AMD's order of 2026-11-17): the drafter row of model row
    /// `model` (the one model's, a replica's on its replica's card, ADR-0061 prerequisite P1, or one
    /// of a server of several models') under the plan made for the model called `name`; a model row
    /// with no drafter row loads none. The conversion prefetched for its plan's entry is taken by its load; what no
    /// load takes is dropped once the drafters are loaded ([`drop_unclaimed_drafter_prefetches`]).
    pub(crate) fn load_pinned_drafter(
        &self,
        sources: &OriginalCommandSources,
        (model, name, written): (usize, &str, bool),
        seats: u32,
        context: u64,
    ) -> io::Result<Option<HeldDrafter>> {
        let Some((_, slot)) = sources.drafter_slot(model) else {
            return Ok(None);
        };
        let opened = match self
            .sources
            .borrow_mut()
            .as_mut()
            .ok_or_else(|| io::Error::other("the original source parent is not published"))
            .and_then(|published| published.take(slot))
        {
            Ok(opened) => opened,
            Err(error) => {
                // **its prefetched image goes with it, now** (the review of 9591be189: left to the drop of the unclaimed
                // prefetches after every load, up to 1.09 GB stood beside the target's load uncharged, the plan having
                // counted it at the drafter's own instant); its plan too, so nothing counts a drafter that will not load
                if let Some(plan) = self.take_drafter_plan(name)
                    && let Some(directory) = plan.directory.as_deref()
                {
                    drop(take_drafter_prefetch(plan.entry, directory));
                }
                let error =
                    io::Error::new(error.kind(), format!("the drafter's source row: {error}"));
                unloaded_drafter(name, written, &error)?;
                println!("tenta drafter=none reason=\"{error}\" model={name}");
                return Ok(None);
            }
        };
        let Some(plan) = self.take_drafter_plan(name) else {
            self.give_back_row(opened);
            return Ok(None);
        };
        // A MTP head that pins no file is cut from the admitted target: the model row the drafter drafts for.
        let target = sources
            .slots()
            .get(model)
            .and_then(|slot| slot.borrow_original().ok()?.model().cloned());
        // the conversion prefetched for this plan's entry and directory, if any (the others stay for their own loads)
        let prefetched = plan
            .directory
            .as_deref()
            .and_then(|directory| take_drafter_prefetch(plan.entry, directory));
        match self.load_planned(opened, &plan, seats, context, (target, prefetched)) {
            Ok(held) => Ok(Some(held)),
            Err(error) => {
                unloaded_drafter(name, written, &error)?;
                println!("tenta drafter=none reason=\"{error}\" model={name}");
                Ok(None)
            }
        }
    }

    /// Retires a drafter row nothing was loaded on and gives its device and backend back.
    fn give_back_row(&self, opened: OpenedSourceRow) {
        if let Err(refusal) = opened.parent.retire_row(opened.row) {
            eprintln!("tenta plugin_load warning: the drafter's source row was kept: {refusal}");
        }
        drop(UnloadedRow {
            execution: self.execution.clone(),
            opened: Some(opened),
        });
    }

    /// The load of [`Self::load_pinned_drafter`]; every refusal has given the row back already,
    /// and a drafter left out (a backend that declares no draft, a load past its plan) is a
    /// refusal as any, of its own kind.
    fn load_planned(
        &self,
        opened: OpenedSourceRow,
        plan: &DrafterPlan,
        seats: u32,
        context: u64,
        (target, prefetched): (Option<Rc<AdmittedModel>>, Option<DrafterPrefetch>),
    ) -> io::Result<HeldDrafter> {
        let entry = plan.entry;
        let declared = self
            .execution
            .capabilities(&opened.device)
            .is_ok_and(|blob| {
                blob.predicates
                    & (1 << tenta_serving::plugin::CapabilityPredicate::SpeculativeDraft.bit())
                    != 0
            });
        if !declared {
            self.give_back_row(opened);
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "backend-declares-no-speculative-draft",
            ));
        }
        let started = std::time::Instant::now();
        let converted_image = match (entry.kind, plan.directory.as_deref(), target.as_deref()) {
            (_, Some(directory), _) => prefetched
                .and_then(|held| held.into_image())
                .unwrap_or_else(|| DrafterImage::of_download(entry, directory)),
            (tenta_serving::dflash::DrafterKind::Mtp, None, Some(model))
                if entry.id == tenta_serving::dflash::EMBEDDED_NEMOCHONK_MTP =>
            {
                tenta_serving::mtp::NanoMtpImage::from_admitted(model).map(DrafterImage::NanoMtp)
            }
            (tenta_serving::dflash::DrafterKind::Mtp, None, Some(model)) => {
                tenta_serving::mtp::MtpImage::from_admitted(model).map(DrafterImage::Mtp)
            }
            _ => Err(ServingRefusal::ModelAdmissionRefused {
                subject: "drafter conversion",
                reason: "the plan names no source to convert".to_owned(),
            }),
        };
        let mut image = match converted_image {
            Ok(image) => image,
            Err(refusal) => {
                self.give_back_row(opened);
                return Err(refused("converting the pinned drafter", &refusal));
            }
        };
        if let DrafterImage::NanoMixer(mixer) = &mut image {
            let Some(model) = target.as_deref() else {
                self.give_back_row(opened);
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "the Nano mixer cannot bind without the original Nano target",
                ));
            };
            if let Err(refusal) = mixer.bind(model) {
                self.give_back_row(opened);
                return Err(refused("binding the Nano BF16 mixer", &refusal));
            }
        }
        // the target file's control words a draft never proposes, where the backend's head masks them and the shape
        // carries them (a windowed drafter without a selector, profile version 4; ADR-0016 amendment of 2026-12-16)
        if let (DrafterImage::DFlash(image), Some(model)) = (&mut image, target.as_deref())
            && crate::backend::drafter_masks_never_proposed(self.chosen)
            && image.shape.selector.is_none()
            && image.shape.has_layer_windows()
        {
            let words: Vec<u32> = model
                .draft_never_proposed()
                .into_iter()
                .filter(|word| *word < image.shape.vocabulary)
                .collect();
            // a list past the shape's bound is refused by name, never cut (the review of 4756d924a, its Medium 3)
            if words.len() > tenta_serving::dflash::MAX_NEVER_PROPOSED {
                self.give_back_row(opened);
                return Err(refused(
                    "naming the words the drafter never proposes",
                    &format!(
                        "the target file names {} control words, past the {} a drafter's shape carries",
                        words.len(),
                        tenta_serving::dflash::MAX_NEVER_PROPOSED
                    ),
                ));
            }
            image.shape.never_proposed = words;
            if !image.shape.never_proposed.is_empty() {
                println!(
                    "tenta drafter_never_proposed words={}",
                    image.shape.never_proposed.len()
                );
            }
        }
        let converted = started.elapsed();
        let described = image.describe(entry);
        // What the card had free before the drafter, to hold its load to its plan: read once the host's own converted
        // image exists (prefetched or converted here), and that copy, given back before the seal, is added back where
        // the card's free memory is the host's (a unified card), so it counts neither for nor against the drafter
        let free_before = self
            .execution
            .placement_capabilities(&opened.device)
            .map(|report| report.device_free)
            .ok();
        // only where the card's free reading counts host memory: the Apple GPU's is Metal's own count of what is allocated
        // on the device (`recommendedMaxWorkingSetSize` less `currentAllocatedSize`), which never saw the host's copy, so
        // adding it back counted the image twice (the 27B's MTP head, 263 MB, measured 526 MB and given back)
        let host_copy = if self.unified_card(self.drafter_card()) && !self.chosen.is_apple_gpu() {
            image.bytes().len() as u64
        } else {
            0
        };
        // what a drafting seat's records take of the one budget, where its rings are records of it (the ring rule)
        let seat_record_bytes = crate::precision::drafter_budget().and_then(|_| {
            let sizing = match &image {
                DrafterImage::DFlash(image) => crate::backend::DrafterSizing::DFlash(
                    &image.shape,
                    crate::backend::DFlashProducts::of(entry),
                ),
                DrafterImage::DSpine(image) => crate::backend::DrafterSizing::DSpine(&image.shape),
                DrafterImage::Mtp(_) => return None,
                DrafterImage::NanoMixer(image) => crate::backend::DrafterSizing::NanoMixer {
                    affine: image.is_affine(),
                },
                DrafterImage::NanoMtp(image) => crate::backend::DrafterSizing::NanoMtp {
                    window: context,
                    image_bytes: image.head.image_bytes(),
                    head: Some(&image.head),
                    embedded: image.head.release_source().is_some(),
                },
            };
            // a DSpine drafter its group really split carries a share a rank in its plan (never the flag alone), and so
            // does a DFlash drafter split by key heads
            let split_ranks = (match &image {
                DrafterImage::DSpine(_) => true,
                DrafterImage::DFlash(image) => crate::backend::drafter_splits_by_key_heads(
                    self.chosen,
                    &image.shape,
                    plan.rank_bytes.len(),
                ),
                DrafterImage::NanoMixer(_) | DrafterImage::Mtp(_) | DrafterImage::NanoMtp(_) => {
                    false
                }
            } && plan.rank_bytes.len() > 1)
                .then_some(plan.rank_bytes.len());
            crate::backend::drafter_seat_record_bytes(self.chosen, &sizing, split_ranks)
        });
        let mut held = HeldDrafter::load(
            &self.execution,
            Rc::clone(&self.port),
            opened,
            image,
            seats,
            context,
            (entry, plan.figures()),
        )?;
        held.seat_record_bytes = seat_record_bytes;
        // **Held to its plan** (TF-P02-021): the target's pool was cut for a card without the
        // planned bytes, so a drafter that took more than them, past one granule an allocation
        // could round to, is given back rather than left to push the target off the card.
        let free_after = held.opened.as_ref().and_then(|opened| {
            self.execution
                .placement_capabilities(&opened.device)
                .ok()
                .map(|report| (report.device_free, report.allocation_granule))
        });
        if let (Some(before), Some((after, granule))) = (free_before, free_after) {
            let taken = load_taken(before, after, host_copy);
            // like with like: the measure is the loading card's, so a group whose ranks hold unequal shares is held to
            // the card's own share (the drafter's card is the last rank on AMD), not to the sum of every rank's
            let planned = match plan.rank_bytes.last() {
                Some(share) if self.chosen == crate::backend::Backend::Amd => *share,
                _ => plan.device_bytes,
            };
            // the line is printed at the attach, with what the attach takes on the card beside the load's
            // (NVIDIA's attach allocates its buffers and, beside a pool of seats, its rings)
            held.held_bytes = Some((planned.saturating_add(plan.attach_bytes), taken));
            if taken > load_allowance(planned, plan.load_peak, granule) {
                drop(held);
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    format!(
                        "took-more-than-planned planned_bytes={planned} measured_bytes={taken}"
                    ),
                ));
            }
        }
        detail!(
            "{described} converted_s={:.1} loaded_s={:.1}",
            converted.as_secs_f64(),
            started.elapsed().as_secs_f64()
        );
        Ok(held)
    }

    /// **Attaches a loaded drafter to `session`'s model** with `attach_drafter`, when the model's
    /// admitted frozen identity is one the drafter's entry names; otherwise, or with no drafter,
    /// the session is left as it is and the drafter given back. Prints one `tenta drafter=` line, and
    /// one `tenta drafter_held` line after an attach (the load and the attach beside the plan).
    /// **Gives the session's attached drafter back** (AMD's order of 2026-11-16: a drafter the operator did not write never
    /// makes a start fail): the target is detached from it (`attach_drafter` naming a null drafter, ABI 20) and the drafter's
    /// model and workspace released, so the card holds what the target holds alone. Answers whether one was given back; a
    /// detach the backend refuses keeps it attached and answers the refusal.
    pub(crate) fn give_back_attached_drafter(
        &self,
        session: &mut PluginSession,
    ) -> io::Result<bool> {
        let Some(mut held) = session.drafter.take() else {
            return Ok(false);
        };
        if let Err(refusal) = held.detach() {
            session.drafter = Some(held);
            return Err(refused("detaching the drafter", &refusal));
        }
        drop(held);
        Ok(true)
    }

    pub(crate) fn attach_held_drafter(
        &self,
        mut session: PluginSession,
        held: Option<HeldDrafter>,
        (model_name, written): (&str, bool),
    ) -> io::Result<PluginSession> {
        let Some(mut held) = held else {
            detail!("tenta drafter=none model={model_name}");
            // A plan that was made but not loaded (or no plan at all) leaves the decision line
            // the planner wrote, unless that said a drafter would run.
            if drafter_decision(model_name).is_some_and(|text| !text.starts_with("none")) {
                record_drafter_decision(
                    model_name,
                    "none reason=\"the planned drafter did not load (see the drafter= lines above)\""
                        .to_owned(),
                );
            }
            return Ok(session);
        };
        // the admitted file's own header, read again: the entry planned for the path drafts for it
        let target = session.model.as_ref().map(|model| model.draft_target());
        if !target
            .is_some_and(|target| held.entry.requested_for(&target, self.drafter_choice.get()))
        {
            unloaded_drafter(
                model_name,
                written,
                &io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "the admitted model is not the drafter's target",
                ),
            )?;
            println!(
                "tenta drafter=none reason=the-admitted-model-is-not-the-drafters-target \
                 model={model_name}"
            );
            record_drafter_decision(
                model_name,
                "none reason=the-admitted-model-is-not-the-drafters-target".to_owned(),
            );
            return Ok(session);
        }
        // What the card had free before the attach, to print the drafter's whole holding beside its plan
        let card_free = |held: &HeldDrafter| {
            held.opened.as_ref().and_then(|opened| {
                self.execution
                    .placement_capabilities(&opened.device)
                    .ok()
                    .map(|report| report.device_free)
            })
        };
        let free_before = card_free(&held);
        // A refused attach has no effect on the target (ABI 20), so the command serves with
        // prompt lookup and the drafter is given back; **a written `--drafter on` keeps its
        // refusal** (a drafter the operator did not write never makes a start fail, one they
        // wrote is never left out quietly).
        if let Err(error) = held.attach(&self.execution, &session) {
            let decision = refused_attach(model_name, written, &error)?;
            println!("tenta drafter=none reason=\"{error}\" model={model_name}");
            record_drafter_decision(model_name, decision);
            return Ok(session);
        }
        // **The drafter held beside its plan** (TF-P02-021): what its load and its attach took on the card, printed and
        // never a gate (a card that shares the host's memory moves its free bytes by tenths of a GB between readings)
        if let (Some((planned, load)), Some(before), Some(after)) =
            (held.held_bytes, free_before, card_free(&held))
        {
            let measured = load.saturating_add(before.saturating_sub(after));
            detail!("tenta drafter_held planned_bytes={planned} measured_bytes={measured}");
        }
        detail!(
            "tenta drafter={} attached=true model={model_name}",
            held.entry.id
        );
        session.drafter = Some(held);
        Ok(session)
    }

    /// **Loads a Whisper file as a resident speech model on `seats` seats of its own row**
    /// (TF-P02-081): the artifact's chunks written through the same begin, write and seal words
    /// every model takes, under the profile `whisper-encoder-decoder`. The row is the command's
    /// only one, so a process that serves a speech model serves no text model. The seats are the
    /// road's fit under the ceiling (`whisper_road::fitted_whisper_seats`), read before the load.
    pub(crate) fn load_whisper(
        &self,
        artifact: &tenta_serving::whisper_artifact::WhisperArtifact,
        file: &[u8],
        seats: u32,
    ) -> io::Result<PluginSession> {
        let slot: SourceBody = Rc::new(OriginalPreparedSourceSlot::prepare(
            0,
            tenta_serving::moe_artifact::RoutedEngine::Declared,
            tenta_serving::products::ProductTable::of_backend(
                tenta_serving::graph::AMD_REALIZATION_ID,
                tenta_serving::producer::WeightBridges::NONE,
            ),
        ));
        let startup = self
            .startup
            .borrow_mut()
            .take()
            .ok_or_else(|| io::Error::other("the original startup construction is absent"))?;
        let published = PublishedSources::publish(
            &self.execution,
            &self.port,
            self.ordinal.get(),
            &[],
            startup,
            std::slice::from_ref(&slot),
        )
        .map_err(|refusal| refusal.error)?;
        *self.sources.borrow_mut() = Some(published);
        let opened = self
            .sources
            .borrow_mut()
            .as_mut()
            .ok_or_else(|| io::Error::other("the speech source parent is not published"))?
            .take(&slot)?;
        let manifest = artifact
            .manifest
            .encode()
            .map_err(|error| io::Error::other(format!("encoding the speech manifest: {error}")))?;
        let address = artifact.manifest.content_address().map_err(|error| {
            io::Error::other(format!("addressing the speech manifest: {error}"))
        })?;
        let load = LoadArtifact {
            hash: ContentHashRepr::of(&address)
                .map_err(|refusal| refused("the speech manifest's hash", &refusal))?,
            snapshot: artifact
                .load_snapshot()
                .map_err(|refusal| io::Error::other(refusal.to_string()))?,
            destinations: destination_encodings(
                artifact
                    .manifest
                    .tensors
                    .iter()
                    .map(|tensor| tensor.encoding),
            ),
            manifest,
        };
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
            pool_reserved: 0,
            pool_value: 0,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats,
            seats_reserved: 0,
            selected_context: artifact.metadata.shape.context as u64,
            prefill_chunk_tokens: 64,
        };
        let vocabulary = u32::try_from(artifact.metadata.shape.vocabulary)
            .map_err(|_| io::Error::other("the speech vocabulary does not fit"))?;
        let mut body = slot.borrow_original_mut()?;
        let session = PluginSession::over_fronts(
            self.chosen,
            &mut body.publication,
            self.execution.clone(),
            Rc::clone(&self.port),
            opened,
            &load,
            &policy,
            None,
            None,
            |write| {
                artifact
                    .for_each_chunk(file, |component, offset, bytes, hash| {
                        write(LoadChunk {
                            component,
                            offset,
                            bytes,
                            hash: ContentHashRepr::of(&hash).map_err(|refusal| {
                                ServingRefusal::ExecutorRefused {
                                    subject: "a speech chunk's hash",
                                    reason: refusal.to_string(),
                                }
                            })?,
                        })
                        .map_err(|error| {
                            ServingRefusal::ExecutorRefused {
                                subject: "a speech chunk",
                                reason: error.to_string(),
                            }
                        })
                    })
                    .map_err(|refusal| io::Error::other(refusal.to_string()))
            },
            vocabulary,
            None,
            Rc::clone(&self.registration),
        )?;
        drop(body);
        Ok(session)
    }

    /// **Publishes a VoxCPM2 command's source rows** (ADR-0071, TF-P02-082): one row on the host's loading card where
    /// `cards` is empty, else one a card, row `i` opened on `cards[i]` (the replicas of `serve --devices`, each loaded by
    /// [`Self::load_voxcpm2`]). The rows are published together, as a replica group's are: the startup construction is
    /// the command's one.
    pub(crate) fn publish_voxcpm2_rows(&self, cards: &[u64]) -> io::Result<Vec<SourceBody>> {
        let rows = cards.len().max(1);
        let slots: Vec<SourceBody> = (0..rows)
            .map(|_| {
                Rc::new(OriginalPreparedSourceSlot::prepare(
                    0,
                    tenta_serving::moe_artifact::RoutedEngine::Declared,
                    tenta_serving::products::ProductTable::of_backend(
                        tenta_serving::graph::AMD_REALIZATION_ID,
                        tenta_serving::producer::WeightBridges::NONE,
                    ),
                ))
            })
            .collect();
        let elsewhere: Vec<(usize, u64)> = cards.iter().copied().enumerate().collect();
        let startup = self
            .startup
            .borrow_mut()
            .take()
            .ok_or_else(|| io::Error::other("the original startup construction is absent"))?;
        let published = PublishedSources::publish(
            &self.execution,
            &self.port,
            self.ordinal.get(),
            &elsewhere,
            startup,
            &slots,
        )
        .map_err(|refusal| refusal.error)?;
        *self.sources.borrow_mut() = Some(published);
        Ok(slots)
    }

    /// **Loads a VoxCPM2 file as a resident speech model on `seats` seat ids of the row `slot`** (ADR-0071,
    /// TF-P02-082; a row of [`Self::publish_voxcpm2_rows`]): the artifact's chunks written through the same begin, write
    /// and seal words every model takes, under the profile `voxcpm2`, its seats' keys, values and stream state records of
    /// one pool under `pool` (`POOL_ONE_BUDGET` and `P` where the plan names the one-budget accounting).
    pub(crate) fn load_voxcpm2(
        &self,
        slot: &SourceBody,
        artifact: &tenta_serving::voxcpm2_artifact::VoxArtifact,
        file: &[u8],
        seats: u32,
        pool: (u32, u64),
    ) -> io::Result<PluginSession> {
        let opened = self
            .sources
            .borrow_mut()
            .as_mut()
            .ok_or_else(|| io::Error::other("the VoxCPM2 source parent is not published"))?
            .take(slot)?;
        let manifest = artifact
            .manifest
            .encode()
            .map_err(|error| io::Error::other(format!("encoding the VoxCPM2 manifest: {error}")))?;
        let address = artifact.manifest.content_address().map_err(|error| {
            io::Error::other(format!("addressing the VoxCPM2 manifest: {error}"))
        })?;
        let load = LoadArtifact {
            hash: ContentHashRepr::of(&address)
                .map_err(|refusal| refused("the VoxCPM2 manifest's hash", &refusal))?,
            snapshot: artifact
                .load_snapshot()
                .map_err(|refusal| io::Error::other(refusal.to_string()))?,
            destinations: destination_encodings(
                artifact
                    .manifest
                    .tensors
                    .iter()
                    .map(|tensor| tensor.encoding),
            ),
            manifest,
        };
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: pool.0,
            pool_reserved: 0,
            pool_value: pool.1,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats,
            seats_reserved: 0,
            selected_context: u64::from(
                artifact
                    .block()
                    .map_err(|refusal| io::Error::other(refusal.to_string()))?
                    .max_length,
            ),
            prefill_chunk_tokens: 64,
        };
        let vocabulary = u32::try_from(artifact.metadata.shape.vocabulary)
            .map_err(|_| io::Error::other("the VoxCPM2 vocabulary does not fit"))?;
        let mut body = slot.borrow_original_mut()?;
        let session = PluginSession::over_fronts(
            self.chosen,
            &mut body.publication,
            self.execution.clone(),
            Rc::clone(&self.port),
            opened,
            &load,
            &policy,
            None,
            None,
            |write| {
                artifact
                    .for_each_chunk(file, |component, offset, bytes, hash| {
                        write(LoadChunk {
                            component,
                            offset,
                            bytes,
                            hash: ContentHashRepr::of(&hash).map_err(|refusal| {
                                ServingRefusal::ExecutorRefused {
                                    subject: "a VoxCPM2 chunk's hash",
                                    reason: refusal.to_string(),
                                }
                            })?,
                        })
                        .map_err(|error| {
                            ServingRefusal::ExecutorRefused {
                                subject: "a VoxCPM2 chunk",
                                reason: error.to_string(),
                            }
                        })
                    })
                    .map_err(|refusal| io::Error::other(refusal.to_string()))
            },
            vocabulary,
            None,
            Rc::clone(&self.registration),
        )?;
        drop(body);
        Ok(session)
    }

    /// **Plans the vision tower `--mmproj` names, before any placement is read** (TF-P02-136,
    /// ADR-0065): the backend must declare `tower-attachment` (ABI 38), the file must be an mmproj
    /// the vision artifact admits, of a tower an engine of the backend runs
    /// ([`crate::backend::runs_tower`]) and, `over_layers`, whose rows a span of layers reads
    /// ([`crate::backend::pairs_a_tower_with_a_span`]), and from here every placement report of
    /// the loading card counts the tower's bytes ([`crate::backend::tower_sizing`]) at the report's
    /// seats as held, so the slot count, the pool and the drafter leave it its room. `cards` are those of a model over
    /// several, one of which the tower takes. **Every
    /// refusal stops the command**: an operator who wrote `--mmproj` wants images.
    pub(crate) fn plan_tower(
        &self,
        path: &Path,
        cards: &[u64],
        over_layers: bool,
    ) -> io::Result<PlannedTower> {
        let name = path.file_name().map_or_else(
            || path.display().to_string(),
            |name| name.to_string_lossy().into_owned(),
        );
        if let Some(card) = cards.first() {
            self.tower_on(*card);
        }
        if !self.declares_on_card(
            self.tower_card_or_loading(),
            tenta_serving::plugin::CapabilityPredicate::TowerAttachment,
        )? {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "--mmproj {name}: the `{}` backend does not declare tower-attachment (ABI 38), \
                     so no vision tower can be paired with the text model; `tenta serve` refuses \
                     rather than serve without images",
                    self.chosen.as_str()
                ),
            ));
        }
        let (artifact, file) = tenta_serving::vision_artifact::vision_artifact_from_path(path)
            .map_err(|refusal| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("--mmproj {name} is not a vision tower this server loads: {refusal}"),
                )
            })?;
        if !crate::backend::runs_tower(self.chosen, artifact.profile()) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                tower_not_run(&name, artifact.profile(), self.chosen),
            ));
        }
        if over_layers
            && !crate::backend::pairs_a_tower_with_a_span(self.chosen, artifact.profile())
        {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                tower_not_spanned(&name, artifact.profile(), self.chosen),
            ));
        }
        if let Some(card) = cards.last()
            && crate::backend::tower_on_the_last_card(self.chosen, artifact.profile())
        {
            self.tower_on(*card);
        }
        let vision = artifact
            .vision()
            .map_err(|refusal| io::Error::other(format!("--mmproj {name}: {refusal}")))?;
        let arena = artifact
            .manifest
            .spans
            .iter()
            .fold(0_u64, |sum, span| sum.saturating_add(span.length));
        // **The working set the backend answers for the tower** (before any load): group 24's beside the manifest and the
        // resident metadata it names (ABI 57 and 58), the bytes it holds on the card and in host memory and the weights it
        // uploads (zero weights keep the manifest's arena). The pool and the regions stay the host's policy.
        let shape = artifact
            .load_snapshot()
            .map_err(|refusal| io::Error::other(format!("--mmproj {name}: {refusal}")))?
            .shape;
        let beside = resident_artifacts!(&artifact)
            .map_err(|refusal| io::Error::other(format!("--mmproj {name}: {refusal}")))?;
        let working = self
            .tower_window(
                self.tower_card_or_loading(),
                (&shape, artifact.profile()),
                beside.borrowed(),
            )
            .map_err(|error| io::Error::new(error.kind(), format!("--mmproj {name}: {error}")))?
            .filter(|working| working.bytes > 0)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!(
                        "--mmproj {name}: the `{}` backend answers no working set for the tower `{}`, so its room \
                         cannot be kept",
                        self.chosen.as_str(),
                        artifact.profile()
                    ),
                )
            })?;
        let sizing = crate::backend::tower_sizing(
            self.chosen,
            crate::backend::weights_the_backend_answered(&working).unwrap_or(arena),
            (u64::from(vision.max_rows), u64::from(vision.projection)),
            crate::backend::TowerWindow::of(&working),
            crate::backend::tower_pool_images(artifact.profile()),
        );
        self.tower_plan.set(Some(sizing));
        Ok(PlannedTower {
            artifact,
            file,
            name,
        })
    }

    /// **Whether the backend declares `predicate` on the card `ordinal` names** (the tower's),
    /// read through a backend and a device opened for the question and given back before the answer.
    fn declares_on_card(
        &self,
        ordinal: u64,
        predicate: tenta_serving::plugin::CapabilityPredicate,
    ) -> io::Result<bool> {
        self.on_card(ordinal, |device| {
            Ok(self
                .execution
                .capabilities(device)
                .is_ok_and(|blob| blob.predicates & (1 << predicate.bit()) != 0))
        })
    }

    /// **The working set the backend answers for a vision tower's `shape` on the card `ordinal`
    /// names, before the tower is loaded** (TF-P02-136): for one seat over the shape's window (its
    /// most patches), group 24's `plan_working_set_bytes` under the load plan `beside` the tower's
    /// encoded manifest and resident metadata under their addresses (ABI 57 and 58; no plan
    /// kept, a test, asks nothing). `None` where the backend does not answer the question
    /// ([`no_disk_tier`]'s refusals: an absent word, `INVALID`, `UNSUPPORTED`), which stops the
    /// plan by name; any other failure (a busy, draining or lost device) stops the plan with
    /// what it was.
    fn tower_window(
        &self,
        ordinal: u64,
        (shape, profile): (&ModelShapeRepr, &str),
        beside: ResidentArtifactsRef<'_>,
    ) -> io::Result<Option<tenta_serving::plugin::WorkingSetRepr>> {
        self.side_working_set(
            ordinal,
            (shape, 1),
            beside,
            crate::precision::load_plan(),
            (profile, "sizing the vision tower's working set", true),
        )
    }

    /// **The working set the backend answers for a Whisper model at `seats` seats, before it is
    /// loaded** (the coordinator's item of 2026-11-18: the speech road did no placement): group 24's
    /// `plan_working_set_bytes` beside its encoded manifest and resident metadata (ABI 57 and 58),
    /// under the load plan, on the loading card; `None` where the backend answers nothing (no plan
    /// kept, or [`no_disk_tier`]'s refusals), any other failure stopping the start.
    pub(crate) fn whisper_working_set(
        &self,
        artifact: &tenta_serving::whisper_artifact::WhisperArtifact,
        seats: u32,
    ) -> io::Result<Option<tenta_serving::plugin::WorkingSetRepr>> {
        let artifacts = resident_artifacts!(artifact).map_err(|refusal| {
            io::Error::other(format!("the speech model's manifest: {refusal}"))
        })?;
        let shape = artifact
            .load_snapshot()
            .map_err(|refusal| io::Error::other(refusal.to_string()))?
            .shape;
        self.side_working_set(
            self.loading_card(),
            (&shape, u64::from(seats)),
            artifacts.borrowed(),
            crate::precision::load_plan(),
            (
                tenta_serving::whisper_artifact::WHISPER_PROFILE,
                "sizing the speech model's working set",
                true,
            ),
        )
    }

    /// **The working set the backend answers for VoxCPM2 at `seats` seats, before it is loaded** (the review of the
    /// GB10's round-speed series, its High 4: the pool was cut from the ceiling less the weights alone): group 24's
    /// `plan_working_set_bytes` beside its encoded manifest and resident metadata (ABI 57 and 58), under the load plan
    /// with its pool the one budget it is (VoxCPM2's seats are records of `P`), on the loading card; `None` where the
    /// backend answers nothing (no plan kept, or [`no_disk_tier`]'s refusals), any other failure stopping the start.
    pub(crate) fn voxcpm2_working_set(
        &self,
        artifact: &tenta_serving::voxcpm2_artifact::VoxArtifact,
        seats: u32,
    ) -> io::Result<Option<tenta_serving::plugin::WorkingSetRepr>> {
        let artifacts = resident_artifacts!(artifact)
            .map_err(|refusal| io::Error::other(format!("the VoxCPM2 manifest: {refusal}")))?;
        let shape = artifact
            .load_snapshot()
            .map_err(|refusal| io::Error::other(refusal.to_string()))?
            .shape;
        self.side_working_set(
            self.loading_card(),
            (&shape, u64::from(seats)),
            artifacts.borrowed(),
            crate::precision::load_plan(),
            (
                tenta_serving::voxcpm2_artifact::VOXCPM2_PROFILE_NAME,
                "sizing VoxCPM2's working set",
                false,
            ),
        )
    }

    /// [`Self::tower_window`]'s, [`Self::whisper_working_set`]'s and [`Self::voxcpm2_working_set`]'s
    /// question: for `seats` seats over the shape's window, group 24's `plan_working_set_bytes`
    /// beside the side model's manifest and metadata under the served model's load `plan`
    /// ([`crate::precision::side_load_plan`]), in the side model's own pool where `own_pool`
    /// says so; `None` where no plan is kept or the backend does not answer it.
    fn side_working_set(
        &self,
        ordinal: u64,
        (shape, seats): (&ModelShapeRepr, u64),
        (manifest, metadata): ResidentArtifactsRef<'_>,
        plan: Option<&[tenta_serving::plugin::PrecisionRoleRepr]>,
        (profile, doing, own_pool): (&str, &str, bool),
    ) -> io::Result<Option<tenta_serving::plugin::WorkingSetRepr>> {
        let Some(plan) = plan else {
            return Ok(None);
        };
        self.on_card(ordinal, |device| {
            // priced under the plan its load asks for, in its own pool where it keeps one
            let plan = crate::precision::side_load_plan(plan, profile, own_pool);
            let asked = self.execution.plan_working_set(
                device,
                shape,
                Some(manifest),
                Some(metadata),
                seats,
                shape.context,
                &plan,
            );
            match asked {
                Ok(working) => Ok(Some(working)),
                Err(refusal) if no_disk_tier(&refusal) => Ok(None),
                Err(refusal) => Err(refused(doing, &refusal)),
            }
        })
    }

    /// **`ask` on a device of the card `ordinal` names**, through a backend and a device opened
    /// for the question and given back before the answer.
    /// **[`Self::on_card`] over several cards at once**, opened in order under one backend and closed after `ask`.
    fn on_cards<T>(
        &self,
        ordinals: &[u64],
        ask: impl FnOnce(&[DeviceFront]) -> io::Result<T>,
    ) -> io::Result<T> {
        let backend = self
            .execution
            .create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: 1,
                security: SECURITY,
            })
            .map_err(|refusal| refused("creating the backend", &refusal))?;
        let mut devices = Vec::with_capacity(ordinals.len());
        let mut opened = Ok(());
        for ordinal in ordinals {
            match self.execution.open_device(&backend, *ordinal, SECURITY) {
                Ok(device) => devices.push(device),
                Err(refusal) => {
                    opened = Err(refused("opening the device", &refusal));
                    break;
                }
            }
        }
        let answered = opened.and_then(|()| ask(&devices));
        let mut closed = Ok(());
        for device in devices.iter().rev() {
            if let Err(refusal) = self.execution.close_device(device) {
                closed = Err(refused("closing the device", &refusal));
            }
        }
        let destroyed = self
            .execution
            .destroy(&backend)
            .map_err(|refusal| refused("destroying the backend", &refusal));
        answered.and_then(|answer| closed.and_then(|()| destroyed.map(|()| answer)))
    }

    fn on_card<T>(
        &self,
        ordinal: u64,
        ask: impl FnOnce(&DeviceFront) -> io::Result<T>,
    ) -> io::Result<T> {
        let backend = self
            .execution
            .create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: 1,
                security: SECURITY,
            })
            .map_err(|refusal| refused("creating the backend", &refusal))?;
        let answered = self
            .execution
            .open_device(&backend, ordinal, SECURITY)
            .map_err(|refusal| refused("opening the device", &refusal))
            .and_then(|device| {
                let answer = ask(&device);
                let closed = self
                    .execution
                    .close_device(&device)
                    .map_err(|refusal| refused("closing the device", &refusal));
                answer.and_then(|answer| closed.map(|()| answer))
            });
        let destroyed = self
            .execution
            .destroy(&backend)
            .map_err(|refusal| refused("destroying the backend", &refusal));
        answered.and_then(|answer| destroyed.map(|()| answer))
    }

    /// **Loads the planned vision tower on its own source row, before the text model is sealed**
    /// (TF-P02-136, ADR-0065 §1): the artifact's chunks written through the same begin, write and
    /// seal words every model takes, under its file's profile, with `seats` seats — one a slot
    /// of the text model, `attach_tower` pairing seat `s` with seat `s` — each window up to the
    /// block's most patches (the shape's context), as the backends' own tower tests load it. The
    /// tower is then no longer counted as held: the card holds it. A refusal gives the row back
    /// and stops the command, and prints the one `tenta vision_tower=` line otherwise.
    pub(crate) fn load_tower(
        &self,
        sources: &OriginalCommandSources,
        planned: PlannedTower,
        seats: u32,
    ) -> io::Result<HeldTower> {
        let PlannedTower {
            artifact,
            file,
            name,
        } = planned;
        let refusal = |what: String| io::Error::other(format!("--mmproj {name}: {what}"));
        let started = std::time::Instant::now();
        let reader = tenta_serving::image_input::ImageReader::of_tower(&artifact)
            .map_err(|error| refusal(error.to_string()))?;
        let slot = sources
            .tower_slot()
            .ok_or_else(|| refusal("the command reserved no source row for it".to_owned()))?;
        let opened = self
            .sources
            .borrow_mut()
            .as_mut()
            .ok_or_else(|| io::Error::other("the original source parent is not published"))
            .and_then(|published| published.take(slot))
            .map_err(|error| refusal(format!("the tower's source row: {error}")))?;
        let sizing = self.tower_plan.take();
        let planned_bytes = sizing.map_or((0, 0), |sizing| sizing.at(u64::from(seats)));
        // A backend that draws its image rows from one pool is told its size; the others keep the
        // whole-pool default their regions are cut from.
        let pool_rows = sizing.map_or(0, |sizing| sizing.pool_rows);
        let free_before = self
            .execution
            .placement_capabilities(&opened.device)
            .map(|report| report.device_free)
            .ok();
        // **the tower's load is held to host memory before it begins** where its backend stages it there
        // ([`crate::backend::tower_load_stage_bytes`], [`crate::memory_ceiling::LoadPeak`]): read from the host itself, no
        // placement report sees a backend's heap
        let span = artifact
            .manifest
            .tensors
            .iter()
            .filter(|tensor| tensor.span == 0)
            .fold(0_u64, |sum, tensor| sum.saturating_add(tensor.length));
        let (_, host_stage) = crate::backend::tower_load_stage_bytes(self.chosen, span);
        if host_stage > 0
            && let Some(available) = crate::backend::host_available_for_a_load()
        {
            let on_host = crate::memory_ceiling::LoadPeak {
                stage: host_stage,
                steady: 0,
                drafter_attach: 0,
                backed: 0,
                room: available,
            };
            detail!(
                "{}",
                on_host.line(
                    "host",
                    &name,
                    ram_past_ceiling(crate::memory_ceiling::ram())
                )
            );
            // named, never refused: the host's heap is pageable
            if let Some(warning) = on_host.host_warning("host", &name) {
                println!("{warning}");
            }
        }
        let manifest = artifact
            .manifest
            .encode()
            .map_err(|error| refusal(format!("encoding the tower manifest: {error}")))?;
        let address = artifact
            .manifest
            .content_address()
            .map_err(|error| refusal(format!("addressing the tower manifest: {error}")))?;
        let versions = artifact
            .pinned_versions()
            .map_err(|error| refusal(error.to_string()))?;
        let load = LoadArtifact {
            hash: ContentHashRepr::of(&address)
                .map_err(|error| refusal(format!("the tower manifest's hash: {error}")))?,
            snapshot: artifact
                .load_snapshot()
                .map_err(|error| refusal(error.to_string()))?,
            destinations: destination_encodings(
                artifact
                    .manifest
                    .tensors
                    .iter()
                    .map(|tensor| tensor.encoding),
            ),
            manifest,
        };
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: if pool_rows == 0 {
                WorkspacePolicyRepr::POOL_WHOLE
            } else {
                WorkspacePolicyRepr::POOL_POSITIONS
            },
            pool_reserved: 0,
            pool_value: pool_rows,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats,
            seats_reserved: 0,
            selected_context: artifact.metadata.shape.context as u64,
            prefill_chunk_tokens: 64,
        };
        let vocabulary = u32::try_from(artifact.metadata.shape.vocabulary)
            .map_err(|_| refusal("the tower's row width does not fit".to_owned()))?;
        let mut body = slot.borrow_original_mut()?;
        let session = PluginSession::over_fronts(
            self.chosen,
            &mut body.publication,
            self.execution.clone(),
            Rc::clone(&self.port),
            opened,
            &load,
            &policy,
            None,
            None,
            |write| {
                artifact
                    .for_each_chunk(&file, |component, offset, bytes, hash| {
                        write(LoadChunk {
                            component,
                            offset,
                            bytes,
                            hash: ContentHashRepr::of(&hash).map_err(|refusal| {
                                ServingRefusal::ExecutorRefused {
                                    subject: "a vision tower chunk's hash",
                                    reason: refusal.to_string(),
                                }
                            })?,
                        })
                        .map_err(|error| {
                            ServingRefusal::ExecutorRefused {
                                subject: "a vision tower chunk",
                                reason: error.to_string(),
                            }
                        })
                    })
                    .map_err(|refusal| io::Error::other(refusal.to_string()))
            },
            vocabulary,
            None,
            Rc::clone(&self.registration),
        )
        .map_err(|error| {
            refusal(format!(
                "the tower was not loaded under {} on the `{}` backend: {error}",
                artifact.profile(),
                self.chosen.as_str()
            ))
        })?;
        drop(body);
        drop(file);
        // **The region a seat holds, as the backend answers it** (ABI 31 `get_cross_region`): a
        // tower that answers no image region is no tower this server can pair.
        let binding = session.sealed.binding;
        let region = session
            .execution
            .get_cross_region(&tenta_serving::plugin::SeatContextRepr {
                struct_size: std::mem::size_of::<tenta_serving::plugin::SeatContextRepr>(),
                security: SECURITY,
                device_incarnation: binding.device_incarnation,
                model: binding.model,
                workspace: binding.workspace,
                slot: 0,
                waiting: 0,
            })
            .map_err(|error| refusal(format!("asking the tower's seat region: {error}")))?;
        if region.needs_cross != 1 || region.cross_positions == 0 {
            return Err(refusal(
                "the backend's tower answers no image region for its seats".to_owned(),
            ));
        }
        let measured = free_before.and_then(|before| {
            self.execution
                .placement_capabilities(&session.device)
                .ok()
                .map(|report| before.saturating_sub(report.device_free))
        });
        // **a named part of its card's `vram_parts` line** (the memory contract's C6): the bytes the plan counted for its
        // load, beside what the card holds; the CPU's device is read from its models' ledgers, so the tower's own is noted
        let card = self.tower_card_or_loading();
        let not_yet = sizing.map_or(0, |sizing| sizing.not_at_the_load);
        crate::memory_ceiling::note_tower_part(card, planned_bytes.0.saturating_sub(not_yet));
        if self.chosen == crate::backend::Backend::Cpu {
            crate::memory_ceiling::note_tower_held(card, session.placement_ledger()?.on_card_total);
        }
        detail!(
            "{}",
            tower_line(
                (&name, artifact.profile()),
                card,
                seats,
                (region.cross_positions, region.bytes),
                (
                    planned_bytes.0,
                    planned_bytes.1,
                    sizing.map_or(0, |sizing| sizing.pictures)
                ),
                measured,
                started.elapsed().as_secs_f64(),
            )
        );
        Ok(HeldTower {
            session: Box::new(session),
            versions,
            seats,
            name,
            reader,
        })
    }

    /// **Loads a Piper voice as a resident `piper-vits` model** (TF-P02-082, ADR-0016 amendment of
    /// 2026-11-01): the artifact's metadata and constants written through the same begin, write and
    /// seal words every model takes. The row is the command's only one, so a process that serves a
    /// voice serves no text model.
    pub(crate) fn load_voice(
        &self,
        artifact: &tenta_serving::piper_artifact::VoiceArtifact,
    ) -> io::Result<PluginSession> {
        let slot: SourceBody = Rc::new(OriginalPreparedSourceSlot::prepare(
            0,
            tenta_serving::moe_artifact::RoutedEngine::Declared,
            tenta_serving::products::ProductTable::of_backend(
                tenta_serving::graph::AMD_REALIZATION_ID,
                tenta_serving::producer::WeightBridges::NONE,
            ),
        ));
        let startup = self
            .startup
            .borrow_mut()
            .take()
            .ok_or_else(|| io::Error::other("the original startup construction is absent"))?;
        let published = PublishedSources::publish(
            &self.execution,
            &self.port,
            self.ordinal.get(),
            &[],
            startup,
            std::slice::from_ref(&slot),
        )
        .map_err(|refusal| refusal.error)?;
        *self.sources.borrow_mut() = Some(published);
        let opened = self
            .sources
            .borrow_mut()
            .as_mut()
            .ok_or_else(|| io::Error::other("the speech source parent is not published"))?
            .take(&slot)?;
        let manifest = artifact
            .manifest
            .encode()
            .map_err(|error| io::Error::other(format!("encoding the speech manifest: {error}")))?;
        let address = artifact.manifest.content_address().map_err(|error| {
            io::Error::other(format!("addressing the speech manifest: {error}"))
        })?;
        let load = LoadArtifact {
            hash: ContentHashRepr::of(&address)
                .map_err(|refusal| refused("the speech manifest's hash", &refusal))?,
            snapshot: artifact
                .load_snapshot()
                .map_err(|refusal| io::Error::other(refusal.to_string()))?,
            destinations: destination_encodings(
                artifact
                    .manifest
                    .tensors
                    .iter()
                    .map(|tensor| tensor.encoding),
            ),
            manifest,
        };
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
            pool_reserved: 0,
            pool_value: 0,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 1,
            seats_reserved: 0,
            selected_context: artifact.metadata.shape.context as u64,
            prefill_chunk_tokens: 64,
        };
        let vocabulary = u32::try_from(artifact.metadata.shape.vocabulary)
            .map_err(|_| io::Error::other("the speech vocabulary does not fit"))?;
        let mut body = slot.borrow_original_mut()?;
        let session = PluginSession::over_fronts(
            self.chosen,
            &mut body.publication,
            self.execution.clone(),
            Rc::clone(&self.port),
            opened,
            &load,
            &policy,
            None,
            None,
            |write| {
                artifact
                    .for_each_chunk(|component, offset, bytes, hash| {
                        write(LoadChunk {
                            component,
                            offset,
                            bytes,
                            hash: ContentHashRepr::of(&hash).map_err(|refusal| {
                                ServingRefusal::ExecutorRefused {
                                    subject: "a speech chunk's hash",
                                    reason: refusal.to_string(),
                                }
                            })?,
                        })
                        .map_err(|error| {
                            ServingRefusal::ExecutorRefused {
                                subject: "a speech chunk",
                                reason: error.to_string(),
                            }
                        })
                    })
                    .map_err(|refusal| io::Error::other(refusal.to_string()))
            },
            vocabulary,
            None,
            Rc::clone(&self.registration),
        )?;
        drop(body);
        Ok(session)
    }

    /// **Opens the one device a graph server's models share, under the command's source parent**
    /// (S4d E1, E6). Takes the command's startup construction, as [`Self::publish_sources`] does
    /// for a text server; a process does one or the other.
    pub(crate) fn open_graph_device(&self) -> io::Result<GraphDevice> {
        let startup = self
            .startup
            .borrow_mut()
            .take()
            .ok_or_else(|| io::Error::other("the original startup construction is absent"))?;
        let parent =
            tenta_serving::plugin::OriginalSourceParentConstruction::holding(startup, vec![()])
                .complete_unenforced(&self.port)
                .map_err(|construction| {
                    io::Error::other(format!(
                        "the graph source parent was refused: {:?} (gate {:?}, row {:?})",
                        construction.cause(),
                        construction.gate_cause(),
                        construction.row_cause()
                    ))
                })?;
        let backend = self
            .execution
            .create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: 1,
                security: SECURITY,
            })
            .map_err(|refusal| refused("creating the backend", &refusal))?;
        let card = self.ordinal.get();
        let device = match self.execution.open_device(&backend, card, SECURITY) {
            Ok(device) => device,
            Err(refusal) => {
                if let Err(destroyed) = self.execution.destroy(&backend) {
                    eprintln!(
                        "tenta graph warning: the backend kept a backend whose device did not \
                         open: {destroyed}"
                    );
                }
                return Err(refused("opening the device", &refusal));
            }
        };
        // From here every refusal closes what was opened, through the drop.
        let mut graph = GraphDevice {
            execution: self.execution.clone(),
            port: Rc::clone(&self.port),
            parent,
            opened: Some((backend, device)),
            card,
            admitted: false,
        };
        let device = graph.device()?;
        graph
            .parent
            .install_device(&graph.port, device)
            .map_err(|refusal| refused("installing the source parent on the device", &refusal))?;
        graph
            .parent
            .publish(&graph.port, &[device])
            .map_err(|refusal| refused("publishing the source parent", &refusal))?;
        graph
            .parent
            .admit_row(0, &graph.port, device, SECURITY)
            .map_err(|refusal| refused("admitting the graph source row", &refusal))?;
        graph.admitted = true;
        Ok(graph)
    }

    /// **Holds a target model's load to its device's room before it begins** ([`crate::memory_ceiling::LoadPeak`], the
    /// coordinator's ruling of 2026-11-19), **only where its backend stages** ([`crate::backend::target_load_stage_bytes`];
    /// a row of `(0, 0)` is an untouched road: no reading, no line, no refusal).
    ///
    /// - **A stage on the card** (a card whose memory is the host's: one card, never a span): the stage beside what the
    ///   card holds now and what this load keeps there under its plan ([`steady_on_card`]), at the end of its seal and
    ///   at its drafter's attach, against what the card had available at the server's start less its headroom. Prints
    ///   `tenta load_peak=card ..`, charges nothing, and refuses the start by name past the room. A pool the backend
    ///   allocates at the seal is not in the instant (it is not priced a card here; one byte budget's is mapped on
    ///   demand).
    /// - **A stage in host memory** (a discrete card): no plugin word; the stage against the host's own available
    ///   memory, printed, and named where it is past it, **never refused** (the heap is pageable).
    ///
    /// Answers what [`Self::note_load_seen`] reads the load's leavings against; `None` where nothing is staged or the
    /// card could not be read.
    pub(crate) fn admit_load_peak(
        &self,
        name: &str,
        source: &Rc<OriginalPreparedSourceSlot>,
        plan: &WorkspacePlan,
        drafter: Option<&HeldDrafter>,
    ) -> io::Result<Option<LoadSeen>> {
        let artifact = {
            let body = source.borrow_original()?;
            body.ready()
                .map(Rc::clone)
                .ok_or_else(|| io::Error::other("the original prepared source is absent"))?
        };
        let card = self.loading_card();
        let (card_stage, host_stage) = crate::backend::target_load_stage_bytes(
            self.chosen,
            artifact.resident_weight_bytes(),
            card,
            plan.span.is_some(),
        );
        // **a backend that stages nothing is not checked at all** (the review of fb0342a71, High 1)
        if card_stage == 0 && host_stage == 0 {
            return Ok(None);
        }
        // armed: this load's seal reads the host's memory at its last chunk (a load that stages nothing reads none)
        HOST_AFTER_CHUNKS.store(HOST_READING_WANTED, std::sync::atomic::Ordering::Relaxed);
        let host_before = crate::backend::host_available_for_a_load();
        // **the stage's side as the line says it**: a discrete card's arena is host memory unless the card holds it
        // twice, where the backend keeps it on the card (the review of 95572f781: the line said `host` for a small
        // model whose arena never left the card, and could warn of host memory it did not take)
        let host_side = "host-or-card";
        if card_stage == 0 {
            // a discrete card: the host's own reading, a line and at most a warning
            if let Some(available) = host_before {
                let on_host = crate::memory_ceiling::LoadPeak {
                    stage: host_stage,
                    steady: 0,
                    drafter_attach: 0,
                    backed: 0,
                    room: available,
                };
                detail!(
                    "{}",
                    on_host.line(
                        host_side,
                        name,
                        ram_past_ceiling(crate::memory_ceiling::ram())
                    )
                );
                if let Some(warning) = on_host.host_warning(host_side, name) {
                    println!("{warning}");
                }
            }
            return Ok(Some(LoadSeen {
                card: None,
                host_stage,
                card_stage: 0,
                host_before,
            }));
        }
        // a stage on the card is a unified card's, which is one card: a span is priced nowhere here
        if plan.span.is_some() {
            return Ok(None);
        }
        let Ok(encodings) = crate::backend::declared_cache_encodings(self.chosen) else {
            return Ok(None);
        };
        let (manifest, hash) = artifact.manifest();
        let question: PlacementQuestion<'_> = (
            name,
            artifact.shape(),
            u64::from(plan.seats),
            plan.context,
            manifest,
            hash,
            artifact.metadata(),
        );
        // a card that cannot be read now plans no peak: the load's own refusal stands
        let Ok(reports) = self.placement_reports(&[question], encodings) else {
            return Ok(None);
        };
        let Some((_, working)) = reports.models.first() else {
            return Ok(None);
        };
        let headroom = reports.capabilities.driver_headroom;
        let steady = steady_on_card(
            crate::backend::weights_held_on_card(&artifact, working),
            plan.weights_on_card,
            working.bytes.max(working.budgeted),
        );
        let ceiling = self.ceiling_on(card);
        // **with no ceiling the drafter is in the room already** (the review of 95572f781: `run`, `bench` and `gate`
        // hold the instant to the report's free memory, which is net of the planned drafter, its image included, so
        // adding its plan again at the attach refused a one-shot within 5 to 7 GB of the room though it fit)
        let drafter_attach = if ceiling.is_some() {
            drafter.map_or(0, HeldDrafter::card_planned)
        } else {
            0
        };
        // under a ceiling: what the card had at the start, and what the server holds there now; with none, what is free now
        let (backed, room) = ceiling.map_or(
            (0, reports.capabilities.device_free.saturating_sub(headroom)),
            |(_, _, started, _, held)| (held, started.saturating_sub(headroom)),
        );
        let on_card = crate::memory_ceiling::LoadPeak {
            stage: card_stage,
            steady,
            drafter_attach,
            backed,
            room,
        };
        detail!(
            "{}",
            on_card.line("card", name, card_past_ceiling(ceiling, headroom))
        );
        if let Some(refusal) = on_card.refusal("card", name) {
            return Err(io::Error::new(io::ErrorKind::OutOfMemory, refusal));
        }
        Ok(ceiling.map(|(_, _, _, _, held)| LoadSeen {
            card: Some((held, steady)),
            host_stage: 0,
            card_stage,
            host_before,
        }))
    }

    /// **What a load left, beside what was planned** (`tenta load_peak model=.. stage=.. ..`, LOG CHANGE;
    /// [`load_seen_words`]): for a stage in host memory, the host's available memory read when the last chunk was
    /// written and again now; for a stage on the card, the server's holding on that card read again once the model is
    /// sealed and its drafter attached. It refuses nothing: the post-load check holds the card to its ceiling.
    pub(crate) fn note_load_seen(&self, name: &str, seen: Option<LoadSeen>, drafter_attach: u64) {
        let Some(before) = seen else {
            return;
        };
        // read once, and disarmed: the next load's seal reads nothing unless it is armed again
        let after_chunks = HOST_AFTER_CHUNKS.swap(u64::MAX, std::sync::atomic::Ordering::Relaxed);
        let after_chunks = (after_chunks < HOST_READING_WANTED).then_some(after_chunks);
        let taken = before.card.and_then(|(held_before, _)| {
            let encodings = crate::backend::declared_cache_encodings(self.chosen).ok()?;
            self.placement_reports(&[], encodings).ok()?;
            let (_, _, _, _, held) = self.ceiling_on(self.loading_card())?;
            Some(held.saturating_sub(held_before))
        });
        detail!(
            "tenta load_peak model={name} {}",
            load_seen_words(
                &before,
                (after_chunks, crate::backend::host_available_for_a_load()),
                taken,
                drafter_attach,
            )
        );
    }

    /// **Seals one admitted model into a workspace of its own on this host's card.**
    ///
    /// A refusal here leaves every model already sealed on this host exactly as it was: the load
    /// that failed is aborted through its own session and nothing else is named.
    pub(crate) fn seal(
        &self,
        source: Rc<OriginalPreparedSourceSlot>,
        plan: &WorkspacePlan,
    ) -> io::Result<PluginSession> {
        let policy = plan.policy()?;
        let admitted = {
            let body = source.borrow_original()?;
            body.ready()
                .map(Rc::clone)
                .ok_or_else(|| io::Error::other("the original prepared source is absent"))?
        };
        let model = admitted
            .source
            .model()
            .map(Rc::clone)
            .ok_or_else(|| io::Error::other("the original prepared model is absent"))?;
        let produced = admitted
            .source
            .produced()
            .ok_or_else(|| io::Error::other("the original produced manifest is absent"))?;
        let opened = self
            .sources
            .borrow_mut()
            .as_mut()
            .ok_or_else(|| io::Error::other("the original source parent is not published"))?
            .take(&source)?;
        let mut body = source.borrow_original_mut()?;
        let mut session = PluginSession::over_fronts(
            self.chosen,
            &mut body.publication,
            self.execution.clone(),
            Rc::clone(&self.port),
            opened,
            &admitted.artifact,
            &policy,
            plan.tiers.as_ref(),
            plan.span.as_ref(),
            |write| {
                produced
                    .upload(&model, |chunk| -> Result<(), LoadFailure> {
                        write(LoadChunk {
                            component: chunk.component,
                            offset: chunk.offset,
                            bytes: chunk.bytes,
                            hash: ContentHashRepr::of(&chunk.hash).map_err(|refusal| {
                                LoadFailure(refused("a chunk's hash", &refusal))
                            })?,
                        })
                        .map_err(LoadFailure)
                    })
                    .map(|_| ())
                    .map_err(|failure| failure.0)?;
                // **the host's memory when the last chunk is written**, before the seal: what the load staged in
                // host memory still stands ([`Self::note_load_seen`]); the host's own reading, no plugin word
                if HOST_AFTER_CHUNKS.load(std::sync::atomic::Ordering::Relaxed)
                    == HOST_READING_WANTED
                    && let Some(available) = crate::backend::host_available_for_a_load()
                {
                    HOST_AFTER_CHUNKS.store(available, std::sync::atomic::Ordering::Relaxed);
                }
                Ok(())
            },
            admitted.vocabulary,
            Some(Rc::clone(&model)),
            Rc::clone(&self.registration),
        )?;
        if let Some(cause) = source.first_borrow_cause.get() {
            body.pending_session = Some(session);
            return Err(io::Error::other(format!(
                "the original source slot refused during publication: {cause:?}"
            )));
        }
        drop(body);
        session.source = Some(source);
        // **what a block costs, for the executor's readings of a shortfall in bytes** (the coordinator's ruling of
        // 2026-11-19): the plan's own figures under the cache pair the sealed model really runs (its effective plan,
        // [`effective_cache_pair`]: a backend may answer a preferred cache role with another encoding), asked here at
        // the seal ([`pool_block_bytes`]); a word that does not answer leaves the figure unknown. **A read of the
        // effective plan that fenced the session ends the seal by name**: dropped here, that refusal was first said
        // by a later word as "the backend lifecycle is poisoned" (the 3090's start of 2026-11-24, a plan the host's
        // own admission refused); nothing answers on a fenced session, so nothing that served before is refused
        let effective = match session.precision_plan() {
            Ok(plan) => plan,
            Err(refusal) if self.execution.terminally_fenced() => return Err(refusal),
            Err(_) => None,
        };
        let one_layer = crate::backend::declared_cache_encodings(self.chosen)
            .ok()
            .map(|declared| effective_cache_pair(effective.as_deref(), declared))
            .and_then(|(keys, values)| {
                self.execution
                    .kv_block_bytes(
                        &session.device,
                        &admitted.artifact.snapshot.shape,
                        keys,
                        values,
                    )
                    .ok()
            })
            .map(|block| {
                (
                    block
                        .key_bytes_per_block
                        .saturating_add(block.value_bytes_per_block),
                    block.cache_layers,
                )
            });
        let ranks: Option<Vec<u64>> = plan
            .span
            .as_ref()
            .and_then(|span| span.tensor.as_ref())
            .map(|ranks| {
                ranks
                    .iter()
                    .map(|rank| rank.cache_bytes_per_block)
                    .collect()
            });
        let stages = plan
            .span
            .as_ref()
            .filter(|span| span.tensor.is_none())
            .map(|span| span.stage_cached.as_slice());
        // **a sliced group counts its pool in its table's blocks of `16 · s` positions** (ADR-0049 amendment of
        // 2026-12-12): a rank's `cache_bytes_per_block` is its share of the device's block, so a table block costs `s`
        // of them
        // (the shared rule over the wire's shape, as the placement reads it: `slots::table_block_positions`)
        let slices = ranks.as_ref().map_or(1, |ranks| {
            tenta_serving::slots::table_slices(&admitted.artifact.snapshot.shape, ranks.len())
        });
        let scaled: Option<Vec<u64>> = ranks.as_ref().map(|ranks| {
            ranks
                .iter()
                .map(|bytes| bytes.saturating_mul(slices as u64))
                .collect()
        });
        session.table_block = if slices > 1 {
            self.execution
                .placement_capabilities(&session.device)
                .ok()
                .and_then(|capabilities| usize::try_from(capabilities.block_positions).ok())
                .map(|block| block * slices)
        } else {
            None
        };
        session.kv_block_bytes = pool_block_bytes(scaled.as_deref(), stages, one_layer);
        session.kv_block_bytes_by_card =
            pool_block_bytes_by_card(scaled.as_deref(), stages, one_layer);
        session.member_relay = plan
            .span
            .as_ref()
            .and_then(|span| span.member.as_ref())
            .map(|member| Rc::clone(&member._relay));
        Ok(session)
    }
}

impl PluginSession {
    /// The backend this session's model was sealed on.
    pub(crate) const fn chosen_backend(&self) -> crate::backend::Backend {
        self.chosen
    }

    /// **The load itself, over any model port**: create the backend, open device `ordinal`, begin
    /// the load under `policy`, hand `stream` a writer for every chunk, seal.
    ///
    /// A refused write ends the load with the refusal and names the write: the backend has
    /// poisoned the session, so nothing after it could seal.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn over_fronts(
        chosen: crate::backend::Backend,
        original: &mut OriginalPublicationBody,
        execution: ExecutionFront,
        port: Rc<ModelPort>,
        opened: OpenedSourceRow,
        artifact: &LoadArtifact,
        policy: &WorkspacePolicyRepr,
        // The weight tiers to set before the first write (ADR-0040), or `None`.
        tiers: Option<&tenta_serving::plugin::WeightTiersRepr>,
        // The cards the model is spanned across (ABI 21 group 23), or `None`.
        span: Option<&SpanPlan>,
        stream: impl FnOnce(&mut dyn FnMut(LoadChunk<'_>) -> io::Result<()>) -> io::Result<()>,
        vocabulary: u32,
        model: Option<Rc<AdmittedModel>>,
        registration: Rc<dyn std::any::Any>,
    ) -> io::Result<Self> {
        if original.entered
            || original.first_plugin_refusal.is_some()
            || original.first_io_refusal.is_some()
            || original.panic.is_some()
        {
            return Err(io::Error::other(
                "the original publication is fenced or already entered",
            ));
        }
        let OpenedSourceRow {
            parent,
            row,
            backend,
            device,
        } = opened;
        original.execution = Some(execution);
        original.port = Some(port);
        original.registration = Some(registration);
        original.backend = Some(backend);
        original.device = Some(device);
        original.entered = true;
        let sources = (parent.as_ref(), row);
        let outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> io::Result<Self> {
                let port = original
                    .port
                    .as_ref()
                    .ok_or_else(|| io::Error::other("the original port is absent"))?;
                let device = original
                    .device
                    .as_ref()
                    .ok_or_else(|| io::Error::other("the original device is absent"))?;
                // **The capability row first**, before any effect: every destination the manifest
                // names must be one the backend computes (ADR-0012 amendment).
                let capability = sourced(&parent, row, "asking the load capability", |source| {
                    load_capability(port, source, device, artifact.snapshot.profile)
                })?;
                admit_destinations(&capability, &artifact.destinations)?;
                let (load, workspace) =
                    sourced(&parent, row, "beginning the model load", |source| {
                        begin(port, source, device, artifact, policy)
                    })?
                    .split();
                original.load = Some(load);
                original.workspace = Some(workspace);
                let load = original
                    .load
                    .as_ref()
                    .ok_or_else(|| io::Error::other("the original load is absent"))?;
                let workspace = original
                    .workspace
                    .as_ref()
                    .ok_or_else(|| io::Error::other("the original workspace is absent"))?;
                if let Some(tiers) = tiers
                    && let Err(cause) =
                        sourced(&parent, row, "setting the load's weight tiers", |source| {
                            set_weight_tiers(port, source, load, tiers)
                        })
                {
                    // **An `invalid` always carries its reason** (ABI 42): the backend's record
                    // for this device is read before the abort overwrites it.
                    let cause = match original.execution.as_ref() {
                        Some(execution) => explain_refusal(execution, device, cause),
                        None => cause,
                    };
                    original.first_io_refusal = Some(cause);
                    original.abort_entered = true;
                    abort_the_load(port, sources, load, workspace, &mut original.abort_reply);
                    return Err(io::Error::other(
                        original
                            .first_io_refusal
                            .as_ref()
                            .ok_or_else(|| io::Error::other("the original tier cause is absent"))?
                            .to_string(),
                    ));
                }
                // **The load's own disk directory, before the first write** (ABI 66 group 46): told
                // exactly where the plan this load is sent asks for a key/value disk store (plan role
                // 21, `precision::kv_disk_directory`). A refusal aborts the load, as the tiers' does.
                if let Some(directory) = crate::precision::kv_disk_directory(
                    policy,
                    artifact.snapshot.profile.name().unwrap_or_default(),
                ) {
                    let told = directory
                        .to_str()
                        .ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidInput,
                                format!("the disk directory {} is not UTF-8", directory.display()),
                            )
                        })
                        .and_then(|text| {
                            tenta_serving::plugin::DiskDirectoryRepr::of(text).map_err(|refusal| {
                                io::Error::new(
                                    io::ErrorKind::InvalidInput,
                                    format!(
                                        "the disk directory {text} cannot cross the ABI: {refusal}"
                                    ),
                                )
                            })
                        })
                        .and_then(|repr| {
                            sourced(
                                &parent,
                                row,
                                "setting the load's disk directory",
                                |source| set_disk_directory(port, source, load, &repr),
                            )
                        });
                    if let Err(cause) = told {
                        let cause = match original.execution.as_ref() {
                            Some(execution) => explain_refusal(execution, device, cause),
                            None => cause,
                        };
                        original.first_io_refusal = Some(cause);
                        original.abort_entered = true;
                        abort_the_load(port, sources, load, workspace, &mut original.abort_reply);
                        return Err(io::Error::other(
                            original
                                .first_io_refusal
                                .as_ref()
                                .ok_or_else(|| {
                                    io::Error::other("the original directory cause is absent")
                                })?
                                .to_string(),
                        ));
                    }
                }
                // **The span, before the first write** (ABI 21 group 23): every later card opened
                // on this load's backend, then the stages declared. A refusal aborts the load and
                // closes what it opened.
                let mut peer_devices = Vec::new();
                if let Some(span) = span {
                    let spanned = (|| -> io::Result<()> {
                        let backend = original
                            .backend
                            .as_ref()
                            .ok_or_else(|| io::Error::other("the original backend is absent"))?;
                        let execution = original
                            .execution
                            .as_ref()
                            .ok_or_else(|| io::Error::other("the original execution is absent"))?;
                        for ordinal in &span.peers {
                            peer_devices.push(
                                execution.open_device(backend, *ordinal, SECURITY).map_err(
                                    |refusal| refused("opening a spanned stage's device", &refusal),
                                )?,
                            );
                        }
                        // **A member of a group across processes** (ABI 25 group 27): this
                        // process's cards its ranks, the others reached through its relay
                        if let Some(member) = span.member.as_ref() {
                            let ranks: Vec<&DeviceFront> =
                                std::iter::once(device).chain(peer_devices.iter()).collect();
                            return sourced(
                                &parent,
                                row,
                                "joining the load to a tensor-parallel group across processes",
                                |source| {
                                    join_tensor_group(port, source, load, &member.member, &ranks)
                                },
                            );
                        }
                        // **A tensor-parallel group** (ABI 23 group 25): every card a rank, in
                        // order, the loading card rank zero
                        if span.tensor.is_some() {
                            let pools = span.rank_pools.iter().copied().chain(std::iter::repeat(0));
                            let ranks: Vec<(&DeviceFront, u64)> = std::iter::once(device)
                                .chain(peer_devices.iter())
                                .zip(pools)
                                .collect();
                            return sourced(
                                &parent,
                                row,
                                "running the load as a tensor-parallel group",
                                |source| span_tensor(port, source, load, &ranks, policy),
                            );
                        }
                        let mut stages: Vec<(&DeviceFront, u32)> = Vec::new();
                        let mut devices = std::iter::once(device).chain(peer_devices.iter());
                        for end in &span.ends {
                            let stage_device = devices.next().ok_or_else(|| {
                                io::Error::other("a span of more stages than devices")
                            })?;
                            stages.push((stage_device, *end));
                        }
                        sourced(&parent, row, "spanning the load across devices", |source| {
                            span_model(port, source, load, &stages)
                        })
                    })();
                    if let Err(cause) = spanned {
                        original.first_io_refusal = Some(cause);
                        original.abort_entered = true;
                        abort_the_load(port, sources, load, workspace, &mut original.abort_reply);
                        if let Some(execution) = original.execution.as_ref() {
                            for peer in peer_devices.drain(..) {
                                let _ = execution.close_device(&peer);
                            }
                        }
                        return Err(io::Error::other(
                            original
                                .first_io_refusal
                                .as_ref()
                                .ok_or_else(|| {
                                    io::Error::other("the original span cause is absent")
                                })?
                                .to_string(),
                        ));
                    }
                }
                // **The plan, before the first write** (ABI 22 group 24): the one every load of this
                // process asks for, answered by the backend. A refusal aborts the load.
                if let Some(plan) = crate::precision::load_plan() {
                    let plan = crate::precision::plan_under(
                        plan,
                        policy,
                        artifact.snapshot.profile.name().unwrap_or_default(),
                    );
                    let execution = original
                        .execution
                        .as_ref()
                        .ok_or_else(|| io::Error::other("the original execution is absent"))?;
                    if let Err(cause) = plan_the_load(
                        execution,
                        device,
                        port,
                        (parent.as_ref(), row),
                        load,
                        &plan,
                        "model",
                    ) {
                        original.first_io_refusal = Some(cause);
                        original.abort_entered = true;
                        abort_the_load(port, sources, load, workspace, &mut original.abort_reply);
                        for peer in peer_devices.drain(..) {
                            let _ = execution.close_device(&peer);
                        }
                        return Err(io::Error::other(
                            original
                                .first_io_refusal
                                .as_ref()
                                .ok_or_else(|| {
                                    io::Error::other("the original plan cause is absent")
                                })?
                                .to_string(),
                        ));
                    }
                }
                let streamed = stream(&mut |chunk: LoadChunk<'_>| {
                    if let Some(cause) = original.first_io_refusal.as_ref() {
                        return Err(io::Error::other(cause.to_string()));
                    }
                    let Some(next) = original.writes_entered.checked_add(1) else {
                        original.first_io_refusal = Some(io::Error::other(
                            "the original write index is not representable",
                        ));
                        return Err(io::Error::other(
                            "the original write index is not representable",
                        ));
                    };
                    original.writes_entered = next;
                    // A refused write says why where the backend recorded it (ABI 42), as the
                    // seal does: the first weights write is where a backend cuts its engine.
                    let explained = original.execution.clone();
                    let outcome = sourced(&parent, row, "writing a model chunk", |source| {
                        write_chunk(port, source, load, &chunk).map_err(|error| match &explained {
                            Some(execution) => explain_refusal(execution, device, error),
                            None => error,
                        })
                    });
                    original.writes_returned = next;
                    match outcome {
                        Ok(()) => {
                            original.written += 1;
                            Ok(())
                        }
                        Err(cause) => {
                            if original.first_io_refusal.is_none() {
                                original.first_io_refusal = Some(cause);
                            }
                            if original.first_write_diagnostic.is_none() {
                                original.first_write_diagnostic = Some(io::Error::other(format!(
                                    "write {} (component {}, offset {}, {} bytes) was refused: {}",
                                    original.written,
                                    chunk.component,
                                    chunk.offset,
                                    chunk.bytes.len(),
                                    original.first_io_refusal.as_ref().ok_or_else(|| {
                                        io::Error::other("the original write cause is absent")
                                    })?
                                )));
                            }
                            Err(io::Error::other(
                                original
                                    .first_write_diagnostic
                                    .as_ref()
                                    .ok_or_else(|| {
                                        io::Error::other("the original write diagnostic is absent")
                                    })?
                                    .to_string(),
                            ))
                        }
                    }
                });
                let stream_refused = streamed.is_err();
                let sealed = match streamed.and_then(|()| {
                    if let Some(cause) = original.first_io_refusal.as_ref() {
                        return Err(io::Error::other(cause.to_string()));
                    }
                    original.seal_entered = true;
                    let explained = original.execution.clone();
                    sourced(&parent, row, "sealing the model", |source| {
                        seal(port, source, load, workspace).map_err(|error| match &explained {
                            Some(execution) => explain_refusal(execution, device, error),
                            None => error,
                        })
                    })
                }) {
                    Ok(sealed) => sealed,
                    Err(cause) => {
                        if original.first_io_refusal.is_none() {
                            original.first_io_refusal = Some(cause);
                        } else {
                            original.load_reply_refusal = Some(cause);
                        }
                        original.abort_entered = true;
                        abort_the_load(port, sources, load, workspace, &mut original.abort_reply);
                        let diagnostic = if stream_refused {
                            original
                                .first_write_diagnostic
                                .as_ref()
                                .or(original.first_io_refusal.as_ref())
                        } else {
                            original.first_io_refusal.as_ref()
                        };
                        return Err(io::Error::other(
                            diagnostic
                                .ok_or_else(|| {
                                    io::Error::other("the original load cause is absent")
                                })?
                                .to_string(),
                        ));
                    }
                };
                original.model_front = Some(sealed);
                let sealed = original
                    .model_front
                    .as_ref()
                    .ok_or_else(|| io::Error::other("the original sealed model is absent"))?;
                let binding = ModelBinding {
                    model: sealed.handle(),
                    workspace: workspace.handle(),
                    device_incarnation: sealed.retained_owner().device_incarnation(),
                };
                let parts = (
                    original.execution.take(),
                    original.backend.take(),
                    original.device.take(),
                    original.load.take(),
                    original.workspace.take(),
                    original.model_front.take(),
                    original.port.take(),
                    original.registration.take(),
                );
                match parts {
                    (
                        Some(execution),
                        Some(backend),
                        Some(device),
                        Some(load),
                        Some(workspace),
                        Some(front),
                        Some(port),
                        Some(registration),
                    ) => Ok(Self {
                        chosen,
                        source: None,
                        source_parent: Rc::clone(&parent),
                        source_row: row,
                        execution,
                        backend,
                        device,
                        sealed: Sealed {
                            _load: load,
                            workspace,
                            front,
                            binding,
                        },
                        model,
                        vocabulary,
                        seats: policy.seats.max(1),
                        prefix_store_budget: None,
                        snapshot_budget: None,
                        observer: None,
                        drafter: None,
                        peer_devices,
                        port,
                        registration,
                        member_relay: None,
                        leading_words: None,
                        attested_card: None,
                        tower: None,
                        pool_noted: None,
                        start_figures: None,
                        kv_block_bytes: None,
                        kv_block_bytes_by_card: Vec::new(),
                        table_block: None,
                    }),
                    (execution, backend, device, load, workspace, front, port, registration) => {
                        original.execution = execution;
                        original.backend = backend;
                        original.device = device;
                        original.load = load;
                        original.workspace = workspace;
                        original.model_front = front;
                        original.port = port;
                        original.registration = registration;
                        Err(io::Error::other(
                            "the original publication transfer is incomplete",
                        ))
                    }
                }
            }));
        original.returned = true;
        match outcome {
            Ok(Ok(session)) => Ok(session),
            Ok(Err(cause)) => {
                if original.first_io_refusal.is_none() {
                    original.first_io_refusal = Some(cause);
                } else {
                    original.returned_io_refusal = Some(cause);
                }
                Err(io::Error::other(
                    original
                        .returned_io_refusal
                        .as_ref()
                        .or(original.first_io_refusal.as_ref())
                        .ok_or_else(|| {
                            io::Error::other("the original publication cause is absent")
                        })?
                        .to_string(),
                ))
            }
            Err(payload) => {
                original.panic = Some(payload);
                Err(io::Error::other("the original publication panicked"))
            }
        }
    }

    /// **What the resident voice is** (ABI 35, `get_voice`).
    pub(crate) fn voice_info(&self) -> io::Result<tenta_serving::plugin::VoiceInfoRepr> {
        let doing = "asking the voice what it is";
        sourced(&self.source_parent, self.source_row, doing, |source| {
            let call = self
                .port
                .try_begin_call(ModelOperation::GetVoice)
                .map_err(|refusal| refused(doing, &refusal))?;
            let ModelCall::GetVoice(call) = call else {
                return Err(wrong_call(ModelOperation::GetVoice, &call));
            };
            let mut prepared = call
                .prepare(source, SECURITY, &self.sealed.front)
                .map_err(|refusal| refused(doing, &refusal))?;
            prepared
                .check_authenticated_owner()
                .map_err(|refusal| refused(doing, &refusal))?;
            prepared
                .dispatch_get_voice()
                .settle_with(|result| result)
                .map_err(|refusal| refused(doing, &refusal))
        })
    }

    /// **What the resident speech-patches model is** (ABI 87 group 51, `get_speech_patches`), asked once after the load.
    pub(crate) fn speech_patches_info(
        &self,
    ) -> io::Result<tenta_serving::plugin::SpeechPatchesInfoRepr> {
        let doing = "asking the speech model what it is";
        sourced(&self.source_parent, self.source_row, doing, |source| {
            let call = self
                .port
                .try_begin_call(ModelOperation::GetSpeechPatches)
                .map_err(|refusal| refused(doing, &refusal))?;
            let ModelCall::GetSpeechPatches(call) = call else {
                return Err(wrong_call(ModelOperation::GetSpeechPatches, &call));
            };
            let mut prepared = call
                .prepare(source, SECURITY, &self.sealed.front)
                .map_err(|refusal| refused(doing, &refusal))?;
            prepared
                .check_authenticated_owner()
                .map_err(|refusal| refused(doing, &refusal))?;
            prepared
                .dispatch_get_speech_patches()
                .settle_with(|result| result)
                .map_err(|refusal| refused(doing, &refusal))
        })
    }

    /// **One request spoken** (ABI 35, `synthesize`): the number of samples written into `samples`.
    pub(crate) fn speak(
        &self,
        request: &tenta_serving::plugin::SynthesisInput<'_>,
        samples: &mut [f32],
    ) -> io::Result<u64> {
        let doing = "speaking a request";
        sourced(&self.source_parent, self.source_row, doing, |source| {
            let call = self
                .port
                .try_begin_call(ModelOperation::Synthesize)
                .map_err(|refusal| refused(doing, &refusal))?;
            let ModelCall::Synthesize(call) = call else {
                return Err(wrong_call(ModelOperation::Synthesize, &call));
            };
            let mut prepared = call
                .prepare(source, SECURITY, &self.sealed.front)
                .map_err(|refusal| refused(doing, &refusal))?;
            prepared
                .check_authenticated_owner()
                .map_err(|refusal| refused(doing, &refusal))?;
            prepared
                .dispatch_synthesize(request, samples)
                .settle_with(|result| result)
                .map_err(|refusal| self.speech_refused(doing, &refusal))
        })
    }

    /// **A refused `synthesize`, as the speech route reads it** ([`speech_verdict`]): the device's record is read once,
    /// the verdict decided from it, and where the device has no room for the request now the error carries
    /// [`SpeechNoRoom`], which the route answers `429`.
    fn speech_refused(
        &self,
        doing: &str,
        refusal: &tenta_serving::plugin::PluginRefusal,
    ) -> io::Error {
        use tenta_serving::plugin::RefusalReasonRepr as Reason;
        let record = declares_refusal_reason(&self.execution, &self.device)
            .then(|| self.execution.refusal_reason(&self.device).ok())
            .flatten()
            .filter(|record| record.code != Reason::NONE);
        let read = record.as_ref().and_then(|record| {
            Some((
                record.code == Reason::MEMORY,
                Reason::code_name(record.code)?,
                record.text()?,
            ))
        });
        // **only a refusal the plugin itself answered is explained by the device's record**: one the host's adapter made
        // before the plugin (an id past the voice's alphabet is refused by its admission) left the record an earlier
        // word's by construction
        let status = match refusal {
            tenta_serving::plugin::PluginRefusal::PluginRefused { status, .. } => {
                if *status == tenta_serving::plugin::Status::BUSY {
                    SpeechStatus::Busy
                } else if *status == tenta_serving::plugin::Status::INVALID {
                    SpeechStatus::Invalid
                } else {
                    SpeechStatus::Other
                }
            }
            // the plugin's `UNSUPPORTED` crosses as its own variant: its answer, its record
            tenta_serving::plugin::PluginRefusal::LateUnsupported { .. } => SpeechStatus::Other,
            // a panic fences and writes no record; every other variant is the host's own refusal before the plugin
            _ => SpeechStatus::NotThePlugins,
        };
        let verdict = speech_verdict(&refused(doing, refusal).to_string(), status, read);
        match verdict.kind {
            SpeechKind::Executor => io::Error::other(verdict.text),
            kind => io::Error::other(SpeechRefused {
                kind,
                text: verdict.text,
            }),
        }
    }

    /// **How many voice requests one call carries** (ABI 43): [`tenta_serving::plugin::SYNTHESIS_ROWS_MAX`] where the backend declares `speech-batch`, else one.
    pub(crate) fn voice_rows(&self) -> usize {
        if declares_speech_batch(&self.execution, &self.device) {
            tenta_serving::plugin::SYNTHESIS_ROWS_MAX
        } else {
            1
        }
    }

    /// **Several requests spoken as one call** (ABI 43, `synthesize_rows`): row `i` is `requests[i]` into `destinations[i]`, answered with the samples written and the status
    /// the single word would have answered.
    pub(crate) fn speak_rows(
        &self,
        requests: &[tenta_serving::plugin::SynthesisInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> io::Result<Vec<tenta_serving::plugin::SynthesisAnswerRepr>> {
        let doing = "speaking several requests";
        sourced(&self.source_parent, self.source_row, doing, |source| {
            let call = self
                .port
                .try_begin_call(ModelOperation::SynthesizeRows)
                .map_err(|refusal| refused(doing, &refusal))?;
            let ModelCall::SynthesizeRows(call) = call else {
                return Err(wrong_call(ModelOperation::SynthesizeRows, &call));
            };
            let mut prepared = call
                .prepare(source, SECURITY, &self.sealed.front)
                .map_err(|refusal| refused(doing, &refusal))?;
            prepared
                .check_authenticated_owner()
                .map_err(|refusal| refused(doing, &refusal))?;
            prepared
                .dispatch_synthesize_rows(requests, destinations)
                .settle_with(|result| result)
                .map_err(|refusal| refused(doing, &refusal))
        })
    }

    /// The shape of the model this session loaded, as the plugin's placement words read it.
    ///
    /// **A routed-experts model's is its load snapshot's** (`moe_artifact::routed_load_snapshot`, the one its load
    /// began with): `AdmittedModel::snapshot` refuses a routed file by name, and since the composition reads this
    /// shape (26e76fdd2, 2026-11-07) that refusal ended every `serve` and `run` of a routed model after its load
    /// (`the admitted model's snapshot: ... a routed-experts model's load snapshot is its resident metadata's`; found
    /// by the first served start of OLMoE with a host key/value store, 2026-11-25). **A post-norm encoder's** is its
    /// load snapshot's for the same reason (`post_norm_artifact::post_norm_load_snapshot`), and so are **a Gemma 4 text
    /// model's** (`gemma4_artifact::gemma4_load_snapshot`) and **a Muse Glimmer text model's**
    /// (`muse_glimmer_artifact::muse_glimmer_load_snapshot`).
    pub(crate) fn model_shape(&self) -> io::Result<ModelShapeRepr> {
        let model = self.model_handle()?;
        if model.recognised().family.routes_experts() {
            return tenta_serving::moe_artifact::routed_load_snapshot(&model)
                .map(|snapshot| snapshot.shape)
                .map_err(|refusal| refused("the routed model's load snapshot", &refusal));
        }
        if model.recognised().family == tenta_serving::ModelFamily::RobertaPostNorm {
            return tenta_serving::post_norm_artifact::post_norm_load_snapshot(&model)
                .map(|snapshot| snapshot.shape)
                .map_err(|refusal| refused("the post-norm model's load snapshot", &refusal));
        }
        if model.recognised().family == tenta_serving::ModelFamily::Gemma4Text {
            return tenta_serving::gemma4_artifact::gemma4_load_snapshot(&model)
                .map(|snapshot| snapshot.shape)
                .map_err(|refusal| refused("the Gemma 4 text model's load snapshot", &refusal));
        }
        if model.recognised().family == tenta_serving::ModelFamily::MuseGlimmerText {
            return tenta_serving::muse_glimmer_artifact::muse_glimmer_load_snapshot(&model)
                .map(|snapshot| snapshot.shape)
                .map_err(|refusal| {
                    refused("the Muse Glimmer text model's load snapshot", &refusal)
                });
        }
        if model.recognised().family == tenta_serving::ModelFamily::Qwen4Exp {
            return tenta_serving::qwen4exp_artifact::qwen4exp_load_snapshot(&model)
                .map(|snapshot| snapshot.shape)
                .map_err(|refusal| refused("the qwen4exp model's load snapshot", &refusal));
        }
        let snapshot = decoder_snapshot(&model)
            .map_err(|refusal| refused("the admitted model's snapshot", &refusal))?;
        Ok(snapshot_repr(&snapshot)?.shape)
    }

    /// The admitted model this session loaded, for the ports and the tokenizer.
    pub(crate) fn model_handle(&self) -> io::Result<Rc<AdmittedModel>> {
        self.model
            .clone()
            .ok_or_else(|| io::Error::other("this plugin session loaded no admitted model"))
    }

    /// The vocabulary every row this model answers is as long as.
    pub(crate) const fn vocabulary(&self) -> u32 {
        self.vocabulary
    }

    /// **The seats this model's workspace was cut for**, which is what the composition over it
    /// declares. Per model since S7: two models in one process need not be cut for the same number.
    pub(crate) const fn seats(&self) -> u32 {
        self.seats
    }

    /// **The workspace's seat and pool figures, as the backend reports them now**: what the
    /// command line fits its served window to (`blocks`, whether the pool was fitted, the engine's
    /// prefill minimum) and sizes the prefix store's staging room from.
    pub(crate) fn capacity(&self) -> io::Result<(SeatCapacityRepr, PlacementReportRepr)> {
        let seat = self
            .sealed
            .binding
            .seat_context(SECURITY, RequestSlotId::new(0));
        self.execution
            .get_seat_capacity(&seat)
            .map_err(|refusal| refused("reading the workspace's capacity", &refusal))
    }

    /// **The longest input this model answers, as its backend reports its workspace's window**
    /// (TF-P02-079 review MEDIUM-1). Zero is no bound. A causal model's is the window it was cut
    /// for; a bidirectional encoder's is held to what one pass of its engine reads, which is what
    /// the serving composition advertises and holds every encoder input to before the encode word.
    pub(crate) fn workspace_window(&self) -> io::Result<u64> {
        workspace_served_window(
            &self.port,
            (&self.source_parent, self.source_row),
            &self.sealed.workspace,
        )
    }

    /// **Attests this session's answers against card `ordinal`** (ADR-0061 prerequisite P1): a
    /// replica's, loaded on that card.
    pub(crate) const fn attested_on(mut self, ordinal: u64) -> Self {
        self.attested_card = Some(ordinal);
        self
    }

    /// The card a replica's answers are attested against, `None` for the selected card's.
    pub(crate) const fn attested_card(&self) -> Option<u64> {
        self.attested_card
    }

    /// **Which verify width table the attached drafter reads** ([`crate::backend::pass_rules`]): a DSpine drafter's
    /// (it drafts its block whole, TF-P02-104 S4), a DFlash 2 drafter's (its candidate selector, the 2026-11-11 depth
    /// sweep), a plain DFlash drafter's (Gemma 4's, Bielik's), a prediction head's, which has none and pays a pass a
    /// token, or none, over the session's devices.
    pub(crate) fn drafter_table(&self) -> crate::backend::DrafterTable {
        let devices = self.peer_devices.len() + 1;
        match self.drafter.as_ref() {
            Some(held) if held.whole_block() > 0 => {
                crate::backend::DrafterTable::DSpine { devices }
            }
            Some(held) if held.selector() => crate::backend::DrafterTable::DFlash { devices },
            Some(held) if held.entry.kind == tenta_serving::dflash::DrafterKind::DFlash => {
                crate::backend::DrafterTable::DFlashBlock
            }
            Some(held) if held.entry.kind.pays_a_pass_a_token() => {
                crate::backend::DrafterTable::PassAToken
            }
            _ => crate::backend::DrafterTable::None,
        }
    }

    /// **What the start-up lines said of this model**, for its serving composition's
    /// `GET /v1/stats`.
    pub(crate) fn with_start_figures(mut self, figures: tenta_serving::StartFigures) -> Self {
        self.start_figures = Some(figures);
        self
    }

    /// The figures [`Self::with_start_figures`] set, if any.
    pub(crate) const fn start_figures(&self) -> Option<&tenta_serving::StartFigures> {
        self.start_figures.as_ref()
    }

    /// What the attached drafter's plan said of it, `None` with no drafter attached.
    pub(crate) fn drafter_figures(&self) -> Option<&tenta_serving::DrafterFigures> {
        self.drafter.as_ref().map(HeldDrafter::figures)
    }

    /// The host bytes the prefix store may hold, set when the executor is built (ADR-0037).
    /// `None` leaves the backend's own budget.
    pub(crate) fn with_prefix_store_budget(mut self, bytes: Option<u64>) -> Self {
        self.prefix_store_budget = bytes;
        self
    }

    /// The host bytes a hybrid model's recurrent snapshot store may hold (ADR-0053), set once the
    /// executor is bound. `None` asks nothing; a model whose seats rewind ignores it.
    pub(crate) fn with_snapshot_budget(mut self, bytes: Option<u64>) -> Self {
        self.snapshot_budget = bytes;
        self
    }

    /// Who is told what the executor built from this session did (ADR-0034 Stage 3, S4).
    pub(crate) fn telling(mut self, observer: tenta_serving::execute::ExecutorObserver) -> Self {
        self.observer = Some(observer);
        self
    }

    /// **The figures of the operator's `tenta placement` line**, as the backend reports them
    /// (ABI 12, ADR-0037). The same thirty-three the direct path reads off `Session::placement`.
    pub(crate) fn placement_ledger(
        &self,
    ) -> io::Result<tenta_serving::plugin::PlacementLedgerRepr> {
        let seat = self
            .sealed
            .binding
            .seat_context(SECURITY, RequestSlotId::new(0));
        self.execution
            .get_placement_ledger(&seat)
            .map_err(|refusal| refused("reading the placement ledger", &refusal))
    }

    /// **What one seat costs the device when `acquire_seat` cuts it** (ABI 41 group 38, the Mac
    /// audit of 2026-11-12), or `None` for a backend that declares no seat lifecycle or has no seat
    /// to give: two seats are acquired and retired again, and `held` (what the server holds on the
    /// card, read afresh) answers between them; the second seat's difference is what an acquire takes
    /// beyond the load (zero where the backend cut its seats' state from a pool the load already
    /// holds, as AMD's recurrent-state pages are). The first seat alone is not the measure: the Apple
    /// GPU's hybrid engine hands its first seat the resident state set it allocated at the cut, and
    /// every later one 81.4 MB of its own (the Mac session's M5 Max, 2026-11-13: a one-seat probe
    /// measured 0 against 127 seats of 81,395,712 bytes at 128 slots). Where only one seat can be
    /// given, its difference answers. The backend's own `seat_acquire_bytes` is answered beside it.
    pub(crate) fn seat_state_probe(
        &self,
        held: impl Fn() -> io::Result<u64>,
    ) -> io::Result<Option<(u64, u64)>> {
        let workspace = self
            .sealed
            .binding
            .seat_context(SECURITY, RequestSlotId::new(0));
        let Ok(supply) = self.execution.get_seat_supply(&workspace) else {
            return Ok(None);
        };
        let before = held()?;
        let first = self
            .execution
            .acquire_seat(&workspace)
            .map_err(|refusal| refused("acquiring a seat to measure it", &refusal))?;
        // `SeatAcquireRepr::NO_SEAT`: a pool that could not give, nothing taken
        if first.seat == u32::MAX {
            return Ok(None);
        }
        let between = held();
        let second = self
            .execution
            .acquire_seat(&workspace)
            .map_err(|refusal| refused("acquiring a second seat to measure it", &refusal));
        let after = match &second {
            Ok(acquired) if acquired.seat != u32::MAX => Some(held()),
            _ => None,
        };
        let retire = |acquired: u32| {
            let seat = self
                .sealed
                .binding
                .seat_context(SECURITY, RequestSlotId::new(acquired));
            self.execution
                .retire_seat(&seat)
                .map_err(|refusal| refused("retiring the measured seat", &refusal))
        };
        if let Ok(acquired) = &second
            && acquired.seat != u32::MAX
        {
            retire(acquired.seat)?;
        }
        retire(first.seat)?;
        let between = between?;
        let after = match after {
            Some(after) => Some(after?),
            None => {
                second?;
                None
            }
        };
        Ok(Some((
            supply.seat_acquire_bytes,
            crate::memory_ceiling::seat_fall(before, between, after),
        )))
    }

    /// **The model's effective compute-precision plan** (ABI 22 `get_precision_plan`), or `None`
    /// for a backend that offers no plan group, which computes the native path.
    pub(crate) fn precision_plan(
        &self,
    ) -> io::Result<Option<Vec<tenta_serving::plugin::PrecisionRoleRepr>>> {
        if !declares_precision_plan(&self.execution, &self.device) {
            return Ok(None);
        }
        let seat = self
            .sealed
            .binding
            .seat_context(SECURITY, RequestSlotId::new(0));
        self.execution
            .get_precision_plan(&seat)
            .map(Some)
            .map_err(|refusal| refused("reading the effective precision plan", &refusal))
    }

    /// **What the backend computes per compute-precision role** (ABI 22 `get_precision_capabilities`),
    /// or `None` for a backend that offers no plan group.
    pub(crate) fn precision_capabilities(
        &self,
    ) -> io::Result<Option<Vec<tenta_serving::plugin::PrecisionCapabilityRepr>>> {
        if !declares_precision_plan(&self.execution, &self.device) {
            return Ok(None);
        }
        self.execution
            .precision_capabilities(&self.device)
            .map(Some)
            .map_err(|refusal| refused("reading the precision capabilities", &refusal))
    }

    /// **The links between the ranks of this model's tensor group, as the backend measured them at
    /// load** (ABI 23 group 25): one a pair, or none for a model that is no group — and none for a
    /// backend that runs no group (CPU, Apple GPU), which offers no such word.
    pub(crate) fn tensor_links(&self) -> io::Result<Vec<tenta_serving::plugin::TensorLinkRepr>> {
        if !declares_tensor_span(&self.execution, &self.device) {
            return Ok(Vec::new());
        }
        let seat = self
            .sealed
            .binding
            .seat_context(SECURITY, RequestSlotId::new(0));
        self.execution
            .get_tensor_links(&seat)
            .map_err(|refusal| refused("reading the tensor group's measured links", &refusal))
    }

    /// **What this model is composed as** (ABI 24 group 26), or `None` for a backend that offers no
    /// composition word — one whose engines run no tensor group (CPU, Apple GPU), whose every model
    /// is one card's.
    pub(crate) fn composition(
        &self,
    ) -> io::Result<Option<tenta_serving::plugin::TensorCompositionRepr>> {
        if !declares_tensor_composition(&self.execution, &self.device) {
            return Ok(None);
        }
        let seat = self
            .sealed
            .binding
            .seat_context(SECURITY, RequestSlotId::new(0));
        self.execution
            .get_tensor_composition(&seat)
            .map(Some)
            .map_err(|refusal| refused("reading what the model is composed as", &refusal))
    }

    /// **Pin the loaded model to its actual composition and arithmetic.**
    /// Apply [tensor composition](tenta_serving::composition::composed_versions)
    /// (ABI 24 group 26) first. Then apply the [effective precision plan](tenta_serving::composition::activation_versions)
    /// (ABI 22 group 24), including distinct single-card pins for one-term FP16 and BF16 prompts.
    /// Serving and diagnostics use this same identity.
    pub(crate) fn composed_versions(
        &self,
        versions: &tenta_serving::PinnedVersions,
    ) -> io::Result<tenta_serving::PinnedVersions> {
        let composed = match self.composition()? {
            Some(composition) => {
                tenta_serving::composition::composed_versions(versions, &composition)?
            }
            None => versions.clone(),
        };
        match self.precision_plan()? {
            Some(plan) => self.planned_versions(&composed, &plan),
            None => Ok(composed),
        }
    }

    /// The pins under an effective plan, on the card this model was loaded on: rank zero of a group, whose cards are all of
    /// one architecture, and never a drafter's card.
    fn planned_versions(
        &self,
        composed: &tenta_serving::PinnedVersions,
        plan: &[tenta_serving::plugin::PrecisionRoleRepr],
    ) -> io::Result<tenta_serving::PinnedVersions> {
        tenta_serving::composition::activation_versions(composed, plan, || {
            crate::backend::prompt_architecture(self.chosen, self.device.physical_device())
        })
    }

    /// **One stage's placement ledger** of a spanned model (ABI 21 group 23).
    pub(crate) fn stage_ledger(
        &self,
        stage: u32,
    ) -> io::Result<tenta_serving::plugin::PlacementLedgerRepr> {
        let seat = self
            .sealed
            .binding
            .seat_context(SECURITY, RequestSlotId::new(0));
        self.execution
            .get_stage_ledger(&seat, stage)
            .map_err(|refusal| refused("reading a stage's placement ledger", &refusal))
    }

    /// **The wrong-answer declaration of the backend this model runs on**, read through the ABI
    /// (ADR-0039 amendment of 2026-10-06): whether wrong answers were declared, and the probes.
    pub(crate) fn wrong_answer_declaration(&self) -> io::Result<(bool, Vec<String>)> {
        self.execution
            .wrong_answer_declaration(&self.device)
            .map(|declaration| (declaration.declared(), declaration.probes().to_vec()))
            .map_err(|refusal| refused("reading the wrong-answer declaration", &refusal))
    }

    /// **The serving executor over this model**, and what must outlive it.
    ///
    /// An executable over two allocations — the step payload and one logits row per seat — bound to
    /// this model, with the composition's declarations and pinned versions. `declarations` must
    /// declare exactly the seats the workspace was cut for: the output allocation is sized from
    /// them, and a batch wider than the workspace would be refused on the card.
    /// **The relay of a member of a group across processes** (ABI 25 group 27), when this session's
    /// model is one.
    pub(crate) fn member_relay(&self) -> Option<Rc<tenta_serving::member::GroupRelay>> {
        self.member_relay.as_ref().map(Rc::clone)
    }

    /// **Makes this session's executor the one that leads a server across processes** (ADR-0049
    /// slice S24-13b): its words are stated to the other members through `words`.
    pub(crate) fn lead_with(&mut self, words: tenta_serving::member::MemberWords) {
        self.leading_words = Some(words);
    }

    /// The words the serving composition states them through, taken once.
    pub(crate) fn take_leading_words(&mut self) -> Option<tenta_serving::member::MemberWords> {
        self.leading_words.take()
    }

    /// **The same session, holding the vision tower loaded beside it** (TF-P02-136): kept until the
    /// serving composition takes it ([`Self::take_tower`]) and pairs the two.
    pub(crate) fn holding_tower(mut self, tower: Option<HeldTower>) -> Self {
        self.tower = tower;
        self
    }

    /// The vision tower this session holds, taken once by the serving composition.
    pub(crate) fn take_tower(&mut self) -> Option<HeldTower> {
        self.tower.take()
    }

    /// Keeps the pool the seal noted on each card, for the reading after the composition takes its anchor seat.
    pub(crate) fn keep_pool_noted(&mut self, noted: PoolNoted) {
        self.pool_noted = Some(noted);
    }

    /// The pool the seal noted ([`Self::keep_pool_noted`]), `None` where nothing was noted.
    pub(crate) fn pool_noted(&self) -> Option<PoolNoted> {
        self.pool_noted.clone()
    }

    pub(crate) fn into_executor(
        self,
        declarations: BackendDeclarations,
        versions: tenta_serving::PinnedVersions,
        attestation: Option<AttestationProvider>,
    ) -> io::Result<(AdapterModelStepExecutor, Box<dyn std::any::Any>)> {
        // what the model is composed as, read while the session is whole: whether a step's ordinary BUSY moved nothing
        let ranks = self
            .composition()?
            .map_or(1, |composition| composition.ranks.max(1));
        let busy_without_effect = crate::backend::busy_has_no_effect(
            self.chosen,
            (self.peer_devices.len() + 1, ranks),
            (
                self.model
                    .as_deref()
                    .is_some_and(AdmittedModel::seats_rewind),
                self.model.as_deref().is_some_and(|model| {
                    model.recognised().family == tenta_serving::ModelFamily::Gemma4Text
                }),
            ),
            self.member_relay.is_some(),
        );
        let Self {
            chosen,
            execution,
            backend,
            device,
            sealed,
            model,
            vocabulary,
            seats,
            prefix_store_budget,
            snapshot_budget,
            observer,
            drafter,
            peer_devices,
            port,
            registration,
            source,
            source_parent,
            source_row,
            member_relay,
            leading_words: _,
            pool_noted: _,
            attested_card: _,
            tower,
            start_figures: _,
            kv_block_bytes,
            kv_block_bytes_by_card,
            table_block,
        } = self;
        // **Everything this function creates on the device is held by one guard**, so a failure at
        // any point retires exactly what had been created by then (ADR-0034 Stage 3, S4). It used
        // to release only the sealed model: a refused `compile_region`, `alloc`, `bind`, owner or
        // executor dropped the region, the two allocations, the device and the backend without
        // `unload_region`, `free`, `close_device` or `destroy`, and nothing could name them again.
        //
        // The guard is the binding, not this comment: every early return below carries it out of
        // scope, so a point added later is retired without being listed anywhere.
        // **Every backend's row words read no bound output window** (only its `decode_batched` does): NVIDIA's from the
        // start, AMD's, the Apple GPU's and the CPU's by their readings of 2026-11-16 (their `step_rows`, `step_greedy`,
        // `verify_rows` and `verify_greedy` write into the host's buffers, one vocabulary row each; the CPU's
        // `decode_batched` refuses every generation model by name and its lone `execute` writes one row), so a backend that
        // offers them is cut one row
        let writes_host_rows = declares_step_rows(&execution, &device);
        let mut retirement = Retirement::over(execution.clone(), backend, device);
        let binding = sealed.binding;
        let built = Self::build_executor(
            &mut retirement,
            &execution,
            BuildInputs {
                binding,
                declarations,
                versions,
                attestation,
                model,
                vocabulary,
                seats,
                // **One row where the backend writes its rows into the host's buffers and reads no bound window for them**
                // (ABI 17 `model-step-rows` on NVIDIA; the 3090's
                // memory audit of 2026-11-16: 128 rows of a 248,320-entry vocabulary, 127,926,272 B on the card, read by
                // no serving word there): the bound allocation then carries only the lone `execute` road's one row, and a
                // batch that road cannot hold is not dispatched by it (`decode_batched`)
                output_rows: if writes_host_rows {
                    1
                } else {
                    logits_rows_in_flight(chosen, vocabulary, seats)
                },
                prefix_store_budget,
                snapshot_budget,
                observer,
            },
        );
        let executor = match built {
            Ok(executor) => executor,
            Err(error) => {
                // **The model before the device it is resident on.** The workspace owns the seats
                // and the pool, the model is resident on the device, and a device closed under
                // either would be asked to give back memory nothing names.
                // **The drafter before the model it drafts for**, as on every road: its drop takes it away from the
                // target before it is released ([`HeldDrafter`]'s drop), so no backend is asked to release a drafter
                // still lent.
                drop(drafter);
                release_the_sealed(&port, (&source_parent, source_row), &sealed);
                drop(retirement);
                drop(tower);
                return Err(error);
            }
        };
        // **a ring whose ask cannot be counted is said once, at the start** (the review of 4689c1c06: a span whose last
        // stage caches no layers has no block figure on the drafter's card, the ask was then silently never made, and
        // the `ring_ask` line, printed only where one is made, never appeared)
        if let Some(held) = drafter.as_ref()
            && let Some(records) = held.seat_record_bytes.as_deref()
            && held
                .seat_ask(chosen, seats as usize, &kv_block_bytes_by_card)
                .is_none()
        {
            eprintln!(
                "tenta serve ring_ask=none reason=no-block-figure-on-a-card-that-holds-a-ring record_bytes={records:?}                  block_bytes_by_card={kv_block_bytes_by_card:?}"
            );
        }
        let executor =
            executor
                .with_busy_without_effect(busy_without_effect)
                .with_kv_block_bytes(kv_block_bytes)
                .with_table_block_positions(table_block)
                .with_drafter_seat_ask(drafter.as_ref().and_then(|held| {
                    held.seat_ask(chosen, seats as usize, &kv_block_bytes_by_card)
                }))
                .with_drafter_attached(drafter.is_some())
                .with_drafter_named(drafter.as_ref().map(|held| held.entry.id))
                .with_whole_block_drafter(drafter.as_ref().map_or(0, HeldDrafter::whole_block))
                // the verify width tables and cost are the pass rules' (`backend::pass_rules`, ADR-0069 step 6 S6-1a)
                .with_timing_free_policy(member_relay.is_some());
        // The drafter goes before the model it drafts for, and both before the port; a member's
        // relay last, after the model whose link it carries.
        Ok((
            executor,
            Box::new(KeptSession {
                _drafter: drafter,
                sealed,
                _peer_devices: peer_devices,
                port,
                _registration: registration,
                _source: source,
                source_parent,
                source_row,
                _member_relay: member_relay,
                _tower: tower,
            }),
        ))
    }

    /// **The executable, its two allocations and the executor over them**, every piece it creates
    /// handed to `retirement` as it is created.
    ///
    /// Split out so that there is one exit: the caller retires whatever the guard holds, in the
    /// ABI's order, whichever of these points refused.
    fn build_executor(
        retirement: &mut Retirement,
        execution: &ExecutionFront,
        inputs: BuildInputs,
    ) -> io::Result<AdapterModelStepExecutor> {
        let BuildInputs {
            binding,
            declarations,
            versions,
            attestation,
            model,
            vocabulary,
            seats,
            output_rows,
            prefix_store_budget,
            snapshot_budget,
            observer,
        } = inputs;
        // **Inside the body, so a refused composition releases the model and the device too.** It
        // was the first statement of `into_executor` and returned before the seal was owned by
        // anything that could give it back.
        let declared = *declarations.concurrency.request_slots.end();
        if declared != seats {
            return Err(io::Error::other(format!(
                "the composition declares {declared} seats and the workspace was cut for {seats}"
            )));
        }
        // Each piece is recorded in the guard in the statement it is created, so nothing exists
        // outside it for even one `?`.
        let executable = execution
            .compile_region(retirement.device()?, &ArtifactRepr::NULL)
            .map_err(|refusal| refused("compiling the model's executable", &refusal))?;
        retirement.executable = Some(executable);
        let input = execution
            .alloc(retirement.device()?, INPUT_BYTES)
            .map_err(|refusal| refused("allocating the step payload", &refusal))?;
        retirement.input = Some(input);
        let output = execution
            .alloc(
                retirement.device()?,
                u64::from(vocabulary)
                    .saturating_mul(4)
                    .saturating_mul(u64::from(output_rows)),
            )
            .map_err(|refusal| refused("allocating the logits rows", &refusal))?;
        retirement.output = Some(output);
        // The two buffers are bound before the owner is built, which admits only an executable
        // that can read its payload; `bind_default` below binds the same pair again and names the
        // model.
        let profile =
            ProfileRefRepr::new("decoder", 1, ContentHashRepr::ZERO, ContentHashRepr::ZERO)
                .map_err(|refusal| refused("the decoder profile", &refusal))?;
        let (executable, input, output) = retirement.parts()?;
        let buffers = [
            ExecutionBufferBinding::new(
                input,
                0,
                input.bytes(),
                0,
                ExecutionBufferRepr::ACCESS_READ,
            )
            .map_err(|refusal| refused("binding the step payload", &refusal))?,
            ExecutionBufferBinding::new(
                output,
                0,
                output.bytes(),
                1,
                ExecutionBufferRepr::ACCESS_WRITE,
            )
            .map_err(|refusal| refused("binding the logits rows", &refusal))?,
        ];
        execution
            .bind(
                executable,
                &BindInfoRepr {
                    struct_size: std::mem::size_of::<BindInfoRepr>(),
                    constraint_profile: profile,
                    carries_exact_requirement: 0,
                    security: SECURITY,
                    allocations: SliceRepr::empty(),
                },
                &buffers,
            )
            .map_err(|refusal| refused("binding the executable's buffers", &refusal))?;
        // From here the pieces move into the owner, which retires them itself; the guard follows
        // them, so a refusal after this point still has exactly one exit.
        let resources = retirement.owner_over(execution)?;
        let eos = model.as_deref().map(AdmittedModel::end_of_sequence);
        let mut executor = match AdapterModelStepExecutor::new(AdapterModelStepExecutorOptions {
            resources,
            vocabulary,
            declarations,
            versions,
            security: SECURITY,
            attestation_provider: attestation,
            model,
            eos_token: eos,
            model_binding: Some(binding),
            prefix_store_budget,
            observer,
            host_available: crate::backend::system_memory_or_os().available(),
        }) {
            Ok(executor) => executor,
            Err(error) => {
                let message = refused("building the serving executor", error.refusal());
                retirement.owner = Some(error.into_options().resources);
                return Err(message);
            }
        };
        if let Err(refusal) = executor.bind_default() {
            let message = refused("binding the executable to its model", &refusal);
            retirement.owner = Some(executor.into_resource_owner());
            return Err(message);
        }
        // **The recurrent snapshot store** (ADR-0053), once the executable is bound: a model whose
        // seats rewind, or a backend without group 29, answers nothing and is asked nothing more.
        if let Some(bytes) = snapshot_budget {
            let answered = executor.set_snapshot_budget(bytes);
            // **the budget is what the plan charged, never raised at the seal** (the review of 6935591d7: a correction to
            // the backend's own page raised a written --prefix-snapshot-ram that was a multiple of the estimate, and
            // charged nothing for what it added): where the backend's page is larger than the plan's estimate the store
            // holds fewer pages than the points, and the line says so
            if let Ok(Some(store)) = &answered {
                let estimate = crate::memory_ceiling::one_shot_snapshot_page();
                if estimate > 0 && store.page_bytes > estimate {
                    detail!(
                        "tenta prefix_snapshots page_past_estimate page_bytes={} estimate={estimate} pages={} budget={bytes}",
                        store.page_bytes,
                        store.pages
                    );
                }
            }
            match answered {
                Ok(Some(store)) => detail!(
                    "tenta prefix_snapshots budget={bytes} page_bytes={} pages={} grid={} \
                     residence=host",
                    store.page_bytes,
                    store.pages,
                    store.grid
                ),
                Ok(None) => {}
                Err(refusal) => {
                    let message = io::Error::other(snapshot_store_refusal(&refusal));
                    retirement.owner = Some(executor.into_resource_owner());
                    return Err(message);
                }
            }
        }
        Ok(executor)
    }
}

/// **Why a start's recurrent snapshot store could not be set.** Nothing is in flight at a start, so a store with no room is
/// not told to wait for a request to finish (Qwen3.5 0.8B on one GB10 at `--vram 3983MiB`, 2026-12-26).
fn snapshot_store_refusal(refusal: &ServingRefusal) -> String {
    match refusal {
        ServingRefusal::SeatPoolExhausted { pool } => format!(
            "the memory of this start leaves no room for the recurrent snapshot store: the {} has nothing to give; write a \
             larger --vram",
            pool.name()
        ),
        other => format!("setting the recurrent snapshot store: {other}"),
    }
}

/// What [`PluginSession::build_executor`] needs that is not a device resource.
struct BuildInputs {
    binding: ModelBinding,
    declarations: BackendDeclarations,
    versions: tenta_serving::PinnedVersions,
    attestation: Option<AttestationProvider>,
    model: Option<Rc<AdmittedModel>>,
    vocabulary: u32,
    seats: u32,
    /// The logits rows the output allocation holds: every seat's where the backend's single-allocation bound holds them, else as many as it does (at least one).
    output_rows: u32,
    prefix_store_budget: Option<u64>,
    snapshot_budget: Option<u64>,
    observer: Option<tenta_serving::execute::ExecutorObserver>,
}

/// **The logits rows the composition's output allocation holds** (ADR-0067): one vocabulary row a seat, cut to the rows the backend's largest single allocation holds (the CPU's 4 MiB:
/// four rows of a 262,144-entry vocabulary), at least one. The rows are read by the batched road of the ABI word alone; a batch wider than the allocation takes the row-buffer road
/// (`step_rows`) or none, and the seat count is not bounded by it.
/// **The bytes the executor's logits allocation takes** (the 3090's audit, AMD's C1 of 2026-11-16: allocated after the seal,
/// priced before the load): one vocabulary row on every backend, whose row words read no bound window.
pub(crate) const fn executor_output_bytes(vocabulary: u64) -> u64 {
    vocabulary.saturating_mul(4)
}

fn logits_rows_in_flight(backend: crate::backend::Backend, vocabulary: u32, seats: u32) -> u32 {
    let row = u64::from(vocabulary).saturating_mul(4);
    let fits = crate::backend::largest_allocation(backend)
        .filter(|_| row > 0)
        .map_or(u64::from(seats), |bytes| bytes / row);
    u32::try_from(fits.min(u64::from(seats)).max(1)).unwrap_or(seats.max(1))
}

/// **Everything a half-built executor holds on the device, retired in the ABI's order by whichever
/// failure drops it** (ADR-0034 Stage 3, S4).
///
/// Either the pieces — region, payload allocation, logits allocation, device, backend — or the
/// [`ExecutionResourceOwner`] they were handed to, which retires the same five itself and waits for
/// the events first. Never both: `into_owner` moves them.
///
/// Best effort, for [`abort_the_load`]'s reason and just as loudly: this runs on the way out of a
/// failure the caller is already being told about, and a refusal here is the case where device
/// memory really is stranded.
struct Retirement {
    execution: Option<ExecutionFront>,
    backend: Option<BackendFront>,
    device: Option<DeviceFront>,
    executable: Option<ExecutableFront>,
    input: Option<AllocationFront>,
    output: Option<AllocationFront>,
    owner: Option<ExecutionResourceOwner>,
}

impl Retirement {
    /// The guard over a backend and the device opened on it, before anything else exists.
    fn over(execution: ExecutionFront, backend: BackendFront, device: DeviceFront) -> Self {
        Self {
            execution: Some(execution),
            backend: Some(backend),
            device: Some(device),
            executable: None,
            input: None,
            output: None,
            owner: None,
        }
    }

    /// The device the pieces are created on.
    fn device(&self) -> io::Result<&DeviceFront> {
        self.device
            .as_ref()
            .ok_or_else(|| io::Error::other("this session holds no open device"))
    }

    /// The three pieces the bind needs, once all three exist.
    fn parts(&self) -> io::Result<(&ExecutableFront, &AllocationFront, &AllocationFront)> {
        match (
            self.executable.as_ref(),
            self.input.as_ref(),
            self.output.as_ref(),
        ) {
            (Some(executable), Some(input), Some(output)) => Ok((executable, input, output)),
            _ => Err(io::Error::other(
                "the executable and its two allocations were not all created",
            )),
        }
    }

    /// **Hands the five pieces to the owner that retires them**, keeping them here when it refuses.
    ///
    /// `ResourceOwnerConstructionError::into_parts` is what the ABI hands a refused construction
    /// back through; discarding it — which `.map_err` did — is how a refusal at this exact point
    /// dropped a compiled region and two live allocations.
    fn owner_over(&mut self, execution: &ExecutionFront) -> io::Result<ExecutionResourceOwner> {
        let (backend, device) = match (self.backend.take(), self.device.take()) {
            (Some(backend), Some(device)) => (backend, device),
            (backend, device) => {
                self.backend = backend;
                self.device = device;
                return Err(io::Error::other("this session holds no open device"));
            }
        };
        let (executable, input, output) = match (
            self.executable.take(),
            self.input.take(),
            self.output.take(),
        ) {
            (Some(executable), Some(input), Some(output)) => (executable, input, output),
            _ => {
                self.backend = Some(backend);
                self.device = Some(device);
                return Err(io::Error::other(
                    "the executable and its two allocations were not all created",
                ));
            }
        };
        match ExecutionResourceOwner::new(
            execution.clone(),
            backend,
            device,
            executable,
            input,
            output,
        ) {
            Ok(owner) => Ok(owner),
            Err(error) => {
                let message = refused("owning the execution resources", error.refusal());
                let (_, backend, device, executable, input, output) = error.into_parts();
                self.backend = Some(backend);
                self.device = Some(device);
                self.executable = Some(executable);
                self.input = Some(input);
                self.output = Some(output);
                Err(message)
            }
        }
    }
}

impl Drop for Retirement {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.take() {
            if let Err(retained) = owner.close() {
                eprintln!(
                    "tenta plugin_load warning: the backend kept this executor's region, \
                     allocations, device or backend: {}",
                    retained.refusal()
                );
            }
            return;
        }
        let Some(execution) = self.execution.take() else {
            return;
        };
        let say = |what: &str, outcome: PluginResult<()>| {
            if let Err(refusal) = outcome {
                eprintln!("tenta plugin_load warning: the backend kept {what}: {refusal}");
            }
        };
        // The ABI's order, which is `ExecutionResourceOwner::close`'s: the region, then what it was
        // bound over, then the device they live on, then the backend that opened it.
        if let Some(executable) = self.executable.take() {
            say(
                "this model's executable region",
                execution.unload_region(&executable),
            );
        }
        if let Some(input) = self.input.take() {
            say(
                "this model's step payload allocation",
                execution.free(&input),
            );
        }
        if let Some(output) = self.output.take() {
            say("this model's logits allocation", execution.free(&output));
        }
        if let Some(device) = self.device.take() {
            say(
                "this session's device open",
                execution.close_device(&device),
            );
        }
        if let Some(backend) = self.backend.take() {
            say("this session's backend", execution.destroy(&backend));
        }
    }
}

// Both source preparation and post-load composition must select the same
// transcript. A split Nano target keeps its ordered source identity here.
fn decoder_snapshot(model: &AdmittedModel) -> tenta_serving::ServingResult<AdmittedModelSnapshot> {
    if model.recognised().family == tenta_serving::ModelFamily::NemoChonkNano {
        model.nano_target_snapshot()
    } else {
        model.snapshot()
    }
}

/// The admitted snapshot as `begin_model_load` takes it.
fn snapshot_repr(snapshot: &AdmittedModelSnapshot) -> io::Result<ModelSnapshotRepr> {
    let hash = |hash: &tenta_serving::ContentHash| {
        ContentHashRepr::of(hash).map_err(|refusal| refused("a snapshot hash", &refusal))
    };
    let shape = snapshot.shape();
    let recurrence = shape.recurrence;
    let words = |value: usize| value as u64;
    Ok(ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: hash(snapshot.source())?,
        source_artifact_length: snapshot.source_length(),
        profile: ProfileRefRepr::new(
            &snapshot.profile().name,
            snapshot.profile().version,
            hash(&snapshot.profile().body_hash)?,
            hash(&snapshot.profile().schema_ref)?,
        )
        .map_err(|refusal| refused("the snapshot's profile", &refusal))?,
        shape_hash: hash(snapshot.shape_hash())?,
        shape: ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: words(shape.layers),
            hidden: words(shape.hidden),
            feed_forward: words(shape.feed_forward),
            query_heads: words(shape.query_heads),
            kv_heads: words(shape.kv_heads),
            head_dim: words(shape.head_dim),
            kv_elements: words(shape.kv_elements),
            rotary_dim: words(shape.rotary_dim),
            rope_base_bits: shape.rope_base.to_bits(),
            epsilon_bits: shape.epsilon.to_bits(),
            context: words(shape.context),
            vocabulary: words(shape.vocabulary),
            recurrence_present: u32::from(recurrence.is_some()),
            recurrence_reserved: 0,
            gdp: recurrence.and_then(|r| r.gdp).map_or([0; 4], |g| g.words()),
            recurrence_state: recurrence.map_or(0, |it| words(it.state)),
            recurrence_key_heads: recurrence.map_or(0, |it| words(it.key_heads)),
            recurrence_value_heads: recurrence.map_or(0, |it| words(it.value_heads)),
            recurrence_conv_kernel: recurrence.map_or(0, |it| words(it.conv_kernel)),
            recurrence_full_attention_interval: recurrence
                .map_or(0, |it| words(it.full_attention_interval)),
            moe: tenta_serving::plugin::MoeShapeRepr::of(shape.moe.as_ref()),
            stream: tenta_serving::plugin::StreamShapeRepr::of(shape.stream.as_ref()),
            kv_layout: tenta_serving::plugin::KvLayoutRepr::of(shape.kv_layout.as_ref()),
            suppressed: snapshot.suppressed(),
        },
        pinned_model_hash: hash(snapshot.model_pin())?,
        pinned_processors_hash: hash(snapshot.processors_pin())?,
        pinned_configuration_hash: hash(snapshot.configuration_pin())?,
        snapshot_hash: hash(snapshot.hash())?,
    })
}

/// **What a placement word was asked, beside the shape**: the cache pair a pool block is sized in,
/// or the seats, window and pass a working set is sized for. A refusal names it when the shape is
/// not the cause.
#[derive(Clone, Copy, Debug)]
enum PlacementAsked {
    Pair(u32, u32),
    WorkingSet {
        seats: u64,
        positions: u64,
        chunk: u64,
    },
}

/// A cache encoding tag by its catalogue name.
fn encoding_name(tag: u32) -> String {
    use tenta_serving::plugin::KvBlockBytesRepr as Kv;
    match tag {
        Kv::ENCODING_FP16 => "fp16".to_owned(),
        Kv::ENCODING_INT4 => "int4".to_owned(),
        Kv::ENCODING_FP8_E4M3 => "fp8-e4m3".to_owned(),
        other => format!("tag {other}"),
    }
}

/// **Why a placement word was refused, said with its cause** (TF-P02-077 review M-6 and its
/// second review's R2-M1). The ABI carries a status, not a reason, so an `INVALID` answer is
/// told apart by one more question: a pool block in fp16/fp16, which every engine answers for a
/// shape it runs.
///
/// - **That is refused too:** the backend runs no engine for the shape, said with the shape —
///   the AMD backend runs no Qwen3.5 0.8B or 4B, and its placement words refuse them before a byte
///   is uploaded.
/// - **That is answered:** the shape runs, and what was refused is what the word asked beside it —
///   a cache pair the shape's engine reads no cache of (the qwen38 27B's mixed engine and
///   `int4/fp16`), or a working set of seats, window and pass the backend does not cut. The line
///   names that, so an operator is not told a model it runs is a shape it does not.
/// - **That fails another way:** the answer is not known, and the line says so.
///
/// Any refusal other than `INVALID` (a busy, draining or lost device, a panic, a transport fault)
/// is passed on as it was.
///
/// **Every line ends with the backend's own sentence** (`reason`, its group 39 record of the refused word, ABI 42) where
/// it recorded one, whole: a refusal by name (NVIDIA's `MUSE_GLIMMER_EXACT_REFUSED` under `--decode-precision exact`)
/// reaches the operator as the backend wrote it, not as a status (TF-P02-141).
fn placement_refusal_cause(
    backend: &str,
    doing: &str,
    shape: &ModelShapeRepr,
    asked: PlacementAsked,
    refusal: &tenta_serving::plugin::PluginRefusal,
    shape_alone: Option<&Result<(), tenta_serving::plugin::PluginRefusal>>,
    reason: Option<&str>,
) -> io::Error {
    let said = placement_refusal_said(backend, doing, shape, asked, refusal, shape_alone);
    match reason {
        Some(reason) => io::Error::other(format!("{said} ({reason})")),
        None => said,
    }
}

/// [`placement_refusal_cause`]'s line before the backend's own sentence.
fn placement_refusal_said(
    backend: &str,
    doing: &str,
    shape: &ModelShapeRepr,
    asked: PlacementAsked,
    refusal: &tenta_serving::plugin::PluginRefusal,
    shape_alone: Option<&Result<(), tenta_serving::plugin::PluginRefusal>>,
) -> io::Error {
    let invalid = |refusal: &tenta_serving::plugin::PluginRefusal| {
        matches!(
            refusal,
            tenta_serving::plugin::PluginRefusal::PluginRefused {
                status: tenta_serving::plugin::Status::INVALID,
                ..
            }
        )
    };
    if !invalid(refusal) {
        return refused(doing, refusal);
    }
    match shape_alone {
        Some(Err(shape_refusal)) if invalid(shape_refusal) => {
            let recurrence = if shape.recurrence_present == 0 {
                String::new()
            } else {
                format!(
                    ", a recurrence of {} value heads over {} key heads with every {}th layer \
                     attention",
                    shape.recurrence_value_heads,
                    shape.recurrence_key_heads,
                    shape.recurrence_full_attention_interval
                )
            };
            io::Error::other(format!(
                "{doing}: the `{backend}` backend runs no engine for this model's shape ({} layers \
                 of width {}, {} query heads of {} over {} key heads{recurrence}), so it is \
                 refused before any load ({refusal}; a pool block in fp16/fp16 is refused too)",
                shape.layers, shape.hidden, shape.query_heads, shape.head_dim, shape.kv_heads
            ))
        }
        Some(Ok(())) => {
            let what = match asked {
                PlacementAsked::Pair(keys, values) => format!(
                    "a cache of {} keys beside {} values: its engine for this model reads no such \
                     cache (it sizes the model's fp16/fp16 cache); declare another pair",
                    encoding_name(keys),
                    encoding_name(values)
                ),
                PlacementAsked::WorkingSet {
                    seats,
                    positions,
                    chunk,
                } => format!(
                    "a working set of {seats} seats of {positions} positions in passes of {chunk} \
                     (it sizes the model's fp16/fp16 cache, so the shape is not the cause)"
                ),
            };
            io::Error::other(format!(
                "{doing}: the `{backend}` backend refused {what}; it is refused before any load \
                 ({refusal})"
            ))
        }
        Some(Err(other)) => io::Error::other(format!(
            "{doing}: the `{backend}` backend refused it ({refusal}), and asking the same shape in \
             fp16/fp16 to tell whether the shape is the cause failed too ({other})"
        )),
        None => refused(doing, refusal),
    }
}

/// **Whether a refused window report means "this model has no disk tier"** (ADR-0040): the group
/// is absent — which the host adapter answers as `CapabilityWithoutFunction` before the plugin is
/// reached, the one undeclared answer check 25 admits (`CapabilityWithoutGroup` is kept for a
/// declaration whose group is missing) — or the backend refused the question (`INVALID`,
/// `UNSUPPORTED`). Any other refusal —
/// a busy, draining or lost device, a panic, a malformed answer, a transport fault — is a fault of
/// its own, and stops the start with what it was.
fn no_disk_tier(refusal: &tenta_serving::plugin::PluginRefusal) -> bool {
    matches!(
        refusal,
        tenta_serving::plugin::PluginRefusal::CapabilityWithoutFunction { .. }
            | tenta_serving::plugin::PluginRefusal::CapabilityWithoutGroup { .. }
            | tenta_serving::plugin::PluginRefusal::PluginRefused {
                status: tenta_serving::plugin::Status::INVALID
                    | tenta_serving::plugin::Status::UNSUPPORTED,
                ..
            }
    )
}

/// **A graph account's tiers** (the ADR-0047 amendment of 2026-12-01: the card alone under `--vram` holds a card's graphs, and
/// `--ram` never cuts it): a report of one tier from a device whose memory is not the host's own (a discrete NVIDIA card, whose
/// report answers one tier for the text road's placement) is read as two, the card's memory beside the host's, so its graph
/// account has a device limit of the card and a host limit of host memory under `--ram`. A card its architecture makes discrete
/// on a host whose total is not read (no `/proc/meminfo`: Windows) takes the available memory for the total. A device whose
/// memory is the host's (the GB10, the Apple GPU, the CPU) keeps its one budget, and a report of two tiers is as it is.
pub(crate) fn graph_tiers_of(
    mut report: tenta_serving::plugin::PlacementCapabilitiesRepr,
    discrete_by_architecture: bool,
    host_total: Option<u64>,
    host_available: Option<u64>,
) -> tenta_serving::plugin::PlacementCapabilitiesRepr {
    use tenta_serving::plugin::PlacementCapabilitiesRepr as Report;
    let one_tier = report.tier_count == Report::ONE_TIER;
    if !one_tier
        || crate::memory_ceiling::device_is_unified(
            discrete_by_architecture,
            one_tier,
            report.device_total,
            host_total,
        )
    {
        return report;
    }
    let Some(available) = host_available else {
        return report;
    };
    let total = host_total.unwrap_or(available);
    report.tier_count = Report::TWO_TIERS;
    report.host_total = total;
    report.host_free = available.min(total);
    report
}

#[cfg(test)]
mod tests {
    /// **A discrete card's graph account has the card as its device tier** (the ADR-0047 amendment of 2026-12-01): a
    /// one-tier report of a 24 GiB card on a 64 GiB host is read as two tiers, the card beside 40 GiB of host memory free,
    /// so the account's device limit is the card's and `--ram` cuts only its host limit; a card its architecture makes
    /// discrete is read so whatever its size, and on a host whose total is not read (Windows) with its available memory for the
    /// total; the GB10 (a 120 GiB device on a 128 GiB host) keeps its one budget, as does a report already of two tiers or a
    /// host whose memory was not read at all.
    ///
    /// **Mutation.** Read every one-tier report as two, read none, or take the host's free figure past its total: an
    /// assertion fails.
    #[test]
    fn a_discrete_cards_graph_account_has_the_card_as_its_device_tier() {
        use tenta_serving::plugin::PlacementCapabilitiesRepr as Report;
        const GIB: u64 = 1 << 30;
        let report = |tiers, total| Report {
            struct_size: std::mem::size_of::<Report>(),
            tier_count: tiers,
            reserved: 0,
            device_free: total - GIB,
            device_total: total,
            host_free: 0,
            host_total: 0,
            allocation_granule: 4096,
            alignment: 4096,
            driver_headroom: 2 * GIB,
            block_positions: 16,
            prefill_chunk_positions: 256,
        };
        let card = super::graph_tiers_of(
            report(Report::ONE_TIER, 24 * GIB),
            false,
            Some(64 * GIB),
            Some(40 * GIB),
        );
        assert_eq!(
            (
                card.tier_count,
                card.host_total,
                card.host_free,
                card.device_free
            ),
            (Report::TWO_TIERS, 64 * GIB, 40 * GIB, 23 * GIB)
        );
        let limits = tenta_serving::placement::graph_limit_of_report(
            &card,
            &tenta_serving::placement::SystemMemory::from_os_available(16 * GIB),
            u64::MAX,
        )
        .unwrap();
        assert_eq!(limits.device, Some(21 * GIB));
        assert_eq!(limits.host, 16 * GIB - (256 << 20));
        let big_discrete = super::graph_tiers_of(
            report(Report::ONE_TIER, 48 * GIB),
            true,
            Some(64 * GIB),
            Some(40 * GIB),
        );
        assert_eq!(big_discrete.tier_count, Report::TWO_TIERS);
        let past = super::graph_tiers_of(
            report(Report::ONE_TIER, 24 * GIB),
            false,
            Some(64 * GIB),
            Some(80 * GIB),
        );
        assert_eq!(past.host_free, 64 * GIB);
        let gb10 = report(Report::ONE_TIER, 120 * GIB);
        assert_eq!(
            super::graph_tiers_of(gb10, false, Some(128 * GIB), Some(100 * GIB)),
            gb10
        );
        // a discrete card on a host whose total is not read (Windows): the available memory stands for it
        let windows = super::graph_tiers_of(
            report(Report::ONE_TIER, 24 * GIB),
            true,
            None,
            Some(40 * GIB),
        );
        assert_eq!(
            (windows.tier_count, windows.host_total, windows.host_free),
            (Report::TWO_TIERS, 40 * GIB, 40 * GIB)
        );
        assert!(windows.admit().is_ok());
        assert!(card.admit().is_ok());
        // nothing read of the host at all: the report as it is
        let unread = report(Report::ONE_TIER, 24 * GIB);
        assert_eq!(super::graph_tiers_of(unread, true, None, None), unread);
        // a device of unknown kind on a host whose total is not read is taken for one memory
        assert_eq!(
            super::graph_tiers_of(unread, false, None, Some(40 * GIB)),
            unread
        );
        let mut two = report(Report::TWO_TIERS, 32 * GIB);
        two.host_total = 64 * GIB;
        two.host_free = 30 * GIB;
        assert_eq!(
            super::graph_tiers_of(two, false, Some(64 * GIB), Some(40 * GIB)),
            two
        );
    }

    /// **A drafter the operator wrote keeps its refusal at the attach; one they did not write never
    /// makes a start fail** (owner, 2026-11-16; the GB10's one-depth tier refuses the attach of a
    /// drafter whose ring would take the card below one request's floor): the written one's start
    /// ends with the model, the backend's sentence and the ways out, of the attach's own kind;
    /// the unwritten one serves under `none reason="attach refused: .."`.
    ///
    /// **Mutation.** Serve without a written drafter whose attach was refused: this fails.
    #[test]
    fn a_written_drafters_refused_attach_ends_the_start() {
        let refusal = std::io::Error::new(
            std::io::ErrorKind::OutOfMemory,
            "the drafter's ring leaves the tier's card below one request's floor",
        );
        let ended = super::refused_attach("qwen", true, &refusal).unwrap_err();
        assert_eq!(ended.kind(), std::io::ErrorKind::OutOfMemory);
        let text = ended.to_string();
        assert!(text.starts_with("model `qwen`: the drafter `--drafter on` asks for was refused"));
        assert!(
            text.contains("the drafter's ring leaves the tier's card below one request's floor")
        );
        assert!(text.contains("drop `--drafter on`"));
        assert_eq!(
            super::refused_attach("qwen", false, &refusal).unwrap(),
            "none reason=\"attach refused: the drafter's ring leaves the tier's card below one \
                 request's floor\""
        );
    }

    /// **A drafter the operator wrote that does not load ends the start by name; one they did not
    /// write is left out** (owner, 2026-11-16: a written `--drafter on` keeps its refusal; before
    /// this a written drafter whose source row, conversion or load failed, or whose model was not
    /// its target, was left out under a `drafter=none` line and the command served without it).
    ///
    /// **Mutation.** Leave a written drafter that did not load out quietly: this fails.
    #[test]
    fn a_written_drafter_that_did_not_load_ends_the_start() {
        let refusal = std::io::Error::new(
            std::io::ErrorKind::OutOfMemory,
            "took-more-than-planned planned_bytes=10 measured_bytes=20",
        );
        let ended = super::unloaded_drafter("qwen", true, &refusal).unwrap_err();
        assert_eq!(ended.kind(), std::io::ErrorKind::OutOfMemory);
        assert_eq!(
            ended.to_string(),
            "model `qwen`: the drafter `--drafter on` asks for did not load: \
             took-more-than-planned planned_bytes=10 measured_bytes=20; drop `--drafter on` to \
             serve without it"
        );
        super::unloaded_drafter("qwen", false, &refusal).expect("left out, the start goes on");
        // **and at its plan**: a drafter the catalogue names for the file that no candidate's plan
        // placed (the target fills the card, an offline fetch, a backend that runs none)
        let skipped = [
            "dflash2: the-target-fills-the-card".to_owned(),
            "mtp: not placed on this card/backend (see the line above)".to_owned(),
        ];
        let kind = std::io::ErrorKind::Unsupported;
        let ended = super::unplanned_drafter("qwen", true, &skipped, kind).unwrap_err();
        assert_eq!(ended.kind(), kind);
        assert_eq!(
            ended.to_string(),
            "model `qwen`: the drafter `--drafter on` asks for did not load: no plan places it: \
             dflash2: the-target-fills-the-card; mtp: not placed on this card/backend (see the \
             line above); drop `--drafter on` to serve without it"
        );
        assert_eq!(
            super::unplanned_drafter("qwen", false, &skipped, kind).expect("left out"),
            skipped.join("; ")
        );
        // no candidate was asked: nothing is refused, written or not
        assert_eq!(
            super::unplanned_drafter("qwen", true, &[], kind).expect("none asked"),
            ""
        );
        // **and with none catalogued**: a written `--drafter on` for one served model ends the start by name, an
        // unwritten one serves without it
        let reason = "no pinned drafter is catalogued for this model file";
        let ended = super::uncatalogued_drafter("gemma", true, reason).unwrap_err();
        assert_eq!(ended.kind(), std::io::ErrorKind::Unsupported);
        assert_eq!(
            ended.to_string(),
            "model `gemma`: the drafter `--drafter on` asks for did not load: no pinned drafter is \
             catalogued for this model file; drop `--drafter on` to serve without it"
        );
        super::uncatalogued_drafter("gemma", false, reason).expect("served without one");
    }

    #[test]
    fn the_host_copy_ends_before_the_target_and_is_not_device_slack() {
        let granule = 16_384;
        let arena = 1_872_625_664;
        let image = 1_872_623_616;
        let slack = 64 * granule;
        let (driver, other) = (800_000_000, 900_000_000);
        let upload = arena + image;
        let peak = upload + driver + other + slack;
        let room =
            |serving| super::with_drafter_upload(serving, upload, (driver, granule), || other);
        assert_eq!(room(peak - 1), peak);
        assert_eq!(room(peak), peak);
        assert_eq!(room(60_000_000_000), 60_000_000_000);
        assert_eq!(
            super::with_drafter_upload(19, 0, (driver, granule), || panic!()),
            19
        );
        assert_eq!(
            super::with_drafter_upload(0, u64::MAX, (driver, granule), || other),
            u64::MAX
        );
        assert_eq!(super::load_allowance(arena, 0, granule), arena + slack);
    }

    /// **A drafter's load is held to its plan and the peak the plan keeps past the ceiling** (2026-11-16): NVIDIA's
    /// DFlash 2 on the GB10 holds its sealed image (2,220,364,800 B) from the seal to the attach beside a 2,313,173,504
    /// B plan, so the load that takes the image is within the allowance only with the peak counted; the host's
    /// converted copy the load gave back is added back on a unified card, so it counts neither for nor against the
    /// drafter.
    ///
    /// **Mutation.** Leave the peak out of `load_allowance`, or the freed copy out of `load_taken`: a row fails.
    #[test]
    fn a_drafter_load_is_held_to_its_plan_and_its_kept_peak() {
        let (planned, image, granule) = (2_313_173_504_u64, 2_220_364_800_u64, 4_096_u64);
        let slack = 64 * granule;
        assert_eq!(
            super::load_allowance(planned, image, granule),
            planned + image + slack
        );
        assert_eq!(super::load_allowance(planned, 0, 0), planned + 64);
        // the GB10's 32K start: the plugin's sealed image and a little more, the host's converted copy given back
        let (before, freed) = (100_000_000_000_u64, 2_220_364_800_u64);
        let after = before + freed - (image + 74_644_480);
        let taken = super::load_taken(before, after, freed);
        assert_eq!(taken, image + 74_644_480);
        assert!(
            taken <= super::load_allowance(planned, image, granule),
            "kept with its peak"
        );
        assert!(
            taken > super::load_allowance(0, 0, granule),
            "the image alone is past an allowance without the peak"
        );
        // no copy freed: the fall of the free memory itself
        assert_eq!(super::load_taken(10, 4, 0), 6);
        assert_eq!(super::load_taken(4, 10, 0), 0);
        // a load past its plan and its peak is given back
        assert!(
            super::load_taken(before, after - slack - planned, freed)
                > super::load_allowance(planned, image, granule)
        );
    }

    /// **A load's readings are worded for what each can prove** (Spark's and AMD's readings of 2026-11-19): a discrete
    /// card's host staging is seen after the last chunk and named past the plan only beyond the planned stage and the
    /// upload's own buffers; a unified card's is unmeasured, and after the seal the card holds the plan, a stage that
    /// outlived its seal named; and the load keeps on its card what its plan leaves there.
    ///
    /// **Mutation.** Compare the staged reading against the stage alone, the after-seal reading against the stage too,
    /// or hold the whole weights to the card under `AtMost`: an assertion fails.
    #[test]
    fn a_loads_readings_say_what_each_can_prove() {
        use super::{LoadSeen, load_seen_words, steady_on_card};
        use tenta_serving::placement::WeightsOnCard;
        const GIB: u64 = 1 << 30;
        let discrete = LoadSeen {
            card: None,
            card_stage: 0,
            host_stage: 19 * GIB,
            host_before: Some(60 * GIB),
        };
        // the arena and the upload's buffers: as planned; after the seal the arena is gone
        assert_eq!(
            load_seen_words(
                &discrete,
                (Some(41 * GIB - (200 << 20)), Some(59 * GIB)),
                None,
                0
            ),
            format!(
                "stage={} side=host-or-card reading=host-memory staged_seen={} host_after_seal={}",
                19 * GIB,
                19 * GIB + (200 << 20),
                GIB
            )
        );
        // more staged than the row says
        let words = load_seen_words(&discrete, (Some(20 * GIB), Some(59 * GIB)), None, 0);
        assert!(
            words.contains(&format!(
                "staged_seen={} staged_past_plan={}",
                40 * GIB,
                21 * GIB - (320 << 20) - (64 << 20)
            )),
            "{words}"
        );
        assert!(load_seen_words(&discrete, (None, None), None, 0).contains(
            "staged_seen=unmeasured reason=host-memory-unread host_after_seal=unmeasured"
        ));
        // a unified card: the plan beside what the card holds after; an arena that outlived the seal is named
        let unified = LoadSeen {
            card: Some((2 * GIB, 20 * GIB)),
            card_stage: 19 * GIB,
            host_stage: 0,
            host_before: Some(100 * GIB),
        };
        assert_eq!(
            load_seen_words(&unified, (Some(GIB), Some(GIB)), Some(23 * GIB), 3 * GIB),
            format!(
                "stage={} side=card planned={} staged_seen=unmeasured reason=device-free-is-host-memory \
                 after_seal={}",
                19 * GIB,
                23 * GIB,
                23 * GIB
            )
        );
        let words = load_seen_words(&unified, (None, None), Some(42 * GIB), 3 * GIB);
        assert!(
            words.ends_with(&format!(
                "after_seal={} after_seal_past_plan={}",
                42 * GIB,
                19 * GIB - (64 << 20)
            )),
            "{words}"
        );
        // what the load keeps on the card is what its plan leaves there
        assert_eq!(steady_on_card(19 * GIB, WeightsOnCard::Fit, GIB), 20 * GIB);
        assert_eq!(
            steady_on_card(19 * GIB, WeightsOnCard::Whole, GIB),
            20 * GIB
        );
        assert_eq!(
            steady_on_card(19 * GIB, WeightsOnCard::AtMost(8 * GIB), GIB),
            9 * GIB
        );
    }

    /// **A block is priced under the cache pair the sealed model runs** (the review of 846331075: the seal asked the
    /// block word under the declared pair, silently wrong where a backend answers a preferred cache role with another
    /// encoding): the effective plan's key and value roles where they name FP16 or FP8 E4M3, each half on its own,
    /// the declared tag for a half the plan does not say.
    ///
    /// **Mutation.** Read the declared pair whatever the plan says, or one role for both halves: an assertion fails.
    #[test]
    fn a_block_is_priced_under_the_cache_pair_the_model_runs() {
        use super::effective_cache_pair;
        use tenta_serving::plugin::KvBlockBytesRepr as Kv;
        use tenta_serving::plugin::precision_role as role;
        use tenta_serving::plugin::{PLAN_FP8_E4M3, PLAN_FP16, PrecisionRoleRepr};
        let entry = |role: u32, encoding: u32| PrecisionRoleRepr {
            struct_size: std::mem::size_of::<PrecisionRoleRepr>(),
            role,
            requirement: PrecisionRoleRepr::PREFERRED,
            encoding,
            reason: 0,
            parameters: [0; 4],
        };
        let fp16 = (Kv::ENCODING_FP16, Kv::ENCODING_FP16);
        let fp8 = (Kv::ENCODING_FP8_E4M3, Kv::ENCODING_FP8_E4M3);
        // no plan group, or a plan that lists no cache role: the declared pair
        assert_eq!(effective_cache_pair(None, fp8), fp8);
        assert_eq!(effective_cache_pair(Some(&[]), fp8), fp8);
        // FP8 declared, the backend answered FP16 for both
        let downgraded = [
            entry(role::KV_CACHE_KEY, PLAN_FP16),
            entry(role::KV_CACHE_VALUE, PLAN_FP16),
        ];
        assert_eq!(effective_cache_pair(Some(&downgraded), fp8), fp16);
        // each half on its own
        let split = [
            entry(role::KV_CACHE_KEY, PLAN_FP8_E4M3),
            entry(role::KV_CACHE_VALUE, PLAN_FP16),
        ];
        assert_eq!(
            effective_cache_pair(Some(&split), fp16),
            (Kv::ENCODING_FP8_E4M3, Kv::ENCODING_FP16)
        );
        // native: the declared tag
        let native = [entry(role::KV_CACHE_KEY, PrecisionRoleRepr::NATIVE)];
        assert_eq!(effective_cache_pair(Some(&native), fp8), fp8);
    }

    /// **A refused voice request is read through its record only where the backend was sent the word**: for a refusal
    /// the plugin answered, a `BUSY` with a memory record is no room now, an `INVALID` is the request at fault, and
    /// everything else is the executor's, each told the record; for a refusal the host's adapter made before the
    /// plugin, nothing of the record reaches the client and nothing is told to retry, whatever stands on the device.
    ///
    /// **Mutation.** Relay the record or answer anything but the executor's for the adapter's refusal; answer no-room
    /// for a `BUSY` whose record is not memory; answer the executor's for an `INVALID`: an assertion fails.
    #[test]
    fn a_refused_voice_request_is_read_through_its_own_record_alone() {
        use super::{SpeechKind as Kind, SpeechStatus as Status, SpeechVerdict, speech_verdict};
        let bare = "speaking a request: the plugin refused synthesize";
        let memory = Some((true, "memory", "the card has no room for it"));
        let other = Some((false, "other", "the fault of the pass"));
        let never = Some((
            false,
            "other",
            "the request's frames need 9 working bytes and the voice's working set is 8 bytes: no retry serves it",
        ));
        // the plugin's own answers
        assert_eq!(
            speech_verdict(bare, Status::Busy, memory),
            SpeechVerdict {
                text: format!("{bare} (reason memory: the card has no room for it)"),
                kind: Kind::NoRoom,
            }
        );
        let at_fault = speech_verdict(bare, Status::Invalid, never);
        assert_eq!(at_fault.kind, Kind::RequestAtFault);
        assert!(at_fault.text.ends_with(": no retry serves it)"));
        // an INVALID with no record, and one beside a memory record that is then its own: still the request
        assert_eq!(
            speech_verdict(bare, Status::Invalid, None).kind,
            Kind::RequestAtFault
        );
        assert_eq!(
            speech_verdict(bare, Status::Invalid, memory).kind,
            Kind::RequestAtFault
        );
        // a BUSY that is not for memory, a BUSY with no record, another status: the executor's, with the record
        let named = speech_verdict(bare, Status::Busy, other);
        assert_eq!(
            named.kind,
            Kind::Executor,
            "a BUSY that is not for memory was told to retry"
        );
        assert!(
            named
                .text
                .ends_with("(reason other: the fault of the pass)")
        );
        assert_eq!(
            speech_verdict(bare, Status::Busy, None).kind,
            Kind::Executor
        );
        assert_eq!(
            speech_verdict(bare, Status::Other, memory).kind,
            Kind::Executor
        );
        // a refusal the host's adapter made before the plugin: the backend was never sent the word, so the record on
        // the device is an earlier word's; the status alone, nothing relayed, nothing retried
        for record in [memory, other, never, None] {
            assert_eq!(
                speech_verdict(bare, Status::NotThePlugins, record),
                SpeechVerdict {
                    text: bare.to_owned(),
                    kind: Kind::Executor,
                }
            );
        }
    }

    /// **A record's detail cannot break the line it is printed on**: control characters become spaces and a double
    /// quote a single one.
    #[test]
    fn a_records_detail_cannot_break_its_line() {
        assert_eq!(
            super::quoted_detail("a \"quoted\" word\nand a second line\t.\u{2028}x"),
            "a 'quoted' word and a second line . x"
        );
    }

    /// **A model's pool block costs the sum over everything that holds it** (the review of 846331075: a span and a
    /// tensor group were told no figure, so the pair lost the own-cache give and its byte-denominated wants): a group
    /// of two ranks is the two ranks' block costs summed over the cached layers, a span of stages one layer's bytes over
    /// every stage's cached layers, one card one layer's bytes over the shape's cached layers; a word that did not answer is unknown.
    ///
    /// **A rank's figure is one cached layer's** (group 25's contract): summed without the layers, NemoChonk Nano's pair
    /// was told 10,240 bytes for a block of 81,920, so a verify short of room asked its cache for eight times the
    /// blocks it lacked and was given none (2026-12-26).
    ///
    /// **Mutation.** Tell a group one rank's cost or one layer's, or a span the loading stage's layers alone: an
    /// assertion fails.
    #[test]
    fn a_pool_block_costs_the_sum_over_what_holds_it() {
        use super::pool_block_bytes;
        // the AMD pair: each rank holds its key heads' share, together one card's block
        assert_eq!(
            pool_block_bytes(Some(&[32_768, 32_768]), None, Some((65_536, 16))),
            pool_block_bytes(None, None, Some((65_536, 16)))
        );
        // NemoChonk Nano's pair: the second card holds the index too
        assert_eq!(
            pool_block_bytes(Some(&[4_096, 6_144]), None, Some((10_240, 8))),
            Some(81_920)
        );
        // a span by layers: 10 cached layers on the first card, 6 on the second
        assert_eq!(
            pool_block_bytes(None, Some(&[10, 6]), Some((65_536, 16))),
            Some(1_048_576)
        );
        // one card
        assert_eq!(
            pool_block_bytes(None, None, Some((65_536, 16))),
            Some(1_048_576)
        );
        // unknown: no answer, or nothing cached
        assert_eq!(pool_block_bytes(None, None, None), None);
        assert_eq!(pool_block_bytes(None, Some(&[10, 6]), None), None);
        assert_eq!(pool_block_bytes(Some(&[4_096, 6_144]), None, None), None);
        assert_eq!(pool_block_bytes(Some(&[0, 0]), None, Some((0, 8))), None);
        // and card by card, in the order the cards hold it; the parts sum to the whole
        use super::pool_block_bytes_by_card as by_card;
        assert_eq!(
            by_card(Some(&[4_096, 6_144]), None, Some((10_240, 8))),
            vec![32_768, 49_152]
        );
        assert!(by_card(Some(&[4_096, 6_144]), None, None).is_empty());
        // a drafter ring's ask is counted by the same block: a card's 2 MiB over 32 cached layers takes a ring of 92 MiB in
        // 46 blocks, not 32 times as many
        let pair = by_card(Some(&[65_536, 65_536]), None, Some((131_072, 32)));
        assert_eq!(pair, vec![2 << 20, 2 << 20]);
        assert_eq!(
            crate::backend::ring_blocks_by_card(&[92 << 20, 92 << 20], &pair),
            Some(46)
        );
        assert_eq!(
            by_card(None, Some(&[10, 6]), Some((65_536, 16))),
            vec![655_360, 393_216]
        );
        assert_eq!(by_card(None, None, Some((65_536, 16))), vec![1_048_576]);
        assert!(by_card(None, None, None).is_empty());
        assert!(by_card(None, Some(&[10, 6]), None).is_empty());
        assert_eq!(
            by_card(None, Some(&[10, 6]), Some((65_536, 16)))
                .iter()
                .sum::<u64>(),
            pool_block_bytes(None, Some(&[10, 6]), Some((65_536, 16))).expect("a span")
        );
    }

    /// **A load peak is charged to the ceiling only where the memory past it cannot hold it** (2026-11-16): the GB10's
    /// default start keeps the 2,220,364,800 B image beside its 9,787,534,132 B past the ceiling; a room smaller than
    /// the peak, and no ceiling at all (`run`, `bench`, `gate`), charge it to the plan, a group's to the loading rank's
    /// share; the card's room is the available memory less the ceiling and the driver's headroom, the host's the
    /// available memory less `--ram`.
    ///
    /// **Mutation.** Flip the comparison, keep an uncharged peak in the plan, charge it to another rank, or read no
    /// ceiling as room: a row fails.
    #[test]
    fn a_load_peak_is_charged_only_where_the_room_past_the_ceiling_cannot_hold_it() {
        let image = 2_220_364_800_u64;
        assert!(!super::load_peak_charged(image, Some(9_787_534_132)));
        assert!(!super::load_peak_charged(image, Some(image)));
        assert!(super::load_peak_charged(image, Some(image - 1)));
        assert!(super::load_peak_charged(image, None));
        assert!(!super::load_peak_charged(0, None));
        // kept beside: the plan is unchanged and the load is allowed the peak
        let (mut device, mut ranks) = (2_313_173_504_u64, vec![]);
        assert_eq!(
            super::charge_card_peak(image, false, &mut device, &mut ranks),
            image
        );
        assert_eq!(device, 2_313_173_504);
        // charged: the plan carries it, and a group's loading rank, so the shares still sum to the plan
        assert_eq!(
            super::charge_card_peak(image, true, &mut device, &mut ranks),
            0
        );
        assert_eq!(device, 2_313_173_504 + image);
        let (mut device, mut ranks) = (60_u64, vec![30_u64, 10, 20]);
        assert_eq!(super::charge_card_peak(5, true, &mut device, &mut ranks), 0);
        assert_eq!((device, ranks.as_slice()), (65, [35, 10, 20].as_slice()));
        assert_eq!(ranks.iter().sum::<u64>(), device);
        // the card's room past its ceiling
        let ceiling = crate::memory_ceiling::MemoryCeiling::device(None);
        assert_eq!(super::card_past_ceiling(None, 7), None);
        assert_eq!(
            super::card_past_ceiling(Some((ceiling, 90, 100, 120, 0)), 3),
            Some(7)
        );
        assert_eq!(
            super::card_past_ceiling(Some((ceiling, 90, 100, 120, 0)), 30),
            Some(0)
        );
        // the host's room past `--ram` (90 % by default)
        let ram = |available| {
            crate::memory_ceiling::RamState::new(
                crate::memory_ceiling::MemoryCeiling::ram(None),
                available,
                Some(200_000),
            )
            .expect("a ram ceiling")
        };
        assert_eq!(super::ram_past_ceiling(None), None);
        let past = super::ram_past_ceiling(Some(ram(Some(100_000)))).expect("a room");
        assert_eq!(past, 100_000 - ram(Some(100_000)).bytes().expect("bytes"));
        assert!(past > 0 && past < 100_000);
        assert_eq!(super::ram_past_ceiling(Some(ram(None))), None);
    }

    /// **A drafter set aside is counted until it is put back or dropped, and put back as it was** (the review of
    /// 463ffea69, its L1: the scripted host's tuple exercised none of this): set aside on a host, its plan and the prefetch
    /// it names leave the host and the prefetch list; a drafter held aside with an image counts it in the set-aside figure;
    /// dropped, the figure falls back; put back, the prefetch is in the list again, the plan the host's and the figure back
    /// where it was. (The image's bytes are read off a settled conversion's image, which this crate cannot build: no test
    /// here holds a converted image.)
    ///
    /// **Mutations (run).** Drop the `fetch_sub`: the figure stays up after the drop. Drop the `fetch_add`: it never
    /// rises. Restore no plan in `put_back`: the host plans no drafter after it.
    #[test]
    fn a_drafter_set_aside_is_counted_until_it_is_put_back_or_dropped() {
        use crate::DrafterAside;
        let _lock = behaviour_lock();
        let (_host, plugin) = fixture_host();
        let entry = tenta_serving::dflash::CATALOGUE.first().expect("an entry");
        let directory = std::env::temp_dir().join("tenta-set-aside-drafter");
        let plan = || super::DrafterPlan {
            entry,
            directory: Some(directory.clone()),
            device_bytes: 1,
            rank_bytes: Vec::new(),
            attach_bytes: 0,
            host_bytes: 0,
            mapped_host_bytes: 0,
            load_peak: 0,
            snapshot_section: 0,
            seat_ring: 0,
            drafting_pool: 0,
            priced_at: (0, 0),
        };
        let prefetch = || super::DrafterPrefetch {
            entry,
            directory: directory.clone(),
            conversion: super::DrafterConversion::Settled(Box::new(None)),
        };
        let ours = || {
            super::DRAFTER_PREFETCH
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .filter(|held| held.directory == directory)
                .count()
        };
        // set aside on the host: the plan and the prefetch leave it, and come back with put_back
        plugin.restore_drafter_plan("bielik", Some(plan()));
        super::DRAFTER_PREFETCH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(prefetch());
        let before = super::drafter_image_set_aside();
        let aside = plugin.set_aside("bielik").expect("a drafter planned");
        assert!(
            !plugin.plans_a_drafter_for("bielik"),
            "the plan stayed with the host"
        );
        assert_eq!(ours(), 0, "the prefetch stayed in the list");
        plugin.put_back(aside);
        assert!(
            plugin.plans_a_drafter_for("bielik"),
            "the plan did not come back"
        );
        assert_eq!(ours(), 1, "the prefetch did not come back");
        assert_eq!(super::drafter_image_set_aside(), before);
        // a drafter held aside with an image: counted, and uncounted when dropped or put back
        let held = super::SetAsideDrafter::holding("bielik", plan(), Vec::new(), 1_090_000_000);
        assert_eq!(super::drafter_image_set_aside(), before + 1_090_000_000);
        drop(held);
        assert_eq!(
            super::drafter_image_set_aside(),
            before,
            "the drop left the image counted"
        );
        let held =
            super::SetAsideDrafter::holding("bielik", plan(), vec![prefetch()], 1_090_000_000);
        plugin.put_back(held);
        assert_eq!(
            super::drafter_image_set_aside(),
            before,
            "put_back left the image counted as set aside"
        );
        assert_eq!(ours(), 2);
        // the prefetches this test pushed go
        super::DRAFTER_PREFETCH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|held| held.directory != directory);
        let _ = plugin.take_drafter_plan("bielik");
    }

    /// **A prefetch dropped while its conversion runs joins its thread** (the review of 4e3b6131d, its M1: dropped
    /// `Running`, the thread was detached and kept the drafter's source and its partial image in host memory, uncounted,
    /// until it exited): the drop returns only once the thread has ended.
    ///
    /// **Mutation (run).** Leave the prefetch without its `Drop`: the thread is still running when the drop returns.
    #[test]
    fn a_prefetch_dropped_while_it_converts_joins_its_thread() {
        let ended = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let signal = std::sync::Arc::clone(&ended);
        let prefetch = super::DrafterPrefetch {
            entry: tenta_serving::dflash::CATALOGUE.first().expect("an entry"),
            directory: std::env::temp_dir().join("tenta-prefetch-joined"),
            conversion: super::DrafterConversion::Running(std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(100));
                signal.store(true, std::sync::atomic::Ordering::SeqCst);
                Err(tenta_serving::ServingRefusal::ModelAdmissionRefused {
                    subject: "drafter conversion",
                    reason: "test".to_owned(),
                })
            })),
        };
        drop(prefetch);
        assert!(
            ended.load(std::sync::atomic::Ordering::SeqCst),
            "the conversion's thread still runs after its prefetch was dropped"
        );
    }

    /// **A settled conversion keeps the thread's answer for the load** (the M4's default Bielik
    /// start): settling joins the thread once, a second settle leaves the kept answer, and a thread
    /// that panicked settles to nothing, so the load converts again instead of failing.
    #[test]
    fn a_settled_drafter_conversion_keeps_its_answer_for_the_load() {
        let refusal = || tenta_serving::ServingRefusal::ModelAdmissionRefused {
            subject: "drafter conversion",
            reason: "test".to_owned(),
        };
        let mut conversion =
            super::DrafterConversion::Running(std::thread::spawn(move || Err(refusal())));
        conversion.settle();
        assert!(matches!(
            &conversion,
            super::DrafterConversion::Settled(settled) if matches!(**settled, Some(Err(_)))
        ));
        conversion.settle();
        assert!(matches!(conversion.into_image(), Some(Err(_))));
        let panicked = super::DrafterConversion::Running(std::thread::spawn(|| {
            panic!("the conversion's thread panics")
        }));
        assert!(panicked.into_image().is_none());
    }

    /// **The vision tower's start-up line** (TF-P02-136): the file's name, the profile, its card, the seats,
    /// the backend's region (rows an image may leave, bytes a seat), the plan and the measure, in
    /// the `tenta drafter=` shape; a card that answered no free bytes says `unread`.
    #[test]
    fn the_vision_tower_line_names_what_was_loaded() {
        assert_eq!(
            super::tower_line(
                ("mmproj-Qwen3.8-27B-BF16.gguf", "qwen3vl-vision-tower"),
                2,
                8,
                (4096, 41_943_040),
                (1_600_000_000, 335_544_320, 268_435_456),
                Some(1_234),
                2.04,
            ),
            "tenta vision_tower=mmproj-Qwen3.8-27B-BF16.gguf profile=qwen3vl-vision-tower card=2 \
             seats=8 rows_per_image_max=4096 region_bytes_per_seat=41943040 \
             planned_device_bytes=1600000000 planned_host_bytes=335544320 pictures_bytes_max=268435456 \
             measured_device_bytes=1234 loaded_s=2.0"
        );
        assert!(
            super::tower_line(("t", "p"), 0, 1, (1, 1), (0, 0, 0), None, 0.0)
                .contains("measured_device_bytes=unread")
        );
    }

    /// **A backend whose engine does not run a tower refuses it by profile and backend** (ADR-0016 amendment of
    /// 2026-12-23), where its load capability may answer a profile it does not know; Qwen3-VL's tower stays every
    /// backend's.
    #[test]
    fn a_tower_no_engine_runs_is_refused_by_name() {
        use crate::backend::{Backend, runs_tower, tower_on_the_last_card};
        let nano = tenta_serving::vision_artifact::NEMOCHONK_VISION_PROFILE_NAME;
        for backend in [Backend::Amd, Backend::Cpu] {
            assert!(runs_tower(
                backend,
                tenta_serving::vision_artifact::VISION_PROFILE
            ));
            let runs = matches!(backend, Backend::Amd);
            assert_eq!(runs_tower(backend, nano), runs, "{}", backend.as_str());
            assert_eq!(tower_on_the_last_card(backend, nano), runs);
            assert!(!tower_on_the_last_card(
                backend,
                tenta_serving::vision_artifact::VISION_PROFILE
            ));
            let said = super::tower_not_run("t.gguf", nano, backend);
            for part in ["--mmproj t.gguf", nano, backend.as_str()] {
                assert!(said.contains(part), "{part}: {said}");
            }
        }
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        assert!(runs_tower(Backend::AppleGpu, nano));
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        assert!(runs_tower(Backend::Nvidia, nano));
    }

    /// **A span of layers takes the rows of the towers its first card reads, and no other**: Nano's on NVIDIA; anywhere
    /// else the start is refused with the file, the tower's profile and the backend.
    ///
    /// **Mutation.** Answer for every tower of a listed backend, or for every backend of Nano's tower: this fails.
    #[test]
    fn a_span_of_layers_names_the_tower_it_does_not_read() {
        use crate::backend::{Backend, pairs_a_tower_with_a_span};
        use tenta_serving::vision_artifact::{NEMOCHONK_VISION_PROFILE_NAME, VISION_PROFILE};
        for backend in [Backend::Amd, Backend::Cpu] {
            for profile in [NEMOCHONK_VISION_PROFILE_NAME, VISION_PROFILE] {
                assert!(
                    !pairs_a_tower_with_a_span(backend, profile),
                    "{}",
                    backend.as_str()
                );
                let said = super::tower_not_spanned("t.gguf", profile, backend);
                for part in [
                    "--mmproj t.gguf",
                    profile,
                    backend.as_str(),
                    "by its layers",
                ] {
                    assert!(said.contains(part), "{part}: {said}");
                }
            }
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        {
            assert!(pairs_a_tower_with_a_span(
                Backend::Nvidia,
                NEMOCHONK_VISION_PROFILE_NAME
            ));
            assert!(!pairs_a_tower_with_a_span(Backend::Nvidia, VISION_PROFILE));
        }
    }

    /// **Group 26 is asked only of a declaration that makes it present** (S24-12b-i review L4): the
    /// five predicates its presence names, never bit 27 alone.
    ///
    /// **Mutation caught:** reading bit 27 alone calls a table a declaration without its other
    /// predicates does not offer.
    #[test]
    fn the_composition_word_needs_every_predicate_of_its_group() {
        use tenta_serving::plugin::CapabilityPredicate as P;
        let all = [
            P::ModelArtifactLoad,
            P::ModelExecutionState,
            P::DeviceSpan,
            P::TensorSpan,
            P::TensorComposition,
        ];
        let bits = |set: &[P]| set.iter().fold(0_u64, |bits, p| bits | (1 << p.bit()));
        assert!(super::composition_predicates_declared(bits(&all)));
        assert!(!super::composition_predicates_declared(bits(&[
            P::TensorComposition
        ])));
        for dropped in 0..all.len() {
            let mut fewer = all.to_vec();
            fewer.remove(dropped);
            assert!(
                !super::composition_predicates_declared(bits(&fewer)),
                "{:?} dropped",
                all[dropped]
            );
        }
    }

    use super::OriginalPublicationBody;
    use super::{LoadArtifact, LoadChunk, PluginSession, WorkspacePlan};
    use std::num::NonZeroUsize;
    use tenta_serving::placement::{KvPoolSize, WeightsOnCard};
    use tenta_serving::plugin::EventRetentionPolicy;
    use tenta_serving::plugin::fixture::{
        InProcessAdapter, TrustedExecutionHost, behaviour_lock, canonical_fixture_chunk_hash,
        canonical_fixture_hash, canonical_fixture_manifest, canonical_fixture_payload,
        canonical_fixture_snapshot, conforming_tables, model_resource_snapshot, refuse_after,
        refuse_only, refuse_only_with,
    };
    use tenta_serving::plugin::{GroupFunction, Status};
    use tenta_serving::{ModelStepExecutor, RequestSlotId};

    /// **An admission refusal fences the slot**: a file that is not there has no family, its preparation is refused at
    /// admission with nothing past it entered, the refusal is retained, and a second preparation answers that same
    /// cause without entering again.
    #[test]
    fn an_admission_refusal_fences_the_original_slot() {
        let slot = super::OriginalPreparedSourceSlot::prepare(
            0,
            tenta_serving::moe_artifact::RoutedEngine::Declared,
            tenta_serving::products::ProductTable::of_backend(
                tenta_serving::graph::AMD_REALIZATION_ID,
                tenta_serving::producer::WeightBridges::NONE,
            ),
        );
        let missing = std::env::temp_dir().join(format!(
            "tf-original-profile-missing-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("the test clock follows the epoch")
                .as_nanos()
        ));
        assert!(!missing.exists());
        assert!(slot.family_original(&missing).is_err());
        assert!(slot.prepare_original(&missing).is_err());
        let original_cause = {
            let body = slot
                .borrow_original()
                .expect("the original body is retained");
            body.admission_refusal()
                .expect("the raw refusal is retained")
                .serving()
                .expect("the original serving cause") as *const _
        };
        assert!(slot.prepare_original(&missing).is_err());
        let body = slot
            .borrow_original()
            .expect("the refused body is retained");
        assert_eq!(
            original_cause,
            body.admission_refusal()
                .expect("the first refusal remains")
                .serving()
                .expect("the original serving cause") as *const _
        );
        // The first preparation entered and was refused at admission (ADR-0070: nothing identifies a file before it is
        // admitted, so the schema is built before the file is read); the second is refused by the retained cause.
        assert!(body.preparation_entered);
        assert!(
            body.production().is_some(),
            "the original producer is retained"
        );
        assert!(body.pending_source.is_none());
        assert!(body.ready.is_none());
        assert!(!body.encode_entered);
        assert!(!body.share_entered);
        // The admission runs inside the producer's pass, so the slot's first cause is the producer's; the admission's own
        // refusal is the one retained above.
        assert_eq!(body.first_cause, Some(super::SourceSlotCause::Producer));
    }

    /// **Each placement helper keeps its own doc comment** (TF-P02-077 second review LOW 1, third
    /// review LOW 1): twice a new function's doc was inserted under an existing one's, and rustdoc
    /// then gave both paragraphs to the new function and none to the old. The doc block directly
    /// above each function must be its own: it names what the function is.
    ///
    /// **Mutation.** Insert a function with its doc between `read_placement`'s doc and its `fn`:
    /// this fails.
    #[test]
    fn each_placement_helper_keeps_its_own_doc_comment() {
        let source = include_str!("plugin_session.rs");
        let production = source
            .split("#[cfg(test)]\nmod tests")
            .next()
            .expect("production");
        for (function, own) in [
            (
                "    fn read_placement(",
                "The three words, on a device this host opened.",
            ),
            (
                "    fn placement_refusal(",
                "A refused placement word, said with its cause",
            ),
            ("fn no_disk_tier(", "Whether a refused window report means"),
            (
                "fn placement_refusal_cause(",
                "Why a placement word was refused",
            ),
        ] {
            let at = production
                .find(function)
                .unwrap_or_else(|| panic!("{function}"));
            let doc: Vec<&str> = production[..at]
                .lines()
                .rev()
                .take_while(|line| line.trim_start().starts_with("///"))
                .collect();
            assert!(
                doc.iter().any(|line| line.contains(own)),
                "{function}: its doc block is {doc:?}"
            );
            let others = [
                "The three words",
                "A refused placement word",
                "Whether a refused window",
            ];
            for other in others.iter().filter(|other| !own.starts_with(**other)) {
                assert!(
                    !doc.iter().any(|line| line.contains(other)),
                    "{function}: another function's doc ({other}) sits above it"
                );
            }
        }
    }

    /// The Qwen3.5 0.8B's shape, which the AMD backend runs no engine for.
    fn qwen35_08b_shape() -> tenta_serving::plugin::ModelShapeRepr {
        let mut shape = canonical_fixture_snapshot().shape;
        shape.layers = 24;
        shape.hidden = 1_024;
        shape.query_heads = 8;
        shape.head_dim = 256;
        shape.kv_heads = 2;
        shape.recurrence_present = 1;
        shape.recurrence_value_heads = 16;
        shape.recurrence_key_heads = 16;
        shape.recurrence_full_attention_interval = 4;
        shape
    }

    /// **A placement refused by name carries the backend's sentence whole** (TF-P02-141, the refusal gap): the working
    /// set NVIDIA refuses for Muse Glimmer under `--decode-precision exact` reaches the start's error as the backend
    /// recorded it (group 39), after the host's own line, on every road of the cause (a working set of a shape that runs,
    /// a busy device passed on); with no record the line is the host's alone.
    ///
    /// **Mutation caught:** the record dropped from any branch, or cut.
    #[test]
    fn a_placement_refused_by_name_carries_the_backends_sentence_whole() {
        use tenta_serving::plugin::PluginRefusal;
        let shape = qwen35_08b_shape();
        let sentence = "reason other: Muse Glimmer's exact products are not run on this road: its INT8 products                         are; drop --decode-precision exact";
        let asked = super::PlacementAsked::WorkingSet {
            seats: 8,
            positions: 8_192,
            chunk: 256,
        };
        let cause = |status, alone: Option<&Result<(), PluginRefusal>>, reason| {
            super::placement_refusal_cause(
                "nvidia",
                "sizing the working set of model `muse`",
                &shape,
                asked,
                &PluginRefusal::PluginRefused {
                    function: GroupFunction::WorkingSetBytes,
                    status,
                },
                alone,
                reason,
            )
            .to_string()
        };
        for (status, alone) in [(Status::INVALID, Some(&Ok(()))), (Status::BUSY, None)] {
            let text = cause(status, alone, Some(sentence));
            assert!(text.ends_with(&format!("({sentence})")), "{text}");
            assert!(
                text.starts_with("sizing the working set of model `muse`"),
                "{text}"
            );
            assert!(!cause(status, alone, None).contains("reason other"));
        }
    }

    /// **A placement word refused `INVALID` reads as the backend running no engine for the shape
    /// only when the shape alone is refused too** (TF-P02-077 review M-6 and its second review's
    /// R2-M1): `tenta run` with a Qwen3.5 0.8B on the AMD backend is refused before any load naming
    /// the backend and the widths; the qwen38 27B with an `int4/fp16` cache — whose fp16/fp16 pool
    /// block the backend sizes — is refused naming the pair, never as a shape AMD does not run; a
    /// working set refused for a shape that runs names the seats, window and pass. A busy or lost
    /// device is passed on as it was.
    ///
    /// **Mutation.** Report every `INVALID` as the shape (the second review's defect), or pass
    /// every refusal on unchanged: a case fails.
    #[test]
    fn a_placement_refusal_names_the_shape_only_when_the_shape_is_the_cause() {
        use tenta_serving::plugin::KvBlockBytesRepr as Kv;
        use tenta_serving::plugin::PluginRefusal;
        let shape = qwen35_08b_shape();
        let invalid = |function| PluginRefusal::PluginRefused {
            function,
            status: Status::INVALID,
        };
        let pair = super::PlacementAsked::Pair(Kv::ENCODING_INT4, Kv::ENCODING_FP16);
        let block = invalid(GroupFunction::GetKvBlockBytes);
        let cause = |asked, refusal: &PluginRefusal, alone: Option<&Result<(), PluginRefusal>>| {
            super::placement_refusal_cause(
                "amd",
                "sizing a pool block",
                &shape,
                asked,
                refusal,
                alone,
                None,
            )
            .to_string()
        };
        // The shape: the fp16/fp16 question is refused as well.
        let text = cause(pair, &block, Some(&Err(block.clone())));
        for needle in [
            "the `amd` backend runs no engine for this model's shape",
            "8 query heads of 256 over 2 key heads",
            "a recurrence of 16 value heads",
            "before any load",
        ] {
            assert!(text.contains(needle), "{needle}: {text}");
        }
        // The pair: the shape's fp16/fp16 block is answered.
        let text = cause(pair, &block, Some(&Ok(())));
        assert!(!text.contains("runs no engine"), "{text}");
        assert!(text.contains("int4 keys beside fp16 values"), "{text}");
        assert!(text.contains("declare another pair"), "{text}");
        // A working set the backend does not cut, for a shape it runs.
        let asked = super::PlacementAsked::WorkingSet {
            seats: 2,
            positions: 4_096,
            chunk: 256,
        };
        let text = cause(
            asked,
            &invalid(GroupFunction::WorkingSetBytes),
            Some(&Ok(())),
        );
        assert!(!text.contains("runs no engine"), "{text}");
        assert!(
            text.contains("2 seats of 4096 positions in passes of 256"),
            "{text}"
        );
        // A lost device is passed on as it was, and nothing more is asked.
        let lost = PluginRefusal::PluginRefused {
            function: GroupFunction::GetKvBlockBytes,
            status: Status::DEVICE_LOST,
        };
        let text = cause(pair, &lost, None);
        assert!(
            !text.contains("runs no engine") && !text.contains("refused a cache"),
            "{text}"
        );
    }

    /// **The cause is asked of the backend itself**, through the placement words a run sizes a
    /// model with: a backend that refuses every pool block is refused naming the shape, and one
    /// that sizes the pool block but refuses the working set is refused naming the working set,
    /// never the shape (TF-P02-077 second review R2-M1).
    ///
    /// **Mutation.** Skip the fp16/fp16 question and take the shape as the cause, or take it as
    /// answered: one of the two runs names the wrong cause.
    /// **A drafter that yielded its room is not planned, and the next derivation's yields replace
    /// it** (TF-P02-132): with a yield for the model the plan says its reason with both counts
    /// and holds no plan, written or not; once the yields are replaced (a replica's own derivation),
    /// the same name plans as it otherwise would (here: no drafter catalogued for the fixture file,
    /// served without one unwritten and refused by name under a written `--drafter on`).
    ///
    /// **Mutation.** Skip the yield check, check it after the catalogue, keep a stale yield, or
    /// leave a written drafter no plan places out quietly: this fails.
    #[test]
    fn a_yielded_drafter_is_not_planned_and_its_yield_does_not_outlive_its_derivation() {
        let _lock = behaviour_lock();
        let host = TrustedExecutionHost::from_owned(
            Box::new(InProcessAdapter::new(conforming_tables(), 1).expect("the fixture tables")),
            1,
            EventRetentionPolicy::new(NonZeroUsize::new(64).expect("nonzero")),
        )
        .expect("a trusted fixture host");
        let plugin = super::PluginHost {
            execution: host.execution(),
            port: std::rc::Rc::new(host.model_port()),
            ordinal: std::cell::Cell::new(0),
            chosen: crate::backend::Backend::Amd,
            missing_serving_group: None,
            registration: std::rc::Rc::new(()),
            startup: std::cell::RefCell::new(Some(fixture_startup())),
            sources: std::cell::RefCell::new(None),
            refused_sources: std::cell::RefCell::new(None),
            refused_parent: std::cell::RefCell::new(None),
            drafter_plans: std::cell::RefCell::new(Vec::new()),
            drafter_beside: std::cell::Cell::new(0),
            drafter_ordinal: std::cell::Cell::new(None),
            drafter_ranks: std::cell::Cell::new(1),
            drafter_cards: std::cell::RefCell::new(Vec::new()),
            drafter_split: std::cell::Cell::new(None),
            drafter_choice: std::cell::Cell::new(None),
            drafter_choice_per_file: std::cell::Cell::new(false),
            drafter_preference: std::cell::Cell::new(None),
            drafter_yielded: std::cell::RefCell::new(Vec::new()),
            row_ordinals: std::cell::RefCell::new(Vec::new()),
            held_host: std::cell::Cell::new(0),
            held_pageable: std::cell::Cell::new(0),
            tower_plan: std::cell::Cell::new(None),
            tower_ordinal: std::cell::Cell::new(None),
            memory_ceiling: std::cell::Cell::new(None),
            first_readings: std::cell::RefCell::new(Vec::new()),
            default_shares: std::cell::RefCell::new(Vec::new()),
            seat_states: std::cell::RefCell::new(Vec::new()),
            seat_slopes: std::cell::RefCell::new(Vec::new()),
        };
        let shape = canonical_fixture_snapshot().shape;
        let manifest = tenta_serving::plugin::fixture::canonical_fixture_manifest();
        let address = tenta_serving::plugin::fixture::canonical_fixture_hash(&manifest);
        let name = "tf-p02-132-yielded";
        let plan_written = |written: bool| {
            plugin.plan_pinned_drafter(
                std::path::Path::new("/dev/null"),
                10,
                (true, written),
                (name, shape, 10, 2048, &manifest, address, None),
                0,
                (0, 0),
                None,
            )
        };
        let plan = || {
            plan_written(true).expect("a yielded drafter, written or not, refuses nothing");
        };
        // a count of none beside the drafter: the pool it would refuse (TF-P02-132b), the one yield
        // left since the owner decision of 2026-11-02
        plugin.set_drafter_yields(vec![(name.to_owned(), 0, 10, crate::REFUSES_THE_POOL)]);
        plan();
        assert_eq!(
            super::drafter_decision(name).as_deref(),
            Some("none reason=drafter-would-refuse-the-pool slots_with=none slots_without=10")
        );
        assert!(plugin.drafter_plans.borrow().is_empty());
        // a yield the reports name with a count beside it is stated with both counts
        plugin.set_drafter_yields(vec![(name.to_owned(), 3, 10, crate::REFUSES_THE_POOL)]);
        plan();
        assert_eq!(
            super::drafter_decision(name).as_deref(),
            Some("none reason=drafter-would-refuse-the-pool slots_with=3 slots_without=10")
        );
        plugin.set_drafter_yields(Vec::new());
        plan_written(false).expect("an unwritten drafter none is catalogued for refuses nothing");
        let decision = super::drafter_decision(name).expect("a decision");
        assert!(
            !decision.contains("drafter-would-refuse-the-pool"),
            "{decision}"
        );
        // with the yield gone, a written `--drafter on` over a file the catalogue names none for ends the start by name
        let ended = plan_written(true).expect_err("a written drafter none is catalogued for");
        assert_eq!(ended.kind(), std::io::ErrorKind::Unsupported);
        assert!(
            ended
                .to_string()
                .contains("no pinned drafter is catalogued for this model file"),
            "{ended}"
        );
        // **a written drafter no candidate's plan places ends the start; one the operator did not
        // write is left out** (the planner's own road, over a file the catalogue names a drafter
        // for on a backend that runs none: nothing is fetched for it). The file is the mixed Qwen 3.8 27B's
        // header as it reads.
        {
            let plugin = super::PluginHost {
                chosen: crate::backend::Backend::Cpu,
                ..plugin
            };
            let name = "tf-written-drafter";
            let plan = |written: bool| {
                plugin.plan_drafter_for(
                    Some(crate::backend::release_classes::mixed_target()),
                    10,
                    (true, written),
                    (name, shape, 10, 2048, &manifest, address, None),
                    0,
                    (0, 0),
                    None,
                )
            };
            let left_out = plan(false);
            let refused = plan(true);
            left_out.expect("an unwritten drafter never makes a start fail");
            let decision = super::drafter_decision(name).expect("a decision");
            assert!(decision.starts_with("none reason="), "{decision}");
            let text = refused
                .expect_err("the written one ends the start")
                .to_string();
            assert!(
                text.starts_with(
                    "model `tf-written-drafter`: the drafter `--drafter on` asks for did not \
                     load: no plan places it: "
                ),
                "{text}"
            );
            assert!(plugin.drafter_plans.borrow().is_empty());
        }
    }

    #[test]
    fn the_placement_refusal_asks_the_shape_of_the_backend_itself() {
        use tenta_serving::plugin::KvBlockBytesRepr as Kv;
        let _lock = behaviour_lock();
        let host = TrustedExecutionHost::from_owned(
            Box::new(InProcessAdapter::new(conforming_tables(), 1).expect("the fixture tables")),
            1,
            EventRetentionPolicy::new(NonZeroUsize::new(64).expect("nonzero")),
        )
        .expect("a trusted fixture host");
        let plugin = super::PluginHost {
            execution: host.execution(),
            port: std::rc::Rc::new(host.model_port()),
            ordinal: std::cell::Cell::new(0),
            chosen: crate::backend::Backend::Amd,
            missing_serving_group: None,
            registration: std::rc::Rc::new(()),
            startup: std::cell::RefCell::new(Some(fixture_startup())),
            sources: std::cell::RefCell::new(None),
            refused_sources: std::cell::RefCell::new(None),
            refused_parent: std::cell::RefCell::new(None),
            drafter_plans: std::cell::RefCell::new(Vec::new()),
            drafter_beside: std::cell::Cell::new(0),
            drafter_ordinal: std::cell::Cell::new(None),
            drafter_ranks: std::cell::Cell::new(1),
            drafter_cards: std::cell::RefCell::new(Vec::new()),
            drafter_split: std::cell::Cell::new(None),
            drafter_choice: std::cell::Cell::new(None),
            drafter_choice_per_file: std::cell::Cell::new(false),
            drafter_preference: std::cell::Cell::new(None),
            drafter_yielded: std::cell::RefCell::new(Vec::new()),
            row_ordinals: std::cell::RefCell::new(Vec::new()),
            held_host: std::cell::Cell::new(0),
            held_pageable: std::cell::Cell::new(0),
            tower_plan: std::cell::Cell::new(None),
            tower_ordinal: std::cell::Cell::new(None),
            memory_ceiling: std::cell::Cell::new(None),
            first_readings: std::cell::RefCell::new(Vec::new()),
            default_shares: std::cell::RefCell::new(Vec::new()),
            seat_states: std::cell::RefCell::new(Vec::new()),
            seat_slopes: std::cell::RefCell::new(Vec::new()),
        };
        let shape = canonical_fixture_snapshot().shape;
        let manifest = tenta_serving::plugin::fixture::canonical_fixture_manifest();
        let address = tenta_serving::plugin::fixture::canonical_fixture_hash(&manifest);
        let ask = || {
            plugin
                .placement_reports(
                    &[("a", shape, 2, 256, &manifest, address, None)],
                    (Kv::ENCODING_FP16, Kv::ENCODING_FP16),
                )
                .expect_err("refused")
                .to_string()
        };
        refuse_only_with(GroupFunction::GetKvBlockBytes, Status::INVALID);
        let text = ask();
        assert!(
            text.contains("runs no engine for this model's shape"),
            "{text}"
        );
        refuse_only_with(GroupFunction::WorkingSetBytes, Status::INVALID);
        let text = ask();
        assert!(!text.contains("runs no engine"), "{text}");
        assert!(
            text.contains("a working set of 2 seats of 256 positions"),
            "{text}"
        );
        refuse_only(None);
    }

    /// **The tower's window is the backend's answer where it gives one** (TF-P02-136): group 24's
    /// `plan_working_set_bytes` for the tower's shape on its card beside its manifest and resident
    /// metadata, read through a device opened for the question; a backend that refuses it (`INVALID`)
    /// answers nothing, so the host's estimate stands, and any other refusal (here `BUSY`) stops the
    /// plan.
    ///
    /// **Mutation.** Answer `None` for every refusal, or turn `INVALID` into an error, or ask without
    /// the metadata's own address: this fails.
    #[test]
    fn the_towers_window_is_the_backends_answer_where_it_gives_one() {
        use tenta_serving::plugin::fixture::{
            CONFORMANCE_METADATA, FIXTURE_WORKING_SET_BYTES, conformance_metadata_hash,
            conformance_metadata_manifest,
        };
        let _lock = behaviour_lock();
        refuse_only(None);
        let (_host, plugin) = fixture_host();
        let shape = canonical_fixture_snapshot().shape;
        let (manifest, address) = conformance_metadata_manifest().expect("a manifest");
        let plan = crate::precision::drafter_plan_of(512);
        let ask = |named| {
            plugin
                .side_working_set(
                    0,
                    (&shape, 1),
                    ((&manifest, address), (CONFORMANCE_METADATA, named)),
                    Some(&plan),
                    (
                        tenta_serving::vision_artifact::VISION_PROFILE,
                        "sizing the vision tower's working set",
                        true,
                    ),
                )
                .map(|answer| answer.map(|working| working.bytes))
        };
        let named = conformance_metadata_hash();
        assert_eq!(
            ask(named).expect("the fixture answers"),
            Some(FIXTURE_WORKING_SET_BYTES)
        );
        // the metadata is the one the manifest names: under another address nothing is answered
        assert_eq!(ask(address).ok().flatten(), None);
        refuse_only_with(GroupFunction::PlanWorkingSetBytes, Status::INVALID);
        assert_eq!(ask(named).expect("no answer is no error"), None);
        refuse_only(Some(GroupFunction::PlanWorkingSetBytes));
        let error = ask(named).expect_err("a busy device stops the plan");
        assert!(
            error
                .to_string()
                .contains("sizing the vision tower's working set"),
            "{error}"
        );
        refuse_only(None);
        // the question gives its device and backend back: the next question is answered
        assert!(ask(named).expect("answered").is_some());
    }

    /// **A planned vision tower is held on its own card alone** (TF-P02-136): beside a tensor
    /// group the tower is a one-card model on rank zero's card, so the reading of that card is
    /// lowered by its device and host bytes at the asked seats, and the reading of any other rank's
    /// card is read as it stands. With no card named the tower is on the loading card.
    ///
    /// **Mutation.** Charge the tower on every card read (drop the card test of `tower_held_on`):
    /// the other rank's reading is lowered and this fails; charge it on none: the tower card's is
    /// not.
    #[test]
    fn a_planned_tower_is_held_on_rank_zeros_card_alone() {
        use tenta_serving::plugin::KvBlockBytesRepr as Kv;
        let tower = crate::backend::TowerSizing {
            device_fixed: 1 << 20,
            device_per_seat: 1 << 10,
            host_fixed: 0,
            host_per_seat: 1 << 8,
            pool_rows: 0,
            not_at_the_load: 0,
            pictures: 1 << 9,
        };
        assert_eq!(
            super::tower_held_on(tower, 0, 0, 4),
            ((1 << 20) + 4 * (1 << 10), 4 * (1 << 8))
        );
        for rank in 1..4 {
            assert_eq!(super::tower_held_on(tower, 0, rank, 4), (0, 0), "{rank}");
        }
        assert_eq!(
            super::tower_held_on(tower, 2, 2, 0),
            tower.at(1),
            "a seat at least"
        );

        // the same rule through a placement reading of the fixture's one card
        let _lock = behaviour_lock();
        let host = TrustedExecutionHost::from_owned(
            Box::new(InProcessAdapter::new(conforming_tables(), 1).expect("the fixture tables")),
            1,
            EventRetentionPolicy::new(NonZeroUsize::new(64).expect("nonzero")),
        )
        .expect("a trusted fixture host");
        let plugin = super::PluginHost {
            execution: host.execution(),
            port: std::rc::Rc::new(host.model_port()),
            ordinal: std::cell::Cell::new(0),
            chosen: crate::backend::Backend::Amd,
            missing_serving_group: None,
            registration: std::rc::Rc::new(()),
            startup: std::cell::RefCell::new(Some(fixture_startup())),
            sources: std::cell::RefCell::new(None),
            refused_sources: std::cell::RefCell::new(None),
            refused_parent: std::cell::RefCell::new(None),
            drafter_plans: std::cell::RefCell::new(Vec::new()),
            drafter_beside: std::cell::Cell::new(0),
            drafter_ordinal: std::cell::Cell::new(None),
            drafter_ranks: std::cell::Cell::new(1),
            drafter_cards: std::cell::RefCell::new(Vec::new()),
            drafter_split: std::cell::Cell::new(None),
            drafter_choice: std::cell::Cell::new(None),
            drafter_choice_per_file: std::cell::Cell::new(false),
            drafter_preference: std::cell::Cell::new(None),
            drafter_yielded: std::cell::RefCell::new(Vec::new()),
            row_ordinals: std::cell::RefCell::new(Vec::new()),
            held_host: std::cell::Cell::new(0),
            held_pageable: std::cell::Cell::new(0),
            tower_plan: std::cell::Cell::new(None),
            tower_ordinal: std::cell::Cell::new(None),
            memory_ceiling: std::cell::Cell::new(None),
            first_readings: std::cell::RefCell::new(Vec::new()),
            default_shares: std::cell::RefCell::new(Vec::new()),
            seat_states: std::cell::RefCell::new(Vec::new()),
            seat_slopes: std::cell::RefCell::new(Vec::new()),
        };
        let shape = canonical_fixture_snapshot().shape;
        let manifest = tenta_serving::plugin::fixture::canonical_fixture_manifest();
        let address = tenta_serving::plugin::fixture::canonical_fixture_hash(&manifest);
        let read = || {
            let reports = plugin
                .placement_reports_on(
                    0,
                    &[("a", shape, 4, 256, &manifest, address, None)],
                    (Kv::ENCODING_FP16, Kv::ENCODING_FP16),
                )
                .expect("a reading");
            (reports.capabilities.device_free, reports.host_held)
        };
        let (free, held) = read();
        assert!(!plugin.plans_a_tower());
        plugin.tower_plan.set(Some(tower));
        assert!(plugin.plans_a_tower());
        // no card named: the loading card holds it
        let (device, host_bytes) = tower.at(4);
        assert_eq!(read(), (free - device, held + host_bytes + tower.pictures));
        // rank zero is this card
        plugin.tower_on(0);
        assert_eq!(plugin.tower_card(), Some(0));
        assert_eq!(read(), (free - device, held + host_bytes + tower.pictures));
        // rank zero is another card: this one is read as it stands
        plugin.tower_on(1);
        assert_eq!(read(), (free, held));
    }

    /// **A drafter plan whose ranks hold unequal shares is held on each card of the group by its rank's share**
    /// (an NVIDIA tensor group: the body and rings on rank 0, the head half on the others); a plan with no shares is
    /// held whole on the card the drafter loads on, or on every card when none was named, as on one card.
    ///
    /// **Mutation.** Charge every card the whole plan, or the shares in the wrong order, or a card outside the group a
    /// share, or a group with no card named no copy of the head: this fails.
    #[test]
    fn a_planned_drafter_is_held_on_each_rank_of_a_group_by_its_share() {
        use tenta_serving::plugin::KvBlockBytesRepr as Kv;
        let entry = tenta_serving::dflash::CATALOGUE.first().expect("an entry");
        let plan = |rank_bytes: Vec<u64>, device_bytes: u64| super::DrafterPlan {
            entry,
            directory: None,
            device_bytes,
            rank_bytes,
            attach_bytes: 7,
            host_bytes: 0,
            mapped_host_bytes: 0,
            load_peak: 0,
            snapshot_section: 0,
            seat_ring: 0,
            drafting_pool: 0,
            priced_at: (0, 0),
        };
        let shares = vec![1_000, 10, 20, 30];
        let group = plan(shares.clone(), 1_060);
        let cards = [4, 5, 6, 7];
        for (rank, card) in cards.iter().enumerate() {
            assert_eq!(
                group.held_on(*card, &cards, Some(7)),
                shares[rank] + u64::from(*card == 7) * 7
            );
        }
        assert_eq!(
            group.held_on(0, &cards, Some(7)),
            0,
            "a card outside the group"
        );
        // no card named (a split DSpine drafter): every card of the group its share and its copy of the head
        for (rank, card) in cards.iter().enumerate() {
            assert_eq!(group.held_on(*card, &cards, None), shares[rank] + 7);
        }
        assert_eq!(
            group.held_on(0, &cards, None),
            0,
            "a card outside the group"
        );
        let whole = plan(Vec::new(), 1_060);
        assert_eq!(
            whole.held_on(4, &[], None),
            1_067,
            "no card named: every card"
        );
        assert_eq!(whole.held_on(4, &cards, Some(7)), 0);
        assert_eq!(whole.held_on(7, &cards, Some(7)), 1_067);

        // the same rule through a placement reading of the fixture's card 0
        let _lock = behaviour_lock();
        let host = TrustedExecutionHost::from_owned(
            Box::new(InProcessAdapter::new(conforming_tables(), 1).expect("the fixture tables")),
            1,
            EventRetentionPolicy::new(NonZeroUsize::new(64).expect("nonzero")),
        )
        .expect("a trusted fixture host");
        let plugin = super::PluginHost {
            execution: host.execution(),
            port: std::rc::Rc::new(host.model_port()),
            ordinal: std::cell::Cell::new(0),
            chosen: crate::backend::Backend::Amd,
            missing_serving_group: None,
            registration: std::rc::Rc::new(()),
            startup: std::cell::RefCell::new(Some(fixture_startup())),
            sources: std::cell::RefCell::new(None),
            refused_sources: std::cell::RefCell::new(None),
            refused_parent: std::cell::RefCell::new(None),
            drafter_plans: std::cell::RefCell::new(Vec::new()),
            drafter_beside: std::cell::Cell::new(0),
            drafter_ordinal: std::cell::Cell::new(None),
            drafter_ranks: std::cell::Cell::new(1),
            drafter_cards: std::cell::RefCell::new(Vec::new()),
            drafter_split: std::cell::Cell::new(None),
            drafter_choice: std::cell::Cell::new(None),
            drafter_choice_per_file: std::cell::Cell::new(false),
            drafter_preference: std::cell::Cell::new(None),
            drafter_yielded: std::cell::RefCell::new(Vec::new()),
            row_ordinals: std::cell::RefCell::new(Vec::new()),
            held_host: std::cell::Cell::new(0),
            held_pageable: std::cell::Cell::new(0),
            tower_plan: std::cell::Cell::new(None),
            tower_ordinal: std::cell::Cell::new(None),
            memory_ceiling: std::cell::Cell::new(None),
            first_readings: std::cell::RefCell::new(Vec::new()),
            default_shares: std::cell::RefCell::new(Vec::new()),
            seat_states: std::cell::RefCell::new(Vec::new()),
            seat_slopes: std::cell::RefCell::new(Vec::new()),
        };
        let shape = canonical_fixture_snapshot().shape;
        let manifest = tenta_serving::plugin::fixture::canonical_fixture_manifest();
        let address = tenta_serving::plugin::fixture::canonical_fixture_hash(&manifest);
        let free = || {
            plugin
                .placement_reports_on(
                    0,
                    &[("a", shape, 2, 256, &manifest, address, None)],
                    (Kv::ENCODING_FP16, Kv::ENCODING_FP16),
                )
                .expect("a reading")
                .capabilities
                .device_free
        };
        let base = free();
        // the plan sizes are small enough for the fixture's card
        let small = vec![3, 2, 1];
        plugin.restore_drafter_plan("a", Some(plan(small.clone(), 6)));
        // the group's cards do not name card 0: it is read as it stands
        plugin.draft_over(&[5, 6, 7]);
        assert_eq!(free(), base);
        // card 0 is rank 0 (the body), then rank 2 (a head half), each with its copy of the head (no card named)
        plugin.draft_over(&[0, 6, 7]);
        assert_eq!(free(), base - 3 - 7);
        plugin.draft_over(&[5, 6, 0]);
        assert_eq!(free(), base - 1 - 7);
        assert_eq!(plugin.drafter_ranks.get(), 3);
        // a plan with no shares is held whole on the card it loads on
        plugin.restore_drafter_plan("a", Some(plan(Vec::new(), 6)));
        assert_eq!(free(), base - 6 - 7);
    }

    /// **Every served model's drafter is its own plan, keyed by the model's name, and a card is charged the sum of the
    /// drafters planned on it** (AMD's order of 2026-11-17: a drafter a served model): two models' plans are both held by
    /// every reading of their card and in host memory; a load takes its own model's plan and leaves the other's; planning
    /// a model whose file no drafter is catalogued for (an encoder) decides none for it by name and leaves the other
    /// model's plan as it stands; and what a model's drafter would be is read off its own plan, never another's.
    ///
    /// **Mutation.** Keep one plan for the host, charge a card one plan of several, take another model's plan at a load,
    /// or answer a model's kind from another's plan: this fails.
    /// **A prefetched drafter image no plan names is dropped before a pool is cut** (the Mac's Bielik 7B served at
    /// `--vram 3GiB --ram 3GiB` on ba9cbff51: its drafter planned `none`, its converted image, about 1.09 GB, stayed in
    /// flight, and the one budget's weight move made room for it): of two prefetches of one entry, the one whose
    /// directory a drafter plan names stays, the other goes, and an image taken by no plan at all goes too.
    ///
    /// **Mutation.** Keep every prefetch: this fails.
    #[test]
    fn a_drafter_image_no_plan_names_is_dropped_before_the_pool() {
        // (the prefetch list is the process's: held beside the other tests that touch it, the review of 71f5e223e, L5)
        let _lock = behaviour_lock();
        let entry = tenta_serving::dflash::CATALOGUE.first().expect("an entry");
        let named = std::env::temp_dir().join("tenta-unplanned-drafter-named");
        let unnamed = std::env::temp_dir().join("tenta-unplanned-drafter-unnamed");
        let ours = |directory: &std::path::Path| directory == named || directory == unnamed;
        let held = || {
            let mut held: Vec<_> = super::DRAFTER_PREFETCH
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .filter(|prefetch| ours(&prefetch.directory))
                .map(|prefetch| prefetch.directory.clone())
                .collect();
            held.sort();
            held
        };
        let push = |directory: &std::path::Path| {
            super::DRAFTER_PREFETCH
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(super::DrafterPrefetch {
                    entry,
                    directory: directory.to_path_buf(),
                    conversion: super::DrafterConversion::Settled(Box::new(None)),
                });
        };
        // (what another test holds is taken out first and put back at the end, so this test drops only its own; the
        // review of 4e3b6131d, its L5)
        let foreign: Vec<_> = std::mem::take(
            &mut *super::DRAFTER_PREFETCH
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        push(&named);
        push(&unnamed);
        let plan = super::DrafterPlan {
            entry,
            directory: Some(named.clone()),
            device_bytes: 1,
            rank_bytes: Vec::new(),
            attach_bytes: 0,
            host_bytes: 0,
            mapped_host_bytes: 0,
            load_peak: 0,
            snapshot_section: 0,
            seat_ring: 0,
            drafting_pool: 0,
            priced_at: (0, 0),
        };
        super::drop_drafter_prefetches_unnamed_by(&[("bielik".to_owned(), plan)]);
        assert_eq!(
            held(),
            vec![named.clone()],
            "the image a plan names stays, the other goes"
        );
        super::drop_drafter_prefetches_unnamed_by(&[]);
        assert!(held().is_empty(), "with no plan, no image stays in flight");
        super::DRAFTER_PREFETCH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend(foreign);
    }

    #[test]
    fn every_served_model_holds_its_own_drafter_plan() {
        use tenta_serving::plugin::KvBlockBytesRepr as Kv;
        let entry = tenta_serving::dflash::CATALOGUE.first().expect("an entry");
        let plan = |device_bytes: u64, host_bytes: u64| super::DrafterPlan {
            entry,
            directory: None,
            device_bytes,
            rank_bytes: Vec::new(),
            attach_bytes: 7,
            host_bytes,
            mapped_host_bytes: 0,
            load_peak: 0,
            snapshot_section: 0,
            seat_ring: 0,
            drafting_pool: 0,
            priced_at: (0, 0),
        };
        let _lock = behaviour_lock();
        refuse_only(None);
        let (_host, plugin) = fixture_host();
        let shape = canonical_fixture_snapshot().shape;
        let manifest = tenta_serving::plugin::fixture::canonical_fixture_manifest();
        let address = tenta_serving::plugin::fixture::canonical_fixture_hash(&manifest);
        let read = || {
            let reports = plugin
                .placement_reports_on(
                    0,
                    &[("big", shape, 2, 256, &manifest, address, None)],
                    (Kv::ENCODING_FP16, Kv::ENCODING_FP16),
                )
                .expect("a reading");
            (reports.capabilities.device_free, reports.host_held)
        };
        let (free, held) = read();
        plugin.restore_drafter_plan("big", Some(plan(6, 100)));
        plugin.restore_drafter_plan("small", Some(plan(10, 20)));
        // a plan put back under its name replaces the name's plan, never sits beside it
        plugin.restore_drafter_plan("small", Some(plan(10, 20)));
        assert_eq!(plugin.drafter_plans.borrow().len(), 2);
        assert_eq!(plugin.planned_drafter_on(0), (6 + 7) + (10 + 7));
        assert_eq!(plugin.planned_drafter_host(), 120);
        assert_eq!(plugin.planned_drafter_attach_bytes(), 14);
        assert_eq!(read(), (free - (6 + 7) - (10 + 7), held + 120));
        // a model's kind is its own plan's; a model with none planned and no catalogued file has none
        let declared = |name: &str| crate::DeclaredModel {
            name: name.to_owned(),
            path: std::path::PathBuf::from("/dev/null"),
            budget: None,
            host_budget: None,
            positions: 0,
            encoder_role: None,
        };
        assert_eq!(plugin.drafter_kind_for(&declared("big")), Some(entry.kind));
        assert_eq!(plugin.drafter_kind_for(&declared("encoder")), None);
        // an encoder beside them: planned, it decides none by name, and the others' plans stand
        plugin
            .plan_pinned_drafter(
                std::path::Path::new("/dev/null"),
                2,
                (true, false),
                ("encoder", shape, 2, 256, &manifest, address, None),
                0,
                (Kv::ENCODING_FP16, Kv::ENCODING_FP16),
                None,
            )
            .expect("planned");
        assert_eq!(
            super::drafter_decision("encoder").as_deref(),
            Some("none reason=\"no pinned drafter is catalogued for this model file\"")
        );
        assert_eq!(plugin.drafter_plans.borrow().len(), 2);
        // a load takes its own model's plan: the other's is still held on the card
        assert_eq!(
            plugin
                .take_drafter_plan("big")
                .map(|plan| plan.device_bytes),
            Some(6)
        );
        assert!(plugin.take_drafter_plan("big").is_none());
        assert_eq!(plugin.planned_drafter_on(0), 10 + 7);
        assert_eq!(read(), (free - (10 + 7), held + 20));
    }

    /// **Only a refused question means no disk tier** (ADR-0040): `INVALID` and `UNSUPPORTED` do;
    /// a busy, draining or lost device, a panic, a malformed or missing answer do not, and stop the
    /// start instead of being reported later as a placement refusal.
    ///
    /// **Mutation.** Answer "no disk tier" for every refusal: the rows that must propagate fail.
    #[test]
    fn only_a_refused_question_means_no_disk_tier() {
        use tenta_serving::plugin::PluginRefusal;
        let function = GroupFunction::StreamingWindowBytes;
        let refused = |status| PluginRefusal::PluginRefused { function, status };
        let group = tenta_serving::plugin::FunctionGroup::WeightStreaming;
        let capability = "weight-streaming";
        for (refusal, expected) in [
            // A backend without group 19: the host adapter's answer, before the plugin is reached.
            (
                PluginRefusal::CapabilityWithoutFunction {
                    group,
                    function,
                    capability,
                },
                true,
            ),
            (
                PluginRefusal::CapabilityWithoutGroup { group, capability },
                true,
            ),
            (refused(Status::INVALID), true),
            (refused(Status::UNSUPPORTED), true),
            (refused(Status::BUSY), false),
            (refused(Status::DRAINING), false),
            (refused(Status::DEVICE_LOST), false),
            (refused(Status::PANIC), false),
            (PluginRefusal::PluginPanicked { function }, false),
            (PluginRefusal::MissingOutput { function }, false),
            (PluginRefusal::MalformedBuffer { function }, false),
        ] {
            assert_eq!(super::no_disk_tier(&refusal), expected, "{refusal:?}");
        }
    }

    /// The fixture's vocabulary for these witnesses: every row it answers is this long.
    const VOCABULARY: u32 = 16;

    /// The conforming fixture's own workspace, spelled as the command line spells one: two seats,
    /// a pool of seven positions, weights at most five bytes on the card, one byte of host tier.
    /// The startup this test image really has: the entry outcome of an image without the launch
    /// profile, which is what the unenforced local source parent completes from.
    fn fixture_startup() -> tenta_serving::plugin::StartupConstruction {
        let mut startup = tenta_serving::plugin::StartupConstruction::holding();
        startup.acquire_process_entry_channel();
        startup
    }

    /// **The command's source parent over `count` fixture slots**, published over one opened,
    /// installed device each, exactly as [`super::PluginHost::publish_sources`] publishes it.
    fn fixture_sources(
        host: &TrustedExecutionHost,
        port: &super::ModelPort,
        count: usize,
    ) -> (super::PublishedSources, Vec<super::SourceBody>) {
        fixture_sources_on(host, port, count, &[])
    }

    /// [`fixture_sources`] with these rows opened on other cards than the first.
    fn fixture_sources_on(
        host: &TrustedExecutionHost,
        port: &super::ModelPort,
        count: usize,
        elsewhere: &[(usize, u64)],
    ) -> (super::PublishedSources, Vec<super::SourceBody>) {
        let slots: Vec<super::SourceBody> = (0..count)
            .map(|index| {
                std::rc::Rc::new(super::OriginalPreparedSourceSlot::prepare(
                    index,
                    tenta_serving::moe_artifact::RoutedEngine::Declared,
                    tenta_serving::products::ProductTable::of_backend(
                        tenta_serving::graph::AMD_REALIZATION_ID,
                        tenta_serving::producer::WeightBridges::NONE,
                    ),
                ))
            })
            .collect();
        let published = super::PublishedSources::publish(
            &host.execution(),
            port,
            0,
            elsewhere,
            fixture_startup(),
            &slots,
        )
        .map_err(|refusal| refusal.error)
        .expect("the fixture source parent publishes");
        (published, slots)
    }

    fn fixture_plan() -> WorkspacePlan {
        WorkspacePlan {
            seats: 2,
            context: 256,
            pool: KvPoolSize::Positions(7),
            weights_on_card: WeightsOnCard::AtMost(5),
            kv_in_host: 1,
            tiers: None,
            prefill_chunk: 512,
            span: None,
        }
    }

    /// The fixture, hosted in this process, behind a `PluginHost` of its own.
    fn fixture_host() -> (TrustedExecutionHost, super::PluginHost) {
        let host = TrustedExecutionHost::from_owned(
            Box::new(InProcessAdapter::new(conforming_tables(), 1).expect("the fixture tables")),
            1,
            EventRetentionPolicy::new(NonZeroUsize::new(64).expect("nonzero")),
        )
        .expect("a trusted fixture host");
        let plugin = super::PluginHost {
            execution: host.execution(),
            port: std::rc::Rc::new(host.model_port()),
            ordinal: std::cell::Cell::new(0),
            chosen: crate::backend::Backend::Amd,
            missing_serving_group: None,
            registration: std::rc::Rc::new(()),
            startup: std::cell::RefCell::new(Some(fixture_startup())),
            sources: std::cell::RefCell::new(None),
            refused_sources: std::cell::RefCell::new(None),
            refused_parent: std::cell::RefCell::new(None),
            drafter_plans: std::cell::RefCell::new(Vec::new()),
            drafter_beside: std::cell::Cell::new(0),
            drafter_ordinal: std::cell::Cell::new(None),
            drafter_ranks: std::cell::Cell::new(1),
            drafter_cards: std::cell::RefCell::new(Vec::new()),
            drafter_split: std::cell::Cell::new(None),
            drafter_choice: std::cell::Cell::new(None),
            drafter_choice_per_file: std::cell::Cell::new(false),
            drafter_preference: std::cell::Cell::new(None),
            drafter_yielded: std::cell::RefCell::new(Vec::new()),
            row_ordinals: std::cell::RefCell::new(Vec::new()),
            held_host: std::cell::Cell::new(0),
            held_pageable: std::cell::Cell::new(0),
            tower_plan: std::cell::Cell::new(None),
            tower_ordinal: std::cell::Cell::new(None),
            memory_ceiling: std::cell::Cell::new(None),
            first_readings: std::cell::RefCell::new(Vec::new()),
            default_shares: std::cell::RefCell::new(Vec::new()),
            seat_states: std::cell::RefCell::new(Vec::new()),
            seat_slopes: std::cell::RefCell::new(Vec::new()),
        };
        (host, plugin)
    }

    /// **A planned replica's holds reach every placement report read after them** (ADR-0061 §6,
    /// TF-P02-125): the pinned bytes come off the reported host tier and count toward `host_held`,
    /// the pageable bytes count toward `host_held` alone, through the fixture backend's real report.
    ///
    /// **Mutation.** Drop either hold from the reading, or take the pageable bytes off `host_free`:
    /// this fails.
    #[test]
    fn a_planned_replicas_holds_reach_every_later_report() {
        use tenta_serving::plugin::KvBlockBytesRepr as Kv;
        let _lock = behaviour_lock();
        refuse_only(None);
        let (_host, plugin) = fixture_host();
        let shape = canonical_fixture_snapshot().shape;
        let manifest = tenta_serving::plugin::fixture::canonical_fixture_manifest();
        let address = tenta_serving::plugin::fixture::canonical_fixture_hash(&manifest);
        let read = || {
            plugin
                .placement_reports(
                    &[("a", shape, 1, 256, &manifest, address, None)],
                    (Kv::ENCODING_FP16, Kv::ENCODING_FP16),
                )
                .expect("the fixture answers")
        };
        let before = read();
        assert_eq!(before.host_held, 0);
        plugin.hold_host(4096);
        plugin.hold_host_pageable(8192);
        let after = read();
        assert_eq!(after.host_held, 4096 + 8192);
        assert_eq!(
            after.capabilities.host_free,
            before.capabilities.host_free.saturating_sub(4096)
        );
    }

    /// **Every report read under the server's ceiling holds the device's free memory under it**
    /// (`--vram`, owner decision of 2026-11-12): with no ceiling the reading is the device's own;
    /// under one, the free figure every split, floor and count reads is never more than the ceiling
    /// (and the driver's headroom, which every plan keeps off it), so the pool the plan cuts from
    /// it is what the ceiling leaves; a share is of what the device had available at the first
    /// reading, a size past the device's total is refused by name, and `ceiling_on` names the
    /// ceiling the start line prints.
    ///
    /// **Mutation.** Read the share of the total, skip the clamp, or drop the refusal: this fails.
    #[test]
    fn every_report_under_the_ceiling_holds_the_free_memory_under_it() {
        use crate::memory_ceiling::{MemoryAsk, MemoryCeiling};
        use tenta_serving::plugin::KvBlockBytesRepr as Kv;
        let _lock = behaviour_lock();
        refuse_only(None);
        let (_host, plugin) = fixture_host();
        let shape = canonical_fixture_snapshot().shape;
        let manifest = tenta_serving::plugin::fixture::canonical_fixture_manifest();
        let address = tenta_serving::plugin::fixture::canonical_fixture_hash(&manifest);
        let read = || {
            plugin
                .placement_reports(
                    &[("a", shape, 1, 256, &manifest, address, None)],
                    (Kv::ENCODING_FP16, Kv::ENCODING_FP16),
                )
                .map(|reports| reports.capabilities)
        };
        let open = read().expect("the fixture answers");
        assert!(plugin.ceiling_on(0).is_none());
        let (free, total, headroom) = (open.device_free, open.device_total, open.driver_headroom);
        // a ceiling of a quarter of what is free binds: the free figure is the ceiling and the headroom
        let quarter = free / 4;
        plugin.hold_under(MemoryCeiling::device(Some(MemoryAsk::Bytes(quarter))));
        assert_eq!(read().expect("held").device_free, quarter + headroom);
        let (ceiling, bytes, available, named_total, held) =
            plugin.ceiling_on(0).expect("a ceiling");
        assert_eq!(
            (bytes, available, named_total, held),
            (quarter, free, total, 0)
        );
        assert_eq!(ceiling.source(), "--vram");
        // a percentage is of what was available at the first reading: 100 % of it never binds
        plugin.hold_under(MemoryCeiling::device(Some(MemoryAsk::Percent(100))));
        assert_eq!(
            read().expect("held").device_free,
            free.min(total + headroom)
        );
        // a size past the device is refused, naming both
        plugin.hold_under(MemoryCeiling::device(Some(MemoryAsk::Bytes(total + 1))));
        let refused = read().expect_err("past the device");
        assert!(refused.to_string().contains("more than the"), "{refused}");
    }

    /// **What a unified device holds is its own figure fallen, the ceiling's base the smaller one**
    /// (the Mac session's M5 Max, 2026-11-13): the Apple GPU's ceiling is a share of the smaller of
    /// the device's figure and the host's reclaimable memory, but the server's holding there is the
    /// device's own count risen since its first reading, read the same way at both ends — the smaller
    /// figure at the start against the device's figure now under-read the holding by their gap.
    /// **Mutation caught:** the holding taken from the ceiling's base.
    #[test]
    fn a_unified_devices_holding_is_its_own_figure_fallen() {
        use crate::memory_ceiling::MemoryCeiling;
        let _lock = behaviour_lock();
        let (_host, plugin) = fixture_host();
        plugin.hold_under(MemoryCeiling::device(None));
        let (available, total) = (104_762_294_272_u64, 115_448_725_504_u64);
        let device_started = total;
        let held = 85_606_181_888;
        plugin.first_readings.borrow_mut().push((
            0,
            available,
            total,
            device_started - held,
            0,
            true,
            device_started,
        ));
        let (_, bytes, base, _, holding) = plugin.ceiling_on(0).expect("the card");
        // 90 % of the base (never past a RAM ceiling another test of this process set)
        assert!(bytes <= 94_286_064_844, "{bytes}");
        assert_eq!(base, available);
        assert_eq!(holding, held);
    }

    /// **Each card of a group is held to its own default share** (the owner, 2026-12-28: more on a card without a monitor): of a
    /// pair with a monitor on its first card, that card stays at 90 % and the other takes 98 %, in what its reading leaves
    /// and in what the start line and the check after the load read; `--vram` written is one figure for both.
    ///
    /// **Mutations caught:** one card's share on both; the share left out of either reading; a share over a written `--vram`.
    #[test]
    fn each_card_of_a_group_is_held_to_its_own_default_share() {
        use crate::memory_ceiling::{MemoryAsk, MemoryCeiling};
        const GIB: u64 = 1 << 30;
        let _lock = behaviour_lock();
        let (_host, plugin) = fixture_host();
        plugin
            .default_shares
            .borrow_mut()
            .extend([(7, 90), (9, 98)]);
        let read = |card| {
            let free = plugin.free_under_ceiling(card, (100 * GIB, 100 * GIB, 0), false);
            let (_, bytes, ..) = plugin.ceiling_on(card).expect("a card read");
            assert_eq!(free.expect("a reading"), bytes, "card {card}");
            bytes / GIB
        };
        plugin.hold_under(MemoryCeiling::device(None));
        assert_eq!([read(7), read(9)], [90, 98]);
        plugin.hold_under(MemoryCeiling::device(Some(MemoryAsk::Percent(70))));
        assert_eq!([read(7), read(9)], [70, 70]);
    }

    /// **The ceiling holds each card of a group by what that card had available at its own first
    /// reading** (`--vram`, owner decisions of 2026-11-12): two cards under 70 % each get 70 % of
    /// what they had free before the server took anything (not of their total), and what the
    /// server holds on one since (its free figure fallen) comes off that card's ceiling alone.
    ///
    /// **Mutation.** One reading for every card, the share of the total, or the first card's
    /// figure on the second: this fails.
    #[test]
    fn the_ceiling_holds_each_card_of_a_group_by_its_own_total() {
        use crate::memory_ceiling::{MemoryAsk, MemoryCeiling};
        const GIB: u64 = 1 << 30;
        let _lock = behaviour_lock();
        let (_host, plugin) = fixture_host();
        plugin.hold_under(MemoryCeiling::device(Some(MemoryAsk::Percent(70))));
        let headroom = GIB / 2;
        let ceiling_of = |available: u64| available * 7 / 10;
        // card 0: 32 GiB, 30 free; card 1: 16 GiB, all free
        assert_eq!(
            plugin
                .free_under_ceiling(0, (30 * GIB, 32 * GIB, headroom), false)
                .expect("card 0"),
            ceiling_of(30 * GIB) + headroom
        );
        assert_eq!(
            plugin
                .free_under_ceiling(1, (16 * GIB, 16 * GIB, headroom), false)
                .expect("card 1"),
            ceiling_of(16 * GIB) + headroom
        );
        // card 0 now holds 4 GiB of this server's: its ceiling has 4 GiB less, card 1's is whole
        assert_eq!(
            plugin
                .free_under_ceiling(0, (26 * GIB, 32 * GIB, headroom), false)
                .expect("card 0 again"),
            ceiling_of(30 * GIB) + headroom - 4 * GIB
        );
        assert_eq!(
            plugin
                .ceiling_on(0)
                .map(|(_, bytes, available, total, held)| (bytes, available, total, held)),
            Some((ceiling_of(30 * GIB), 30 * GIB, 32 * GIB, 4 * GIB))
        );
        assert_eq!(
            plugin
                .free_under_ceiling(1, (16 * GIB, 16 * GIB, headroom), false)
                .expect("card 1 again"),
            ceiling_of(16 * GIB) + headroom
        );
    }

    /// **A one-shot command's ceiling is no ceiling on a discrete card, and serve's ceiling on a device whose memory is
    /// the host's own** (owner decision of 2026-11-19: `run`, `bench`, `gate` and `batch-device` plan under 90 % of
    /// what was available on a GB10, an Apple GPU, the CPU; on a discrete card their figures must not move). On a
    /// discrete card every reading under the conditional ceiling answers the reading itself, and every reader of the
    /// ceiling finds none: no ceiling held, no ceiling on the card, no card read under one, no probe's overhead
    /// charged, the card not unified. A written `--vram` or `--ram` is refused there by name, at that first
    /// reading. On a unified device the reading is held under the ceiling as `serve`'s is.
    ///
    /// **Mutations.** Record the discrete card's first reading: `holds_a_ceiling` and `ceiling_on` answer one. Hold
    /// the discrete reading under the share: its free figure falls. Accept the written flag on the discrete card: no
    /// refusal.
    #[test]
    fn a_one_shot_ceiling_holds_only_a_device_whose_memory_is_the_hosts() {
        use crate::memory_ceiling::{MemoryAsk, MemoryCeiling};
        const GIB: u64 = 1 << 30;
        let _lock = behaviour_lock();
        let headroom = GIB / 2;
        // a discrete card (two tiers): every figure as with no ceiling at all
        let (_host, plugin) = fixture_host();
        plugin.hold_under(MemoryCeiling::device_where_unified(None, false, "bench"));
        for free in [22 * GIB, 20 * GIB, 6 * GIB] {
            assert_eq!(
                plugin
                    .free_under_ceiling(0, (free, 24 * GIB, headroom), false)
                    .expect("a discrete card's reading"),
                free
            );
        }
        assert!(!plugin.holds_a_ceiling());
        assert!(plugin.ceiling().is_none());
        assert!(plugin.ceiling_on(0).is_none());
        assert!(plugin.cards_under_the_ceiling().is_empty());
        assert!(!plugin.unified_card(0));
        assert_eq!(plugin.process_overhead_charged(0), 0);
        // the same readings with no ceiling set at all
        let (_bare_host, bare) = fixture_host();
        for free in [22 * GIB, 20 * GIB, 6 * GIB] {
            assert_eq!(
                bare.free_under_ceiling(0, (free, 24 * GIB, headroom), false)
                    .expect("no ceiling"),
                free
            );
        }
        assert_eq!(bare.holds_a_ceiling(), plugin.holds_a_ceiling());
        // a written flag is refused on the discrete card, by its name, at the first reading
        let (_written_host, written) = fixture_host();
        written.hold_under(MemoryCeiling::device_where_unified(
            Some(MemoryAsk::Percent(70)),
            false,
            "bench",
        ));
        let refused = written
            .free_under_ceiling(0, (22 * GIB, 24 * GIB, headroom), false)
            .expect_err("--vram on a discrete card");
        assert!(refused.to_string().starts_with("--vram "), "{refused}");
        assert!(refused.to_string().contains("`bench`"), "{refused}");
        assert!(
            refused.to_string().contains("Nothing was loaded"),
            "{refused}"
        );
        assert!(!written.holds_a_ceiling());
        let (_ram_host, ram) = fixture_host();
        ram.hold_under(MemoryCeiling::device_where_unified(None, true, "bench"));
        let refused = ram
            .free_under_ceiling(0, (22 * GIB, 24 * GIB, headroom), false)
            .expect_err("--ram on a discrete card");
        assert!(refused.to_string().starts_with("--ram "), "{refused}");
        // a device whose memory is the host's own (one tier, larger than half any host): held under the ceiling
        let (_unified_host, unified) = fixture_host();
        unified.hold_under(MemoryCeiling::device_where_unified(None, false, "bench"));
        let (free, total) = (1 << 44, 1 << 45);
        let held_to = unified
            .free_under_ceiling(0, (free, total, headroom), true)
            .expect("a unified device's reading");
        assert!(unified.holds_a_ceiling());
        assert!(unified.unified_card(0));
        let (ceiling, bytes, available, ..) = unified.ceiling_on(0).expect("a ceiling on it");
        assert_eq!(ceiling.source(), "default");
        assert_eq!(bytes, available * 9 / 10, "90 % of what was available");
        assert!(
            held_to <= bytes + headroom && held_to < free,
            "{held_to} {bytes}"
        );
    }

    /// **The device probe reads the device's own report twice around allocations it really holds,
    /// and a device whose report ignores them prints `consistent=false`** (TF-P02-068 slice S6;
    /// the review's R1-2). The fixture counts every allocation it holds unless told to misbehave as
    /// `placement-ignores-own-allocations`; the same probe, through the same `PluginHost`, then
    /// sees nothing drop.
    ///
    /// **Mutation.** Build the second report from the first instead of asking the device, hold
    /// nothing, or hold less than a mebibyte: this fails.
    #[test]
    fn the_device_probe_holds_what_it_says_and_a_device_that_ignores_it_is_inconsistent() {
        use tenta_serving::plugin::fixture::{Behaviour, configure};
        let _lock = behaviour_lock();
        for (ignores, consistent) in [(false, true), (true, false)] {
            configure(Behaviour {
                placement_ignores_own_allocations: ignores,
                ..Behaviour::conforming()
            });
            let (_host, plugin) = fixture_host();
            let (idle, held, while_held) = plugin.device_probe().expect("the fixture answers");
            assert_eq!(held, 1 << 20, "a mebibyte, in the fixture's 4 KiB granules");
            let line =
                crate::device_probe_line("fixture", &idle, held, &while_held).expect("a line");
            assert!(
                line.contains(&format!(" consistent={consistent} ")),
                "ignores={ignores}: {line}"
            );
        }
        configure(Behaviour::conforming());
    }

    /// **The probe's reading is pinned as written** (the review's R1-2): two ABI reads of the
    /// device, allocations between them made through the memory group and all given back, and the
    /// held bytes the count of granules actually allocated.
    #[test]
    fn the_probe_reads_the_device_twice_around_real_allocations() {
        let source = include_str!("plugin_session.rs");
        let body = source
            .split_once("    fn probe_device(")
            .expect("the probe")
            .1
            .split_once("\n    }\n")
            .expect("the probe ends")
            .0;
        let flat = body.split_whitespace().collect::<Vec<_>>().join(" ");
        // **The whole body, as written** (the review's R4-1): a pin of how the second reading
        // starts left room inside its closure for a `.map` that forged the report on one kind of
        // device. Any change to the probe is a change to this string, made on purpose.
        assert_eq!(
            flat,
            "&self, device: &DeviceFront, ) -> io::Result<(PlacementCapabilitiesRepr, \
             u64, PlacementCapabilitiesRepr)> { let idle = self .execution \
             .placement_capabilities(device) .map_err(|refusal| refused(\"reading the \
             device's placement figures\", &refusal))?; // At least [`PROBE_BYTES`], in whole \
             granules: one allocation where the backend serves one // that large, as check 24 \
             holds it, and otherwise allocations halved — each still a whole // number of \
             granules — until it serves one (the CPU backend serves at most 64 KiB). let \
             granule = idle.allocation_granule.max(1); let target = \
             PROBE_BYTES.div_ceil(granule).saturating_mul(granule); let mut size = target; \
             let mut held = Vec::new(); let mut holding = Ok(()); loop { match \
             self.execution.alloc(device, size) { Ok(allocation) => { held.push(allocation); \
             break; } Err(_) if size > granule => { size = (size / \
             2).div_ceil(granule).saturating_mul(granule); } Err(refusal) => { holding = \
             Err(refused(\"holding memory on the device\", &refusal)); break; } } } let count \
             = target.div_ceil(size); while holding.is_ok() && (held.len() as u64) < count { \
             match self.execution.alloc(device, size) { Ok(allocation) => \
             held.push(allocation), Err(refusal) => holding = Err(refused(\"holding memory on \
             the device\", &refusal)), } } let while_held = holding.and_then(|()| { \
             self.execution .placement_capabilities(device) .map_err(|refusal| { refused( \
             \"reading the device's placement figures while holding granules\", &refusal, ) \
             }) }); let mut freed = Ok(()); for allocation in &held { if let Err(refusal) = \
             self.execution.free(allocation) { freed = Err(refused(\"giving a granule back\", \
             &refusal)); } } let while_held = while_held?; freed?; Ok((idle, \
             count.saturating_mul(size), while_held))",
            "the probe's body changed"
        );
        // **And its caller, whole** (the review's R5-1): the same forgery fitted one frame up, in
        // the function that opens the device and hands the probe's answer back.
        let caller = source
            .split_once("    pub(crate) fn device_probe_on(")
            .expect("the probe's caller")
            .1
            .split_once("\n    }\n")
            .expect("the caller ends")
            .0;
        assert_eq!(
            caller.split_whitespace().collect::<Vec<_>>().join(" "),
            "&self, ordinal: u64, ) -> io::Result<(PlacementCapabilitiesRepr, u64, \
             PlacementCapabilitiesRepr)> { let backend = self .execution \
             .create(BackendCreateInfo { struct_size: \
             std::mem::size_of::<BackendCreateInfo>(), abi_version: PLUGIN_ABI_VERSION, \
             generation: 1, security: SECURITY, }) .map_err(|refusal| refused(\"creating the \
             backend\", &refusal))?; let answered = self .execution .open_device(&backend, \
             ordinal, SECURITY) .map_err(|refusal| refused(\"opening the device\", \
             &refusal)) .and_then(|device| { let read = self.probe_device(&device); let \
             closed = self .execution .close_device(&device) .map_err(|refusal| \
             refused(\"closing the device\", &refusal)); read.and_then(|reports| \
             closed.map(|()| reports)) }); let destroyed = self .execution .destroy(&backend) \
             .map_err(|refusal| refused(\"destroying the backend\", &refusal)); \
             answered.and_then(|reports| destroyed.map(|()| reports))",
            "the probe's caller changed"
        );
        assert_eq!(
            flat.matches("placement_capabilities(").count(),
            2,
            "two readings of the device, and no report built another way"
        );
        assert!(
            !flat.contains("PlacementCapabilitiesRepr {") && !flat.contains("..idle"),
            "a report written by the probe rather than read off the device"
        );
    }

    /// **A model road on a backend that runs no seats is refused by name before any load**
    /// (TF-P02-077 slice S1): the Metal backend before slice S2 declares model loading but not the
    /// seat group, and a host over it says which backend and which group, instead of uploading a
    /// whole model to be refused at the first seat word.
    ///
    /// **Mutation.** Let `admit_model_roads` answer `Ok` whatever is missing: this fails.
    #[test]
    fn a_backend_without_the_seat_group_is_refused_before_any_load() {
        let (_host, mut plugin) = fixture_host();
        plugin
            .admit_model_roads()
            .expect("the fixture declares every group");
        plugin.missing_serving_group =
            Some(tenta_serving::plugin::FunctionGroup::ModelExecutionState);
        plugin.chosen = crate::backend::Backend::Amd;
        let refusal = plugin
            .admit_model_roads()
            .expect_err("no seats, no model road");
        assert_eq!(refusal.kind(), std::io::ErrorKind::Unsupported);
        let text = refusal.to_string();
        assert!(
            text.contains("the `amd` backend declares no model-execution-state group")
                && text.contains("before any load"),
            "{text}"
        );
    }

    /// **A backend whose prompt pass is shorter than the composition's is refused before the load,
    /// and one whose pass is the composition's or longer runs it** (TF-P02-077 review round 3; slice
    /// S1): the AMD engine's 256 and the Metal engine's 512 are admitted, a pass of 255 or 16 is
    /// refused, naming the 256 the serving composition cuts.
    ///
    /// **Mutation.** Admit any pass, or require equality again: a row fails.
    #[test]
    fn a_backend_pass_shorter_than_the_compositions_is_refused_before_the_load() {
        super::admit_backend_pass(crate::serve::chunk_tokens_per_prefill_chunk())
            .expect("the AMD engine's own pass");
        super::admit_backend_pass(512).expect("the Metal engine's pass runs passes of 256");
        let refusal = super::admit_backend_pass(255).expect_err("one position short");
        assert!(
            refusal.to_string().contains("pass of 255 positions")
                && refusal.to_string().contains("cuts passes of 256"),
            "{refusal}"
        );
        assert!(super::admit_backend_pass(16).is_err());
    }

    /// **The three placement reports come back as the backend answered them, for each model asked
    /// about, in order — and the device and the backend are given back** (ADR-0039). The conforming
    /// fixture answers the words; its figures are the fixture's constants, and a reader that
    /// dropped, reordered or rewrote a report would not reproduce them.
    ///
    /// **Mutation.** Push a working set other than the one answered, ask the block cost in another
    /// encoding, admit a cache pair the backend's row does not name, or leave the device open: this
    /// fails.
    #[test]
    fn the_placement_reports_are_the_backends_answers_and_the_device_is_given_back() {
        use tenta_serving::plugin::{KvBlockBytesRepr as Kv, ModelShapeRepr};
        let _lock = behaviour_lock();
        refuse_only(None);
        let host = TrustedExecutionHost::from_owned(
            Box::new(InProcessAdapter::new(conforming_tables(), 1).expect("the fixture tables")),
            1,
            EventRetentionPolicy::new(NonZeroUsize::new(64).expect("nonzero")),
        )
        .expect("a trusted fixture host");
        let plugin = super::PluginHost {
            execution: host.execution(),
            port: std::rc::Rc::new(host.model_port()),
            ordinal: std::cell::Cell::new(0),
            chosen: crate::backend::Backend::Amd,
            missing_serving_group: None,
            registration: std::rc::Rc::new(()),
            startup: std::cell::RefCell::new(Some(fixture_startup())),
            sources: std::cell::RefCell::new(None),
            refused_sources: std::cell::RefCell::new(None),
            refused_parent: std::cell::RefCell::new(None),
            drafter_plans: std::cell::RefCell::new(Vec::new()),
            drafter_beside: std::cell::Cell::new(0),
            drafter_ordinal: std::cell::Cell::new(None),
            drafter_ranks: std::cell::Cell::new(1),
            drafter_cards: std::cell::RefCell::new(Vec::new()),
            drafter_split: std::cell::Cell::new(None),
            drafter_choice: std::cell::Cell::new(None),
            drafter_choice_per_file: std::cell::Cell::new(false),
            drafter_preference: std::cell::Cell::new(None),
            drafter_yielded: std::cell::RefCell::new(Vec::new()),
            row_ordinals: std::cell::RefCell::new(Vec::new()),
            held_host: std::cell::Cell::new(0),
            held_pageable: std::cell::Cell::new(0),
            tower_plan: std::cell::Cell::new(None),
            tower_ordinal: std::cell::Cell::new(None),
            memory_ceiling: std::cell::Cell::new(None),
            first_readings: std::cell::RefCell::new(Vec::new()),
            default_shares: std::cell::RefCell::new(Vec::new()),
            seat_states: std::cell::RefCell::new(Vec::new()),
            seat_slopes: std::cell::RefCell::new(Vec::new()),
        };
        let small: ModelShapeRepr = canonical_fixture_snapshot().shape;
        // The same shape at twice the layers, so the two answers differ in what they report.
        let wide = ModelShapeRepr {
            layers: small.layers * 2,
            ..small
        };
        assert_ne!(small.layers, wide.layers);
        let manifest = tenta_serving::plugin::fixture::canonical_fixture_manifest();
        let address = tenta_serving::plugin::fixture::canonical_fixture_hash(&manifest);
        let reports = plugin
            .placement_reports(
                &[
                    ("a", small, 2, 256, &manifest, address, None),
                    ("b", wide, 1, 512, &manifest, address, None),
                ],
                (Kv::ENCODING_FP16, Kv::ENCODING_FP16),
            )
            .expect("the fixture answers the three words");
        // Group 19 answered for each model, its tail the fixture's half-arena (ADR-0040).
        assert_eq!(
            reports
                .windows
                .iter()
                .map(|window| window.map(|window| window.resident_bytes))
                .collect::<Vec<_>>(),
            vec![Some(4), Some(4)]
        );
        assert_eq!(reports.capabilities.allocation_granule, 4096);
        assert_eq!(reports.capabilities.driver_headroom, 1 << 20);
        assert_eq!(reports.models.len(), 2);
        for ((blocks, working), shape) in reports.models.iter().zip([small, wide]) {
            assert_eq!(
                (blocks.key_encoding, blocks.value_encoding),
                (Kv::ENCODING_FP16, Kv::ENCODING_FP16)
            );
            let cache_layers = if shape.recurrence_present == 1 {
                shape.layers / shape.recurrence_full_attention_interval
            } else {
                shape.layers
            };
            assert_eq!(
                blocks.cache_layers, cache_layers,
                "a report of another model's shape"
            );
            assert_eq!(
                blocks.key_bytes_per_block,
                shape.kv_elements * 2 * blocks.block_positions
            );
            assert_eq!((working.bytes, working.budgeted), (4096, 4096));
        }
        // A refused word is a refusal naming the model, and nothing is left open behind it.
        refuse_only(Some(GroupFunction::WorkingSetBytes));
        let refusal = plugin
            .placement_reports(
                &[("b", wide, 1, 512, &manifest, address, None)],
                (Kv::ENCODING_FP16, Kv::ENCODING_FP16),
            )
            .expect_err("the working set was refused");
        assert!(refusal.to_string().contains("model `b`"), "{refusal}");
        refuse_only(None);
        // **ABI 19** (ADR-0039 amendment of 2026-10-06): a cache pair the backend's row does not
        // name is refused before the load, naming the pair; the fixture's row is fp16/fp16.
        let refusal = plugin
            .placement_reports(
                &[("a", small, 2, 256, &manifest, address, None)],
                (Kv::ENCODING_INT4, Kv::ENCODING_FP8_E4M3),
            )
            .expect_err("a pair the backend does not compute");
        assert!(
            refusal
                .to_string()
                .contains("encoded 2 beside values encoded 3"),
            "{refusal}"
        );
        drop(plugin);
        // **And the shape the binary asks about is the one it loads**: `PreparedModel::shape` is
        // the snapshot's own, unaltered (round 5 of the review sized the floor for a 64-row
        // vocabulary through it, every suite green).
        let accessor = include_str!("plugin_session.rs")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            accessor
                .matches(
                    "pub(crate) const fn shape(&self) -> ModelShapeRepr { \
                     self.artifact.snapshot.shape }"
                )
                .count(),
            1,
            "the shape the floor is sized for is not the shape the load carries"
        );
        host.shutdown()
            .expect("every device and backend the readings opened was given back");
    }

    /// **Loads the conforming fixture through [`PluginSession::over_fronts`]**, the code the binary's
    /// ABI load runs, with the one weights write's hash taken over `hashed` rather than the bytes
    /// it carries.
    fn fixture_load(
        original: &mut OriginalPublicationBody,
        hashed: &[u8],
    ) -> std::io::Result<PluginSession> {
        fixture_load_with(original, hashed, VOCABULARY, true, false, vec![0])
    }

    /// [`fixture_load`] over a vocabulary of `vocabulary`, writing the one chunk only when
    /// `write_the_chunk`: a load that writes nothing reaches the seal with an empty arena, which is
    /// what the backend refuses.
    fn fixture_load_with(
        original: &mut OriginalPublicationBody,
        hashed: &[u8],
        vocabulary: u32,
        write_the_chunk: bool,
        retry_after_refusal: bool,
        destinations: Vec<u32>,
    ) -> std::io::Result<PluginSession> {
        let host = TrustedExecutionHost::from_owned(
            Box::new(InProcessAdapter::new(conforming_tables(), 1).expect("the fixture tables")),
            1,
            EventRetentionPolicy::new(NonZeroUsize::new(64).expect("nonzero")),
        )
        .expect("a trusted fixture host");
        let manifest = canonical_fixture_manifest();
        let artifact = LoadArtifact {
            hash: canonical_fixture_hash(&manifest),
            manifest,
            snapshot: canonical_fixture_snapshot(),
            destinations,
        };
        let payload = canonical_fixture_payload();
        let hash = canonical_fixture_chunk_hash(hashed);
        let (execution, port) = (host.execution(), host.model_port());
        let (mut sources, slots) = fixture_sources(&host, &port, 1);
        let opened = sources.take(&slots[0]).expect("the fixture row");
        PluginSession::over_fronts(
            crate::backend::Backend::Amd,
            original,
            execution,
            std::rc::Rc::new(port),
            opened,
            &artifact,
            &fixture_plan().policy()?,
            None,
            None,
            |write| {
                if !write_the_chunk {
                    return Ok(());
                }
                let outcome = write(LoadChunk {
                    component: 0,
                    offset: 0,
                    bytes: &payload,
                    hash,
                });
                if retry_after_refusal {
                    let first = outcome.expect_err("the genuine first hash refusal");
                    let retry = write(LoadChunk {
                        component: 0,
                        offset: 0,
                        bytes: &payload,
                        hash: canonical_fixture_chunk_hash(&payload),
                    })
                    .expect_err("the correct retry is fenced before another write");
                    assert!(
                        first.to_string().ends_with(&retry.to_string()),
                        "the retry must report the actual first cause: first={first}; retry={retry}"
                    );
                    return Ok(());
                }
                outcome
            },
            vocabulary,
            None,
            std::rc::Rc::new(host),
        )
    }

    /// **Two models sealed through one host, and a second load that fails leaves the first
    /// serving** (ADR-0034 Stage 3, S7).
    ///
    /// The shape `PluginHost` has on the card: one registration and one model port, a backend and a
    /// device per model. The second load here is refused at its own chunk — the hash does not
    /// describe the bytes — and the assertion is not that it refused, it is that the **first**
    /// model is untouched afterwards: its workspace still reports its pool, and an executor built
    /// over it still prefills and decodes real rows. A load that reached into the host's other
    /// models, or that poisoned the shared session, would fail exactly here.
    ///
    /// **Mutation.** Let the failing load run to a seal (write the bytes its hash describes) and
    /// the assertion that the second refused fails; make the refusal release the host's session
    /// rather than its own load, and the first model stops answering.
    #[test]
    fn a_second_load_that_fails_leaves_the_first_model_serving() {
        let _lock = behaviour_lock();
        let host = std::rc::Rc::new(
            TrustedExecutionHost::from_owned(
                Box::new(
                    InProcessAdapter::new(conforming_tables(), 1).expect("the fixture tables"),
                ),
                1,
                EventRetentionPolicy::new(NonZeroUsize::new(64).expect("nonzero")),
            )
            .expect("a trusted fixture host"),
        );
        let port = std::rc::Rc::new(host.model_port());
        let manifest = canonical_fixture_manifest();
        let artifact = LoadArtifact {
            hash: canonical_fixture_hash(&manifest),
            manifest,
            snapshot: canonical_fixture_snapshot(),
            // The fixture's decoder profile advertises fixed code 0 alone.
            destinations: vec![0],
        };
        let policy = fixture_plan().policy().expect("the fixture policy");
        let payload = canonical_fixture_payload();
        let (sources, slots) = fixture_sources(&host, &port, 3);
        let sources = std::cell::RefCell::new(sources);
        let next = std::cell::Cell::new(0);
        let load = |original: &mut OriginalPublicationBody, hashed: &[u8]| {
            let hash = canonical_fixture_chunk_hash(hashed);
            let opened = sources
                .borrow_mut()
                .take(&slots[next.replace(next.get() + 1)])
                .expect("the next fixture row");
            PluginSession::over_fronts(
                crate::backend::Backend::Amd,
                original,
                host.execution(),
                std::rc::Rc::clone(&port),
                opened,
                &artifact,
                &policy,
                None,
                None,
                |write| {
                    write(LoadChunk {
                        component: 0,
                        offset: 0,
                        bytes: &payload,
                        hash,
                    })
                },
                VOCABULARY,
                None,
                std::rc::Rc::clone(&host) as std::rc::Rc<dyn std::any::Any>,
            )
        };
        let mut first_publication = OriginalPublicationBody::prepare();
        let mut second_publication = OriginalPublicationBody::prepare();
        let mut third_publication = OriginalPublicationBody::prepare();
        let first = load(&mut first_publication, &payload).expect("the first model seals");
        let second = load(
            &mut second_publication,
            b"not the bytes this hash describes",
        )
        .expect_err("a chunk whose hash does not describe it is refused");
        assert!(
            second.to_string().contains("was refused"),
            "the second load refused for another reason: {second}"
        );
        // **The first model, after the second failed.** Its pool is still its pool and it still
        // answers rows.
        let (capacity, placement) = first
            .capacity()
            .expect("the first model's workspace still reports its pool");
        assert!(
            capacity.pool_blocks > 0 && placement.blocks == capacity.pool_blocks,
            "the first model's pool changed when the second load failed: {capacity:?} {placement:?}"
        );
        let (mut executor, _kept) = first
            .into_executor(
                crate::serve::declarations_for(2).expect("declarations"),
                tenta_serving::fixture::versions(),
                None,
            )
            .expect("the first model still builds an executor");
        assert_eq!(
            ModelStepExecutor::reserve_seat(&mut executor, RequestSlotId::new(0), 16)
                .expect("an answer"),
            None,
            "the first model still promises a seat its prompt"
        );
        let row =
            ModelStepExecutor::prefill(&mut executor, RequestSlotId::new(0), &[3, 5], 0, true)
                .expect("the first model still prefills")
                .expect("the last chunk decides a row");
        assert_eq!(row.len(), VOCABULARY as usize);
        // **And the host is still able to load.** A refused load that was not given back would
        // leave its session in `Loading` (ADR-0012), and the next model through this port would be
        // refused for a reason that has nothing to do with it.
        let third = load(&mut third_publication, &payload)
            .expect("a third model seals after the second was refused");
        assert!(third.capacity().is_ok(), "the third model reports no pool");
    }

    /// **The binary's ABI load, end to end, on a CPU**: the fixture is registered in process, the
    /// model loaded and sealed through the typed model port, its pool read back, and a serving
    /// executor built over it that prefills and decodes on both seats.
    ///
    /// **Mutation.** Drop the seal, bind the executor to no model, size the logits allocation for
    /// one seat, or send the policy the plan did not build: this fails.
    #[test]
    fn the_conforming_fixture_loads_and_serves_through_the_plugin_session() {
        let _lock = behaviour_lock();
        let mut publication = OriginalPublicationBody::prepare();
        let session = fixture_load(&mut publication, &canonical_fixture_payload())
            .expect("the fixture loads");
        let (capacity, placement) = session.capacity().expect("the workspace reports a pool");
        assert!(
            capacity.pool_blocks > 0 && placement.blocks == capacity.pool_blocks,
            "the pool the workspace reports: {capacity:?} {placement:?}"
        );
        let (mut executor, _kept) = session
            .into_executor(
                crate::serve::declarations_for(2).expect("declarations"),
                tenta_serving::fixture::versions(),
                None,
            )
            .expect("the executor is built over the sealed model");
        assert!(
            executor.model_binding().is_some(),
            "the executor names the model it was built over"
        );
        for seat in 0..2 {
            let slot = RequestSlotId::new(seat);
            // A prompt chunk is admitted within the seat's promise, as a flow's open reserves it.
            assert_eq!(
                ModelStepExecutor::reserve_seat(&mut executor, slot, 16).expect("an answer"),
                None,
                "the seat is promised its prompt"
            );
            let row = ModelStepExecutor::prefill(&mut executor, slot, &[3, 5], 0, true)
                .expect("a prefill through the ABI")
                .expect("the last chunk decides a row");
            assert_eq!(row.len(), VOCABULARY as usize);
            let row = ModelStepExecutor::decode(&mut executor, slot, 7, 2).expect("a decode");
            assert_eq!(row.len(), VOCABULARY as usize);
        }
        // **And the group-15 half**, which only an executable bound to its model may call: the two
        // seats' next steps in one dispatch, each row claimed by the seat that asked for it.
        let steps = [
            tenta_serving::BatchedStep {
                slot: RequestSlotId::new(0),
                token: 9,
                position: 3,
            },
            tenta_serving::BatchedStep {
                slot: RequestSlotId::new(1),
                token: 11,
                position: 3,
            },
        ];
        assert_eq!(
            ModelStepExecutor::decode_batched(&mut executor, &steps).expect("a batched decode"),
            2
        );
        for step in steps {
            let row =
                ModelStepExecutor::decode(&mut executor, step.slot, step.token, step.position)
                    .expect("the row the batch prepared");
            assert_eq!(row.len(), VOCABULARY as usize);
        }
    }

    /// **A write whose hash is not its bytes' is refused, and the load with it** — the backend's
    /// check reached through this session, not assumed of it.
    ///
    /// **Mutation.** Swallow a refused write, or seal after one: this fails.
    /// **A manifest naming a destination the backend does not advertise is refused before the
    /// load begins** (ADR-0012 amendment; ABI 18 review MEDIUM-4). The fixture's decoder profile
    /// advertises fixed code 0 alone; a manifest that also names 3 never reaches
    /// `begin_model_load`, so the backend holds no session for it.
    ///
    /// Mutation: drop the `admit_destinations` call before `begin`: the load begins.
    #[test]
    fn a_destination_the_backend_does_not_advertise_refuses_the_load_before_it_begins() {
        let _lock = behaviour_lock();
        let before = model_resource_snapshot();
        let mut publication = OriginalPublicationBody::prepare();
        let refused = fixture_load_with(
            &mut publication,
            &canonical_fixture_payload(),
            VOCABULARY,
            true,
            false,
            vec![0, 3],
        )
        .expect_err("an unadvertised destination");
        let message = refused.to_string();
        assert!(
            message.contains("does not advertise destination encoding 3"),
            "{message}"
        );
        assert!(publication.load.is_none(), "a load began");
        let after = model_resource_snapshot();
        assert_eq!(
            after.sessions, before.sessions,
            "the backend holds a session for a refused load: {before:?} then {after:?}"
        );
    }

    /// **The comparison reads both halves of the capability row**: a fixed code by its bit, a
    /// registry code by its registry bit, and a code no weight encoding spells never.
    #[test]
    fn every_destination_is_held_to_the_capability_row() {
        use tenta_serving::plugin::ModelArtifactLoadCapabilityRepr;
        let mut row = ModelArtifactLoadCapabilityRepr {
            struct_size: std::mem::size_of::<ModelArtifactLoadCapabilityRepr>(),
            profile: canonical_fixture_snapshot().profile,
            manifest_version: ModelArtifactLoadCapabilityRepr::MANIFEST_VERSION,
            supported_encodings: 1 | (1 << 8),
            supported_schedule_classes: 1,
            max_chunk_bytes: ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES,
            supported_registry_encodings: [0; 8],

            max_in_flight: 0,
            max_in_flight_per_seat: 0,
        };
        row.supported_registry_encodings[0] = 1 << (121 - 64);
        assert!(super::admit_destinations(&row, &[0, 8, 121]).is_ok());
        for refused in [3, 120, 66, 9] {
            assert!(
                super::admit_destinations(&row, &[0, refused]).is_err(),
                "{refused}"
            );
        }
        assert_eq!(
            super::destination_encodings([8, 0, 121, 8, 0].into_iter()),
            vec![0, 8, 121]
        );
    }

    #[test]
    fn a_chunk_whose_hash_is_not_its_bytes_refuses_the_load() {
        let _lock = behaviour_lock();
        let before = model_resource_snapshot();
        let mut publication = OriginalPublicationBody::prepare();
        let refused =
            fixture_load(&mut publication, b"not the payload").expect_err("a mutated chunk hash");
        assert!(publication.entered && publication.returned);
        assert!(publication.backend.is_some() && publication.device.is_some());
        assert!(publication.load.is_some() && publication.workspace.is_some());
        let first = publication
            .first_io_refusal
            .as_ref()
            .expect("the actual first write cause") as *const _;
        let message = refused.to_string();
        assert!(
            message.contains("write 0 (component 0, offset 0, 8 bytes) was refused"),
            "{message}"
        );
        // **And the load was given back, not dropped.** The backend keeps the session and
        // everything it cut for it until it is told the load is over — since S2d the mixed arena is
        // cut at the *first* weights write, so a chunk refused half way through a multi-gigabyte
        // model would abandon the whole arena, which ADR-0032's retention owner never sees.
        //
        // **Mutation.** Removing the `abort_the_load` on the failure path: the session stays
        // `Loading` and this fails.
        assert_eq!(
            publication
                .first_io_refusal
                .as_ref()
                .expect("the same retained write cause") as *const _,
            first
        );
        let after = model_resource_snapshot();
        assert_eq!(
            after.aborted_sessions,
            before.aborted_sessions + 1,
            "the refused load was not aborted: {before:?} then {after:?}"
        );
        assert_eq!(
            after.loading_sessions, before.loading_sessions,
            "a session was left open on the backend: {before:?} then {after:?}"
        );
    }

    #[test]
    fn a_stream_that_retries_and_swallows_a_write_refusal_stays_fenced() {
        let _lock = behaviour_lock();
        let mut publication = OriginalPublicationBody::prepare();
        let refused = fixture_load_with(
            &mut publication,
            b"not the payload",
            VOCABULARY,
            true,
            true,
            vec![0],
        )
        .expect_err("swallowing a callback refusal cannot publish the load");
        assert!(publication.entered && publication.returned);
        assert_eq!(
            publication.writes_entered, 1,
            "no second original write helper entry"
        );
        assert_eq!(publication.writes_returned, 1);
        assert_eq!(publication.written, 0);
        assert!(
            !publication.seal_entered,
            "the swallowed refusal cannot enter the seal"
        );
        assert!(publication.abort_entered && publication.abort_reply.is_some());
        let cause = publication
            .first_io_refusal
            .as_ref()
            .expect("the original first write cause");
        assert_eq!(refused.to_string(), cause.to_string());
        assert!(publication.backend.is_some() && publication.device.is_some());
        assert!(publication.load.is_some() && publication.workspace.is_some());
    }

    /// **A failure after the seal releases the model, rather than leaving it resident with nothing
    /// able to name it** (ADR-0034 Stage 3, S4).
    ///
    /// The seal succeeds and `into_executor` is then refused — here because the composition
    /// declares more seats than the workspace was cut for, which is the check at its first line.
    /// Before this the fronts were dropped and the model stayed on the card for the life of the
    /// process.
    ///
    /// **Mutation.** Removing the `release_the_model` on `into_executor`'s failure path: the model
    /// is never released and this fails.
    #[test]
    fn a_failure_after_the_seal_releases_the_model() {
        let _lock = behaviour_lock();
        let before = model_resource_snapshot();
        let mut publication = OriginalPublicationBody::prepare();
        let session = fixture_load(&mut publication, &canonical_fixture_payload())
            .expect("the fixture loads");
        let refused = session
            .into_executor(
                crate::serve::declarations_for(4).expect("declarations"),
                tenta_serving::fixture::versions(),
                None,
            )
            .expect_err("a composition wider than the workspace is refused");
        assert!(
            refused.to_string().contains("the workspace was cut for"),
            "{refused}"
        );
        // **Everything the load and the executor took is back**, which is what the backend's own
        // counters say: `destroy` refuses `BUSY` while a live model or an unfinished load stands on
        // one of its devices, and takes their records with it when it succeeds. So a snapshot equal
        // to the one before the load is the model released, the workspace released, the device
        // closed and the backend destroyed, all four.
        let after = model_resource_snapshot();
        assert_eq!(
            after, before,
            "the failed composition kept something: {before:?} then {after:?}"
        );
    }

    /// **A refused seal is given back too**, and not only a refused write: the abort is on the same
    /// chain as the seal, and moving it in front of the seal — which is where a reading eye puts
    /// it, because the writes are what it looks like it is for — left a session standing for the
    /// life of the process with whatever the backend cut for it, and nothing said so.
    ///
    /// **Both kinds of certain seal refusal are driven.** `ALREADY_RELEASED` makes the hosting
    /// adapter drop the load's seal reservation; any other certain refusal (`INVALID` here) keeps
    /// it for an exact replay, and the abort this chain makes retires it (ADR-0012:
    /// `Poisoned + abort -> Aborted`). Either way the abort reaches the backend, so one bad
    /// artifact does not hold the device's model loading for the life of the process. Only an
    /// uncertain seal answer keeps the abort refused, and that is the hosting adapter's rule.
    ///
    /// **Mutation.** Moving `.inspect_err(abort_the_load)` in front of `.and_then(seal)`: the
    /// session never becomes `Aborted` and this fails.
    #[test]
    fn a_refused_seal_gives_the_load_back() {
        let _lock = behaviour_lock();
        for status in [Status::ALREADY_RELEASED, Status::INVALID] {
            let before = model_resource_snapshot();
            refuse_only_with(GroupFunction::SealModel, status);
            let mut publication = OriginalPublicationBody::prepare();
            let refused = fixture_load(&mut publication, &canonical_fixture_payload())
                .expect_err("a seal the backend refuses");
            refuse_only(None);
            assert!(
                refused.to_string().contains("sealing the model"),
                "the load failed somewhere other than the seal: {refused}"
            );
            assert!(
                matches!(publication.abort_reply, Some(Ok(()))),
                "the abort after a {status:?} seal refusal was refused"
            );
            let after = model_resource_snapshot();
            assert_eq!(
                after.aborted_sessions,
                before.aborted_sessions + 1,
                "the load a {status:?} seal left behind was not aborted: {before:?} then {after:?}"
            );
            assert_eq!(
                after.loading_sessions, before.loading_sessions,
                "a session was left open on the backend: {before:?} then {after:?}"
            );
        }
    }

    /// **Every failure point of `into_executor` gives back what it created**, by the guard that
    /// holds it rather than by a list (ADR-0034 Stage 3, S4).
    ///
    /// Each case drives one point and then asserts the fixture's own counters return to where the
    /// load found them: no device left open, no backend, no allocation, no executable region, and
    /// the model released. Before the guard, a refusal at any point but the first dropped the
    /// fronts, and `unload_region`, `free`, `close_device` and `destroy` were never called —
    /// `ExecutionResourceOwner` has no `Drop`, and `ResourceOwnerConstructionError::into_parts` was
    /// discarded by a `.map_err`.
    ///
    /// **`ExecutionBufferBinding::new` and `ExecutionResourceOwner::new` are not driven here**:
    /// both are this side's admissions of extents and of a bundle this very function assembles, so
    /// no backend — conforming or refusing — can make either of them refuse on this path. They are
    /// covered by construction: they sit between the same two statements as the points below, with
    /// the same guard in scope, and `owner_over` puts the pieces `into_parts` hands back into it.
    ///
    /// **Mutation.** Dropping the retirement guard's `Drop`, or taking any one arm out of it: the
    /// counter that arm retires stops returning to zero and this fails on the case that reaches it.
    #[test]
    fn every_failure_of_into_executor_gives_back_what_it_created() {
        let _lock = behaviour_lock();
        /// One case: what the refusal must name, what the plugin refuses, and the three inputs
        /// that decide which point of the body is reached.
        struct Case {
            named: &'static str,
            refuse: Option<GroupFunction>,
            seats: u32,
            vocabulary: u32,
            budget: Option<u64>,
        }
        let case = |named, refuse, seats, vocabulary, budget| Case {
            named,
            refuse,
            seats,
            vocabulary,
            budget,
        };
        let cases = [
            case("the workspace was cut for", None, 4, VOCABULARY, None),
            case(
                "compiling the model's executable",
                Some(GroupFunction::CompileRegion),
                2,
                VOCABULARY,
                None,
            ),
            case("allocating the logits rows", None, 2, 0, None),
            case(
                "binding the executable's buffers",
                Some(GroupFunction::Bind),
                2,
                VOCABULARY,
                None,
            ),
            case(
                "building the serving executor",
                Some(GroupFunction::SetPrefixStoreBudget),
                2,
                VOCABULARY,
                Some(4096),
            ),
            case(
                "binding the executable to its model",
                Some(GroupFunction::BindModel),
                2,
                VOCABULARY,
                None,
            ),
        ];
        for Case {
            named,
            refuse,
            seats,
            vocabulary,
            budget,
        } in cases
        {
            let before = model_resource_snapshot();
            let mut publication = OriginalPublicationBody::prepare();
            let session = fixture_load_with(
                &mut publication,
                &canonical_fixture_payload(),
                vocabulary,
                true,
                false,
                vec![0],
            )
            .expect("the fixture loads")
            .with_prefix_store_budget(budget);
            refuse_only(refuse);
            let refused = session
                .into_executor(
                    crate::serve::declarations_for(seats).expect("declarations"),
                    tenta_serving::fixture::versions(),
                    None,
                )
                .expect_err("this point is refused");
            refuse_only(None);
            assert!(
                refused.to_string().contains(named),
                "the refusal was not {named}: {refused}"
            );
            // The whole snapshot, not a field of it: `destroy` refuses `BUSY` while a live model
            // or an unfinished load stands on one of its devices, so a snapshot equal to the one
            // before the load is every piece back — region, both allocations, device, backend,
            // workspace and model.
            let after = model_resource_snapshot();
            assert_eq!(
                after, before,
                "{named}: something was not given back: {before:?} then {after:?}"
            );
        }
    }

    /// **The fit the command line asked for reaches the backend as written**: the pool rule,
    /// the weight placement, the host tier, the seats, the window and the prefill chunk.
    ///
    /// **Mutation.** Send a budget as a whole pool, drop `--weights-on-card` or `--kv-in-host`, or
    /// send another chunk than the backend's own pass the plan carries: this fails.
    #[test]
    fn the_plan_reaches_the_workspace_policy_as_written() {
        let whole = WorkspacePlan {
            pool: KvPoolSize::Whole,
            weights_on_card: WeightsOnCard::Fit,
            kv_in_host: 0,
            ..fixture_plan()
        }
        .policy()
        .expect("a whole pool");
        assert_eq!(
            (
                whole.pool_kind,
                whole.pool_value,
                whole.weights_on_card_kind
            ),
            (0, 0, 0)
        );
        let fitted = WorkspacePlan {
            pool: KvPoolSize::FitBudget(8 << 30),
            weights_on_card: WeightsOnCard::AtMost(4096),
            kv_in_host: 1 << 20,
            ..fixture_plan()
        }
        .policy()
        .expect("a budgeted pool");
        assert_eq!(
            (
                fitted.pool_kind,
                fitted.pool_value,
                fitted.weights_on_card_kind,
                fitted.weights_on_card_value,
                fitted.kv_in_host,
                fitted.seats,
                fitted.selected_context,
                fitted.prefill_chunk_tokens,
            ),
            (3, 8 << 30, 2, 4096, 1 << 20, 2, 256, 512),
            "`--vram-budget`, `--weights-on-card`, `--kv-in-host` and the backend's own prompt pass \
             reach the backend as written"
        );
    }

    /// A start tells nobody to wait for a request: none is in flight.
    #[test]
    fn a_snapshot_store_with_no_room_asks_for_more_memory() {
        let said =
            super::snapshot_store_refusal(&tenta_serving::ServingRefusal::SeatPoolExhausted {
                pool: tenta_serving::ports::ExhaustedSeatPool::StatePages,
            });
        assert!(
            said.contains("the state-pages has nothing to give; write a larger --vram")
                && !said.contains("in flight"),
            "{said}"
        );
    }

    #[test]
    #[ignore = "reads two retained Nano targets"]
    fn nano_target_snapshots_bind_the_retained_files_and_irregular_schedule() {
        nano_snapshots_bind(&["MXFP4", "nano-pair"]);
    }

    #[test]
    #[ignore = "reads Nano's UD-IQ2_XXS and UD-Q3_K_XL files, which the owner had removed from the Mac on 2026-12-27"]
    fn nano_target_snapshots_of_two_and_three_bits_bind() {
        nano_snapshots_bind(&["UD-IQ2_XXS", "UD-Q3_K_XL"]);
    }

    fn nano_snapshots_bind(names: &[&str]) {
        for &name in names {
            let pair = name == "nano-pair";
            let file = if pair {
                name.to_owned()
            } else {
                format!("whole/NemoChonk-Nano-95B-A7B-Preview-{name}.gguf")
            };
            let mut body = super::PreparedModelConstruction::prepare(
                tenta_serving::moe_artifact::RoutedEngine::Declared,
                tenta_serving::products::ProductTable::of_backend(
                    tenta_serving::graph::NVIDIA_REALIZATION_ID,
                    tenta_serving::producer::WeightBridges::NONE,
                ),
            );
            let path = std::path::Path::new(tenta_test_models::path(&file));
            let original = body.declared_context_original(path).unwrap();
            assert!(body.produce_original(path), "{:?}", body.first_cause);
            let ready = body.ready().unwrap();
            let model = ready.model_handle().unwrap();
            assert_eq!(original, model.declared_shape().unwrap().context);
            assert_eq!(
                ready.production_pass(),
                Some(&super::ProducerPass::Sequential(
                    super::SequentialCause::NemoChonkNano
                ))
            );
            assert!(model.snapshot().is_err());
            let snapshot = super::decoder_snapshot(model).unwrap();
            let wire = super::snapshot_repr(&snapshot).unwrap();
            assert_eq!(wire, ready.artifact.snapshot);
            assert_eq!(
                ready.produced().unwrap().manifest().model_snapshot_hash,
                *snapshot.hash()
            );
            wire.admit().unwrap();
            assert_eq!(
                wire.source_artifact_hash.to_hash().unwrap(),
                model.source_artifact_hash().unwrap()
            );
            assert_eq!(wire.source_artifact_length, model.source_artifact_length());
            assert_eq!(wire.snapshot_hash.to_hash().unwrap(), *snapshot.hash());
            assert_eq!(wire.shape_hash.to_hash().unwrap(), *snapshot.shape_hash());
            assert_eq!(
                snapshot.source().domain().name(),
                if pair { "gguf-set" } else { "gguf-artifact" }
            );
            let shape = snapshot.shape();
            assert_eq!(
                wire.shape.gdp,
                shape.recurrence.unwrap().gdp.unwrap().words()
            );
            assert_eq!(
                wire.shape.moe,
                tenta_serving::plugin::MoeShapeRepr::of(shape.moe.as_ref())
            );
            assert_eq!(wire.shape.recurrence_full_attention_interval, 0);
            eprintln!(
                "Nano target {name} has {} source bytes",
                wire.source_artifact_length
            );
        }
    }

    /// **A routed-experts model's shape is read off its load snapshot** (`moe_artifact::routed_load_snapshot`), never
    /// off `AdmittedModel::snapshot`, which refuses a routed file by name: the composition reads this shape for every
    /// served model, so the refusal ended every `serve` and `run` of OLMoE after its load (found 2026-11-25; the served
    /// proof is `evidence/TF-P02-104/amd-rewinding-store-served-20261125.md`, no host fixture holds a routed file).
    ///
    /// **Mutation (run).** Take the routed arm out of `model_shape`: this fails (and an OLMoE start ends with `the
    /// admitted model's snapshot: ... a routed-experts model's load snapshot is its resident metadata's`).
    #[test]
    fn a_routed_models_shape_is_its_load_snapshots() {
        let flat = include_str!("plugin_session.rs")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            flat.matches(
                "pub(crate) fn model_shape(&self) -> io::Result<ModelShapeRepr> { let model = \
                 self.model_handle()?; if model.recognised().family.routes_experts() { return \
                 tenta_serving::moe_artifact::routed_load_snapshot(&model) .map(|snapshot| snapshot.shape)"
            )
            .count(),
            1,
            "the session's shape of a routed model is not its load snapshot's"
        );
        assert_eq!(
            flat.matches(
                "if model.recognised().family == tenta_serving::ModelFamily::RobertaPostNorm { return \
                 tenta_serving::post_norm_artifact::post_norm_load_snapshot(&model) .map(|snapshot| snapshot.shape)"
            )
            .count(),
            1,
            "the session's shape of a post-norm model is not its load snapshot's"
        );
        assert_eq!(
            flat.matches(
                "if model.recognised().family == tenta_serving::ModelFamily::Gemma4Text { return \
                 tenta_serving::gemma4_artifact::gemma4_load_snapshot(&model) .map(|snapshot| snapshot.shape)"
            )
            .count(),
            1,
            "the session's shape of a Gemma 4 text model is not its load snapshot's"
        );
    }

    /// **One position of one seat costs both halves of every layer, in sixteen-bit elements**:
    /// `bielik-7b`'s forty layers of 1 024 key-and-value elements are 163 840 bytes. The figure is
    /// what the default host allowance leaves the prefix store a window of (slice D2's review:
    /// halving it stayed green).
    ///
    /// **Mutation.** Drop either factor of two, or read another figure of the shape: this fails.
    #[test]
    fn a_position_costs_both_halves_of_every_layer_in_sixteen_bits() {
        let shape = super::ModelShapeRepr {
            layers: 40,
            kv_elements: 1024,
            hidden: 4096,
            head_dim: 128,
            kv_heads: 8,
            ..canonical_fixture_snapshot().shape
        };
        assert_eq!(super::kv_bytes_per_position_of(&shape), 163_840);
        // **And the method the roots call is the function, unchanged** (round 4 of the review:
        // `… / 2` in the method stayed green while the test held the function).
        let flat = include_str!("plugin_session.rs")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            flat.matches(
                "pub(crate) fn kv_bytes_per_position(&self) -> u64 { \
                 kv_bytes_per_position_of(&self.artifact.snapshot.shape) }"
            )
            .count(),
            1,
            "the method the default allowance and the split read is not the function this holds"
        );
        // **And the arena the weight prediction starts from is the manifest's, unchanged** (the
        // review of slice N1).
        // Since the original admission owner (ADR-0035) the prepared model keeps the arena it
        // read from the producer once, so both halves are held: the method returns that field,
        // and the field is read from the produced manifest.
        assert_eq!(
            flat.matches(
                "pub(crate) const fn weight_arena_bytes(&self) -> u64 { \
                 self.weight_arena_bytes }"
            )
            .count(),
            1,
            "the arena the host tier's division predicts from is not the manifest's"
        );
        assert_eq!(
            flat.matches(
                "let weight_arena_bytes = \
                 produced.weight_arena_bytes();"
            )
            .count(),
            1,
            "the arena the prepared model keeps is not read from the produced manifest"
        );
    }

    /// **A refused publication keeps the built parent and closes what was opened for it**: the
    /// first model's device opens and takes its installation, the second model's device is
    /// refused, the error names it, the parent comes back (its gate never published), and the
    /// device and the backends the publication created are all given back.
    #[test]
    fn a_refused_publication_keeps_the_parent_and_closes_what_it_opened() {
        let _lock = behaviour_lock();
        let host = TrustedExecutionHost::from_owned(
            Box::new(InProcessAdapter::new(conforming_tables(), 1).expect("the fixture tables")),
            1,
            EventRetentionPolicy::new(NonZeroUsize::new(64).expect("nonzero")),
        )
        .expect("a trusted fixture host");
        let port = host.model_port();
        let slots: Vec<super::SourceBody> = (0..2)
            .map(|index| {
                std::rc::Rc::new(super::OriginalPreparedSourceSlot::prepare(
                    index,
                    tenta_serving::moe_artifact::RoutedEngine::Declared,
                    tenta_serving::products::ProductTable::of_backend(
                        tenta_serving::graph::AMD_REALIZATION_ID,
                        tenta_serving::producer::WeightBridges::NONE,
                    ),
                ))
            })
            .collect();
        let before = model_resource_snapshot();
        refuse_after(GroupFunction::OpenDevice, 1);
        let refused = super::PublishedSources::publish(
            &host.execution(),
            &port,
            0,
            &[],
            fixture_startup(),
            &slots,
        );
        refuse_only(None);
        let Err(refusal) = refused else {
            panic!("a refused installation must refuse the publication");
        };
        assert!(
            refusal.error.to_string().contains("opening the device"),
            "{}",
            refusal.error
        );
        assert!(refusal.construction.is_none());
        let parent = refusal.parent.expect("the built parent is retained");
        assert!(
            parent.issue(0).is_err(),
            "the parent keeps its unpublished registration"
        );
        let after = model_resource_snapshot();
        assert_eq!(
            after.devices, before.devices,
            "every opened device was closed"
        );
        assert_eq!(
            after.backends, before.backends,
            "every created backend was destroyed"
        );
    }

    /// **A drafter given back while attached is detached before it is released** (the shutdown's order, shape A of
    /// 2026-11-20): two models sealed through one port, the second held as the first's drafter and attached; the
    /// fixture, as NVIDIA does (`DrafterLent`), refuses to release a model a target still drafts with. Dropping the
    /// drafter with its target alive must therefore send the detach first: its model is released and its device
    /// closed, and the target is released afterwards as any model is.
    ///
    /// **Mutation.** Take the detach out of the drafter's drop: the fixture answers its release `BUSY`, the model is
    /// not released and the count assertion fails.
    #[test]
    fn a_drafter_dropped_while_attached_is_detached_before_its_release() {
        let _lock = behaviour_lock();
        let host = std::rc::Rc::new(
            TrustedExecutionHost::from_owned(
                Box::new(
                    InProcessAdapter::new(conforming_tables(), 1).expect("the fixture tables"),
                ),
                1,
                EventRetentionPolicy::new(NonZeroUsize::new(64).expect("nonzero")),
            )
            .expect("a trusted fixture host"),
        );
        let port = std::rc::Rc::new(host.model_port());
        let manifest = canonical_fixture_manifest();
        let artifact = LoadArtifact {
            hash: canonical_fixture_hash(&manifest),
            manifest,
            snapshot: canonical_fixture_snapshot(),
            destinations: vec![0],
        };
        let policy = fixture_plan().policy().expect("the fixture policy");
        let payload = canonical_fixture_payload();
        let (sources, slots) = fixture_sources(&host, &port, 2);
        let sources = std::cell::RefCell::new(sources);
        let load = |original: &mut OriginalPublicationBody, row: usize| {
            let opened = sources
                .borrow_mut()
                .take(&slots[row])
                .expect("the fixture row");
            PluginSession::over_fronts(
                crate::backend::Backend::Amd,
                original,
                host.execution(),
                std::rc::Rc::clone(&port),
                opened,
                &artifact,
                &policy,
                None,
                None,
                |write| {
                    write(LoadChunk {
                        component: 0,
                        offset: 0,
                        bytes: &payload,
                        hash: canonical_fixture_chunk_hash(&payload),
                    })
                },
                VOCABULARY,
                None,
                std::rc::Rc::clone(&host) as std::rc::Rc<dyn std::any::Any>,
            )
            .expect("a fixture model seals")
        };
        let mut target_publication = OriginalPublicationBody::prepare();
        let mut drafter_publication = OriginalPublicationBody::prepare();
        let target = load(&mut target_publication, 0);
        let PluginSession {
            sealed,
            backend,
            device,
            source_parent,
            source_row,
            ..
        } = load(&mut drafter_publication, 1);
        let mut held = super::HeldDrafter {
            sealed,
            port: std::rc::Rc::clone(&port),
            execution: host.execution(),
            opened: Some(super::OpenedSourceRow {
                parent: source_parent,
                row: source_row,
                backend,
                device,
            }),
            entry: &tenta_serving::dflash::CATALOGUE[0],
            whole_block: 0,
            selector: false,
            figures: tenta_serving::DrafterFigures::default(),
            seat_record_bytes: None,
            held_bytes: None,
            lent_to: None,
        };
        held.attach(&host.execution(), &target)
            .expect("the fixture attaches a drafter to empty seats");
        assert!(
            held.lent_to.is_some(),
            "an attached drafter names its target"
        );
        let before = model_resource_snapshot();
        // the target is alive: the order every exit of a drafting server takes
        drop(held);
        let after = model_resource_snapshot();
        assert_eq!(
            after.models + 1,
            before.models,
            "the drafter's model was not released: its detach did not go first"
        );
        assert_eq!(
            after.devices + 1,
            before.devices,
            "the drafter's device was not closed"
        );
        // and the target is given back as any model is
        super::release_the_sealed(
            &target.port,
            (&target.source_parent, target.source_row),
            &target.sealed,
        );
        assert_eq!(
            model_resource_snapshot().released_models,
            after.released_models + 1,
            "the target was not released after its drafter"
        );
    }

    /// **A BF16 prompt's pins name the card of its own model**: two models of one process, each over two cards of its own,
    /// name their first cards, neither the process's card nor a peer's. Other backends and plans ask no card. The numbers are
    /// past every driver's, so the refusal says which card was asked.
    ///
    /// **Mutation.** Ask the process's card, the last peer, or answer a card that cannot be read with no architecture: a row
    /// fails.
    #[test]
    fn the_pins_of_a_bf16_prompt_name_the_card_of_its_own_model() {
        use tenta_serving::plugin::{PLAN_BF16, PrecisionRoleRepr as Role, precision_role as role};
        const PAST: u64 = 1 << 40;
        let _lock = behaviour_lock();
        let (_reporting, plugin) = fixture_host();
        let encodings = tenta_serving::plugin::KvBlockBytesRepr::ENCODING_FP16;
        let reports = plugin
            .placement_reports_on(0, &[], (encodings, encodings))
            .expect("the fixture's card");
        let reports = std::rc::Rc::new(reports);
        let host = std::rc::Rc::new(
            TrustedExecutionHost::from_owned(
                Box::new(
                    InProcessAdapter::new(conforming_tables(), 1).expect("the fixture tables"),
                ),
                1,
                EventRetentionPolicy::new(NonZeroUsize::new(64).expect("nonzero")),
            )
            .expect("a trusted fixture host"),
        );
        let port = std::rc::Rc::new(host.model_port());
        let manifest = canonical_fixture_manifest();
        let artifact = LoadArtifact {
            hash: canonical_fixture_hash(&manifest),
            manifest,
            snapshot: canonical_fixture_snapshot(),
            destinations: vec![0],
        };
        let payload = canonical_fixture_payload();
        let policy = fixture_plan().policy().expect("the fixture policy");
        let cards = [PAST + 3, PAST + 1];
        let (mut sources, slots) =
            fixture_sources_on(&host, &port, 2, &[(0, cards[0]), (1, cards[1])]);
        let term = [Role::request(
            role::PROMPT_ACTIVATION,
            Role::PREFERRED,
            PLAN_BF16,
            [1, 0, 0, 0],
        )];
        let exact = [Role::request(
            role::PROMPT_ACTIVATION,
            Role::PREFERRED,
            Role::NATIVE,
            [0; 4],
        )];
        let hash = |seed| {
            let schema = tenta_serving::SchemaId::new("planned-versions-test", 1).expect("schema");
            tenta_serving::ContentHash::new(schema, [seed; 32])
        };
        let base = tenta_serving::PinnedVersions::pin(hash(1), hash(2), hash(3), 256);
        for (slot, card) in slots.iter().zip(cards) {
            let span = super::SpanPlan {
                peers: vec![card + 4],
                rank_pools: Vec::new(),
                ends: vec![2, 3],
                stage_cached: Vec::new(),
                tensor: None,
                replan: None,
                pool: fixture_plan().pool,
                first_reports: std::rc::Rc::clone(&reports),
                member: None,
            };
            let mut original = OriginalPublicationBody::prepare();
            let mut session = PluginSession::over_fronts(
                crate::backend::Backend::Amd,
                &mut original,
                host.execution(),
                std::rc::Rc::clone(&port),
                sources.take(slot).expect("the fixture row"),
                &artifact,
                &policy,
                None,
                Some(&span),
                |write| {
                    write(LoadChunk {
                        component: 0,
                        offset: 0,
                        bytes: &payload,
                        hash: canonical_fixture_chunk_hash(&payload),
                    })
                },
                VOCABULARY,
                None,
                std::rc::Rc::clone(&host) as std::rc::Rc<dyn std::any::Any>,
            )
            .expect("a fixture model seals over two cards");
            assert_eq!(session.device.physical_device(), card);
            assert_eq!(session.peer_devices[0].physical_device(), card + 4);
            assert_eq!(session.planned_versions(&base, &exact).expect("pins"), base);
            assert_ne!(session.planned_versions(&base, &term).expect("pins"), base);
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            {
                session.chosen = crate::backend::Backend::Nvidia;
                assert_eq!(session.planned_versions(&base, &exact).expect("pins"), base);
                let refusal = session.planned_versions(&base, &term).expect_err("no card");
                assert!(
                    refusal
                        .to_string()
                        .contains(&format!("card {card} cannot be read")),
                    "{refusal}"
                );
            }
            session.chosen = crate::backend::Backend::Amd;
        }
    }

    /// **A refused model release keeps the source row**, so the device it holds is not reported
    /// free; an answered release gives the row back.
    #[test]
    fn a_refused_release_keeps_the_source_row() {
        let _lock = behaviour_lock();
        let mut original = OriginalPublicationBody::prepare();
        let session = fixture_load(&mut original, &canonical_fixture_payload())
            .expect("the fixture model seals");
        refuse_only(Some(GroupFunction::ReleaseModel));
        super::release_the_sealed(
            &session.port,
            (&session.source_parent, session.source_row),
            &session.sealed,
        );
        refuse_only(None);
        assert!(
            session.source_parent.retire_row(session.source_row).is_ok(),
            "the refused release must not have retired the row"
        );

        let mut original = OriginalPublicationBody::prepare();
        let session = fixture_load(&mut original, &canonical_fixture_payload())
            .expect("the fixture model seals");
        super::release_the_sealed(
            &session.port,
            (&session.source_parent, session.source_row),
            &session.sealed,
        );
        assert!(
            session
                .source_parent
                .retire_row(session.source_row)
                .is_err(),
            "the answered releases already retired the row"
        );
    }
}

#[cfg(all(
    test,
    feature = "apple-gpu",
    target_arch = "aarch64",
    target_os = "macos"
))]
mod metal_lifecycle_tests;

/// **The catalogue entry that drafts for the model file `target` describes**, the first under the operator's `choice` and
/// the command's `preference` ([`drafter_candidates`]): where none does, no pinned drafter loads
/// ("no pinned drafter is catalogued for this model file").
pub(crate) fn catalogued_drafter(
    target: &tenta_serving::dflash::DraftTarget,
    choice: Option<&'static str>,
    preference: Option<&'static [&'static str]>,
) -> Option<&'static str> {
    drafter_candidates(Some(target), choice, preference)
        .first()
        .map(|entry| entry.id)
}

/// **The catalogue entries that may draft for the model file `target` describes, best first** (ADR-0070, the entry's
/// [`tenta_serving::dflash::DrafterEntry::drafts_for`]). An
/// explicit `--drafter-id` is the only candidate. With a command preference (`serve`'s, best first:
/// [`crate::backend::serving_drafters`]) the first preferred entry that names the file comes first, under its own id or
/// pinned to the stock file's identity (`<id>-stock`), and the only fallback is an entry that
/// downloads nothing (the MTP head cut from the served file). With neither, the first entry that
/// names the file.
fn drafter_candidates(
    target: Option<&tenta_serving::dflash::DraftTarget>,
    choice: Option<&'static str>,
    preference: Option<&'static [&'static str]>,
) -> Vec<&'static tenta_serving::dflash::DrafterEntry> {
    let named_for_file: Vec<&'static tenta_serving::dflash::DrafterEntry> =
        tenta_serving::dflash::CATALOGUE
            .iter()
            .filter(|entry| target.is_some_and(|target| entry.requested_for(target, choice)))
            // the Bielik drafters run on the Apple GPU alone (B1) and the Gemma 4 drafter on AMD and the Apple GPU: a backend
            // whose preference does not list one never takes it as the file's catalogue default
            .filter(|entry| {
                !tenta_serving::dflash::LISTED_BY_BACKEND.contains(&entry.id)
                    || choice == Some(entry.id)
                    || preference.is_some_and(|ids| ids.contains(&entry.id))
            })
            .collect();
    match choice {
        Some(id) => named_for_file
            .into_iter()
            .filter(|entry| entry.id == id)
            .collect(),
        None => match preference {
            Some(ids) => {
                // the first preferred entry that names the file (TF-P02-104 S4: DSpine first where the
                // backend runs it, else the serving default), the serving default, last, also pinned to
                // the stock file's identity; DSpine's stock twin is named in the list itself only where
                // it is measured on the stock file (the Apple GPU, slice A5), else the file keeps its own default
                let last = ids.len().saturating_sub(1);
                let preferred = ids.iter().enumerate().find_map(|(at, id)| {
                    let stock = format!("{id}-stock");
                    named_for_file
                        .iter()
                        .copied()
                        .find(|entry| entry.id == *id || (at == last && entry.id == stock))
                });
                let head = named_for_file
                    .iter()
                    .copied()
                    .find(|entry| !entry.pins_files());
                let mut list: Vec<_> = preferred.into_iter().collect();
                if let Some(fallback) = head
                    && !list.iter().any(|entry| entry.id == fallback.id)
                {
                    list.push(fallback);
                }
                if list.is_empty() {
                    list.extend(named_for_file.first().copied());
                }
                list
            }
            None => named_for_file.first().copied().into_iter().collect(),
        },
    }
}

/// **Why the planner drafts with `entry`** (the start line's `drafter_choice`, TF-P02-104 S4): the operator named
/// it, it is the best the backend runs for the file (the first of a serving preference of several), the serving
/// default, the head cut from the served file that downloads nothing, or the catalogue's first for the file.
fn drafter_choice_reason(
    entry: &tenta_serving::dflash::DrafterEntry,
    choice: Option<&'static str>,
    preference: Option<&'static [&'static str]>,
) -> &'static str {
    // a drafter and its stock twin are one choice, whichever of the two a backend's list names first
    let named = |id: &str| {
        entry.id == id
            || entry.id.strip_suffix("-stock") == Some(id)
            || id.strip_suffix("-stock") == Some(entry.id)
    };
    if choice.is_some() {
        return "operator-named";
    }
    match preference {
        Some(ids) if ids.len() > 1 && named(ids[0]) => "best-for-backend",
        Some(ids) if ids.iter().any(|id| named(id)) => "serving-default",
        _ if !entry.pins_files() => "head-of-the-served-file",
        _ => "catalogue-first",
    }
}

#[cfg(test)]
mod drafter_candidate_tests {
    use super::drafter_candidates;
    use crate::backend::release_classes::{
        bielik_7b_target, draft_target, mixed_target, mxfp4_target, stock_target,
    };
    use tenta_serving::dflash::{DraftTarget, SERVING_DEFAULT};

    fn ids(list: Vec<&'static tenta_serving::dflash::DrafterEntry>) -> Vec<&'static str> {
        list.into_iter().map(|entry| entry.id).collect()
    }

    #[test]
    fn only_a_written_nano_mixer_id_selects_the_causal_draft() {
        use tenta_serving::dflash::{CATALOGUE, NANO_MIXER_DFLASH as MIXER, drafter_by_id};
        let entry = drafter_by_id(CATALOGUE, MIXER).unwrap();
        let mut target = mxfp4_target();
        target.architecture = entry.target.architecture.to_owned();
        target.class = entry.target.classes[0];
        target.predicts = true;
        target.lineage = Default::default();
        for (i, byte) in target.vocabulary.iter_mut().enumerate() {
            *byte =
                u8::from_str_radix(&entry.target.vocabularies[0][i * 2..i * 2 + 2], 16).unwrap();
        }
        let entries = |choice| drafter_candidates(Some(&target), choice, Some(&[MIXER]));
        assert!(entries(None).is_empty());
        assert_eq!(ids(entries(Some(MIXER))), [MIXER]);
        target.predicts = false;
        assert!(drafter_candidates(Some(&target), Some(MIXER), None).is_empty());
        use tenta_serving::dflash::NANO_MIXER_AFFINE as AF;
        assert!(drafter_candidates(Some(&target), Some(AF), None).is_empty());
        target
            .lineage
            .names
            .push(entry.target.lineages[0].to_owned());
        assert_eq!(ids(drafter_candidates(Some(&target), Some(AF), None)), [AF]);
        let compact = drafter_by_id(CATALOGUE, AF).unwrap();
        assert_eq!(
            crate::drafter_cache::directory(compact),
            crate::drafter_cache::directory(entry)
        );
        assert!(
            drafter_candidates(Some(&target), None, Some(&[AF]))
                .into_iter()
                .all(|e| e.id != AF)
        );
    }

    #[test]
    fn the_release_heads_geometry_needs_no_download_and_only_an_explicit_choice_selects_it() {
        use tenta_serving::dflash::{
            CATALOGUE, EMBEDDED_NEMOCHONK_MTP, SERVING_NEMOCHONK_MTP, drafter_by_id,
        };
        let entry = drafter_by_id(CATALOGUE, EMBEDDED_NEMOCHONK_MTP).unwrap();
        let mut target = mxfp4_target();
        target.architecture = entry.target.architecture.to_owned();
        target.class = entry.target.classes[0];
        target.predicts = true;
        let entries =
            |choice| drafter_candidates(Some(&target), choice, Some(&[SERVING_NEMOCHONK_MTP]));
        assert!(entries(None).is_empty());
        assert!(entries(Some(SERVING_NEMOCHONK_MTP)).is_empty());
        assert_eq!(ids(entries(Some(EMBEDDED_NEMOCHONK_MTP))), [entry.id]);
        let (directory, head) = super::nano_head_layout(entry).expect("from the published layout");
        assert!(directory.is_none());
        assert_eq!(head.image_bytes(), 1_872_623_616);
        assert!(head.release_source().is_none());
    }

    /// **`serve` on the stock Qwen 3.8 27B Q4_K_M file drafts with DFlash 2 FP8, and falls back to
    /// the MTP head** that costs no download; every other command keeps the head alone.
    #[test]
    fn the_stock_file_prefers_dflash_fp8_for_serve_and_falls_back_to_its_head() {
        let stock = stock_target();
        let target = Some(&stock);
        assert_eq!(
            ids(drafter_candidates(target, None, Some(&[SERVING_DEFAULT]))),
            ["incoai-qwen3.8-27b-dflash2-fp8-stock", "mtp-qwen38-27b"]
        );
        assert_eq!(
            ids(drafter_candidates(target, None, None)),
            ["mtp-qwen38-27b"]
        );
        assert_eq!(
            ids(drafter_candidates(
                target,
                Some("mtp-qwen38-27b"),
                Some(&[SERVING_DEFAULT])
            )),
            ["mtp-qwen38-27b"]
        );
        assert!(drafter_candidates(target, Some("no-such-drafter"), None).is_empty());
        assert!(drafter_candidates(None, None, Some(&[SERVING_DEFAULT])).is_empty());
    }

    /// **A fine-tune drafts as the release of its class and lineage does; a renamed file drafts as it did**
    /// (ADR-0070): a fine-tune of the mixed class whose card declares `Qwen/Qwen3.8-27B` takes the mixed file's
    /// drafters, one that declares Qwen 3.6 takes none, and the file's own name decides only where it declares no
    /// base model (no file name is read at all).
    #[test]
    fn a_fine_tune_drafts_as_its_class_and_lineage_do() {
        let fine_tune = |bases: &[&str]| DraftTarget {
            lineage: tenta_serving::Lineage {
                base_models: bases.iter().map(|base| (*base).to_owned()).collect(),
                names: vec!["Some-Lab Qwen3.8 27B Coder".to_owned()],
            },
            ..mixed_target()
        };
        let mixed = mixed_target();
        assert_eq!(
            ids(drafter_candidates(
                Some(&fine_tune(&["Qwen/Qwen3.8-27B"])),
                None,
                None
            )),
            ids(drafter_candidates(Some(&mixed), None, None))
        );
        assert!(drafter_candidates(Some(&fine_tune(&["Qwen/Qwen3.6-27B"])), None, None).is_empty());
        assert!(drafter_candidates(Some(&fine_tune(&[])), None, None).is_empty());
    }

    /// **A serving command drafts with DSpine where the backend runs it, on the classes DSpine names**
    /// (TF-P02-104 S4): the Apple GPU (which runs DSpine since its port's slice A4) first chooses DSpine for the
    /// Qwen 3.8 27B Q4_K_M and MXFP4 files, AMD too (its DSpine reads a BF16 or a `Q6_K` head, see
    /// `amd_drafts_with_dspine_only_where_it_reads_the_head`), and the stock Q4_K_M, whose
    /// DSpine twin is not taken by the preference, keeps DFlash 2 and its head; NVIDIA and the CPU keep DFlash 2
    /// everywhere. The start line names why.
    ///
    /// **Mutation caught:** DSpine chosen where the backend does not run it, the stock file losing its
    /// default, or the reason naming the serving default for DSpine.
    #[test]
    fn a_serving_command_drafts_with_dspine_where_the_backend_runs_it() {
        use crate::backend::{Backend, serving_drafters};
        use tenta_serving::dflash::SERVING_DSPINE;
        let first = |backend: Backend, target: &DraftTarget| {
            drafter_candidates(
                Some(target),
                None,
                Some(serving_drafters(
                    backend,
                    std::slice::from_ref(target),
                    crate::backend::DrafterPlace::OneCard,
                )),
            )
            .first()
            .map(|entry| entry.id)
        };
        for target in [mixed_target(), mxfp4_target()] {
            // AMD runs DSpine but drafts with DFlash 2 by default since 2026-12-09
            assert_eq!(
                first(Backend::Amd, &target),
                Some(SERVING_DEFAULT),
                "{target:?}"
            );
            // the Apple GPU runs DSpine since its port's slice A4 and so prefers it as AMD does
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            assert_eq!(
                first(Backend::AppleGpu, &target),
                Some(SERVING_DSPINE),
                "{target:?}"
            );
            #[allow(unused_mut)] // pushed to only where NVIDIA is built
            let mut others = vec![Backend::Cpu];
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            others.push(Backend::Nvidia);
            for backend in others {
                assert_eq!(first(backend, &target), Some(SERVING_DEFAULT), "{target:?}");
            }
        }
        let stock = stock_target();
        // the Apple GPU measured DSpine on the stock file (A5): its twin is that file's first choice
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        assert_eq!(
            ids(drafter_candidates(
                Some(&stock),
                None,
                Some(serving_drafters(
                    Backend::AppleGpu,
                    std::slice::from_ref(&stock),
                    crate::backend::DrafterPlace::OneCard
                ))
            )),
            ["tencent-qwen3.8-27b-dspine-b16-stock", "mtp-qwen38-27b"]
        );
        // the Apple GPU measured the SpeakLeash DFlash drafters on the two Bielik files (B1); no other backend names them
        let bielik_11b = DraftTarget {
            lineage: tenta_serving::Lineage {
                base_models: vec!["speakleash/Bielik-11B-v3-Base-20250730".to_owned()],
                names: vec!["Bielik-11B-v3.0-Instruct".to_owned()],
            },
            ..draft_target(crate::backend::release_classes::BIELIK_11B, &[])
        };
        for (target, id) in [
            (
                bielik_7b_target(),
                "speakleash-bielik-minitron-7b-v3.0-dflash",
            ),
            (bielik_11b, "speakleash-bielik-11b-v3.0-dflash"),
        ] {
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            assert_eq!(
                ids(drafter_candidates(
                    Some(&target),
                    None,
                    Some(serving_drafters(
                        Backend::AppleGpu,
                        std::slice::from_ref(&target),
                        crate::backend::DrafterPlace::OneCard
                    ))
                ))
                .first()
                .copied(),
                Some(id),
                "{target:?}"
            );
            // the catalogue drafts for it: the backend's preference is what leaves it out elsewhere
            assert!(
                ids(drafter_candidates(Some(&target), Some(id), None)).contains(&id),
                "{target:?}"
            );
            assert!(
                !ids(drafter_candidates(
                    Some(&target),
                    None,
                    Some(serving_drafters(
                        Backend::Amd,
                        std::slice::from_ref(&target),
                        crate::backend::DrafterPlace::OneCard
                    ))
                ))
                .contains(&id),
                "{target:?}"
            );
        }
        assert_eq!(
            ids(drafter_candidates(
                Some(&stock),
                None,
                Some(serving_drafters(
                    Backend::Amd,
                    std::slice::from_ref(&stock),
                    crate::backend::DrafterPlace::OneCard
                ))
            )),
            ["incoai-qwen3.8-27b-dflash2-fp8-stock", "mtp-qwen38-27b"]
        );
        let dspine =
            tenta_serving::dflash::drafter_by_id(tenta_serving::dflash::CATALOGUE, SERVING_DSPINE)
                .expect("pinned");
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        assert_eq!(
            super::drafter_choice_reason(
                dspine,
                None,
                Some(serving_drafters(
                    Backend::AppleGpu,
                    &[mxfp4_target()],
                    crate::backend::DrafterPlace::OneCard
                ))
            ),
            "best-for-backend"
        );
        assert_eq!(
            super::drafter_choice_reason(dspine, Some(SERVING_DSPINE), None),
            "operator-named"
        );
        let dflash =
            tenta_serving::dflash::drafter_by_id(tenta_serving::dflash::CATALOGUE, SERVING_DEFAULT)
                .expect("pinned");
        assert_eq!(
            super::drafter_choice_reason(
                dflash,
                None,
                Some(serving_drafters(
                    Backend::Cpu,
                    &[mixed_target()],
                    crate::backend::DrafterPlace::OneCard
                ))
            ),
            "serving-default"
        );
    }

    /// **AMD's DSpine drafts only for a file whose head its DSpine drafter reads**, and AMD's default is DFlash 2 since
    /// 2026-12-09 (window a49-dsone; TF-P02-104,
    /// DSpine over a quantized head): every candidate's base logit is its own head row through the rerank program of
    /// the head's encoding, `Bf16Rerank` (the MXFP4 W4A4 export's resident BF16 head) or `Q6Rerank` (the frozen Qwen 3.8
    /// 27B Q4_K_M's `Q6_K` head, which before that program planned DSpine, had its attach refused and served with no
    /// drafter). Both classes now take DSpine first, DFlash 2 behind it in the preference, and neither is named passed
    /// over; an unknown file keeps the backend's list.
    ///
    /// **Mutation caught:** the mixed kind dropped from the rule (DFlash 2 first again and the pass-over printed),
    /// the rule turned off the MXFP4 kind (its DSpine lost), or DFlash 2 lost from the preference behind DSpine.
    #[test]
    fn amd_drafts_with_dspine_only_where_it_reads_the_head() {
        use crate::backend::{Backend, drafts_for_target, dspine_passed_over, serving_drafters};
        use tenta_serving::dflash::{
            DrafterKind, SERVING_DSPINE, SERVING_GEMMA4_12B_DFLASH, SERVING_GEMMA4_DFLASH,
            SERVING_MUSE_GLIMMER_DFLASH, SERVING_NEMOCHONK_MTP, SERVING_QWEN4_DFLASH,
        };
        for target in [mixed_target(), mxfp4_target()] {
            let targets = std::slice::from_ref(&target);
            for kind in [DrafterKind::DSpine, DrafterKind::DFlash] {
                assert!(
                    drafts_for_target(Backend::Amd, kind, target.class.kind),
                    "{target:?} {kind:?}"
                );
            }
            let ids = ids(drafter_candidates(
                Some(&target),
                None,
                Some(serving_drafters(
                    Backend::Amd,
                    targets,
                    crate::backend::DrafterPlace::OneCard,
                )),
            ));
            // DFlash 2 is AMD's default (2026-12-09); DSpine drafts where the operator names it
            assert_eq!(ids.first().copied(), Some(SERVING_DEFAULT), "{target:?}");
            assert_eq!(
                serving_drafters(Backend::Amd, targets, crate::backend::DrafterPlace::OneCard),
                &[
                    SERVING_GEMMA4_DFLASH,
                    SERVING_GEMMA4_12B_DFLASH,
                    SERVING_QWEN4_DFLASH,
                    SERVING_MUSE_GLIMMER_DFLASH,
                    SERVING_NEMOCHONK_MTP,
                    SERVING_DEFAULT,
                ],
                "{target:?}: {ids:?}"
            );
            assert_eq!(
                drafter_candidates(Some(&target), Some(SERVING_DSPINE), None)
                    .first()
                    .map(|entry| entry.id),
                Some(SERVING_DSPINE),
                "{target:?}"
            );
            assert!(dspine_passed_over(Backend::Amd, targets).is_none());
        }
        assert_eq!(
            serving_drafters(Backend::Amd, &[], crate::backend::DrafterPlace::OneCard),
            &[
                SERVING_GEMMA4_DFLASH,
                SERVING_GEMMA4_12B_DFLASH,
                SERVING_QWEN4_DFLASH,
                SERVING_MUSE_GLIMMER_DFLASH,
                SERVING_NEMOCHONK_MTP,
                SERVING_DEFAULT,
            ]
        );
        // a span by layers or a member hosts no Qwen4 drafter (TF-P02-140)
        assert_eq!(
            serving_drafters(Backend::Amd, &[], crate::backend::DrafterPlace::Elsewhere),
            &[
                SERVING_GEMMA4_DFLASH,
                SERVING_GEMMA4_12B_DFLASH,
                SERVING_DEFAULT
            ]
        );
        // a file DSpine does not name is not "passed over": it never was DSpine's
        assert!(dspine_passed_over(Backend::Amd, &[stock_target()]).is_none());
        assert!(dspine_passed_over(Backend::Cpu, &[mixed_target()]).is_none());
    }

    /// The other Qwen 3.8 27B classes keep the preferred entry under its own id.
    #[test]
    fn the_other_frozen_files_keep_the_serving_default() {
        let mixed = mixed_target();
        assert_eq!(
            ids(drafter_candidates(
                Some(&mixed),
                None,
                Some(&[SERVING_DEFAULT])
            ))[0],
            SERVING_DEFAULT
        );
    }

    /// **The composition's logits allocation holds the rows the backend's single-allocation bound allows, at most one a seat and at least one** (ADR-0067): the CPU's 4 MiB holds four rows
    /// of a 262,144-entry vocabulary and 32 of a 32,128-entry one, a bound that holds a vocabulary row not at all still gets one, and a backend with no known bound gets a row a seat.
    ///
    /// **Mutation caught:** the allocation cut at the seats again (a CPU server of sixteen Qwen seats asks 16 MB of a 4 MiB bound and is refused), or at zero rows.
    #[test]
    fn the_logits_allocation_is_cut_to_the_rows_one_allocation_holds() {
        use crate::backend::Backend;
        assert_eq!(super::logits_rows_in_flight(Backend::Cpu, 248_320, 16), 4);
        assert_eq!(super::logits_rows_in_flight(Backend::Cpu, 262_144, 32), 4);
        assert_eq!(super::logits_rows_in_flight(Backend::Cpu, 32_128, 64), 32);
        assert_eq!(super::logits_rows_in_flight(Backend::Cpu, 32_128, 8), 8);
        assert_eq!(super::logits_rows_in_flight(Backend::Cpu, 1 << 30, 8), 1);
        assert_eq!(super::logits_rows_in_flight(Backend::Amd, 248_320, 64), 64);
    }

    /// **The executor's logits allocation is one vocabulary row on every backend** (NVIDIA from the start; AMD, the Apple
    /// GPU and the CPU by their readings of 2026-11-16: 127,139,840 B at 128 seats of a 248,320-entry vocabulary became one
    /// row).
    ///
    /// **Mutation.** Price a row a seat again: the figure is 128 rows and this fails.
    #[test]
    fn the_logits_allocation_is_one_row_where_the_row_words_read_no_window() {
        assert_eq!(super::executor_output_bytes(248_320), 248_320 * 4);
    }

    /// **Gemma 4 31B is catalogued its DFlash drafter on one NVIDIA card and on an NVIDIA tensor group** (split over the
    /// ranks, `evidence/TF-P02-104/nvidia-gemma4-pair-drafter-split-sm86-20261210.md`), and none on a span by layers or a
    /// member, which attach none: such a start plans as `--drafter off` does. AMD's list keeps it either way.
    ///
    /// **Mutation caught:** NVIDIA's list naming the drafter on a span by layers, or the catalogue word answering a list's
    /// presence instead of an entry that drafts for the file.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn an_nvidia_group_is_catalogued_the_gemma4_drafter() {
        use crate::backend::{Backend, release_classes::GEMMA4_31B_Q40, serving_drafters};
        use tenta_serving::dflash::SERVING_GEMMA4_DFLASH;
        // the 31B's header: its vocabulary's digest and its base named by its card
        let gemma = DraftTarget {
            vocabulary: crate::backend::layout(
                "9067c3e15a9261c57a0eb753ed7829fccfe9bf36d00c77b59fabfc0ed3c569e2",
            ),
            lineage: tenta_serving::Lineage {
                base_models: vec!["google/gemma-4-31B-it".to_owned()],
                names: Vec::new(),
            },
            ..draft_target(GEMMA4_31B_Q40, &[])
        };
        let catalogued = |backend: Backend, hosted: crate::backend::DrafterPlace| {
            super::catalogued_drafter(
                &gemma,
                None,
                Some(serving_drafters(
                    backend,
                    std::slice::from_ref(&gemma),
                    hosted,
                )),
            )
        };
        assert_eq!(
            catalogued(Backend::Nvidia, crate::backend::DrafterPlace::OneCard),
            Some(SERVING_GEMMA4_DFLASH)
        );
        assert_eq!(
            catalogued(Backend::Nvidia, crate::backend::DrafterPlace::Elsewhere),
            None
        );
        assert_eq!(
            catalogued(Backend::Amd, crate::backend::DrafterPlace::Elsewhere),
            Some(SERVING_GEMMA4_DFLASH)
        );
        // a file no entry drafts for is catalogued none under any list
        let bielik = bielik_7b_target();
        assert_eq!(
            super::catalogued_drafter(
                &bielik,
                None,
                Some(serving_drafters(
                    Backend::Nvidia,
                    std::slice::from_ref(&bielik),
                    crate::backend::DrafterPlace::OneCard
                )),
            ),
            None
        );
    }
}

#[cfg(test)]
mod streaming_refusal_tests {
    use super::{note_no_streaming_window, with_the_streaming_refusal};
    use std::io;

    /// **A host-tier refusal quotes the backend's own reason for streaming no weights** (the review of 4b2c4eba2:
    /// the Apple hybrid engine refuses a streaming window by name and the host said a generic sentence); a model
    /// with no reason noted, and an error that is not a refusal, are left as they were.
    ///
    /// **Mutation.** Leave the refusal bare: the first assertion fails.
    #[test]
    fn a_host_tier_refusal_quotes_the_backends_streaming_refusal() {
        let hybrid = "streaming-refusal-test-hybrid";
        note_no_streaming_window(
            hybrid,
            Some("schedule class 2 runs on the hybrid Metal engine, which streams none".to_owned()),
        );
        let refused = with_the_streaming_refusal(
            hybrid,
            io::Error::new(io::ErrorKind::InvalidInput, "model does not fit."),
        );
        assert_eq!(
            refused.to_string(),
            "model does not fit. The backend streams no weights for it: \"schedule class 2 runs on the hybrid \
             Metal engine, which streams none\"."
        );
        let silent = "streaming-refusal-test-silent";
        note_no_streaming_window(silent, None);
        let bare = with_the_streaming_refusal(
            silent,
            io::Error::new(io::ErrorKind::InvalidInput, "model does not fit."),
        );
        assert_eq!(bare.to_string(), "model does not fit.");
        let other = with_the_streaming_refusal(hybrid, io::Error::other("a read failed"));
        assert_eq!(other.to_string(), "a read failed");
    }
}
