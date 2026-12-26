// =============================================================================
// File: groups.rs
// Description: The one table. Thirty-eight function groups, what gates each of them, and which
//              functions a declared capability makes mandatory.
// Example: FunctionGroup::Memory.presence()
// =============================================================================

use crate::plugin::error::{PluginRefusal, PluginResult, VariantSubject};
use std::fmt;

/// One group of functions in the plugin ABI.
///
/// Chapter 34's table, as a closed set. The order is the table's order and the discriminants are
/// part of the ABI: a group is identified across the boundary by its index, so inserting one in the
/// middle is a version bump rather than an edit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
#[non_exhaustive]
pub enum FunctionGroup {
    Core = 0,
    Memory = 1,
    QueuesEvents = 2,
    AttemptRecovery = 3,
    Executable = 4,
    State = 5,
    StateEncoding = 6,
    StateTiering = 7,
    PersistentState = 8,
    BatchMutation = 9,
    ManagedGraph = 10,
    DistributedInterop = 11,
    TelemetryHealth = 12,
    ModelArtifactLoad = 13,
    OpenedDeviceIdentity = 14,
    /// ADR-0034 Stage 2. Live seat, pool and prefix state of a model already loaded. Separate from
    /// [`FunctionGroup::ModelArtifactLoad`] because that group is about *loading an artifact* and
    /// this one is about *a live request's seat in a live workspace*: the draining classes differ,
    /// and ADR-0022 ratified the nine-function model group as a closed contract.
    ModelExecutionState = 15,
    /// ADR-0037. What the serving adapter needs from a backend that holds live model state and
    /// that no earlier word carries: the prefix-store byte budget, the placement ledger behind the
    /// operator's placement line, and the device time of a seat's last step. Descriptive or
    /// configuration only; it grants nothing.
    ServingSupport = 16,
    /// ADR-0038. One decode step — or a batch of them — answered into storage the caller already
    /// owns, complete on return. It exists because the road this replaces was six calls where one
    /// is needed: a copy in, a wait, an execute, a wait, a copy out and a wait, each of them host
    /// work serialized between two device operations and none of it able to overlap with the step
    /// it brackets. No event is minted and nothing is left to wait on.
    ModelStepRows = 17,
    /// ADR-0039. What a device is, for placement, answered before anything is loaded on it: the
    /// free and total bytes of each memory tier, what an allocation is charged in and aligned on,
    /// the headroom the driver keeps, what a block of a key and value pool costs in an encoding,
    /// and the working set an engine opens for a model shape. Descriptive only; it grants nothing,
    /// reserves nothing and decides nothing — the placement arithmetic that reads it is the host's
    /// and `tenta-placement`'s, never the backend's.
    PlacementCapabilities = 18,
    /// ADR-0040. Weights a model's card and host tiers cannot hold, streamed from a spill file on a
    /// disk the host names: what a streaming window costs in host memory for a model shape and what
    /// of a manifest's arena never streams, the ceilings and the directory the host sets on a load
    /// before its first write, and the bytes a loaded model streams, read beside its placement
    /// ledger. The host keeps the policy — which ceiling, which directory — and the backend
    /// reports the cost of its own buffers and what it placed; nothing here is a permission.
    WeightStreaming = 19,
    /// **A non-generating forward pass answered into rows the caller owns (ADR-0043).** One word,
    /// `encode`: the inputs run on a borrowed seat that holds no positions before or after, and
    /// each answer — the last position's final hidden state or the logits at named token ids — is
    /// written into its own destination, complete on return. Pooling, normalization and scoring
    /// stay with the host.
    ModelEncode = 20,
    /// **A loaded tensor graph run on caller-owned tensors (ADR-0045).** Two words:
    /// `begin_graph_load` begins a group-13 load of a specialised graph with typed, bounded ports,
    /// and `run_graph` runs one to `max_requests` independent requests on a slot of the graph's own
    /// workspace, every output written into storage the caller owns, complete on return.
    TensorGraph = 21,
    /// **Speculative decoding on live seats (ADR-0038 amendment of 2026-10-13).** `verify_rows`
    /// answers, batched over several seats, the logits rows of each seat's proposed tokens in one
    /// call — bit for bit the rows single steps would answer — and leaves each seat
    /// verify-pending; `commit_verified` keeps a prefix per seat and ends its verify. `attach_drafter` and `draft`, mandatory only under
    /// `speculative-draft`, let the backend propose the tokens from a drafter model it holds.
    SpeculativeVerify = 22,
    /// **One model split by layer range across several devices of one backend instance (ADR-0013
    /// amendment of 2026-10-14).** `span_model` declares the split on a load before its first
    /// chunk; `get_stage_ledger` answers one stage's placement ledger of the sealed model.
    DeviceSpan = 23,
    /// **The compute-precision plan of a model (ADR-0050, ABI 22).** `get_precision_capabilities`
    /// answers which numeric format a backend computes per plan role; `plan_working_set_bytes`
    /// prices a working set under a plan; `set_precision_plan` requests a plan on a load before its
    /// first chunk and answers what will run; `get_precision_plan` answers a sealed model's
    /// effective plan.
    ComputePrecision = 24,
    /// **One model as a tensor-parallel group of devices (ADR-0013 amendment of 2026-10-22, ABI
    /// 23).** `span_tensor` declares on a load before its first chunk that its devices run every
    /// layer as ranks of one group; `get_tensor_placement` answers, before any load, what each rank
    /// of a group holds; `get_tensor_links` answers the links a sealed group measured at load.
    TensorSpan = 25,
    /// **What a sealed model is composed as (ADR-0013 amendment of 2026-10-22 on the tensor
    /// composition, ABI 24).** `get_tensor_composition` answers a sealed model's group size,
    /// attention layout, sum rule, canonical depth, exchange algorithms and exchange precision, which
    /// the host records with its pinned versions.
    TensorComposition = 26,
    /// **One member of a tensor group composed across plugin instances (ADR-0049 slice S24-13,
    /// ABI 25).** `join_tensor_group` declares on a load before its first chunk, in place of
    /// `span_tensor`, that its listed devices run some ranks of a group whose other ranks run in
    /// other plugin instances, reached through the host's exchange link.
    TensorExchange = 27,
    /// **Prefix blocks shared between seats (ADR-0052, ABI 26).** `publish_prefix` freezes a seat's
    /// first whole blocks as a reference-counted prefix handle the host numbers, `attach_prefix`
    /// maps a handle's first blocks into an empty seat, and `drop_prefix` gives one reference back.
    CacheSharing = 28,
    /// **Recurrent-state snapshots for the prefix cache (ADR-0053, ABI 27).**
    /// `set_snapshot_budget` sets the host bytes a workspace's snapshot store may hold and
    /// `get_snapshot_store` reads what one snapshot page costs, how many the budget holds, how many
    /// live prefix handles hold now, and the grid a seat is snapshotted on.
    RecurrentSnapshots = 29,
    /// **A prefix handle's transfer image out of and into the backend (ABI 28).** `export_prefix`
    /// stages a published handle's whole image — its key/value bytes and, where the model has one,
    /// its recurrent snapshot — and reads it out in windows; `import_prefix` writes an image, in
    /// windows, into an empty seat, which then stands at the image's positions as after an attach.
    PrefixTransfer = 30,
    /// **Prompt chunks of several seats in one call (ABI 30, ADR-0058).** `prefill_rows` runs one
    /// prefill chunk on each seat it names — the chunks of several prompts, which a backend may
    /// pack into one dispatch — each chunk bit for bit what the ordinary prefill of that chunk on
    /// that seat computes, and writes the row of every chunk that decides a token into its own
    /// destination.
    BatchedPrefill = 31,
    /// **A speech encoder window and the cross-attention product it leaves in a seat (ABI 31,
    /// ADR-0060).** `encode_features` runs the encoder on one window of log-mel frames and keeps its
    /// cross keys and values on the card; `get_cross_region` reads what a seat of the model must
    /// hold for them; `drop_cross` releases them. The decoder is no new word: the seat's step and
    /// prompt words attend to the region.
    SpeechWindow = 32,
    /// **Greedy picks in place of logits rows (ABI 32, ADR-0063).** `step_greedy` is `step_rows`
    /// with a flag a step and `prefill_greedy` is `prefill_rows` with a flag a chunk: a flagged
    /// entry answers the 16-byte pick of the row the ordinary word would have answered (its largest
    /// value, the lowest index holding it and the count of elements above negative infinity) in
    /// place of the row; an unflagged entry answers its row as before.
    GreedyRows = 33,
    /// **A voice: phoneme ids in, audio samples out (ABI 35, ADR-0013 amendment of 2026-11-01).**
    /// `get_voice` says what the loaded voice is; `synthesize` writes one request's mono samples into
    /// caller-owned storage, bounded by the voice's duration clamp and complete on return. A voice
    /// owns no seat.
    SpeechSynthesis = 34,
    /// **Asynchronous steps (ABI 36, ADR-0064).** `enqueue_step_rows` and `enqueue_encode_features`
    /// accept a step word under a host-chosen ticket and return at once; `poll_step` says whether it
    /// finished; `collect_step` waits for it, writes its answer exactly as the synchronous word
    /// would have and retires the ticket. Per seat one word in flight at most.
    AsyncStep = 35,
    /// **A vision tower lent to a text model (ABI 38, ADR-0013 amendment of 2026-11-01 on tower
    /// attachment, ADR-0065).** `attach_tower` pairs a tower model with a text model slot for slot:
    /// text seat `s` reads, in place, the image rows `encode_features` left in tower seat `s`. A
    /// null tower model detaches. Shaped exactly like `attach_drafter`.
    TowerAttachment = 36,
    /// **One weights span shared by several loads of one graph file (ABI 39, ADR-0013 amendment of
    /// 2026-11-01 on shared graph weights).** `share_graph_weights` makes a graph load that has
    /// written nothing hold a reference on the span of a sealed graph model of the same device
    /// whose manifest span root hash is equal, so the weights of a file served at several sizes
    /// exist once.
    SharedGraphWeights = 37,
    /// **A seat is a handle taken from the workspace's pools (ABI 41, ADR-0013 amendment of
    /// 2026-11-03 on the seat lifecycle, ADR-0067 step 3).** `acquire_seat` takes a seat id and its
    /// per-sequence resources from the workspace, `retire_seat` gives them all back, and
    /// `get_seat_supply` says how many more seats the plugin can take now and what one costs.
    SeatLifecycle = 38,
    /// **Why the last load, open or execution on a device was refused (ABI 42, ADR-0013 amendment
    /// of 2026-11-04 on the refusal reason).** `get_refusal_reason` answers a closed code and a
    /// bounded UTF-8 detail text that the host prints and returns to the client; a status alone
    /// cannot say which rule refused.
    RefusalReason = 39,
    /// **Several voice requests in one call (ABI 43, ADR-0013 amendment of 2026-11-04 on the
    /// speech batch).** `synthesize_rows` runs up to [`crate::plugin::repr::SYNTHESIS_ROWS_MAX`]
    /// independent requests of one voice side by side, each row bit for bit what `synthesize`
    /// answers for it alone, each into its own destination with its own status.
    SpeechBatch = 40,
    /// **Chained greedy steps (ABI 44, ADR-0013 amendment of 2026-11-06).** `enqueue_step_greedy`
    /// and `collect_step_greedy`: a seat may hold two live greedy tickets, the second taking its
    /// input token from the pick of the first on the device, so the host's work for a step runs
    /// while the card executes the one before.
    ChainedGreedy = 41,
    /// **Sampled picks in place of logits rows (ABI 45, ADR-0013 amendment of 2026-11-10 on the
    /// sampled rows).** `step_sampled` and `verify_sampled`: `step_rows` and `verify_rows` with a
    /// kind an entry, each entry answering its row, its greedy pick or its sampled pick under its
    /// own sampling parameters ([`crate::plugin::repr::SampledPickRepr::of_row`]).
    SampledRows = 42,
    /// **Seat images (ABI 49, ADR-0013 amendment of 2026-11-14 on seat images).** `export_seat`,
    /// `import_seat` and `get_seat_image_limits`: a seat's context for a range of its positions,
    /// recurrent state included, moved out of the device and back in windows, so an idle context
    /// can be demoted to host memory or disk and restored bit for bit.
    SeatImage = 43,
    /// **Asynchronous prefix transfers (ABI 54, ADR-0013 amendment of 2026-11-17).** A group 30 or 43 image moved without the
    /// serve loop waiting: host regions registered once, a move enqueued over segments of them under a ticket, polled while
    /// the loop keeps stepping and collected when it is done.
    PrefixTransferAsync = 44,
    /// **The load's own disk directory (ABI 66, ADR-0013 amendment of 2026-11-22 on the disk directory).** One word,
    /// `set_disk_directory`: on a load before its first write, the directory the backend makes the load's own unnamed disk
    /// files in (today the key/value disk tier's, plan role `kv-disk-store`). Group 45 is reserved for `SegmentedPrefill`.
    DiskDirectory = 46,
    /// **Two graph calls in flight (ABI 67, ADR-0013 amendment of 2026-12-01 on graph calls in flight).** A group 21 call
    /// enqueued on its own set of seats under a ticket, polled, and collected after the next call was committed, so the
    /// device does not wait on the host between two calls.
    TensorGraphAsync = 47,
    /// **One seat's consecutive prompt chunks in one word (ABI 72, ADR-0013 amendment of 2026-12-04 on the prompt chunk
    /// run).** `prefill_chunk_run` carries a run of a seat's next pinned chunks, each bit for bit the `prefill_rows` call of
    /// that one chunk after the ones before it, so a backend may keep its prompt passes on the device behind one another.
    /// Group 45 stays reserved for the layer-cut prompt pass the owner approved on 2026-11-21.
    PromptChunkRun = 48,
    /// **Regions the backend lends the host (ABI 76, ADR-0013 amendment of 2026-12-08 on lent regions).** `lend_region`
    /// answers a group 44 region whose memory the backend allocated where the system's reclaim never takes it (AMD: KFD
    /// `GTT`, mapped into every card of the model), its id and the host address of its first byte; group 44's
    /// `unregister_region` gives it back. A backend that does not declare it is lent the host's own memory, as before.
    RegionLending = 49,
    /// **The host's side rows of a step (ABI 78, ADR-0013 amendment of 2026-12-08 on step side rows).** `stage_side_rows`
    /// hands the device, for every row of the next step word on the workspace, the bytes the host gathered for it (a
    /// routed-stream model's n-gram table rows, read from the model's file through the system's file cache). Declared
    /// only by a backend that serves schedule class 5; a model whose step reads no side rows refuses the word.
    StepSideRows = 50,
    /// **A seated speech model streamed a patch at a time (ABI 87, ADR-0013 amendment of 2026-12-17 on speech
    /// patches).** `get_speech_patches` says what the loaded model is, `encode_reference` writes a reference's latents,
    /// `prefill_speech` runs each named seat's positions (text ids and latent patches; a call of rows since ABI 88) and
    /// `step_speech_rows` makes each named
    /// seat's next patch of samples from the row's noise, with its stop flag. The first group whose predicate lies in the
    /// blob's second word.
    SpeechPatches = 51,
}

/// What makes a group present.
///
/// Not a boolean and not a closure: a value, so the table can be read by a test, printed into the
/// ABI contract artifact and compared with the capability declaration by one function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GroupPresence {
    /// The group is always present. Two groups are: without them there is no adapter.
    Always,
    /// The group is present exactly when the named capability predicate holds.
    WhenDeclared(CapabilityPredicate),
    /// The group is present exactly when *every* named predicate holds.
    ///
    /// Chapter 34 states two of its presence conditions as compound ones — memory is
    /// "`MemoryAndCopy` and the corresponding memory caps", queues/events is "`MemoryAndCopy` and
    /// the corresponding event/interop caps" — and both used to be encoded here as the single `MemoryAndCopy`
    /// predicate. That granted the whole queues, events and callback surface to a backend that had
    /// declared nothing about queues at all.
    WhenAllDeclared {
        predicates: &'static [CapabilityPredicate],
        /// The compound condition's name in a refusal and in the contract artifact. Written out
        /// because a `const fn` cannot format one.
        label: &'static str,
    },
}

impl GroupPresence {
    /// What makes this group present, as a name.
    ///
    /// A method rather than a match at each call site: `GroupPresence` is `#[non_exhaustive]`, so
    /// every reader outside this crate would otherwise need a wildcard arm — and a wildcard arm in
    /// a documentation generator is how an artifact quietly starts describing a condition it does
    /// not know.
    #[must_use]
    pub const fn describe(self) -> &'static str {
        match self {
            Self::Always => "always",
            Self::WhenDeclared(predicate) => predicate.name(),
            Self::WhenAllDeclared { label, .. } => label,
        }
    }

    /// Every predicate this presence condition names.
    ///
    /// The reader for code that derives a declaration from the table rather than checking one:
    /// `if let GroupPresence::WhenDeclared(..)` sees only the simple rows and silently skips the
    /// compound ones, which is how a backend ends up offering a group nothing admits.
    #[must_use]
    pub fn predicates(self) -> Vec<CapabilityPredicate> {
        match self {
            Self::Always => Vec::new(),
            Self::WhenDeclared(predicate) => vec![predicate],
            Self::WhenAllDeclared { predicates, .. } => predicates.to_vec(),
        }
    }

    /// Whether a declaration makes this group present.
    #[must_use]
    pub fn holds_for(self, held: impl Fn(CapabilityPredicate) -> bool) -> bool {
        match self {
            Self::Always => true,
            Self::WhenDeclared(predicate) => held(predicate),
            Self::WhenAllDeclared { predicates, .. } => predicates.iter().copied().all(&held),
        }
    }
}

/// Declares the presence predicates once: the enum, its ABI flag bits and its names together.
///
/// Three things had to agree and nothing bound them: the [`CapabilityPredicate`] variants, the list
/// in `registry` whose index *was* the bit in [`crate::plugin::api::CapabilityBlobRepr`], and the
/// derivation that reads a predicate off a declaration. A variant added to the enum and forgotten
/// in the list was *accepted and ignored* — `PredicateSet::with` found no bit and set none, so the
/// declaration became a no-op and the group it gates was refused as "a group nothing admits",
/// naming the wrong cause.
///
/// Here the enum, the bit and the name are one invocation, so they cannot be edited apart, and the
/// bit is written rather than inferred from list order because it is part of the wire format. The
/// third place is bound separately: [`crate::plugin::registry::predicates_of`] dispatches through
/// an exhaustive `match`, so a variant added here fails to compile there.
macro_rules! capability_predicates {
    ($($(#[$meta:meta])* $variant:ident = $bit:literal => $name:literal),+ $(,)?) => {
        /// A predicate over a declaration, named rather than written as a closure so the table
        /// stays a value. Each variant is one sentence of chapter 34's presence column.
        ///
        /// The discriminant is the flag bit in [`crate::plugin::api::CapabilityBlobRepr`], which is
        /// why it is written out: it crosses the boundary and renumbering it is an ABI change.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(u32)]
        #[non_exhaustive]
        pub enum CapabilityPredicate {
            $($(#[$meta])* $variant = $bit,)+
        }

        impl CapabilityPredicate {
            /// Every predicate, in flag-bit order. Generated from the same list as the enum.
            pub const ALL: [Self; [$($bit),+].len()] = [$(Self::$variant,)+];

            /// The name this predicate has in a refusal and in the contract artifact.
            #[must_use]
            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $name,)+
                }
            }

            /// The flag bit this predicate is, in a `CapabilityBlobRepr`.
            ///
            /// Total by construction, and that is the point: the lookup this replaced was a linear
            /// search that answered `None` for a predicate the list had lost, and its caller
            /// dropped the predicate rather than refusing.
            #[must_use]
            pub const fn bit(self) -> u32 {
                self as u32
            }

            /// The predicate's flag as a mask over the 128 bits of both blob words (ABI 87).
            #[must_use]
            pub const fn mask(self) -> u128 {
                1_u128 << self.bit()
            }
        }
    };
}

capability_predicates! {
    /// `MemoryAndCopy` is a confirmed compliance scope.
    MemoryAndCopy = 0 => "memory-and-copy",
    /// Some `CoreInference` profile is confirmed.
    AnyCoreInference = 1 => "core-inference(any profile)",
    /// The adapter declares an attempt-recovery query level above `None`.
    DurableAttemptQuery = 2 => "durable-attempt-query",
    /// The adapter binds state at all.
    StateBinding = 3 => "state-binding",
    /// The adapter declares at least one encoding profile pattern.
    StateEncoding = 4 => "state-encoding",
    /// The adapter declares at least one tier.
    StateTiering = 5 => "state-tiering",
    /// The adapter declares a persistent tier.
    PersistentTier = 6 => "persistent-tier",
    /// The adapter declares at least one batch-mutation safe point.
    BatchMutation = 7 => "batch-mutation",
    /// The adapter is a managed graph accelerator.
    ManagedGraphAdapter = 8 => "managed-graph-adapter",
    /// `Distributed` is confirmed, or the adapter declares an interop capability.
    DistributedOrInterop = 9 => "distributed-or-interop",
    /// The adapter declares memory of its own to allocate out of: chapter 34's "corresponding memory
    /// caps" beside `MemoryAndCopy`.
    MemoryCapabilities = 10 => "memory-caps",
    /// The adapter declares an attempt-recovery *dedupe* level above `None`. Narrower than
    /// [`CapabilityPredicate::DurableAttemptQuery`], and what makes `dispatch_deduplicated`
    /// mandatory.
    DurableAttemptDedupe = 11 => "durable-attempt-dedupe",
    ModelArtifactLoad = 12 => "model-artifact-load",
    /// The adapter exposes the descriptive identity of the retained opened context of a device.
    OpenedDeviceIdentity = 13 => "opened-device-identity",
    /// The adapter owns a live seat, pool and prefix state for a model it has loaded.
    ModelExecutionState = 14 => "model-execution-state",
    /// The adapter answers the serving-support words for the models and seats it holds (ADR-0037).
    ServingSupport = 15 => "serving-support",
    /// The adapter answers a decode step into rows the caller owns (ADR-0038).
    ModelStepRows = 16 => "model-step-rows",
    /// The adapter answers the placement figures of a device it has opened (ADR-0039).
    PlacementCapabilities = 17 => "placement-capabilities",
    /// The adapter streams weights its card and host tiers cannot hold from a spill file on a disk
    /// the host names (ADR-0040).
    WeightStreaming = 18 => "weight-streaming",
    /// The adapter answers a non-generating forward into rows the caller owns (ADR-0043).
    ModelEncode = 19 => "model-encode",
    /// The adapter loads tensor graphs and runs them on caller-owned tensors (ADR-0045).
    TensorGraph = 20 => "tensor-graph",
    /// The adapter's encode word answers the average over every position of the final hidden state
    /// (`ENCODE_OUTPUT_MEAN_HIDDEN`, ABI 19, ADR-0043 amendment of 2026-10-06). Declared only beside
    /// `model-encode`; it gates no group, only that output code.
    ModelEncodeMean = 21 => "model-encode-mean",
    /// The adapter verifies several proposed tokens on a seat in one call and commits a prefix of
    /// them (ABI 20, ADR-0038 amendment of 2026-10-13).
    SpeculativeVerify = 22 => "speculative-verify",
    /// The adapter also drafts the proposals from a drafter model it holds (ABI 20). Declared only
    /// beside `speculative-verify`; it gates no group, only `attach_drafter` and `draft`.
    SpeculativeDraft = 23 => "speculative-draft",
    /// The adapter splits one model by layer range across several devices it has opened (ABI 21,
    /// ADR-0013 amendment of 2026-10-14).
    DeviceSpan = 24 => "device-span",
    /// The adapter computes a model under a compute-precision plan the host requests (ABI 22,
    /// ADR-0050).
    ComputePrecision = 25 => "compute-precision",
    /// The adapter runs one model as a tensor-parallel group of devices it has opened, every rank
    /// over every layer (ABI 23, ADR-0013 amendment of 2026-10-22).
    TensorSpan = 26 => "tensor-span",
    /// The adapter answers what a sealed model is composed as — group size, layout, sums, depth,
    /// exchange — for the host to record with its versions (ABI 24, ADR-0013 amendment of
    /// 2026-10-22 on the tensor composition).
    TensorComposition = 27 => "tensor-composition",
    /// The adapter runs some ranks of a tensor group whose other ranks run in other plugin
    /// instances, exchanging partials through the host's exchange link (ABI 25, ADR-0049 slice
    /// S24-13).
    TensorExchange = 28 => "tensor-exchange",
    /// The adapter shares a seat's prompt-written prefix blocks with other seats through
    /// reference-counted prefix handles (ABI 26, ADR-0052).
    CacheSharing = 29 => "cache-sharing",
    /// The adapter keeps a copy of a seat's recurrent state and convolution window with each
    /// prefix handle it publishes from a seat that cannot rewind, so a seat attached to the handle
    /// stands at the handle's positions with its state folded there (ABI 27, ADR-0053).
    RecurrentSnapshots = 30 => "recurrent-snapshots",
    /// The adapter exports a published prefix handle's transfer image to the host and imports one
    /// into an empty seat, in bounded windows, so a cached prefix can live in host memory or on
    /// disk and come back (ABI 28). Bit 31 was the last bit of the `u32` predicate mask; ABI 30
    /// widened the mask to `u64`.
    PrefixTransfer = 31 => "prefix-transfer",
    /// The adapter runs prompt chunks of several seats in one call, each bit for bit what the
    /// ordinary prefill of that chunk computes (ABI 30, ADR-0058). The first predicate past the
    /// old `u32` mask.
    BatchedPrefill = 32 => "batched-prefill",
    /// The adapter encodes speech feature windows into a seat's cross region and decodes against it
    /// (ABI 31, ADR-0060).
    SpeechWindow = 33 => "speech-window",
    /// The adapter answers a flagged step's or deciding chunk's greedy pick in place of its logits
    /// row, the pick being the scan of the row the ordinary word answers (ABI 32, ADR-0063).
    GreedyRows = 34 => "greedy-rows",
    /// The adapter also answers a verify pass's flagged runs as greedy picks in place of their
    /// rows (ABI 33): `verify_greedy`, the group 33 word mandatory only under this predicate. It
    /// is declared only beside `greedy-rows` and `speculative-verify`.
    GreedyVerify = 35 => "greedy-verify",
    /// The adapter synthesises speech from phoneme ids with a loaded voice (ABI 35): `get_voice`
    /// and `synthesize`, both mandatory under it. Declared beside `model-artifact-load`, never
    /// beside a seat: a voice owns none.
    SpeechSynthesis = 36 => "speech-synthesis",
    /// The adapter accepts a batched step or a speech window under a ticket and answers it later
    /// (ABI 36, ADR-0064): `enqueue_step_rows`, `enqueue_encode_features`, `poll_step` and
    /// `collect_step`, all four mandatory under it. Declared beside the model execution state.
    AsyncStep = 37 => "async-step",
    /// The adapter pairs a vision tower model with a text model, slot for slot, so the text model's
    /// prefill reads image rows in place from the tower's seats (ABI 38, ADR-0065):
    /// `attach_tower`, mandatory under it. Declared beside the model execution state and
    /// `speech-window` (the tower's rows are a speech-window region).
    TowerAttachment = 38 => "tower-attachment",
    /// Several loads of one graph file hold one weights span (ABI 39): `share_graph_weights`,
    /// mandatory under it. Declared beside `tensor-graph`.
    SharedGraphWeights = 39 => "shared-graph-weights",
    /// The workspace hands out seats on demand instead of provisioning every id at load (ABI 41,
    /// ADR-0067): `acquire_seat`, `retire_seat` and `get_seat_supply`, all three mandatory under
    /// it. Declared beside the model execution state. A plugin that declares it absent keeps the
    /// fixed model: every seat is provisioned at load.
    SeatLifecycle = 40 => "seat-lifecycle",
    /// The backend says why it refused (ABI 42): `get_refusal_reason`, mandatory under it. A
    /// plugin that declares it absent refuses with the bare status, as before.
    RefusalReason = 41 => "refusal-reason",
    /// Several voice requests in one call (ABI 43): `synthesize_rows`, mandatory under it and
    /// declared only beside `speech-synthesis`. A plugin that declares it absent keeps the single
    /// word and the host uses that.
    SpeechBatch = 42 => "speech-batch",
    /// Chained greedy steps (ABI 44): `enqueue_step_greedy` and `collect_step_greedy`, mandatory
    /// under it and declared only beside `async-step` and `greedy-rows`. A plugin that declares
    /// it absent is stepped by the unchained road.
    ChainedGreedy = 43 => "chained-greedy",
    /// Sampled picks in place of logits rows (ABI 45): `step_sampled` and `verify_sampled`, both
    /// mandatory under it and declared only beside `greedy-rows` and `greedy-verify`. A plugin
    /// that declares it absent answers rows and greedy picks only, and the host samples a row.
    SampledRows = 44 => "sampled-rows",
    /// Speculative rejection sampling (ABI 46): `verify_speculative` and `draft_sampled` in group
    /// 42, both mandatory under it and declared only beside `sampled-rows`, `speculative-verify`
    /// and `speculative-draft`. A plugin that declares it absent verifies a sampled draft by the
    /// equality of its tokens with the target's draws.
    SpeculativeSampling = 45 => "speculative-sampling",
    /// Weights placed by unit (ABI 47, ADR-0068): `plan_unit_tiers`, `set_unit_homes` and
    /// `get_unit_tiers` in group 19, all mandatory under it and declared only beside
    /// `weight-streaming`. A plugin that declares it absent places weights by layer only (ADR-0040)
    /// and serves no profile whose experts move.
    UnitTiers = 46 => "unit-tiers",
    /// Seat images (ABI 49): `export_seat`, `import_seat` and `get_seat_image_limits`, all
    /// mandatory under it and declared only beside `seat-lifecycle` and `prefix-transfer`. A plugin
    /// that declares it absent keeps a seat's context on the device or drops it.
    SeatImage = 47 => "seat-image",
    /// The one-budget pool (ABI 50): the pool kind `POOL_ONE_BUDGET`, one byte budget for KV blocks, recurrent states,
    /// verify records, rings and snapshot records, with a working set that has no slope in the seats. No word, declared
    /// only beside `seat-lifecycle`. A plugin that declares it absent is handed the pool kinds it knew, and the host
    /// derives its seat count as before.
    OneBudgetPool = 48 => "one-budget-pool",
    /// A seat's pin (ABI 53): `pin_seat` in group 38, mandatory under it and declared only beside `seat-lifecycle`. A
    /// pinned seat's blocks move (a spill to a host store, a park) only when nothing unpinned can; advisory, no effect on
    /// any bit. A plugin that declares it absent moves seats by its own order and the host makes no call.
    SeatPin = 49 => "seat-pin",
    /// Asynchronous prefix transfers (ABI 54): group 44's words, mandatory under it and declared only beside
    /// `prefix-transfer`; the seat words need `seat-image` too. A worker-hosted plugin declares it absent.
    PrefixTransferAsync = 50 => "prefix-transfer-async",
    /// A seat's blocks spilled on the host's word (ABI 56): `spill_seat` in group 38, mandatory under it and declared only
    /// beside `seat-lifecycle` and `one-budget-pool`. The seat's oldest unshared blocks move into its model's host store
    /// and the freed card room goes back to the card's ledger, for another account's shortfall.
    SeatSpill = 51 => "seat-spill",
    /// A span's working set priced stage by stage (ABI 56): `plan_stage_working_set` in group 23, mandatory under it and
    /// declared only beside `device-span` and `compute-precision`.
    StageWorkingSet = 52 => "stage-working-set",
    /// A cached prefix's blocks spilled on the host's word (ABI 59): `spill_prefix` in group 28, mandatory under it and
    /// declared only beside `cache-sharing` and `one-budget-pool` (the store it fills is the plan role `kv-host-store`).
    /// The handle's blocks no seat maps move into its model's host store, asynchronously, so the room road gives the card
    /// back what a cached prefix holds without exporting it.
    PrefixSpill = 53 => "prefix-spill",
    /// The load's own disk directory (ABI 66): `set_disk_directory` in group 46, mandatory under it and declared only
    /// beside `model-artifact-load`. A plugin that declares it absent makes no disk file of its own beside the weights'
    /// spill file and keeps no key/value disk tier (plan role `kv-disk-store`).
    DiskDirectory = 54 => "disk-directory",
    /// Two graph calls in flight (ABI 67): `enqueue_graph`, `poll_graph` and `collect_graph` in group 47, mandatory under it
    /// and declared only beside `model-artifact-load` and `tensor-graph`. A plugin that declares it absent runs every graph
    /// call to its end (`run_graph`).
    TensorGraphAsync = 55 => "tensor-graph-async",
    /// The adapter's encode word answers the first position's final hidden state (`ENCODE_OUTPUT_FIRST_HIDDEN`, ABI 68,
    /// ADR-0013 amendment of 2026-12-01). Declared only beside `model-encode`; it gates no group, only that output code.
    ModelEncodeFirst = 56 => "model-encode-first",
    /// Chained sampled picks (ABI 70, ADR-0013 amendment of 2026-12-04): `enqueue_step_picks` and `collect_step_picks` in
    /// group 41, both mandatory under it and declared only beside `chained-greedy` and `sampled-rows`. A chained step
    /// answers its greedy or its sampled pick, each bit for bit `step_sampled`'s. A plugin that declares it absent chains
    /// greedy steps only and a sampled step takes the unchained road; a worker-hosted plugin declares it absent.
    ChainedSampled = 57 => "chained-sampled",
    /// The model's final logit soft-cap in the device's picks (ABI 71, ADR-0013 amendment of 2026-12-04 on the sampled
    /// soft-cap): a sampled or speculative pick whose `SamplingParamsRepr::soft_cap` is above zero reads its row through
    /// `tenta_numerics::tenta_soft_cap`, bit for bit `SampledPickRepr::of_row`'s. Declared only beside `sampled-rows`;
    /// it gates no group. A plugin that declares it absent refuses a capped record, and the host hands it no such record:
    /// it takes the row and draws on the host.
    SampledSoftCap = 58 => "sampled-soft-cap",
    /// One seat's consecutive prompt chunks in one word (ABI 72, ADR-0013 amendment of 2026-12-04 on the prompt chunk
    /// run): `prefill_chunk_run` in group 48, mandatory under it and declared only beside `batched-prefill`. A plugin
    /// that declares it absent is handed one chunk a `prefill_rows` word; a worker-hosted plugin declares it absent.
    PromptChunkRun = 59 => "prompt-chunk-run",
    /// A prefix handle attaches only at its own end (ABI 73, ADR-0013 amendment of 2026-12-05 on handles at their own
    /// end): the seat it is published from holds a windowed lane as a ring, so a handle keeps of that lane only the
    /// blocks its own end reads, and a seat attached at fewer positions would read blocks the handle never held.
    /// Declared only beside `cache-sharing`; it gates no group. A plugin that declares it publishes and attaches such a
    /// handle only at its end, and the host takes the rule of a tree of snapshots (publication when the chunk ending there
    /// lands, a lookup at a handle's end) for every model of that device whose layers name a window. A worker-hosted
    /// plugin carries it in its capability word as any other bit.
    PrefixAtOwnEnd = 60 => "prefix-at-own-end",
    /// Regions the backend lends the host (ABI 76, ADR-0013 amendment of 2026-12-08 on lent regions): `lend_region` in
    /// group 49, mandatory under it and declared only beside `prefix-transfer-async`. A plugin that declares it absent
    /// is handed regions of the host's own memory through `register_region`; a worker-hosted plugin declares it absent.
    RegionLending = 61 => "region-lending",
    /// The host's side rows of a step (ABI 78, ADR-0013 amendment of 2026-12-08 on step side rows): `stage_side_rows` in
    /// group 50, mandatory under it and declared only beside `model-step-rows`, by a backend that serves schedule class 5
    /// (profile kind 14). The host stages a payload before every row-carrying step word of a model whose step reads side
    /// rows, and only there; the worker bridge carries the word.
    StepSideRows = 62 => "step-side-rows",
    /// A side-reading model's chained step enqueued before its token is known (ABI 79, ADR-0013 amendment of 2026-12-10
    /// on side rows behind a step in flight): `stage_side_rows_behind` in group 50, mandatory under it and declared only
    /// beside `step-side-rows` and `chained-greedy`. A chained call of a model whose steps read side rows may read its
    /// tokens from the previous picks (`PREVIOUS_PICK`); its pass waits on the device before the first layer that reads
    /// side rows until the host stages them behind it. A worker-hosted plugin declares it absent.
    SideRowsBehind = 63 => "side-rows-behind",
    /// A seated speech model streamed a patch at a time (ABI 87, ADR-0013 amendment of 2026-12-17 on speech patches):
    /// group 51's four words, mandatory under it and declared only beside `model-artifact-load`,
    /// `model-execution-state` and `seat-lifecycle`. The first predicate of `CapabilityBlobRepr::predicates_high` (its
    /// bit 0); the worker bridge carries the group.
    SpeechPatches = 64 => "speech-patches",
}

impl fmt::Display for CapabilityPredicate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// One row of the group table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupEntry {
    group: FunctionGroup,
    name: &'static str,
    scope: &'static str,
    presence: GroupPresence,
    functions: &'static [GroupFunction],
}

impl GroupEntry {
    #[must_use]
    pub const fn group(&self) -> FunctionGroup {
        self.group
    }

    /// The name this group has wherever it crosses a boundary.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// What the group covers, in one line, for the contract artifact.
    #[must_use]
    pub const fn scope(&self) -> &'static str {
        self.scope
    }

    #[must_use]
    pub const fn presence(&self) -> GroupPresence {
        self.presence
    }

    /// Every function of this group. A function is *mandatory* when the group is present unless it
    /// is listed as optional in [`GroupFunction::is_optional`].
    #[must_use]
    pub const fn functions(&self) -> &'static [GroupFunction] {
        self.functions
    }
}

/// What a call is, for the purpose of a backend that is no longer taking work.
///
/// Chapter 34's draining sentence has two halves, and they pull in opposite directions: a draining
/// backend stops taking work, *and* waits for what it is holding to finish. A single "is the phase
/// `Active`" boolean can only serve the first half — under it a request that had already executed
/// could not release the state it held, and the drain would never end. So the gate is a
/// three-valued property of the function being called, declared once in
/// [`GroupFunction::draining_admission`] and read by both hosting modes.
///
/// It is a value rather than a predicate for the same reason the rest of this file is: a test can
/// read it, the contract artifact can print it, and it cannot be two things in two places.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum DrainingAdmission {
    /// Starts something the backend must then hold: a handle, a lease, a queued operation, a
    /// transfer. Admitted only while `Active` — this is "stops accepting work".
    NewWork,
    /// How something already outstanding finishes or is given back. Admitted while `Active` and
    /// while `Draining` — this is "waits for leases to finish", and it is unserveable if the
    /// call that ends the lease is refused.
    Drain,
    /// Takes nothing, starts nothing, holds nothing: a read of a declaration, a status or a proof.
    /// Admitted in every phase, because a backend that cannot be observed while it is going down is
    /// one nobody can tell has gone down.
    Observation,
}

impl DrainingAdmission {
    /// The name this admission has in a test and in the contract artifact.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::NewWork => "new-work",
            Self::Drain => "drain",
            Self::Observation => "observation",
        }
    }
}

impl fmt::Display for DrainingAdmission {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Every function this ABI names, grouped.
///
/// The list is deliberately not exhaustive of a real backend's surface — chapter 34 calls its own
/// table an illustrative fragment. What it is exhaustive of is the set this build validates,
/// bridges and conformance-tests, and a function that is not here cannot be required by a
/// capability, which is why adding one is a change to this list and to nothing else.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
#[non_exhaustive]
pub enum GroupFunction {
    // Core
    Create = 0,
    Destroy = 1,
    Probe = 2,
    FreeDeviceList = 3,
    GetDescriptor = 4,
    GetCapabilities = 5,
    OpenDevice = 6,
    CloseDevice = 7,
    SetLifecyclePhase = 8,
    // Memory
    Alloc = 20,
    Free = 21,
    Copy = 22,
    Residency = 23,
    ImportExternalMemory = 24,
    CopyFromHost = 25,
    CopyToHost = 26,
    // Queues / events
    CreateQueue = 40,
    DestroyQueue = 41,
    Submit = 42,
    QueryEvent = 43,
    WaitEvent = 44,
    CancelEvent = 45,
    RegisterCallback = 46,
    UnregisterCallback = 47,
    // Attempt recovery
    GetBackendIncarnation = 60,
    GetRecoveryDomain = 61,
    GetRecoverableIncarnations = 62,
    FreeRecoverableIncarnations = 63,
    GetRecoveryPosition = 64,
    GetOperationCapability = 65,
    QueryAttemptStatus = 66,
    DispatchDeduplicated = 67,
    FreeAttemptResult = 68,
    // Executable
    CompileRegion = 80,
    LoadRegion = 81,
    UnloadRegion = 82,
    GetBindingSchema = 83,
    Bind = 84,
    PrepareRebind = 85,
    PublishRebind = 86,
    AbortRebind = 87,
    Execute = 88,
    InvalidateExecutable = 89,
    // State
    MaterializeState = 100,
    BindState = 101,
    ForkState = 102,
    AppendState = 103,
    CheckpointState = 104,
    ExportState = 105,
    ImportState = 106,
    ReleaseState = 107,
    MaintenanceCommit = 108,
    // State encoding
    EnumerateProfilePatterns = 120,
    QueryKernelAccess = 121,
    EnumerateTranscodeGraph = 122,
    ValidateInstance = 123,
    Transcode = 124,
    QueryLineage = 125,
    // State tiering
    EnumerateTiers = 140,
    ReserveBlocks = 141,
    PrefetchBlocks = 142,
    WritebackBlocks = 143,
    EvictBlocks = 144,
    QueryResidency = 145,
    RepairReplica = 146,
    // Persistent state
    OpenStore = 160,
    CloseStore = 161,
    CommitManifest = 162,
    ReadBlock = 163,
    WriteBlock = 164,
    DurabilityProof = 165,
    CryptoErase = 166,
    // Batch mutation
    PrepareBatchChange = 180,
    CommitBatchChange = 181,
    QuerySafePoints = 182,
    // Managed graph
    CompileManagedGraph = 200,
    DestroyManagedGraph = 201,
    ExecuteManagedGraph = 202,
    ManagedPlacementReport = 203,
    // Distributed / interop
    EnablePeerAccess = 220,
    RegisterMemory = 221,
    Transfer = 222,
    Collective = 223,
    ImportFence = 224,
    // Telemetry / health
    DeviceMetrics = 240,
    Utilization = 241,
    Health = 242,
    SubscribeEvents = 243,
    WrongAnswerProbes = 244,
    // Model artifact load
    GetModelLoadCapability = 260,
    BeginModelLoad = 261,
    WriteModelChunk = 262,
    SealModel = 263,
    AbortModelLoad = 264,
    ReleaseModel = 265,
    AttachWorkspace = 266,
    GetWorkspaceCapacity = 267,
    ReleaseWorkspace = 268,
    InstallSourceParent = 269,
    // Opened device identity
    GetOpenedDeviceIdentity = 280,
    // Model execution state
    BindModel = 300,
    ReserveSeat = 301,
    TruncateSeat = 302,
    GetSeatCapacity = 303,
    ParkPrefix = 304,
    UnparkPrefix = 305,
    DropParkedPrefix = 306,
    ReadParkedPrefix = 307,
    AdmitParkedPrefix = 308,
    RestorePrefixBytes = 309,
    GraftPrefixBytes = 310,
    DecodeBatched = 311,
    ReleaseSeat = 312,
    // Serving support (ADR-0037)
    SetPrefixStoreBudget = 320,
    GetPlacementLedger = 321,
    LastStepOccupancy = 322,
    // One step into caller-owned rows (ADR-0038)
    StepRows = 330,
    // Placement capabilities (ADR-0039)
    GetPlacementCapabilities = 340,
    GetKvBlockBytes = 341,
    WorkingSetBytes = 342,
    /// ABI 19 (ADR-0039 amendment of 2026-10-06): the key and value cache pairs a backend computes.
    GetCacheEncodings = 343,
    // Weight streaming (ADR-0040): the group's own decade, as every group since 15 has one.
    StreamingWindowBytes = 350,
    SetWeightTiers = 351,
    GetWeightsOnDisk = 352,
    // ABI 47 appends the unit-tier words to the decade (ADR-0068).
    PlanUnitTiers = 353,
    SetUnitHomes = 354,
    GetUnitTiers = 355,
    // A non-generating forward into caller-owned rows (ADR-0043): the group's own decade.
    Encode = 360,
    // A loaded tensor graph on caller-owned tensors (ADR-0045): the group's own decade.
    BeginGraphLoad = 370,
    RunGraph = 371,
    // Speculative verification on a live seat (ABI 20): the group's own decade.
    VerifyRows = 380,
    CommitVerified = 381,
    AttachDrafter = 382,
    Draft = 383,
    // ABI 84 appends a model's verify-call rows.
    VerifyCallRows = 384,
    // ABI 86 appends the word that lets a seat's drafting go.
    LetGoDrafting = 385,
    // ABI 92 appends the word that takes a drafting seat's verify records and gives them again.
    HoldDrafting = 386,
    // One model across several devices (ABI 21): the group's own decade.
    SpanModel = 390,
    GetStageLedger = 391,
    PlanStageWorkingSet = 392,
    // The compute-precision plan (ABI 22): the group's own decade.
    GetPrecisionCapabilities = 400,
    PlanWorkingSetBytes = 401,
    SetPrecisionPlan = 402,
    GetPrecisionPlan = 403,
    // One model as a tensor-parallel group (ABI 23): the group's own decade.
    SpanTensor = 410,
    GetTensorPlacement = 411,
    GetTensorLinks = 412,
    // What a sealed model is composed as (ABI 24): the group's own decade.
    GetTensorComposition = 420,
    // A member of a tensor group composed across plugin instances (ABI 25): the group's own decade.
    JoinTensorGroup = 430,
    // Prefix blocks shared between seats (ABI 26): the group's own decade.
    PublishPrefix = 440,
    AttachPrefix = 441,
    DropPrefix = 442,
    GetPrefixHolding = 443,
    SpillPrefix = 444,
    // Recurrent-state snapshots for the prefix cache (ABI 27): the group's own decade.
    SetSnapshotBudget = 450,
    GetSnapshotStore = 451,
    // A prefix handle's transfer image out and in (ABI 28): the group's own decade.
    ExportPrefix = 460,
    ImportPrefix = 461,
    // Prompt chunks of several seats in one call (ABI 30): the group's own decade.
    PrefillRows = 470,
    // A speech window's encoder product in a seat (ABI 31): the group's own decade.
    EncodeFeatures = 480,
    GetCrossRegion = 481,
    DropCross = 482,
    // Greedy picks in place of logits rows (ABI 32): the group's own decade.
    StepGreedy = 490,
    PrefillGreedy = 491,
    // ABI 33: `verify_rows` with a flag a run, in the same decade.
    VerifyGreedy = 492,
    // The speech-synthesis group's own decade (ABI 35).
    GetVoice = 500,
    Synthesize = 501,
    // The asynchronous-step group's own decade (ABI 36, ADR-0064).
    EnqueueStepRows = 510,
    EnqueueEncodeFeatures = 511,
    PollStep = 512,
    CollectStep = 513,
    // The tower-attachment group's own decade (ABI 38).
    AttachTower = 520,
    // The shared-graph-weights group's own decade (ABI 39).
    ShareGraphWeights = 530,
    // The seat-lifecycle group's own decade (ABI 41, ADR-0067). `retire_seat` is not group 15's
    // `release_seat`: that one ends a request on a seat, this one gives the seat itself back.
    AcquireSeat = 540,
    RetireSeat = 541,
    GetSeatSupply = 542,
    PinSeat = 543,
    SpillSeat = 544,
    // The refusal-reason group's own decade (ABI 42).
    GetRefusalReason = 550,
    // The speech-batch group's own decade (ABI 43).
    SynthesizeRows = 560,
    // The chained-greedy group's decade (ABI 44).
    EnqueueStepGreedy = 570,
    CollectStepGreedy = 571,
    // ABI 70 appends chained sampled picks to the decade.
    EnqueueStepPicks = 572,
    CollectStepPicks = 573,
    // The sampled-rows group's decade (ABI 45).
    StepSampled = 580,
    VerifySampled = 581,
    // ABI 46 appends speculative rejection sampling to the decade.
    VerifySpeculative = 582,
    DraftSampled = 583,
    // The seat-image group's decade (ABI 49).
    ExportSeat = 590,
    ImportSeat = 591,
    GetSeatImageLimits = 592,
    // The asynchronous prefix-transfer group's decade (ABI 54).
    RegisterRegion = 600,
    UnregisterRegion = 601,
    EnqueueExportPrefix = 602,
    EnqueueImportPrefix = 603,
    EnqueueExportSeat = 604,
    EnqueueImportSeat = 605,
    PollTransfer = 606,
    CancelTransfer = 607,
    CollectTransfer = 608,
    GetTransferAsyncLimits = 609,
    // The disk-directory group's decade (ABI 66; the 610s are left to group 45).
    SetDiskDirectory = 620,
    // The graph-in-flight group's decade (ABI 67).
    EnqueueGraph = 630,
    PollGraph = 631,
    CollectGraph = 632,
    // The prompt chunk run's decade (ABI 72; the 610s stay group 45's).
    PrefillChunkRun = 640,
    // The region lending decade (ABI 76).
    LendRegion = 650,
    // The step side rows decade (ABI 78).
    StageSideRows = 660,
    // ABI 79 appends the rows staged behind a chained call in flight.
    StageSideRowsBehind = 661,
    // The speech patches decade (ABI 87).
    GetSpeechPatches = 670,
    EncodeReference = 671,
    PrefillSpeech = 672,
    StepSpeechRows = 673,
}

impl GroupFunction {
    /// The group this function belongs to. Derived from the table, not written twice.
    #[must_use]
    pub fn group(self) -> FunctionGroup {
        for entry in PLUGIN_FUNCTION_GROUPS {
            for function in entry.functions {
                if *function as u32 == self as u32 {
                    return entry.group;
                }
            }
        }
        // Unreachable through the table above: every variant is listed in exactly one group and a
        // structural test fails if that stops being true. `Core` is the answer that cannot make a
        // caller believe an optional group is present.
        FunctionGroup::Core
    }

    /// The name this function has across the boundary and in the contract artifact.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Create => "create",
            Self::Destroy => "destroy",
            Self::Probe => "probe",
            Self::FreeDeviceList => "free_device_list",
            Self::GetDescriptor => "get_descriptor",
            Self::GetCapabilities => "get_capabilities",
            Self::OpenDevice => "open_device",
            Self::CloseDevice => "close_device",
            Self::SetLifecyclePhase => "set_lifecycle_phase",
            Self::Alloc => "alloc",
            Self::Free => "free",
            Self::Copy => "copy",
            Self::Residency => "residency",
            Self::ImportExternalMemory => "import_external_memory",
            Self::CopyFromHost => "copy_from_host",
            Self::CopyToHost => "copy_to_host",
            Self::CreateQueue => "create_queue",
            Self::DestroyQueue => "destroy_queue",
            Self::Submit => "submit",
            Self::QueryEvent => "query_event",
            Self::WaitEvent => "wait_event",
            Self::CancelEvent => "cancel_event",
            Self::RegisterCallback => "register_callback",
            Self::UnregisterCallback => "unregister_callback",
            Self::GetBackendIncarnation => "get_backend_incarnation",
            Self::GetRecoveryDomain => "get_recovery_domain",
            Self::GetRecoverableIncarnations => "get_recoverable_incarnations",
            Self::FreeRecoverableIncarnations => "free_recoverable_incarnations",
            Self::GetRecoveryPosition => "get_recovery_position",
            Self::GetOperationCapability => "get_operation_capability",
            Self::QueryAttemptStatus => "query_attempt_status",
            Self::DispatchDeduplicated => "dispatch_deduplicated",
            Self::FreeAttemptResult => "free_attempt_result",
            Self::CompileRegion => "compile_region",
            Self::LoadRegion => "load_region",
            Self::UnloadRegion => "unload_region",
            Self::GetBindingSchema => "get_binding_schema",
            Self::Bind => "bind",
            Self::PrepareRebind => "prepare_rebind",
            Self::PublishRebind => "publish_rebind",
            Self::AbortRebind => "abort_rebind",
            Self::Execute => "execute",
            Self::InvalidateExecutable => "invalidate_executable",
            Self::MaterializeState => "materialize_state",
            Self::BindState => "bind_state",
            Self::ForkState => "fork_state",
            Self::AppendState => "append_state",
            Self::CheckpointState => "checkpoint_state",
            Self::ExportState => "export_state",
            Self::ImportState => "import_state",
            Self::ReleaseState => "release_state",
            Self::MaintenanceCommit => "maintenance_commit",
            Self::EnumerateProfilePatterns => "enumerate_profile_patterns",
            Self::QueryKernelAccess => "query_kernel_access",
            Self::EnumerateTranscodeGraph => "enumerate_transcode_graph",
            Self::ValidateInstance => "validate_instance",
            Self::Transcode => "transcode",
            Self::QueryLineage => "query_lineage",
            Self::EnumerateTiers => "enumerate_tiers",
            Self::ReserveBlocks => "reserve_blocks",
            Self::PrefetchBlocks => "prefetch_blocks",
            Self::WritebackBlocks => "writeback_blocks",
            Self::EvictBlocks => "evict_blocks",
            Self::QueryResidency => "query_residency",
            Self::RepairReplica => "repair_replica",
            Self::OpenStore => "open_store",
            Self::CloseStore => "close_store",
            Self::CommitManifest => "commit_manifest",
            Self::ReadBlock => "read_block",
            Self::WriteBlock => "write_block",
            Self::DurabilityProof => "durability_proof",
            Self::CryptoErase => "crypto_erase",
            Self::PrepareBatchChange => "prepare_batch_change",
            Self::CommitBatchChange => "commit_batch_change",
            Self::QuerySafePoints => "query_safe_points",
            Self::CompileManagedGraph => "compile_managed_graph",
            Self::DestroyManagedGraph => "destroy_managed_graph",
            Self::ExecuteManagedGraph => "execute_managed_graph",
            Self::ManagedPlacementReport => "managed_placement_report",
            Self::EnablePeerAccess => "enable_peer_access",
            Self::RegisterMemory => "register_memory",
            Self::Transfer => "transfer",
            Self::Collective => "collective",
            Self::ImportFence => "import_fence",
            Self::DeviceMetrics => "device_metrics",
            Self::Utilization => "utilization",
            Self::Health => "health",
            Self::SubscribeEvents => "subscribe_events",
            Self::WrongAnswerProbes => "wrong_answer_probes",
            Self::GetModelLoadCapability => "get_model_load_capability",
            Self::BeginModelLoad => "begin_model_load",
            Self::WriteModelChunk => "write_model_chunk",
            Self::SealModel => "seal_model",
            Self::AbortModelLoad => "abort_model_load",
            Self::ReleaseModel => "release_model",
            Self::AttachWorkspace => "attach_workspace",
            Self::GetWorkspaceCapacity => "get_workspace_capacity",
            Self::ReleaseWorkspace => "release_workspace",
            Self::InstallSourceParent => "install_source_parent",
            Self::GetOpenedDeviceIdentity => "get_opened_device_identity",
            Self::BindModel => "bind_model",
            Self::ReserveSeat => "reserve_seat",
            Self::TruncateSeat => "truncate_seat",
            Self::GetSeatCapacity => "get_seat_capacity",
            Self::ParkPrefix => "park_prefix",
            Self::UnparkPrefix => "unpark_prefix",
            Self::DropParkedPrefix => "drop_parked_prefix",
            Self::ReadParkedPrefix => "read_parked_prefix",
            Self::AdmitParkedPrefix => "admit_parked_prefix",
            Self::RestorePrefixBytes => "restore_prefix_bytes",
            Self::GraftPrefixBytes => "graft_prefix_bytes",
            Self::DecodeBatched => "decode_batched",
            Self::ReleaseSeat => "release_seat",
            Self::SetPrefixStoreBudget => "set_prefix_store_budget",
            Self::GetPlacementLedger => "get_placement_ledger",
            Self::LastStepOccupancy => "last_step_occupancy",
            Self::StepRows => "step_rows",
            Self::GetPlacementCapabilities => "get_placement_capabilities",
            Self::GetKvBlockBytes => "get_kv_block_bytes",
            Self::WorkingSetBytes => "working_set_bytes",
            Self::GetCacheEncodings => "get_cache_encodings",
            Self::StreamingWindowBytes => "streaming_window_bytes",
            Self::SetWeightTiers => "set_weight_tiers",
            Self::GetWeightsOnDisk => "get_weights_on_disk",
            Self::PlanUnitTiers => "plan_unit_tiers",
            Self::SetUnitHomes => "set_unit_homes",
            Self::GetUnitTiers => "get_unit_tiers",
            Self::Encode => "encode",
            Self::BeginGraphLoad => "begin_graph_load",
            Self::RunGraph => "run_graph",
            Self::VerifyRows => "verify_rows",
            Self::CommitVerified => "commit_verified",
            Self::AttachDrafter => "attach_drafter",
            Self::Draft => "draft",
            Self::VerifyCallRows => "verify_call_rows",
            Self::LetGoDrafting => "let_go_drafting",
            Self::HoldDrafting => "hold_drafting",
            Self::SpanModel => "span_model",
            Self::GetStageLedger => "get_stage_ledger",
            Self::PlanStageWorkingSet => "plan_stage_working_set",
            Self::GetPrecisionCapabilities => "get_precision_capabilities",
            Self::PlanWorkingSetBytes => "plan_working_set_bytes",
            Self::SetPrecisionPlan => "set_precision_plan",
            Self::GetPrecisionPlan => "get_precision_plan",
            Self::SpanTensor => "span_tensor",
            Self::GetTensorPlacement => "get_tensor_placement",
            Self::GetTensorLinks => "get_tensor_links",
            Self::GetTensorComposition => "get_tensor_composition",
            Self::JoinTensorGroup => "join_tensor_group",
            Self::PublishPrefix => "publish_prefix",
            Self::AttachPrefix => "attach_prefix",
            Self::DropPrefix => "drop_prefix",
            Self::GetPrefixHolding => "get_prefix_holding",
            Self::SpillPrefix => "spill_prefix",
            Self::SetSnapshotBudget => "set_snapshot_budget",
            Self::GetSnapshotStore => "get_snapshot_store",
            Self::ExportPrefix => "export_prefix",
            Self::ImportPrefix => "import_prefix",
            Self::PrefillRows => "prefill_rows",
            Self::EncodeFeatures => "encode_features",
            Self::GetCrossRegion => "get_cross_region",
            Self::DropCross => "drop_cross",
            Self::StepGreedy => "step_greedy",
            Self::PrefillGreedy => "prefill_greedy",
            Self::VerifyGreedy => "verify_greedy",
            Self::GetVoice => "get_voice",
            Self::Synthesize => "synthesize",
            Self::EnqueueStepRows => "enqueue_step_rows",
            Self::EnqueueEncodeFeatures => "enqueue_encode_features",
            Self::PollStep => "poll_step",
            Self::CollectStep => "collect_step",
            Self::AttachTower => "attach_tower",
            Self::ShareGraphWeights => "share_graph_weights",
            Self::AcquireSeat => "acquire_seat",
            Self::RetireSeat => "retire_seat",
            Self::GetSeatSupply => "get_seat_supply",
            Self::PinSeat => "pin_seat",
            Self::SpillSeat => "spill_seat",
            Self::GetRefusalReason => "get_refusal_reason",
            Self::SynthesizeRows => "synthesize_rows",
            Self::EnqueueStepGreedy => "enqueue_step_greedy",
            Self::CollectStepGreedy => "collect_step_greedy",
            Self::EnqueueStepPicks => "enqueue_step_picks",
            Self::CollectStepPicks => "collect_step_picks",
            Self::StepSampled => "step_sampled",
            Self::VerifySampled => "verify_sampled",
            Self::VerifySpeculative => "verify_speculative",
            Self::DraftSampled => "draft_sampled",
            Self::ExportSeat => "export_seat",
            Self::ImportSeat => "import_seat",
            Self::GetSeatImageLimits => "get_seat_image_limits",
            Self::RegisterRegion => "register_region",
            Self::UnregisterRegion => "unregister_region",
            Self::EnqueueExportPrefix => "enqueue_export_prefix",
            Self::EnqueueImportPrefix => "enqueue_import_prefix",
            Self::EnqueueExportSeat => "enqueue_export_seat",
            Self::EnqueueImportSeat => "enqueue_import_seat",
            Self::PollTransfer => "poll_transfer",
            Self::CancelTransfer => "cancel_transfer",
            Self::CollectTransfer => "collect_transfer",
            Self::GetTransferAsyncLimits => "get_transfer_async_limits",
            Self::SetDiskDirectory => "set_disk_directory",
            Self::EnqueueGraph => "enqueue_graph",
            Self::PollGraph => "poll_graph",
            Self::CollectGraph => "collect_graph",
            Self::PrefillChunkRun => "prefill_chunk_run",
            Self::LendRegion => "lend_region",
            Self::StageSideRows => "stage_side_rows",
            Self::StageSideRowsBehind => "stage_side_rows_behind",
            Self::GetSpeechPatches => "get_speech_patches",
            Self::EncodeReference => "encode_reference",
            Self::PrefillSpeech => "prefill_speech",
            Self::StepSpeechRows => "step_speech_rows",
        }
    }

    /// Whether a present group may leave this function null.
    ///
    /// Chapter 34 allows exactly one shape of optional: a metric a device does not have. Health is
    /// named there as the one that may not be empty, and it is not optional here.
    #[must_use]
    pub const fn is_optional(self) -> bool {
        matches!(self, Self::DeviceMetrics | Self::Utilization)
    }

    /// What this function is, as far as a backend that is no longer `Active` is concerned.
    ///
    /// Chapter 34 says draining in one sentence: "A backend is first marked as draining,
    /// then stops accepting work, waits for leases to finish, releases devices, and only then
    /// may be detached." Two obligations, not one — stop taking work, *and*
    /// let what is outstanding finish — so the phase gate cannot be a single boolean over every
    /// call. It is a decision per function, and it is here rather than at a call site because a
    /// gate that lives at call sites is only as complete as whoever last added one: `compile_region`,
    /// `prefetch_blocks`, `open_store` and `durability_proof` all reached their plugin from a
    /// draining backend for exactly that reason.
    ///
    /// The match below is exhaustive and has no catch-all arm. That is the whole structural point:
    /// a function added to [`GroupFunction`] does not compile until somebody classifies it, so the
    /// answer can never be inherited from whichever call site was written first.
    #[must_use]
    pub const fn draining_admission(self) -> DrainingAdmission {
        match self {
            // Core. Opening a backend or a device mints a handle the drain would then have to wait
            // on; closing one is how the wait ends. Probing and describing take nothing.
            Self::Create => DrainingAdmission::NewWork,
            Self::Destroy => DrainingAdmission::Drain,
            Self::Probe => DrainingAdmission::Drain,
            Self::FreeDeviceList => DrainingAdmission::Drain,
            Self::GetDescriptor => DrainingAdmission::Observation,
            Self::GetCapabilities => DrainingAdmission::Observation,
            Self::OpenDevice => DrainingAdmission::NewWork,
            Self::CloseDevice => DrainingAdmission::Drain,
            // The function that moves the phase is how a drain gets started and how it ends, so it
            // is servable in every phase. Classing it as new work would make the backend unable to
            // be told to drain, and classing it as drain would make it unable to be detached.
            Self::SetLifecyclePhase => DrainingAdmission::Observation,
            Self::GetModelLoadCapability => DrainingAdmission::Observation,
            Self::BeginModelLoad => DrainingAdmission::NewWork,
            Self::WriteModelChunk => DrainingAdmission::NewWork,
            Self::SealModel => DrainingAdmission::NewWork,
            Self::AbortModelLoad => DrainingAdmission::Drain,
            Self::ReleaseModel => DrainingAdmission::Drain,
            Self::AttachWorkspace => DrainingAdmission::NewWork,
            Self::GetWorkspaceCapacity => DrainingAdmission::Observation,
            Self::ReleaseWorkspace => DrainingAdmission::Drain,
            Self::InstallSourceParent => DrainingAdmission::NewWork,
            // Memory. Every one of these starts a transfer or takes memory the backend must then
            // hold; `free` gives it back.
            Self::Alloc => DrainingAdmission::NewWork,
            Self::Free => DrainingAdmission::Drain,
            Self::Copy => DrainingAdmission::NewWork,
            Self::Residency => DrainingAdmission::NewWork,
            Self::ImportExternalMemory => DrainingAdmission::NewWork,
            Self::CopyFromHost => DrainingAdmission::NewWork,
            Self::CopyToHost => DrainingAdmission::NewWork,
            // Queues and events. Waiting on an event and cancelling one are how the outstanding
            // work a drain waits for reaches an end, so they stay reachable; creating a queue,
            // submitting and registering a callback are the things a drain has stopped taking.
            Self::CreateQueue => DrainingAdmission::NewWork,
            Self::DestroyQueue => DrainingAdmission::Drain,
            Self::Submit => DrainingAdmission::NewWork,
            Self::QueryEvent => DrainingAdmission::Drain,
            Self::WaitEvent => DrainingAdmission::Drain,
            Self::CancelEvent => DrainingAdmission::Drain,
            Self::RegisterCallback => DrainingAdmission::NewWork,
            Self::UnregisterCallback => DrainingAdmission::Drain,
            // Attempt recovery. The query half is what a core asks a backend it is taking down —
            // an incarnation, a domain, a position, a status — and none of it takes a resource.
            // The deduplicated dispatch is a dispatch.
            Self::GetBackendIncarnation => DrainingAdmission::Observation,
            Self::GetRecoveryDomain => DrainingAdmission::Observation,
            Self::GetRecoverableIncarnations => DrainingAdmission::Observation,
            Self::FreeRecoverableIncarnations => DrainingAdmission::Drain,
            Self::GetRecoveryPosition => DrainingAdmission::Observation,
            Self::GetOperationCapability => DrainingAdmission::Observation,
            Self::QueryAttemptStatus => DrainingAdmission::Observation,
            Self::DispatchDeduplicated => DrainingAdmission::NewWork,
            Self::FreeAttemptResult => DrainingAdmission::Drain,
            // Executable. A compile produces an executable handle — a resource of the backend that
            // is draining, built for work it has already stopped taking. Unloading and invalidating
            // are the other direction, and reading a binding schema takes nothing.
            Self::CompileRegion => DrainingAdmission::NewWork,
            Self::LoadRegion => DrainingAdmission::NewWork,
            Self::UnloadRegion => DrainingAdmission::Drain,
            Self::GetBindingSchema => DrainingAdmission::Observation,
            Self::Bind => DrainingAdmission::NewWork,
            Self::PrepareRebind => DrainingAdmission::NewWork,
            Self::PublishRebind => DrainingAdmission::NewWork,
            Self::AbortRebind => DrainingAdmission::Drain,
            Self::Execute => DrainingAdmission::NewWork,
            Self::InvalidateExecutable => DrainingAdmission::Drain,
            // State. Releasing a representation is the drain; everything else materialises, forks,
            // appends to or commits state, which is work.
            Self::MaterializeState => DrainingAdmission::NewWork,
            Self::BindState => DrainingAdmission::NewWork,
            Self::ForkState => DrainingAdmission::NewWork,
            Self::AppendState => DrainingAdmission::NewWork,
            Self::CheckpointState => DrainingAdmission::NewWork,
            Self::ExportState => DrainingAdmission::NewWork,
            Self::ImportState => DrainingAdmission::NewWork,
            Self::ReleaseState => DrainingAdmission::Drain,
            Self::MaintenanceCommit => DrainingAdmission::NewWork,
            // State encoding. Enumerating and validating are reads of a static declaration; a
            // transcode is a lossy transformation with an event behind it.
            Self::EnumerateProfilePatterns => DrainingAdmission::Observation,
            Self::QueryKernelAccess => DrainingAdmission::Observation,
            Self::EnumerateTranscodeGraph => DrainingAdmission::Observation,
            Self::ValidateInstance => DrainingAdmission::Observation,
            Self::Transcode => DrainingAdmission::NewWork,
            Self::QueryLineage => DrainingAdmission::Observation,
            // State tiering. Reserve, prefetch, writeback, evict and repair all answer with an
            // event *and leases* protecting an object set until completion — and the leases are the
            // very thing draining is waiting to see end. Minting new ones while draining makes the
            // wait unbounded, which is why they are work and not drain.
            Self::EnumerateTiers => DrainingAdmission::Observation,
            Self::ReserveBlocks => DrainingAdmission::NewWork,
            Self::PrefetchBlocks => DrainingAdmission::NewWork,
            Self::WritebackBlocks => DrainingAdmission::NewWork,
            Self::EvictBlocks => DrainingAdmission::NewWork,
            Self::QueryResidency => DrainingAdmission::Observation,
            Self::RepairReplica => DrainingAdmission::NewWork,
            // Persistent state. `open_store` hands back a store handle, so it is work; the proof is
            // the one function here that is deliberately *not*. A durability proof is a read of
            // what was already committed, for a canonical manifest hash the caller already holds,
            // and it takes no handle and no lease. A step that is finishing has to be able to
            // confirm that what it wrote is durable before its request can retire — refusing the
            // proof while draining would leave outstanding durable work unable to finish, which is
            // the half of chapter 34's sentence that is not "stops taking work".
            Self::OpenStore => DrainingAdmission::NewWork,
            Self::CloseStore => DrainingAdmission::Drain,
            Self::CommitManifest => DrainingAdmission::NewWork,
            Self::ReadBlock => DrainingAdmission::NewWork,
            Self::WriteBlock => DrainingAdmission::NewWork,
            Self::DurabilityProof => DrainingAdmission::Observation,
            Self::CryptoErase => DrainingAdmission::NewWork,
            // Batch mutation.
            Self::PrepareBatchChange => DrainingAdmission::NewWork,
            Self::CommitBatchChange => DrainingAdmission::NewWork,
            Self::QuerySafePoints => DrainingAdmission::Observation,
            // Managed graph.
            Self::CompileManagedGraph => DrainingAdmission::NewWork,
            Self::DestroyManagedGraph => DrainingAdmission::Drain,
            Self::ExecuteManagedGraph => DrainingAdmission::NewWork,
            Self::ManagedPlacementReport => DrainingAdmission::Observation,
            // Distributed and interop. Every one of them opens a path to another peer or moves
            // bytes over one.
            Self::EnablePeerAccess => DrainingAdmission::NewWork,
            Self::RegisterMemory => DrainingAdmission::NewWork,
            Self::Transfer => DrainingAdmission::NewWork,
            Self::Collective => DrainingAdmission::NewWork,
            Self::ImportFence => DrainingAdmission::NewWork,
            // Telemetry and health. Chapter 34 names health as the one metric that may not be
            // empty: a backend whose health cannot be read is one nothing supervises, and draining
            // is precisely when a core wants to watch it. A subscription is a callback.
            Self::DeviceMetrics => DrainingAdmission::Observation,
            Self::Utilization => DrainingAdmission::Observation,
            Self::Health => DrainingAdmission::Observation,
            Self::SubscribeEvents => DrainingAdmission::NewWork,
            // A draining backend is exactly the one whose last answers are being collected, and a
            // report that stopped saying which probes it admitted while it drained would drop the
            // declaration from the runs that most need it. It takes no handle and no lease.
            Self::WrongAnswerProbes => DrainingAdmission::Observation,
            // Opened device identity. A 32-byte descriptive report copied into a host-owned slot:
            // it takes no handle other than the device, no lease, list or resource, and mints
            // nothing. It stays readable while a backend drains so a supervisor can still attribute
            // the card.
            Self::GetOpenedDeviceIdentity => DrainingAdmission::Observation,
            // Model execution state. Each of the seven below takes a seat, parks bytes the backend
            // must then hold, or dispatches: a drain has stopped taking all of it.
            Self::BindModel => DrainingAdmission::NewWork,
            Self::ReserveSeat => DrainingAdmission::NewWork,
            Self::ParkPrefix => DrainingAdmission::NewWork,
            Self::AdmitParkedPrefix => DrainingAdmission::NewWork,
            Self::RestorePrefixBytes => DrainingAdmission::NewWork,
            Self::GraftPrefixBytes => DrainingAdmission::NewWork,
            Self::DecodeBatched => DrainingAdmission::NewWork,
            // Each of these three gives something back, and a drain that could not reach them
            // would be a drain waiting on blocks nothing can return.
            Self::TruncateSeat => DrainingAdmission::Drain,
            Self::DropParkedPrefix => DrainingAdmission::Drain,
            Self::ReleaseSeat => DrainingAdmission::Drain,
            // Reads. `unpark_prefix` writes into a seat the caller already holds and mints nothing,
            // which is why it is here and not with the new work.
            Self::GetSeatCapacity => DrainingAdmission::Observation,
            Self::ReadParkedPrefix => DrainingAdmission::Observation,
            Self::UnparkPrefix => DrainingAdmission::Observation,
            // Serving support (ADR-0037). Setting the prefix-store budget opens room for bytes the
            // backend must then hold, which a drain has stopped taking; the backend refuses it
            // while anything is parked, so it never gives anything back either.
            Self::SetPrefixStoreBudget => DrainingAdmission::NewWork,
            // Two descriptive reads copied into host-owned slots: no lease, no handle minted. They
            // stay readable while a backend drains so an operator can still see the card.
            Self::GetPlacementLedger => DrainingAdmission::Observation,
            Self::LastStepOccupancy => DrainingAdmission::Observation,
            Self::StepRows => DrainingAdmission::NewWork,
            // Placement capabilities (ADR-0039). **Two of the three read the device itself** — its
            // free memory, and the context-save area its queue will be cut with — and a backend may
            // have to acquire the device to answer them (on `backends/amd`, open the card's native
            // context on first use). Acquiring a device is what a draining backend has stopped
            // doing, so they are new work: the opened identity is an observation because it never
            // opens one to answer, and these may. A pool block's cost is arithmetic over the shape
            // and the backend's row formats — it reads nothing — and stays readable in every phase.
            Self::GetPlacementCapabilities => DrainingAdmission::NewWork,
            Self::GetKvBlockBytes => DrainingAdmission::Observation,
            Self::WorkingSetBytes => DrainingAdmission::NewWork,
            Self::GetCacheEncodings => DrainingAdmission::Observation,
            // Weight streaming (ADR-0040). **The window's cost is arithmetic** over the shape and
            // the backend's own row formats and granule: it reads no device and acquires nothing,
            // so it stays readable in every phase, as a pool block's cost does. **Setting a load's
            // tiers is new work**: it configures a load that will allocate, and a draining backend
            // has stopped taking loads.
            Self::StreamingWindowBytes => DrainingAdmission::Observation,
            Self::SetWeightTiers => DrainingAdmission::NewWork,
            // **What a disk tier streams is read as the placement ledger is**, beside which it is
            // read: an observation of a loaded model, answerable in every phase the ledger is.
            Self::GetWeightsOnDisk => DrainingAdmission::Observation,
            // The unit words follow the layer words they sit beside (ABI 47): a plan is arithmetic
            // read before any load, homes configure a load that will allocate, and a seat's unit
            // tiers are read as its disk share is.
            Self::PlanUnitTiers => DrainingAdmission::Observation,
            Self::SetUnitHomes => DrainingAdmission::NewWork,
            Self::GetUnitTiers => DrainingAdmission::Observation,
            // **A forward pass is work a draining backend has stopped taking**, as a step is: it
            // occupies a seat's scratch and the device, even though it publishes nothing.
            Self::Encode => DrainingAdmission::NewWork,
            // **Both graph words are new work** (ADR-0045): a load claims device memory and a run
            // occupies a slot's arena and the device.
            Self::BeginGraphLoad | Self::RunGraph => DrainingAdmission::NewWork,
            // **Verifying is a step** and drafting runs the drafter on the device: work a draining
            // backend has stopped taking, as `step_rows` is. Associating a drafter configures
            // future work. **Committing gives positions back**, as `truncate_seat` does, and ends
            // a verify a drain would otherwise wait on forever.
            Self::VerifyRows | Self::AttachDrafter | Self::Draft => DrainingAdmission::NewWork,
            Self::CommitVerified => DrainingAdmission::Drain,
            // A bound the model answers for as long as it is loaded: a read (ABI 84).
            Self::VerifyCallRows => DrainingAdmission::Observation,
            // Gives back what a seat's drafting holds and starts nothing: a drain (ABI 86).
            Self::LetGoDrafting => DrainingAdmission::Drain,
            // Asked to give records again it promises new room, so a drain does not take it (ABI 92).
            Self::HoldDrafting => DrainingAdmission::NewWork,
            // **A span places the load's weights on further devices**: new work, as the load it
            // shapes is. A stage's ledger is a read, as the whole model's is.
            Self::SpanModel => DrainingAdmission::NewWork,
            Self::GetStageLedger => DrainingAdmission::Observation,
            // A plan before any load, read as the placement questions are.
            Self::PlanStageWorkingSet => DrainingAdmission::Observation,
            // **A plan shapes a load**: new work, as the load it shapes is. The capability rows, a
            // plan's working set and a sealed model's effective plan are reads.
            Self::SetPrecisionPlan => DrainingAdmission::NewWork,
            Self::GetPrecisionCapabilities | Self::PlanWorkingSetBytes | Self::GetPrecisionPlan => {
                DrainingAdmission::Observation
            }
            // **A tensor span places the load's weights on further devices**: new work, as a span
            // of stages is. A group's placement and its measured links are reads.
            Self::SpanTensor => DrainingAdmission::NewWork,
            Self::GetTensorPlacement | Self::GetTensorLinks => DrainingAdmission::Observation,
            // A sealed model's composition is a read.
            Self::GetTensorComposition => DrainingAdmission::Observation,
            // Joining a group across plugin instances is a load's declaration, as a span is.
            Self::JoinTensorGroup => DrainingAdmission::NewWork,
            // Publishing and attaching a prefix make new holders, as a park and an unpark do;
            // giving one back is cleanup, as dropping a parked prefix is.
            Self::PublishPrefix | Self::AttachPrefix => DrainingAdmission::NewWork,
            Self::DropPrefix => DrainingAdmission::Drain,
            // What a drop or a cut would free is a read.
            Self::GetPrefixHolding => DrainingAdmission::Observation,
            // A spill gives the card room back, owed while draining as a seat's spill is (ABI 59).
            Self::SpillPrefix => DrainingAdmission::Drain,
            // A snapshot budget is configuration, as the prefix store's budget is; what the store
            // holds is a read, as the placement ledger is.
            Self::SetSnapshotBudget => DrainingAdmission::NewWork,
            Self::GetSnapshotStore => DrainingAdmission::Observation,
            // Reading a handle's image out makes no holder, as reading a parked prefix does, and a
            // draining backend still owes it: a host spills what it caches before the end. Writing
            // an image into a seat makes the seat a holder, as an attach does.
            Self::ExportPrefix => DrainingAdmission::Observation,
            Self::ImportPrefix => DrainingAdmission::NewWork,
            // A prompt chunk writes a seat's cache, as a step does.
            Self::PrefillRows => DrainingAdmission::NewWork,
            // An encoder window writes a seat's cross region and starts work; the region is read
            // by observation and given back by a drain.
            Self::EncodeFeatures => DrainingAdmission::NewWork,
            Self::GetCrossRegion => DrainingAdmission::Observation,
            Self::DropCross => DrainingAdmission::Drain,
            // A greedy step or chunk moves its seats exactly as `step_rows` and `prefill_rows` do.
            Self::StepGreedy => DrainingAdmission::NewWork,
            Self::PrefillGreedy => DrainingAdmission::NewWork,
            // A greedy verify moves its seats exactly as `verify_rows` does (verify-pending).
            Self::VerifyGreedy => DrainingAdmission::NewWork,
            Self::GetVoice => DrainingAdmission::Observation,
            // A request is new work: a draining host starts no synthesis.
            Self::Synthesize => DrainingAdmission::NewWork,
            // An enqueue is new work: a draining host starts no step.
            Self::EnqueueStepRows | Self::EnqueueEncodeFeatures => DrainingAdmission::NewWork,
            // A poll only reads; a collect retires work already accepted, so a draining host can
            // always finish what it started.
            Self::PollStep => DrainingAdmission::Observation,
            Self::CollectStep => DrainingAdmission::Drain,
            // Pairing a tower configures future work, as associating a drafter does.
            Self::AttachTower => DrainingAdmission::NewWork,
            // Taking a reference on a span starts a load's work, as `begin_graph_load` does.
            Self::ShareGraphWeights => DrainingAdmission::NewWork,
            // Taking a seat starts work; giving one back is owed while draining, as `release_seat`
            // is; what the pools can still take is a read.
            Self::AcquireSeat => DrainingAdmission::NewWork,
            Self::RetireSeat => DrainingAdmission::Drain,
            Self::GetSeatSupply => DrainingAdmission::Observation,
            // A pin is advice on an existing seat's order, owed while draining as a release is.
            Self::PinSeat => DrainingAdmission::Drain,
            // A spill gives room back, owed while draining as a release is.
            Self::SpillSeat => DrainingAdmission::Drain,
            // A read of what the last refusal said.
            Self::GetRefusalReason => DrainingAdmission::Observation,
            // New work, as `synthesize` is.
            Self::SynthesizeRows => DrainingAdmission::NewWork,
            // New work, as `enqueue_step_rows` is.
            Self::EnqueueStepGreedy => DrainingAdmission::NewWork,
            // A drain, as `collect_step` is.
            Self::CollectStepGreedy => DrainingAdmission::Drain,
            // New work and a drain, as the greedy pair are (ABI 70).
            Self::EnqueueStepPicks => DrainingAdmission::NewWork,
            Self::CollectStepPicks => DrainingAdmission::Drain,
            // New work, as `step_greedy` and `verify_greedy` are.
            Self::StepSampled | Self::VerifySampled => DrainingAdmission::NewWork,
            // New work, as `verify_sampled` and `draft` are.
            Self::VerifySpeculative | Self::DraftSampled => DrainingAdmission::NewWork,
            // An observation, as `export_prefix` is: a read that changes nothing.
            Self::ExportSeat => DrainingAdmission::Observation,
            // New work, as `import_prefix` is: it takes blocks and state.
            Self::ImportSeat => DrainingAdmission::NewWork,
            // An observation, as `get_seat_supply` is.
            Self::GetSeatImageLimits => DrainingAdmission::Observation,
            // Taking a region or starting a move is new work; giving one back, cancelling and collecting are owed while
            // draining; a poll and the limits are reads.
            Self::RegisterRegion
            | Self::EnqueueExportPrefix
            | Self::EnqueueImportPrefix
            | Self::EnqueueExportSeat
            | Self::EnqueueImportSeat => DrainingAdmission::NewWork,
            Self::UnregisterRegion | Self::CancelTransfer | Self::CollectTransfer => {
                DrainingAdmission::Drain
            }
            Self::PollTransfer | Self::GetTransferAsyncLimits => DrainingAdmission::Observation,
            // New work, as `set_weight_tiers` is: it configures a load.
            Self::SetDiskDirectory => DrainingAdmission::NewWork,
            // **An enqueue is a run** (new work); polling observes; a collect ends work already taken, which a draining
            // backend still finishes, as `collect_transfer` does.
            Self::EnqueueGraph => DrainingAdmission::NewWork,
            Self::PollGraph => DrainingAdmission::Observation,
            Self::CollectGraph => DrainingAdmission::Drain,
            // A run of prompt chunks is new work, as `prefill_rows` is.
            Self::PrefillChunkRun => DrainingAdmission::NewWork,
            // A lent region is new memory, as a registered one is.
            Self::LendRegion => DrainingAdmission::NewWork,
            // Side rows are the input of the step they precede: new work, as the step is.
            Self::StageSideRows => DrainingAdmission::NewWork,
            // The input of a step, as `stage_side_rows` is; refused while draining, the call it would have released
            // fails at its collect, which the drain admits (ABI 79).
            Self::StageSideRowsBehind => DrainingAdmission::NewWork,
            // What the loaded model is: an observation, as `get_voice` is (ABI 87).
            Self::GetSpeechPatches => DrainingAdmission::Observation,
            // A reference's latents, a prompt and a patch are new work, as `synthesize` and a step are.
            Self::EncodeReference | Self::PrefillSpeech | Self::StepSpeechRows => {
                DrainingAdmission::NewWork
            }
        }
    }

    /// The predicate that makes this function mandatory, when it is narrower than its group's.
    ///
    /// Chapter 34 states the attempt-recovery presence per level: `DurableAttemptQuery` requires
    /// the durable query, status and lease functions, and query+dedupe requires *additionally* the
    /// deduplicated dispatch. Without this table the whole group was required at both levels, so a
    /// query-only backend was refused for leaving null exactly the pointer its capability does not
    /// declare — the inverse of `null_pointer_legal_only_when_undeclared`.
    ///
    /// The catch-all answers "no narrower predicate", which is the *stricter* reading: a function
    /// added without a row here is required with its group rather than silently optional.
    #[must_use]
    pub const fn required_when(self) -> Option<CapabilityPredicate> {
        match self {
            Self::DispatchDeduplicated => Some(CapabilityPredicate::DurableAttemptDedupe),
            // A backend that verifies but cannot draft leaves both drafter words null (ABI 20).
            Self::AttachDrafter | Self::Draft => Some(CapabilityPredicate::SpeculativeDraft),
            // A backend that answers greedy steps and chunks but not greedy verify rounds leaves
            // the word null (ABI 33).
            Self::VerifyGreedy => Some(CapabilityPredicate::GreedyVerify),
            // A backend that answers sampled picks but does not judge drafts by rejection leaves
            // both words null (ABI 46).
            Self::VerifySpeculative | Self::DraftSampled => {
                Some(CapabilityPredicate::SpeculativeSampling)
            }
            // A backend that streams layers but places no weight by unit leaves the three unit
            // words null (ABI 47).
            Self::PlanUnitTiers | Self::SetUnitHomes | Self::GetUnitTiers => {
                Some(CapabilityPredicate::UnitTiers)
            }
            // A backend that chains greedy steps but no sampled one leaves both pick words null (ABI 70).
            Self::EnqueueStepPicks | Self::CollectStepPicks => {
                Some(CapabilityPredicate::ChainedSampled)
            }
            // A backend that reads side rows but enqueues no side-reading step before its token is known leaves it null
            // (ABI 79).
            Self::StageSideRowsBehind => Some(CapabilityPredicate::SideRowsBehind),
            // A backend that hands seats out but orders their moves itself leaves the pin null (ABI 53).
            Self::PinSeat => Some(CapabilityPredicate::SeatPin),
            // A backend that hands seats out but spills none on the host's word leaves it null (ABI 56).
            Self::SpillSeat => Some(CapabilityPredicate::SeatSpill),
            // A backend that spans layers but prices no stage of its own leaves it null (ABI 56).
            Self::PlanStageWorkingSet => Some(CapabilityPredicate::StageWorkingSet),
            // A backend that shares prefixes but spills none into a host store on the host's word leaves it null (ABI 59).
            Self::SpillPrefix => Some(CapabilityPredicate::PrefixSpill),
            // A backend that moves prefixes asynchronously but no seat image leaves the seat words null (ABI 54).
            Self::EnqueueExportSeat | Self::EnqueueImportSeat => {
                Some(CapabilityPredicate::SeatImage)
            }
            _ => None,
        }
    }

    /// Reads a function back from the discriminant that crossed the boundary.
    pub fn from_raw(raw: u32) -> PluginResult<Self> {
        for entry in PLUGIN_FUNCTION_GROUPS {
            for function in entry.functions {
                if *function as u32 == raw {
                    return Ok(*function);
                }
            }
        }
        Err(PluginRefusal::UnknownVariant {
            subject: VariantSubject::GroupFunction,
        })
    }
}

impl fmt::Display for GroupFunction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl FunctionGroup {
    /// The row of the table this group is.
    ///
    /// By value: the row is four words of `Copy` data, and returning a reference into a `const`
    /// array is a lifetime argument nobody needs to have.
    #[must_use]
    pub fn entry(self) -> GroupEntry {
        for entry in PLUGIN_FUNCTION_GROUPS {
            if entry.group as u32 == self as u32 {
                return entry;
            }
        }
        // Every variant is a row; the structural test in `tests.rs` is what keeps that true. The
        // core row is the answer that cannot make a caller believe an optional group is present.
        CORE_ENTRY
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        self.entry().name()
    }

    #[must_use]
    pub fn presence(self) -> GroupPresence {
        self.entry().presence()
    }

    /// Reads a group back from the discriminant that crossed the boundary.
    pub fn from_raw(raw: u32) -> PluginResult<Self> {
        for entry in PLUGIN_FUNCTION_GROUPS {
            if entry.group as u32 == raw {
                return Ok(entry.group);
            }
        }
        Err(PluginRefusal::UnknownVariant {
            subject: VariantSubject::FunctionGroup,
        })
    }
}

impl fmt::Display for FunctionGroup {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// The row [`FunctionGroup::entry`] falls back to. It is the first row of the table below, written
/// once so the fallback cannot become a different row than the one the table declares.
const CORE_ENTRY: GroupEntry = PLUGIN_FUNCTION_GROUPS[0];

/// Chapter 34's table, once.
///
/// This tree has paid five times for two lists that "were supposed to agree". The registry reads
/// this to decide what a declaration must contain, the bridge reads it to decide what may be
/// called, the conformance suite reads it to decide what to exercise, and the ABI contract artifact
/// is printed from it. There is no second copy to drift.
pub const PLUGIN_FUNCTION_GROUPS: [GroupEntry; 51] = [
    GroupEntry {
        group: FunctionGroup::Core,
        name: "core",
        scope: "create, destroy, probe, free_device_list, get_descriptor, get_capabilities, open_device, close_device, set_lifecycle_phase",
        presence: GroupPresence::Always,
        functions: &[
            GroupFunction::Create,
            GroupFunction::Destroy,
            GroupFunction::Probe,
            GroupFunction::FreeDeviceList,
            GroupFunction::GetDescriptor,
            GroupFunction::GetCapabilities,
            GroupFunction::OpenDevice,
            GroupFunction::CloseDevice,
            GroupFunction::SetLifecyclePhase,
        ],
    },
    GroupEntry {
        group: FunctionGroup::Memory,
        name: "memory",
        scope: "alloc, free, copy, residency, import external memory, copy_from_host, copy_to_host",
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::MemoryAndCopy,
                CapabilityPredicate::MemoryCapabilities,
            ],
            label: "memory-and-copy and memory-caps",
        },
        functions: &[
            GroupFunction::Alloc,
            GroupFunction::Free,
            GroupFunction::Copy,
            GroupFunction::Residency,
            GroupFunction::ImportExternalMemory,
            GroupFunction::CopyFromHost,
            GroupFunction::CopyToHost,
        ],
    },
    GroupEntry {
        group: FunctionGroup::QueuesEvents,
        name: "queues-events",
        scope: "create queue, destroy queue, submit with BackendSubmitIdentity, query event, wait event, cancel event, register and unregister callback",
        // **`MemoryAndCopy`, and nothing beside it.** Chapter 11.1 puts "queues and events" inside
        // that scope; chapter 34 used to add "the corresponding event/interop caps" and to list
        // "import/export fence" in this group's scope. Both together took the group away from every
        // synchronous backend — one whose work completes inside its own call — and with it the only
        // ABI functions that can look at an event, while `execute`, `copy` and `residency` went on
        // handing events out. The fence is the one part of that scope that genuinely needs interop,
        // and it is gated in the one place it lives: `distributed-interop` below. With it
        // subtracted, nothing left here depends on asynchrony — a ready event answers `query_event`
        // with "ready" and refuses `cancel_event`, and both answers are true.
        //
        // `evidence/TF-P02-028/abi-gaps.md` G11, `ARCHITECTURE.md` §34, card `TF-P02-072`.
        presence: GroupPresence::WhenDeclared(CapabilityPredicate::MemoryAndCopy),
        functions: &[
            GroupFunction::CreateQueue,
            GroupFunction::DestroyQueue,
            GroupFunction::Submit,
            GroupFunction::QueryEvent,
            GroupFunction::WaitEvent,
            GroupFunction::CancelEvent,
            GroupFunction::RegisterCallback,
            GroupFunction::UnregisterCallback,
        ],
    },
    GroupEntry {
        group: FunctionGroup::AttemptRecovery,
        name: "attempt-recovery",
        scope: "get_backend_incarnation, get_recovery_domain, get/free recoverable incarnations, get_recovery_position and its certificate, get_operation_capability, query_attempt_status, dispatch_deduplicated, free_attempt_result",
        presence: GroupPresence::WhenDeclared(CapabilityPredicate::DurableAttemptQuery),
        functions: &[
            GroupFunction::GetBackendIncarnation,
            GroupFunction::GetRecoveryDomain,
            GroupFunction::GetRecoverableIncarnations,
            GroupFunction::FreeRecoverableIncarnations,
            GroupFunction::GetRecoveryPosition,
            GroupFunction::GetOperationCapability,
            GroupFunction::QueryAttemptStatus,
            GroupFunction::DispatchDeduplicated,
            GroupFunction::FreeAttemptResult,
        ],
    },
    GroupEntry {
        group: FunctionGroup::Executable,
        name: "executable",
        scope: "compile_region, load_region, unload_region, get_binding_schema, bind, prepare/publish/abort rebind, execute, invalidate_executable",
        presence: GroupPresence::WhenDeclared(CapabilityPredicate::AnyCoreInference),
        functions: &[
            GroupFunction::CompileRegion,
            GroupFunction::LoadRegion,
            GroupFunction::UnloadRegion,
            GroupFunction::GetBindingSchema,
            GroupFunction::Bind,
            GroupFunction::PrepareRebind,
            GroupFunction::PublishRebind,
            GroupFunction::AbortRebind,
            GroupFunction::Execute,
            GroupFunction::InvalidateExecutable,
        ],
    },
    GroupEntry {
        group: FunctionGroup::State,
        name: "state",
        scope: "materialize_state, bind_state, fork_state, append_state, checkpoint_state, export_state, import_state, release_state, maintenance_commit",
        presence: GroupPresence::WhenDeclared(CapabilityPredicate::StateBinding),
        functions: &[
            GroupFunction::MaterializeState,
            GroupFunction::BindState,
            GroupFunction::ForkState,
            GroupFunction::AppendState,
            GroupFunction::CheckpointState,
            GroupFunction::ExportState,
            GroupFunction::ImportState,
            GroupFunction::ReleaseState,
            GroupFunction::MaintenanceCommit,
        ],
    },
    GroupEntry {
        group: FunctionGroup::StateEncoding,
        name: "state-encoding",
        scope: "enumerate profile patterns and the transcode graph, query kernel access, validate instance, transcode, query lineage",
        presence: GroupPresence::WhenDeclared(CapabilityPredicate::StateEncoding),
        functions: &[
            GroupFunction::EnumerateProfilePatterns,
            GroupFunction::QueryKernelAccess,
            GroupFunction::EnumerateTranscodeGraph,
            GroupFunction::ValidateInstance,
            GroupFunction::Transcode,
            GroupFunction::QueryLineage,
        ],
    },
    GroupEntry {
        group: FunctionGroup::StateTiering,
        name: "state-tiering",
        scope: "enumerate tier and memory-space mapping, reserve blocks, async prefetch/writeback/evict blocks, query residency, repair replica",
        presence: GroupPresence::WhenDeclared(CapabilityPredicate::StateTiering),
        functions: &[
            GroupFunction::EnumerateTiers,
            GroupFunction::ReserveBlocks,
            GroupFunction::PrefetchBlocks,
            GroupFunction::WritebackBlocks,
            GroupFunction::EvictBlocks,
            GroupFunction::QueryResidency,
            GroupFunction::RepairReplica,
        ],
    },
    GroupEntry {
        group: FunctionGroup::PersistentState,
        name: "persistent-state",
        scope: "open_store, close_store, commit_manifest, read/write block, durability proof, crypto_erase",
        presence: GroupPresence::WhenDeclared(CapabilityPredicate::PersistentTier),
        functions: &[
            GroupFunction::OpenStore,
            GroupFunction::CloseStore,
            GroupFunction::CommitManifest,
            GroupFunction::ReadBlock,
            GroupFunction::WriteBlock,
            GroupFunction::DurabilityProof,
            GroupFunction::CryptoErase,
        ],
    },
    GroupEntry {
        group: FunctionGroup::BatchMutation,
        name: "batch-mutation",
        scope: "prepare_batch_change and commit_batch_change (or copy-and-swap) for join, leave, active mask, remap, permutation and compaction, query_safe_points",
        presence: GroupPresence::WhenDeclared(CapabilityPredicate::BatchMutation),
        functions: &[
            GroupFunction::PrepareBatchChange,
            GroupFunction::CommitBatchChange,
            GroupFunction::QuerySafePoints,
        ],
    },
    GroupEntry {
        group: FunctionGroup::ManagedGraph,
        name: "managed-graph",
        scope: "compile_managed_graph, destroy_managed_graph, execute_managed_graph, managed_placement_report and its resource envelope",
        presence: GroupPresence::WhenDeclared(CapabilityPredicate::ManagedGraphAdapter),
        functions: &[
            GroupFunction::CompileManagedGraph,
            GroupFunction::DestroyManagedGraph,
            GroupFunction::ExecuteManagedGraph,
            GroupFunction::ManagedPlacementReport,
        ],
    },
    GroupEntry {
        group: FunctionGroup::DistributedInterop,
        name: "distributed-interop",
        scope: "enable_peer_access, register_memory, transfer, collective, import_fence",
        presence: GroupPresence::WhenDeclared(CapabilityPredicate::DistributedOrInterop),
        functions: &[
            GroupFunction::EnablePeerAccess,
            GroupFunction::RegisterMemory,
            GroupFunction::Transfer,
            GroupFunction::Collective,
            GroupFunction::ImportFence,
        ],
    },
    GroupEntry {
        group: FunctionGroup::TelemetryHealth,
        name: "telemetry-health",
        scope: "device_metrics, utilization, health, subscribe_events, wrong_answer_probes",
        presence: GroupPresence::Always,
        functions: &[
            GroupFunction::DeviceMetrics,
            GroupFunction::Utilization,
            GroupFunction::Health,
            GroupFunction::SubscribeEvents,
            GroupFunction::WrongAnswerProbes,
        ],
    },
    GroupEntry {
        group: FunctionGroup::ModelArtifactLoad,
        name: "model-artifact-load",
        scope: "get profile capability, begin/write/seal/abort bounded model load, attach/query/release workspaces, release sealed model and install source parent",
        presence: GroupPresence::WhenDeclared(CapabilityPredicate::ModelArtifactLoad),
        functions: &[
            GroupFunction::GetModelLoadCapability,
            GroupFunction::BeginModelLoad,
            GroupFunction::WriteModelChunk,
            GroupFunction::SealModel,
            GroupFunction::AbortModelLoad,
            GroupFunction::ReleaseModel,
            GroupFunction::AttachWorkspace,
            GroupFunction::GetWorkspaceCapacity,
            GroupFunction::ReleaseWorkspace,
            GroupFunction::InstallSourceParent,
        ],
    },
    GroupEntry {
        group: FunctionGroup::OpenedDeviceIdentity,
        name: "opened-device-identity",
        scope: "get_opened_device_identity: the PCI address of the retained opened context of a device handle",
        presence: GroupPresence::WhenDeclared(CapabilityPredicate::OpenedDeviceIdentity),
        functions: &[GroupFunction::GetOpenedDeviceIdentity],
    },
    GroupEntry {
        group: FunctionGroup::ModelExecutionState,
        name: "model-execution-state",
        scope: "bind_model, reserve/truncate/release a seat, get_seat_capacity with its placement report, park/unpark/drop/read/admit a parked prefix, restore and graft prefix bytes, decode_batched with per-step presence",
        // **Both predicates, and the compound is the point.** A backend cannot own a seat in a
        // workspace it cannot load a model into: group 15's handles are the `ModelHandle` and
        // `WorkspaceHandle` group 13 mints, so a declaration of this group alone would name a
        // workspace nothing can produce.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
            ],
            label: "model-artifact-load and model-execution-state",
        },
        functions: &[
            GroupFunction::BindModel,
            GroupFunction::ReserveSeat,
            GroupFunction::TruncateSeat,
            GroupFunction::GetSeatCapacity,
            GroupFunction::ParkPrefix,
            GroupFunction::UnparkPrefix,
            GroupFunction::DropParkedPrefix,
            GroupFunction::ReadParkedPrefix,
            GroupFunction::AdmitParkedPrefix,
            GroupFunction::RestorePrefixBytes,
            GroupFunction::GraftPrefixBytes,
            GroupFunction::DecodeBatched,
            GroupFunction::ReleaseSeat,
        ],
    },
    GroupEntry {
        group: FunctionGroup::ServingSupport,
        name: "serving-support",
        scope: "set_prefix_store_budget of a workspace, get_placement_ledger behind the placement line, last_step_occupancy of a seat",
        // **All three predicates.** Every function names a seat context, whose model and workspace
        // group 13 mints and whose seat group 15 defines: a declaration of this group alone would
        // name handles nothing can produce.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::ServingSupport,
            ],
            label: "model-artifact-load and model-execution-state and serving-support",
        },
        functions: &[
            GroupFunction::SetPrefixStoreBudget,
            GroupFunction::GetPlacementLedger,
            GroupFunction::LastStepOccupancy,
        ],
    },
    GroupEntry {
        group: FunctionGroup::ModelStepRows,
        name: "model-step-rows",
        scope: "step_rows: one decode step per named seat, each row written into storage the caller owns, complete on return",
        // **All three predicates**, for group 16's reason: the word names a seat context, whose
        // model and workspace group 13 mints and whose seat group 15 defines, and it runs the same
        // step group 15's `decode_batched` runs. A declaration of this group alone would name
        // handles nothing can produce and a step nothing has a road to.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::ModelStepRows,
            ],
            label: "model-artifact-load and model-execution-state and model-step-rows",
        },
        functions: &[GroupFunction::StepRows],
    },
    GroupEntry {
        group: FunctionGroup::PlacementCapabilities,
        name: "placement-capabilities",
        scope: "get_placement_capabilities, get_kv_block_bytes, working_set_bytes, get_cache_encodings: what a device is for placement, per tier, and which key and value cache pairs it computes, before any load",
        // **One predicate, and on its own.** Every word takes a device handle and nothing a model
        // group mints: the figures are answerable before any load, which is the whole reason the
        // group exists (a working set sized only after the load cannot be counted in a budget a
        // host checks before it). A backend that loads no model can still say what its device is.
        presence: GroupPresence::WhenDeclared(CapabilityPredicate::PlacementCapabilities),
        functions: &[
            GroupFunction::GetPlacementCapabilities,
            GroupFunction::GetKvBlockBytes,
            GroupFunction::WorkingSetBytes,
            GroupFunction::GetCacheEncodings,
        ],
    },
    GroupEntry {
        group: FunctionGroup::WeightStreaming,
        name: "weight-streaming",
        scope: "streaming_window_bytes of a model shape and manifest, set_weight_tiers of a load before its first write, get_weights_on_disk of a seat beside its placement ledger: weights the card and host tiers cannot hold, streamed from a spill file; since ABI 47, under unit-tiers, plan_unit_tiers of a model shape, manifest and routing profile, set_unit_homes of a load before its first write and get_unit_tiers of a seat: weights placed by unit (expert units, table rows, embedding rows) in card, host and disk homes with a card pool and a host cache cut at load (ADR-0068)",
        // **Both predicates.** `set_weight_tiers` names a loading handle, which group 13 mints: a
        // declaration of this group alone would name a load nothing can begin. The window's cost
        // takes a device handle and a shape, and is answerable before any load, as group 18's
        // sizing words are.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::WeightStreaming,
            ],
            label: "model-artifact-load and weight-streaming",
        },
        functions: &[
            GroupFunction::StreamingWindowBytes,
            GroupFunction::SetWeightTiers,
            GroupFunction::GetWeightsOnDisk,
            GroupFunction::PlanUnitTiers,
            GroupFunction::SetUnitHomes,
            GroupFunction::GetUnitTiers,
        ],
    },
    GroupEntry {
        group: FunctionGroup::ModelEncode,
        name: "model-encode",
        scope: "encode: a non-generating forward per input on a borrowed seat that holds no positions before or after, each answer (the last position's hidden state, selected logits, or — under `model-encode-mean` since ABI 19 — the mean of every position's state) written into storage the caller owns, complete on return",
        // **All three predicates**, for group 17's reason: the word names a seat context, whose
        // model and workspace group 13 mints and whose seat group 15 defines, and it runs the
        // forward pass a bound executable runs. A declaration of this group alone would name
        // handles nothing can produce.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::ModelEncode,
            ],
            label: "model-artifact-load and model-execution-state and model-encode",
        },
        functions: &[GroupFunction::Encode],
    },
    GroupEntry {
        group: FunctionGroup::TensorGraph,
        name: "tensor-graph",
        scope: "begin_graph_load and run_graph: a specialised graph loaded through group 13 with typed, bounded ports, then run on one to max_requests requests per call on a slot of its own workspace, every output written into storage the caller owns, complete on return",
        // **Two predicates, not three**: the load is group 13's, and a run names a slot of the
        // graph's own workspace, not a seat of group 15, an executable of group 14 or an
        // allocation of group 1.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::TensorGraph,
            ],
            label: "model-artifact-load and tensor-graph",
        },
        functions: &[GroupFunction::BeginGraphLoad, GroupFunction::RunGraph],
    },
    GroupEntry {
        group: FunctionGroup::SpeculativeVerify,
        name: "speculative-verify",
        scope: "verify_rows: one batched call of up to 32 proposed tokens per seat and at most the model's verify_call_rows rows in all (64 unless the model answers more), every row bit for bit the row a single step answers, leaving each named seat verify-pending; commit_verified: keep a prefix per seat and end its verify; attach_drafter and draft (under speculative-draft): propose tokens from a drafter model; since ABI 84, verify_call_rows: the most rows one verify call of a model takes, and the most runs one commit_verified call names, zero the default 64, at most 128 (ADR-0013 amendment of 2026-12-15 on a verify call's rows); since ABI 86, let_go_drafting: the host's gate let a seat's request go, so the device feeds its drafter nothing for it and drafts nothing for it until its next request (ADR-0013 amendment of 2026-12-17 on a seat let go); since ABI 92, hold_drafting: a live seat's verify records go back to the pool for a waiting request, and are promised to the seat again where they fit (ADR-0013 amendment of 2026-12-26 on drafts that give way)",
        // **All three predicates**, for group 17's reason: every word names a seat context, whose
        // model and workspace group 13 mints and whose seat group 15 defines, and the verify runs
        // the step a bound executable runs.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::SpeculativeVerify,
            ],
            label: "model-artifact-load and model-execution-state and speculative-verify",
        },
        functions: &[
            GroupFunction::VerifyRows,
            GroupFunction::CommitVerified,
            GroupFunction::AttachDrafter,
            GroupFunction::Draft,
            GroupFunction::VerifyCallRows,
            GroupFunction::LetGoDrafting,
            GroupFunction::HoldDrafting,
        ],
    },
    GroupEntry {
        group: FunctionGroup::DeviceSpan,
        name: "device-span",
        scope: "span_model: between begin_model_load and the first chunk, split the model being loaded by layer range across 2 to 32 distinct open devices of this backend instance (8 before ABI 24), the first the loading device; get_stage_ledger: one stage's placement ledger of the sealed model; plan_stage_working_set (under stage-working-set): before any load, each stage's working set of a span, its parts as ABI 51's",
        // **All three predicates**, for group 22's reason: `span_model` names a loading handle,
        // which group 13 mints, and `get_stage_ledger` names a seat context, which group 15
        // defines.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::DeviceSpan,
            ],
            label: "model-artifact-load and model-execution-state and device-span",
        },
        functions: &[
            GroupFunction::SpanModel,
            GroupFunction::GetStageLedger,
            GroupFunction::PlanStageWorkingSet,
        ],
    },
    GroupEntry {
        group: FunctionGroup::ComputePrecision,
        name: "compute-precision",
        scope: "get_precision_capabilities: the numeric formats this backend computes per plan role; plan_working_set_bytes: a shape's working set under a plan; set_precision_plan: between begin_model_load and the first chunk, request a model's plan (preferred or required per role) and answer what will run and, since ABI 69, a graph load's arena a seat under the plan; get_precision_plan: a sealed model's effective plan with a reason per differing role",
        // **All three predicates**, for group 22's reason: `set_precision_plan` names a loading
        // handle, which group 13 mints, and `get_precision_plan` names a seat context, which group
        // 15 defines.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::ComputePrecision,
            ],
            label: "model-artifact-load and model-execution-state and compute-precision",
        },
        functions: &[
            GroupFunction::GetPrecisionCapabilities,
            GroupFunction::PlanWorkingSetBytes,
            GroupFunction::SetPrecisionPlan,
            GroupFunction::GetPrecisionPlan,
        ],
    },
    GroupEntry {
        group: FunctionGroup::TensorSpan,
        name: "tensor-span",
        scope: "span_tensor: between begin_model_load and the first chunk, run the model being loaded as a tensor-parallel group of 2 to 32 distinct open devices of this backend instance (8 before ABI 24), ranks in list order, rank zero the loading device, every rank over every layer; get_tensor_placement: before any load, what each rank of a group of a given size holds (attention layout, cached key heads and slices, a pool block's cost, weights, exchange, working set), asked beside the resident metadata the manifest names since ABI 83; get_tensor_links: the links between the ranks of a sealed group, as measured at load",
        // **All four predicates**: `span_tensor` names a loading handle, which group 13 mints;
        // `get_tensor_links` names a seat context, which group 15 defines; a group's ranks are the
        // stages group 23's `get_stage_ledger` answers one ledger each.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::DeviceSpan,
                CapabilityPredicate::TensorSpan,
            ],
            label: "model-artifact-load and model-execution-state and device-span and tensor-span",
        },
        functions: &[
            GroupFunction::SpanTensor,
            GroupFunction::GetTensorPlacement,
            GroupFunction::GetTensorLinks,
        ],
    },
    GroupEntry {
        group: FunctionGroup::TensorComposition,
        name: "tensor-composition",
        scope: "get_tensor_composition: what a sealed model is composed as — its tensor group's size (one for a model that is no group), attention layout and grid, sum rule, canonical depth, the exchange algorithm each pass class runs and the precision partials cross in — which the host records with the model's pinned versions",
        // **All five predicates**: the word names a seat context, which group 15 defines, of a
        // model group 13 loaded; a composition is a tensor span's (group 25, itself over group
        // 23's stages), which a backend that runs no group has no reason to answer.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::DeviceSpan,
                CapabilityPredicate::TensorSpan,
                CapabilityPredicate::TensorComposition,
            ],
            label: "model-artifact-load and model-execution-state and device-span and tensor-span and tensor-composition",
        },
        functions: &[GroupFunction::GetTensorComposition],
    },
    GroupEntry {
        group: FunctionGroup::TensorExchange,
        name: "tensor-exchange",
        scope: "join_tensor_group: between begin_model_load and the first chunk, in place of span_tensor, declare the load one member of a tensor-parallel group composed across plugin instances: its 1 to 31 listed devices run ranks first_rank.. of a group of 2 to 32, every other rank runs in another plugin instance (another process or machine) reached through the host's exchange link (ABI 25: the host's local relay socket, the member proving a one-time key)",
        // **All six predicates**: the word names a loading handle, which group 13 mints, of a model
        // whose seats group 15 defines; a member is a tensor group's (group 25, over group 23's
        // stages) whose composition (group 26) the host records, and a member that cannot answer
        // what it is composed as cannot be held to the group it joined.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::DeviceSpan,
                CapabilityPredicate::TensorSpan,
                CapabilityPredicate::TensorComposition,
                CapabilityPredicate::TensorExchange,
            ],
            label: "model-artifact-load and model-execution-state and device-span and tensor-span and tensor-composition and tensor-exchange",
        },
        functions: &[GroupFunction::JoinTensorGroup],
    },
    GroupEntry {
        group: FunctionGroup::CacheSharing,
        name: "cache-sharing",
        scope: "publish_prefix, attach_prefix, drop_prefix, get_prefix_holding: a seat's first whole blocks frozen as a reference-counted prefix handle the host numbers, owned by a request's tenant and context under a scope (context, tenant, all); a handle's first blocks mapped into an empty seat whose request the scope admits (a foreign or absent handle answers zero alike); one reference given back, a block freed with its last holder; how many blocks a handle and a seat are the last holder of (ADR-0052); spill_prefix (under prefix-spill): the blocks of a cached prefix no seat maps moved into its model's host store, asynchronously, answering the blocks planned (ADR-0013 amendment of 2026-11-18 on the prefix spill)",
        // **The two group 15 predicates beside its own**: the words name a seat of a bound model's
        // workspace, which group 13 loads and group 15 defines.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::CacheSharing,
            ],
            label: "model-artifact-load and model-execution-state and cache-sharing",
        },
        functions: &[
            GroupFunction::PublishPrefix,
            GroupFunction::AttachPrefix,
            GroupFunction::DropPrefix,
            GroupFunction::GetPrefixHolding,
            GroupFunction::SpillPrefix,
        ],
    },
    GroupEntry {
        group: FunctionGroup::RecurrentSnapshots,
        name: "recurrent-snapshots",
        scope: "set_snapshot_budget, get_snapshot_store: the host bytes a workspace's recurrent snapshot store may hold (zero switches it off, refused busy while any snapshot is held); what one snapshot page holds summed over every card of the model, how many pages the budget holds, how many live prefix handles hold now, the grid a seat is snapshotted on, and where the pages reside (ADR-0053)",
        // **Group 28's predicates beside its own**: a snapshot is a page tied to a group 28 prefix
        // handle published from a seat of a bound model's workspace.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::CacheSharing,
                CapabilityPredicate::RecurrentSnapshots,
            ],
            label: "model-artifact-load and model-execution-state and cache-sharing and recurrent-snapshots",
        },
        functions: &[
            GroupFunction::SetSnapshotBudget,
            GroupFunction::GetSnapshotStore,
        ],
    },
    GroupEntry {
        group: FunctionGroup::PrefixTransfer,
        name: "prefix-transfer",
        scope: "export_prefix, import_prefix: a published prefix handle's whole transfer image (its key/value bytes and, where the model has one, its recurrent snapshot) staged by a query and read out in windows of a known length; an image written in windows, in order, into an empty seat, which then stands at the image's positions as after an attach (a foreign image is a miss) (ADR-0054)",
        // **Group 28's predicates beside its own**: an image is read from a group 28 prefix handle
        // and written into a seat of a bound model's workspace.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::CacheSharing,
                CapabilityPredicate::PrefixTransfer,
            ],
            label: "model-artifact-load and model-execution-state and cache-sharing and prefix-transfer",
        },
        functions: &[GroupFunction::ExportPrefix, GroupFunction::ImportPrefix],
    },
    GroupEntry {
        group: FunctionGroup::BatchedPrefill,
        name: "batched-prefill",
        scope: "prefill_rows: one prompt chunk on each of up to 64 named seats in one call, which the backend may pack into one dispatch, each chunk bit for bit what the ordinary prefill of that chunk on that seat computes and the row of every chunk that decides a token written into storage the caller owns, complete on return (ADR-0058); since ABI 80 a call may carry a cut budget, which permits the backend to stop its pass at a layer's end with nothing committed, answering an ordinary BUSY recorded a-prompt-pass-cut, the same call going on with the pass, every row bit for bit the uncut pass's (ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its layers); since ABI 82 a call of several seats' chunks may carry it too, its cut held for the whole call, re-issued exactly with nothing joining it (ADR-0013 amendment of 2026-12-11 on a packed call's cut)",
        // **Group 15's predicates beside its own**: a chunk is written into a seat of a bound
        // model's workspace, as an `execute` with the seat payload writes it.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::BatchedPrefill,
            ],
            label: "model-artifact-load and model-execution-state and batched-prefill",
        },
        functions: &[GroupFunction::PrefillRows],
    },
    GroupEntry {
        group: FunctionGroup::SpeechWindow,
        name: "speech-window",
        scope: "encode_features, get_cross_region, drop_cross: one window of log-mel frames through a speech encoder with its cross keys and values kept in the seat, what a seat of the model must hold for them, and their release; the decoder's steps and prompts attend to the region with no word of their own",
        // **Group 15's predicates beside its own**: the region lives in a seat of a bound model's
        // workspace and the decode words that read it are group 15's and group 16's.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::SpeechWindow,
            ],
            label: "model-artifact-load and model-execution-state and speech-window",
        },
        functions: &[
            GroupFunction::EncodeFeatures,
            GroupFunction::GetCrossRegion,
            GroupFunction::DropCross,
        ],
    },
    GroupEntry {
        group: FunctionGroup::GreedyRows,
        name: "greedy-rows",
        scope: "step_greedy, prefill_greedy: step_rows and prefill_rows with a flag an entry; verify_greedy (under greedy-verify): verify_rows with a flag a run, a flagged run's rows answered as picks; a flagged step or deciding chunk answering the 16-byte greedy pick of the row the ordinary word would answer (largest value, lowest index holding it, elements above negative infinity) in place of the row, every seat, row and pick bit for bit the ordinary word's and that row's scan, complete on return (ADR-0063)",
        // **Group 15's predicates beside its own**: the steps and chunks move seats of a bound
        // model's workspace, as `step_rows` and `prefill_rows` move them.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::GreedyRows,
            ],
            label: "model-artifact-load and model-execution-state and greedy-rows",
        },
        functions: &[
            GroupFunction::StepGreedy,
            GroupFunction::PrefillGreedy,
            GroupFunction::VerifyGreedy,
        ],
    },
    GroupEntry {
        group: FunctionGroup::SpeechSynthesis,
        name: "speech-synthesis",
        scope: "get_voice, synthesize: a loaded voice's sample rate, id alphabet, duration clamp in frames, hop, in-flight count, working set and scale range; one request of phoneme ids synthesised into caller-owned mono f32 samples bounded by ids x max_frames_per_id x hop, complete on return, a voice owning no seat (ADR-0013 amendment 2026-11-01)",
        // **The model load alone**: a voice is a sealed model with no workspace seat.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::SpeechSynthesis,
            ],
            label: "model-artifact-load and speech-synthesis",
        },
        functions: &[GroupFunction::GetVoice, GroupFunction::Synthesize],
    },
    GroupEntry {
        group: FunctionGroup::AsyncStep,
        name: "async-step",
        scope: "enqueue_step_rows, enqueue_encode_features, poll_step, collect_step: a batched step or a speech window accepted under a host-chosen ticket and answered later, inputs copied at enqueue, outputs written only by collect, at most one word in flight per seat, enqueue plus collect bit for bit the synchronous word (ADR-0064)",
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::AsyncStep,
            ],
            label: "model-artifact-load and model-execution-state and async-step",
        },
        functions: &[
            GroupFunction::EnqueueStepRows,
            GroupFunction::EnqueueEncodeFeatures,
            GroupFunction::PollStep,
            GroupFunction::CollectStep,
        ],
    },
    GroupEntry {
        group: FunctionGroup::TowerAttachment,
        name: "tower-attachment",
        scope: "attach_tower: a vision tower model paired with a text model slot for slot, text seat s reading in place the image rows encode_features left in tower seat s; a null tower model detaches; only on empty seats (ADR-0013 amendment of 2026-11-01 on tower attachment, ADR-0065)",
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::SpeechWindow,
                CapabilityPredicate::TowerAttachment,
            ],
            label: "model-artifact-load and model-execution-state and speech-window and tower-attachment",
        },
        functions: &[GroupFunction::AttachTower],
    },
    GroupEntry {
        group: FunctionGroup::SharedGraphWeights,
        name: "shared-graph-weights",
        scope: "share_graph_weights: between begin_graph_load and the first chunk, a graph load that has written nothing holds a reference on the weights span of a sealed graph model of the same device whose manifest span root hash is equal; every leaf is verified, a chunk written anyway is verified and not written; the span is reference counted and charged once (ADR-0013 amendment of 2026-11-01 on shared graph weights, ADR-0045)",
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::TensorGraph,
                CapabilityPredicate::SharedGraphWeights,
            ],
            label: "tensor-graph and shared-graph-weights",
        },
        functions: &[GroupFunction::ShareGraphWeights],
    },
    GroupEntry {
        group: FunctionGroup::SeatLifecycle,
        name: "seat-lifecycle",
        scope: "acquire_seat, retire_seat, get_seat_supply, pin_seat (under seat-pin), spill_seat (under seat-spill: the seat's oldest unshared blocks into its model's host store, the freed card room back to the card's ledger, answering the blocks moved as room another workspace of the card's budget can take, at most the blocks moved and zero where the spill freed no such room, ADR-0013 amendment of 2026-11-19): a seat id and its per-sequence resources (block-table row, step metadata, recurrent state pages, a drafter ring) are taken from the workspace's pools on demand and given back whole, the exhausted pool is named by a closed code and nothing is taken when a pool cannot give; the id range the workspace was cut for is an upper bound, not a reservation; how many more seats can be taken now and what one costs is advisory and grants nothing (ADR-0013 amendment of 2026-11-03 on the seat lifecycle, ADR-0067)",
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::SeatLifecycle,
            ],
            label: "model-artifact-load and model-execution-state and seat-lifecycle",
        },
        functions: &[
            GroupFunction::AcquireSeat,
            GroupFunction::RetireSeat,
            GroupFunction::GetSeatSupply,
            GroupFunction::PinSeat,
            GroupFunction::SpillSeat,
        ],
    },
    GroupEntry {
        group: FunctionGroup::RefusalReason,
        name: "refusal-reason",
        scope: "get_refusal_reason: why the last load, open or execution refused on a device handle, as a closed code and a bounded UTF-8 detail text (at most 256 bytes) the host prints and returns to the client; one record per device, overwritten by the next refusal, nothing allocated on the refusal path; a plugin that does not declare it refuses with the bare status (ADR-0013 amendment of 2026-11-04 on the refusal reason)",
        presence: GroupPresence::WhenDeclared(CapabilityPredicate::RefusalReason),
        functions: &[GroupFunction::GetRefusalReason],
    },
    GroupEntry {
        group: FunctionGroup::SpeechBatch,
        name: "speech-batch",
        scope: "synthesize_rows: up to 16 independent requests of one loaded voice in one call, each row bit for bit the single synthesize's answer into its own caller-owned destination with its own status and written count, the rows run side by side, the call refused whole only for its own shape (ADR-0013 amendment of 2026-11-04 on the speech batch)",
        // **The voice and the batch**: a batch is a way to call a voice, so the group needs the single word's own declaration.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::SpeechSynthesis,
                CapabilityPredicate::SpeechBatch,
            ],
            label: "model-artifact-load, speech-synthesis and speech-batch",
        },
        functions: &[GroupFunction::SynthesizeRows],
    },
    GroupEntry {
        group: FunctionGroup::ChainedGreedy,
        name: "chained-greedy",
        scope: "enqueue_step_greedy and collect_step_greedy: greedy decode steps accepted for a ticket, a step taking its input token from the pick the same seat's previous step wrote on the device (two live tickets a seat, only of this word), the picks written at collect (ADR-0013 amendment of 2026-11-06 on chained greedy steps); since ABI 70, under chained-sampled, enqueue_step_picks and collect_step_picks: a chained step of either kind (1 the greedy pick, 2 the sampled pick under the step's own sampling parameters), a previous pick read whichever kind wrote it, every pick bit for bit step_sampled's, records written at collect in step order within each kind (ADR-0013 amendment of 2026-12-04 on chained sampled picks)",
        // **A chain is an asynchronous greedy step**: it needs both words' own declarations.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::AsyncStep,
                CapabilityPredicate::GreedyRows,
                CapabilityPredicate::ChainedGreedy,
            ],
            label: "model-artifact-load, model-execution-state, async-step, greedy-rows and chained-greedy",
        },
        functions: &[
            GroupFunction::EnqueueStepGreedy,
            GroupFunction::CollectStepGreedy,
            GroupFunction::EnqueueStepPicks,
            GroupFunction::CollectStepPicks,
        ],
    },
    GroupEntry {
        group: FunctionGroup::SampledRows,
        name: "sampled-rows",
        scope: "step_sampled and verify_sampled: step_rows and verify_rows with a kind an entry (0 the row, 1 the greedy pick, 2 the sampled pick under the entry's own sampling parameters), every seat moved exactly as the ordinary word moves it and every pick the one definition applied to the row the ordinary word would answer (ADR-0013 amendment of 2026-11-10 on the sampled rows); since ABI 46, under speculative-sampling, verify_speculative (a run of kind 3 judging each draft token against its row by rejection sampling, SpeculativePickRepr::of_row) and draft_sampled (the drafter's proposals drawn from its candidates, DraftProposalRepr)",
        // **A sampled word is a greedy word with a draw**: it answers what both greedy words
        // answer, so it needs both of their declarations.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::GreedyRows,
                CapabilityPredicate::GreedyVerify,
                CapabilityPredicate::SampledRows,
            ],
            label: "model-artifact-load, model-execution-state, greedy-rows, greedy-verify and sampled-rows",
        },
        functions: &[
            GroupFunction::StepSampled,
            GroupFunction::VerifySampled,
            GroupFunction::VerifySpeculative,
            GroupFunction::DraftSampled,
        ],
    },
    GroupEntry {
        group: FunctionGroup::SeatImage,
        name: "seat-image",
        scope: "export_seat, import_seat and get_seat_image_limits: the backend's own bytes for a range of one seat's positions (key/value blocks with their scales, then the recurrent state page, then an optional drafter section) read out in windows straight from the seat with nothing staged and written back, in order, into an acquired seat standing at the range's start, the pools charged before a byte is written and nothing taken when one cannot give; a seat that cannot rewind moves only whole (ADR-0013 amendment of 2026-11-14 on seat images)",
        // **A seat image is a seat's transfer image**: it is taken from and written into seats
        // the lifecycle group hands out, in group 30's windows.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::SeatLifecycle,
                CapabilityPredicate::PrefixTransfer,
                CapabilityPredicate::SeatImage,
            ],
            label: "model-artifact-load, model-execution-state, seat-lifecycle, prefix-transfer and seat-image",
        },
        functions: &[
            GroupFunction::ExportSeat,
            GroupFunction::ImportSeat,
            GroupFunction::GetSeatImageLimits,
        ],
    },
    GroupEntry {
        group: FunctionGroup::PrefixTransferAsync,
        name: "prefix-transfer-async",
        scope: "register_region, unregister_region, enqueue_export_prefix, enqueue_import_prefix, enqueue_export_seat and enqueue_import_seat (under seat-image), poll_transfer, cancel_transfer, collect_transfer, get_transfer_async_limits: a group 30 or 43 image moved between the device and host regions the host registers once, over segments of them under a ticket, polled while the host keeps stepping (a poll, and any word of the model, may advance it) and collected when done; the moving handle held, the moving seat export- or import-pending, an import's blocks charged at its enqueue, a failed or cancelled move rolled back; worker hosting declares it absent (ADR-0013 amendment of 2026-11-17 on asynchronous prefix transfers)",
        // **An asynchronous move is a transfer image's move**: group 30's images (and group 43's) moved without a wait.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::PrefixTransfer,
                CapabilityPredicate::PrefixTransferAsync,
            ],
            label: "model-artifact-load, model-execution-state, prefix-transfer and prefix-transfer-async",
        },
        functions: &[
            GroupFunction::RegisterRegion,
            GroupFunction::UnregisterRegion,
            GroupFunction::EnqueueExportPrefix,
            GroupFunction::EnqueueImportPrefix,
            GroupFunction::EnqueueExportSeat,
            GroupFunction::EnqueueImportSeat,
            GroupFunction::PollTransfer,
            GroupFunction::CancelTransfer,
            GroupFunction::CollectTransfer,
            GroupFunction::GetTransferAsyncLimits,
        ],
    },
    GroupEntry {
        group: FunctionGroup::DiskDirectory,
        name: "disk-directory",
        scope: "set_disk_directory of a load before its first write: the directory the backend makes the load's own unnamed disk files in (today the key/value disk tier's, plan role kv-disk-store); policy input, never authority (ADR-0013 amendment of 2026-11-22 on the disk directory)",
        // **Both predicates**, as group 19's: the word names a loading handle, which group 13 mints.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::DiskDirectory,
            ],
            label: "model-artifact-load and disk-directory",
        },
        functions: &[GroupFunction::SetDiskDirectory],
    },
    GroupEntry {
        group: FunctionGroup::TensorGraphAsync,
        name: "tensor-graph-async",
        scope: "enqueue_graph, poll_graph and collect_graph: a group 21 call on its own set of seats under a ticket, at most two in flight on a backend, collected after the next call was committed (ADR-0013 amendment of 2026-12-01 on graph calls in flight)",
        // **All three predicates**: the words name a graph's seat, which a group 21 load mints over group 13's handle.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::TensorGraph,
                CapabilityPredicate::TensorGraphAsync,
            ],
            label: "model-artifact-load, tensor-graph and tensor-graph-async",
        },
        functions: &[
            GroupFunction::EnqueueGraph,
            GroupFunction::PollGraph,
            GroupFunction::CollectGraph,
        ],
    },
    GroupEntry {
        group: FunctionGroup::PromptChunkRun,
        name: "prompt-chunk-run",
        scope: "prefill_chunk_run: one seat's consecutive prompt chunks in one word, each bit for bit the prefill_rows call of that one chunk after the ones before it; a failure answers the chunks written whole before it (ADR-0013 amendment of 2026-12-04 on the prompt chunk run)",
        // **Group 31's three predicates and its own**: every chunk of a run is a group 31 chunk.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::BatchedPrefill,
                CapabilityPredicate::PromptChunkRun,
            ],
            label: "model-artifact-load and model-execution-state and batched-prefill and prompt-chunk-run",
        },
        functions: &[GroupFunction::PrefillChunkRun],
    },
    GroupEntry {
        group: FunctionGroup::RegionLending,
        name: "region-lending",
        scope: "lend_region: a group 44 region whose memory the backend allocated where the system's reclaim never takes it, mapped into every card of the model, answered as its id and the host address of its first byte; group 44's unregister_region gives it back (ADR-0013 amendment of 2026-12-08 on lent regions)",
        // **Group 44's four predicates and its own**: a lent region is a group 44 region.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::PrefixTransfer,
                CapabilityPredicate::PrefixTransferAsync,
                CapabilityPredicate::RegionLending,
            ],
            label: "model-artifact-load, model-execution-state, prefix-transfer, prefix-transfer-async and region-lending",
        },
        functions: &[GroupFunction::LendRegion],
    },
    GroupEntry {
        group: FunctionGroup::StepSideRows,
        name: "step-side-rows",
        scope: "stage_side_rows: for every row of the next row-carrying step word on the workspace, keyed by its slot, token and position, the bytes the host gathered for it (a routed-stream model's n-gram table rows); the step consumes them (ADR-0013 amendment of 2026-12-08 on step side rows); since ABI 79, under side-rows-behind, stage_side_rows_behind: the side rows of a chained call already enqueued whose tokens were read from the previous picks, keyed by the picks the host collected, landing while its pass waits before the first layer that reads them (ADR-0013 amendment of 2026-12-10 on side rows behind a step in flight)",
        // **Group 17's predicates and its own**: side rows are a step's input.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::ModelStepRows,
                CapabilityPredicate::StepSideRows,
            ],
            label: "model-artifact-load, model-execution-state, model-step-rows and step-side-rows",
        },
        functions: &[
            GroupFunction::StageSideRows,
            GroupFunction::StageSideRowsBehind,
        ],
    },
    GroupEntry {
        group: FunctionGroup::SpeechPatches,
        name: "speech-patches",
        scope: "get_speech_patches, encode_reference, prefill_speech, step_speech_rows: what a seated speech model is; a reference's samples encoded to latent patches; each named seat's positions (text ids and latent patches) run into its caches, leaving it at patch 0, the seats promised in row order and a seat's state bit for bit its row's alone; each named seat's next patch of samples made from the row's noise, with its stop flag (a row with no number answers stop 2 and no samples since ABI 89), a row's answer bit for bit the call naming it alone (ADR-0013 amendments of 2026-12-17 on speech patches, of 2026-12-18 on a packed speech prompt and of 2026-12-18 on a speech row with no number)",
        // **Group 38's predicates and its own**: a speech model's seats are handed out and given back through group 15's
        // seat lifecycle words.
        presence: GroupPresence::WhenAllDeclared {
            predicates: &[
                CapabilityPredicate::ModelArtifactLoad,
                CapabilityPredicate::ModelExecutionState,
                CapabilityPredicate::SeatLifecycle,
                CapabilityPredicate::SpeechPatches,
            ],
            label: "model-artifact-load, model-execution-state, seat-lifecycle and speech-patches",
        },
        functions: &[
            GroupFunction::GetSpeechPatches,
            GroupFunction::EncodeReference,
            GroupFunction::PrefillSpeech,
            GroupFunction::StepSpeechRows,
        ],
    },
];
