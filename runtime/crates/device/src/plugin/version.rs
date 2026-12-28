// =============================================================================
// File: version.rs
// Description: What "versioned" means here: a number both sides compare, a struct size both sides
//              compare, and an extension list whose entries carry their own version.
// Example: AbiVersion::SUPPORTED.admit(declared)?
// =============================================================================

use crate::plugin::error::{PluginRefusal, PluginResult};
use std::fmt;

/// The version of the plugin ABI this build implements.
///
/// It is bumped when any `#[repr(C)]` type in [`crate::plugin::api`] changes shape — a field added,
/// a field reordered, a group inserted in the middle of the table. TF-P02-028 and TF-P02-029 are
/// written against this number, and a change after they start is a bump rather than an edit.
///
/// Version 2 changed what a `CapabilityBlobRepr` means rather than how it is laid out: three
/// presence predicates were added — the memory caps and event caps halves of chapter 34's two
/// compound presence conditions, and the dedupe level that makes `dispatch_deduplicated` mandatory
/// — so a plugin registered against version 1's predicate set would now be refused for offering a
/// group nothing admits. That is exactly the kind of change this number exists to make visible.
///
/// Version 3 is a layout change and a surface change together, taken deliberately with the second
/// backend's report in hand (`evidence/TF-P02-028/abi-gaps.md`): the memory group gained
/// `copy_from_host` and `copy_to_host`, the queues group gained `unregister_callback`,
/// `ExecuteInfoRepr` gained the input and output buffers an execution reads and writes,
/// `ExecuteResultRepr` gained the count of bytes written, and `BindInfoRepr` gained the allocations
/// an executable is bound over. Before it, no function of this ABI could hand a backend an input or
/// receive an output, which is why `TF-P02-029` could not be started.
/// Version 4 adds `wrong_answer_probes` to the telemetry and health group, which is always
/// present, so the function is mandatory and `TelemetryHealthApi` changed shape. A backend
/// reached through this ABI can now state what it was told to do to its own answers, and a backend
/// that leaves the pointer null is refused at registration rather than read as "nothing declared"
/// (`evidence/TF-P02-029/plugin-abi-first-exposure.md`, G12).
///
/// Version 5 removes a presence predicate rather than adding one: `EventCapabilities` gated the
/// queues/events group and gated nothing else, and chapter 34's condition it encoded has been
/// corrected to `MemoryAndCopy` alone — the scope chapter 11.1 already defined the group inside.
/// The flag bits after it shift down by one, which is a `CapabilityBlobRepr` a version-4 plugin
/// would read wrong, and the group becomes mandatory for every backend that declares
/// `MemoryAndCopy`, which is a table a version-4 plugin does not fill
/// (`evidence/TF-P02-028/abi-gaps.md` G11 and G4, card `TF-P02-072`).
/// Version 6 gives the core group `set_lifecycle_phase`, and with it the draining contract of
/// chapter 34 — "a backend is marked draining first, stops accepting work, waits for leases to
/// conclude, releases devices, and only then may be detached". Before it, `PLUGIN_FUNCTION_GROUPS`
/// had no lifecycle function at all: the phase was core-side state a plugin was never told about,
/// so a plugin could not refuse work "because it is draining" — it did not know. Both backends ran
/// the four transitions outside the ABI, through their own `host` modules, and in worker-process
/// hosting the transitions did not cross at all (`evidence/TF-P02-028/abi-gaps.md` G3). The core
/// group is always present, so the function is mandatory and `BackendApi` changed shape.
///
/// Version 7 gives `compile_region` and `load_region` in the executable group an artifact descriptor
/// beside the content address: `*const ArtifactRepr { hash, bytes, len }`. Before it, both functions
/// took only `*const ContentHashRepr`, leaving a plugin unable to execute any program not compiled into
/// its own binary. The address remains a binding contract rather than a hint: the backend verifies that
/// the delivered bytes hash to `hash`, refusing a mismatch (`evidence/TF-P02-028/abi-gaps.md` G2,
/// card `TF-P02-072`).
/// Version 8 added the six-function ModelArtifactLoad group. Its capability was queried per
/// profile; the table was optional and no binding or execution projection was implied by that
/// group.
/// Version 9 replaces that table with the complete nine-function model load and workspace surface,
/// and carries the immutable model snapshot and workspace policy in its neutral values. ABI 8 is
/// refused by exact equality; no shorter table or defaulted value is accepted.
///
/// Version 10 appends the optional opened-device-identity group (group 14, predicate bit 13,
/// function 280) as the thirteenth optional table at offset 1008, growing `PluginTables` to 1032
/// bytes, and adds the 32-byte `OpenedDeviceIdentityReport`, whose only defined identity kind is
/// PCI. ABI 9 is refused by exact equality (ADR-0031).
///
/// Version 11 appends the optional model-execution-state group (group 15, predicate bit 14,
/// functions 300 to 312) as the fourteenth optional table at offset 1032, growing `PluginTables` to
/// 1152 bytes, and adds the six ADR-0034 Stage 2 representations: `SeatContextRepr`,
/// `SeatReservationRepr`, `SeatCapacityRepr`, `PlacementReportRepr`,
/// `PrefixContextRepr` and `BatchedStepRepr`. The earlier wrappers keep their offsets, so
/// the addition is an append and not an edit; ABI 10 is refused by exact equality (ADR-0034).
///
/// Version 12 appends the optional serving-support group (group 16, predicate bit 15, functions
/// 320 to 322) as the fifteenth optional table at offset 1152, growing `PluginTables` to 1192
/// bytes, and adds `PlacementLedgerRepr`, the figures of the operator's placement line. The
/// earlier wrappers keep their offsets; ABI 11 is refused by exact equality (ADR-0037).
///
/// Version 13 appends the optional model-step-rows group (group 17, predicate bit 16, function
/// 330) as the sixteenth optional table at offset 1192, growing `PluginTables` to 1216 bytes. It
/// adds no representation of its own: a step is group 15's `BatchedStepRepr`, a destination is a
/// `MutSliceRepr<f32>` and a span of them a `SliceRepr<MutSliceRepr<f32>>`, each `{ptr, len}` like
/// every other slice descriptor and each carrying the layout the pinned list already holds for its
/// kind. The earlier wrappers keep their offsets; ABI 12 is refused by exact equality (ADR-0038).
///
/// Version 14 appends the optional placement-capabilities group (group 18, predicate bit 17,
/// functions 340 to 342) as the seventeenth optional table at offset 1216, growing `PluginTables`
/// to 1256 bytes, and adds three representations: `PlacementCapabilitiesRepr` (now
/// `PlacementCapabilitiesRepr`, which ABI 19 extends: the tiers, the
/// allocation granule, the alignment, the driver's headroom and a pool block's positions),
/// `KvBlockBytesRepr` (what one block of a key and value pool costs in an encoding pair) and
/// `WorkingSetRepr` (the working set an engine opens for a model shape). Every word takes a
/// device handle and is answerable before any load. The earlier wrappers keep their offsets; ABI
/// 13 is refused by exact equality (ADR-0039).
///
/// Version 15 appends the optional weight-streaming group (group 19, predicate bit 18, functions
/// 350 to 352) as the eighteenth optional table at offset 1256, growing `PluginTables` to 1296
/// bytes, and adds three representations: `StreamingWindowRepr` (what a window of host-memory
/// staging slots costs for a model shape, and the bytes of a manifest's arena that never stream),
/// `WeightTiersRepr` (the host ceiling, the disk ceiling and the spill directory a host sets on
/// a load before its first write) and `WeightsOnDiskRepr` (the bytes of a seat's model a disk
/// tier streams). The placement ledger's `weights_in_host` now leaves out the bytes a disk tier
/// streams, which `get_weights_on_disk` reports beside it, and is held to the byte as before; with
/// no disk tier it is the figure it was. The earlier wrappers keep their offsets; ABI 14 is refused
/// by exact equality (ADR-0040).
///
/// Version 16 carries the original source operation in model calls, appends borrowed source-parent
/// installation to the existing model-load table and uses explicit fixed source control frames.
/// Every caller and backend compares the exact ABI version; a missing context is not defaulted.
///
/// Version 17 appends group 20 `ModelEncode` (ADR-0043): one `encode` word that runs a
/// non-generating forward on a borrowed, empty seat and writes the last position's hidden state or
/// selected logits into rows the caller owns. Its wrapper is appended after `weight_streaming`, so
/// every earlier offset is unchanged; ABI 16 is refused by exact equality.
///
/// Version 18 assigns encoding codes from the `NumericRegistry` and appends
/// `supported_registry_encodings: [u64; 8]` to `ModelArtifactLoadCapabilityRepr`, which grows from
/// 224 to 288 bytes (ADR-0012 amendment of 2026-10-04). A kernel for another registered format then
/// needs no ABI change. The same version appends group 21 `TensorGraph` (ADR-0045):
/// `begin_graph_load` and `run_graph` load a specialised graph through group 13 and run it on
/// caller-owned tensors. Its wrapper is appended after `model_encode`, so `PluginTables` grows from
/// 1328 to 1360 bytes with every earlier offset unchanged. ABI 17 is refused by exact equality.
///
/// Version 19 gives the encode word a third output code, `ENCODE_OUTPUT_MEAN_HIDDEN`: the average
/// over every position of the final hidden state after the output normalization, as wide as the
/// hidden state (ADR-0043 amendment of 2026-10-06). It is declared by the capability predicate
/// `model-encode-mean` (bit 21), beside `model-encode`; a backend that does not declare it refuses
/// the code before any work. The same version carries the two group-18 additions of the ADR-0039
/// amendment of 2026-10-06: `PlacementCapabilitiesRepr` appends `prefill_chunk_positions`
/// (80 -> 88 bytes) and the group's table appends `get_cache_encodings` (function 343, worker
/// opcode 76), answering a `CacheEncodingRowRepr`; the table grows 32 -> 40 bytes, so the three
/// wrappers after it move by 8 and `PluginTables` grows 1360 -> 1368. ABI 18 is refused by exact
/// equality.
///
/// Version 20 appends group 22 `SpeculativeVerify` (ADR-0038 amendment of 2026-10-13): `verify_rows`
/// answers, batched over seats, the logits rows of up to
/// [`crate::plugin::repr::SPECULATIVE_VERIFY_MAX_TOKENS`] proposed tokens per seat and
/// [`crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS`] rows in all, bit for bit the rows ordinary
/// single steps would answer, and leaves each seat verify-pending; `commit_verified` keeps a
/// prefix per seat and ends its verify; `attach_drafter`
/// and `draft` let a backend propose tokens from a drafter model. The capability predicates
/// `speculative-verify` (bit 22) and `speculative-draft` (bit 23) declare it. Its wrapper is
/// appended after `tensor_graph`, so every earlier offset is unchanged and `PluginTables` grows
/// 1368 -> 1416; ABI 19 is refused by exact equality.
///
/// Version 21 appends group 23 `DeviceSpan` (ADR-0013 amendment of 2026-10-14): `span_model`
/// declares, between `begin_model_load` and the first chunk, that the model being loaded is split
/// by layer range across [`crate::plugin::repr::DEVICE_SPAN_MIN_STAGES`] to
/// [`crate::plugin::repr::DEVICE_SPAN_MAX_STAGES`] devices of the same backend instance, each a
/// [`crate::plugin::repr::DeviceStageRepr`]; `get_stage_ledger` answers one stage's placement
/// ledger of the sealed model. The capability predicate `device-span` (bit 24) declares it. Its
/// wrapper is appended after `speculative_verify`, so every earlier offset is unchanged and
/// `PluginTables` grows 1416 -> 1448; ABI 20 is refused by exact equality.
///
/// Version 22 appends group 24 `ComputePrecision` (ADR-0050): a model's compute-precision plan, a
/// list of [`crate::plugin::repr::PrecisionRoleRepr`] roles each naming a NumericRegistry
/// encoding code (or `NATIVE`) and a small parameter vector, requested preferred or required by
/// `set_precision_plan` between `begin_model_load` and the first chunk and answered with what will
/// run; `get_precision_capabilities` answers per role what the backend computes
/// ([`crate::plugin::repr::PrecisionCapabilityRepr`]), `plan_working_set_bytes` a working set
/// under a plan, and `get_precision_plan` a sealed model's effective plan. The capability predicate
/// `compute-precision` (bit 25) declares it. Its wrapper is appended after `device_span`, so every
/// earlier offset is unchanged and `PluginTables` grows 1448 -> 1496; ABI 21 is refused by exact
/// equality.
///
/// Version 23 appends group 25 `TensorSpan` (ADR-0013 amendment of 2026-10-22, ADR-0049 decision
/// 10): `span_tensor` declares, between `begin_model_load` and the first chunk, that the model
/// being loaded runs as a tensor-parallel group of [`crate::plugin::repr::TENSOR_SPAN_MIN_RANKS`] to
/// [`crate::plugin::repr::TENSOR_SPAN_MAX_RANKS`] devices of the same backend instance, each a
/// [`crate::plugin::repr::TensorRankRepr`], in place of the `TF_SPAN_TENSOR` environment variable
/// the host and the backend each read before it; `get_tensor_placement` answers, before any load,
/// what every rank of a group holds ([`crate::plugin::repr::TensorPlacementRepr`]: the attention
/// layout, the key heads and slices its cache holds, a pool block's cost, its weights, its exchange
/// and its working set) in place of the host's reading of the shape; `get_tensor_links` answers the
/// links a sealed group measured at load ([`crate::plugin::repr::TensorLinkRepr`]). The
/// capability predicate `tensor-span` (bit 26) declares it. Its wrapper is appended after
/// `compute_precision`, so every earlier offset is unchanged and `PluginTables` grows 1496 -> 1536;
/// ABI 22 is refused by exact equality.
///
/// Version 24 (the tensor-composition ADR-0013 amendment of 2026-10-22, ADR-0049 slice S24-12b)
/// raises the bound on one span of either kind from eight devices to thirty-two:
/// [`crate::plugin::repr::DEVICE_SPAN_MAX_STAGES`] and with it
/// [`crate::plugin::repr::TENSOR_SPAN_MAX_RANKS`] are 32, and
/// [`crate::plugin::repr::TENSOR_LINKS_MAX`] is `32 · 31 / 2` = 496; no representation's layout
/// changes, but a list of nine to thirty-two that ABI 23 refused is now admitted on both sides, so
/// the bound is part of the contract and moves with the version. It also appends group 26
/// `TensorComposition`: `get_tensor_composition` answers what a sealed model is composed as
/// ([`crate::plugin::repr::TensorCompositionRepr`]: its group size, attention layout and grid,
/// sum rule, canonical depth, exchange algorithm per pass class and exchange precision), which the
/// host records with the model's pinned versions so that nothing keyed by them mixes two
/// compositions. The capability predicate `tensor-composition` (bit 27) declares it. Its wrapper is
/// appended after `tensor_span`, so every earlier offset is unchanged and `PluginTables` grows
/// 1536 -> 1560; ABI 23 is refused by exact equality.
///
/// Version 25 (ADR-0049 slice S24-13a) appends group 27 `TensorExchange`: `join_tensor_group`,
/// between `begin_model_load` and the first chunk and in place of `span_tensor`, declares the load
/// a member of a tensor group composed across plugin instances
/// ([`crate::plugin::repr::TensorMemberRepr`]): ranks `first_rank .. first_rank + n` are the
/// `n` listed devices, and every other rank runs in another plugin instance — another process, and
/// by the same wire another machine — reached through the host's exchange link. It also defines
/// [`crate::plugin::repr::TensorLinkRepr::ROAD_REMOTE`], the road a link between ranks of two
/// plugin instances answers. The capability predicate `tensor-exchange` (bit 28) declares it. Its
/// wrapper is appended after `tensor_composition`, so every earlier offset is unchanged and
/// `PluginTables` grows 1560 -> 1584; ABI 24 is refused by exact equality.
///
/// Version 26 (ADR-0052, dynamic pool phase 3) appends group 28 `CacheSharing`: `publish_prefix`
/// freezes a seat's first whole blocks as a reference-counted prefix handle the host numbers,
/// owned by a request's tenant and context under a scope; `attach_prefix` maps a handle's first
/// blocks into an empty seat the scope admits; `drop_prefix` gives one reference back; and
/// `get_prefix_holding` answers how many blocks a handle and a seat are each the last holder of
/// ([`crate::plugin::repr::PrefixShareRepr`], [`crate::plugin::repr::PrefixHoldingRepr`]). The capability predicate `cache-sharing` (bit
/// 29) declares it. Its wrapper is appended after `tensor_exchange`, so every earlier offset is
/// unchanged and `PluginTables` grows 1584 -> 1632; ABI 25 is refused by exact equality.
///
/// Version 27 (ADR-0053, dynamic pool phase 4) appends group 29 `RecurrentSnapshots`:
/// `set_snapshot_budget` sets the host bytes a workspace's recurrent snapshot store may hold, and
/// `get_snapshot_store` answers what one page costs, how many the budget holds, how many live
/// prefix handles hold now and the grid a seat is snapshotted on
/// ([`crate::plugin::repr::SnapshotStoreRepr`]). Where it is declared, group 28's words on a
/// seat that folds a recurrence carry the seat's state and window at the handle's positions. The
/// capability predicate `recurrent-snapshots` (bit 30) declares it. Its wrapper is appended after
/// `cache_sharing`, so every earlier offset is unchanged and `PluginTables` grows 1632 -> 1664;
/// ABI 26 is refused by exact equality.
///
/// Version 28 (ADR-0054, prefix cache host and disk tiers) appends group 30 `PrefixTransfer`:
/// `export_prefix` stages a published prefix handle's whole transfer image — its key/value bytes
/// and, where the model has one, its recurrent snapshot — and reads it out in windows, and
/// `import_prefix` writes an image in windows, in order, into an empty seat, which then stands at
/// the image's positions as after an attach ([`crate::plugin::repr::PrefixTransferRepr`]). The
/// capability predicate `prefix-transfer` (bit 31, the last bit of the `u32` predicate mask)
/// declares it. Its wrapper is appended after `recurrent_snapshots`, so every earlier offset is
/// unchanged and `PluginTables` grows 1664 -> 1696; ABI 27 is refused by exact equality.
///
/// Version 29 (ADR-0031 amendment of 2026-10-25) replaces the opened-device-identity report with
/// `OpenedDeviceIdentityReport`, the same 32 bytes at the same offsets, report format version 2:
/// identity kind 1 (PCI) keeps its bytes, and kind 2 is now defined as an Apple Metal registry ID
/// (a `u64` little-endian at bytes 0-7, an all-zero tail). Kind 3 stays reserved. No table, offset,
/// predicate, function id or opcode changes: group 14's `get_opened_device_identity` answers the new
/// type, so the Apple GPU backend can declare the group. `PluginTables` stays 1696 bytes; ABI 28 is
/// refused by exact equality.
///
/// Version 30 (ADR-0058, TF-P02-100) widens the capability blob's predicate mask to `u64`
/// ([`crate::plugin::api::CapabilityBlobRepr`] grows 16 -> 24 bytes, a reserved word after the
/// compliance scopes) and appends group 31 `BatchedPrefill`: `prefill_rows` runs one prompt chunk
/// on each of up to 64 named seats in one call, each bit for bit the ordinary prefill of that
/// chunk on that seat, and writes every deciding chunk's row into its own destination
/// ([`crate::plugin::repr::PrefillChunkRepr`]). The capability predicate `batched-prefill`
/// (bit 32, the first past the old mask) declares it. Its wrapper is appended after
/// `prefix_transfer`, so every earlier offset is unchanged and `PluginTables` grows 1696 -> 1720;
/// ABI 29 is refused by exact equality.
///
/// Version 31 (ADR-0060, ADR-0013 amendment of 2026-10-27, TF-P02-081) appends group 32
/// `SpeechWindow`: `encode_features` runs a speech encoder on one window of log-mel frames and keeps
/// its cross keys and values on the card in the seat, `get_cross_region` answers what a seat of the
/// model must hold for them, and `drop_cross` releases them
/// ([`crate::plugin::repr::FeatureWindowRepr`], [`crate::plugin::repr::CrossRegionRepr`]).
/// The decoder is no new word: `execute`, `step_rows` and `prefill_rows` on a seat holding a cross
/// region attend to it. The capability predicate `speech-window` (bit 33) declares it. Its wrapper is
/// appended after `batched_prefill`, so every earlier offset is unchanged and `PluginTables` grows
/// 1720 -> 1760; ABI 30 is refused by exact equality.
///
/// Version 32 (ADR-0063, ADR-0013 amendment of 2026-10-28, TF-P02-135) appends group 33
/// `GreedyRows`: `step_greedy` is `step_rows` with a flag a step and `prefill_greedy` is
/// `prefill_rows` with a flag a chunk, a flagged step or deciding chunk answering the 16-byte
/// greedy pick of its row ([`crate::plugin::repr::GreedyPickRepr`]: the largest value, the
/// lowest index holding it and the count of elements above negative infinity) in place of the
/// row, every seat, row and pick bit for bit the ordinary word's and that row's scan. The
/// capability predicate `greedy-rows` (bit 34) declares it. Its wrapper is appended after
/// `speech_window`, so every earlier offset is unchanged and `PluginTables` grows 1760 -> 1792;
/// ABI 31 is refused by exact equality.
///
/// Version 33 (ADR-0013 amendment of 2026-10-29, TF-P02-135) appends one word to group 33,
/// `verify_greedy`: `verify_rows` with a flag a run, a flagged run's rows answered as
/// [`crate::plugin::repr::GreedyPickRepr`] records in place of rows, every pick the scan of the
/// row `verify_rows` would answer and every seat effect `verify_rows`'. The capability predicate
/// `greedy-verify` (bit 35) makes the word mandatory. `GreedyRowsApi` grows by one pointer, so
/// `PluginTables` grows 1792 -> 1800. It also appends `host_resident_weight_bytes` to
/// `WorkingSetRepr` (32 -> 40 bytes): the part of the weight arena the backend keeps in host
/// memory, zero for a backend that keeps all of it on the device. ABI 32 is refused by exact
/// equality.
///
/// Version 34 (ADR-0013 amendment of 2026-10-31) gives the `reserved` word of
/// [`crate::plugin::repr::SnapshotStoreRepr`] a meaning, renamed `flags`: bit 0
/// (`FLAG_IN_PASS_SNAPSHOTS`) says a seat may be snapshotted at every multiple of the store's grid
/// inside the last prompt pass it ran, so the grid of snapshots can be narrower than the pass. No
/// function, table or size changes. ABI 33 is refused by exact equality.
///
/// Version 35 (ADR-0013 amendment of 2026-11-01, TF-P02-082) appends group 34 `SpeechSynthesis`:
/// `get_voice` says what a loaded voice is ([`crate::plugin::repr::VoiceInfoRepr`]) and
/// `synthesize` writes one request's mono samples ([`crate::plugin::repr::SynthesisRequestRepr`])
/// into caller-owned storage, bounded by `ids x max_frames_per_id x hop` and complete on return. A
/// voice owns no seat; both words take the sealed model and its load context. The capability
/// predicate `speech-synthesis` (bit 36) declares it. Its wrapper is appended after `greedy_rows`,
/// so every earlier offset is unchanged and `PluginTables` grows 1800 -> 1832; ABI 34 is refused by
/// exact equality.
///
/// Version 36 (ADR-0064, TF-P02-135 follow-on) appends group 35 `AsyncStep`: `enqueue_step_rows`
/// and `enqueue_encode_features` accept a batched step or a speech window under a host-chosen
/// `u64` ticket and return at once, `poll_step` answers [`crate::plugin::repr::StepStateRepr`]
/// and `collect_step` waits, writes the rows exactly as the synchronous word would and retires the
/// ticket. At most one word is in flight per seat; inputs are copied at enqueue and outputs are
/// written only by collect. The capability predicate `async-step` (bit 37) declares it, and
/// `ModelArtifactLoadCapabilityRepr` gains `max_in_flight` and `max_in_flight_per_seat` (zero when
/// the group is absent), growing 288 -> 296 bytes. The group's wrapper is appended after
/// `speech_synthesis`, so every earlier offset is unchanged and `PluginTables` grows 1832 -> 1880;
/// ABI 35 is refused by exact equality.
///
/// Version 37 (ADR-0013 amendment of 2026-11-01 on embedding rows, ADR-0065) gives the `reserved`
/// words of the two group 32 representations a meaning, with no size or offset change.
/// [`crate::plugin::repr::CrossRegionRepr`] splits it into `flags` (bit 0 embedding rows, bit 1
/// several windows, bit 2 image windows) and `row_width`, the width of one embedding row;
/// [`crate::plugin::repr::FeatureWindowRepr`] splits it into `flags` (bit 0 image patches),
/// `grid_width` and `grid_height`, so a window can carry one image's patch rows. Zero in every new
/// field is ABI 36's meaning. No function, table or opcode changes. ABI 36 is refused by exact
/// equality.
///
/// Version 38 (ADR-0013 amendment of 2026-11-01 on tower attachment, ADR-0065) appends group 36
/// `TowerAttachment`: `attach_tower` (id 520, bridge opcode 113) pairs a vision tower model with a
/// text model slot for slot, shaped exactly like `attach_drafter` (two seat contexts, `slot == 0`,
/// two distinct models; a null tower model detaches), so text seat `s` reads in place the image
/// rows `encode_features` left in tower seat `s`. The capability predicate `tower-attachment`
/// (bit 38) declares it; the group is present over `model-artifact-load`, `model-execution-state`,
/// `speech-window` and `tower-attachment`. Its wrapper is appended after `async_step`, so every
/// earlier offset is unchanged and `PluginTables` grows 1880 -> 1904; ABI 37 is refused by exact
/// equality.
///
/// Version 39 (ADR-0013 amendment of 2026-11-01 on shared graph weights, ADR-0045) appends group 37
/// `SharedGraphWeights`: `share_graph_weights` (id 530, bridge opcode 114) makes a graph load that
/// has written nothing hold a reference on the weights span of a sealed graph model of the same
/// device whose manifest span root hash is equal, so several loads of one graph file (one a length
/// bucket) keep the weights once. The capability predicate `shared-graph-weights` (bit 39) declares
/// it; the group is present over `tensor-graph` and `shared-graph-weights`. Its wrapper is appended
/// after `tower_attachment`, so every earlier offset is unchanged and `PluginTables` grows 1904 ->
/// 1928; ABI 38 is refused by exact equality.
///
/// Version 40 (ADR-0066, mixture-of-experts text models) appends the `moe` block of eight words to the
/// model shape (`ModelShapeRepr` grows 144 -> 208 bytes; the
/// load snapshot that embeds it grows 776 -> 840): `moe_present`, `expert_count`, `top_k`,
/// `expert_width`, `shared_experts`, `shared_width`, `moe_layers` and a reserved word, all zero for a
/// model without a routed feed-forward. No word, table or offset other than the shape's changes; ABI 39
/// is refused by exact equality.
///
/// Version 41 (ADR-0013 amendment of 2026-11-03 on the seat lifecycle, ADR-0067 step 3) appends group
/// 38 `SeatLifecycle`: `acquire_seat` (id 540, bridge opcode 115) takes a seat id and its
/// per-sequence resources from the workspace's pools and answers a `SeatAcquireRepr` (the id, or `OK`
/// with the code of the pool that could not give and nothing taken), `retire_seat` (541, opcode
/// 116) gives them all back, and `get_seat_supply` (542, opcode 117) answers a `SeatSupplyRepr` (the
/// seats that can be taken now, the bound of the id range, the bytes a seat costs). The capability
/// predicate `seat-lifecycle` (bit 40) declares it; the group is present over `model-artifact-load`,
/// `model-execution-state` and `seat-lifecycle`. Its wrapper is appended after `shared_graph_weights`,
/// so every earlier offset is unchanged and `PluginTables` grows 1928 -> 1968; ABI 40 is refused by
/// exact equality. The workspace policy's `seats` becomes the upper bound of the id range.
///
/// Version 42 (ADR-0013 amendment of 2026-11-04 on the refusal reason) appends group 39
/// `RefusalReason`: `get_refusal_reason` (id 550, bridge opcode 118) answers, for a device handle, a
/// `RefusalReasonRepr` (272 bytes: a closed code, a detail length and at most 256 bytes of UTF-8
/// text) naming why the last load, open or execution on that device was refused, so the host can
/// print it and return it to the client; one record per device, overwritten by the next refusal,
/// nothing allocated on the refusal path. The capability predicate `refusal-reason` (bit 41)
/// declares it; the group is present over `refusal-reason` alone. Its wrapper is appended after
/// `seat_lifecycle`, so every earlier offset is unchanged and `PluginTables` grows 1968 -> 1992; ABI
/// 41 is refused by exact equality. A backend that does not declare it refuses with the bare status
/// as before.
///
/// Version 43 (ADR-0013 amendment of 2026-11-04 on the speech batch) appends group 40
/// `SpeechBatch`: `synthesize_rows` (id 560, bridge opcode 119) runs up to 16 independent requests
/// of one loaded voice in one call, each into its own destination with its own `SynthesisAnswerRepr`
/// (16 bytes: the samples written and the status the single word would have answered), every row
/// bit for bit the single `synthesize`'s answer. The capability predicate `speech-batch` (bit 42)
/// declares it, beside `speech-synthesis`. Its wrapper is appended after `refusal_reason`, so every
/// earlier offset is unchanged and `PluginTables` grows 1992 -> 2016; ABI 42 is refused by exact
/// equality. A backend that does not declare it keeps the single word and the host uses that.
///
/// Version 44 (ADR-0013 amendment of 2026-11-06 on chained greedy steps) appends group 41
/// `ChainedGreedy`: `enqueue_step_greedy` (id 570, bridge opcode 120) and `collect_step_greedy`
/// (id 571, opcode 121). A step may take its input token from the pick the same seat's previous
/// step wrote on the device, so a seat may hold two live greedy tickets. The capability predicate
/// `chained-greedy` (bit 43) declares it beside `async-step` and `greedy-rows`. Its wrapper is
/// appended after `speech_batch`, so every earlier offset is unchanged and `PluginTables` grows
/// 2016 -> 2048; ABI 43 is refused by exact equality.
///
/// Version 45 (ADR-0013 amendment of 2026-11-10 on the sampled rows) appends group 42
/// `SampledRows`: `step_sampled` (id 580, bridge opcode 122) and `verify_sampled` (id 581, opcode
/// 123), `step_rows` and `verify_rows` with a kind an entry, each entry answering its row, its
/// greedy pick or its sampled pick (`SampledPickRepr::of_row` under the entry's
/// `SamplingParamsRepr`). The capability predicate `sampled-rows` (bit 44) declares it beside
/// `greedy-rows` and `greedy-verify`. Its wrapper is appended after `chained_greedy`, so every
/// earlier offset is unchanged and `PluginTables` grows 2048 -> 2080; ABI 44 is refused by exact
/// equality.
///
/// Version 46 (ADR-0013 amendment of 2026-11-10 on speculative sampling on speculative rejection sampling) appends two
/// words to group 42 `SampledRows`: `verify_speculative` (id 582, bridge opcode 124), a verify run
/// of kind `3` judging each draft token against its row by rejection sampling
/// (`SpeculativePickRepr::of_row` over the proposal's `DraftProposalRepr`), and `draft_sampled`
/// (id 583, opcode 125), the drafter's proposals drawn from its candidates. The capability
/// predicate `speculative-sampling` (bit 45) makes both mandatory and is declared only beside
/// `sampled-rows`, `speculative-verify` and `speculative-draft`. Group 42's table grows 24 -> 40
/// bytes and its wrapper, the last, 32 -> 48, so `PluginTables` grows 2080 -> 2096 and every
/// offset is unchanged; ABI 45 is refused by exact equality.
///
/// Version 47 (ADR-0013 amendment of 2026-11-12 on unit tiers, ADR-0068 section 13) serves a model
/// whose weights are placed by unit. `ModelShapeRepr` appends a `stream` block of sixteen words
/// (`StreamShapeRepr`: the residual stream's branches and rank, the sparse attention's indexer,
/// the n-gram table and its convolution, the drafter's layers; all zero for every model without
/// one) and the routed block's reserved word becomes `shared_gate`, so the shape grows 208 -> 336
/// bytes and the load snapshot 840 -> 968. Group 19 appends `plan_unit_tiers` (id 353, bridge
/// opcode 126), `set_unit_homes` (354, 127) and `get_unit_tiers` (355, 128), mandatory under the
/// capability predicate `unit-tiers` (bit 46), declared only beside `weight-streaming`. Group 19's
/// table grows 32 -> 56 bytes, so every later wrapper moves 24 bytes and `PluginTables` grows
/// 2096 -> 2120; ABI 46 is refused by exact equality.
///
/// Version 48 (ADR-0013 amendment of 2026-11-13 on the prompt's end in a prefill chunk) appends
/// `prompt_end: u64` to `PrefillChunkRepr`, the absolute position one past the chunk's prompt's last
/// token, so a backend's drafter leaves out the context capture of chunks its window will not hold
/// when the prompt ends. `PrefillChunkRepr` grows 40 -> 48 bytes; both sides admit
/// `prompt_end >= first_position + len`, equal for a deciding chunk, before any effect. No table,
/// function id, opcode, predicate or conformance check is added; ABI 47 is refused by exact
/// equality.
///
/// Version 49 (ADR-0013 amendment of 2026-11-14 on seat images) appends group 43 `SeatImage`:
/// `export_seat` (id 590, bridge opcode 129), `import_seat` (591, 130) and `get_seat_image_limits`
/// (592, 131), a seat's context for the positions `[start, start + len)` (key/value blocks, the
/// recurrent state page, an optional drafter section) read out in windows straight from the seat
/// and written back into an acquired seat standing at `start`, with `SeatImageRepr` (120 bytes),
/// `SeatImageAnswerRepr` (24) and `SeatImageLimitsRepr` (48). The capability predicate
/// `seat-image` (bit 47) makes the three words mandatory and is declared only beside
/// `seat-lifecycle` and `prefix-transfer`. Its wrapper is appended after `sampled_rows`, so every
/// earlier offset is unchanged and `PluginTables` grows 2120 -> 2160; ABI 48 is refused by exact
/// equality.
///
/// Version 50 (ADR-0013 amendment of 2026-11-14 on the one-budget pool) adds the pool kind
/// `WorkspacePolicyRepr::POOL_ONE_BUDGET` (4: `pool_value` is `P`, one byte budget for KV blocks, recurrent states, verify
/// records, rings and snapshot records, and `seats` the id bound) and the capability predicate `one-budget-pool` (bit 48),
/// which carries no word and is declared only beside `seat-lifecycle` and `compute-precision`, the plan role `pool-accounting`
/// (18) and the trailing field `WorkingSetRepr::host_held_bytes` (the host bytes of a workspace beyond its weights; the
/// report grows 40 -> 48 bytes). `PluginTables` stays 2160 bytes; ABI 49 is refused by exact equality.
///
/// Version 51 (ADR-0013 amendment of 2026-11-16, the memory contract's C6) appends the working set's fixed parts to
/// `WorkingSetRepr` (48 -> 88 bytes): `pass_scratch_bytes`, `graph_bytes`, `code_bytes` and `exchange_bytes`, which together
/// never pass `budgeted` (`admit` refuses them past it), and `weights_prepared_bytes`, a second weight layout sized at the
/// load and outside that rule. No word, offset, predicate or table size changes; ABI 50 is refused by exact equality.
///
/// Version 52 (ADR-0050 amendment of 2026-11-16, a model's account cap) gives the plan role `pool-accounting` (18) a second
/// meaningful parameter: `parameters[1]` the most bytes the model's own account of the device's one budget may hold (a
/// model's `@budget`; zero for none). No layout changes; ABI 51 is refused by exact equality.
///
/// Version 53 (ADR-0013 amendment of 2026-11-16, the seat pin) appends `pin_seat` (id 543, opcode 132) to group 38's
/// table (32 -> 40 bytes), mandatory under the predicate `seat-pin` (bit 49, declared only beside `seat-lifecycle`) and
/// null without it: a pinned seat's blocks move only when nothing unpinned can, advisory and without effect on any bit.
/// Every wrapper after group 38 moves by 8 and `PluginTables` grows 2160 -> 2168; ABI 52 is refused by exact equality.
///
/// Version 54 (ADR-0013 amendment of 2026-11-17 on asynchronous prefix transfers) appends group 44 `PrefixTransferAsync`:
/// `register_region` and `unregister_region`, four enqueue words (a group 30 handle's export and import, a group 43 seat
/// range's export and import) over segments of registered host regions under a ticket, `poll_transfer`, `cancel_transfer`,
/// `collect_transfer` and `get_transfer_async_limits` (ids 600-609), mandatory under the predicate `prefix-transfer-async`
/// (bit 50, declared only beside `prefix-transfer`; the seat words under `seat-image` too) and declared absent by worker
/// hosting. `PluginTables` grows by the group's wrapper; ABI 53 is refused by exact equality.
///
/// Version 55 (ADR-0013 amendment of 2026-11-17 on windowed asynchronous exports) lets group 44's two exports move a window
/// of their image (an aligned `offset` past zero, the segments' bytes at most the image's rest, `image_bytes` the whole):
/// a prefix handle's windows stand alone, each recomputed from the held handle; a seat's windows form a chain, a window at
/// offset zero short of the whole opening the seat's export hold and every later one starting where the previous ended,
/// the hold ending at the collect of the window reaching the end, of a failed or cancelled window, or at a release, retire
/// or truncate of the seat between windows; imports stay whole. `TransferAnswerRepr` appends the window's `offset` and
/// `length` (40 -> 56 bytes) and a poll's bytes moved count the window's. `PluginTables` is unchanged; ABI 54 is refused by
/// exact equality.
///
/// Version 56 (ADR-0013 amendment of 2026-11-17, the seat spill and the stage working set) appends `spill_seat` (id 544,
/// opcode 133) to group 38's table (40 -> 48 bytes), mandatory under the predicate `seat-spill` (bit 51, declared only
/// beside `seat-lifecycle` and `one-budget-pool`): up to a number of a seat's oldest unshared blocks into its model's host
/// store, the freed card room back to the card's ledger, answering the blocks moved; and `plan_stage_working_set` (id 392,
/// opcode 134) to group 23's (24 -> 32 bytes), mandatory under `stage-working-set` (bit 52, declared only beside
/// `device-span` and `compute-precision`): before any load, each stage's working set of a span by layers, ABI 51's parts.
/// Every wrapper after group 23 moves by 8, after group 38 by 16, and `PluginTables` grows 2264 -> 2280; ABI 55 is refused
/// by exact equality.
///
/// Version 57 (ADR-0013 amendment of 2026-11-18, the working set beside its manifest) gives `plan_working_set_bytes`
/// (group 24) and `plan_stage_working_set` (group 23) the model's manifest as an `ArtifactRepr` after the shape pointer
/// (`ArtifactRepr::NULL` prices from the shape, as before), admitted on both sides (none, or a manifest of at most 64 MiB
/// under a canonical address) and verified by the callee against its bytes (`INVALID` on a mismatch); the bridge carries
/// the bytes in the request. `WorkingSetRepr` appends `device_weight_bytes` (88 -> 96 bytes): the weights as the backend
/// uploads them to the device under the plan, zero for the manifest's arena; the host fences an answer past the device's
/// own memory. No predicate, id, opcode or table size changes (`PluginTables` 2280 bytes); ABI 56 is refused by exact
/// equality.
///
/// Version 58 (ADR-0013 amendment of 2026-11-18, the working set beside its resident metadata) gives both working-set
/// words the model's encoded resident metadata as a second `ArtifactRepr`, right after the manifest's
/// (`ArtifactRepr::NULL` for none): the geometry the manifest does not carry. Both sides admit it (none, or nonempty, at
/// most the codec's 4 MiB, under a canonical address, and never beside no manifest); the callee holds its bytes to its
/// address (`ffi::read_working_set_artifacts`) and that address to the one the manifest's resident-metadata section
/// names (the codec's `metadata_named_by`, which every backend calls; `INVALID` otherwise); the bridge
/// carries the bytes in the request. No predicate, id, opcode, representation or table size changes (`PluginTables` 2280
/// bytes); ABI 57 is refused by exact equality.
///
/// Version 59 (ADR-0013 amendment of 2026-11-18, the prefix spill) appends `spill_prefix` (id 444, opcode 135) to group
/// 28's table (40 -> 48 bytes), mandatory under the predicate `prefix-spill` (bit 53, declared only beside
/// `cache-sharing` and `one-budget-pool`): up to a number of a cached prefix's blocks no seat maps moved into its model's
/// host store, asynchronously, answering the blocks planned (zero for a foreign or absent handle). Every wrapper after
/// group 28 moves by 8 and `PluginTables` grows 2280 -> 2288; ABI 58 is refused by exact equality.
///
/// Version 60 (ADR-0013 amendment of 2026-11-18 on windowed asynchronous imports, the AMD backend's shape) lets group 44's
/// two imports come in a chain of windows where the model's limits say so: `TransferAsyncLimitsRepr` appends
/// `max_import_windows_per_seat` (56 -> 64 bytes; zero for whole imports only, else at most `max_in_flight`). The window
/// at offset zero holds the whole image header and opens the chain (the backend admits the image, splits it between the
/// card and its host store once, makes room and maps everything there; a room short is an ordinary `BUSY` with nothing
/// taken); each later window starts where the previous ended, its offset and end at the alignment but at the image's end,
/// `image_bytes` the same; up to `max_import_windows_per_seat` disjoint windows in flight a seat, collected in order; the
/// seat stands at the image's positions at the last window's collect. A gap, a reorder or another image is refused with
/// no effect and the chain stands; a cancel, a failed window, or a release, retire or truncate between windows gives the
/// seat back empty. `PluginTables` is unchanged (2288 bytes); ABI 59 is refused by exact equality.
///
/// Version 61 (ADR-0013 amendment of 2026-11-18 on the placement report's store figures, settled with the AMD backend)
/// appends `store_blocks` and `store_free` to group 18's `PlacementReportRepr` (88 -> 104 bytes): the blocks of the
/// model's host key/value store and those of them nothing occupies now, zero for both with no store; `blocks` and `free`
/// stay the card's, the capacity's `pool_blocks` the card's and the store's. Both sides admit `store_free <=
/// store_blocks` and an answer past it fences. `PluginTables` is unchanged (2288 bytes); ABI 60 is refused by exact
/// equality.
///
/// Version 62 (ADR-0013 amendment of 2026-11-19 on the placement report's leaving figure, the AMD coordinator's decision)
/// appends `leaving` to group 18's `PlacementReportRepr` (104 -> 112 bytes): the card blocks of the spill jobs the host's
/// own words asked for room (`spill_prefix`, `spill_seat`), planned and not yet committed, failed or voided, never a
/// seat's spill for its own next step, zero for a backend whose spills land inside the word. Both sides
/// admit `leaving <= blocks` and an answer past it fences. The host reads a spill's landing from it and infers none.
/// `PluginTables` is unchanged (2288 bytes); ABI 61 is refused by exact equality.
///
/// Version 63 (ADR-0013 amendment of 2026-11-20 on the snapshot store's promise of exact cuts, the AMD coordinator's
/// decision after the review of `4b366670c`) gives `SnapshotStoreRepr::flags` a second bit, `FLAG_STANDING_CUT_EXACT`
/// (2): for this load, a prompt cut at any multiple of the store's grid answers the uncut prompt's bits, row for row,
/// proven by a permanent test of the backend (cut at the chunk grid against cut at the last grid point under the
/// prompt's end, the tail its own pass, alone and in a batch). Admitted on both sides only with a grid of whole
/// sixteen-position blocks; legal beside the in-pass bit; any other bit is refused as before. A host ends a prompt's
/// last chunk on the grid only under it; a grid finer than the pass stated without it promises nothing. No layout,
/// word, predicate or table size changes (`PluginTables` 2288 bytes); ABI 62 is refused by exact equality.
///
/// Version 64 (ADR-0050 amendment of 2026-11-21, the device ceiling's room) gives the plan role `pool-accounting` (18) a third
/// meaningful parameter: `parameters[2]` the most bytes the model's load may hold on its device outside its one budget `P`
/// (what the host's device ceiling leaves it there; zero for none stated), so a backend that sizes an optimisation at its
/// own measured room (the CPU's prepared Q8 tiles) holds it to the operator's ceiling too. No layout changes; ABI 63 is
/// refused by exact equality.
///
/// Version 65 (ADR-0013 amendment of 2026-11-21 on the decode-row mark, the coordinator's shape (a) of the NVIDIA prompt
/// delta rule's design note) makes `PrefillChunkRepr::decides` a flags word: bit 0 (`PREFILL_CHUNK_DECIDES`) the deciding
/// chunk as before, bit 1 (`PREFILL_CHUNK_DECODE_ROW`) a one-token deciding chunk that is a decode step of its seat (a
/// mixed round's decode row) rather than its prompt's last token; the mark is admitted only on a deciding chunk of one
/// token and any other bit is refused, on both sides and across the worker bridge. Every reader of the deciding bit masks
/// to bit 0. No layout, word, predicate or table size changes (`PluginTables` 2288 bytes); ABI 64 is refused by exact
/// equality.
///
/// Version 66 (ADR-0013 amendment of 2026-11-22 on the disk directory, ADR-0050 amendment of the same date on the
/// `kv-disk-store` role, ADR-0069 B2) lets a backend keep a key/value disk tier: plan role 21 `kv-disk-store` (`NATIVE`,
/// `parameters[0]` the disk bytes, never zero, absent where there is no disk tier) and the optional group 46
/// `DiskDirectory` (predicate `disk-directory`, bit 54, declared only beside `model-artifact-load`) with one word,
/// `set_disk_directory` (id 620, bridge opcode 136), the directory a load's own unnamed disk files are made in, set
/// between its begin and its first write, once. Group 45 stays reserved for `SegmentedPrefill`. `PluginTables` grows
/// 2288 -> 2312; conformance check 56 `disk-directory-follows-declaration` (56 checks), 136 opcodes; ABI 65 is refused
/// by exact equality.
///
/// Version 67 (ADR-0013 amendment of 2026-12-01 on graph calls in flight) lets the device run one graph call while the
/// host answers and stages the next: the optional group 47 `TensorGraphAsync` (predicate `tensor-graph-async`, bit 55,
/// declared only beside `model-artifact-load` and `tensor-graph`) with `enqueue_graph`, `poll_graph` and `collect_graph`
/// (ids 630 to 632), a group 21 call on its own set of seats under a ticket, at most two in flight on a backend
/// (`GRAPH_MAX_IN_FLIGHT`). No bridge opcode: a worker-hosted plugin declares the group absent. `PluginTables` grows
/// 2312 -> 2352; conformance checks 57 `tensor-graph-async-follows-declaration` and 58
/// `tensor-graph-async-answers-the-run` (58 checks), 136 opcodes; ABI 66 is refused by exact equality.
///
/// Version 68 (ADR-0013 amendment of 2026-12-01 on the first position, ADR-0043 amendment of the same date on the
/// post-norm cross-encoder) gives the encode word a fourth output code, `ENCODE_OUTPUT_FIRST_HIDDEN` (4): the first
/// position's final hidden state, one destination of the model's hidden width, `select` empty, behind the predicate
/// `model-encode-first` (bit 56, declared only beside `model-encode`). A backend that does not declare it refuses the
/// code `UNSUPPORTED` before any work; check 26 holds the code to its predicate by the mean's rule. No layout, word,
/// group, opcode or table size changes (`PluginTables` 2352 bytes, 58 checks, 136 opcodes); ABI 67 is refused by exact
/// equality.
///
/// Version 69 (ADR-0013 amendment of 2026-12-02 on the graph arena after the plan, the coordinator's shape (a) of
/// ADR-0050's activation storage) gives group 24's `set_precision_plan` a fifth argument, `*mut u64`: the arena a seat
/// takes under the plan. For a graph load it is the bytes one seat's activation arena takes as the plan placed it, never
/// zero, `begin_graph_load`'s `arena_bytes_per_seat` where the plan changed nothing (a half-stored graph's is smaller);
/// for any other load it is zero. The host charges a graph's account by it rather than by the begin's figure, and an
/// answer that breaks either rule fences, on both sides and across the worker bridge (whose reply carries it after the
/// roles). No table size, group, opcode or check changes (`PluginTables` 2352 bytes, 58 checks, 136 opcodes); ABI 68 is
/// refused by exact equality.
///
/// Version 70 (ADR-0013 amendment of 2026-12-04 on chained sampled picks) appends `enqueue_step_picks` (id 572) and
/// `collect_step_picks` (id 573) to group 41's table (24 -> 40 bytes), mandatory under the predicate `chained-sampled`
/// (bit 57, declared only beside `chained-greedy` and `sampled-rows`) and null without it: a chained step of kind `1`
/// answering its greedy pick or of kind `2` its sampled pick under its own `SamplingParamsRepr` (all zero beside kind
/// `1`; beside kind `2` admitted against the vocabulary, its position the draw's counter), a `PREVIOUS_PICK` step reading
/// whichever pick its seat's previous chained step wrote, every pick bit for bit `step_sampled`'s, the records collected
/// in step order within each kind, a ticket collected only by the word that matches its enqueue's (the other is
/// `INVALID`), and a model whose engine draws no chained sampled pick answering `BUSY` with the record
/// `CHAINED_PICKS_ABSENT`, which the host latches per model. No bridge opcode: a worker-hosted plugin declares the predicate absent. Every wrapper
/// after group 41 moves by 16 and `PluginTables` grows 2352 -> 2368; conformance check 59
/// `chained-sampled-follows-declaration` (59 checks), 136 opcodes; ABI 69 is refused by exact equality.
///
/// Version 71 (ADR-0013 amendment of 2026-12-04 on the sampled soft-cap; ADR-0016 amendment of 2026-12-02, decision 8)
/// turns `SamplingParamsRepr`'s reserved word at offset 12 into `soft_cap`, a binary32 model parameter: positive zero is
/// no cap, otherwise a finite number above zero (`SamplingParamsDefect::SoftCap` refuses any other value), and every
/// pick definition (`SampledPickRepr::of_row`, `SpeculativePickRepr::of_row`) reads a capped row through
/// `tenta_numerics::tenta_soft_cap`. The predicate `sampled-soft-cap` (bit 58, declared only beside `sampled-rows`,
/// gating no group) says the device's picks apply it; a plugin that declares it absent refuses a capped record and the
/// host hands it none. No table size, group, opcode or check changes (`PluginTables` 2368 bytes, 59 checks, 136
/// opcodes); the worker bridge carries the field as it carried the word; ABI 70 is refused by exact equality.
///
/// Version 72 (ADR-0013 amendment of 2026-12-04 on the prompt chunk run) appends the optional group 48 `PromptChunkRun`
/// (predicate `prompt-chunk-run`, bit 59, declared only beside `batched-prefill`) with one word, `prefill_chunk_run`
/// (id 640): one seat's consecutive prompt chunks in group 31's representation, each bit for bit the `prefill_rows` call
/// of that one chunk after the ones before it; its out parameter is the chunks written whole, on every answer past
/// admission. Group 45 stays reserved for the layer-cut prompt pass. No bridge opcode: a worker-hosted plugin declares
/// the group absent. `PluginTables` grows 2368 -> 2392; conformance checks 60 `prompt-chunk-run-follows-declaration`
/// and 61 `prompt-chunk-run-answers-the-chunks` (61 checks), 136 opcodes; ABI 71 is refused by exact equality.
///
/// Version 73 (ADR-0013 amendment of 2026-12-05 on handles at their own end) adds the predicate `prefix-at-own-end`
/// (bit 60, declared only beside `cache-sharing`, gating no group): a device that holds a windowed lane as a ring keeps of
/// it, in a group 28 handle, only the blocks the handle's own end reads, so the handle attaches only at that end. The host
/// takes a tree of snapshots' rule for such a model (ADR-0053 decisions 4 and 5: publication when the chunk ending there
/// lands, a lookup at a handle's end, a publication only where a prompt seen will attach it) from this predicate or from
/// group 29, one rule with two sources; the snapshot store's page budget stays group 29's alone. No table size, group,
/// opcode or check changes (`PluginTables` 2392 bytes, 61 checks, 136 opcodes); the worker bridge carries the bit in the
/// capability word it carries; ABI 72 is refused by exact equality.
///
/// Version 74 (ADR-0013 amendment of 2026-12-05 on a pool's reach) appends `KvBlockBytesRepr::most_pool_bytes` (64 -> 72
/// bytes): the most bytes a pool of the shape can reach at the encoding pair, zero for no bound. A host prices a pool no
/// larger, as a declared position count caps it, so the room past the reach stays the card's other accounts'; the report
/// is refused where a reach is short of one block over the cache layers. AMD answers its table's 2^17 blocks at a table
/// block's bytes (a Gemma 4 pool's block is one lane's); every other backend answers zero. The worker bridge carries the
/// word. No table size, group, opcode or check changes (`PluginTables` 2392 bytes, 61 checks, 136 opcodes); ABI 73 is
/// refused by exact equality.
///
/// Version 75 (ADR-0013 amendment of 2026-12-06 on a shape's layer kinds) appends `ModelShapeRepr::kv_layout`, a
/// `KvLayoutRepr` of fourteen words (336 -> 448 bytes; the load snapshot 968 -> 1080): `tenta_core_types::KvLayout` as
/// it crosses, the owning layers, a bitmap of the windowed layers and the two attention kinds' widths, rotated pairs and
/// windows; all zero for every model whose layers own keys and values of one width. A Gemma 4 load carries it, so a
/// tensor group's residency can cut a layer by its own kind. A present block is admitted by `KvLayout::new`'s rule with
/// no bit past the layers and its widest kind equal to the shape's `kv_heads` and `head_dim`, refused before any effect
/// on both sides; `ModelShapeRepr::is_exactly` compares it. The worker bridge carries the block. Conformance check 62
/// `shape-layer-kinds-are-admitted` (62 checks); no table size, group or opcode changes (`PluginTables` 2392 bytes, 136
/// opcodes); ABI 74 is refused by exact equality.
///
/// Version 76 (ADR-0013 amendment of 2026-12-08 on lent regions) appends the optional group 49 `RegionLending`
/// (predicate `region-lending`, bit 61, declared only beside `prefix-transfer-async`) with one word, `lend_region`
/// (id 650): the backend allocates a group 44 region of memory the system's reclaim never takes, mapped into every card
/// of the model, and answers a `LentRegionRepr` (its id, the host address of its first byte, its bytes); group 44's
/// `unregister_region` gives it back, and a backend never frees one on its own. The host lends its move pool so where the
/// group is present and registers its own pages elsewhere. No bridge opcode: a worker-hosted plugin declares the group
/// absent. `PluginTables` grows 2392 -> 2416; conformance check 63 `region-lending-follows-declaration` (63 checks), 136
/// opcodes; ABI 75 is refused by exact equality.
///
/// Version 77 (ADR-0013 amendment of 2026-12-08 on a seat's prompt word) gives `SeatReservationRepr`'s reserved word a
/// meaning, `prompt_word`: the rows of the seat's prompt word a granted promise was made for, zero for no word of the
/// seat's own (the composition's chunk) and on every refusal (a refusal with a word is refused as malformed). A device
/// whose pool offers its seats several prompt words (NVIDIA's Gemma 4 rings on one card, the plan's `prompt-pass` naming
/// its widest in `parameters[2]`, ADR-0050 amendment of 2026-12-08) seats a request at the widest whose promise its pool
/// gives at that moment and answers it; the host cuts that request's prompt into chunks of it. Every other device answers
/// zero, its behaviour unchanged. The worker bridge carries the word as it carried the reserved one. No table size, group,
/// opcode or check changes (`PluginTables` 2416 bytes, 63 checks, 136 opcodes); ABI 76 is refused by exact equality.
///
/// Version 78 (ADR-0013 amendment of 2026-12-08 on step side rows) appends the optional group 50 `StepSideRows`
/// (predicate `step-side-rows`, bit 62, declared only beside `model-step-rows`, by a backend that serves schedule class 5)
/// with one word, `stage_side_rows` (id 660): for every row of the next row-carrying step word on the workspace, keyed by
/// its slot, token and position, the bytes the host gathered for it (a `StepSideRowsRepr`, 48 bytes: a routed-stream
/// model's n-gram table rows, `heads · row_bytes` a row, at most 64 MiB). The worker bridge carries it (opcode 137).
/// `PluginTables` grows 2416 -> 2440; conformance check 64 `step-side-rows-follow-declaration` (64 checks), 137 opcodes;
/// ABI 77 is refused by exact equality.
///
/// Version 79 (ADR-0013 amendment of 2026-12-10 on side rows behind a step in flight) appends to group 50 the word
/// `stage_side_rows_behind` (id 661) under the predicate `side-rows-behind` (bit 63, declared only beside
/// `step-side-rows` and `chained-greedy`): a chained call of a model whose steps read side rows may read its tokens from
/// the previous picks (`PREVIOUS_PICK`), its pass waiting on the device before the first layer that reads side rows until
/// the host stages them behind it, keyed by the picks it collected. `StepSideRowsApi` grows 16 -> 24 and its wrapper
/// 24 -> 32, so `PluginTables` grows 2440 -> 2448; conformance check 65 `side-rows-behind-follow-declaration` (65 checks);
/// the worker bridge declares the predicate absent (137 opcodes); ABI 78 is refused by exact equality.
///
/// Version 80 (ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its layers, the owner's group 45 of 2026-11-21 as
/// flags of the word that runs the pass) gives bits 16 to 31 of `PrefillChunkRepr::decides` to the call's cut budget in
/// milliseconds: a `prefill_rows` carrying one *permits* the backend to stop its pass at a layer's end after about that
/// long, answering the ordinary `BUSY` recorded `OTHER` `a step is in flight: a-prompt-pass-cut` with nothing committed,
/// and the same call goes on with the pass where it stopped, every row bit for bit the uncut pass's. One budget a call,
/// none on a decode row or a `prefill_chunk_run`. No layout, group, predicate, check or opcode changes (the worker bridge
/// sends no budget); ABI 79 is refused by exact equality.
///
/// Version 81 (ADR-0013 amendment of 2026-12-11 on a handle's weight beside a live ring) changes what group 28's
/// `PrefixHoldingRepr::handle_freeable` counts on a pool of rings (a device that declares `prefix-at-own-end`): the
/// card's room a drop of the handle gives back, the blocks it is the last holder of *and* what each live ring's take of
/// the card shrinks by once the handle no longer holds the head blocks it shares with that ring alone, no more than the
/// ring still drops (`tenta_cache::capacity::BlockTable::prefix_room_given`). A live seat's own published prompt, held
/// beside its rings, weighs the room it pins, so a short seating drops it at once where it weighed nothing. Every other
/// pool answers the last-held count as before. No layout, word, group, predicate, check or opcode changes; ABI 80 is
/// refused by exact equality.
///
/// Version 82 (ADR-0013 amendment of 2026-12-11 on a packed call's cut) gives ABI 80's cut budget its meaning on a
/// `prefill_rows` of several prompt chunks (group 31's packed call): the backend may stop the call's one pass of every
/// chunk at a layer's end and answer the ordinary `BUSY` recorded `a step is in flight: a-prompt-pass-cut`, nothing
/// committed for any of its seats, and the same call (the same chunks in the same order) goes on with the pass, every row
/// and every seat's record bit for bit the uncut pass's; any other word naming one of its seats, and any other call,
/// gives the cut up. A backend that does not cut a packed call runs it whole and answers as before, so a host offers the
/// budget on such a call to every backend. No layout, group, predicate, check or opcode changes; ABI 81 is refused by
/// exact equality.
///
/// Version 83 (ADR-0013 amendment of 2026-12-12 on a group's placement beside its resident metadata) gives group 25's
/// `get_tensor_placement` the model's encoded resident metadata as a second `*const ArtifactRepr`, right after the
/// manifest's, as ABI 58 gave it to the working-set words: `ArtifactRepr::NULL` for none, held to the manifest's resident
/// metadata section by the codec's `metadata_named_by` on the callee's side. A backend whose engine re-lays the arena it
/// was written (AMD's routed stream) prices each rank from the plan the metadata cuts. The bridge carries the metadata
/// after the manifest. No layout, group, predicate, check count or opcode changes; ABI 82 is refused by exact equality.
///
/// Version 84 (ADR-0013 amendment of 2026-12-15 on a verify call's rows) appends to group 22 the word `verify_call_rows`
/// (id 384), mandatory with the group: the most rows one verify call of a model takes, zero the default 64
/// (`SPECULATIVE_VERIFY_DEFAULT_ROWS`, ABI 20's bound, by name), any other answer from 64 to 128
/// (`SPECULATIVE_VERIFY_MOST_ROWS`, the pass ceiling) and anything else a broken bound that fences. The host asks it once
/// a model and holds `verify_rows`, `verify_greedy`, `verify_sampled`, `verify_speculative` and `commit_verified` to it
/// on both sides before crossing; a verify row's bits stay its plain step's at every width. The worker bridge carries the
/// word (opcode 138) and holds a worker-hosted model to the default, whose replies its frame bounds.
/// `SpeculativeVerifyApi` grows 40 -> 48 and its wrapper 48 -> 56, so `PluginTables` grows 2448 -> 2456 and every group
/// after 22 moves by 8; conformance check 66 `verify-call-rows-follow-declaration` (66 checks), 138 opcodes; ABI 83 is
/// refused by exact equality.
///
/// Version 85 (ADR-0013 amendment of 2026-12-17 on suppressed words) appends to `ModelShapeRepr` the block `suppressed`
/// (`SuppressedTokensRepr`: a count, a reserved word and sixteen ids, 72 bytes at offset 448): the words no pick of the
/// model ever answers, read from the file's own `tokenizer.ggml.suppress_tokens` (a release's `suppress_tokens`), none
/// for a file without the key. Admitted on both sides before any effect: at most sixteen, the reserved word zero, every
/// word past the count zero, the words ascending and distinct, each below the vocabulary. A device writes those elements
/// of every row its head computes to negative infinity before any pick, cap or copy (a NaN kept on the Apple GPU and the
/// CPU), so every greedy, chained, sampled and speculative pick, on the card or on the host over a row that crossed,
/// reads the masked row, as llama.cpp's logit bias does. `ModelShapeRepr` grows 448 -> 520 and the load snapshot 1080 ->
/// 1152; the bridge carries the block; conformance check 67 `shape-suppressed-tokens-are-admitted` (67 checks), 138
/// opcodes; ABI 84 is refused by exact equality.
///
/// Version 86 (ADR-0013 amendment of 2026-12-17 on a seat let go) appends to group 22 the word `let_go_drafting`
/// (id 385), mandatory with the group: the host's gate let the request on a seat go, so it asks no draft for it again in
/// that request, and the device stops feeding the seat's rows to its drafter, lets the seat's context go and keeps no
/// rule of a seat that may draft for it (a chained step held back, a chain broken once a draft block) from that call, not
/// after its own idle count; `OK` with no effect where no drafter is attached, a step in flight let go at the next pass
/// boundary. Admitted as a seat word, a live ticket on the seat refusing nothing. `SpeculativeVerifyApi` grows 48 -> 56
/// and its wrapper 56 -> 64, so `PluginTables` grows 2456 -> 2464 and every group after 22 moves by 8; the bridge carries
/// the word (opcode 139); conformance check 68 `let-go-drafting-is-admitted` (68 checks), 139 opcodes; ABI 85 is refused
/// by exact equality.
///
/// Version 87 (ADR-0013 amendment of 2026-12-17 on speech patches, ADR-0071) makes two changes. The capability
/// predicates grow to 128 bits: `CapabilityBlobRepr` gains `predicates_high` after `predicates` (bits 64 to 127, 24 -> 32
/// bytes), a bit no predicate names refused in either word, and the bridge carries both words. And it appends the
/// optional group 51 `SpeechPatches` (predicate `speech-patches`, bit 64, declared only beside `model-artifact-load`,
/// `model-execution-state` and `seat-lifecycle`) with four words, all mandatory under it: `get_speech_patches` (id
/// 670, a `SpeechPatchesInfoRepr` of 88 bytes), `encode_reference` (671, a reference's samples to latent patches),
/// `prefill_speech` (672, a `SpeechPrefillRepr` of 72 bytes: positions, latents, flow, cfg, least and most patches) and
/// `step_speech_rows` (673, at most 32 `SpeechStepRowRepr` rows of 24 bytes, each answered by a 16-byte
/// `SpeechStepAnswerRepr`, a row's answer bit for bit the call naming it alone). The wrapper is appended after group
/// 50's, so `PluginTables` grows 2464 -> 2512 and no earlier offset moves; the bridge carries the group (opcodes 140 to
/// 143); conformance checks 69 `speech-patches-admitted` and 70 `speech-row-alone-equals-batch` (70 checks), 143
/// opcodes; ABI 86 is refused by exact equality.
///
/// Version 88 (ADR-0013 amendment of 2026-12-18 on a packed speech prompt, ADR-0071) makes two changes.
/// `SpeechPatchesInfoRepr`'s reserved word at offset 76 is `max_prompt_positions`, the most positions one prompt call
/// takes (one to `max_positions`, which stays the seat's window); and `prefill_speech` (id 672, opcode 142) is a call of
/// rows: `(ExecutableHandle, the call's SeatContextRepr, SliceRepr<SpeechPrefillRowRepr>,
/// MutSliceRepr<SpeechPrefillAnswerRepr>)`, at most 32 rows of 80 bytes (a slot, a zero word, a `SpeechPrefillRepr`),
/// each slot once and their positions together at most `max_prompt_positions`, each answered by an 8-byte status. The seats
/// are promised in row order, a row the pool cannot promise `BUSY` and every row after it `BUSY` untried, and a seat's
/// state is bit for bit what the call naming its row alone leaves; no layout moves (`PluginTables` 2512 bytes) and no
/// opcode is added (143); conformance check 71 `speech-prefill-packed-equals-alone` (71 checks); ABI 87 is refused by
/// exact equality.
///
/// Version 89 (ADR-0013 amendment of 2026-12-18 on a speech row with no number, ADR-0071) widens one word's domain:
/// `SpeechStepAnswerRepr::stop` of an `OK` row may be 2 (`SPEECH_STOP_NO_NUMBER`), a row whose deciding stop logits or
/// samples were not finite, answered with no samples and its seat ended; an `OK` row's stop is otherwise 0 or 1, and the
/// host admits stop 2 only with `samples = 0`. No layout moves (`PluginTables` 2512 bytes) and no opcode is added (143);
/// conformance check 72 `speech-no-number-admitted` (72 checks); ABI 88 is refused by exact equality.
/// Version 90 appends four GDP schedule words to the model shape (ADR-0013, 2026-12-21).
///
/// Version 91 (ADR-0013 amendment of 2026-12-23 on a tower pass cut at a block's end) lets an image window stop between two
/// blocks of its tower: bits 16 to 31 of `FeatureWindowRepr::flags` beside `FLAG_IMAGE_PATCHES` carry a budget in
/// milliseconds, a window that stopped answers the ordinary `BUSY` recorded `a step is in flight: a-tower-pass-cut` with
/// nothing committed, and the same window goes on, bit for bit. A mel window and `enqueue_encode_features` carry none, and
/// the bridge sends none. No layout moves (`PluginTables` 2512 bytes) and no opcode is added (143); conformance check 73
/// `tower-window-cut-admitted` (73 checks); ABI 90 is refused by exact equality.
///
/// Version 92 (ADR-0013 amendment of 2026-12-26 on drafts that give way) appends to group 22 the word `hold_drafting` (id
/// 386), mandatory with the group: the verify records a device keeps ahead for a live seat go back to its pool for a waiting
/// request (`held = 1`) and are promised to the seat again where they fit (`held = 0`); the answer is the bytes moved, zero a
/// hold that gave nothing (the seat drafts on) or a release without room (it stays held), both `OK`. `SpeculativeVerifyApi` grows 56 -> 64 and its wrapper
/// 64 -> 72, so `PluginTables` grows 2512 -> 2520 and every group after 22 moves by 8; the bridge carries the word (opcode
/// 144); conformance check 74 `hold-drafting-is-admitted` (74 checks); ABI 91 is refused by exact equality.
///
/// Version 93 (ADR-0013 amendment of 2026-12-25 on a run held between its layers) lets a `prefill_chunk_run` carry the cut
/// budget of `prefill_rows` (ABI 80), one figure on every chunk: a backend that stops the run answers the ordinary `BUSY`
/// recorded `a step is in flight: a-prompt-pass-cut` with `completed` zero, its seat standing where the run began, and the
/// same chunks go on with it, bit for bit; a word that does not name the run's seat runs between two segments and neither
/// moves a bit of it nor has one of its own moved. No layout moves (`PluginTables` 2520 bytes) and no opcode is added (144);
/// conformance check 75 `held-chunk-run-is-left-alone` (75 checks); ABI 92 is refused by exact equality.
///
/// Version 94 (ADR-0013 amendment of 2026-12-27 on a rank's own byte budget) makes `TensorRankRepr`'s reserved word
/// `pool_bytes`, the byte budget of the rank's own card: zero, or under one budget at least the policy's `pool_value`, which
/// stays the least of all ranks (`admit_rank_pools`, on both sides). A member of a group across plugin instances names none,
/// and a backend refuses by name a figure its engine does not read. No layout moves (`PluginTables` 2520 bytes), no opcode and
/// no conformance check is added (144, 75); ABI 93 is refused by exact equality.
///
/// Version 95 (ADR-0013 amendment of 2026-12-28 on the requests that wait) makes `SeatContextRepr`'s reserved word `waiting`, the
/// requests queued for a seat of the model behind the one asked for: at most `SeatContextRepr::MOST_WAITING` in `reserve_seat`,
/// zero in every other word (`SeatContextRepr::admit`, on both sides). A device may answer such a promise short with nothing taken
/// where it would take idle memory those requests need; the host then gives of its cache or asks with none waiting. No layout
/// moves (`PluginTables` 2520 bytes) and no opcode is added (144);
/// conformance check 76 `waiting-requests-are-admitted` (76 checks); ABI 94 is refused by exact equality.
pub const PLUGIN_ABI_VERSION: u32 = 95;

/// A version of the plugin ABI, as a value both sides compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct AbiVersion(pub u32);

impl AbiVersion {
    /// The one version this build implements.
    pub const SUPPORTED: Self = Self(PLUGIN_ABI_VERSION);

    /// Admits a declared version, or refuses.
    ///
    /// Equality, not "at least". A newer plugin is refused for the same reason an older one is:
    /// this build cannot know what a field it has never seen means, and a struct laid out by
    /// another version is read off the end of itself.
    pub fn admit(self, declared: Self) -> PluginResult<()> {
        if self == declared {
            return Ok(());
        }
        Err(PluginRefusal::AbiVersionMismatch {
            supported: self,
            declared,
        })
    }
}

impl fmt::Display for AbiVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "v{}", self.0)
    }
}

/// Checks the `struct_size` a plugin declared for one of its tables.
///
/// The size is what tells the two sides they agree about the layout, and it is checked before any
/// field past the first two is read. A plugin that declares a smaller table than this build defines
/// would have its tail read out of memory it does not own; a larger one has fields this build would
/// silently ignore.
pub fn admit_struct_size(
    table: &'static str,
    expected: usize,
    declared: usize,
) -> PluginResult<()> {
    if expected == declared {
        return Ok(());
    }
    Err(PluginRefusal::StructSizeMismatch {
        table,
        expected,
        declared,
    })
}

/// The identity of an ABI extension.
///
/// Extensions are how a backend offers something this ABI does not name, without every backend
/// growing an arm in a core enum. The identity is a name and the version is separate, because the
/// whole point of an extension is that its shape moves faster than the ABI's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExtensionId(&'static str);

impl ExtensionId {
    #[must_use]
    pub const fn new(name: &'static str) -> Self {
        Self(name)
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        self.0
    }
}

impl fmt::Display for ExtensionId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

/// One extension this build knows, and the one version of it this build implements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtensionEntry {
    id: ExtensionId,
    version: u32,
}

impl ExtensionEntry {
    #[must_use]
    pub const fn id(&self) -> ExtensionId {
        self.id
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }
}

/// The extensions this build implements.
///
/// One entry today, and it exists so the rule has a subject: an extension is refused by version
/// like everything else, and refusing it leaves the rest of the ABI usable.
pub const PLUGIN_EXTENSIONS: [ExtensionEntry; 1] = [ExtensionEntry {
    id: ExtensionId::new("vendor-diagnostics"),
    version: 1,
}];

/// What a plugin declares about one extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeclaredExtension {
    pub id: ExtensionId,
    pub version: u32,
}

/// Admits a declared extension, or refuses it — without touching the rest of the ABI.
pub fn admit_extension(declared: DeclaredExtension) -> PluginResult<()> {
    for entry in PLUGIN_EXTENSIONS {
        if entry.id() == declared.id {
            if entry.version() == declared.version {
                return Ok(());
            }
            return Err(PluginRefusal::ExtensionVersionMismatch {
                extension: declared.id,
                supported: entry.version(),
                declared: declared.version,
            });
        }
    }
    Err(PluginRefusal::UnknownExtension {
        extension: declared.id,
    })
}
