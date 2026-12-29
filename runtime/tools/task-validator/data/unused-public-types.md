# The declared surface nothing outside its own crate names

`TF-P02-044` says it in words: *a contract the live path does not touch is a declaration with no
cover*. `INVENTORY.md` counted it once. This file makes the count a gate.

**What is counted.** A type declared `pub` — unrestricted, so it is cross-crate surface — whose name
appears in no other crate's admitted source. Admitted means the same set the duplicate-definition
rule uses: no tests, no fixtures, no examples. An example is not a consumer.

**How the number moves.** Wiring a type up lowers it; declaring a new one nobody speaks raises it.
`E148` refuses both silently: the number here must equal the number in the tree, so either direction
is one deliberate line in this file. That is the same shape as `E138` and `E142`, which refuse an
allowlist entry that stopped describing the tree.

**Why per crate.** One total hides a swap — forty wired here, forty new ones there, and the sum says
nothing happened.

**This is a ratchet, not a target.** Some of these are correct: a leaf crate's own vocabulary, a type
that exists for a trait it implements. The number is not meant to reach zero; it is meant never to
grow without somebody saying so.

## Deliberate steps

- **2026-12-09, ADR-0068, Qwen4-35B-A3B's one-row experts in AMD's Mixed engine.** `tenta-backend-amd` 453 -> **455**:
  `emitter::Q4GemmF16ExpertsGluT1KernelIr` and `Q4GemmF16ExpertsT1KernelIr`, the kernel records of the one-row gate-up
  product with its SiLU and of the one-row down product, named only by their own module specs as every kernel record is.
  `kernel-forge`'s `FlatExperts` is `pub(crate)` and not counted. The scanner is unchanged.
- **2026-12-09, ADR-0068 §9, the sparse attention's indexed cache in AMD's Mixed engine.** `tenta-backend-amd` 451 ->
  **453**: `emitter::AttentionWideIndexedKernelIr` and `KvAppendBatched512IndexedKernelIr`, the kernel records of the
  masked decode reader and the append into key blocks of seventeen rows, named only by their own module specs as every
  kernel record is. The scanner is unchanged.
- **2026-12-09, ADR-0068, the routed stream's read and write in AMD's Mixed engine.** `tenta-schedule` 13 -> **12**:
  `stream::StreamRead` is named by AMD's stream layer (`ScheduleEngine::stream_read_plan`). The scanner is unchanged.
- **2026-12-09, ADR-0068, Qwen4-35B-A3B in AMD's Mixed engine (schedule class 5).** `tenta-backend-amd` 442 -> **445**:
  `emitter::RmsRowSigmoidKernelIr`, `RmsRowsSigmoidKernelIr` and `DeltaRuleSigmoidKernelIr`, the kernel records of the
  recurrence's sigmoid output gate, named only by their own module specs as every kernel record is. `tenta-schedule`
  14 -> **13**: `stream::StreamParts` is named by AMD's Mixed engine (`ScheduleEngine::stream`). The scanner is
  unchanged.
- **2026-12-08, TF-P02-140, kind 14 shape-general and the shared n-gram crate (ADR-0068 amendment of 2026-12-08).**
  `tenta-ngram` new at **2**: `NgramError`, read by callers through its message, and `TableFile`, the
  sharded table reader AMD's device tests open (a test is no consumer; the engine takes any `TableRows`). `tenta-backend-amd` 443 -> **440**: its `NgramHash`, `TableRows` and `TableFile`
  moved into `tenta-ngram`. `tenta-model-formats` 72 -> **76**: the `qwen4exp` reader's `Qwen4ExpGguf`,
  `Qwen4ExpGgufError`, `Qwen4ExpRole` and `Qwen4ExpTensor`, which the NVIDIA engine of the family will read.
  `tenta-execution-artifact` 15 -> **14**: `StreamTable` is named by `tenta-serving`. `tenta-serving` 152 -> **151**:
  the converter's `RowDecodeRefusal` is gone, the row encodings are `tenta-ngram`'s. The scanner is unchanged.
- **2026-12-07, a lone decode row's own `Q4_K` product (plan role 23, ADR-0050 amendment of 2026-12-07).**
  `tenta-backend-amd` 441 -> **442**: `emitter::Q4LoneRowKernelIr`, the kernel record of the two lone-row programs,
  named only by its own module specs as every kernel record is. The scanner is unchanged.
- **2026-12-06, ABI 75, a shape's layer kinds (ADR-0013 amendment of 2026-12-06).** `tenta-device` 185 -> **186**:
  `AttentionKindRepr`, one attention kind's words inside `KvLayoutRepr`, is named only by the device crate; the block
  itself (`KvLayoutRepr`) is named by every producer of a shape. The scanner is unchanged.
- **2026-12-06, `TF-P02-104`, Gemma 4's image read one tensor at a time.** `tenta-backend-nvidia` 101 -> **102**:
  `Gemma4Source`, the source `DenseEngine::from_gemma4` reads a Gemma 4 image from, public as that function is and named
  only by the crate's plugin (`plugin::span::SealedImage`) and its tests.
- **2026-12-04, ADR-0070 commit 5 (per-backend product tables).** `tenta-serving` 148 -> **151**: `products`'
  `TensorRole` and `TensorProduct`, the role a refusal names and the answer `ProductTable::answer` gives, are named by
  the serving crate alone until a backend reads an answer itself; the table (`ProductTable`) is the host's, and the
  producer's `NativeEncodings` is now derived from it inside the crate, so the host no longer names it.
- **2026-12-04, ADR-0070 commit 3 (the resident kind and the heads from the recognised model).** `tenta-model-formats`
  71 -> **70**: the serving host names `RecognisedModel`; the header-only `GgufHeader` and the `GgufMetadata` trait
  it shares with `GgufDocument` are named by `tenta-serving`'s `ModelClass::read`.
- **2026-12-04, ADR-0070 commit 1 (a file recognised by its own metadata).** `tenta-model-formats` 67 -> **71**:
  `recognise`'s `RecognisedModel`, `RecognisedTensor`, `TensorPart` and `RecognitionError`, which the serving host and
  the backends' product tables name in the series' later commits, each lowering this number. `tenta-architectures` 10 ->
  **9**: its own two-entry `ModelFamily` is deleted for `tenta-core-types`' one.
- **2026-12-03, ADR-0016 amendment of 2026-12-02, Gemma 4 slice 6 (NVIDIA's dense program).** `tenta-execution-artifact`
  16 -> **15**: NVIDIA's Gemma 4 program reads its tables through `ResidentMetadataSource`. The scanner is unchanged.
- **2026-12-02, ADR-0016 amendment of 2026-12-02, Gemma 4 text slice 4 (the shared runtime).** `tenta-placement-host`
  0 -> **2**: `GatherPart` (a weights part read by gather, the per-layer token table) and `GatherPlacement` (where the fit
  put it, and its gather's price) are what `place_gather_part` takes and answers; the engines that place the table (AMD,
  NVIDIA and the Apple GPU, slices 5 to 7) name them, and the count falls then. `tenta-core-types` stays at 2: its new
  `KvLayout` and `AttentionWidths` are named by the Gemma 4 block, `LayerKv` by the pool's `KvRows`.

- **2026-12-05, ONNX graphs recognised by structure, commit 3 (TF-P02-104, ADR-0070 extended to `onnx-graph`).**
  `tenta-tensor-processors` 35 → **34**: serving re-exports `structure::GraphClass` (`tenta_serving::graph::GraphClass`), by
  which the host's precision rows are keyed.
- **2026-12-05, ONNX graphs recognised by structure, commit 2 (TF-P02-104, ADR-0070 extended to `onnx-graph`).**
  `tenta-tensor-processors` 37 → **35**: serving reads a graph file's `structure::GraphStructure` within the load's funding
  and refuses a read past it by its `StructureRefusal::Bound`; the new `profile::Form` and `profile::Profiled` (what a file is to a detector profile) are named by
  serving's recognition.
- **2026-12-05, ONNX graphs recognised by structure, commit 1 (TF-P02-104, ADR-0070 extended to `onnx-graph`).**
  `tenta-tensor-processors` 30 → **37**: `structure::GraphStructure`, `PortShape`, `StructureRefusal`, `GraphClass`, `PortRule`,
  `ClassRule` and `ClassRefusal`, the structure digest and the class rules, land with no caller; serving names them when it
  recognises a graph by its class (the series' second commit), and the count falls then.
- **2026-12-02, the Qwen3-Reranker 4B kept as released (owner decision of 2026-12-02).** `tenta-fetch` 7 → **6**:
  `HubCaches` is named by `tenta-serving`'s converter test, which finds the pinned release in the machine's Hugging Face
  hub cache (the one model storage scheme) and holds the converted `BF16` file's matrices to its bytes.
- **2026-12-01, the hand profiles (TF-P02-104, ADR-0045 amendment of 2026-12-01, the hand profiles).** `tenta-tensor-processors`
  27 → **30**: `hand::PalmSpec` and its `hand::AnchorLayer`, the constants of `decode-palm` v1, and `hand::HandSpec`, those of
  `decode-hand` v1. They are fields of the profiles `mediapipe-palm-v1` and `mediapipe-hand-v1`, which serving reads through
  `Profile::answer` without naming them.
- **2026-12-01, the graph cut (TF-P02-104, ADR-0045 amendment of 2026-12-01, the graph cut).** `tenta-tensor-processors`
  25 → **27**: `cut_graph::GraphCut`, a profile's cut of an export, and `centre_pose::CentrePoseSpec`, the constants of
  `decode-centre-pose` v1. Both are fields of the profile `movenet-v1`, which serving reads through `Profile::cut_of` and
  `Profile::answer` without naming either type.
- **2026-12-01, the linear Resize on AMD (TF-P02-104, ADR-0045 amendment of 2026-12-01).** `tenta-schedule` 6 → **5**:
  AMD's tap block (`emitter::graph_program::resize_linear_block`) names `graph::LinearTap`, as the step of the same
  day said it would.
- **2026-12-01, the linear Resize (TF-P02-104, ADR-0045 amendment of 2026-12-01).** `tenta-schedule` 5 → **6**:
  `graph::LinearTap`, one result coordinate's two taps and weights, what `resize_linear_axis` answers. The CPU oracle
  passes the taps on without naming the type; the first GPU backend that writes them into its table (AMD, the next
  step) names it and the number goes back to 5.
- **2026-11-29, `TF-P02-137`, the hub's own cache.** `tenta-fetch` 6 → **7**: `HubCaches` (the Hugging Face caches of the machine a pinned file is taken from and left in) is a field of `Settings`, which the environment fills; nothing outside the crate names the type.
- **2026-11-23, the disk tier below a host store, step 2's roads (TF-P02-104, ADR-0069 amendment of 2026-11-23).**
  `tenta-pool-runtime` 22 → **23**: `deep_roads::StepRise`, what `SeatPool::rise_before_step` answers a device before
  a step (whole, or a rise in flight the device words its ordinary `BUSY` for). The first backend with deep slots
  (AMD, step 3) names it and the number goes back to 22.
- **2026-11-23, the disk tier below a host store, step 2's jobs (TF-P02-104, ADR-0069 amendment of 2026-11-23).**
  `tenta-cache` 27 → **26**: `tenta-pool-runtime`'s spill jobs carry `PlannedShift` (a sink or a rise is a job of the
  one spill job list, `start_sink_job`, `start_rise_job`). `ShiftedBlock` stays unnamed outside the crate until a
  backend's device side reads a move's two slots by type.
- **2026-11-23, the disk tier below a host store, step 1 (TF-P02-104, ADR-0069 amendment of 2026-11-23).** `tenta-cache`
  25 → **27**: `capacity::PlannedShift` and `capacity::ShiftedBlock`, a planned sink or rise between the store's two
  depths and one of its moves. They are the table's half of the design; the room road that plans and commits them
  (`tenta-pool-runtime`, step 2) is the first crate to name them, and the number goes back to 25 with it. The scanner
  is unchanged.
- **2026-11-23, the key/value disk tier's seal over `ring` (TF-P02-104, owner's approval of 2026-11-23).** `tenta-state`
  107 → **106**, by a name and not by a wiring: `tenta-pool-runtime`'s `kv_disk` now speaks `ring::aead::Nonce` (the
  sealed road's AES-256-GCM, moved from `aes-gcm` to `ring`), and the scanner counts by name, so `tenta-state`'s
  `tiering::aead::Nonce` reads as spoken outside its crate. Nothing of `tenta-state` is consumed; the type stays as
  uncovered as it was. The scanner is unchanged.
- **2026-11-22, ADR-0069 step 6 slice S6-1b, the planner composes the words (TF-P02-104).** `tenta-serving` 147 → **148**:
  `execute::MixedStep`, a decode step riding a mixed prefill call with the `decode_row` mark the planner's word gives it,
  named by the runtime port (`FlowRuntime::prepare_mixed_prefill`) and the executor's word, not by the binary; it is in a
  public trait's signature, so it cannot be crate-private. The scanner is unchanged.
- **2026-11-22, ADR-0069 step 4 on the Apple GPU, its states (TF-P02-104).** `tenta-pool-runtime` 25 → **23** (after
  NVIDIA's step 4b engine side, below): the Apple
  GPU's hybrid engine keeps its seats' state records in the shared `PoolRecords` over a `RecordDevice` of its own
  (`StateRecords`), naming the record pools' kinds, parts, places, slots, asks, answers, caps, rule and give-back order. The
  scanner is unchanged.
- **2026-11-22, ADR-0069 step 7: the Apple GPU's pricing (TF-P02-104).** `tenta-backend-apple-gpu` 50 → **51**:
  `placement::AppleQuery`, what a working set is asked for (`tenta_pool_runtime::Pricing::Query`), which the host does not
  name (it reads the seat records through `ApplePricing::seat_record_bytes`). The scanner is unchanged.
- **2026-11-22, ADR-0069 step 4b, the NVIDIA engine side: its records on the shared record pools (TF-P02-104).**
  `tenta-pool-runtime` 38 → **25**: the NVIDIA engine names fourteen of the record pools' types now (its state pages, verify
  lanes and DFlash rings are `PoolRecords` tables over `RecordDevice` impls of its own: `PoolRecords`, `RecordCaps`,
  `RecordRule`, `RecordKind`, `RecordPart`, `RecordPlace`, `RecordSlot`, `RecordTable`, `SlotBacking`, `TakeOutcome`,
  `RecordAsk`, `RecordMapped`, `RecordResize`, `RecordDevice`), `evidence/TF-P02-104/adr0069-step4a-record-pools-20261122.md`,
  section "Step 4b, the engine side". The scanner is unchanged.
- **2026-11-22, ADR-0069 A2-4: the device-stated relocation rule (TF-P02-104).** `tenta-pool-runtime` 7 → **8**:
  `renumber::CutMoves`, what a cut with its relocation did and the moves it made (`SeatPool::relocate_and_cut_moving`),
  which the Apple GPU's trim reads by field without naming the type; NVIDIA's compaction is to take it. The scanner is
- **2026-11-22, ADR-0069 step 4a-2: the Apple GPU's record needs (TF-P02-104).** `tenta-pool-runtime` 28 → **29**:
  `records::GiveBackOrder`, the order a give-back takes spares in, which the Apple GPU states at construction (replay rows,
  then checkpoints, then states) and no backend names until it adopts the record pools
  (`evidence/TF-P02-104/adr0069-step4a-record-pools-20261122.md`, section "Step 4a-2"). The scanner is unchanged.
- **2026-11-22, ADR-0069 step 4a: the record pools in `tenta-pool-runtime` (TF-P02-104).** `tenta-pool-runtime` 9 →
  **28**: the `records` and `record_demand` modules' types and traits (the record kinds, tables, places, parts, slots
  and caps, the take outcome, the promise mark, `PoolRecords`, the demand rule, the give-back's ask, answer and givers,
  `RecordDevice` with its ask, resize and answer, and the `RecordsOn` adapter, as the scanner counts them), which no
  backend names until NVIDIA adopts them in 4b and AMD and the Apple GPU after it
  (`evidence/TF-P02-104/adr0069-step4a-record-pools-20261122.md`); the number falls as they do. The scanner is
  unchanged.
- **2026-11-21, ADR-0069 A2-1: the Apple GPU's cut override (TF-P02-104).** `tenta-pool-runtime` 8 → **7**: the Apple
  GPU's view (`pool_view.rs`, `impl PoolCut for AppleArenas`) names `device::CutError` in its `cut_to`. The scanner is
  unchanged.
- **2026-11-21, ADR-0069 2b-4b-1: the cut, the relocation and the trims in `tenta-pool-runtime` (TF-P02-104).**
  `tenta-pool-runtime` 6 → **8** (after W2's 6): `device::CutError`, why a cut failed (the device's own refusal, or torn after the table
  moved), which every caller turns into the device's error through `CutError::into_device` without naming it, and
  `relocate::RelocationRefused`, the block table's refusal partway through a relocation with the relocations it had
  made, which the manager answers as the device's error (torn where any had moved). `PoolCut`, `Paired`, `Give`,
  `Relocated` and `BlockMoveOrder` are named by AMD (`kv_budget.rs`, `pool_device.rs`) and `PoolCut` by NVIDIA, the CPU
  and the Apple GPU's view too; `BlockMove`, `Cut` and `CutDone` by AMD's packet test. The scanner is unchanged.
- **2026-11-21, ADR-0069: the Apple GPU adopts the shared weight streaming, slice W2 (TF-P02-104).** `tenta-pool-runtime`
  12 → **6**: the Apple GPU names the weights module's plan, arena, parts, driver, step and traits; whatever of the
  module is still unnamed outside the crate waits for AMD's adoption in W3. The scanner is unchanged.
- **2026-11-21, ADR-0069: the shared weight streaming, slice W1 (TF-P02-104).** `tenta-pool-runtime` 5 → **12**: the
  `weights` module's types and traits (`WeightPlan`, `PlanAsk`, `Window`, `Place`, `StreamArena`, `StreamedParts`,
  `WeightStream`, `StreamStep` and the `ArenaBuffer` and `StagingSlots` traits, as the scanner counts them), which no backend names until the
  Apple GPU adopts the module in slice W2 (`evidence/TF-P02-104/adr0069-shared-weight-streaming-design-20261121.md`);
  the number falls again as it does. The scanner is unchanged.
- **2026-11-21, ADR-0069 2b-A: the Apple's asks 1, 3, 4 and 7 in `tenta-pool-runtime` (TF-P02-104).** `tenta-pool-runtime`
  4 → **5**: `constants::DeviceRowRefusal`, why `DeviceRow::new` refuses a device's caps beside its constants (a host store
  with no spill road, a road with no spill figures, figures with no road); no backend builds a row outside its tests yet,
  so nothing names the refusal. `Backing` and `SpillConstants` are named by AMD and NVIDIA. The scanner is unchanged.
- **2026-11-20, ADR-0069 step 3a-1: the transfer codec in `tenta-pool-runtime` (TF-P02-104).** `tenta-pool-runtime`
  3 → **4**: `transfer::CodecError`, the codec's refusal, which AMD turns into its own `io::Error` (text and kind
  unchanged) through the crate's `From` at a `?` and never names. Every other moved type (`ImagePiece`, `HostSpan`,
  `CopyDirection`, `ImageLayout`, `CardLayout`) is named by AMD's re-exports. The scanner is unchanged.
- **2026-11-19, ADR-0069 step 2b-2: the pool's backing and give-back on the shared seat pool (TF-P02-104).**
  `tenta-pool-runtime` 2 → **4**: `device::ExtentsMapped`, what a backing call over a range of extents mapped (the 3090's
  `map_extents`, whose provided default AMD keeps), and `expand::UnresolvedRun`, the run an expansion refuses when one
  side is not resolved (the 3090's §6.3); no other crate names them yet (NVIDIA overrides neither, AMD's host tests read
  the expansion's fields). `SeatPool`, `PoolHost`, `ClaimRoom` and `Short` are named by AMD (`kernels/schedule.rs`,
  `kv_budget.rs`, `pool_device.rs`) and `Short` by NVIDIA's view too. The scanner is unchanged.
- **2026-11-19, ADR-0069 step 2b-0: the pool's pure arithmetic in `tenta-cache` (TF-P02-104).** `tenta-cache` 23 → **24**:
  `kv_table::ReachMap`, the positions of a seat's reach a card's attention reads, which AMD reaches through
  `KvTable::reach_map` without naming the type. `kv_extents::{ExtentConstants, KvExtents, BudgetLayout}`,
  `kv_use::KvUse` and `kv_table::KvTable` moved from AMD with the slice and are named by AMD's callers. AMD's
  types were `pub(crate)`, so `tenta-backend-amd` is unchanged. The scanner is unchanged.
- **2026-11-19, ADR-0069 step 2a's CPU adoption: the CPU device's one ledger (TF-P02-104).** `tenta-cache` 28 → **23**:
  the CPU now names `device_ledger::{AccountClass, OwnerKey, RoomRule, RoomSource}` and `one_budget::ShortOf` (its
  `memory_budget::CpuLedger` is one `DeviceLedger::with_room(RoomRule::BeforeMap, ..)` with weights, fixed, graph and
  ordinary accounts, its refusals read what a shortfall is short of). The scanner is unchanged.
- **2026-11-19, the group report rule of the pool manager (TF-P02-104, ADR-0069).** `tenta-pool-runtime` 1 → **2**:
  `group::GroupReportRefusal`, why a group's cards answer no one placement report (no card, or a store that differs),
  which AMD answers as its own refusal by its sentence without naming the type. `CardFigures` and `group_report` are
  named by AMD's `LoadedModel::seat_capacity`. The scanner is unchanged.
- **2026-11-19, ADR-0069 step 2b-1: the shared pool manager's device traits (TF-P02-104).** The new crate
  `tenta-pool-runtime` is recorded at **1**: `expand::MoveExpansion`, the copies and touched ranges a list of block moves
  expands to, which no other crate names yet (AMD's host tests call `expand_moves` and read its fields) until slice 2b-3b
  moves the spill copies onto it. Every other public type of the crate (the traits `PoolArena`, `CopyQueue`,
  `ComputeOrder`, `HostRegions`, `DeviceErrors`, `Resolve` and the engine views, `DeviceCaps`, `PoolConstants`, the
  places and ids, `PoolRefusal`) is named by AMD's implementation (`kernels/schedule/pool_device.rs`,
  `plugin/transfer_async.rs`); `ExtentRoom` and `ExtentStep`, the manager's rule between two tries of an extent, by its
  host tests of the arenas, until 2b-2's manager calls them. `tenta-backend-amd` stays at 415: its
  new types are `pub(crate)`. The scanner is unchanged.
- **2026-11-18, ADR-0069 step 2a: one device ledger for every class of holding (TF-P02-104).** `tenta-cache` 23 → **28**:
  `device_ledger::{AccountClass, OwnerKey, RoomRule, RoomSource}` (the classes an account of a device's one ledger holds,
  its holder, the device's declared room rule and its live free-bytes source) and `one_budget::ShortOf` (what a
  shortfall is short of, so a refusal names it). No backend names them yet: AMD, NVIDIA and the Apple GPU keep their
  pool accounts, and the CPU adopts the classes and `RoomRule::BeforeMap` in its own card. The scanner is unchanged.
- **2026-11-18, the host KV store reserved whole at load (TF-P02-104).** `tenta-backend-amd` 416 → **415**: `kernels::schedule::kv_budget::StoreRefused` is deleted with the lazy store growth it refused (a store is now reserved, touched and registered at load, cut by name where KFD or the bound refuses). The scanner is unchanged.
- **2026-11-18, the host store's refusals typed and the idle seats spilled by SDMA jobs (TF-P02-104).** `tenta-backend-amd`
  415 → **416**: the engine's `StoreRefused` (a store chunk the KFD bound or KFD refused) and `PoolRoomShort` (a step's room
  still short), which the plugin's refusals read inside the crate; one of the two is named outside it. The scanner is unchanged.
- **2026-11-18, an import larger than the card's room lands its lead in the host store (TF-P02-104).** `tenta-backend-amd`
  414 → **415**: `kernels::schedule::kv_budget::ImportRoomShort`, the engine's refusal when a card cannot place an image now (its
  `bytes_short`), named by the plugin's import roads inside the crate. The scanner is unchanged.
- **2026-11-17, the dense engine under one byte budget (TF-P02-104).** `tenta-backend-amd` 413 → **414**:
  `kernels::chunk::DenseBudget`, the one byte budget a dense engine's cut takes (the card's `P`, the model's `@budget` cap,
  whether the account is the card's), named by the plugin's cut inside the crate. The scanner is unchanged.
- **2026-11-16, the drafter never gives its memory back (ADR-0057 amendment of that date), AMD's half.**
  `tenta-backend-amd` 414 → **413**: `kernels::drafter::StowedDrafter`, the drafter stowed in host memory while its room was
  the pool's, is deleted with the run-time yield. The scanner is unchanged.
- **2026-11-14, ABI 49 group 43 `SeatImage` on the host (memory plan H2/H3).** `tenta-serving` 139 → **141**:
  `execute::SeatImageLimits` (what `get_seat_image_limits` answers, as the host keeps it) and `execute::SeatImageImport`
  (what an import answered), the words of `ModelStepExecutor::seat_image_limits` and `import_seat_image`; the binary does
  not name them, the executor and the runtime do. The scanner is unchanged.
- **2026-11-14, ABI 49, group 43 `SeatImage` (NVIDIA backend).** `tenta-device` 185 → **182**: the NVIDIA backend declares
  `seat-image` and names `SeatImageRepr`, `SeatImageAnswerRepr` and `SeatImageLimitsRepr` in its words. The scanner is
  unchanged.
- **2026-11-14, ABI 49, group 43 `SeatImage` (device crate, landing 1).** `tenta-device` 182 → **185**:
  `SeatImageRepr`, `SeatImageAnswerRepr` and `SeatImageLimitsRepr`, the words of `export_seat`, `import_seat` and
  `get_seat_image_limits` (its `SeatImageApi` is an `api_table!` expansion, which the scanner does not count); no backend
  declares `seat-image` yet, so nothing outside the crate names them. The scanner is unchanged.
- **2026-11-14, `TF-P02-139`, the NVFP4 prompt product with the shared unpack.** `tenta-backend-amd` 398 → **399**:
  `emitter::Nvfp4GemmF16T256KernelIr`, the record of the new program, which the crate's program list names. The scanner is
  unchanged.
- **2026-11-14, `TF-P02-139`, the AMD pair's FP8 token maxima.** `tenta-backend-amd` 397 → **398**:
  `emitter::Fp8ChannelMaximumKernelIr`, the record of the new program, which the crate's program list names. The scanner is
  unchanged.
- **2026-11-13, `TF-P02-139`, AMD's FP8 W8A8 products.** `tenta-backend-amd` 392 → **397**: the emitter's five records of
  the new programs, `emitter::{Fp8ChannelActivationKernelIr, Fp8ChannelT256KernelIr, Fp8ChannelR32T16KernelIr,
  Fp8ChannelR64T16KernelIr, Fp8ChannelR64T64KernelIr}`, which the crate's program list names, as every program's record is.
  The scanner is unchanged.
- **2026-11-12, `TF-P02-138` slice F3b, the first Flash-Next forward on the AMD pair.** `tenta-backend-amd` 371 → **390**:
  the class-5 engine's vocabulary `kernels::stream::{StreamProgram, StreamDispatch, Operand, NormStrides, StreamRunner, ExpertPass}`,
  `kernels::stream::engine::{StreamConfig, StreamPlan, LogitRows, PassRow, HomeCounters, StreamLoading, StreamEngine}`,
  `kernels::stream::route::{RouterShape, RowRoute, RankTables}` and `kernels::stream::ngram::{NgramHash, TableRows, TableFile}`; the
  engine's card tests are its only callers until the plugin's class-5 load names them (the serving road, a later slice).
  `tenta-reference` 56 → **64**: the streamed oracle's `qwen4_exp::{Qwen4ExpStore, ExpertFetch, RowFetch, Experts,
  TableValues, ExpertActivations, TeacherForced}` and `qwen4_exp_stream::ConvertedFlashNext`, named by the oracle's example and the AMD card tests (a
  development edge, which the scanner does not count). The scanner is unchanged.
- **2026-11-12, `TF-P02-138` slice F3d, the host side of the tiered experts on AMD.** `tenta-backend-amd` 352 → **367**:
  `memory::{UserPagesLock, SharedPages}` (registered user pages: the lock report and the host threads' view) and the miss
  road's vocabulary `misses::{MailboxGeometry, MissRequest, MissMailbox, MissCores, MissCoreRow, CoreDomain, HomesLayout,
  HostHomes, MissWorkers, StepReport, MailboxPages, UnitHomes}` with `plugin::unit_tiers::ManifestWeight`; the class-5 engine of
  slice F3 is their first caller outside the module, nothing outside the crate names them yet. `tenta-device` 188 → **182**: the
  AMD unit words name `UnitClassRepr`, `UnitTierPlanRepr`, `UnitHomeCountsRepr`, `UnitHomesRepr`, `UnitTierBytesRepr` and
  `UnitTierLedgerRepr`. `tenta-execution-artifact` 15 → **14**: `plugin::unit_tiers` reads `StreamUnitLayout`. `tenta-w4a8` 6 →
  **5**: the miss workers name `Expert`. The scanner is unchanged.

- **2026-11-12, `TF-P02-138` slice F2d, profile kind 14 `qwen4-exp` and its load-time producer.** `tenta-serving` 129 →
  **134**: `stream_artifact::{UnitTrees, PageCheckKey, StreamTableSource, ShardPageChecks, TablePageChecks}`, what
  `ManifestProducer::produce_stream` takes and answers (each unit's tree, the table's keyed page checks), which the engine of
  slice F3 will read; nothing outside the crate names them yet. `tenta-execution-artifact` 13 → **15**: the stream block's
  `StreamUnitLayout` and `StreamTable` are new (only tests outside the crate name `StreamTable`). `tenta-w4a8` 8 → **6**: the producer's re-lay names `ExpertShape` and `W4a8Error`. The scanner is unchanged.
- **2026-11-12, `TF-P02-138` slice F2b, the Flash-Next converter.** `tenta-serving` 120 → **130**:
  `convert_flash_next::{WrittenFile, FlashNextReport}`, what a conversion wrote (named by its example), and
  `mxfp4::{UnitLayout, UnitPlane}`, `q4_0::{Q4_0Refusal, Q4_0Census}`, `table::{NgramDerivation, RowEncoding,
  RowDecodeRefusal, ShardRecord}`, the expert unit and the n-gram table's records the planner and the loader of slice F3
  will read; nothing outside the crate names them yet. The scanner is unchanged.
- **2026-11-12, `TF-P02-138`, the W4A8 CPU kernel crate (slice F2a).** `tenta-w4a8` new at **7**: the crate's vocabulary
  (`W4a8Error`, `KernelPath`, `Mxfp4Plane`, `QuantizedRows`, `ActivationRows`, `Expert`, `ExpertShape` and their kin), which
  the CPU backend's class-5 engine and every GPU backend's host miss road name from slice F3 on, each lowering this number; its
  consumers today are its own tests, examples and goldens, which this count does not admit. The scanner is unchanged.
- **2026-11-12, ABI 47, the unit-tier words of group 19 (`TF-P02-138` slice F2c).** `tenta-device` 181 → **188**:
  `UnitClassRepr`, `UnitTierPlanRepr`, `UnitHomeCountsRepr`, `UnitHomesRepr`, `UnitTierBytesRepr` and `UnitTierLedgerRepr`
  declared for `plan_unit_tiers`, `set_unit_homes` and `get_unit_tiers`, and the session's `PreparedSetUnitHomes` (its
  `SetUnitHomesCall` is a `call_guard!` expansion, which the scanner does not count); no backend declares `unit-tiers` yet, so
  nothing outside the crate names them. The scanner is unchanged.
- **2026-11-11, `TF-P02-138`, the Qwen3.8-Flash-Next f32 oracle (phase F0).** `tenta-reference` 49 → **56**:
  `qwen4_exp::{Qwen4ExpLayer, Qwen4ExpConfig, Qwen4ExpModel, Qwen4ExpStep, Qwen4ExpSession, Qwen4ExpMtpSession,
  Qwen4ExpError}`, the definition every backend port of `qwen4_exp` is held to; its consumers are tests, which this count
  does not admit. The scanner is unchanged.
- **2026-11-11, ABI 46's speculative pick on the AMD card.** `tenta-backend-amd` 348 → **351**:
  `emitter::SpeculativePickKernelIr`, the speculative pick's kernel record (named only by its own module spec, as every kernel
  record is), `kernels::schedule::StreamDraw`, what a pick stream draws under, and `kernels::qwen::JudgedProposal`, the proposal
  the program is handed, both named across the backend's own modules. The scanner is unchanged.
- **2026-11-10, ABI 46 on AMD.** `tenta-device` 182 → **180**: `DraftProposalRepr` and `SpeculativePickRepr` are named by the
  AMD backend and the serving executor. `tenta-backend-amd` 346 → **348**: `kernels::schedule::DrawnRecords`, a seat's last drawn
  walk, and `kernels::drafter::DrawnProposals`, a draft's proposals and records, named across the backend's own modules. The
  scanner is unchanged.
- **2026-11-10, ABI 46, group 42's speculative words.** `tenta-device` 176 → **182**: `DraftProposalRepr`,
  `SpeculativePickRepr`, their admission defects, `SpeculativeRowsMessage` and `DraftSampledMessage` declared for
  `verify_speculative` and `draft_sampled`; no backend declares the words yet, so nothing outside the crate names them. The
  scanner is unchanged.
- **2026-11-10, ABI 45, group 42 `SampledRows`.** `tenta-device` 173 → **176**: `SampledRowsApi`, `SampledRowsMessage` and
  the sampling records' admission defects declared for the sampled words; no backend declares the group yet, so nothing outside
  the crate names them. `tenta-backend-amd` 345 → **346**: `emitter::SampledPickKernelIr`, the sampled pick's kernel record,
  named only by its own module spec as every kernel record is. `tenta-serving` 118 → **119**: `execute::SampledSeat`, the draw
  a seat makes on the device, named by the executor trait's `select_sampled_picks` across the crate. The scanner is unchanged.
- **2026-11-19, `TF-P02-104`, ADR-0069 step 2a on the Apple GPU, slice (b).** `tenta-backend-apple-gpu` 49 → **50**:
  `device::ClassPromise`, a promise of a class of the device's one ledger (the control tables' charge, a graph load's
  arenas before its seal), answered by the public `MetalDevice::promise` and named by the backend's own executor alone.
- **2026-11-19, `TF-P02-104`, ADR-0069 step 2a on the Apple GPU.** `tenta-backend-apple-gpu` 48 → **49**: `HeldAs`
  (`device::HeldAs`, re-exported from the platform module), the class of the device's one ledger a buffer is held as:
  the argument of the public `MetalDevice::allocate_as`, named by the backend's own engines alone.
- **2026-11-07, `TF-P02-104`, the Apple GPU device greedy pick.** `tenta-backend-apple-gpu` 45 → **46**: `shape::ArgmaxShape`
  deleted with the `argmax_f32` kernel, `shape::PickShape` and `shape::PickRecord` declared for `pick_rows_f32` (the one pick
  rule, `GreedyPickRepr::of_row`, on the device); nothing outside the backend builds a kernel shape. The scanner is unchanged.
- **2026-11-05, `TF-P02-104`, the OLMoE CPU oracle (ADR-0066 slice S3).** `tenta-reference` 33 → **41**: `olmoe::{RouterSpec,
  RouterScoring, SoftmaxScope, ExpertRoute, OlmoeShape, OlmoeModel, OlmoeSession, OlmoeError}`, the mixture-of-experts oracle
  every backend's route kernel and answers are held to (ADR-0066 §9 tests 1 and 8); its consumers are tests, which this count
  does not admit. The scanner is unchanged.
- **2026-11-05, `TF-P02-104`, the interleaved `Q4_K` embedding gather.** `tenta-backend-amd` 316 → **317**:
  `EmbedGatherQ4KernelIr`, the source record of the `EmbedGatherQ4` program beside `EmbedGatherQ5KernelIr`; nothing
  outside the emitter builds one. The scanner is unchanged.
- **2026-11-01, `TF-P02-104`, the vision tower reference (ADR-0065).** The new `tenta-vision-tower` crate is recorded at **6**
  (`VisionTower`, `VisionError`, `TowerShape`, `TowerParts`, `BlockWeights`, `StoredMatrix`): the development oracle every backend's
  tower is compared with; its consumers are tests, which this count does not admit.
- **2026-10-29, `TF-P02-135` NVIDIA and the serving executor name the greedy rows.** `tenta-device` 170 → **169**: `GreedyPickRepr`
  is named by the NVIDIA backend and the serving executor. `tenta-serving` 111 → **112**: `DecodedRow`, the answer of a decode for a seat
  marked for the argmax, is named by nothing outside the crate yet.
- **2026-10-28, `TF-P02-135` ABI 32, group 33 `GreedyRows`.** `tenta-device` 167 → **170**: `GreedyRowsApi`, `GreedyPickRepr` and
  `GreedyPickDefect` are the group's ABI types; the backends that implement the two words (AMD, CPU, NVIDIA, Metal) and the serving
  executor name them next, each lowering this number.
- **2026-11-02, `TF-P02-082`, batched Supertonic requests.** `tenta-tts` 4 → **3**: the voice road stacks two requests' estimator inputs and names `supertonic::TensorData` for the tensors it joins.
- **2026-11-02, `TF-P02-137`, GitHub releases and archive members.** `tenta-catalog` 3 → **4** (`SourceHost` and `ExtractedFile` are new, the binary names two of the four), `tenta-fetch` 4 → **6** (`PullHost` and `ExtractSpec`, named by nothing outside yet).
- **2026-11-02, `TF-P02-137` slice 3, `tenta models`.** `tenta-fetch` 8 → **4**: the command names four of the eight; the other four stay with the transport and the planner.
- **2026-11-02, `TF-P02-137` slice 2, the downloader.** `tenta-catalog` 5 → **3**: the downloader names `Catalogued`, `Acquire`, `ModelEntry`, `Pin`. The new `tenta-fetch` crate is recorded at **8** (`PullRefusal`, `Token`, `FileSpec`, `PullPlan`, `Settings`, `Request`, `PullEvent`, `State`: `tenta models` names them next, each lowering this number).
- **2026-11-02, `TF-P02-137`, the model catalogue.** The new `tenta-catalog` crate is recorded at **5** (`Role`, `HostedCopy`, `DirectFile`, `Repository`, `Pin`: the downloader and the `tenta models` commands name them next, each lowering this number).
- **2026-11-02, `TF-P02-082`, Piper on AMD (group 34).** `tenta-tts` 3 → **2**: the AMD voice's card tests read the voice's config with `PiperConfig` to turn a sentence into ids. No public type is added: the AMD engine (`kernels::piper`), its VITS programs and its group 34 words are crate-private.
- **2026-11-02, `TF-P02-082`, Piper on NVIDIA (group 34).** `tenta-reference` 35 → **33**: the NVIDIA voice's real-file test holds the card's samples to `vits::{VitsModel, ZeroNoise}`, the independent CPU voice. No public type is added: the NVIDIA engine (`crate::piper`) and its group 34 words are crate-private.
- **2026-11-01, `TF-P02-082`, Piper VITS first cell.** The new `tenta-tts` crate is recorded at **3** (`TtsRefusal`, `PiperConfig`, `SeededNormals`: the serving route names them next, each lowering this number); `tenta-reference` 29 → **35**: `vits::{VitsRefusal, Noise, ZeroNoise, ConvNode, VitsModel, Mat}`, the independent CPU voice the oracle test runs.
- **2026-10-27, `TF-P02-081` Metal binds group 32.** `tenta-device` 168 → **165**: the Apple GPU backend names
  `SpeechWindowApi`, `FeatureWindowRepr` and `CrossRegionRepr`.
- **2026-10-27, `TF-P02-081` ABI 31, group 32 `SpeechWindow`.** `tenta-device` 165 → **168**: `SpeechWindowApi`,
  `FeatureWindowRepr` and `CrossRegionRepr` are the group's ABI types; the backends that implement the three words
  (CPU, Metal, AMD) and the serving route name them next, each lowering this number.
- **2026-11-04, ADR-0067 step 4 host.** `tenta-serving` 113 → **115**: `ports::SeatSupply` (what `get_seat_supply` answers) and `ports::ExhaustedSeatPool` (the pool an `acquire_seat` could not take from); named by the runtime port and the executor, not yet by the binary.
- **2026-10-27, `TF-P02-081` slice 5, the transcription route's pure parts.** `tenta-serving` 104 → **105**: `multipart::SpeechForm`,
  the `/v1/audio/transcriptions` form, which the event loop will read once a speech backend exists to serve it.
  `tenta-whisper` 10 → **11**: `format::ResponseFormat`, the response bodies' selector, named by the same route.
- **2026-10-27, `TF-P02-081` slice 4, the window and decoding loops.** `tenta-whisper` 4 → **10**: `transcribe::SpeechBackend`,
  `TextCodec`, `tokens::LayoutError` (named inside the crate only), `TranscribeOptions`, `Transcribed`, `Transcript` and `TranscribeError` are the vocabulary the serving route
  (slice 5) names; `tenta-audio` 4 → **3**, since the loop now names `mel::Spectrogram`.
- **2026-10-27, `TF-P02-081` slice 3, the Whisper decision rules.** The new `tenta-whisper` crate is recorded at **4**:
  `filters::Filters`, `decision::FallbackThresholds`, `segments::TimedSegment` and `segments::Split` are the vocabulary the decode loop (slice 4) names; until it lands
  only the crate's own tests do.
- **2026-10-27, `TF-P02-081` slice 2, the audio front end.** The new `tenta-audio` crate is recorded at **4**: `Limits`,
  `Pcm`, `AudioError` and `mel::Spectrogram` / `mel::MelBank` are the vocabulary the Whisper loop and the serving route
  (slices 4 and 5) will name; until they land only the crate's own tests do.
- **2026-10-26, `TF-P02-105`, the NVIDIA PTX emitter (ADR-0059).** `tenta-backend-nvidia` 0 → **15**: the
  types of its `kernel` module (the target profile, the kernel descriptor and its bounds, the module image, the
  launch configuration and its refusals) are the interface the `driver/` module of the same crate loads and
  launches through, and those of its `emitter` module (the builder, the finished kernel, the errors and registers)
  are what the plugin's kernel schedule will build kernels with; neither consumer exists yet, so no other crate
  names them. (14 with the first kernel; the activation quantiser's shape-refusal type made it 15.)
- **2026-10-22, `TF-P02-026` S24-13b, a server across the members of a tensor group.**
  `tenta-serving` 80 → **82**: `member_words::MirroredWord` (the word a leading member states, read
  back by `follow` inside the crate) and the `member_words::WordSink` trait `MirroredExecutor` states
  through (`tenta` hands the member's `MemberWords` to it without naming the trait). The other new
  types (`MirroredExecutor`, `FollowReport`, `member::MemberStatement`, `StatedCard`, `GroupFacts`,
  `MemberWords`) are named by `tenta`.
- **2026-10-22, `TF-P02-026` S24-12a, Plugin ABI 23 group 25 `TensorSpan`.** `tenta-device`
  162 → **164**: the session port's `PreparedSpanTensor` is new (the group's call is reached
  through `ModelCall::SpanTensor`, which nothing outside names by type), and so is conformance's
  `TensorSpanModel`, the model `tensor_span_check` asks the placement word about (the device crate's
  own fixture tests build it). `tenta-serving` 79 → **80**: `stages::GroupFigures`, the planner's
  figures of one group degree read off the backend's placement answer (`tenta` calls
  `group_figures` and hands the value on without naming it). `tenta-tensor-parallel` 23 → **21**:
  `planner::LinkFigures` and `residency::WholeAttention` are named outside now — by the serving
  crate's measured topology and the AMD backend's link answer, and by the AMD backend's placement
  answer's whole-layout reason. The scanner is unchanged.

- **2026-10-20, `TF-P02-026` S24-11, the planner in the serving composition (ADR-0049).**
  `tenta-tensor-parallel` 31 → **21**: the serving crate's span code now names the planner's
  topology, link, model, residency, context, declaration and plan vocabulary (`TopologySpec`,
  `DeviceSpec`, `LinkKind`, `LinkSpec`, `ModelSpec`, `GroupBytes`, `Residency`, `CacheRows`,
  `TensorUnits`, `ContextTarget`, `Declared`, `PlanInputs`, `ParallelPlan`,
  `TopologyDescription`); the new `LinkMeasurement` and `DryRunDescription` are named only inside
  the crate and by its dry-run example. After review M1 the stage accounting types `StageLayer`
  and `StageTail` move from `tenta-serving::stages` into the planner (re-exported there), so the
  span's ledger and the plan weigh a stage by one rule: `tenta-serving` 81 → **79**, and
  `tenta-tensor-parallel` stays **21** (the binary names both through the re-export, and the new
  `LayerProfile` is named by the serving crate).
- **2026-10-24, merge of origin/main `a625382c7` into TF-P02-026 phase 3.** `tenta-serving` 87 →
  **94**: origin/main recorded 89 against the base's 82 (the serving work of TF-P02-097: tool calls,
  the statistics route, the shared pool's top-up); the two sets are disjoint, so the sum is the count.
- **2026-10-24, `TF-P02-026` dynamic pool phase 3 (ADR-0052).** `tenta-cache` 21 → **23**: the
  new `block_radix` declares `BlockRadixHit` and `BlockRadixRefusal`, answers of `BlockRadix` (which
  the serving crate names) that nothing outside the crate names yet. `tenta-serving` 81 → **87**:
  `prefix_cache` declares `PrefixScope`, `GridFrontier`, `PrefixCacheCounts`, `SharedPrefixes`,
  `PrefixBlockTier` and `DropTier`; the binary names the counters through a method, and the tier
  trait is the hook the later host, disk and remote tiers implement.
- **2026-10-24, `TF-P02-026` dynamic pool phase 4 (ADR-0053).** `tenta-serving` 87 → **88** on
  the branch, **95** after the merge of main `59da12862` (which recorded 94):
  `prefix_cache` declares `SnapshotStore`, the recurrent snapshot store's figures, which the
  binary reads by field through `AdapterModelStepExecutor::set_snapshot_budget` and never names.
- **2026-10-20, merge of origin/main `33f214e8` into TF-P02-026 S24.** origin/main recorded
  `tenta-backend-amd` 276 where it declared 275, `tenta-execution-artifact` 10 where it declared 13,
  `tenta-serving` 80 where it declared 81 and `tenta-speculative` 43 where it declared 42 (the
  TF-P02-096 Metal speculation merges); the counts are recorded as found, and the S24 device half's
  one new type below makes amd **276**.
- **2026-10-20, `TF-P02-026` S24-1/S24-2 device half (ADR-0049).** `tenta-backend-amd` 275 (as found at the merge above) →
  **276**: the backend's group plumbing (`kernels::group`) declares the public `TensorRank` (a
  card's rank and its group's size, which `StageCut` now carries in place of the pair's
  `tensor_pair` flag) and `SlotRoad` (a sender's slots in peer or host memory) beside the moved
  `TensorMeeting` and `TensorPeer`, a net one more that nothing outside the crate names.
  `tenta-tensor-parallel` 33 → **31**: the backend now names the partition core's `AttentionShare`
  and `TensorParallelResult`.
- **2026-10-20, `TF-P02-095` S24-1/S24-2, universal tensor parallelism (ADR-0049).** The new
  `tenta-tensor-parallel` crate is recorded at **32**, then **33** after the review fixes added
  `ExchangeScope` (the scope bit an all-reduce is called with): the partition core, the planner's contract
  and the tensor-group runtime, which no serving path calls yet (the pair's road is unchanged until
  S24-4 to S24-10 move the backend onto them). `tenta-collectives` 53 → **35**: the group runtime is
  the first crate outside it to name its communicator, membership, topology, schedule, operation and
  error vocabulary; `LevelFold`, the rank-tree fold rule of a `Topology`, is new and named there
  too. The scanner is unchanged.

- **2026-10-19, `TF-P02-095` S25, Plugin ABI 22 group 24 `ComputePrecision`.** `tenta-device`
  161 → **162**: the session port's `PreparedSetPrecisionPlan` is new (the plan's call is reached
  through `ModelCall::SetPrecisionPlan`, which nothing outside names by type). `tenta-backend-amd`
  271 → **276**: `kernels::precision::ModelPrecision` is new (the per-model precision every engine
  is cut with), and `PromptPrecision`, `DecodePrecision` and `Demands` were named only by `tenta`'s
  in-process `configure` call, which the plan over the ABI replaced; the S21 `EnginePrecision` and
  `CachePrecision` are gone. The scanner is unchanged.

- **2026-10-19, `TF-P02-095` S23, the FP8 cache's prompt attention.** `tenta-backend-amd`
  269 → **271**: `AttentionFlashFp8CacheKernelIr` and `AttentionFlashFp8CacheH12KernelIr`, the
  source records of the two programs that attend a prompt over the FP8 cache; nothing outside the
  emitter builds one. The scanner is unchanged.

- **2026-10-19, `TF-P02-095` S19, the lossy decode mode's exact head rerank.** `tenta-backend-amd`
  268 → **269** (S18's prompt-pass records had taken it from 265 to 268): `Bf16RerankKernelIr`,
  the source record of the `Bf16Rerank` program; nothing outside the emitter builds one. The
  scanner is unchanged.

- **2026-10-16, `TF-P02-094`, the CPU dense decoder's real-model test.** `tenta-reference` 30 → **29**:
  `BielikShape` is now named outside the crate, by the CPU backend's ignored frozen-token test that
  reads the Bielik file's shape through it. The scanner is unchanged.

- **2026-10-15, `TF-P02-089`, the `Q5_K` embedding gather.** `tenta-backend-amd` 233 → **234**:
  `EmbedGatherQ5KernelIr`, the source record of the `EmbedGatherQ5` program beside
  `EmbedGatherQ6KernelIr`; nothing outside the emitter builds one. The scanner is unchanged.

- **2026-10-15, `TF-P02-026`, the pipeline-parallel prompt road of the dense engine.**
  `tenta-backend-amd` 230 → **233**: `PipelineLink`, `PipelinePeer` and `PipelineRole`, the
  vocabulary the two engines' pipeline words take beside `TensorMeeting` and `TensorPeer` (the
  plugin module names them only inside the crate, as it does the tensor pair). Selected by
  `TF_PREFILL=pp` only; off by default. The scanner is unchanged.

- **2026-10-15, `TF-P02-090`, the original Whisper GGML source reader.** `tenta-model-formats`
  54 → **70**: the reader's own vocabulary (`WhisperGgmlConstruction`, `WhisperGgmlInput`,
  `WhisperGgmlLimits`, `WhisperGgmlError`, `WhisperGgmlInterrupted`, `WhisperGgmlRefusalView`,
  `WhisperGgmlOutcome`, `WhisperGgmlReady`, `WhisperGgmlSource`, `WhisperHyperparameters`,
  `WhisperMel`, `WhisperVocabulary`, `WhisperTensor`, `WhisperPartialTensor`, `WhisperSpan`,
  `WhisperStorageType`). A source-only checkpoint: no consumer exists until the TF-P02-081 speech
  executor reads it, as the card says, so the count rises by exactly the types a consumer will name.

- **2026-10-14, `TF-P02-026`, Plugin ABI 21 group 23 `DeviceSpan`.** `tenta-device`
  159 → **162**: the stage representation `DeviceStageRepr` and the session port's
  `SpanModelCall` and `PreparedSpanModel` are new; the group's table `DeviceSpanApi` is named by
  the AMD backend's (absent) wrapper. No backend offers the group yet and the serving path that
  will name the span words is the next slice. The scanner is unchanged.

- **2026-10-13, `TF-P02-021`, the AMD verify pass and the row-exact single step.**
  `tenta-backend-amd` 212 → **215**: `kernels::schedule::VerifyRun` (a seat's run of a verify
  pass) and the two tile-column products' kernel records `Q4GemmF16T1cKernelIr` and
  `Q6GemmF16T1cKernelIr`, named inside the backend and by its examples. `tenta-device` 163 → **161**:
  the backend's group-22 table names `VerifyRunRepr` and `CommitVerifiedRepr`.

- **2026-10-13, `TF-P02-021`, Plugin ABI 20 group 22 `SpeculativeVerify`.** `tenta-device`
  159 → **163**: the group's table `SpeculativeVerifyApi`, its two representations
  `VerifyRunRepr` and `CommitVerifiedRepr`, and the host's spelling of a run
  (`VerifyRunInput`) are new; the bridge's `DraftMessage` stays inside the crate's own census. No
  backend offers the group yet and the serving path that will name the host's words is the next
  slice. The scanner is unchanged.

- **2026-10-13, `TF-P02-021`, speculation phase 1 (the pinned drafter catalogue).**
  `tenta-speculative` 41 → **47**: the module `drafter` adds `DrafterKind`, `TargetIdentity`,
  `PinnedFile`, `DrafterEntry`, `DrafterError` and `CurlTransport` — the pinned DFlash catalogue
  and its verified fetch, which no binary names until phase 2 fetches and runs a drafter. The
  serving path names the new `lookup` types (`LookupDrafter`, `GreedyWalk`, `WalkStep`), so they
  are not counted. `tenta-serving` is unchanged: `SpeculationCounts` is named by the binary and the
  tally behind it is crate-internal. The scanner admission/exclusions are unchanged.

- **2026-10-13, `TF-P02-080`, S6-A (the shared host side of the GPU graph executors).**
  `tenta-schedule` 1 → **9**: the shared fused rewrite and dispatch ordering of decision S6-6 add
  `FusedProgram`, `FusedStep`, `FusionSite`, `Epilogue`, `StagingLayout`, `DispatchAccess`,
  `ByteRange` and `Hazard`, which the GPU backends' group 21 slices (S6-AMD-2, S6-MTL-2) select
  kernels and set AQL barriers from; the S6-A host names only the admission and the staging
  figure, so they are unnamed until those slices. `tenta-ir` 5 → **6**: `GpuRealization`, the
  row type of the two GPU realization claims (read through the registry, not by name).
  `tenta-serving` 72 → **74**: `GraphAccountLimits` and `GraphTier`, the two-tier graph account's
  limits and the tier a refusal names (the binary builds the account from the report's limits
  without spelling the type). The scanner admission/exclusions are unchanged.

- **2026-10-13, `TF-P02-092`, CG2 (the graph executor on the worker pool).** `tenta-cpu-simd`
  11 → **8**: the module `bands` adds `Grid`, `GridError`, `PlaneSplit` and `Cell` (the disjoint
  output cells of one parallel step); the CPU backend's executor names `Grid`, `PlaneSplit`,
  `Cell`, `WorkerPool` and `Lease`, and its kernel tests (`graph_simd_tests.rs`, admitted source
  as in CG1) name `CpuTopology`, so only `GridError` is new and unnamed and three types are wired
  up. The scanner admission/exclusions are unchanged.

- **2026-10-13, `TF-P02-080`, slice C rebased onto CG2.** `tenta-cpu-simd` 8 → **7**, as measured
  by the validator on the rebased tree: CG2's count plus the decoder's pool vocabulary, less the
  types the two consumers now both name. `tenta-serving` names `WorkerPool` directly (it starts the
  process's pool and charges it once); `tenta-tensor-processors`' `DecodeWorkers` of the step below
  is gone again with that move. The scanner admission/exclusions are unchanged.

- **2026-10-13, `TF-P02-080`, slice C rebased onto CG1.** `tenta-cpu-simd` 11 → **6**, as
  measured by the validator on the rebased tree: the decoder and its controls name the five pool
  types of the slice C step below (`WorkerPool`, `PoolConfig`, `LoadSignal`, `CpuTopology`,
  `CacheDomain`) on top of what CG1 and B2 name. The follow-up (lease per parallel phase,
  per-domain load signal, `start_decode_workers`) adds no public type to the crate; the new
  `tenta-tensor-processors` type `DecodeWorkers` is named by `tenta-serving`. The scanner
  admission/exclusions are unchanged.

- **2026-10-13, `TF-P02-080`, slice C (JPEG decoder on the shared worker pool).**
  `tenta-cpu-simd` 15 → **10**: the decoder leases from `WorkerPool`, and its unit and
  allocation-counted controls build their own pools with `PoolConfig`, `LoadSignal`,
  `CpuTopology` and `CacheDomain`. The scanner admission/exclusions are unchanged.

- **2026-10-13, `TF-P02-080`, slice B2 (JPEG decoder SIMD kernels).** `tenta-cpu-simd` 23 →
  **15**: the JPEG decoder (`tenta-tensor-processors`) is the crate's first consumer and names
  `Isa`, `SimdKernel`, the `Avx2`/`Avx512` tokens, the lane types `I32x8`/`I32x16` and the two
  pixel lane types `I16x16`/`I16x32` of the previous step. The scanner admission/exclusions are
  unchanged.

- **2026-10-13, `TF-P02-080`, slice B2 (pixel lanes in `tenta-cpu-simd`).** `tenta-cpu-simd`
  21 → **23**: the module `x86_pixel` adds the 16-bit lane types `I16x16` (AVX2) and `I16x32`
  (AVX-512) for the JPEG decoder's upsampling kernels, named by it in the next step. The scanner
  admission/exclusions are unchanged.

- **2026-10-13, `TF-P02-092`, CG1 (the CPU graph kernels on `tenta-cpu-simd`).** `tenta-cpu-simd`
  21 → **13**: CG1 adds the two mask types (`Mask8`, `Mask16`), and the CPU backend's vector
  kernels name ten of the crate's types (among them `Isa`, `SimdLevel`, `SimdKernel`, the two x86
  tokens, `F32x8`, `F32x16` and both masks). `tenta-reference` 32 → **30**: the kernels' differential tests name
  the reference's `Conv2d` and `Pool2d` parameters (dev-only, ADR-0002). `tenta-backend-cpu` stays
  at 20: its new kernel types are crate-private and `SeatBytes` is named by the serving controls.
  Scanner admission/exclusions are unchanged.

- **2026-10-13, `TF-P02-092`, CG1 rebased onto the JPEG decoder step.** `tenta-cpu-simd` →
  **11**: the two consumers (the JPEG decoder and the CPU backend's graph kernels) together name
  the crate's types, as measured by the validator on the rebased tree; the counts of the two steps
  above do not add up because both name `Isa`, `SimdKernel`, the tokens and the shared lane types.

- **2026-10-12, `TF-P02-092`, CG0 (new crate `tenta-cpu-simd`).** `tenta-cpu-simd` new at **20**:
  the shared SIMD and worker-pool vocabulary (`Isa`, `SimdLevel`, `CpuFeatures`, `SimdKernel`, the
  `Avx2`/`Avx512`/`Neon` tokens, the x86 lane types and `LaneShortfall`, `CpuTopology`,
  `CacheDomain`, `WorkerPool`, `Lease`, `PoolConfig`, `PoolStats`, `LoadSignal`,
  `ScratchShortfall`). CG0 deliberately migrates no consumer (owner decision 2026-10-12); the CPU
  graph kernels (CG1) and the JPEG decoder (TF-P02-080 image path, slice B) will name them.
  Scanner admission/exclusions are unchanged.

- **2026-10-09, `TF-P02-080`, S4d part C rounds 1-3 (retroactive).** `tenta-serving` 70 → 71 → 72
  → **71** moved without entries; recorded now. 70 → 71 (`4c56cc9e`): `TransientCharge`, the
  graph account's RAII load/run charge, declared `pub` and named only inside the crate until the
  S4d composition. 71 → 72 (`51e7cf5e`): `AccountFault`, the first-fault record of a closed graph
  account, likewise crate-internal. 72 → 71 (`c91b33b1`): the round-3 scan remeasured the tree and
  found `GraphSessionRefusal` named in a `tenta-device` doc comment added by that commit (a lexical
  mention, not a real caller), so the figure fell by one. Scanner admission/exclusions are unchanged; the net delta from 70 is one type.

- **2026-10-09, `TF-P02-080`, S4c2c graph port through the entry.** `tenta-serving` 64 → **70**:
  `GraphModel`, `ServedGraph`, `GraphSeats`, `GraphSeatLease`, `GraphRun` and `TensorGraphAnswer`
  are the PM-decided (D1–D5) graph-port vocabulary of the one entry. No production code outside the
  crate names them yet (the CLI only refuses the `Graph` outcome variant); S4d's composition
  will. Scanner admission/exclusions are unchanged.

- **2026-10-08, `TF-P02-080`, S4c2b typed session integration.** `tenta-device` 162 → **159**:
  the actual serving path now names `RetainedPanic`, `RunGraphSizes` and `TrustedSessionTransport`.
  Fresh independent review verified the exact consumers and corrected original Graph Abort
  association. `tenta-serving` remains 64; scanner admission/exclusions are unchanged.

- **2026-10-08, `TF-P02-080`, S4c1 codec integration.** `tenta-serving` 60 → **63**:
  `TensorFrame`, `FrameTensor` and `TensorFrameRefusal` are the new borrowed frame vocabulary,
  currently named within serving until S4c2/S4d compose the common entry and transport.
  The author measured this exact delta; the canonical integration validator rechecks it.
  Frame validity grants no catalog/model authority or graph execution capability.

- **2026-10-08, `TF-P02-077/079/089`, bounded Metal encoder integration.**
  `tenta-backend-apple-gpu` 40 → **41** records the exact final encoder declaration census.
  `tenta-device` 164 → **163**: the real Apple Plugin ABI table names `ModelEncodeApi`.
  The delta was locally measured by the author and is rechecked by the canonical integration
  gate. Broader encoder/format cells are not activated by this count; no scanner rule changes.

- **2026-10-08, `TF-P02-080`, slice S4b (PM integration).**
  `tenta-tensor-processors` 14 → **23**: pinned detector/recognizer profiles, decoder specifications
  and checked CTC demand/failure declarations are currently named inside their own crate.
  This exact measured declaration count grants no serving, graph execution or backend coverage;
  S4c/S4d will supply production consumers. The scanner and its admission rules are unchanged.

- **2026-10-08, `TF-P02-089`, engine and HTTP projection wiring.**
  `tenta-execution-artifact` 7 → **6**: the neutral and AMD schedules name
  `ResidentAttentionKind`. `tenta-serving` 61 → **60**: the CLI composition names
  `EmbeddingProjection` and installs its mean-pooling head.


- **2026-10-08, `TF-P02-089`, metadata interface checkpoint.** `tenta-execution-artifact` 6 → **7**:
  `ResidentAttentionKind` is the accepted v2 geometry row; this checkpoint adds the typed fields
  and neutral v1 defaults before the engine imports the row. It grants no Gemma profile admission.

- **2026-10-08, `TF-P02-089`, shared-head integration.** The eight reference types introduced
  by the Gemma CPU slices combine with the MLX branch's baseline of 22: `tenta-reference`
  becomes **27**, including five new public types that are not named outside the reference.

- **2026-10-07, `TF-P02-089`, slice 0 (the reference on every format's own weights).**
  `tenta-reference` 28 → **30**: `LayerRanges` and `ForwardRanges`, the range diagnostic's report
  of the largest magnitude each half-precision operand reaches, named by the example
  `hf-encoder-reference` alone, by design (ADR-0002: nothing on the serving path may name the
  reference).
- **2026-10-07, `TF-P02-089`, step 2 (the EmbeddingGemma 2 CPU reference).** `tenta-reference`
  25 → **28**: `EmbeddingGemma2`, `EmbeddingGemma2Shape` and `LayerAttention`, the reference's own
  surface, named by its example `hf-encoder-reference` alone, by design (ADR-0002: nothing on the
  serving path may name the reference).
- **2026-10-07, `TF-P02-079`, the MLX registry entries (PM decision D2).** `tenta-quant` 34 →
  **37**: `AffineFamilyDraft`, `AffineFamilySemantics` and `AffineFamilyDefect`, the body, its
  draft and its refusal of the new `mlx-affine` family, named inside the crate until the MLX
  source binding and the D3 resident layout use them.
- **2026-10-07, `TF-P02-079`, MLX quantized tensors from NPZ.** `tenta-model-formats` 53 →
  **54**: `MlxTensorSource`, the trait through which the one MLX quantized reading reads a
  safetensors file and an NPZ archive; named by the crate's own reader, its tests and the example
  `mlx-npz-check`.
- **2026-10-07, `TF-P02-079`, the MLX affine resident layout.** `tenta-reference` 23 → **22**:
  `tenta-backend-amd`'s `kernels::affine` holds the resident layout's reading to the reference's
  `mlx::Affine` and `dequantize`, so `Affine` is named outside its crate. The layout's own types
  (`AffineResident`, `AffineScaleEncoding`, `AffineSource`) are new in `tenta-execution-artifact`
  and named by the same module, so that count does not move.

- **2026-12-05, `TF-P02-104`, Gemma 4's exact oracle.** `tenta-backend-cpu` 18 → **19**: the oracle's
  `DeclaredArithmetic`, the arithmetic each backend declares for the drift's draws, which the GPU backends' tests read
  through `declared_arithmetic_of` without naming the type.
- **2026-12-06, `TF-P02-104`, the declared arithmetic in two parts.** `tenta-backend-cpu` 19 → **20**: the oracle's
  `DeclaredProducts`, the product part of `DeclaredArithmetic`, read by the GPU backends' tests through the same
  function without naming the type.
- **2026-11-01, `TF-P02-080`, slice NV-1 (the NVIDIA tensor-graph kernels).** `tenta-backend-cpu` 20 → **17**:
  the NVIDIA `graph_kernel_check` example (a development edge) names the CPU kernels' `Dims`, `ConvParams` and
  `AddKind` as its oracle. `tenta-backend-nvidia` 66 → **67**: the graph kernels' `GraphKernelError`, named by no one
  outside the crate until the plugin wiring (NV-2). The scanner is unchanged.
- **2026-10-07, `TF-P02-077` (Qwen3.5 CPU reference).** `tenta-reference` 25 → **30**: the
  hybrid reference's `Qwen35Shape`, `Qwen35Numeric`, `Qwen35Model`, `Qwen35Session` and
  `Qwen35Error`, named by its example only. `tenta-device` 165 → **164** on main `052dd5bf` as
  merged, before any change of this branch: the count the validator reads there; recorded, not
  caused here.
- **2026-10-07, merge of main `0a0c43e3` into `feat/apple-qwen35`.** `tenta-reference`: main's
  22 and this branch's five hybrid reference types give **27**.
- **2026-10-07, `TF-P02-080`, slice S4a (the host processors).** New crate
  `tenta-tensor-processors` **14**: its frames, stages, decoder, answer and `yunet-v1` profile
  types (`Frame`, `FrameFormat`, `Nv12Colour`, `Geometry`, `Candidate`, `Detection`, `Profile`,
  `TensorProcessorRefusal` and the rest), which only its own tests and `tenta-serving`'s S4
  controls (a development edge) name until S4c and S4d wire the processors into the entry.
  `tenta-numerics` declares no type.
- **2026-10-06, `TF-P02-077` Q9 step 2.** `tenta-backend-amd` 205 → **202**: `StagedTensor`,
  `StagedLeafMismatch` and `StreamingRefused` moved with the spill file, the staging check and the
  slot ledger to the backend-neutral `tenta-spill`, which the Metal engine streams with.

- **2026-10-07, `TF-P02-080`, slice S3 review fixes.** `tenta-backend-cpu` 21 → **20**: the
  serving custody controls name `CpuFault` to make a graph abort and a model release answer
  `BUSY`. `tenta-reference` 27 → **25**: the CPU's fuzz harness (F8–F10) names the ONNX
  reference's `ReferenceTensor`; the GGUF reference declares a type of the same name, so both
  leave the count. `tenta-serving` 58 → **60**: `HeldLoad` (a stopped load's handles and charge,
  kept for `retry_abort`) and `HostPanic` (a host step's raw panic payload), named by the S3
  controls in the crate's own tests until S4 wires `GraphSession` into `ServingEntry`.
- **2026-10-06, `TF-P02-080`, slice S3 (B4: the CPU backend's groups 13 and 21, the shared graph
  program, the ONNX reference, `GraphSession`).** `tenta-device` 172 → **165**: the CPU backend and
  `GraphSession` name group 13's and 21's representations and the host's graph spellings, which
  only the device crate and its fixture named before. `tenta-model-runtime` 149 → **148**:
  `GraphSession` names the construction B1–B3 return. `tenta-execution-artifact` 7 → **6**: the
  CPU names the codec's records it admits; the new `LeafRange` (a located write) is named only by
  the ledger and its callers in the CPU crate's own module. `tenta-ir` 4 → **5**: the realization
  table's row `OnnxRealization`, named by the registration and its tests only. `tenta-schedule`
  0 → **1**: the dimension descriptor `Dim`, named inside the admission only. `tenta-backend-cpu`
  14 → **21**: the graph executor's `CpuGraphError`, `GraphState`, `ClaimedRun`, `RequestIo` and
  `OutputAnswer`, and the kernels' `Dims`, `ConvParams` and `AddKind`, named by the crate's own
  plugin surface (the serving controls call `claim`/`unclaim` without naming the type). `tenta-reference` 21 → **27**: the ONNX
  reference's `ReferenceTensor`, `ReferenceRefusal`, `OperatorRefusal`, `Conv2d`, `Pool2d` and
  `AddElement`, named by its own tests (a reference is a dev-dependency by design, ADR-0002).
  `tenta-serving` 50 → **58**: `GraphSession`, its refusals, steps, failure record and
  `HostTensor`, and the `GraphCharges` account with its charge and refusal, named by the S3
  controls in the crate's own tests until S4 wires them into `ServingEntry` (decision S3-5).
- **2026-10-06, `TF-P02-077`, merging `main` at `f9b29840` (ABI 19).** `tenta-backend-amd` **204**:
  this branch lowered it 209 → 203 (B1/B5 extraction), TF-P02-079 slice 4 raised it 209 → 210; the
  steps name different types and add.
- **2026-10-06, `TF-P02-077`, merging `main` at `5d262985`.** `tenta-device` **172** and
  `tenta-execution-artifact` **7**: this branch lowered them 177 → 173 and 5 → 4, TF-P02-080 slice
  S2 moved them 176 → 175 and 5 → 8; the steps name different types and add.
- **2026-10-06, `TF-P02-077`, B3 (group 4).** `tenta-backend-apple-gpu` 41 → **40**:
  `executor::DenseRun` deleted with the diagnostic dense run; the engine is reached through ABI group
  4's `execute`.
- **2026-10-06, `TF-P02-077`, B5 slice M1.** `tenta-backend-amd` 204 → **203**: `MixedPlan` moved
  to `tenta_schedule::mixed` (re-exported from `kernels::plan`). `Layer` moved with it and was never
  counted: its name is spoken by other crates.
- **2026-10-06, `TF-P02-077`, B2.** `tenta-backend-apple-gpu` 39 → **41**: `device::MetalBatch`
  and `device::BatchSet`, one command buffer per model pass, named by the backend's own engine.
- **2026-10-06, `TF-P02-077`, B2.** `tenta-backend-apple-gpu` 38 → **39**: `executor::DenseRun`,
  the answer of the diagnostic dense run, which group 4's `execute` replaces (B3).
- **2026-10-06, `TF-P02-077`, B1 slice S6.** `tenta-backend-amd` 207 → **204**: `DensePlan`,
  `LayerPlan` and `ProgramShape` moved to `tenta_schedule::dense` and are re-exported from
  `kernels::plan` and `kernels::chunk`.
- **2026-10-06, `TF-P02-077`, B1 slice S5.** `tenta-backend-amd` 208 → **207**: `Plane` and `Kind`
  moved to `tenta_schedule::plane` and are re-exported from `kernels::resident`; the plane now
  carries its super-block bytes, admitted against the AMD kernel stride in `plan_of`.
- **2026-10-06, `TF-P02-077`, B1 slice S4.** `tenta-backend-amd` 209 → **208**: `ArenaSource`
  moved to `tenta_schedule::manifest` and is re-exported from `kernels::plan`; the AMD backend names
  it there, so it counts in neither crate.
- **2026-10-05, `TF-P02-077`, merging `integrate/abi18` at `373fc135`.** `tenta-device` **173**:
  this branch lowered it 177 → 174 (the Apple group 13) and TF-P02-079 lowered it 177 → 176 (the
  AMD encode word); the two lowerings name different types and add: 177 − 3 − 1 = 173.
- **2026-10-05, `TF-P02-077`, B0 part two.** `tenta-backend-apple-gpu` 37 → **38**: `GateShape`,
  the shape of the sigmoid gate Qwen's attention output takes, named by the Metal engine in the
  same crate.
- **2026-10-05, `TF-P02-077`, B0 part one (kernel plumbing for the Metal engine).**
  `tenta-backend-apple-gpu` 31 → **37**: `MetalView`, `MetalViewMut` and the two traits a kernel
  constructor takes them through (`KernelInput`, `KernelOutput`), and the paged half cache's
  `KvPaging` and `PagedAppendShape`. The Metal engine that binds arena planes and pages through them
  is in the same crate, so nothing outside it names them; the count falls only if a neutral crate
  ever does.
- **2026-10-05, `TF-P02-077`, slice A.1 (ABI group 13 on the Apple GPU backend).**
  `tenta-device` 177 → **174** and `tenta-execution-artifact` 5 → **4**: the Apple GPU plugin's
  model artifact load group names the group's table and source-parent vocabulary
  (`ModelArtifactLoadApi`, `SourceParentEndpoint`, `SourceOperationContext` among them) and
  the manifest codec's records, which only their own crates and the AMD backend named before. No
  type is added to either crate.
- **2026-10-06, `TF-P02-080`, slice S2 (B3 and the `onnx-graph` v1 codec).**
  `tenta-execution-artifact` 5 → **8**: the codec's expression vocabulary of the accepted S2 grammar
  (`OnnxGraphExpression`, `OnnxGraphOperand`) and its state-pair record (`OnnxGraphStatePair`),
  which no S2 producer emits (symbolic heads and state pairs arrive with S7) and only the codec and
  its tests name. `tenta-model-runtime` 139 → **149**: B3's builder `OnnxGraphBuilder`, its partials
  `OnnxGraphBuildPartial`, `OnnxInferencePartial` and `OnnxArtifactPartial`, its retained node
  record `OnnxInferredNode`, its result `OnnxGraphArtifact`, and its refusals
  `OnnxGraphBuildRefusal`, `OnnxInferenceRefusal`, `OnnxArtifactRefusal` and `OnnxPortList`, named
  only inside the crate and its tests until S3 loads a graph through group 21. `tenta-ir` 5 →
  **4**: B3 names `OnnxOperator`. `tenta-model-formats` 44 → **43**: B3 names the reader's
  `ValueInfo` (declared input and output types). `tenta-device` 176 → **175**: the S2 harness names
  `GraphPortRepr` to check the producer's signature and snapshot through the host's own
  functions (control C14). That is a test mention through a dev-dependency, not a production
  consumer; S3's `begin_graph_load` caller is the first.

- **2026-10-06, `TF-P02-079`, slice 4 (Qwen3-Reranker 4B's attention).** `tenta-backend-amd`
  209 → **210**: `AttentionFlashH128x32KernelIr`, the kernel record of the thirty-two-head prompt
  attention, named inside the backend's emitter only, like its sixteen-head sibling.

- **2026-11-03, `TF-P02-104` (Qwen3.5 0.8B and 4B on AMD).** `tenta-backend-amd` 314 → **316**:
  `AttentionFlashWideQ8KernelIr` and `AttentionFlashWideQ16KernelIr`, the kernel records of the two
  four-query-heads-to-a-key-head prompt attentions, named inside the backend's emitter only, like their
  six-to-a-key-head siblings.

- **2026-11-05, `TF-P02-104` (the AMD routed engine's attention, ADR-0066 slice S5).**
  `tenta-backend-amd` 317 → **319**: `AttentionFlashMha128KernelIr` and `KvAppendBatched2048KernelIr`, the
  kernel records of the sixteen-heads-over-sixteen prompt attention and the append at a row of 2,048,
  named inside the backend's emitter only, like their siblings; the engine dispatches them from slice S7.

- **2026-11-05, `TF-P02-104` (the AMD routed engine's decode and verify readers, ADR-0066 slice S5c).**
  `tenta-backend-amd` 319 → **321**: `AttentionDecodeMha128KernelIr` and `AttentionDecodeRowsMha128KernelIr`,
  the kernel records of the sixteen-heads-over-sixteen decode reader and verify-row reader, named inside
  the backend's emitter only, like their siblings; the engine dispatches them from slice S7.

- **2026-11-05, `TF-P02-104` (the AMD routed feed-forward's programs, ADR-0066 slice S6).**
  `tenta-backend-amd` 321 → **327**: `MoeRouteKernelIr`, `MoeGroupKernelIr`, `MoeGatherHalfKernelIr`,
  `Q4GemmF16ExpertsKernelIr`, `Q6GemmF16ExpertsKernelIr` and `MoeCombineKernelIr`, the kernel records of
  the router, the sort, the gather, the two expert products and the combine, named inside the backend's
  emitter only, like their siblings; the engine dispatches them from slice S7.

- **2026-10-06, `TF-P02-079`, slice 4 (jina-reranker-v3 served).** `tenta-serving` 51 → **50**:
  `ListwiseProjector` is now named by `tenta serve`, which reads it from the admitted file and
  installs it with the new `ListwiseTemplate`.

- **2026-10-06, `TF-P02-079`, slice 4 (converting pinned safetensors releases to `Q8_0`, PM
  decisions 1 and 2).** `tenta-core-types` stays at 1: the lineage types are named by the
  serving converter. `tenta-model-formats` 44 → **48**: the new GGUF writer's `GgufWriteError` and the Hugging
  Face directory reader's `HfDirectoryError`, `HfTokenizer` and `HfTokenizerConfig`, which the
  converter receives by value from functions without naming. `tenta-serving` 50 → **51**:
  `ConversionReport`, named by the example `convert-safetensors` only. `tenta-reference` 20 →
  **19**, lexically: `Json` is now also spoken outside the crate, as the variant
  `HfDirectoryError::Json` in `tenta-model-formats`; nothing outside uses the reference's type.

- **2026-10-06, `TF-P02-079`, slice 4 (safetensors references and the listwise projector).**
  `tenta-reference` 11 → **20**: the fp32 CPU references now read Hugging Face directories through
  the crate's own safetensors reader (ADR-0002 independence: it shares no reader with the engine),
  and their vocabulary is named only by the crate's example `hf-encoder-reference`, which produces
  the frozen eval set v2 outputs: `ReferenceSafetensors`, `ReferenceSafetensorsError`, `Json`,
  `StoredType`, `StoredTensor`, the bidirectional Llama-family encoder `LlamaEncoder`,
  `LlamaShape`, `Llama3Scaling` and `Pooling`, and jina-reranker-v3's `Projector`. The reference
  is not a dependency of any engine crate, by design. `tenta-serving` 49 → **50**:
  `ListwiseProjector`, the host head of a listwise reranker, is constructed by the port's tests and
  the example `listwise-projector-check`; no deployment declares a listwise reranker until a
  safetensors model is admitted (formats-design-20261006.md, decisions 1 and 3).
- **2026-10-06, merge of the formats work (`TF-P02-079`) with the ONNX S2 work (`TF-P02-080`).** The
  two steps above were counted on different bases, so the merged counts are their sum:
  `tenta-model-formats` 44 − 1 (S2) + 4 (formats) = **47**, `tenta-model-runtime` stays at the S2
  count **149** (the formats work changed no model-runtime type).

- **2026-10-05, `TF-P02-080`, slice S1 harness (`tests/s1_onnx_schema.rs`).** `tenta-ir`
  12 → **5**: the harness names the normalized values and the rule constant
  (`OnnxNormalizedValue`, `OnnxChoice`, `OnnxAutoPad`, `OnnxResizeMode`,
  `OnnxCoordinateTransformation`, `OnnxNearestMode`, `OnnxRuleConstant`) to render the records and
  shapes in the oracle's notation. `tenta-model-formats` 45 → **44**: the harness names the reader's
  `TypeBody` (the declared value shapes it reads), which nothing outside the crate named before.
- **2026-10-05, `TF-P02-080`, slice S1 (B2 schema table for YuNet's eight operators).**
  `tenta-ir` 0 → **12**: the schema table's vocabulary in the new `onnx_schema` module of the
  accepted S1 packet (contract sections 2–6): `OnnxOperator`,
  `OnnxOperandSchema`, `OnnxAttributeSchema`, `OnnxAttributeDefault`,
  `OnnxTypeConstraint`, the normalized values (`OnnxNormalizedValue`, `OnnxChoice` and its four
  enums) and `OnnxRuleConstant`. `tenta-model-runtime` uses the functions and the refusals; the
  descriptive types are named only inside `tenta-ir` until S2 applies the rules and S3 registers the
  entries. `tenta-model-runtime` 130 → **139**: phase `Schema`'s builder `OnnxSchemaBuilder`, its
  partial `OnnxSchemaBuildPartial` and `OnnxSchemaPartial`, its result `OnnxSchemaGraph`,
  `OnnxSchemaResolution` and `OnnxNodeSchema`, and its refusals `OnnxSchemaBuildRefusal`,
  `OnnxSchemaRefusal` and `OnnxSchemaRefusalKind`, named only inside the crate and its tests until
  S2 consumes them.
- **2026-10-03, `TF-P02-023`, ONNX B1 association lane (retained ONNX source and association
  builder).** `tenta-model-runtime` 114 → **130**: 16 new public declarations of the accepted
  ADR-0012 amendment on model-load stage ownership and the B1 charge contract (section 3.2) are
  named only inside the crate and its tests today: `OnnxSourceConstruction` and its borrow-only
  progress projections `OnnxConversionProgress`, `OnnxConversionStep`, `OnnxTensorProgress` and
  `OnnxTensorPart`; the builder `OnnxAssociationBuilder`, its `OnnxAssociationPartial`, its
  result `OnnxSourceAssociations` and its typed `OnnxAssociationRefusal`; and the record
  vocabulary `OnnxValueAssociation`, `OnnxValueRole`, `OnnxNodeAssociation`, `OnnxInputSlot`,
  `OnnxOutputSlot`, `OnnxOutputAssociation` and `OnnxProducer`. No crate outside loads an ONNX
  model yet. `tenta-model-formats` 48 → **45**: `OperatorCoverage` is now named by the
  association record, which keeps each node's original `PendingSchemaLoweringAndBackend`; the
  lexical collector also counts `FunctionLocalValidation` and `FunctionLogicalDimension`, which
  only the integration harness `tests/b1_onnx_corpus.rs` names (the unchanged function-local
  report on the retained document) — a test mention, not a production consumer. No scanner rule,
  visibility or test is changed to move a count.

- **2026-10-03, `TF-P02-023`, ONNX B1 common model-runtime lane (retained model-load body).**
  `tenta-model-runtime` 93 → **114**: 21 new public declarations of the accepted ADR-0012
  amendment on model-load stage ownership and the B1 charge contract (section 3.2) are named only
  inside the crate, its examples and its tests today: `ModelLoadBody`, `ModelLoadBudget`,
  `ModelLoadSource`, `ModelLoadSourceCauseView`, `ModelLoadPurpose`, `ModelMappingInput`,
  `ModelLoadStep`, `ModelLoadPhaseState`, `ModelLoadCauseView`, `ModelLoadOutcome`,
  `RetainedModelLoad`, `TensorRegistryProgress`, `CanonicalMappingProgress`,
  `ModelGraphConstruction`, `ModelGraphBuildInput`, `ModelGraphBuildTarget`,
  `ModelGraphCauseView`, `ModelGraphOutcome`, `RetainedModelGraph`, `ModelLoadInterrupted` and
  `LoadProtocolViolation`. The ONNX association lane's `OnnxSourceConstruction` and builder are
  their first expected external-shape readers inside this crate; no other crate loads a model yet.
  No scanner rule, visibility or test is changed to move a count.

- **2026-10-03, `TF-P02-023`, ONNX B1 helper lane (construction budget and retained helper
  constructions).** `tenta-graph` 0 → **1**: `GraphValidationScratch`, the read-only projection of
  the retained validation scratch, is named only by its own crate's tests today; the P01 builder of
  the common lane is its first expected external reader. `tenta-architectures` 7 → **10**:
  `ArchitectureMetadataProgress`, `PartialLayer` and `P01PendingShapes` are the borrow-only
  progress projections of `P01ArchitectureConstruction` and `P01HighGraphConstruction` (ADR-0012
  amendment of 2026-10-03); no crate outside reads them yet. No scanner rule, visibility or test is
  changed to move a count.

- **2026-10-03, `TF-P02-023`, numerical53 checkpoint5 main-source application.**
  `tenta-quant` 28 → **34**: the original changed gate passed global formatting and the unchanged validator measured 34 unconsumed public types, while this ledger still recorded 28 (`E148`). This entry reconciles the measured crate count only. No public declaration, scanner rule, external consumer, visibility or test is changed to satisfy the count; package checks did not run because the gate stopped at the validator. The application receipt records 1975 applied paths and 3140 authenticated source files: `evidence/TF-P02-023/numerical53-cp5-main-source-actual-application-20261003.json` (SHA-256 `ee022673e95ab41ef40ee1ab6904aabc5594cc40a817b1dcc559ac397418a2ca`).

- **2026-10-02, `TF-P02-023`, original registered scalar source integration.**
  `tenta-model-formats` 42 → **41**: the existing `StoredKind` now has a genuine external
  production reference in model-runtime SourceEncoding::bind_scalar, which consumes the one
  original NPY stored_dtype producer and its parsed kind to distinguish integer, float, complex
  and raw Bool source association. This is source mapping, not model or numerical execution.
  `tenta-quant` 20 → **21**: new `ScalarDecodeDefect` carries exact scalar refusal reasons in
  NumericError::ScalarDecode and remains named only inside quant. Its public declaration remains
  unconsumed source vocabulary debt; internal use is not an external consumer. The actual original
  changed gate reports both movements before package tests. Runtime93/device137 remain unchanged.
  No scanner, source parser, test, gate or numerical/financial authority is changed by this record.

- **2026-10-02, `TF-P02-023`, bounded original ONNX13 source declarations.**
  `tenta-model-formats` 17 → **42**: 25 new public source AST, pending-state and parser-budget
  declarations are not named outside their declaring crate: `Annotation`, `DataDocument`,
  `DataKind`, `DataProfile`, `FunctionCoverage`, `FunctionDocument`, `FunctionLocalChecks`,
  `FunctionLocalValidation`, `FunctionLogicalDimension`, `GraphUsage`, `MapDocument`,
  `OnnxUsage`, `OpaqueBinding`, `OperatorCoverage`, `OpsetImportDocument`, `OptionalDocument`,
  `PendingDataDocument`, `PendingField`, `ProtoBudget`, `ProtoError`, `ProtoUsage`,
  `SequenceDocument`, `TypeBody`, `TypeDocument` and `ValueInfo`.
  `tenta-model-runtime` 92 → **93**: the new `OnnxWeightSource` is not named by another crate.
  These declarations remain unconsumed source vocabulary debt, not an inference or numerical grant.
  `tenta-device` 138 → **137**: its unchanged `Wire` trait is now lexically named by the unrelated
  ONNX `OnnxError::Wire` variant and refusals. This is an incidental lexical-name collision, not a
  device trait consumer. The original scanner remains unchanged; this record describes its actual
  admitted-source vocabulary and does not treat a same-spelled identifier as production integration.

- **2026-09-25, `TF-P02-068`, phase C slice S4 (the host rules leave the binary).**
  `tenta-backend-amd` 192 → **193**: `RowVa`, which nothing outside the backend uses. The one other
  crate that spoke its name did so in prose — a doc comment of the binary's `mod window`, explaining
  why `ServedWindow`'s test constructor was gated "for the reason `RowVa::flat` is behind a
  feature". The window moved to `tenta-placement-host`, whose docs name no backend type by design,
  so the sentence went and the count rose by one. Nothing was wired up or declared; a mention in a
  comment left. `KvPoolSize` and `WeightsOnCard` moved from `tenta-placement` to the new
  `tenta-placement-host` and are spoken by the serving core and the binary, so neither crate takes
  a line for them. `tenta-placement` takes one now, at **1**: `OnlyTheWeightAsk`, the supertrait
  that seals `WeightsArena` — the trait the weight decision became a method of when its ask moved
  out. A seal is `pub` inside a private module by construction, so that no other crate can name it,
  and a type nothing outside its crate can name is exactly what this rule counts; the count is the
  seal working, not surface waiting for a consumer. This records declared surface, not authority,
  ownership or a production consumer.

- **2026-09-25, `TF-P02-068`, phase C slice S3 (the placement decisions leave the backend).**
  `tenta-backend-amd` 193 → **192**: `WeightsOnCard` — where a model's weights go — is declared in
  `tenta-placement` now and re-exported here, so this backend no longer declares it. It is not a new
  unused type there: `kernels::chunk` names it, as it names the crate's four new public types
  (`BudgetBaseline`, `DeviceReading`, `ArenaPlacer`, `PlacementDecision`), so `tenta-placement`
  still takes no line of its own. `BudgetBaseline` moved too but was `pub(crate)` here and never
  counted. Nothing was wired up and nothing was removed; one declaration moved to the crate that
  owns the rule. This records declared surface, not authority, ownership or a production consumer.

- **2026-09-24, `TF-P02-068`, phase C slice S1 (the placement arithmetic leaves the backend).**
  `tenta-backend-amd` 194 → **193**: `CardBlocks` — how much of a key and value pool the card's own
  memory holds — is declared in the new `tenta-placement` and re-exported here, so this backend no
  longer declares it. It is not a new unused type there: `kernels::chunk` names it, as it names
  `KvPoolSize`, `ChargeRule` and `PoolPlan`, so `tenta-placement` declares no public type nothing
  outside it speaks and takes no line of its own. Nothing was wired up and nothing was removed; one
  declaration moved to the crate that owns the rule. This records declared surface, not authority,
  ownership or a production consumer.

- **2026-09-23, `TF-P02-029`, ADR-0034 Stage 3 S4 remediation (the refusal fixture's `Behaviour`).**
  `tenta-device` 138 → **137**: `Behaviour` is now named outside the device crate. The serving core
  re-exports it beside the rest of the conforming fixture, and the adapter executor's own witnesses
  build a plugin that refuses one named ABI function — the seam that lets a refused `execute`,
  `decode_batched`, `compile_region`, `bind`, `bind_model` or `set_prefix_store_budget` be driven
  from the production call site instead of through a `#[cfg(test)]` wrapper. This records declared
  surface, not authority, ownership or a production consumer.

- **2026-09-17, `TF-P02-029`, ADR-0031 slice B (AMD opened identity producer).**
  `tenta-backend-amd` 171 → **173**: `IdentityUnavailable` and `IdentityInconsistency` are new. They
  are the causes of the two AMD refusals of the opened identity call (`INVALID` and `DEVICE_LOST`),
  named only inside the backend. `tenta-device` 149 → **148**: the AMD producer now names
  `OpenedDeviceIdentityReport` outside the device crate. This records declared surface, not
  authority, ownership or a production consumer.

- **2026-09-17, `TF-P02-029`, ADR-0031 slice A (neutral ABI 10 declaration).**
  `tenta-device` 148 → **149**: `OpenedDeviceIdentityReport` is new. It is the 32-byte
  descriptive report of the optional opened-device identity group; its producer (AMD, slice B) and
  its hosting and wire consumers (slice C) are separate slices, so no other crate names it yet. The
  `OpenedDeviceIdentityApi` table is generated by `api_table!` and is not counted here. This
  records declared surface, not authority, ownership or a production consumer.

- **2026-09-17, `TF-P02-029`, ADR-0030 point 6 discovered card numbers.** `tenta-backend-amd`
  170 → **171**: `CardNode` is new. It is what `discovery::locate` answers with — the KFD topology
  node, `gpu_id` and render minor found for a card's PCI address — and callers outside the crate read
  its fields without naming the type.

- **2026-09-17, `TF-P02-029`, ADR-0030 unreported versions.** `tenta-telemetry` 20 → **19**:
  `HostField` existed only to name a refused host version; host versions are now recorded as
  unavailable instead of refused, so the type is removed.

- **2026-09-17, `TF-P02-029`, ADR-0030 version-gate removal.**
  `tenta-backend-amd` 171 → **170**: `PropertyClass` and `StartupAdmission` are removed with the
  version classes and the recheck they carried; `HostStamp` is no longer named from
  `tenta-telemetry`'s documentation, which dropped its frozen-host-of-record text. `tenta-telemetry`
  21 → **20**: `CrossEnvironmentAnnotation` is removed. Removed surface, not new wiring.

- **2026-09-17, `TF-P02-011` / `TF-P02-029`, ADR-0029 source wave.**
  `tenta-device` 147 → **148**: `WorkerOwnerState` is the ratified explicit owner state of
  `WorkerTransport`; the in-tree implementors and `bridge::serve` live in this crate, so no other
  crate names it yet. `WorkerExit` is new too but is named by the CPU and AMD hosting wrappers.
  This records the declared public surface, not a physical worker or device retirement claim.

- **2026-09-16, `TF-P02-011` / `TF-P02-029`, ADR-0026 witness correction.**
  `tenta-device` 146 → **147**: removing the serving executor's test-only `execution` accessor
  removes its explicit `ExecutionFront` name from the admitted production file. The replacement
  clones are named in test-only fixture constructors, excluded from this census. This records
  source-name coverage, not a new public type or proof that inferred production uses disappeared.

- **2026-09-13, `TF-P02-072`.** `tenta-backend-amd` 170 → **171**: `SubmissionDefect` is new, and it
  is this backend's own vocabulary for the three ways a submission's identity can be wrong — the
  refusal it travels in crosses the ABI as a `Status`, the enum does not. `tenta-backend-cpu`
  15 → **14**: `CoreCompletionCallback` stopped being defined twice. It is the ABI's type — what
  `register_callback` takes — and it now lives once, in `tenta-device`.
- **2026-09-14, `TF-P02-029`.** `tenta-serving` 46 → **44**: `AdapterModelStepExecutor` and
  `AdapterModelStepExecutorOptions` are now named by
  `runtime/backends/amd/examples/plugin-serving-step.rs`, the probe that drives one whole model step
  over this backend's own Plugin ABI tables on the card. **That probe is an example, and the two
  statements of this rule say an example is not a consumer** — the paragraph above in its own words
  ("no tests, no fixtures, no examples. An example is not a consumer") and `TF-P02-044`'s criterion
  ("no tests, no `fixture`, no examples"). The number above follows the
  *implementation* instead: `collect_source_inventory` drops only files that exist solely in a test
  build, derived from a `#[cfg(test)] mod` that reaches them, and an example is reached by no `mod`
  declaration — so its identifiers are read as a consumer's, and the type it speaks leaves this
  count. The code and the two sentences disagree, and this step records the disagreement rather than
  resolving it: making `E148` exclude examples would lift this crate back to 46 and move every other
  crate an example speaks for, which is the owning card's change and not this one's.

- **2026-09-15, `TF-P02-029`, ADR-0017.** `tenta-compiler` 28 → **22** transfers the six
  portable manifest descriptors to `tenta-execution-artifact`. The new leaf records **13** currently
  unconsumed public types: those descriptors, the portable refusal/result and fixed resident-profile
  vocabulary. This is the independently accepted extraction checkpoint; producer and AMD consumer
  wiring remain required and will change these counts. No production-use claim follows from the
  census entry. Evidence: `evidence/TF-P02-029/artifact-leaf-acceptance-review-2026-09-15.md`.

- **2026-09-15, `TF-P02-011`.** `tenta-device` 117 → **118** records the fixture's new
  `ModelResourceSnapshot`, used by direct and adapter conformance tests to prove that refusals do
  not allocate, write outputs or leak model resources. It is fixture instrumentation, not a
  production consumer. The actual model-load transport source remains subject to independent
  review; this entry only records the measured public surface.

- **2026-09-15, `TF-P02-029`, ADR-0016/0017.** `tenta-execution-artifact` 13 → **22**
  records nine resident metadata descriptors and validation-context types. The fresh-context reviewer and root
  accepted the bounded codec source; the actual producer and AMD consumer are still required.
  The increased count explicitly records that these types have no production caller yet.
  Evidence: `evidence/TF-P02-029/resident-metadata-final-acceptance-review-2026-09-15.md`.

- **2026-09-15, `TF-P02-019`, ADR-0020.** `tenta-security` 24 → **25** adds the public
  `ResourceDecision` value returned by the live resource-check seam. Its fields are descriptive
  policy and ownership evidence; the authority remains the only constructor.

- **2026-09-15, `TF-P02-029`, ADR-0019 work in progress.** `tenta-execution-artifact` 22 → **6** and `tenta-serving` 44 → **47** record the current admitted snapshot and manifest producer source. The producer now names artifact descriptors; its three public serving types remain without an external production caller. This census is not source acceptance: coherent mutation checks, complete producer fixtures and mixed-profile validation remain under implementation.

- **2026-09-16, `TF-P02-029`, ADR-0022.** `tenta-device` 118 → **123** records the five new neutral ABI9 model/workspace representation types: `ModelShapeRepr`, `ModelSnapshotRepr`, `WorkspacePolicyRepr`, `ModelLoadWorkspacePairRepr`, and `WorkspaceCapacityRepr`. The existing model-load context, capability, and opaque-handle declarations are present in the accepted ABI8 baseline and are not counted as additions here. These neutral declarations are intentionally still without an admitted cross-crate production consumer while the later owner and adapter waves are pending; this line records the measured public surface and makes no source-activation or production-use claim. Evidence: `evidence/TF-P02-029/abi9-unused-public-types-ledger-2026-09-16.md`.

- **2026-09-16, `TF-P02-029`, ADR-0026 source review.** `tenta-device` 125 → **146** records the measured net increase of 21 currently unconsumed public types in the typed local session wave. Operation-specific prepared model guards, pending settlement and typed model/workspace results now exist, while the authenticated model owner remains deferred. Ordinary execution fronts are already named by serving and backend consumers; that migration does not establish a production model caller. This is a census update for source under review, not acceptance or activation. Evidence: `evidence/TF-P02-029/local-session-unused-public-types-ledger-2026-09-16.md`.

- **2026-09-17, `TF-P02-029`, ADR-0033.** `tenta-backend-amd` 173 → **174** records the one new
  public type of the process-wide KFD event set: `EventPageOnAnotherCard`, the typed refusal a queue
  asked for on a card other than the one holding this process's event page receives. It is public
  because `NativeQueue::create` is, and it is recovered by downcasting the `io::Error` it converts
  into; no caller in this tree creates queues on two cards, so nothing outside the crate names it
  yet. The header check's `HeaderConstant` is deliberately crate-private: what a caller sees is the
  comparison's verdict, not the parse.

- **2026-09-22, `TF-P02-029`, ADR-0036 (bounded event records).** `tenta-device` 137 → **139**:
  `EventRecordCounts` and `SessionRecordCounts` are the record counts the boundedness witnesses
  read, and they exist only under `cfg(any(test, feature = "fixture"))`. Serving's tests name them
  through the `fixture` dev-dependency, and admitted source never does, by design: they are a
  witness surface, not a production API.

- **2026-09-22, `TF-P02-029`, Stage 3 S2d (mixed weights streamed into the cut arena).**
  `tenta-backend-amd` 183 → **184**: `ScheduleCut` is the mixed engine between
  `ScheduleEngine::cut` and `ScheduleEngine::finish` — an arena that can be written and not read.
  `plugin::resident` holds one from a load's first weights write to its seal and `kernels::plan`
  builds the direct path's engine through it, both inside this crate, so nothing outside names
  it. `tenta-model-formats` gains `StreamWatermark`, which `tenta-serving` names, so its count is
  unchanged.

- **2026-09-22, `TF-P02-029`, Stage 3 S2 review fixes.** `tenta-serving` 46 → **48**:
  `ProducerPass` and `SequentialCause` are what `ManifestProducer::admit_and_produce` returns so a
  fallback from the overlapped producer pass to the sequential one is observable. The two
  examples that call it print the value without naming either type.

- **2026-09-22, `TF-P02-029`, ADR-0034 Stage 3 S4 (behaviour parity of the adapter path).**
  `tenta-device` 139 -> **138**: `ModelLoadWorkspacePairFront` is what `begin_model_load` answers,
  and the binary's ABI load now names it — `plugin_session::begin` returns the pair so the call
  that borrows the model port ends before the port is moved into the session that keeps it, which
  is what lets a failed load abort itself and a failed composition release its sealed model.
  `tenta` and `tenta-serving` are unchanged: `ExecutorEvent` and `ExecutorObserver` are named by
  `tools/tenta/src/serve.rs`, and the binary's own new items are private to it.

- **2026-09-23, `TF-P02-029`, ADR-0034 Stage 3 H1 (one table admission a call).** `tenta-device`
  137 -> **138**: `AdmittedTables` is the type that carries a plugin table's ADR-0012/0013
  admission, so a hosted call can look a function up without re-admitting seventeen wrappers it
  cannot have changed. It is public because it sits beside `PluginTables` in the hosting contract —
  a host that builds its own adapter goes through it — and nothing outside the crate builds one
  today, because `InProcessAdapter::new` and `::registered` still take a raw `PluginTables` and
  admit it themselves. The count falls again when an out-of-crate host names it.

- **2026-12-02, ADR-0016 amendment of 2026-12-02, Gemma 4 text slice 2 (the resident layout).**
  `tenta-execution-artifact` 14 -> **16**: `Gemma4Layer` (one row of the per-layer table) and `Gemma4WeightPart` (a named
  part of the weights span, the per-layer token table's or the rest's) are what `Gemma4Metadata::layers` and
  `gemma4_weight_parts` answer; the serving producer reaches both through those values without naming them, and the
  engine slices that read them are not landed. `tenta-serving` 151 -> **152**: `Gemma4Resident` is what
  `gemma4_artifact::gemma4_resident` answers; `ManifestProducer::produce_gemma4` and the binary's load snapshot use it
  without naming it. Each count falls when a backend's engine names the type.

- **2026-12-05, ADR-0034 amendment of 2026-12-05 (prompts made by the gatherers).** `tenta` 21 -> **20**:
  `serve::AdmittedPromptEncoder` moved to `tenta-serving` (`model::AdmittedPromptEncoder`), where a gatherer's prompt
  maker and the binary's ports both read it; the binary names it there, so neither count gains it.

## Counts

- **2026-09-22, `TF-P02-029`, ADR-0034 Stage 3 S3 (the binary loads through the ABI).** `tenta`
  20 -> **21**: `serve::Substrate` and `serve::ExecutorChoice` are the temporary path switch's two
  public types and nothing outside the binary names them (nothing can: it is a binary), while
  `serve::DeviceExecutor`'s neighbourhood is unchanged — the net is one, because `ExecutorChoice`
  is named by `main.rs` and `Substrate` by both. They go with the switch in S8.
  `tenta-serving` 48 -> **46**: `ProducerPass` and `SequentialCause` are now named by a production
  consumer — `tools/tenta/src/plugin_session.rs` reads which pass produced the manifest and says
  so when it was the slow one.

TF-P02-068 phase C item 3, 2026-09-26 (NVFP4 as a resident matrix format): tenta-backend-amd
193 -> 198. The five new programs' kernel IR types — `Nvfp4GemmF16KernelIr`, `Nvfp4GemmF16T1KernelIr`,
`Nvfp4GemmF16T16KernelIr`, `Nvfp4GemmF16T32KernelIr` and `EmbedGatherQ8KernelIr` — are public
beside the fifty-seven they sit with in `emitter`, for the same reason those are, and like those no
crate outside the backend names them: the programs are reached through `Program`, never through
their IR.

C1 and C6-A integration checkpoint, 2026-09-15: plan 11 -> 10 records the actual serving
BindingSchema consumer; executor 74 -> 75 and state 105 -> 107 record the new public association
and publication surfaces still lacking external production consumers. These measured counts describe work
in progress, not source acceptance or a complete Bind/Submit route.

ADR-0034 Stage 3 slice S7, 2026-09-24: tenta 21 -> 22 records `serve::ModelHost`, the per-model half
of a `ServingHost` that now holds one composition per `--model`. It is public because it is what
`ServingHost::models` hands the start-up line, and it has no consumer outside this binary because
the binary is the only composition root there is.

ADR-0034 Stage 3 slice S8, 2026-09-24: three numbers moved, all for one deletion — the direct
serving path (`DeviceExecutor`, `session.rs`, `qwen.rs`, `ExecutorChoice`, `Substrate`).

- tenta 22 -> 20. `serve::DeviceExecutor` and `serve::ExecutorChoice` were the two public types the
  deleted executor and its switch declared. Deleting a type this binary alone named lowers the
  number, which is the ratchet working in the direction it is meant to work in.
- tenta-serving 46 -> 48. Nothing in `tenta-serving` changed. `BatchedStep` and `BATCHED_DECODE_FLOOR`
  were named by the deleted executor's production code and are now named only by this binary's
  tests, and the census reads production source alone. Both are still reached at run time — through
  `tenta-serving`'s own `AdapterModelStepExecutor`, which is the point of the slice: the batched
  step is dispatched inside the crate that owns it rather than by a second implementation beside it.
- tenta-backend-amd 183 -> 194. Eleven types that only `crate::backend`'s re-export list named — the
  two engines, their plans, their pools, their layouts and their weight formats — have no consumer
  outside their own crate now that the binary reaches the card through the plugin ABI. This is the
  number rising for a good reason and it should fall again: they are the backend's own vocabulary
  and what removes them from this count is the backend using them behind the ABI rather than
  exporting them to a host, which is `PLAN.md` phase C's work, not this slice's.
- tenta-backend-amd 198 -> 203 (ADR-0040, the NVMe tier's slice N2). Five types of `kernels::tiers`
  — the tiered weight arena, the setup a load hands its placer, a staged tensor, and the two typed
  faults the plugin crosses as refusals — are public beside the engines' constructors that take
  them, which are public themselves; nothing outside the backend names them, as nothing names the
  engines they belong to.
- tenta-backend-apple-gpu 0 -> 13 (`TF-P02-074`, the Apple GPU device layer). The device, its
  identity and ledger totals, buffers, libraries, pipelines, bindings, dispatches, run reports, the
  kernel set, two kernel shapes and the error type are the backend's own surface. Nothing outside it
  names them because the backend is not yet registered behind the Plugin ABI; that registration,
  not an export, is what lowers this count.
- tenta-backend-apple-gpu 13 -> 20 (`TF-P02-074`, the second kernel set). `Q4kGemvShape` became
  `GemvShape` over a `BlockFormat` (Q4_K, Q6_K, Q8_0), and the shapes of the element-wise,
  rotary (with `RotaryPairing`), argmax, row-gather and decode-attention kernels joined it: eight
  new names, one gone. Same reason as above: the backend has no consumer until it is registered.
- tenta-backend-apple-gpu 20 -> 21 (`TF-P02-074`): `GemmShape`, the prefill matrix-matrix product's
  shape. Same reason as above.
- tenta-backend-apple-gpu 21 -> 25 (`TF-P02-074`, the prefill and recurrence kernels): `AppendShape`,
  `L2NormShape`, `ConvShape` and `DeltaShape`; `AttentionShape` changed in place to cover causal
  prefill. Same reason as above.
- tenta-backend-apple-gpu 25 -> 31 (`TF-P02-077`, the plugin behind the Plugin ABI). `DeviceFacts`
  (what the declaration is read from), `AppleRefusal` with its `AppleHandleKind` and
  `AppleIdentityDefect`, and `AppleBackend` (the plugin state the tests drive) are public; the
  binary reaches the crate through `hosted` and `default_physical_device` alone, which name none
  of them, by design (`the_binary_names_its_backend_in_one_place`). The kernel surface counted
  above is still unconsumed: no model runs through the ABI yet.
- tenta-device 147 -> 152 (`TF-P02-068`, Plugin ABI 16 landed with the proposed unenforced local
  source-parent profile). The ABI 16 source parent's public surface — the parent, its
  construction-cause, operation-refusal and row-cause types, and the startup and executable-load
  observation owners — is named by the binary and the tests through their re-exports in the
  serving core, or not yet outside the crate: the authenticated launch manager that would consume
  the startup observations is not built.
- tenta-device 152 -> 154 (`TF-P02-068`): `RetainedPanic` and `RetainedPanicView` own and lend a
  caught panic payload opaquely, so no public item of the ABI 16 surface returns a type-erased
  `dyn Any` a `MeasuredPathToken` could be recovered from (TF-P02-042, the telemetry sweep). Their
  holders are named outside the crate; the two types themselves are not yet.
- tenta-device 154 -> 153 (`TF-P02-068`, merge of main `863d8173`): nothing in `tenta-device`
  changed. The merged `tenta_graph::RetainedPanicView` is named across the graph and compiler
  crates, and the census matches by name, so the device crate's own `RetainedPanicView` now reads
  as named outside it — the same three-definition debt the duplicate-type allowlist records.
- tenta-device 153 -> 158 (`TF-P02-079`, Plugin ABI 17 group 20 `ModelEncode`, ADR-0043). The
  group's table `ModelEncodeApi`, its input `EncodeInputRepr`, the host's spelling of an
  input (`EncodeInput`, `EncodeOutput`) and the two bridge messages are new. The serving core's
  plugin-backed encoder, the next slice step, names the host's two and lowers this count.
- tenta-reference 7 -> 11 (`TF-P02-079`, the fp32 Qwen3 dense reference). `Qwen3Shape`,
  `Qwen3Numeric`, `Qwen3Model` and `Qwen3Error` are the reference's own surface. They are named by
  its example `qwen3-cpu-reference` alone, by design: the reference is independent of what it is the
  reference for (ADR-0002), so nothing on the serving path may name it.
- tenta-device 158 -> 156 (`TF-P02-079`): the serving core's encoder port names `EncodeInput`
  and `EncodeOutput`, as the entry above said it would.
- tenta-serving 49 -> 52 (`TF-P02-079`, the encoder port over ADR-0043's word):
  `ExecutorEncoderModel`, `RerankScoring` and `RerankTemplate` are the core's surface for a
  composition root that serves an encoder model. The `tenta` binary installs them in the same slice
  as the backend that can run one; until then no admitted encoder model loads on any backend, so
  nothing outside the core names them.
- tenta-backend-amd 203 -> 207 (`TF-P02-079`): the four `Q5_K` products' kernel descriptions
  (`Q5GemmF16KernelIr` and its `T1`, `T16` and `T32` siblings) are new. Like every other program's
  description, they are named only inside the emitter.
- tenta-device 156 -> 168 (`TF-P02-079`, ABI 18 group 21 `TensorGraph`, ADR-0045): the group's
  six representations and its table, and the host's spellings in `plugin::graph` (`GraphLoad`,
  `GraphTensor`, `GraphOutput`, `GraphRequest`, `GraphLoadRecord`, `GraphAnswer`). No backend
  declares the group yet, and TF-P02-080's B4 executor and serving path are what name them.
- tenta-device 168 -> 176 (`TF-P02-079`, ADR-0045 group 21's words): the bridge's six
  `RunGraph`/`BeginGraphLoad` wire messages, `RunGraphSizes` and `TensorStorage` (aligned tensor
  bytes) are new. They are named by the bridge and the host inside this crate; the serving path of
  TF-P02-080 B4 is what names the group from outside.
- tenta-device 176 -> 177 (`TF-P02-079`, ABI 18 review M1): the fixture's `GraphMisanswer`, one
  variant per post-run rule a misbehaving `run_graph` breaks. Only the fixture and its tests name it.
- tenta-backend-amd 207 -> 209 (`TF-P02-079`): `AttentionFlashH128KernelIr` and
  `EmbedGatherQ6KernelIr`, dense qwen3's prompt attention and Q6_K gather. Like every other
  program's description, they are named only inside the emitter.
- tenta-device 177 -> 176 (`TF-P02-079`): the AMD backend's encode word names `ModelEncodeApi`.
- tenta-serving 52 -> 53 (`TF-P02-079`, review M5): `EmbeddingEncoding`, the embeddings
  route's `encoding_format` (`float` or `base64`), is new. The route that reads it and the writer
  that answers it are both inside the core, so nothing outside the core names it.
- tenta-backend-amd 208 -> 209 (`TF-P02-079`, MLX serving): `AffineTile`, the four tiles of an
  MLX affine product, which `affine_program` takes and the product choice names. Both are inside
  the backend; nothing outside it chooses a program.
- tenta-backend-amd 215 -> 219 (`TF-P02-021`, the verify pass's multi-row attention):
  `AttentionDecodeRowsKernelIr` and `AttentionWideRowsKernelIr`, named only inside the emitter like
  every other program's description, and `AttentionRoad` and `VerifyAttentionBench`, which only the
  backend's own on-card bench and `examples/verify-attention-cost.rs` name.
- tenta-backend-apple-ane 0 -> 7 (`TF-P02-075`, the Core ML path to the Neural Engine). The
  error type, the linear-program writer, the compute-unit and array-type enums, the compiled model,
  the loaded model and the prediction output are the crate's own surface. Nothing outside it names
  them because the crate is not registered behind the Plugin ABI as a `ManagedGraphAccelerator`;
  that registration, not an export, is what lowers this count.
- tenta-backend-amd 249 -> 250 (`TF-P02-095` S13): `AttentionFlashWideH12KernelIr`, the kernel
  record of one card's half of a tensor-parallel pair's prompt attention (twelve heads of 256 over
  two key heads), declared beside every other program's record and named only by the emitter.
- tenta-backend-amd 276 -> 281 (ADR-0049 S24-7): `AttentionFlashWideH6KernelIr`,
  `AttentionFlashFp8H6KernelIr`, `AttentionFlashFp8CacheH6KernelIr`, `KvAppendBatched256KernelIr`
  and `KvAppendFp8R256KernelIr`, the kernel records of one card's key head of a tensor-parallel
  group's prompt attention (six heads of 256 over one key head) and of its cache appends over a
  row of 256, declared beside every other program's record and named only by the emitter.
- tenta-backend-amd 281 -> 299 (ADR-0049 S24-7b): the fifteen kernel records of the dense engine's
  share programs (`AttentionFlashH4KernelIr` .. `H16`, `AttentionDecodeFusedH4KernelIr` .. `H16`,
  `AttentionDecodeRowsH4KernelIr` .. `H16`, `KvAppendBatched128KernelIr`,
  `KvAppendBatched384KernelIr`, `RotaryBatchedHeadsKernelIr`), declared beside every other program's
  record and named only by the emitter; `DenseHeads` and `DenseHeadPrograms`, the heads a dense
  card attends and the programs that attend them, named by the engine and its share harness; and
  `ShareAnswer`, the share harness's answer (`kernels::dense_shares`, built with `conformance`),
  which `examples/qwen38-ops.rs` reads through its fields.
- tenta-tensor-parallel 21 -> 22 (ADR-0049 S24-7b): `WholeAttention` is named by the residency rule
  and its tests alone now that the dense engine's attention splits: the backend reads a whole
  layout's reason through `AttentionSplit` and no longer names the dense engine's variant.
- tenta-backend-amd 299 -> 304 (ADR-0049 S24-8): the five kernel records of the grid's slice
  programs (`AttentionWideGridKernelIr`, `AttentionFlashWideGridKernelIr`, `..GridH12KernelIr`,
  `..GridH6KernelIr`, `AttentionGridMergeKernelIr`), declared beside every other program's record
  and named only by the emitter.
- tenta-cache 20 -> 21 (ADR-0049 S24-8): `SlicedRows`, the two rows a grid card's sliced table
  answers, named by `SlicedTable` and read by the backend through its fields.
- tenta-backend-amd 304 -> 305 (ADR-0049 S24-9): `CopyListKernelIr`, the list copy's kernel record
  of the two-shot exchange, named only by its own module spec as every kernel record is.
- tenta-backend-amd 305 -> 306 (ADR-0049 S24-3): `product::CutLevels`, where a tiled MXFP4 product
  keeps levels one and two of a canonical cut sum, named by the schedule and by the `mxfp4-ops`
  example, which the count does not read.
- tenta-backend-amd 312 -> 314 (ADR-0063, ABI 32/33 group 33): `ArgmaxPickKernelIr`, the greedy
  pick's kernel record, named only by its own module spec as every kernel record is; and
  `schedule::RowAnswer`, a row or a pick record a greedy word's pass answers, named by the engine,
  the plugin and the `greedy-picks-drafter` example, which the count does not read.
- tenta-backend-cpu 20 -> 18 (TF-P02-104, the Apple GPU's Gemma 4 W8A8 prompt product): `gemma4_oracle::DeclaredArithmetic`
  and `DeclaredProducts` are named by the Apple GPU's oracle reports, which set the CPU's integer prompt product as
  the bound the int8 rows are held to.
- tenta-model-formats 70 -> 72 (TF-P02-104, the direct door of an MLX release): `ReleaseError`, the refusal of a
  safetensors release directory a frozen read carries in `FrozenRefusalView::Release`, and `ReleaseFiles`, the
  release's shards as one stream that admission reads tensors from; the serving crate reaches both only through
  admission's own types.

- `task-validator` — 2
- `tenta` — 20
- `tenta-adapters` — 16
- `tenta-architectures` — 9
- `tenta-audio` — 1
- `tenta-autotune` — 16
- `tenta-backend-amd` — 476 (477 until the records of drawn drafts became shared code, 2026-12-26: `DrawnRecords`, now `tenta_pool_runtime::selector::DrawnDrafts`. 473 until the 48-token products of a step of 33 to 48 rows, 2026-12-25: `Q4GemmF16T48KernelIr`, `Q40GemmF16T48KernelIr`, `Q5GemmF16T48KernelIr` and `Q6GemmF16T48KernelIr`, their emitters' records, as each program's. 474 until `q4_gemv_rows`, a program nothing ran, was deleted with its emitter's record, 2026-12-25. 473 until the Nano resident engine on 2026-12-22. Its `NanoResidentPair` holds the admitted AMD target and seat. Earlier counts follow. 472 until Muse Glimmer's per-token INT8 word per pass, 2026-12-19: `TokenInt8`, a field of the model's precision the plugin and the engine read; 471 until Qwen4-35B-A3B's routed experts' tile gate and up with their activation, 2026-12-19: `Q4GemmF16ExpertsGluKernelIr`, its emitter's record; 470 until Qwen4-35B-A3B's router partials for a prompt pass's rows, 2026-12-18: `MoeRoutePartialsE256RowsKernelIr`, its emitter's record; 469 until the one-token `Q8_0` product that loads ahead, 2026-12-18: `Q8GemmF16T1AheadKernelIr`, its emitter's record; 468 until VoxCPM2's element operations, 2026-12-18: `VoxOpsKernelIr`, its emitter's record; 467 until the persistent routed block, 2026-12-17: `PhaseKernelIr`, its emitters' record; 466 until the persistent kernel's stage 0 probe, 2026-12-17: `SyncProbeKernelIr`, its emitter's record; 465 until the drafter mask, 2026-12-16: `MaskWordsKernelIr`, its emitter's record; 464 until the Q4_0 product's 128-token tile, 2026-12-16: `Q40GemmF16T128KernelIr`, its emitter's record; 463 until the F16 product's 128-token tile, 2026-12-16: `F16GemmF16T128KernelIr`, its emitter's record; 462 until the tensor group's in-kernel handoff, 2026-12-12: `ExchangeFlagsKernelIr`, its emitter's record; 458 until Qwen4-35B-A3B's tensor group's share programs, 2026-12-12: `AttentionFlashWideQ8Kv1KernelIr`, `AttentionHeadRowsQ8Kv1KernelIr`, `AttentionWideIndexedKv1KernelIr` and `KvAppendBatched256IndexedKernelIr`, their emitters' records; 457 until the OLMoE group's split cache, 2026-12-12: the routed share programs' records; 456 until the MLX 4-bit release's FP8 prompt product, 2026-12-11: `MlxAffineQ4W4a8T256KernelIr`, its emitter's record, as each program's; 455 until the prompt's delta rule over split bfloat16 halves, 2026-12-10: `DeltaSplitKernelIr`, its emitter's record, as each program's; 456 until the qwen4exp prompt attention's head-rows program, 2026-12-11: `AttentionHeadRowsQ16Kv2KernelIr`, likewise; 457 until AMD's packed prompt pass cut, 2026-12-11: `ScheduleEngine`, named by `tenta`'s `backend::packed_cut`)
- `tenta-backend-apple-ane` — 7
- `tenta-backend-apple-gpu` — 56 (TF-P02-142, 2026-12-24: NVIDIA's crate now has a private `AttentionShape`, and the scan compares names, so `shape::AttentionShape` no longer counts, previously 57. TF-P02-142 adds the Apple kernel type and the separately named AMD program variant `NanoDelta` together. The lexical count stays at 57. TF-P02-141, 2026-12-19: `shape::Q4kRunsShape`, a Muse Glimmer `Q4_K` plane admitted as one-run blocks, and `kernels::TokenInt8Kernel`, the per-token INT8 product's kernel choice, both built and read inside the crate by the dense program's INT8 road; 55 until then; 54 until TF-P02-140's delta rule prework, 2026-12-12: `shape::PreworkShape`, the fused conv and l2 norm's shape, built inside the crate beside `ConvShape` and `L2NormShape`; 53 until TF-P02-140's Apple GPU slice 3, 2026-12-09: `shape::ValueHeadOrder`, the Gated DeltaNet's value-head order a form names, which the Stream program's engine is to read)
- `tenta-backend-cpu` — 19 (20 until AMD's crate had a private `HeldRow`, TF-P02-142, 2026-12-26, and the scan compares names. 18 until `oracle_rows::{OracleRows, HeldRow}`, TF-P02-142, 2026-12-25: the oracle's kept rows, which only the card tests of the GPU backends name)
- `tenta-backend-nvidia` — 15
- `tenta-cache` — 26
- `tenta-catalog` — 4
- `tenta-collectives` — 35
- `tenta-compiler` — 22
- `tenta-conformance` — 3
- `tenta-core-types` — 2
- `tenta-cpu-simd` — 9
- `tenta-device` — 191 (189 until ABI 88, 2026-12-18: the bridge's `SpeechPrefillMessage`, and `SpeechPrefillRepr`, which the backends now read inside a packed row and no longer name; 198 until the Apple GPU's VoxCPM2 load path, 2026-12-18, named group 51's prompt, rows, answers and facts in its words; 186 until ABI 87, 2026-12-18: group 51's table, its representations, their owned and borrowed inputs and the conformance suite's speech prompt and row answer, which no backend names until the Apple GPU declares `speech-patches`)
- `tenta-distributed` — 53
- `tenta-execution-artifact` — 21 (20 until Muse Glimmer's text profile, 2026-12-19: `MuseGlimmerLayer`, a row of the block's per-layer table, which `tenta-serving` builds through `muse_glimmer_layer_table` and the backends' dense programs are to name when they adopt the profile; 21 until VoxCPM2's profile version 3, 2026-12-18: `VoxPlacement`, which `tenta-voxcpm2`'s resident arena names now as it plans a resident affine matrix and its sidecars; 20 until NVIDIA's VoxCPM2 engine adopted `tenta-voxcpm2`'s `served`, 2026-12-18, and no longer reads the sources through `VoxPlane`, which only that load's `vox_planes` answers now; 21 until NVIDIA's VoxCPM2 engine, 2026-12-18, read the sources through `VoxPlane`; 20 until the Apple GPU's VoxCPM2 load path, 2026-12-18: `VoxPlane`, a source as a backend's cut reads it, answered by `vox_planes` and read through its fields; 19 until VoxCPM2's profile, 2026-12-18: `VoxPlacement`, the one placement rule's answer, read through its fields by `tenta-voxcpm2`'s resident arena and the profile's own validation; 18 until the AMD drafter split by key heads, 2026-12-12: `DFlashRankShare`, a rank's share the plugin reads through `dflash_rank_shares`; 19 until TF-P02-140's Apple GPU slice 2, 2026-12-09: the Stream program's landing tests build a small image of each form from the shared list, `StreamJoins` among its types; 18 until `qwen4-exp` version 3, 2026-12-09: `StreamJoins`, `StreamAffine` and `StreamVectorRead` beside the pair and the form the plans name; 14 until 2026-12-09: the shared tensor list of a qwen4exp GGUF, `StreamTensors`, whose per-part types the class-5 plans name; 15 until TF-P02-140's F2a, 2026-12-08: the NVIDIA `Stream` engine names the GGUF member's stream types; 14 until TF-P02-140's producer road, 2026-12-08: a GGUF member's stream block types)
- `tenta-executor` — 75
- `tenta-fetch` — 6
- `tenta-graph` — 1
- `tenta-ir` — 6
- `tenta-ir-verifier` — 6
- `tenta-kernels` — 69
- `tenta-memory` — 60
- `tenta-model-formats` — 76 (77 until the Nano serving codec consumed `NanoGgufSet`. 75 before TF-P02-142 on 2026-12-21. The complete-file example uses `NanoGgufSet` and `NanoTensorSource`. The production adapter remains pending. 76 until TF-P02-140's Apple GPU slice 5, 2026-12-10: the Metal Stream program's real-model test reads the MLX release through `ReleaseFiles`; 77 until `qwen4-exp` version 3, 2026-12-09: the serving crate maps `Qwen4ExpForm` to the stream block's form; 75 until TF-P02-140's MLX release door, 2026-12-09: `Qwen4ExpForm` and `AdmittedBytes`, read through a field and a method; 76 until its producer road, 2026-12-08: `recognise` hands a `qwen4exp` file to `read_qwen4exp`, whose types the serving crate now names)
- `tenta-model-runtime` — 147
- `tenta-ngram` — 1 (2 until TF-P02-140's producer road, 2026-12-08: the execution artifact's table tensor record names its row encoding)
- `tenta-placement` — 1
- `tenta-placement-host` — 0
- `tenta-plan` — 10
- `tenta-pool-runtime` — 28 (TF-P02-141, 2026-12-19: NVIDIA's placement names `LayeredShape` to price Muse Glimmer; 29 while `kv_rows::LayeredShape` was read only by its `shape()` and matched by `gemma4_or_refused`; 28 until TF-P02-141; 29 until TF-P02-104's let-go on NVIDIA, 2026-12-17: Gemma 4's drafter plans a let-go seat out of the shared plan over `draft_contexts::RowWrite`; 30 until TF-P02-104's pair drafter split, 2026-12-10: NVIDIA's group plans its draft on every rank through `draft_contexts::DraftPlan`; 29 until TF-P02-104's staged pass, 2026-12-09: `staged_pass::StagedPassRefusal` is named on stderr by its words, never by its type outside the crate)
- `tenta-processors` — 24
- `tenta-quant` — 39 (TF-P02-142, 2026-12-26: the Apple GPU reads one of the two types of `short_codes`, the shared rule of a greedy pick out of five bits a code; 40 until then, 38 before the rule; 2026-12-23: `block_int16::Int16Block`, the definition of a 16-bit decode product, named by its own tests until a backend's card tests read it; 37 until then)
- `tenta-reference` — 66 (TF-P02-141, 2026-12-19: NVIDIA's card test reads `muse_glimmer::AttentionOperands`; 67 while `muse_glimmer::AttentionOperands`, the oracle's half-precision attention, named by the oracle's own tests until a backend's card test reads it; 66 until then; 65 until TF-P02-141's INT8 reading, 2026-12-19: `muse_glimmer::ActivationReading`, Meta's recipe, named by the oracle's own tests until a backend's card test reads it; 59 until TF-P02-141's Muse Glimmer oracle, 2026-12-19: `muse_glimmer::{MuseGlimmerError, MuseGlimmerConfig, RotaryPairs, MuseGlimmerModel, MuseGlimmerStep, MuseGlimmerSession}`, named by the oracle's own tests until a backend's card test reads it; 58 until AMD's Qwen4 oracle check, 2026-12-10: `Qwen4ExpGgufStore`, the oracle's store over the llama.cpp GGUF, named only by a card test; 62 until TF-P02-140's Apple GPU slice 5, 2026-12-10: the Metal Stream program's real-model test answers the oracle's store over the MLX release, naming `Qwen4ExpStore`, `Experts`, `RowFetch` and `TableValues`; 63 until TF-P02-140's Apple GPU slice 3, 2026-12-09: the Metal Stream program's kernel tests build the oracle's `qwen4_exp::Qwen4ExpConfig` for its block functions; 64 until TF-P02-104, 2026-12-07: NVIDIA's dense tensor group names, inside its own crate, a name one of these types also carries, and the scan compares names)
- `tenta-request-runtime` — 56
- `tenta-rng` — 1
- `tenta-schedule` — 11 (TF-P02-142, 2026-12-22, AMD now names `Crew`, `RowSpace` and `RowOperators` in the Nano row path. The count was 14 after the row API landed and 11 before it. 12 until TF-P02-140's Apple GPU slice 2, 2026-12-09: the Metal Stream program lands the shared plan's destinations and its tests read their `stream::StreamTarget`; 11 until `qwen4-exp` version 3, 2026-12-09: `stream::StreamParameters`, an affine destination's scales and biases, read through its fields; 10 until 2026-12-09's sparse attention, whose `stream::StreamIndex` AMD's Mixed engine is to name; 12 until 2026-12-09's n-gram layer and feed-forward naming `stream::StreamNgram` and `stream::StreamLayerParts`; 13 until 2026-12-09's stream layer naming `stream::StreamRead`; 14 until 2026-12-09's Mixed engine naming `stream::StreamParts`; 8 until 2026-12-09: the routed-stream part of a mixed plan, `stream::StreamParts` and its records, which AMD's Mixed engine will name; 6 until TF-P02-140's F1, 2026-12-08: the class-5 routed record's types, which the NVIDIA `Stream` engine and AMD's class-5 engine are to name)
- `tenta-scheduler` — 49
- `tenta-security` — 25
- `tenta-serving` — 160 (TF-P02-142, 2026-12-28: `UnparkWait`, what the executor's port answers of a parked answer that waits for its way back. 159 until then; 160 until AMD's picture tower, TF-P02-142, 2026-12-25. TF-P02-142 adds `model::NanoRankUpload` for the checked rank transfer pending backend integration, previously 159. TF-P02-142 adds `model::NanoPreparedTarget` for Nano on 2026-12-21. The previous count was 158. 157 until Muse Glimmer's text profile, 2026-12-19: `muse_glimmer_artifact::MuseGlimmerResident`, the resident metadata the producer builds, which the serving road's loader names next; 159 until the CLI's VoxCPM2 road, 2026-12-18, named `patch_model`'s `PatchSpeechModel` and `ExecutorPatches`, leaving `SpeakPatches` and `TextIds` named through them; 156 until the speech-patches host, 2026-12-18: `patch_model`'s `SpeakPatches`, `TextIds` and `PatchSpeechModel`; 155 until VoxCPM2's profile, 2026-12-18: `voxcpm2_artifact::VoxArtifact`, the artifact the serving road's loader names next; 154 until TF-P02-140, 2026-12-15: `execute::LonePlainSample`, a lone plain step's seconds and whether it ran on a let-go seat's road, is answered by the executor and read by the lone gate inside the crate; 153 until TF-P02-140, 2026-12-12: `side_rows::MappedBytes`, the admitted bytes read through mappings of their files, is built inside the crate by `side_rows_of` and named by its tests; 152 until TF-P02-104, 2026-12-10: `execute::PrefillCut`, a prompt call held or cut at a layer's end (ABI 80), is read by the driver inside the crate; 151 until TF-P02-104, 2026-12-08: `slots::RingWord`, the prompt word a ring pool's start chose and whether it holds the window, is read by the host through its fields; 152 until TF-P02-140, 2026-12-08: the converter's `RowDecodeRefusal` gave way to `tenta-ngram`'s row encodings; 152 since TF-P02-140's producer road, 2026-12-08: the `qwen4exp_artifact` module's types)
- `tenta-speculative` — 42
- `tenta-state` — 106
- `tenta-structured-output` — 18
- `tenta-telemetry` — 18
- `tenta-templates` — 5
- `tenta-tensor` — 9
- `tenta-tensor-parallel` — 24 (TF-P02-142, 2026-12-28 deletes `NanoExchanges`: the exchanges of a pass are counted where its table is written; NVIDIA's holder of one copy of a matrix names two more of the crate's types, previously 27. TF-P02-142, 2026-12-28 adds `NanoSplit`, `NanoExchanges`, `PartColumns` and `NanoShare`, the shares and exchanges of a Nano group, which NVIDIA reads through their fields and functions, previously 23. TF-P02-142, 2026-12-24: the seats of NVIDIA's Nano cut the planes of their cache themselves (`nano_seats.rs`) and no longer name `SparsePlanes`, previously 22. TF-P02-142 the stages of NVIDIA's Nano span now name `SparsePlanes`, previously 23. TF-P02-142 NVIDIA expert dispatch now names `ExpertJob`, previously 24. TF-P02-142 NVIDIA sparse attention now consumes `NanoPartialOrder`, previously 25. TF-P02-142 adds `nemochonk::NanoPartialOrder` for the three device record layouts, pending integration into the resident engines, previously 24. TF-P02-142 adds `nemochonk::ExpertJob` for the host route replay pending backend dispatch, previously 23. TF-P02-142 adds `SparsePlanes` for per-rank cache backing, previously 22. TF-P02-142, 2026-12-21 adds `nemochonk::NanoSeatState` for the rank sizing example pending backend admission. Previously 19 from TF-P02-104, 2026-12-07, when NVIDIA's group of rank engines was named `TensorGroup`; 20 since TF-P02-140, 2026-12-12: `partition::SliceRecord`, the sequence split's combine record, which AMD's Gemma 4 adoption names next; 21 since the pair scaling series of 2026-12-12: `exchange::SplitEnd`, the one rule's answer, read through its fields where `exchange::split_end` is called; 20 since NVIDIA's sequence slices of 2026-12-15, whose ranks name `partition::AttentionPlace`; 21 since NVIDIA's routed stream group of 2026-12-16: `residency::StreamAttentionPlace`, a rank's key heads and sequence slice, read through its share's fields)
- `tenta-tensor-processors` — 33 (TF-P02-142, 2026-12-23: the image reader of a served vision tower names `vision_patches::ImagePatches`; 34 until then)
- `tenta-tokenizer` — 5
- `tenta-transport` — 57
- `tenta-tts` — 3 (7 on 2026-12-17 with VoxCPM2's first shared half; 4 once its readers and oracle moved to `tenta-voxcpm2`; 3 once the Apple GPU's engine named the prompt layout, the flow and stream state types staying until the plugin words name them)
- `tenta-vision-tower` — 1
- `tenta-voxcpm2` — 12 (11 until `q4k_step`, 2026-12-19, the `Q4_K` step product's one definition, whose `Q4kRowProduct` a backend's card tests name (NVIDIA's first, AMD's once its `Q4_K` tiles land); 12 until AMD's VoxCPM2 engine, 2026-12-18, named the decoder block's planes (`BlockPlanes`), which its VAE plans walk; 15 until NVIDIA's VoxCPM2 engine adopted `served`, 2026-12-18, naming the unit, VAE and reference encoder planes (`UnitPlanes`, `VaePlanes`, `ReferencePlanes`) and `WeightBytes`, which its host planes answer, and deleting its own arena, whose docs named `ResidentPlane`; 17 until the Apple GPU adopted `served`, 2026-12-18, naming its planes, products, runs of floats and requests; 11 until `served`, 2026-12-18, the device-neutral load of a resident VoxCPM2 every backend's group 51 reads, whose wire and plane types the AMD engine names first and the Apple GPU and NVIDIA engines once they adopt it; 13 until NVIDIA's VoxCPM2 engine, 2026-12-18, named `ResidentForm` and `ResidentPlane` as the forms its own arena mirrors; 14 until the serving road, 2026-12-18, read the tokenizer through `tokenize::VoxTokenizer`; 15 until 2026-12-18, when `ResidentForm` became the artifact's `VoxPlaneForm` re-exported; VoxCPM2's host readers and CPU oracle, TF-P02-082, 2026-12-17; 18 until 2026-12-18, when the `voxcpm2` artifact's builder named `VoxShape`, `ResidentArena`, `GgufTensors` (its real-file test) and the arena's new `PlannedPlane`, leaving `ResidentPlane` and `ResidentForm` to the Apple GPU's device tests)
- `tenta-w4a8` — 7
- `tenta-whisper` — 2

## ADR-0028 trusted model transport separation

The device count increases by two for `TrustedModelTransport` and `WorkerTransport`. Both are
used by the device adapter implementations, worker dispatcher and model fixture; no other crate
currently names these traits directly. This records the existing-use boundary of the relocated
ABI9 methods, not model authority or a new unused fallback API. Full-gate/source acceptance is
tracked in TF-P02-011 and TF-P02-029.

## ADR-0034 Stage 1 — 2026-09-18

Four counts moved, and each is a consequence of the source rather than a new debt taken on
deliberately:

- **`tenta-backend-amd` 174 → 184.** The plan builder (`kernels::plan`) and the plugin's model
  group (`plugin::resident`) are new public surface that only this crate and its own examples name
  today. The ABI's callers reach them through the `extern "C"` tables, which are function pointers
  and not types, so the group being live changes nothing here; the first external namer will be
  `tools/tenta` at ADR-0034 Stage 3.
- **`tenta-device` 148 → 140.** Nothing was removed. `tenta-backend-amd` gained a
  `[dev-dependencies]` edge on `tenta-device` with its `fixture` feature, so eight types of the
  conforming fixture are now named outside their own crate. The edge exists so this backend's copy
  of ADR-0034's poison rule is held against the rule itself, and it is a development dependency:
  no dependent of the AMD crate carries it and the measured-path walk does not read it.
- **`tenta-execution-artifact` 6 → 5.** `ResidentMetadataSource` is now named by
  `tenta-backend-amd`'s plan builder, which is exactly the wiring this record calls the way down.
- **`tenta-serving` 47 → 45.** `AdmittedModelSnapshot` and `ProducedManifest` are named by the AMD
  differential example, which is the first consumer ADR-0019's producer has had.


## Bounded U7a/NPY declaration integration — 2026-10-02

The original changed gate reported these exact inventory changes. They record source declarations and the scanner's lexical mentions, not production consumers, model compatibility, financial source ownership or numerical/backend authority. The original failure and source/test packets are retained in evidence/TF-P02-023. No scanner, test, gate or declared transcript was changed.

- **tenta-model-formats: 4 to 9.** StoredKind, StoredDtype, MlxSourceProfile, MlxNumericDtype and NpyUsage are the current immutable NPY document's stored dtype, explicit historical MLX interpretation and parser usage vocabulary. Their actual APIs use them internally; no other crate currently names them.
- **tenta-model-runtime: 71 to 89.** Nineteen new counted source names replace one removed counted TensorElementEncoding: SourceEndian, SourceUse, SourceValueIdentity, SourceStorageGeometry, SourceEncoding, SourceRange, SourceTraversal, BitOrder, PackedBoundary, WireScalarEncoding, WireValueChunk, SparseIndexLayout, SourcePayload, SidecarRole, SourceSidecarBinding, SourceTransformIdentity, SourceDerivation, SourceArtifactFact and NpyWeightSource. They carry the implemented source encoding, finite payload, sidecar, derivation and original NPY adapter declarations. PaddingPolicy is separately recorded as a distinct source-padding meaning on the exact two-crate duplicate-name list.
- **tenta-quant: 24 to 20.** RegisteredSemanticRef is now named by the production source API. NumericStorageDescriptorDraft, NumericSignedness and NumericRoleSet are named only by the new inline registered_source_profile_tests module. The current scanner collects words from the whole admitted weights.rs file, including its inline cfg(test) body; these three lexical mentions do not establish production consumers. ElementType, NumericRegistry and ResolvedElement were already named by unchanged crates and do not explain this movement. This explicitly records that measurement limitation rather than calling the decrease production wiring.

### Original NPZ source vocabulary — 2026-10-02

The bounded original NPZ adapter changes model-formats9 to14: six new counted names are offset by StoredDtype, which now has a genuine external production parameter use in the single shared npy_source_tensor geometry helper. The six new names are NpzUsage, NpzEntry, NpzDirectory, MemberBytes, ArraySummary and NpzMember are public container facts used internally but not named by another admitted crate. NpzDocument has an actual non-test external caller in model-runtime. NpzLimits and NpzBudget have only inline cfg(test) external mentions in weights.rs; the existing whole-admitted-file word collector counts those lexical speakers, which is not evidence of production integration. Generic Error is already spoken elsewhere. The crate-private NpyArrayParts and artifact-name function are not unrestricted public type surface. Model-runtime89 to90 adds NpzWeightSource, whose current uses remain within its own crate. No scanner or enforcement rule changes. Production source ownership, verified multi-artifact association and numerical execution remain separate unfinished obligations.

### Original indexed safetensors source vocabulary — 2026-10-02

The exact16 applied source checkpoint adds SafetensorsMember and SafetensorsUsage to the model-formats count (14 to16), and SafetensorsSetWeightSource to model-runtime (91 to92). These names have no external admitted-source lexical mentions; internal exports and tests are not external consumers. SafetensorsSet has an actual production parameter use in the shared runtime projection. SafetensorsBudget, SafetensorsCollectionLimits and IndexHint have external inline cfg(test) mentions in weights.rs, which the existing whole-admitted-file collector counts; this does not establish production callers. The quant count stays20. This is a static source-delta reconciliation pending the genuine original gate, with no scanner, enforcement or runtime changes. The ledger data file is an explicit documentary addition to the task scope. Funding, numerical and model/backend authority remain unproved.

### Indexed-source incidental lexical telemetry mention — 2026-10-02

The genuine original changed gate reports telemetry19 to18. The new json.rs source comment contains the identifier Aggregate, so the unchanged whole-admitted-file word collector treats it as an external lexical mention of telemetry::Aggregate. This is an incidental comment word, not a type reference or production consumer. The truthful count records the existing measurement limitation without inventing wiring or changing the scanner. Formats16, runtime92 and quant20 remain unchanged.

The accepted original full JSON source introduces the public JsonNumber and JsonValue source AST and removes IndexHint in place. The original lexical scanner reports formats17 rather than16. This deliberately records the current unused public surface; it does not claim a numerical/backend consumer or waive integration work. The scanner and its admitted production scopes are unchanged.

## Original owning GGUF and registered literal source vocabulary — 2026-10-03

The unchanged original validator ELF diagnostic on exact private1172 source reports the five following counts. Its incomplete evidence-reference projection is separately retained and is not a main gate pass. The independent per-name census matches these original scanner counts. The scanner collects raw words from its admitted files, including comments, literals and inline test bodies; a lexical mention alone is not a production consumer.

- **tenta-device: 137 to 147.** Newly counted public source names: `BootstrapInterrupted`, `BootstrapLimit`, `BootstrapLimitReading`, `BootstrapOperation`, `CurrentSourceOperation`, `SourceAllocationSiteV1`, `SourceGateRefusal`, `SourceOperationContext`, `SourceParentRegistrationLease`, `SourceThreadObservation`. The newly counted names have no foreign admitted-file lexical mention and remain unconsumed source vocabulary debt.
- **tenta-model-formats: 41 to 48.** Newly counted public source names: `DirectoryInterrupted`, `FrozenInterrupted`, `GgufDirectoryReceiver`, `GgufDirectoryView`, `GgufReadInterrupted`, `OriginalDirectoryRefusalView`, `OriginalDirectoryTarget`. The newly counted names have no foreign admitted-file lexical mention and remain unconsumed source vocabulary debt.
- **tenta-quant: 21 to 28.** Newly counted public source names: `BlockIntegerParameters`, `BlockProfileDefect`, `IntegerCodeTransform`, `LiteralCodebookDefect`, `LiteralCodebookDraft`, `LiteralCodebookLimits`, `LiteralCodebookSemantics`. The newly counted names have no foreign admitted-file lexical mention and remain unconsumed source vocabulary debt.
- **tenta-serving: 48 to 49.** Newly counted public source names: `ModelAdmissionCause`, `OriginalProductionCause`. Removed counted declaration: `SequentialCause`. The newly counted names have no foreign admitted-file lexical mention and remain unconsumed source vocabulary debt.
- **tenta-tokenizer: 2 to 5.** Newly counted public source names: `TokenizerConstructionCause`, `TokenizerContractReady`, `TokenizerDocumentSource`. The newly counted names have no foreign admitted-file lexical mention and remain unconsumed source vocabulary debt.

Model-runtime remains93. The precise private tokenizer source seal name replaces its generic private `Sealed` trait in place, with all eight declaration/bound/implementation sites migrated and no alias or duplicate-name exemption. No scanner, gate, test assertion, numeric transcript or financial authority is changed by this count record. The43 unfinished-provider strict-lint diagnostic groups and serving PermissionDenied/WorkerLost failures remain open; no diagnostic is suppressed and no fake consumer is added.

The original main gate on 2026-10-03 measured tokenizer inventory6 after the private source seal was renamed in place. The additional lexically public declaration is `TokenizerSourceSeal`: it has no foreign admitted-source mention. The former generic `Sealed` spelling had incidental foreign lexical mentions, which were not tokenizer consumers. This precise private-module trait remains unconsumed source vocabulary debt. Only the measured tokenizer ledger5→6 changes; the scanner, original gate and genuine callers remain unchanged.

## EmbeddingGemma reference integration — 2026-10-08

The unchanged scanner counts32 unused public reference types after the accepted
EmbeddingGemma reference is merged, up from27. The five public reference vocabulary
types are recorded as unconsumed, without a production wrapper, alias or scanner change.
The Qwen3.5 reader handles the same enum's added F16/Bf16 scalar variants through
its existing scalar decoder so the shared reference crate stays exhaustive.
## EmbeddingGemma AMD source checkpoint — 2026-10-08

The unchanged validator reports AMD212 (three new program IR vocabulary types),
reference32 (five EmbeddingGemma reference types retained across prerequisite integration),
and serving61 (the host EmbeddingProjection before its CLI caller is wired). These are
measured unused public surface counts, not production consumers or new exemptions.
The accepted profile uses these programs only after its codec, admission and schedule
are implemented and verified. No scanner or gate assertion changes.


- **S4c2a, 2026-10-08:** `tenta-model-runtime` 148 to 147 because the serving constructor now
  names the immutable completed `OnnxGraphArtifact` in production. `tenta-serving` 63 to 64
  counts the graph-pins type; `ModelVersions` is consumed by the assigned production CLI
  catalog. Exact measured declarations/references are reconciled centrally after source
  `700017d9`; the scanner and other ledger entries are unchanged.

- **S4d part 2, 2026-10-09 (TF-P02-080, E3/E4/E5):** `tenta-serving` 71 -> 73. The `/v1/tensors`
  route adds `GraphRoutes` (the graph ports and the one account a server answers the binary routes
  with) and `HttpHead` (a request's head, read before its body). Nothing outside the crate names
  them until the production composition (E1/E6) builds a `GraphRoutes` in `tenta serve`. The
  scanner is unchanged.

- **S4d part 2, 2026-10-09 (TF-P02-080, E1/E6):** `tenta-serving` 73 -> 67. The graph road of
  `tenta serve` and `tenta run --tensors` names `GraphRoutes`, `GraphOnly`, `GraphDeclaration`,
  `GraphSession`, `ServedGraph` and `GraphCharges` from the binary; `HttpHead` and the other
  graph vocabulary stay crate-internal. `GraphOnly` and `GraphDeclaration` are new and named at
  once. `tenta` is unchanged: its graph front and catalog are `pub(crate)`. The scanner is
  unchanged.

- **S4d step 4, 2026-10-09 (TF-P02-080, the task-level vision amendment):** `tenta-serving`
  67 -> 69 and `tenta-tensor-processors` 23 -> 25. Serving adds `Detected` (a detection answer,
  reached through `TensorGraphAnswer::detection`), `DetectionForm` (the borrowed multipart reader's
  result) and `DetectionTask` (named by the binary's `run --image`). The processors add the
  `image-decode` v1 vocabulary: `ImageFormat`, `ImageHeader` and `ImageRefusal` are named by
  serving; `ImageLimits`, `Orientation` and `DecodedImage` are reached only through constants,
  accessors and return values. The scanner is unchanged.

- **TF-P02-101, 2026-10-26 (decode products at 17-64 rows):** `tenta-backend-amd` 306 -> 308.
  `Mxfp4GemmF16T48KernelIr` and `Mxfp4GemmF16T64KernelIr` are the two new generated MXFP4 products'
  kernel descriptions, reached only through the emitter's registry and `kernel-forge`. The scanner
  is unchanged.

- **TF-P02-117, 2026-10-27 (replica steps overlap, ADR-0061 P2):** `tenta-device` 165 -> 167.
  `StepWord`, `StepCrossing` and `CrossedStep` are the step-word crossing's vocabulary in the public
  `TrustedSessionTransport` trait's `begin_step` and `settle_step`; only the crate's in-process
  adapter and session name them (+3). The AMD backend's test of a `prefill_rows` call that decides
  nothing now names a batched-prefill representation the crate exported unnamed (-1). The scanner
  is unchanged.

- `tenta-backend-nvidia` 147 (TF-P02-142, 2026-12-28 adds `CacheSlice` and `FoldRecords`, the slices of the divided cache and the records a fold joins, public as the job table's other lines are, previously 145. TF-P02-142, 2026-12-28 adds the lines of the job table of NemoChonk Nano's group and its lists of experts, public as the crate's other emitters are, previously 139. TF-P02-142 adds `Int8Box`, one tensor map of the INT8 tile that takes its stages as boxes, public as the crate's other emitters are, previously 138. TF-P02-142 adds `NanoCopies`, the second copies of its matrices that a target holds, public as `NanoSeatPlan` that carries it is, previously 137. TF-P02-142 adds `ResidualRows`, whether the residual streams of a pass lie in FP32 or in BF16, and `SmallRows`, how many rows a small prompt product answers, public as `TurnRows` and the builders that take them are, previously 135. TF-P02-140 adds `PageStride`, how the pages of a kernel's state arrays lie, public as the recurrence, n-gram and index kernels' builders that take it are, named only by the crate's `stream_residual` test and `product_ptx_hash` example, previously 134. TF-P02-142 adds `TurnRows`, what a residual turn writes beside its rows, public as the turn's builder that takes it is, previously 133. AMD's crate names a type of its own `Readout` and the scan compares names, so NVIDIA's no longer counts, previously 134. TF-P02-142 adds `Readout`, a row's readout that waits for the prediction head, and `SpanRun`, a seat's rows in a verify, public as the calls of `NanoSpan` that take them are, previously 132. TF-P02-142 adds `Int8Codes`, the 8 or 16 bits of the INT8 products' activations, public as `Int8Matrix` that holds it is, previously 131. TF-P02-142 adds `NanoSpan`, the seat of a target over the stages of a span by layers, previously 130. TF-P02-142 adds the INT8 prompt products' `Int8Weights`, the encoding that a program reads, and `Int8Matrix`, that encoding with its tile; public as the crate's other emitters are, for a build without the `nvidia` feature has no caller of them and would call them dead code, previously 128. TF-P02-142 adds the FP16 prompt products' `HalfForm` and `HalfOut`, the matrix and the output of their one builder, previously 126. TF-P02-142 adds `NanoPrediction` for the native prediction attention component and replaces `NanoArenaUpload` with `NanoTargetUpload` and `NanoSeatPlan` and adds `NanoMtpCache`, previously 123. TF-P02-142 adds `NanoExperts`, `NanoOperators` and `NanoSession` for serialized CUDA execution before plugin admission, previously 120. TF-P02-142 adds `NanoState`, `NanoSparse`, `NanoArenaUpload`, `NanoArenas` and `NanoFeedForward` for NVIDIA resident execution, previously 115. `TF-P02-104`, 2026-10-26, the driver layer beside TF-P02-105's emitter and kernel types, 29 with the attention kernels' `HeadDimRefusal`; 32 with the loader's `MetaValue`, `GgufTensor` and `GgufFile`; 36 with the engine's `EngineError`, `EngineLimits`, `StepRow` and `EngineShape`; 39 with its `Mxfp4Weight` and `GgufSource`, which the model groups of the plugin will name; 40 with `tp::ShardedEngine`, 2026-10-27, the tensor-parallel group of engines, which only the crate's `tp_step` example drives until the plugin serves a group; 41 with the speculative verification's `SpeculativeRun`, which the plugin names only inside the crate, 2026-10-27; 42 with the drafter's `DraftSeat`, named by the plugin once `draft` is wired, 2026-10-27; 43 with the K-quant products' `KQuantShapeRefusal`, which the dense engine's launches will return, 2026-10-27; 46 with the NVFP4 and Q8_0 weights' `Nvfp4Weight`, `Q8Weight` and `WeightKind`, which the resident weights of the plugin name inside the crate, 2026-10-27; 47 with the K-quant matrices' `KQuantWeight`, 2026-10-27; 48 with the delta-rule kernels' `StateFormat`, which only the crate's engine and plugin name, 2026-10-27; 50 with the dense llama engine's `LlamaEngine` and `DenseShape`, which only the crate's `dense_step` and `dense_batch` examples drive until the plugin serves a dense model, 2026-10-27): the driver's TF-P02-105 (2026-10-27) adds the encoder's `NvidiaEncoderEngine` and `EncoderShape`. The encoder's `LayerGeometry`, `RopeKind` and `GemmaSpec` (M4, 2026-10-27) make 55; the MLX affine matrix `AffineWeight` (M5, 2026-10-27) makes 56; the Whisper engine's `NvidiaWhisperEngine`, `NvidiaWhisperShape`, `WhisperMatrix`, `WhisperTensors` and `WhisperError` (TF-P02-081, 2026-10-27, named by the plugin once its group 32 words are wired) make 61. TF-P02-104 (2026-10-27) adds the driver layer's `PinnedBuffer`, the page-locked host page of the asynchronous snapshot copy, which only the crate's plugin and the `async_snapshot_check` example name: 62. TF-P02-104 (2026-10-28) adds `tp::GroupSnapshotCopy`, a tensor group's snapshot page in flight (one event a rank), which only the crate's plugin and the `async_snapshot_check` example name: 64. TF-P02-104 (2026-10-28) adds the driver layer's `PinnedPageMaker`, which allocates a card's page-locked snapshot pages from any thread so the snapshot pool grows beside the serving thread, named only by the crate's plugin: 65. TF-P02-104 (2026-10-30) adds the decode attention's `DecodeLanes` mode, which only the engines inside the crate and the `decode_quality` example name: 66. TF-P02-080 (2026-11-01) adds the pointwise and depthwise convolution kernels' variant type of the graph road, named only inside the crate: 68. TF-P02-136 (2026-11-01) adds the vision tower engine's `NvidiaVisionEngine`, `NvidiaVisionShape`, `VisionMatrix`, `VisionTensors` and `NvidiaVisionError`, named by the plugin inside the crate and by the crate's `vision_direct` example: 73. TF-P02-136 (2026-11-01) adds the text engine's `PassImages`, the rotary positions and image rows of one pass, named only by the plugin inside the crate: 74. TF-P02-080 (2026-11-01) adds the constant Pad's table pair `PadTables`, named only by the plugin inside the crate: 75. TF-P02-081 (2026-11-02) adds the wide f16 product's `F16WideTiling`, named only inside the crate and by the `f16_gemm_bench` example: 76. TF-P02-104 (2026-11-04) deletes the decode attention's `DecodeLanes` mode with its switch: 79 once its record's 80 loses it. TF-P02-104 (2026-11-04) adds the encoder's `EncoderAttention` (the half-precision or `f32` attention of a load), named only by the plugin inside the crate: 80. TF-P02-104 (2026-11-06) adds the matrix-unit Conv's epilogue tail description `ConvTail` and its input classes `TailInput`, named only by the plugin inside the crate and by the `graph_conv_tail` test: 82.; 85 with `Fp8Weight`, the FP8 matrix the resident reader hands the engine (TF-P02-104, 2026-11-13); 86 with `Bf16Weight`, the BF16 matrix the resident reader hands the engine (TF-P02-104, 2026-11-14); 88 with `Shortfall`, the answer of `OneBudget::request` and `refused` (TF-P02-104, 2026-11-14), named only inside the crate until the engine's growable pools call the budget (`Grant` is named by no one outside; `OneBudget` is named by the `pool_shrink_probe` example); 87 again once `OneBudget`, `Grant` and `Shortfall` moved to `tenta-cache` as `tenta_cache::one_budget`, the one ledger every backend holds (TF-P02-104, 2026-11-14); 88 with `tp::ExchangeWire`, the wire a tensor group's exchange carries, public so the exchange examples load each group by `ShardedEngine::load_carrying` once the `TENTA_NVIDIA_EXCHANGE_PRECISION` alias they set was deleted (TF-P02-104, 2026-11-16); 89 with the driver's `StreamKind`, the argument of `Card::create_stream`, public as that function is (the examples and `tests/registry.rs` create streams) (TF-P02-104, 2026-11-20; 90 with the prompt delta rule's group form's host head `GroupHead`, which its card test outside the crate builds; 91 with the group kernel's `DeltaGroupOutput`, the raw or the final outputs it writes, named by its card test and the crate's probe (TF-P02-104, 2026-11-21); 93 with the driver's `HostRange` and `HostRegistration`, the argument and the answer of `Card::register_host`, public as that function is, named only by the crate's group 44 copy queue (TF-P02-104, 2026-11-22); 94 with the plugin's `AfterEffect`, the record a refusal met inside a step's body writes, public as the variant `NvidiaRefusal::BusyAfterEffect` that carries it is, named only inside the crate (TF-P02-104, 2026-11-24); 95 with the graph emitter's `Tile3`, the row of the tiled 3x3 Conv's table, public as `conv_tile3` and `conv_tile3_f32` are, named only by the crate's plugin and its own card test (TF-P02-104, 2026-11-30); 99 with the dense engine named `DenseEngine` (TF-P02-104, 2026-12-03): the Apple GPU's crate defines a type of that name and the scan compares names, so the engine no longer counts as named by nothing outside the crate; 104 with the tensor group's `GroupRank`, the rank engine a `TensorGroup` holds, `StopRecord`, a rank's record of a stopped step, and `DrafterPass`, the hybrid group's drafter state, less `ShardedEngine`, renamed `TensorGroup`, which the shared crate's type of that name now counts as named (TF-P02-104, 2026-12-07); 105 with the Gemma 4 row kernels' `ActivationBlocks`, the form a norm, sandwich or GeGLU writes its products' activations in (`Q8`, `Mxfp4`, `F32`), public as the builders that take it are, named only inside the crate, by its `product_ptx_hash` example and its `gemma4_block` card test (TF-P02-104, 2026-12-07); 106 with the emitter's `KernelPrelude`, a tensor group's fused exchange run first by a norm's own blocks, public as `KernelBuilder::prelude` and the norm builders that take it are, named only inside the crate (TF-P02-104, 2026-12-07); 109 with the stream kernels' types (TF-P02-140, 2026-12-08), which the `Stream` engine is to name; 110 with the `Stream` engine `NvidiaStreamEngine` (TF-P02-140, 2026-12-08), named only by the crate's plugin; 109 less the attention kernels' `HeadDimRefusal`, deleted with the decode, wide and prompt attention kernels no caller used (TF-P02-104, 2026-12-13); 110 with the E4M3 split prompt tile's `CodePowers`, where a layer's planes' powers go (the widened halves or the scales), public as `paged_flash_prompt_split_e4m3` that takes it is, named only inside the crate and by its `attention_ptx_hash` example (TF-P02-104, 2026-12-17); 111 with the one-run Q4_K product's `RunsRefusal`, the refusal of its repack and launches, named only by its own card test and `q4k_token_bench` example until the engine runs Muse Glimmer (TF-P02-141, 2026-12-19); 113 with its fused quantisers' `TokenNorm` and `TokenGate`, named by the same card test and example until the engine runs Muse Glimmer (TF-P02-141, 2026-12-19); 115 with the tile's `TileEpilogue` and `TileInput`, its gated epilogues and the input it quantises itself, named by the same card test and example until the engine runs Muse Glimmer (TF-P02-141, 2026-12-19))
  handle, report and refusal types (`CardInfo`, `FunctionAttributes`, `Arg`, `Stream`, `Event`, `Function`,
  `LoadedModule`, `DeviceView`, `Arena`, `ArenaFull`, `LoadedKernel`, `ModuleMap`, `ModuleRefusal`) are returned
  from or passed into the driver's entry points; no other crate names them until the plugin skeleton wires the
  driver up. ABI 36 group 35 on the NVIDIA engines (2026-11-02): `CardStepFlight`, the events and row count of a decode step left on the card (returned by `Engine::step_submit` and `LlamaEngine::step_submit`, named only by the plugin's own `ServedModel`) adds one (+1). The drafter's lazy follow and the graph road's kernels (TF-P02-104 and TF-P02-080, 2026-11-02) add three more types the crate names only inside itself and in its examples (+3: 77 to 80). The scanner is unchanged. The matrix unit's Conv takes its operands' mode (TF-P02-104, 2026-12-01): `ConvMmaOperands`, named by the plugin, its tests and the examples inside the crate (+1: 95 to 96). Gemma 4's block kernels (TF-P02-104, 2026-12-02): `SandwichThen`, what `gemma4_sandwich_f32` quantises after it updates the state, public as that builder is, named only by its card test until the Gemma 4 engine inside the crate builds the kernels (+1: 99 to 100).
- **2026-11-03, CPU encoder integer dot.** `tenta-cpu-simd` 6 → **8**: the two byte-lane types `I8x32` and `U8x32` (`x86.rs`) are named by no code outside the crate (the backend uses them only through the token's methods); the deliberate step, as the other lane types.
- **2026-11-03, `3187af8f7` (AVX512-VNNI level).** `tenta-cpu-simd` 9 → **7**, as measured: the backend's generic `ByteDot` trait (`encoder_int.rs`) now names `x86::I8x32` and `x86::U8x32` in its signatures, so those two byte-lane types are no longer unnamed outside the crate (`Avx512Vnni` is named by the backend as well). Found by the validator after `d5b48bbc0`; the pool's `performance_split` is a function and adds no type.
- **TF-P02-104 S2-3, 2026-11-09 (narrow W4A8 decode and verify products, default off):** `tenta-backend-amd` 339 -> 342.
  `Mxfp4W4a8R32T16KernelIr`, `Mxfp4W4a8R64T16KernelIr` and `Mxfp4W4a8R64T64KernelIr` are the three generated narrow W4A8
  products' kernel descriptions, reached only through the emitter's registry and `kernel-forge`, as the TF-P02-101 products were.
  `kernel-forge`'s `NarrowShape` is `pub(crate)` and not counted. The scanner is unchanged.
- **TF-P02-104, 2026-11-13 (DSpine over a quantized target head):** `tenta-backend-amd` 371 -> 372. `Q6RerankKernelIr` is the
  `Q6Rerank` program's kernel record, named only by its own module spec as every kernel record is. The scanner is unchanged.
- **ABI 54, 2026-11-17 (group 44, asynchronous prefix transfers):** `tenta-device` 182 -> 187. `TransferSegmentRepr`,
  `TransferStateRepr`, `TransferAnswerRepr`, `TransferAsyncLimitsRepr` and `PrefixTransferAsyncApi` are the group's
  representations and table, named today only inside the device crate (its adapter, fixture, conformance and layout); the
  host's round boundary (H1) and AMD's backend half name them next. The scanner is unchanged.
- **H1 step 1, 2026-11-17 (a tier image in registered regions):** `tenta-device` 187 -> 186. `ffi::TransferRegion` is named by
  `tenta-serving`'s `TierBytes` (an image the memory tier keeps in regions registered for group 44); `tenta-serving` 141 -> 142
  for `TierBytes` itself, named inside the crate only until the executor's asynchronous moves hand it out. The scanner is
  unchanged.
- **H1 step 2, 2026-11-17 (demotions moved without the loop waiting):** `tenta-device` 186 -> 185, `TransferSegmentRepr` named by
  `tenta-serving`'s move pool; `tenta-serving` 142 -> 143 for `tier_moves::FinishedMove`, the executor's collected move, named
  inside the crate only. The scanner is unchanged.
- **Move classes, 2026-11-17 (AMD's order, item 5):** `tenta-serving` 143 -> 144 for `tier_moves::MoveClass`, the class a tier
  move is enqueued under, named inside the crate only. The scanner is unchanged.
- **Lent chunks, 2026-11-17 (the disk read-back into a move pool):** `tenta-device` 182 -> 183 for `ffi::RegionWriter`, a
  registered region lent to one writer, named inside the crate only until the serving side's disk read-back takes it. The
  scanner is unchanged.
- **Disk read-back into lent chunks, 2026-11-17:** `tenta-device` 183 -> 182, `ffi::RegionWriter` named by `tenta-serving`'s
  move pool and disk worker. The scanner is unchanged.
- **Windowed exports to the disk, 2026-11-17 (ABI 55 on the host):** `tenta-serving` 144 -> 145 for
  `prefix_cache::ChunkStream`, the sink a tier hands back for an image a move pool exports window by window, named by the
  tier trait's `begin_chunk_demotion` and the serving runtime inside the crate only. The scanner is unchanged.
- **Move pool reserved at start, 2026-11-18 (owner decision):** `tenta-serving` 145 -> 146 for `tier_moves::MovePool`, what
  the reservation registered (`ExecutorFlowRuntime::reserve_move_pool`), whose fields `tools/tenta` prints on the `move_pool`
  start line without naming the type; `tier_moves::MovePoolCut` is named there. The scanner is unchanged.
- **Move pool reserved after each load, 2026-11-18 (AMD's coordinator):** `tenta-serving` 146 -> 145, `tier_moves::MovePool` named by
  `tools/tenta`, which keeps the pool reserved right after a model's load for its runtime to adopt and prints its
  `move_pool` line from it. The scanner is unchanged.
- **The bank stream of the synchronous image words, 2026-11-24 (ADR-0069 item A5, the crate's half):** `tenta-pool-runtime`
  22 -> 24 for `transfer::BankStream` and `transfer::StreamBanks`, the stream a card's part of an image crosses its two
  staging banks by and the device trait under it. AMD's adoption (the next commit of the series) names both and lowers the
  count again. The scanner is unchanged.
- **AMD's group 30 through the shared bank stream, 2026-11-24 (ADR-0069 item A5, AMD's half):** `tenta-pool-runtime`
  24 -> 22, `transfer::BankStream` and `transfer::StreamBanks` named by `tenta-backend-amd`'s `kernels::transfer`. The
  scanner is unchanged.
- **A move in two legs through a device's spill sets, 2026-11-24 (ADR-0069's amendment of 2026-11-23, its note of
  2026-11-24):** `tenta-pool-runtime` stays 22 with `staged_legs::TierStaging` added, what `SpillQueue::tier_staging`
  answers: NVIDIA's one-depth tier already names it where it reserves the spill sets' pages
  (`engine/tier_store.rs`), and its `tier_staging` follows. The scanner is unchanged.
- **The step below what its seat holds, 2026-11-25 (ADR-0069's amendment of 2026-11-25, the shared word):**
  `tenta-pool-runtime` 21 -> 22 for `write_roads::StepWrite`, what `SeatPool::write_ready_before_step` answers a device
  before a rewinding seat's step. No device asks the word yet; AMD's mixed engine is the first to name it (the
  amendment's order of work, step 2) and lowers the count again. The scanner is unchanged.
- **AMD's mixed engine asks the word, 2026-11-25 (the amendment's order of work, step 2):** `tenta-pool-runtime`
  22 -> 21, `write_roads::StepWrite` named by `tenta-backend-amd`'s `kernels::schedule::kv_budget`
  (`ScheduleEngine::write_ready_for_pass`). The scanner is unchanged.
- **TF-P02-104, 2026-12-01 (the matrix unit's Conv on narrow filter tiles):** `tenta-backend-nvidia` 96 -> 97.
  `emitter::kernels::graph_conv_mma::ConvMmaTile` is the block's tile of pixels by filters, named by the backend's own plugin,
  tests and examples and by no other crate. The scanner is unchanged.
- **TF-P02-104, 2026-12-02 (the post-norm encoder on NVIDIA):** `tenta-backend-nvidia` 97 -> 99.
  `post_norm::NvidiaPostNormEngine` and `post_norm::NvidiaPostNormShape` are the Polish reranker's engine and geometry, named
  by the backend's own plugin and its `post_norm_reranker` card test and by no other crate. The scanner is unchanged.
- **TF-P02-104, 2026-12-04 (the prompt split kernel's walk at heads of 512):** `tenta-backend-nvidia` 99 -> 101.
  `emitter::kernels::paged_flash_split::PromptSplitSpan` and `PromptSplitLaunch` are the span and the answer of the public
  `paged_flash_split_launch_config`, which derives a block's walk from the span; named by the backend's engine, tests and
  examples and by no other crate. The scanner is unchanged.
- **TF-P02-104, 2026-12-04 (ABI 72, group 48 `PromptChunkRun`):** `tenta-device` 184 -> 185. `session::ChunkRunAnswer` is
  what `ExecutionFront::prefill_chunk_run` answers: the chunks a run wrote and the refusal that stopped it. `tenta-serving`
  reads its fields without naming the type. The scanner is unchanged.
