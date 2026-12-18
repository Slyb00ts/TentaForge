# The measured path: one entry, and the edges that would go round it

`ARCH-BENCHMARKING` says that every benchmark goes down the same execution path as production
traffic and that no entry point bypasses admission, tokenization, the scheduler, sampling and
detokenization. `TF-P02-001` and its `ADR-0004` name which entry that is in phase P02: the one
public entry of `tenta-serving`, called by the same code whether the request arrived over HTTP or
through `runtime/tools/tenta`.

A rule like that cannot be kept by remembering it. This tree has been bitten six times by a pair of
places that had to agree and were changed one at a time — most recently between the P01 gate matrix
and the tree it was taken on. So the rule is a gate: `task-validator` reads this file, reads the
manifests, and exits non-zero when the binary grows an edge that goes round the entry.

## What the checks are

- **E139** — with the core active, every direct dependency of the entry crate must be either the
  core crate itself or a line of the allowlist below. An edge to a crate that is *reachable from the
  core* is the specific case `ADR-0004` calls a bypass: the entry can reach that crate through the
  core, so a direct edge to it exists only to skip the core. E139 also fires when the core is
  declared active and the entry does not depend on it at all — a measured path with no entry is not
  a measured path.
- **E139, the conduit half** — an allowlist line argues one *edge*, and a crate carries everything
  it reaches. So for each allowlisted crate, every crate it reaches that the core also reaches is
  reported unless a `conduit` line argues it. Added 2026-08-22, after the critic panel showed that
  `tenta-backend-amd` was allowlisted and reached `tenta-model-formats` — which the core reaches
  too, and which the lead ruled on 2026-08-21 the binary must reach only through the core — with
  the gate reporting success.
- **E140** — the other direction, so neither the allowlist nor the conduit list can rot. A line
  naming a crate that is no longer a direct dependency of the entry, or a crate that is not a member
  of the workspace, is an error against the line of this file; so is a `conduit` line whose reach
  has gone. Without this half the lists would be the second place held in agreement by hand, which
  is the same defect one floor up.

**Which sections are read.** `[dependencies]` and `[dev-dependencies]` of the **entry crate**, in
both their plain and their `[target.'cfg(..)'.…]` forms. Development dependencies used to be
excluded with the reason "not edges of the shipped binary"; a `bench` or an `example` target of the
entry compiles against them, and `ARCH-BENCHMARKING` requires every benchmark to travel the same
path as production traffic, so an edge there is the same bypass one target over. `[build-dependencies]`
is still not read: a build script's edges are the build's, not the request's. The reachability walk
that decides what "the core reaches" follows `[dependencies]` only, because a crate's development
dependencies are compiled into nothing that depends on it.

Both are reported the way this tool reports everything: `path:line [CODE] message`, and the binary
exits `1`.

## Declaration

    declare entry = tenta
    declare core = tenta-serving
    declare core-active = yes

`core-active` was `no` until `TF-P02-024`, because a rule about a crate that is an eight-line stub
would have been a rule about nothing. `TF-P02-024` created the entry and turned it on in the same
change set.

**That last word is pinned in code.** Writing `no` there used to turn the whole rule off — one
word, no error, and nothing in the tree asserting otherwise. Since 2026-08-22
`the_shipped_declaration_keeps_the_core_active` in `runtime/tools/task-validator/src/lib.rs` reads
this file and fails unless the value is `yes`. Turning the core off again is therefore an edit of a
test with a reason written beside it, which is the shape every allowlist in this tool already has.

## Allowlist

A line is `allow <crate> = <reason>`. A crate with no reason is not on the list: the reason is the
whole point, because a bare name is a name nobody argued for.

    allow tenta-backend-amd = the entry binary composes its device statically, which chapter 6.1 of
    `ARCHITECTURE.md` permits: a backend is gated by a cargo feature, and the adapter contract is
    the same whether it is linked in or loaded. `tenta-serving` does not reach this crate — the
    serving core takes a backend through the `FlowBackend` contract and names no vendor — so the
    edge carries the binary to its device and not around the entry, which is the only thing E139
    asks. Rewritten 2026-08-25: this line used to argue a transitional window that ADR-0004 point 6
    opened and TF-P02-029 was to close, and to promise that the edge and the line would go
    together. ADR-0005 point 4a struck that condition down as unreachable and as measuring the
    wrong thing, so the promise had no trigger left and the window had no end. What this line
    excuses is exactly one thing: **the manifest edge**. It does not excuse a **call**. Chapter
    37's first invariant forbids model architecture from calling a device API directly, and no
    allowlist in this file can lift it: today `grep -rn 'tenta_backend_' runtime/tools/tenta/src/`
    answers with fourteen lines in four files, every one of them a violation this line neither
    covers nor is meant to cover. The rule that will read those calls is ordered by TF-P02-039 and
    does not exist yet. Expiry now: this line goes when `tenta-backend-amd` stops being a direct
    dependency of the entry crate — for whatever reason, dynamic loading or an out-of-process host
    among them — and E140 is what fails if only one of the two happens.
    allow tenta-backend-cpu = the second backend the entry binary composes statically, on the same
    argument as `tenta-backend-amd` above (chapter 6.1 of `ARCHITECTURE.md`: a backend is linked
    in or loaded behind one adapter contract), and for one command: `tenta placement --backend
    cpu`, the device probe (TF-P02-068 phase C, slice S6, 2026-09-26). The probe registers the
    backend, opens its device through the plugin ABI's typed fronts, reads ADR-0039's placement
    report around one allocation and prints a line; it admits, tokenizes, schedules, samples and
    executes nothing, and loads no model — this backend runs none until phase D. `tenta-serving`
    does not reach this crate, so the edge carries the binary to a device and not around the
    entry. It excuses the manifest edge and nothing else: the binary names the crate in
    `src/backend.rs` alone (`the_binary_names_its_backend_in_one_place`), and the parser refuses
    `--backend` on every command that loads a model. Expiry: this line goes when the crate stops
    being a direct dependency of the entry, and E140 fails if only one of the two happens.
    allow tenta-catalog = the catalogue of downloadable models (TF-P02-137): const data naming the pinned files of every model, voice, vision graph and drafter the project serves,
    read by `tenta models`. It is not on any request's path: it admits, tokenizes, schedules, samples and executes nothing, and `tenta-serving` does not reach it, so the
    edge carries the binary to a command that needs no model and no device (`tenta models list|info|pull|verify|remove`) and not around the entry. Expiry: this line goes
    when the crate stops being a direct dependency of the entry; E140 fails if only one of the two happens.
    allow tenta-fetch = the downloader of the catalogue's pinned files (TF-P02-137), on `tenta-catalog`'s argument: a file is written, hashed against its pin and renamed,
    nothing downloaded is executed, and no request travels through it. Same expiry.
    allow tenta-backend-apple-gpu = the third backend the entry binary composes statically, on
    the `tenta-backend-cpu` line's argument, behind the binary's `apple-gpu` feature and named only
    under `cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))`, for one
    command: `tenta placement --backend apple-gpu`, the device probe (TF-P02-077, 2026-10-03). It
    registers the backend, opens the Metal device through the plugin ABI's typed fronts, reads
    ADR-0039's placement report around one allocation and prints a line; it admits, tokenizes,
    schedules, samples and executes nothing, and loads no model. It excuses the manifest edge and
    nothing else: the binary names the crate in `src/backend.rs` alone, twice
    (`the_binary_names_its_backend_in_one_place`). Expiry: this line goes when the crate stops
    being a direct dependency of the entry, and E140 fails if only one of the two happens.
    allow tenta-backend-nvidia = the fourth backend the entry binary composes statically, behind the
    binary's `nvidia` feature and named only under `cfg(all(feature = "nvidia", target_os = "linux"))`
    (TF-P02-105, 2026-10-26). Like the AMD and Apple GPU lines it is the device the entry binary
    reaches through the plugin ABI's typed fronts (`tenta serve --backend nvidia`): it admits,
    tokenizes, schedules and samples nothing, and executes only what the ServingEntry hands it
    through the groups it declares. It excuses the manifest edge and nothing else: the binary names
    the crate in `src/backend.rs` alone. Expiry: this line goes when the crate stops being a direct
    dependency of the entry, and E140 fails if only one of the two happens.
    allow tenta-placement = a development edge, and only for the entry's own tests (TF-P02-068
    phase C, slice S2, 2026-09-25). The binary's tests format the `tenta placement` and `tenta
    kv_pool` lines off a `Placement` and a `KvPool` no engine made, and those two reports moved out
    of `tenta-backend-amd` into this crate; their test constructors are behind its `fixture`
    feature, which only a development edge enables. The crate has no dependencies and holds no step
    of `ARCH-REQUEST-FLOW` — it neither admits, tokenizes, schedules, samples nor executes; it is the
    placement arithmetic and the two reports it is printed as — and `tenta-serving` does not reach
    it, so the edge goes round nothing. The entry has no bench and no example target today. A
    **normal** edge is refused outright, by `the_reports_are_minted_by_this_backend_alone` in
    `backends/amd`, because naming the crate in a shipped build is naming `Placement::reported`.
    This line cannot tell the two kinds apart — an allow line admits the edge whichever table it
    is in — so that test, not this file, is what keeps it a development edge.
    Expiry, as rewritten by slice S4 (2026-09-25): S2 wrote that S4 would move the served-window
    rule and the per-model division into this crate, the core would reach it, and this line would
    go. S4 moved them into a second crate, `tenta-placement-host`, instead, because a normal edge
    from the core to *this* one would have handed it both unsealed traits and every forge they
    open; so the core reaches the host half and not this crate, and the tests still need the two
    reports from here. The line now goes when the binary's tests stop building reports — when
    they format the two lines off ABI structures they write themselves, or when the lines move
    into the core — and E140 fails if the edge and the line do not go together.
    allow tenta-test-models = a development edge only (`[dev-dependencies]`), and it reaches nothing:
    the crate has no dependency, computes nothing a request meets and answers one question, where
    this machine keeps the model files a card test reads. Before 2026-11-28 each test of the entry
    wrote that place out as a path of the machine it was written on; the owner ordered every such
    path out of the tree, and a path named in one crate is the form that keeps them out. It cannot
    carry the binary round the entry because no shipped target links it. Expiry: this line goes
    when the entry's tests name no model file, and E140 fails if only one of the two happens.

## Conduits

A line is `conduit <allowlisted crate> -> <crate it reaches> = <reason>`. It argues one *reach* of
one allowlisted crate, not the crate wholesale, and E140 removes it when the reach goes.

The original seven entries cover shared vocabulary, physical-representation crates and the capacity
descriptor. None of them is a step of `ARCH-REQUEST-FLOW`: nothing in them authenticates, validates,
renders a template, tokenizes, admits, schedules, samples, applies a constraint, commits or
detokenizes. A backend that owns physical representations reaches exactly these — which is why the
reach is argued and not the crate.

    conduit tenta-backend-amd -> tenta-ngram = the n-gram layer's host half of profile kind 14 (ADR-0068 amendment of
    2026-12-08): the hash of a token's table rows, a seat's token history, the table's row encodings and
    the gather from the table's file, one definition every backend serving the family calls; `tenta-serving`
    reaches the same crate to derive and decode the table it converts. Arithmetic and positional reads over
    bytes, no step of `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-amd -> tenta-core-types = the workspace's identity and secure-clock
    vocabulary. Every crate in the tree reaches it, including the core; it holds no step of the
    request flow and nothing a measurement is taken against.
    conduit tenta-backend-amd -> tenta-device = the capability declarations a backend makes about
    itself. The backend is the thing that declares them, so reaching this crate is the backend
    being a backend, not the binary going round the entry.
    conduit tenta-backend-amd -> tenta-memory = physical memory representations. `CLAUDE.md` gives
    backends exactly this: the physical side, while the State Runtime owns the logical handle.
    conduit tenta-backend-amd -> tenta-quant = block layouts of quantized weights, read by the
    kernels. The core reaches it too, through the model format; neither reads the other's copy.
    conduit tenta-backend-amd -> tenta-state = physical state representations, the same division as
    `tenta-memory`.
    conduit tenta-backend-amd -> tenta-plan = ADR-0021 makes the existing State Runtime validate
    the actual StateRepresentationConstraint and its canonical identity during association
    preparation. The backend reaches that typed owner dependency through tenta-state; this permits
    no CLI plan selection, authorization or request execution outside the serving entry.
    conduit tenta-backend-amd -> tenta-ir = ADR-0021's state association uses the existing StateSlot
    and closed plan StateKind vocabulary and explicit kind mapping. This transitive reach through
    tenta-state and tenta-plan adds no CLI IR construction or alternate execution entry.
    conduit tenta-backend-amd -> tenta-tensor = tensor shapes and strides. Vocabulary.
    conduit tenta-backend-amd -> tenta-cache = the capacity descriptor the kernels bound-check a
    dispatch against, and nothing above it: not the radix tree, not the entry store, not a state
    runtime. A backend that owns physical representations has to know how big its cache is before a
    request exists, which is the device path being the device path rather than the binary going
    round the entry.
    conduit tenta-backend-amd -> tenta-execution-artifact = ADR-0016's resident profiles, the
    manifest codec and the **one** source-to-destination transcode. ADR-0034 Stage 1 gives this
    backend the ratified ABI 9 model group, and the group's argument is a portable manifest: the
    plan builder in `kernels::plan` reads that manifest and the model group verifies the
    destination bytes it is handed. The crate is a leaf of `tenta-core-types` and `sha2`, both of
    which this backend already carries, so the edge puts nothing new under anything. It holds no
    step of `ARCH-REQUEST-FLOW`: it does not admit a file, does not tokenize, does not schedule and
    does not sample — `tenta-serving` owns admission and the producer, and reaches the same leaf
    for the same codec, so neither side reads the other's copy. The alternative is a **third**
    reading of ADR-0016's packing inside the plugin, which is what this edge exists to prevent.
    conduit tenta-backend-amd -> tenta-schedule = the seat ledger, pass geometry and model plan
    moved out of this backend (TF-P02-077, B1), and the shared graph rules its group 21 slice
    reads (TF-P02-080 decision S6-6); `tenta-serving` reaches the crate for a two-tier load's
    pinned staging, by the function this backend allocates that staging with (S6 packet §8 rule
    3). Pure rules over numbers and programs; nothing in it admits, tokenizes, samples or executes.
    conduit tenta-backend-amd -> tenta-placement-host = the pool and weight asks
    (`KvPoolSize`, `WeightsOnCard`), which the backend resolves against its own reading, reached
    through `tenta-placement` (TF-P02-068 phase C, slice S4, 2026-09-25). The host half also holds
    the served-window rule and the per-model division of one device; the backend calls neither,
    and its public re-export carries the two asks alone, pinned by
    `the_reports_are_minted_by_this_backend_alone`. Nothing in the crate admits, tokenizes,
    schedules, samples or executes: it is arithmetic over numbers a host already has, with no
    dependency of its own (`the_host_half_depends_on_nothing`). The binary names none of it
    through the backend — `the_binary_names_its_backend_in_one_place` refuses the asks in the
    adapter — and takes all of it from `tenta_serving::placement`.
    conduit tenta-backend-amd -> tenta-tensor-parallel = the partition core of universal tensor
    parallelism (ADR-0049, slice S24-1's backend half, 2026-10-20): the floor partition of
    indivisible units and the feed-forward, recurrence, attention and vocabulary shares the
    tensor-parallel road cuts every rank's shards by, and the barrier-AND fan-in its gates chain.
    `tenta-serving` reaches the same crate for the busiest rank's shard bytes a span's pool is sized
    against (`stages::tensor_shard_bytes`), so the host and the backend read one rule rather than
    two readings of "half". Pure arithmetic over numbers both sides already hold: it admits,
    tokenizes, schedules, samples and executes nothing.
    conduit tenta-backend-amd -> tenta-collectives = reached only through `tenta-tensor-parallel`,
    whose group runtime (ADR-0049 slice S24-2, CPU side) is a `Communicator` of this crate. The
    backend calls the partition core of that crate and nothing of its group runtime, so no
    collective runs on the device path; `tenta-serving` reaches the crate on the same road for the
    same arithmetic. A collective is a reduction schedule, not a step of `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-amd -> tenta-transport = reached only through `tenta-tensor-parallel` and
    `tenta-collectives`, for the node identity, control epoch and gate a communicator speaks in; the
    backend opens no connection and names none of it.
    conduit tenta-backend-amd -> tenta-security = reached only through `tenta-collectives`, whose
    communicator endpoints carry a security context; the backend authenticates and authorizes
    nothing through it.
    conduit tenta-backend-amd -> tenta-executor = reached only through `tenta-security`, which
    `tenta-collectives` depends on; the backend executes no request through it.
    conduit tenta-backend-amd -> tenta-telemetry = reached only through `tenta-executor` on the
    road above; the backend records no measurement through it.
    conduit tenta-backend-amd -> tenta-rng = reached only through `tenta-transport`; the backend's
    sampler takes its arithmetic from the kernels and draws nothing through this road.
    conduit tenta-backend-amd -> tenta-tts = the Piper voice's tensors and convolution table rebuilt
    from the sealed arena (`PiperWeights::assemble`), the host step between its two runs (log
    durations to frames, clamped to the voice's bound) and the Philox noise every backend draws
    (TF-P02-082, ABI 35 group 34); the same edge as `tenta-backend-nvidia`'s and
    `tenta-backend-apple-gpu`'s. Pure functions over bytes; no step of `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-amd -> tenta-w4a8 = the W4A8 expert product on the CPU (TF-P02-138 F3d,
    ADR-0068 §6.2): a rank's miss workers compute every expert the card does not hold with the one
    definition the card's product is held to; `tenta-serving` reaches the same crate for the
    producer's exact re-lay into `mxfp4-unit-r16`. Arithmetic over bytes, no step of
    `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-amd -> tenta-cpu-simd = the instruction-set token the expert product
    dispatches on and the shared worker pool a rank's miss workers split an expert over (TF-P02-138
    F3d); the same crate `tenta-backend-cpu` and `tenta-serving` reach. Vocabulary and threads, no
    step of `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-amd -> tenta-numerics = the project's cosine and sine (`tenta-cos`,
    `tenta-sin` v1) the host's rotary angle tables are computed with; `tenta-serving`
    reaches it through `tenta-schedule::rotary`, the one definition of a rotary's angles every engine
    reads (ADR-0016 amendment of 2026-12-02, slice 5). Pure functions, no step of `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-amd -> tenta-pool-runtime = the shared device runtime (ADR-0069) the backend's pools, moves and lanes are; `tenta-serving`
    reaches the crate for one definition, a request's blocks over a pool's lanes (`KvLanes::request_blocks`, ADR-0069
    amendment of 2026-12-05, decision 5), so the host's promise, card gap and staged gap are the figures the device
    promises by and not a second formula. The host calls that arithmetic alone: nothing it reaches there admits,
    tokenizes, samples or executes.
    conduit tenta-backend-amd -> tenta-spill = reached only through `tenta-pool-runtime`, whose weight streaming it is; `tenta-serving` reaches it
    on the same road as that line and calls none of it.
    conduit tenta-backend-amd -> tenta-voxcpm2 = VoxCPM2's shared served load (`tenta_voxcpm2::served`, ADR-0071):
    the shape, the planes by name, the host's folds and the wire's request every backend's group 51 reads, one
    definition instead of a copy a backend, as on the `tenta-backend-nvidia` and `tenta-backend-apple-gpu` lines.
    `tenta-serving` reaches it for the model's front end; the backend calls only the load.
    conduit tenta-backend-amd -> tenta-audio = reached only through `tenta-voxcpm2`, whose reference reader it is; the
    backend calls none of it.
    conduit tenta-backend-amd -> tenta-tokenizer = reached only through `tenta-voxcpm2`, whose text front end it is;
    the backend calls none of it.
    conduit tenta-backend-amd -> tenta-model-formats = reached only through `tenta-voxcpm2` and its `tenta-tokenizer`,
    whose GGUF reader they read the release with; the backend's own code outside its tests names none of it (the
    sealed arena's planes are read from the arena, never from a file). `tenta-serving` reaches the reader for the same
    files. No step of `ARCH-REQUEST-FLOW`.
    conduit tenta-catalog -> tenta-core-types = the workspace's identity vocabulary: the catalogue points at a `ReleasePin` for the length and SHA-256 of every
    served file and does not copy them. Every crate reaches it and it holds no step of the request flow (TF-P02-137).
    conduit tenta-fetch -> tenta-core-types = the same vocabulary, reached through `tenta-catalog` (TF-P02-137); the downloader names none of it.
    conduit tenta-backend-cpu -> tenta-ngram = reached only through `tenta-execution-artifact` and
    `tenta-model-formats`, which admit a kind-14 table's buffers with the n-gram hash (ADR-0068 amendment
    of 2026-12-08); the backend draws no row through this road. A leaf crate of no dependency.
    conduit tenta-backend-cpu -> tenta-core-types = the workspace's identity vocabulary, on the
    `tenta-backend-amd` line's argument: every crate reaches it and it holds no step of the request
    flow (TF-P02-068 slice S6).
    conduit tenta-backend-cpu -> tenta-rng = reached only through `tenta-device`, whose
    `SampledPickRepr::of_row` (ABI 45, group 42) is the one definition of the device-side sampled
    pick and draws with the host sampler's counter generator; this backend declares the group absent
    and draws nothing through this road.
    conduit tenta-backend-cpu -> tenta-device = the plugin ABI this backend implements and the
    capability declarations it makes about itself; reaching it is the backend being a backend, as
    for `tenta-backend-amd` (TF-P02-068 slice S6).
    conduit tenta-backend-cpu -> tenta-quant = the `Q8_0` block layout the backend's kernels read,
    one layout in the tree; the core reaches it through the model format and neither reads the
    other's copy (TF-P02-068 slice S6). The conformance matrix this backend also carries is behind
    its `matrix` feature, which only its own development edge turns on, so `tenta-conformance` —
    unshipped by design — is not reached from the binary.
    conduit tenta-backend-cpu -> tenta-execution-artifact = the `onnx-graph` v1 head codec and
    ADR-0035's leaf ledger, which the backend's graph load (ABI groups 13 and 21) parses, admits
    and verifies weight writes against (TF-P02-080 S3); a leaf of `tenta-core-types` and `sha2`,
    holding no step of `ARCH-REQUEST-FLOW`. `tenta-serving` produces the head and reaches the same
    codec, so neither side reads a copy of the other's.
    conduit tenta-backend-cpu -> tenta-placement-host = reached only through `tenta-pool-runtime`'s
    shared weight streaming (`weights`, ADR-0040 under ADR-0069, 2026-11-21); this backend streams no
    weights and names nothing of the crate.
    conduit tenta-backend-cpu -> tenta-cache = the capacity descriptor, reached through
    `tenta-schedule`, whose backend-neutral graph admission and arena plan the CPU's graph loads
    use (TF-P02-080 S3, decision S3-2), and directly, without the crate's runtime feature, for
    `one_budget::PoolMode` alone: the one definition of a workspace's pool accounting under ABI 50's
    one-budget pool, which every backend maps its pool kinds onto (ADR-0013 amendment of
    2026-11-14). Vocabulary; the backend names no store, radix tree or state runtime of the cache.
    conduit tenta-backend-cpu -> tenta-memory = a transitive reach of `tenta-cache` under
    `tenta-schedule` (the line above); named nowhere in this backend.
    conduit tenta-backend-cpu -> tenta-state = as the `tenta-memory` line: a transitive reach of
    `tenta-cache` under `tenta-schedule`, named nowhere in this backend.
    conduit tenta-backend-cpu -> tenta-plan = as the `tenta-memory` line, through `tenta-state`; no
    plan selection or request execution outside the serving entry.
    conduit tenta-backend-cpu -> tenta-ir = as the `tenta-plan` line; no IR construction.
    conduit tenta-backend-cpu -> tenta-tensor = tensor shapes and strides, reached as the
    `tenta-memory` line. Vocabulary.
    conduit tenta-backend-cpu -> tenta-cpu-simd = the SIMD lane vocabulary and runtime dispatch the
    backend's graph kernels are written on (TF-P02-092 CG1); vocabulary and instruction-set
    detection, no step of `ARCH-REQUEST-FLOW`. The JPEG decoder in `tenta-tensor-processors`, which
    `tenta-serving` reaches, names the same crate, so neither side keeps a copy of the other's.
    conduit tenta-backend-cpu -> tenta-schedule = the backend-neutral graph admission, arena plan
    and, since TF-P02-080 S6-A, the fused rewrite, `dispatch_order` and the two-tier staging figure
    (decision S6-6): pure functions over an admitted program that touch no tensor value. The CPU's
    graph load admits and plans with them (decision S3-2); `tenta-serving` reaches the same crate
    to compute a two-tier load's pinned staging by the same function the backend allocates it with
    (S6 packet §8 rule 3), so neither side keeps a copy of the other's rules. Nothing in it admits a
    request, tokenizes, schedules a request, samples or executes.
    conduit tenta-backend-cpu -> tenta-numerics = `tenta-exp` v1, the graph Sigmoid's `exp`
    (TF-P02-080 decision S6-14): a numeric primitive fixed to the bit by its contract, `no_std` and
    with no dependency. `tenta-serving` reaches it through `tenta-tensor-processors` for the
    detector decoders' box sizes; one definition, no step of `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-cpu -> tenta-tts = the Piper voice's tensors and convolution table rebuilt
    from the sealed constants (`PiperWeights::assemble`), the host step between its two runs (log
    durations to frames, clamped to the voice's bound) and the Philox noise every backend draws
    (ABI 35 group 34); the same edge as `tenta-backend-amd`'s, `tenta-backend-nvidia`'s and
    `tenta-backend-apple-gpu`'s. Pure functions over bytes; no step of `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-cpu -> tenta-pool-runtime = the shared device runtime (ADR-0069) the backend's pools, moves and lanes are; `tenta-serving`
    reaches the crate for one definition, a request's blocks over a pool's lanes (`KvLanes::request_blocks`, ADR-0069
    amendment of 2026-12-05, decision 5), so the host's promise, card gap and staged gap are the figures the device
    promises by and not a second formula. The host calls that arithmetic alone: nothing it reaches there admits,
    tokenizes, samples or executes.
    conduit tenta-backend-cpu -> tenta-spill = reached only through `tenta-pool-runtime`, whose weight streaming it is; `tenta-serving` reaches it
    on the same road as that line and calls none of it.
    conduit tenta-backend-nvidia -> tenta-ngram = reached only through `tenta-execution-artifact` and
    `tenta-model-formats`, which admit a kind-14 table's buffers with the n-gram hash (ADR-0068 amendment
    of 2026-12-08); the backend draws no row through this road. A leaf crate of no dependency.
    conduit tenta-backend-nvidia -> tenta-core-types = the workspace's identity vocabulary, on the
    `tenta-backend-amd` line's argument (TF-P02-105).
    conduit tenta-backend-nvidia -> tenta-device = the plugin ABI this backend implements and the
    capability declarations it makes; reaching it is the backend being a backend (TF-P02-105).
    conduit tenta-backend-nvidia -> tenta-execution-artifact = ADR-0016's resident profiles, the
    manifest codec with its ADR-0035 leaf tree and the resident metadata codec, which the model
    artifact load group (ABI group 13) admits, verifies and seals a manifest's arena against, on the
    `tenta-backend-apple-gpu` line's argument; `tenta-serving` produces the manifest and reaches the
    same codec (TF-P02-105).
    conduit tenta-backend-nvidia -> tenta-cache = the capacity descriptor (`CacheGeometry`,
    `BlockTable`) that the seats of group 15 map their pool blocks through, on the
    `tenta-backend-apple-gpu` line's argument, and nothing above the descriptor (TF-P02-105).
    conduit tenta-backend-nvidia -> tenta-placement-host = reached only through `tenta-pool-runtime`'s
    shared weight streaming (`weights`, ADR-0040 under ADR-0069, 2026-11-21), which makes the one
    three-tier decision there; this backend streams no weights yet and names nothing of the crate.
    conduit tenta-backend-nvidia -> tenta-quant = reached through `tenta-execution-artifact`'s
    declared dependencies (the codec line above); the backend names nothing of it (TF-P02-105).
    conduit tenta-backend-nvidia -> tenta-memory = reached only through `tenta-cache`'s declared
    dependencies; the backend names nothing of it (TF-P02-105).
    conduit tenta-backend-nvidia -> tenta-state = as the `tenta-memory` line: a transitive reach
    (TF-P02-105).
    conduit tenta-backend-nvidia -> tenta-plan = as the `tenta-memory` line, through
    `tenta-execution-artifact` (TF-P02-105).
    conduit tenta-backend-nvidia -> tenta-ir = as the `tenta-plan` line; no IR construction
    (TF-P02-105).
    conduit tenta-backend-nvidia -> tenta-tensor = tensor shapes and strides, reached as the
    `tenta-ir` line (TF-P02-105).
    conduit tenta-backend-nvidia -> tenta-schedule = the backend-neutral graph admission, the unfused
    program and its arena plan, which its group 21 slice reads (TF-P02-080 NV-2), on the
    `tenta-backend-cpu` and `tenta-backend-amd` lines' argument: pure functions over an admitted
    program that touch no tensor value, shared so no backend keeps a copy of another's rules.
    Nothing in it admits a request, tokenizes, schedules a request, samples or executes.
    conduit tenta-backend-nvidia -> tenta-tensor-parallel = the partition rules (feed-forward and
    head shares, the balanced rank tree and the two-shot slices) the four-card decode step shards its
    weights and adds its partials by; one definition in the tree, shared with the AMD backend's
    tensor group (TF-P02-104).
    conduit tenta-backend-nvidia -> tenta-collectives = reached only through `tenta-tensor-parallel`'s
    declared dependency; nothing of it is called by this backend (TF-P02-104).
    conduit tenta-backend-nvidia -> tenta-executor = as the `tenta-collectives` line (TF-P02-104).
    conduit tenta-backend-nvidia -> tenta-rng = as the `tenta-collectives` line (TF-P02-104).
    conduit tenta-backend-nvidia -> tenta-security = as the `tenta-collectives` line (TF-P02-104).
    conduit tenta-backend-nvidia -> tenta-telemetry = as the `tenta-collectives` line (TF-P02-104).
    conduit tenta-backend-nvidia -> tenta-transport = as the `tenta-collectives` line (TF-P02-104).
    conduit tenta-backend-nvidia -> tenta-numerics = the definitions the graph kernels transcribe (`tenta-erf` v2 in binary32; `tenta-tanh`, `tenta-sin`,
    `tenta-cos`, `tenta-softplus`, `tenta-exp`): their coefficients and bounds are embedded in the PTX, so the kernel and the CPU oracle share one constant
    rather than two copies (ADR-0045 amendments of 2026-11-01, TF-P02-082). It is a dependency-free `no_std` crate of constants and arithmetic and decides nothing.
    conduit tenta-backend-nvidia -> tenta-tts = the Piper voice's tensors and convolution table rebuilt from the sealed
    arena (`PiperWeights::assemble`), the host step between its two runs (log durations to frames, clamped to the voice's
    bound) and the Philox noise every backend draws (TF-P02-082, ABI 35 group 34); the same edge as
    `tenta-backend-apple-gpu`'s. Pure functions over bytes; no step of `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-nvidia -> tenta-pool-runtime = the shared device runtime (ADR-0069) the backend's pools, moves and lanes are; `tenta-serving`
    reaches the crate for one definition, a request's blocks over a pool's lanes (`KvLanes::request_blocks`, ADR-0069
    amendment of 2026-12-05, decision 5), so the host's promise, card gap and staged gap are the figures the device
    promises by and not a second formula. The host calls that arithmetic alone: nothing it reaches there admits,
    tokenizes, samples or executes.
    conduit tenta-backend-nvidia -> tenta-spill = reached only through `tenta-pool-runtime`, whose weight streaming it is; `tenta-serving` reaches it
    on the same road as that line and calls none of it.
    conduit tenta-backend-nvidia -> tenta-voxcpm2 = VoxCPM2's shared served load (`tenta_voxcpm2::served`,
    ADR-0071): the shape, the planes by name, the host's folds and the wire's request every backend's group 51
    reads, one definition instead of a copy a backend, as on the `tenta-backend-apple-gpu` line. `tenta-serving`
    reaches it for the model's front end; the backend calls only the load.
    conduit tenta-backend-nvidia -> tenta-audio = reached only through `tenta-voxcpm2`, whose reference reader it
    is; the backend calls none of it.
    conduit tenta-backend-nvidia -> tenta-tokenizer = reached only through `tenta-voxcpm2`, whose text front end
    it is; the backend calls none of it.
    conduit tenta-backend-nvidia -> tenta-model-formats = reached only through `tenta-voxcpm2` and its
    `tenta-tokenizer`, whose GGUF reader they read the release with; the backend's own code names none of it (the
    sealed image's planes are read from the arena, never from a file). `tenta-serving` reaches the reader for the
    same files. No step of `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-nvidia -> tenta-cpu-simd = reached only through `tenta-voxcpm2`'s `tenta-audio`, whose
    mel spectrogram dispatches its transform by the host's instruction set (`Isa`, `SimdKernel`); the backend calls
    none of it. `tenta-serving` reaches the same crate on its own lines. No step of `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-apple-gpu -> tenta-ngram = reached only through `tenta-execution-artifact` and
    `tenta-model-formats`, which admit a kind-14 table's buffers with the n-gram hash (ADR-0068 amendment
    of 2026-12-08); the backend draws no row through this road. A leaf crate of no dependency.
    conduit tenta-backend-apple-gpu -> tenta-core-types = the workspace's identity vocabulary, on
    the `tenta-backend-amd` line's argument (TF-P02-077).
    conduit tenta-backend-apple-gpu -> tenta-rng = reached only through `tenta-device`, as the
    `tenta-backend-cpu` line says: the one definition of the sampled pick (ABI 45, group 42); this
    backend declares the group absent and draws nothing through this road.
    conduit tenta-backend-apple-gpu -> tenta-device = the plugin ABI this backend implements and
    the capability declarations it reads off its Metal device; reaching it is the backend being a
    backend, as for `tenta-backend-cpu` (TF-P02-077).
    conduit tenta-backend-apple-gpu -> tenta-quant = the `Q4_K`/`Q6_K`/`Q8_0` block layouts and
    the half-precision conversion its Metal kernels' host side reads; one layout in the tree, and
    nothing of it is reached by the device probe (TF-P02-077).
    conduit tenta-backend-apple-gpu -> tenta-execution-artifact = ADR-0016's resident profiles,
    the manifest codec with its ADR-0035 leaf tree and the resident metadata codec, which the
    backend's model artifact load group (ABI group 13) admits, verifies and seals a manifest's
    arena against, on the `tenta-backend-amd` line's argument: a leaf of `tenta-core-types` and
    `sha2`, holding no step of `ARCH-REQUEST-FLOW`; `tenta-serving` produces the manifest and
    reaches the same codec, so neither side reads a copy of the other's (TF-P02-077).
    conduit tenta-backend-apple-gpu -> tenta-cache = the capacity descriptor (`CacheGeometry`,
    `BlockTable`), reached through `tenta-schedule`, whose seat rules and pass geometry the dense
    Metal engine shares with the AMD engine (TF-P02-077, B1/B2); on the `tenta-backend-amd` line's
    argument, and nothing above the descriptor.
    conduit tenta-backend-apple-gpu -> tenta-memory = reached only through `tenta-cache`'s declared
    dependencies under `tenta-schedule` (the capacity line above); the backend names nothing of it.
    conduit tenta-backend-apple-gpu -> tenta-state = as the `tenta-memory` line: a transitive reach
    of `tenta-cache` under `tenta-schedule`, named nowhere in this backend.
    conduit tenta-backend-apple-gpu -> tenta-plan = as the `tenta-memory` line, through
    `tenta-state`; no plan selection or request execution outside the serving entry.
    conduit tenta-backend-apple-gpu -> tenta-ir = as the `tenta-plan` line; no IR construction.
    conduit tenta-backend-apple-gpu -> tenta-tensor = tensor shapes and strides, reached as the
    `tenta-memory` line. Vocabulary.
    conduit tenta-backend-apple-gpu -> tenta-tts = the Piper voice's file reader and config
    (`PiperWeights`, `PiperConfig`) and the WAVE writer, the part of speech synthesis that is the same
    on every backend (TF-P02-082); `tenta-serving` reaches it for the host's phonemizer. Pure
    functions over bytes; no step of `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-apple-gpu -> tenta-model-formats = reached only through `tenta-vision-tower`
    (the Qwen3-VL tower's parts and the order of its patches, ADR-0065, TF-P02-104; the Metal tower is
    built from `TowerParts` and held to its rows), whose mmproj loader reads the GGUF through the
    workspace's one reader; the backend names none of it (the sealed image's planes are read from the
    arena, never from a file). `tenta-serving` reaches the reader for the same files. No step of
    `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-apple-gpu -> tenta-schedule = the seat rules and pass geometry the dense
    Metal engine shares with the AMD engine (TF-P02-077, B1/B2) and the shared graph rules of
    TF-P02-080 decision S6-6; reached by `tenta-serving` on the `tenta-backend-amd` line's
    argument. Pure rules; no step of `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-apple-gpu -> tenta-numerics = the project's cosine and sine the host's
    rotary angle tables are computed with, reached through `tenta-schedule::rotary` as on the
    `tenta-backend-amd` line. Pure functions; no step of `ARCH-REQUEST-FLOW`.
    conduit tenta-backend-apple-gpu -> tenta-placement-host = the shared three-tier decision
    (`StreamingAsk`, `weight_tiers`) and `SPILL_PAGE`, which the Metal backend's group 19 makes a
    load's disk tier with (TF-P02-077 Q9, ADR-0040 amendment of 2026-10-06), and through
    `tenta-spill`. Arithmetic over numbers the host already handed the load, with no dependency of
    its own; nothing in it admits, tokenizes, schedules, samples or executes, and the binary takes
    the host half from `tenta_serving::placement`, as on the `tenta-backend-amd` line.
    conduit tenta-backend-apple-gpu -> tenta-cpu-simd = the shared CPU worker pool (started once,
    sized to the host's cores) that copies a seat or prefix image's body inside groups 30, 43 and
    44's words, on the `tenta-backend-cpu` line's argument: host memcpys over the device's shared
    storage, no step of `ARCH-REQUEST-FLOW`; `tenta-serving` reaches the same crate, so neither
    side keeps a copy of the other's pool.
    conduit tenta-backend-apple-gpu -> tenta-pool-runtime = the shared device runtime (ADR-0069) the backend's pools, moves and lanes are; `tenta-serving`
    reaches the crate for one definition, a request's blocks over a pool's lanes (`KvLanes::request_blocks`, ADR-0069
    amendment of 2026-12-05, decision 5), so the host's promise, card gap and staged gap are the figures the device
    promises by and not a second formula. The host calls that arithmetic alone: nothing it reaches there admits,
    tokenizes, samples or executes.
    conduit tenta-backend-apple-gpu -> tenta-spill = reached only through `tenta-pool-runtime`, whose weight streaming it is; `tenta-serving` reaches it
    on the same road as that line and calls none of it.
    conduit tenta-backend-apple-gpu -> tenta-voxcpm2 = VoxCPM2's shared served load (`tenta_voxcpm2::served`,
    ADR-0071): the shape, the planes by name, the host's folds and the wire's request every backend's group 51
    reads, one definition instead of a copy a backend. `tenta-serving` reaches it for the model's front end; the
    backend calls only the load.
    conduit tenta-backend-apple-gpu -> tenta-audio = reached only through `tenta-voxcpm2`, whose reference reader it
    is; the backend calls none of it.
    conduit tenta-backend-apple-gpu -> tenta-tokenizer = reached only through `tenta-voxcpm2`, whose text front end
    it is; the backend calls none of it.
    conduit tenta-placement -> tenta-placement-host = the same two asks, which the device-side
    half re-exports and decides against; the binary's edge to `tenta-placement` is a development
    one, for its tests' reports (the allow line above), and a development edge ships nothing. The
    edge runs from the device-side half to the host half and cannot run back, because Cargo
    refuses a cycle: that is what keeps the host half — and the core, which reaches it — from
    ever naming a reading, a placer, a decision, a baseline, a plan or a device share.

**`tenta-cache` left the allowlist on 2026-08-26, and the rule is why.** The line above used to
read "the capacity descriptor, and nothing above it", arguing a direct edge from the binary. It held
only while the core did not reach `tenta-cache`. `TF-P02-022`/`TF-P02-034` put chapter 21's ordered
output transforms into the serving core, and `tenta-processors` — the crate that owns them — binds a
processor version into a `CacheKey`, which chapter 20 requires of it. The core therefore reaches
`tenta-cache`, and `E139` fired on the binary's direct edge within the same run: exactly the case
this file warned about in writing, for the second time.

The resolution is the one the lead ruled for `tenta-model-formats` on 2026-08-21 and it is recorded
below: **the edge goes, not the rule.** `tenta-serving` re-exports `CacheGeometry`,
`CapacityRefusal` and `CapacityResult`, `runtime/tools/tenta/src/qwen.rs` names them through the
core, and the binary's manifest no longer declares the crate. What stayed is the *backend's* reach,
which is argued as a conduit above rather than excused: `runtime/backends/amd` sizes its own
dispatch bounds against the descriptor, and that is the device path being the device path.

Two things this did **not** do, said plainly. It did not stop `tenta-cache` being linked into the
binary — it is in the closure through the core, as `tenta-telemetry` is. And it turned the crate's
`runtime` feature on for the binary, which the binary's own edge had switched off with
`default-features = false`: `tenta-processors` needs the cache-key half. That is more code linked,
not a step of the flow moved.

**`tenta-backend-amd -> tenta-model-formats`: resolved 2026-08-22 by removing the reach, not by
arguing it.** The history is worth keeping, because it shows the gate doing its job twice.

The lead ruled on 2026-08-21 that opening a model file is admission — steps 1 to 3 of
`ARCH-REQUEST-FLOW` — and that the binary must reach the format crate only through the core. The
binary's own direct edge went and `TF-P02-024` round 3 recorded the rule as satisfied. **It was not**:
`runtime/backends/amd/Cargo.toml` still declared `tenta-model-formats` under `[dependencies]`, so the
binary reached it through an allowlisted crate. Round 5 made the gate able to see the conduit; it did
not decide it, and it deliberately did **not** add an arguing line here, because arguing a conduit
softens the finding.

What the edge actually carried was checked before anything moved: **only `FrozenModelProfile`, five
references in two files.** The backend parses no format; it knows a few constants about the frozen
model. So `FrozenModelProfile` moved to `tenta-core-types`, a leaf, and the reach is gone rather than
excused — `task-validator` now exits 0 with **no `conduit` line added here and `core-active`
untouched**.

`tenta-model-formats` did not leave `backends/amd/Cargo.toml`; it moved to `[dev-dependencies]`,
because nine examples open real frozen files to compare kernels against the exact CPU reference and
deleting the dependency would have deleted those comparisons. A dev-dependency is not linked when the
crate is used as a dependency, so the binary genuinely does not reach the format crate this way — and
the reachability walk follows `[dependencies]`, which is why the distinction is the real one and not
a loophole.

The constraint that travelled with the type: `FrozenModelProfile` exists **because** `TF-P01-021`
found a rotary-base literal on the serving path silently halving it, and the fix was to give that
number one definition. So the replacing proof was taken first — every profile constant printed as raw
`f32` bits and all four frozen files admitted through `FrozenGguf::open`, `diff` empty before against
after — and the tree's own gate caught the intermediate state, reporting `E137` plus four `E141`s
while both definitions existed, which is itself the proof that the two copies never coexisted in a
committed state.

`tenta-telemetry` is deliberately **not** on this list. `ADR-0004` point 8 removed
`runtime/tools/tenta/src/stats.rs` and the binary now reduces its trials with `tenta-telemetry` —
but the serving core reaches that crate, so a direct edge to it would be exactly the bypass E139
names. The binary reaches it through `tenta-serving`, which re-exports the measurement surface, and
that is the only road.

**`tenta-model-formats` used to be on this list and is not any more, and the reason is the whole
point of the rule.** The line argued that opening the GGUF was "the CLI's own startup, not a step of
the request flow". When `tenta-structured-output -> tenta-tokenizer -> tenta-model-formats` entered
the tree, the format crate became reachable from the core and E139 fired on the binary's direct
edge — exactly the case this file warned about in writing. The lead ruled on 2026-08-21 that the
argument was wrong rather than the rule: **opening a model file is admission, steps 1 to 3 of
`ARCH-REQUEST-FLOW`, and `ADR-0004` gives the measured path one entry.** A binary that opens the
file performs part of the flow beside the entry, and "only to load the model" is not a limit on
that, because the same road carries everything else later. So the edge went, not the rule: the core
gained `tenta-serving::model::AdmittedModel`, the binary asks it to admit the file, and neither
`FrozenGguf` nor `GgufLimits` crosses the boundary. The alternative — making the core stop reaching
the tokenizer — was refused for its own reason: tokenization is **step 5** and has to be inside the
core, so pushing it out would have broken `ADR-0004` from the other side.

`tenta-cache` remains on the list because the core genuinely does not reach it: the entry takes a
backend through the `FlowRuntime` and `FlowBackend` contracts and names no cache implementation, so
the binary's device instrument may hold the capacity descriptor without going round anything.

## What this file does not check

Whether the core is a real flow or a thin wrapper around a backend. `ADR-0004` says so plainly: a
validator can see that an edge goes through `tenta-serving` and cannot see whether anything happens
there. That belongs to `TF-P02-029`, which has to show the twenty-six steps running through the
core, not merely a call landing in it.
