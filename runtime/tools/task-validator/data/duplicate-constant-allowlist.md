# Constant names declared with one value in more than one crate

Every name below is declared, with the **same value**, in more than one crate of `runtime/`. Each
line is

```
INT64 | 98 | tenta-backend-amd, tenta-ir = deliberate (TF-P02-082, AMD tensor-graph profile version 7). The ADR-0045 dtype code of `int64`: `tenta-ir` names it privately for its realization texts, and the AMD executor names it for the embedding lookup's indices and an `int64` input port; `tenta-backend-amd` does not depend on `tenta-ir`, and the code is fixed by ADR-0045, so the two cannot drift without a schema change that both tables are pinned to
NAME | value | crate, crate = reason
```

and every part of it is checked. The name and the value are what `E141` compares. The crate list is
the list the finding itself would print, so the crates a reason names and the crates the tree holds
cannot drift apart in silence: that is `E144`. The reason is what a reviewer reads before agreeing
that one number in two places is right.

A name that is not on this list and is declared twice with one value is an error (`E141`). A line
whose duplicate has left the tree is an error (`E142`), so the list cannot rot into a list nobody
checks. A line that still has its duplicate but no longer describes it — wrong crates, or a value
that moved while the copies stand — is `E144` and is to be **corrected, not deleted**; deleting a
record whose subject is still in the tree removes the record and leaves the copy.

A line that names one crate, or omits the value, or omits the reason, is not an entry at all, and
the duplicate it meant to excuse is reported.

`TF-P02-036` added `E141` and `E142`. Before that card the validator had **no constant check at
all**, although the duplicate critic's brief described `E138` as one; `E138` has always checked the
*type* allowlist for rot and still does. The value and crate pinning, `E144`, and the reading of
`static` came out of the blind panels on that card, which reproduced two ways to make a live
duplicate invisible and one way to buy silence for a value nobody argued for.

## What the check compares

- The name **and** the value. One name over two different values is a different problem — two
  crates that mean two things by one word — and this rule says nothing about it rather than
  pretending the two cases are one. `BLOCK_BYTES` is `34` in one place, `144` in another and `210`
  in a third; that is three kernels each naming their own block, and no finding.
- **Not** the same value under a different name. `144` stands in six places under four names today
  and the gate can see two pairs of them. That is the largest hole this check has, it is a hand
  check for the duplicate critic, and it is written down in `evidence/TF-P02-036/counts.md`.
- Free-standing `const` **and** `static`, in one namespace: a `static NAME: T = v;` in a module body
  is one value written in one place under a name exactly as a `const` is, and converting both copies
  of a duplicate from one keyword to the other used to make the duplicate vanish from the gate and
  make `E142` order the deletion of this line. The 3011 associated constants inside `impl` and
  `trait` blocks are namespaced by the type that owns them, and a constant inside a function body
  cannot be seen from outside it; neither is read.
- Any visibility, `pub` or not. When this check was written on 2026-08-21, `GGUF_MAGIC`,
  `GGUF_VERSION` and `DEFAULT_ALIGNMENT` were private in both `tenta-model-formats` and
  `tenta-tokenizer` — the magic bytes and version of a file format, held twice, with nothing
  exported and so nothing for a `pub`-only rule to see. The `tenta-tokenizer` copies went away the
  same day, under another card; the same three names are duplicated today between
  `tenta-model-formats` and `tenta-reference`, and the last section of this file argues that pair.
- Values are compared as written, with comments removed, whitespace collapsed and the digit
  separators of a plain decimal integer removed, so `16_384` and `16384` are one number, and so is a
  copy with a comment written into the middle of its value.
- The scan reads a Cargo `tests/` or `examples/` target the same way it reads `src/`, and does not
  read a file reached only by a `#[cfg(test)] mod` declaration. That boundary is inherited and
  uneven — `tests/output_transforms.rs` is counted while `src/flow_tests.rs` beside it is not — and
  it is written down in `evidence/TF-P02-036/decisions.md` rather than left to be discovered.
- A `const` inside a `macro_rules!` body is **not** compared: it is a template whose value is fixed
  where the macro is invoked. The tree holds none today.

## Deliberate: a per-crate declaration

Each backend crate answers a question about itself. One shared constant would make thirteen
backends give one answer, which is the opposite of what the constant is for — and the values do
move: `BACKEND_AVAILABLE` is `true` or `false` in each crate depending on that crate's own `cfg`,
which is why one name carries two lines here.

BACKEND_AVAILABLE | true | tenta-backend-amd, tenta-backend-amd-xdna, tenta-backend-amd-xdna-hrx, tenta-backend-amd-xdna-native, tenta-backend-amd-xdna-xrt, tenta-backend-apple-ane, tenta-backend-apple-gpu, tenta-backend-cpu, tenta-backend-intel, tenta-backend-nvidia, tenta-backend-qualcomm, tenta-backend-vulkan, tenta-backend-webgpu = each backend crate declares, under its own `cfg` of feature, target OS and target architecture, whether it is available in this build; this is the arm every crate takes when its own `cfg` holds
BACKEND_AVAILABLE | false | tenta-backend-amd, tenta-backend-amd-xdna, tenta-backend-amd-xdna-hrx, tenta-backend-amd-xdna-native, tenta-backend-amd-xdna-xrt, tenta-backend-apple-ane, tenta-backend-apple-gpu, tenta-backend-cpu, tenta-backend-intel, tenta-backend-nvidia, tenta-backend-qualcomm, tenta-backend-vulkan, tenta-backend-webgpu = the other arm of the same pair, taken when the crate's `cfg` does not hold. A fourteenth backend joins both lines or the gate says so
CAPABILITIES_IMPLEMENTED | false | tenta-backend-amd, tenta-backend-amd-xdna, tenta-backend-amd-xdna-hrx, tenta-backend-amd-xdna-native, tenta-backend-amd-xdna-xrt, tenta-backend-apple-ane, tenta-backend-apple-gpu, tenta-backend-intel, tenta-backend-nvidia, tenta-backend-qualcomm, tenta-backend-vulkan, tenta-backend-webgpu = each backend crate declares whether it publishes a complete backend. All twelve say `false` today; that is a fact about today, not one number in twelve places, and the first crate to publish one flips only its own line

## Deliberate: one byte-identity digest pinned by each copy's own harness

TF-P02-023 decision D3 gives each of three crates its own byte-identical copy of the B1 graph
fixtures, and forbids a test from reading another crate's directory or `evidence/`. Each harness
therefore pins the SHA-256 of the shared manifest itself; the three equal values are the check that
the copies are identical, so one definition would remove the check.

FIXTURE_MANIFEST_SHA256 | "6eac5afb3cd9172423eca97e2548da9b1b87bc55600a9cdd598a3604e0cfe695" | tenta-architectures, tenta-compiler, tenta-graph = each crate's B1 harness verifies its own fixture copy against the same manifest digest (TF-P02-023, D3); a copy that drifts fails in its own crate

## Deliberate: a `static` is an object, not a number

Two `static` items can share their initializer text and still be two different objects: each crate
gets its own instance, and there is no third place either of them could be moved to without giving
one crate a handle on another crate's state. The check compares text, so it sees the constructor
call and not what it constructs. Both lines are recorded rather than special-cased in code, because
"the scanner ignores constructor calls" is a rule nobody could see.

MEASURING | Mutex::new(()) | tenta-collectives, tenta-distributed, tenta-transport = each crate's integration test serialises its own allocation measurements against its own mutex. One shared mutex would mean one crate's tests waiting on another crate's, which is not what any of the three asked for
STAGING_SEQUENCE | AtomicU64::new(0) | tenta-distributed, tenta-state = two counters that both start at zero and count different things: staging identifiers for a distributed handoff, and staging identifiers for a persistent tier's writeback. Sharing the counter would couple two subsystems through a number neither of them reads from the other

## DEBT: one number, two places, with an owner

**Two rows left on 2026-09-24**, and they were paid rather than forgiven: `Q4_BLOCK_BYTES` (`144`)
and `Q6_BLOCK_BYTES` (`210`) stood in `tenta` as well as `tenta-backend-amd`, because the binary's
mixed engine walked the resident weight layout itself. ADR-0034 Stage 3 S8 deleted that engine, so
each number is declared once, in `backends/amd/src/kernels/gemm.rs`, and neither needs a line here.
The two further copies of `144` under other names in `tenta-kernel-forge` are untouched and remain
`TF-P02-030`'s.

Exposed by `TF-P02-036` when the constant check was added. None is fixed here — this card's scope
is the gate — and every one of them belongs to `TF-P02-030`. The tree already has the pattern that
resolves them: `BIELIK_ROPE_FREQUENCY_BASE` in `backends/amd/src/kernels/bielik/mod.rs` used to be
a second independent literal and is now derived from `FrozenModelProfile::BielikQ4Km`, so a change
to the declaration moves the copy with it or fails to compile.

Q8_0_BLOCK_BYTES | 34 | tenta-backend-amd, tenta-quant = DEBT as above, `34`
Q8_STEP_BYTES | 16 + 256 | tenta-backend-amd, tenta-kernel-forge = DEBT one step of the resident `Q8_0` layout — eight scales then the 256 bytes they scale — written `16 + 256` in `tenta-kernel-forge` and again in `tenta-backend-amd` (it was in `tenta` until `TF-P02-055` step five moved the engine). The emitter and the program that runs what it emits must agree on this or the walk reads the wrong bytes
DFLASH_KEY_SPLITS | 8 | tenta-backend-amd, tenta-kernel-forge = the workgroups the DFlash drafter's attention cuts each head's key walk into (TF-P02-095 S18): `tenta-kernel-forge` emits the split index as the workgroup index under this mask and the fold over this many slots, and `tenta-backend-amd` dispatches this many workgroups a head. The pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate rather than folding splits that never ran
DSPINE_KEY_SPLITS | 16 | tenta-backend-amd, tenta-kernel-forge = the workgroups the DSpine drafter's attention cuts each head's key walk into (TF-P02-104 S3): `tenta-kernel-forge` emits the split index as the workgroup index under this mask and the fold over this many slots, and `tenta-backend-amd` dispatches this many workgroups a head. The pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate rather than folding splits that never ran
DSPINE_SEAT_SHIFT | 9 | tenta-backend-amd, tenta-kernel-forge = the workgroups one seat of the DSpine drafter's all-seats attention takes, as a shift (TF-P02-104 S4): `tenta-kernel-forge` cuts the seat out of the workgroup index by it and `tenta-backend-amd` dispatches the seats' grid by it. The pair is compared by `kernel-forge --check` through `host_constants()`
GEMMA4_FULL_WALK_PAIRS | 4 | tenta-backend-amd, tenta-kernel-forge = gfx1201's pairs of waves in Gemma 4's full layers' shared key walk (the backend's `gemma4_walk_rule`, 2026-12-03): `tenta-kernel-forge` emits the walk and the fold for this many pairs and `tenta-backend-amd` dispatches a workgroup of that many pairs' threads; `kernel-forge --check` binds the two (`HostConstant`), so a change to one is refused until the other follows.
GEMMA4_FULL_WALK_GROUPS | 2 | tenta-backend-amd, tenta-kernel-forge = gfx1201's workgroups a Gemma 4 full layer's key walk is spread over (the backend's `gemma4_walk_rule`, 2026-12-04): `tenta-kernel-forge` emits the walk's units and the two workgroups' fold for this many and `tenta-backend-amd` dispatches that many workgroups a tile and head; `kernel-forge --check` binds the two (`HostConstant`), so a change to one is refused until the other follows.
GEMMA4_FULL_RANGE_POSITIONS | 256 | tenta-backend-amd, tenta-kernel-forge = gfx1201's range of that walk, positions from zero (the same rule): `tenta-kernel-forge` emits it into the program as immediates and `tenta-backend-amd` names it in its per-architecture table, the row a golden carries; `kernel-forge --check` binds the two (`HostConstant`).
GEMMA4_SLIDING_WALK_WAVES | 4 | tenta-backend-amd, tenta-kernel-forge = gfx1201's waves in Gemma 4's sliding layers' shared key walk (the backend's `gemma4_walk_rule`, 2026-12-03): `tenta-kernel-forge` emits the walk and the fold for this many waves and `tenta-backend-amd` dispatches a workgroup of that many waves' threads; `kernel-forge --check` binds the two (`HostConstant`), so a change to one is refused until the other follows.
GEMMA4_SLIDING_WALK_GROUPS | 2 | tenta-backend-amd, tenta-kernel-forge = gfx1201's workgroups a Gemma 4 sliding layer's key walk is spread over (the backend's `gemma4_walk_rule`, 2026-12-04): `tenta-kernel-forge` emits the walk's units and the two workgroups' fold for this many and `tenta-backend-amd` dispatches that many workgroups a tile and head; `kernel-forge --check` binds the two (`HostConstant`), so a change to one is refused until the other follows.
GEMMA4_SLIDING_RANGE_POSITIONS | 64 | tenta-backend-amd, tenta-kernel-forge = gfx1201's range of the sliding walk, positions from zero (the same rule): `tenta-kernel-forge` emits it into the program as immediates and `tenta-backend-amd` names it in its per-architecture table, the row a golden carries; `kernel-forge --check` binds the two (`HostConstant`).
SEAT_RECORD_BYTES | 64 | tenta-backend-amd, tenta-kernel-forge = the bytes of one seat's record of the DSpine drafter's all-seats attention (TF-P02-104 S4): `tenta-kernel-forge` steps the argument block to the seat's record by it and `tenta-backend-amd` lays the records at it. The pair is compared by `kernel-forge --check` through `host_constants()`
DFLASH_SPLIT_ARGUMENT | 40 | tenta-backend-amd, tenta-kernel-forge = where the DFlash drafter's split attention reads its scratch region in its argument block (TF-P02-095 S18): `tenta-kernel-forge`'s program loads it there and `tenta-backend-amd` writes it there. The pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate rather than publishing through another argument
DFLASH_POOL_RINGS | 8 | tenta-backend-apple-gpu, tenta-backend-nvidia = each backend's own count of its DFlash drafter's rings (the Apple GPU's `dspine::DFLASH_POOL_RINGS`, NVIDIA's `engine::dflash` constant that replaced the process-wide `DFLASH_RINGS_REQUESTED`, ADR-0069 step 4b ruling 7): eight on both today because both were cut to the seats one draft pass carries, measured on each backend apart (AMD's pool is 16), so a backend that measures another count changes its own row without moving the other's
HEAD_PREPARATION_WIDTH | 256 | tenta-backend-amd, tenta-kernel-forge = the head width dispatch lever D's head preparation (`HeadNormRotaryFp8`, TF-P02-104) is generated for: `tenta-kernel-forge` compiles the program at it and `tenta-backend-amd`'s `prepares_heads_fp8` admits only a shape that has it. The pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate
HEAD_PREPARATION_ROTATED | 64 | tenta-backend-amd, tenta-kernel-forge = the rotated width dispatch lever D's head preparation (`HeadNormRotaryFp8`, TF-P02-104) is generated for: `tenta-kernel-forge` compiles the program at it and `tenta-backend-amd`'s `prepares_heads_fp8` admits only a shape that has it. The pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate
HEAD_PREPARATION_CACHE_ROW | 512 | tenta-backend-amd, tenta-kernel-forge = the cache row dispatch lever D's head preparation (`HeadNormRotaryFp8`, TF-P02-104) is generated for: `tenta-kernel-forge` compiles the program at it and `tenta-backend-amd`'s `prepares_heads_fp8` admits only a shape that has it. The pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate
HEAD_PREPARATION_FOLD_ARGUMENT | 96 | tenta-backend-amd, tenta-kernel-forge = where dispatch lever D's head preparation (`HeadNormRotaryFp8`, TF-P02-104) reads its row fold on a batched step: `tenta-kernel-forge`'s program loads the fold there and `tenta-backend-amd` writes it there. The pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate
SIGMOID_GATE_PEER_ARGUMENT | 80 | tenta-backend-amd, tenta-kernel-forge = where dispatch lever E's gate (`SigmoidGateHalfMx`, TF-P02-104) reads the other card's gather buffer in its argument block: `tenta-kernel-forge`'s program loads it there and `tenta-backend-amd` writes it there. The pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate
SIGMOID_GATE_TILE_ARGUMENT | 88 | tenta-backend-amd, tenta-kernel-forge = where dispatch lever E's gate (`SigmoidGateHalfMx`, TF-P02-104) reads the tile's group bytes and the heads a token holds on a batched step: `tenta-kernel-forge`'s program loads them there and `tenta-backend-amd` writes them there. The pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate
SIGMOID_GATE_ROW_ARGUMENT | 96 | tenta-backend-amd, tenta-kernel-forge = where the gate (`SigmoidGateHalfMx`, TF-P02-104) reads how far a flat row of the gather reaches past this card's heads on a flat batched step: `tenta-kernel-forge`'s program loads it there and `tenta-backend-amd` writes it there. The pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate
TILE | 16 | tenta-backend-amd, tenta-kernel-forge = DEBT `gfx1201`'s matrix instruction covers a 16×16 tile. That hardware fact is written as `TILE = 16` in two of `tenta-kernel-forge`'s flash-attention emitters and again in `tenta-backend-amd`'s transpose-layout probe, which exists to check the layout those emitters assume. The line buys silence for `16` in those two crates and for nothing else: `TILE` at another value, or in another crate, is reported
ROW_ENTRY_BYTES | 128 | tenta-backend-amd, tenta-kernel-forge = the row-table entry of the folded kernels (`TF-P02-066`): `tenta-kernel-forge` emits the shift the prologue scales a row index by, and `tenta-backend-amd` writes one entry per row at the same stride. The pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate rather than reading another row's deltas
IMROPE_POSITION_ROW_BYTES | 16 | tenta-backend-amd, tenta-kernel-forge = the IMROPE position table's row (ADR-0065 slice S4a-2): `tenta-kernel-forge` emits the shift `RotaryImrope` scales a row index by, and `tenta-backend-amd` writes three ids and a pad a row at the same stride. The pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate rather than turning a row at another row's ids
INTERLEAVE | 32 | tenta-backend-amd, tenta-kernel-forge = the rows an interleaved resident group holds (ADR-0016): `tenta-kernel-forge`'s `Q8_0` embedding gather (TF-P02-068 phase C item 3) walks a table by it and `tenta-backend-amd`'s resident address formula (`resident.rs`) and interleaved products cut the same table by it (the packer itself is `tenta-execution-artifact`'s `INTERLEAVE_ROWS`). The pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate rather than gathering another token's row
GGML_NVFP4_BLOCK_BYTES | 36 | tenta-backend-amd, tenta-execution-artifact = GGML's NVFP4 block, written once in the transcoder that re-lays it and once in `examples/qwen38-cpu-reference.rs`, the whole-model CPU reference that decodes the same block by itself. The second copy is the reference's independence (`ADR-0002`, and the section below on its own GGUF reader): a reference that took its block geometry from the code it is the ground truth for would share that code's mistake and report it as agreement
TRIALS | 10 | tenta-request-runtime, tenta-tokenizer = DEBT `ADR-0003` fixes the trial count at ten, and two measurement harnesses — `tenta-request-runtime`'s and `tenta-tokenizer`'s — each write it out in an `examples/` target. A protocol constant in two places is a protocol that can be followed by one harness and not the other
STUDENT_T | 2.262 | tenta-request-runtime, tenta-tokenizer = DEBT as above: `2.262` is the two-sided 95% Student value for nine degrees of freedom, which is `TRIALS - 1`. It is written beside each copy of `TRIALS` rather than derived from it
AUTHORIZATION_HORIZON_SECONDS | 3600 | tenta, tenta-request-runtime, tenta-serving = DEBT one hour, in **three** crates: `runtime/tools/tenta/src/serve.rs:67`, which is the serving binary's own production authorization horizon and not a scaffold of anything, `tenta-serving`'s public fixture, and `tenta-request-runtime`'s `tests/output_transforms.rs`. The bound has to be shorter than the credential's expiry so the clamp in `RequestFlow::open` picks it, and long enough that no test reaches it by accident — a bound whose whole point is its relation to another bound, held three times. `TF-P02-030` owns making it one definition, and the shipped binary is the copy that matters. This line's first version, written 2026-08-21, named two crates and left out the production one; it was false about the tree of the commit that added it, which is why the crate list on every line here is now checked against the tree by `E144` instead of being read and believed

## Deliberate: the reference parses the GGUF container independently

`tenta-reference` gained its own GGUF reader on 2026-08-21, closing finding `C-4` of the correctness
critic: a whole-model CPU reference for Bielik has to read the model file, and if it read it through
`tenta-model-formats` — the loader the serving path uses — a defect in that loader would be
identically present on both sides of the differential, and the comparison would report zero error
and read as a pass. `ADR-0002` exists to prevent exactly that outcome, and its consequences section
says it in one line: "If it ever starts sharing code with the backend, it stops being a reference."

The split is not "duplicate everything". It follows how a defect in each part would show up, which
is the same rule `TF-P02-028` argued for `Q8_0`:

- **The container** — header, value types, array strides, tensor directory, alignment and offsets —
  is parsed twice. A defect there is *loud*: a misread offset yields garbage weights and a logits
  row that is obviously wrong, so a second reader that disagrees is caught immediately rather than
  cancelling out. Measured on 2026-08-21: the second reader resolves both Bielik files to the same
  tensor count, the same shapes and the same weights as the serving path, and the whole-model run it
  feeds reproduces `13`, `283` and `28708` — three records taken through the other reader.
- **The block layout** — `Q4_K_BLOCK_BYTES`, `Q6_K_BLOCK_BYTES`, `K_QUANT_ELEMENTS` and the
  `decode_*_block` functions — is **not** duplicated. `tenta-quant` owns it and both readers call
  into it. A defect there is *silent*: two independent dequantizers that made the same mistake would
  agree with each other, and one that made a different mistake would produce an error the report
  could not attribute. `ADR-0002` §2 requires the reference be compared against the representation
  the kernel actually reads, not against a second guess at it.

Two names follow from that, both of them `tenta-model-formats`' names on purpose. Spelling
them differently would have silenced the gate without removing the copy, which is the hole this
check still has and which the duplicate critic covers by hand.

GGUF_MAGIC | *b"GGUF" | tenta-model-formats, tenta-reference = deliberate. The magic of an external container format, held by two independent readers of it. See the section above for why the second reader exists and where the line between duplicated and shared is drawn
DEFAULT_ALIGNMENT | 32 | tenta-model-formats, tenta-reference = deliberate, as above. The container's documented default alignment, used by both readers only when the file declares no `general.alignment` of its own; both prefer the file's value when it is there, so this is a fallback for older files rather than a policy either reader sets

## Resolved: the one line here that carried a deadline, and the deadline was met

`GOLDEN_GAMMA` stood on this list from 2026-08-24 until 2026-08-26, as `0x9e37_79b9_7f4a_7c15` in
`tenta-processors` and in `tenta-transport`. The line argued the duplicate honestly — the value is
`2^64 / phi` rounded odd, the increment `SplitMix64` publishes, so neither copy could drift towards
the other's use without ceasing to be that algorithm, and making a transport crate depend on a
sampling crate for a constant would have been worse than the duplication. It also wrote its own
ending: *"The right answer is a shared generator crate and it is routed to `TF-P02-030`; until that
exists, this entry records that the two are the same number for the same published reason. If a
third copy appears, that is a signal the shared crate is overdue, not a signal to widen this line."*

**A third copy was asked for on 2026-08-26 and the line held.** `TF-P02-034`'s reference for a
gfx1201 nucleus sampler needs the increment on the device side; `tenta-backend-amd` cannot depend on
`tenta-processors`, so the first draft transcribed it, `E144` reported it, and the round routed the
crate to `TF-P02-030` rather than adding a third crate to this line.

`runtime/crates/rng` is that crate. It is a leaf with no dependencies of its own and no standard
library, so an edge to it puts nothing under anything: `tenta-processors` keeps chapter 21's logical
resource and calls in for the arithmetic, `tenta-transport` keeps its own `xorshift64*` and
re-exports the constant, and a device-side caller reaches the same definition through
`tenta_rng::device`, which decomposes the finalizer into the thirty-two bit operations a gfx1201
lane has and proves the decomposition equal to it.

The line is deleted rather than corrected, and `E142` is what ordered that: its subject is no longer
declared in two crates. This paragraph stands in its place so the concession and its ending are both
still readable — a record removed with nothing written where it was is how a resolved duplicate
becomes indistinguishable from one nobody noticed.

**Five entries removed 2026-08-27 by `TF-P02-031`.** `BIELIK_QUERY_HEADS`, `BIELIK_KV_HEADS`,
`BIELIK_MAX_CONTEXT`, `Q4_K_BLOCK_BYTES` and `Q6_K_BLOCK_BYTES` were duplicated between
`tenta-backend-amd` and another crate because the second Bielik engine declared its own copy of each.
That engine is deleted — `backends/amd/src/kernels/bielik/mod.rs`, 3 991 lines, with its only consumer
— so each constant now has one declaration and the allowlist would be excusing a duplicate that no
longer exists. The check said so itself: five `E142`s naming the surviving declaration. The argument
recorded above for the three `BIELIK_*` — that a reference stops being a reference if it shares code
with the backend it checks — **stands and was not the reason these went**; what went is the backend's
own second copy, not the reference's.

## ADR-0034 Stage 1: the poison byte

**The step framing constants that used to be recorded here — `STEP_PAYLOAD_MAGIC`,
`STEP_PAYLOAD_HEADER_BYTES`, `STEP_PAYLOAD_SEAT_MAGIC`, `STEP_PAYLOAD_SEAT_HEADER_BYTES` — moved
into `tenta_device::plugin::repr` and are gone from this list.** `tenta-backend-amd` and
`tenta-serving` both depend on `tenta-device` directly, so the one declaration lives there and each
crate re-exports it under its historical path; `the_step_header_is_the_one_the_serving_adapter_writes`,
which used to compare the two copies, is gone with them.

EXECUTE_TAIL_SEED | 0xA5 | tenta-backend-amd, tenta-device = ADR-0034 D-8's poison byte, written
past the end of what a conformance execute's inputs produced. `tenta-device`'s is the rule, in
`plugin/fixture.rs`, and it is behind that crate's `fixture` feature — a feature the shipped AMD
library must not carry, because it is the conformance plugins including the deliberately broken
ones. So the backend declares its own copy and `the_execute_tail_is_the_rule_the_fixture_writes`
holds the two together across the `[dev-dependencies]` edge, at every index a row can reach. The
probe in `backends/amd/examples/plugin-model-differential.rs` and its neighbour carry a third
literal on purpose and are not constants: an expectation that read the backend's own arithmetic
would be comparing the backend with itself.

## TF-P02-075: Foundation's string encoding in the two Apple FFI boundaries

Each Apple backend reaches Foundation through its own single `unsafe` module and builds an
`NSString` with `-initWithBytes:length:encoding:`, which takes the encoding as a number. The two
backends do not depend on each other, and a shared Objective-C crate for one enumerator would add
an edge between the GPU and the Neural Engine backends that nothing else needs. If a third Apple
boundary needs it, that is the signal such a crate is due, not a reason to widen this line.

UTF8_ENCODING | 4 | tenta-backend-apple-ane, tenta-backend-apple-gpu = deliberate. Foundation's public `NSUTF8StringEncoding`, an enumerator of an external API fixed by Apple, passed by each backend's own FFI boundary to the same `NSString` initialiser; neither copy can drift without ceasing to name that enumerator

ONE_BUDGET | 1 | tenta-backend-apple-gpu, tenta-backend-cpu = deliberate (ABI 50, ADR-0050 amendment of 2026-11-14 on the `pool-accounting` role). The role's one value, `parameters[0] = 1`, the one-budget accounting: each backend lists it in its capability row and holds a plan to it; the two are separate plugins that depend on neither each other nor a shared backend crate, and the value is fixed by the amendment and refused in any other spelling by the host's own reader (`PrecisionRoleRepr::admit_pool_accounting`), which both sides run, so a copy that moved fails every plan
ONE_OPERAND_TERM | 1 | tenta, tenta-backend-apple-gpu = deliberate (ADR-0050 amendment of 2026-12-01, a speech graph's operands). The word of the `FP16` activation roles' `parameters[0]` for one binary16 term an operand: the host writes it into a speech graph's plan and the Apple GPU's resolver reads it; the plugin does not depend on the host crate, the value is fixed by the amendment (0 the pairs, 1 one term, any other count not a word), and the answered plan echoes it back through the pin, so a copy that moved is answered as not computed and the one-term road is never taken
ONNX_GRAPH_PROFILE_NAME | "onnx-graph" | tenta-device, tenta-execution-artifact = deliberate (TF-P02-080 S3). The profile name check 27 asks a plugin for; the shipped `tenta-device` does not depend on the codec that owns the grammar, so it spells the name itself, and the fixture-feature test `the_onnx_graph_profile_constants_are_the_codecs` pins the two equal

ONNX_GRAPH_PROFILE_VERSION | 1 | tenta-device, tenta-execution-artifact = deliberate (TF-P02-080 S3). The profile version check 27 asks for, on the `ONNX_GRAPH_PROFILE_NAME` line's argument

TREE_CHUNK_BYTES | 1024 * 1024 | tenta-device, tenta-execution-artifact = deliberate (TF-P02-080 S3). ADR-0035's leaf width, which check 27 needs to hash its one conformance weight write without the codec the shipped `tenta-device` does not depend on; the conformance tests pin the chunk hash it yields to the oracle's golden, so the copy cannot drift without failing them

PEAK_COUNTING | PeakCounting | tenta-backend-cpu, tenta-execution-artifact, tenta-tensor-processors = deliberate (TF-P02-080 S3, S4a). The S2 fuzz harness's thread-local counting allocator and the S3 and S4a harnesses' copies of it: a `#[global_allocator]` belongs to one test binary, so each harness declares its own, and no crate ships it

AFFINE_BITS | [2, 3, 4, 5, 6, 8] | tenta-execution-artifact, tenta-reference = deliberate (TF-P02-079, ADR-0016 amendment of 2026-10-07, MLX serving). MLX's affine bit widths, once in the resident codec that lists one profile row per setting and once in the independent CPU reference that dequantizes MLX files by itself (`ADR-0002`): a reference that took the settings it accepts from the codec it checks would agree with that codec's mistake

AFFINE_GROUPS | [32, 64, 128] | tenta-execution-artifact, tenta-reference = deliberate (TF-P02-079, ADR-0016 amendment of 2026-10-07, MLX serving). MLX's affine group sizes, in the same two places for the same reason as `AFFINE_BITS`

O_NOFOLLOW | 0x20000 | tenta-security, tenta-speculative = deliberate (TF-P02-021 review). The Linux x86 open flag, once in the journal and once in the drafter fetch; tenta-speculative takes no dependency on tenta-security for one constant, and the fetch also has a per-platform fallback the journal does not need (O_EXCL alone refuses a symlink)
MXFP4_STEP_BYTES | 136 | tenta-execution-artifact, tenta-kernel-forge = one step of the resident MXFP4 layout (TF-P02-095) — eight E8M0 scales then 128 bytes of codes — written in the transcoder that lays the step out and in the generator of the product that strides it; `tenta-kernel-forge` links no workspace crate, and `kernel-forge --check` binds the emitted stride to the backend's `GEMM_MXFP4_BLOCK_BYTES`, which is asserted equal to the transcoder's
BF16_STEP_BYTES | 512 | tenta-execution-artifact, tenta-kernel-forge = one step of the resident BF16 layout (TF-P02-095), 256 values; the same two sides for the same reason as `MXFP4_STEP_BYTES`, bound the same way through `GEMM_BF16_BLOCK_BYTES`
SELECTOR_TOP_K | 16 | tenta-backend-amd, tenta-backend-apple-gpu = deliberate (TF-P02-096, recorded at the TF-P02-026 S24 merge of origin/main `33f214e8`). The DFlash 2 selector's candidates a row, the compiled width of each backend's own top-k program: the AMD kernel and the Metal shader are separate programs a backend compiles for its own device, and neither backend depends on the other
MAX_SHARED_PREFIXES | 4096 | tenta-backend-amd, tenta-backend-apple-gpu = deliberate (ADR-0052, Metal slice). How many prefix handles one model holds at most in each backend's own handle table; the host's tree bounds its own below this, and neither backend depends on the other
PROJECTOR | "qwen3vl_merger" | tenta-serving, tenta-vision-tower = deliberate (ADR-0065): the `clip.projector_type` an mmproj must declare, read once by the production artifact builder (`vision_artifact`) and once by the CPU oracle `tenta-vision-tower`, which every backend's tower is compared with; the oracle reads the file by itself so that a mistake in the production reading is not shared by the reference that checks it (the independence `GGML_NVFP4_BLOCK_BYTES` records)
MERGE | 2 | tenta-backend-cpu, tenta-vision-tower = deliberate (ADR-0065, ADR-0002). The `qwen3vl_merger` spatial merge, a merged image row being a 2 x 2 group of patches: the CPU backend's tower and the CPU oracle every tower is compared with each spell it, because the backend shares no code with the reference that checks it; the backend also refuses a vision block whose merge is not this one
VISION_MAX_GRID_SIDE | 128 | tenta-backend-amd, tenta-backend-cpu = deliberate (ADR-0065). The widest patch grid side an image window may have (the oracle's bound): each backend's tower admits its own windows before any work, and neither backend depends on the other
ALIGN_FLOATS | 64 | tenta-backend-amd, tenta-backend-nvidia = deliberate (TF-P02-082, Piper VITS). Each backend's voice places its run's tensors in its own scratch on 64-float (256-byte) boundaries; the two engines are separate plugins that depend on neither the other nor a shared backend crate, and the boundary is each card's own choice, not a format the two exchange
NORMALS_PER_THREAD | 1 << 16 | tenta-backend-amd, tenta-backend-nvidia = deliberate (TF-P02-082, Piper VITS). Each backend's voice splits its host draw of `tenta_tts::noise` normals across threads past this many a thread; the draw is keyed by element index, so the split changes no bit and each engine may tune it on its own
SPLINE_BINS | 10 | tenta-backend-nvidia, tenta-kernel-forge = deliberate (TF-P02-082, Piper VITS). The ten bins of the CPU voice's inverse rational-quadratic spline (`tenta-reference::vits::spline_inverse`), transcribed by each card's generator into its own program; the reference shares no code with the engines that are held to it (ADR-0002)
SPLINE_BOUND | 5.0 | tenta-backend-nvidia, tenta-kernel-forge = deliberate (TF-P02-082, Piper VITS). The spline's tail bound of the CPU voice (`tenta-reference::vits::spline_inverse`), transcribed by each card's generator into its own program; the reference shares no code with the engines that are held to it (ADR-0002)
SPLINE_MIN | 1.0e-3 | tenta-backend-nvidia, tenta-kernel-forge = deliberate (TF-P02-082, Piper VITS). The spline's minimum bin width and derivative of the CPU voice (`tenta-reference::vits::spline_inverse`), transcribed by each card's generator into its own program; the reference shares no code with the engines that are held to it (ADR-0002)
VITS_CONV_BIAS | 1 | tenta-backend-amd, tenta-backend-nvidia = deliberate (TF-P02-082, Piper VITS). The bias bit of each backend's own convolution program's flag word (AMD's `vits-conv`, bound to its generator by `kernel-forge --check`; NVIDIA's PTX kernel); the two programs share no argument block and neither backend depends on the other
VITS_CONV_RESIDUAL | 2 | tenta-backend-amd, tenta-backend-nvidia = deliberate (TF-P02-082, Piper VITS). The residual bit of each backend's own convolution program's flag word (AMD's `vits-conv`, bound to its generator by `kernel-forge --check`; NVIDIA's PTX kernel); the two programs share no argument block and neither backend depends on the other
ERF_FAR_BITS | [ 0x3F7F_DF03, 0x3B7E_27E8, 0xBC64_3668, 0x3CFA_AC72, 0xBD38_8367, 0x3D38_C34D, 0xBCE9_0C2B, 0x3BD4_B623, 0x3BF0_D391, 0xBC13_DC7B, 0x3B5A_7FFC, 0x3ACF_644C, 0xBAD4_CBBE, 0x3774_7A27, 0x3964_B69F, ] | tenta-kernel-forge, tenta-numerics = deliberate (TF-P02-082, AMD tensor-graph profile version 6). A constant of the contract-fixed `tenta-erf` v2, `tenta-tanh` or `tenta-softplus` v1 definition in `tenta-numerics`, transcribed into the generator of AMD's `graph_transcend` program because `tenta-kernel-forge` links no workspace crate; the test `kernels::graph_transcend::tests::the_constants_are_the_definitions` (a development dependency on `tenta-numerics`) holds every transcribed constant to the crate's bit for bit, so a copy that moved fails the tool's tests
ERF_FAR_SCALE_BITS | 0x3F2F_57AC | tenta-kernel-forge, tenta-numerics = deliberate (TF-P02-082, AMD tensor-graph profile version 6). A constant of the contract-fixed `tenta-erf` v2, `tenta-tanh` or `tenta-softplus` v1 definition in `tenta-numerics`, transcribed into the generator of AMD's `graph_transcend` program because `tenta-kernel-forge` links no workspace crate; the test `kernels::graph_transcend::tests::the_constants_are_the_definitions` (a development dependency on `tenta-numerics`) holds every transcribed constant to the crate's bit for bit, so a copy that moved fails the tool's tests
ERF_FAR_SHIFT_BITS | 0x3FD7_ABD6 | tenta-kernel-forge, tenta-numerics = deliberate (TF-P02-082, AMD tensor-graph profile version 6). A constant of the contract-fixed `tenta-erf` v2, `tenta-tanh` or `tenta-softplus` v1 definition in `tenta-numerics`, transcribed into the generator of AMD's `graph_transcend` program because `tenta-kernel-forge` links no workspace crate; the test `kernels::graph_transcend::tests::the_constants_are_the_definitions` (a development dependency on `tenta-numerics`) holds every transcribed constant to the crate's bit for bit, so a copy that moved fails the tool's tests
ERF_NEAR_BITS | [ 0x3F77_28F6, 0xBE0F_E8B1, 0x3CA2_A1B4, 0xBB15_C816, 0x3964_1552, 0xB793_1CC9, 0x35A4_326C, 0xB3A1_4F68, 0x318E_34B9, 0xAF60_50A4, ] | tenta-kernel-forge, tenta-numerics = deliberate (TF-P02-082, AMD tensor-graph profile version 6). A constant of the contract-fixed `tenta-erf` v2, `tenta-tanh` or `tenta-softplus` v1 definition in `tenta-numerics`, transcribed into the generator of AMD's `graph_transcend` program because `tenta-kernel-forge` links no workspace crate; the test `kernels::graph_transcend::tests::the_constants_are_the_definitions` (a development dependency on `tenta-numerics`) holds every transcribed constant to the crate's bit for bit, so a copy that moved fails the tool's tests
ERF_SATURATION_BITS | 0x407A_E148 | tenta-kernel-forge, tenta-numerics = deliberate (TF-P02-082, AMD tensor-graph profile version 6). A constant of the contract-fixed `tenta-erf` v2, `tenta-tanh` or `tenta-softplus` v1 definition in `tenta-numerics`, transcribed into the generator of AMD's `graph_transcend` program because `tenta-kernel-forge` links no workspace crate; the test `kernels::graph_transcend::tests::the_constants_are_the_definitions` (a development dependency on `tenta-numerics`) holds every transcribed constant to the crate's bit for bit, so a copy that moved fails the tool's tests
LN1P_SERIES_BOUND | 0.0625 | tenta-kernel-forge, tenta-numerics = deliberate (TF-P02-082, AMD tensor-graph profile version 6). A constant of the contract-fixed `tenta-erf` v2, `tenta-tanh` or `tenta-softplus` v1 definition in `tenta-numerics`, transcribed into the generator of AMD's `graph_transcend` program because `tenta-kernel-forge` links no workspace crate; the test `kernels::graph_transcend::tests::the_constants_are_the_definitions` (a development dependency on `tenta-numerics`) holds every transcribed constant to the crate's bit for bit, so a copy that moved fails the tool's tests
SOFTPLUS_LINEAR | 38.0 | tenta-kernel-forge, tenta-numerics = deliberate (TF-P02-082, AMD tensor-graph profile version 6). A constant of the contract-fixed `tenta-erf` v2, `tenta-tanh` or `tenta-softplus` v1 definition in `tenta-numerics`, transcribed into the generator of AMD's `graph_transcend` program because `tenta-kernel-forge` links no workspace crate; the test `kernels::graph_transcend::tests::the_constants_are_the_definitions` (a development dependency on `tenta-numerics`) holds every transcribed constant to the crate's bit for bit, so a copy that moved fails the tool's tests
SOFTPLUS_TINY | -40.0 | tenta-kernel-forge, tenta-numerics = deliberate (TF-P02-082, AMD tensor-graph profile version 6). A constant of the contract-fixed `tenta-erf` v2, `tenta-tanh` or `tenta-softplus` v1 definition in `tenta-numerics`, transcribed into the generator of AMD's `graph_transcend` program because `tenta-kernel-forge` links no workspace crate; the test `kernels::graph_transcend::tests::the_constants_are_the_definitions` (a development dependency on `tenta-numerics`) holds every transcribed constant to the crate's bit for bit, so a copy that moved fails the tool's tests
TANH_SATURATION | 20.0 | tenta-kernel-forge, tenta-numerics = deliberate (TF-P02-082, AMD tensor-graph profile version 6). A constant of the contract-fixed `tenta-erf` v2, `tenta-tanh` or `tenta-softplus` v1 definition in `tenta-numerics`, transcribed into the generator of AMD's `graph_transcend` program because `tenta-kernel-forge` links no workspace crate; the test `kernels::graph_transcend::tests::the_constants_are_the_definitions` (a development dependency on `tenta-numerics`) holds every transcribed constant to the crate's bit for bit, so a copy that moved fails the tool's tests
TANH_SERIES_BOUND | 0.0625 | tenta-kernel-forge, tenta-numerics = deliberate (TF-P02-082, AMD tensor-graph profile version 6). A constant of the contract-fixed `tenta-erf` v2, `tenta-tanh` or `tenta-softplus` v1 definition in `tenta-numerics`, transcribed into the generator of AMD's `graph_transcend` program because `tenta-kernel-forge` links no workspace crate; the test `kernels::graph_transcend::tests::the_constants_are_the_definitions` (a development dependency on `tenta-numerics`) holds every transcribed constant to the crate's bit for bit, so a copy that moved fails the tool's tests
CHAIN_SOURCE_NONE | u32::MAX | tenta-backend-amd, tenta-backend-nvidia = deliberate (ABI 44 group 41): the source word of a chained greedy row whose token the host gave, read by each backend's own token-copy kernel (AMD `ChainIds`, NVIDIA `chain_ids_u32`); each backend is a separate plugin that depends on neither the other nor a shared backend crate, and the word never crosses the plugin ABI, so the two cannot meet
PICK_RECORDS_OFFSET | 2048 | tenta-backend-amd, tenta-kernel-forge = where the pick records start in a selection page (ADR-0063, ABI 44 group 41): `tenta-kernel-forge`'s `ChainIds` arms the records there and `tenta-backend-amd`'s selection page holds them there. The pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate rather than arming another word
E2M1 | [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] | tenta-backend-apple-gpu, tenta-serving = the eight E2M1 magnitudes of the OCP MX format, a published constant of the encoding: the Apple GPU's FP-weight tests decode with it and the DSpine converter (TF-P02-104 S3) rounds to it; the values are the format's definition, so a copy cannot drift from the other without leaving the format
FP8_CODES_ARGUMENT | 0x18 | tenta-backend-amd, tenta-kernel-forge = where `Fp8QuantizeHalf` reads the E4M3 tile its codes form writes (TF-P02-104 S2-2b): `tenta-kernel-forge`'s program loads it there and `tenta-backend-amd` writes it there. The card test `w4a8_decode_device_tests::the_codes_form_writes_the_codes_and_scale_its_halves_form_multiplies_back` fails if the two part (the tile would stay at its sentinel)
FP8_SCALES_ARGUMENT | 0x20 | tenta-backend-amd, tenta-kernel-forge = where `Fp8QuantizeHalf`'s codes form reads the token scales, one sixteen-byte load beside its tile (TF-P02-104 S2-2b): written by `tenta-backend-amd`, loaded by `tenta-kernel-forge`'s program; the same card test holds the pair
OPERAND_ROUNDED | 1 | tenta-backend-amd, tenta-kernel-forge = the operand forms word of the elementwise additions and the folding row norm (TF-P02-104, one exchange road): `tenta-kernel-forge` emits the programs that decode it and `tenta-backend-amd` writes it into each sum's arguments; the pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate rather than reading an operand in another form
OPERAND_STORED | 2 | tenta-backend-amd, tenta-kernel-forge = the operand forms word of the elementwise additions and the folding row norm (TF-P02-104, one exchange road): `tenta-kernel-forge` emits the programs that decode it and `tenta-backend-amd` writes it into each sum's arguments; the pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate rather than reading an operand in another form
OPERAND_B_SHIFT | 2 | tenta-backend-amd, tenta-kernel-forge = the operand forms word of the elementwise additions and the folding row norm (TF-P02-104, one exchange road): `tenta-kernel-forge` emits the programs that decode it and `tenta-backend-amd` writes it into each sum's arguments; the pair is compared by `kernel-forge --check` through `host_constants()`, so a copy that moved fails the gate rather than reading an operand in another form
RANK_SUM_MAX_RANKS | 16 | tenta-backend-amd, tenta-kernel-forge = the widest group whose rank tree the DSpine split drafter's `DspineRankSum` walks (TF-P02-104, one exchange road): `tenta-kernel-forge` unrolls one tree a group size up to it, and `tenta-backend-amd` refuses a wider split by name; the pair is compared by `kernel-forge --check` through `host_constants()`

## TF-P02-138: the W4A8 SiLU polynomial in the definition and in its independent reference

SILU_POLYNOMIAL | [ 0x3f31_725d, 0x3e75_edb4, 0x3d64_8e33, 0x3c13_bcbc, 0x3af4_ba64, ] | tenta-kernel-forge, tenta-reference, tenta-w4a8 = deliberate (TF-P02-138 F2a and F3a, ADR-0050 amendment of 2026-11-12 §6 and §10): the five coefficients of the `2^f` polynomial the W4A8 SiLU evaluates, written once in the kernel crate's definition, once in `tenta-reference::w4a8`, the scalar definition written from the amendment's text alone, and once in `tenta-kernel-forge`, which writes them into the gfx1201 SiLU program and links nothing but its own sources; the reference may share no code with the kernels it holds to their bits (ADR-0002), so its constants are its own copy of the text's, and the permanent tests (`the_gated_silu_is_the_definition_on_every_level`, the golden fixture, the gfx1201 census of every binary32) would fail if the copies drifted. Both are the bits of `SAMPLED_WEIGHT_POLYNOMIAL` (ABI 45), which `tenta-w4a8` cannot name without a dependency on `tenta-device`
MIX_GAMMA | 0x9E37_79B9_7F4A_7C15 | tenta-reference, tenta-serving = splitmix64's increment in the n-gram table's multiplier derivation of Qwen3.8-Flash-Next (TF-P02-138, note §5.2): `tenta-reference`'s f32 oracle is written independently of every production crate (ADR-0002) and the Flash-Next converter in `tenta-serving` derives the same table to check the export's `I64` buffers against it; both are pinned by tests to the multipliers the checkpoint holds, so a copy that moved fails its own test

## TF-P02-138 F3a: the W4A8 gfx1201 programs' generator and their dispatcher

ROWS_PER_PASS | 16 | tenta-backend-amd, tenta-kernel-forge = the rows one pass of a W4A8 vector product carries (TF-P02-138 F3a): `tenta-kernel-forge` unrolls the pass in the gfx1201 programs and `tenta-backend-amd`'s runner reads the row list in whole passes and cuts the group segment by them; the pair is compared by `kernel-forge --check` through `host_constants()`
SLOT_BYTES | 16 | tenta-backend-amd, tenta-kernel-forge = one expert-table entry of the W4A8 programs (TF-P02-138 F3a): the generator addresses the table by it and the runner writes it; compared by `kernel-forge --check` through `host_constants()`
ELEMENT_THREADS | 256 | tenta-backend-amd, tenta-kernel-forge = the workgroup of the W4A8 quantizer, combine and SiLU programs (TF-P02-138 F3a): the generator's lane arithmetic and the runner's packet; compared by `kernel-forge --check` through `host_constants()`
GATE_UP_WMMA_THREADS | 128 | tenta-backend-amd, tenta-kernel-forge = the matrix-unit gate-and-up workgroup (TF-P02-138 F3a-2): four waves, one a row tile of the a-block; the generator's and the runner's; compared by `kernel-forge --check` through `host_constants()`
DOWN_WMMA_THREADS | 256 | tenta-backend-amd, tenta-kernel-forge = the matrix-unit down workgroup (TF-P02-138 F3a): eight waves, one a row tile; compared by `kernel-forge --check` through `host_constants()`
WMMA_TOKENS | 64 | tenta-backend-amd, tenta-kernel-forge = the tokens one pass of a W4A8 matrix-unit product carries (TF-P02-138 F3a-2): the generator's four token tiles and the runner's pass count; compared by `kernel-forge --check` through `host_constants()`
COMBINE_SLOTS | 15 | tenta-backend-amd, tenta-kernel-forge = the expert outputs one row of the W4A8 combine names (TF-P02-138 F3a): the generator unrolls them and the routes the runner's callers write hold them; compared by `kernel-forge --check` through `host_constants()`
CHUNK_BYTES | 64 | tenta-kernel-forge, tenta-w4a8 = one code chunk of an `mxfp4-unit-r16` tile (TF-P02-138 F3a): `tenta-w4a8`'s layout defines it and `tenta-kernel-forge`, which links nothing but its own sources, writes it into the gfx1201 programs' load offsets; the interpreter tests hold the programs to `tenta-w4a8`'s packed planes, so a copy that moved fails them
INFINITY_BITS | 0x7f80_0000 | tenta-kernel-forge, tenta-w4a8 = the bit pattern of `+inf` the Q8B32 quantizer compares a block maximum's magnitude pattern with (TF-P02-138 F3a, ADR-0050 amendment of 2026-11-12 §4): the CPU kernel's and the gfx1201 programs' generator's (which links nothing but its own sources); IEEE 754's, and the census tests hold both to the definition
SILU_L2E | 0xbfb8_aa3b | tenta-kernel-forge, tenta-reference = `-log2 e` rounded to binary32 (ADR-0050 amendment of 2026-11-12 §6): `tenta-reference`'s copy of the text and the gfx1201 SiLU program's generator's (which links nothing but its own sources); the card's census of every binary32 against `tenta-w4a8` would fail if it moved
CANONICAL_NAN | 0x7fc0_0000 | tenta-kernel-forge, tenta-w4a8 = the canonical quiet NaN every NaN the W4A8 definition outputs carries (ADR-0050 amendment of 2026-11-12 §2): `tenta-w4a8`'s and the gfx1201 programs' generator's (which links nothing but its own sources); the card tests compare every output bit for bit against `tenta-w4a8`, NaNs included, so a copy that moved fails them
WMMA16_TOKENS | 16 | tenta-backend-amd, tenta-kernel-forge = the tokens one pass of the one-tile W4A8 matrix-unit products carries (TF-P02-138 F3a-2): the generator's pass and the runner's pass count and slot alignment; compared by `kernel-forge --check` through `host_constants()`
TILE_PAIRS | 64 | tenta-backend-amd, tenta-kernel-forge = the pairs a tile of the W4A8 matrix-unit operand layout holds (TF-P02-138 F3a-2): the generator addresses the layout by it and the runner sizes and aligns the layout's pairs; compared by `kernel-forge --check` through `host_constants()`
MADV_DONTFORK | 10 | tenta-backend-amd, tenta-device = the Linux x86-64 mmap/madvise ABI number, in each crate's own reviewed unsafe FFI boundary (TF-P02-104 A1, ABI 54): `tenta-device`'s `ffi::TransferRegion` maps the host's transfer regions and `tenta-backend-amd`'s memory and queue modules map device memory; the backend takes no dependency on the device crate's private FFI, and the kernel fixes the number, so the two cannot drift
MAP_ANONYMOUS | 0x20 | tenta-backend-amd, tenta-device = the Linux x86-64 mmap/madvise ABI number, in each crate's own reviewed unsafe FFI boundary (TF-P02-104 A1, ABI 54): `tenta-device`'s `ffi::TransferRegion` maps the host's transfer regions and `tenta-backend-amd`'s memory and queue modules map device memory; the backend takes no dependency on the device crate's private FFI, and the kernel fixes the number, so the two cannot drift
PROT_READ | 1 | tenta-backend-amd, tenta-backend-nvidia, tenta-device = the Linux x86-64 mmap/madvise ABI number, in each crate's own reviewed unsafe FFI boundary (TF-P02-104 A1, ABI 54): `tenta-device`'s `ffi::TransferRegion` maps the host's transfer regions and `tenta-backend-amd`'s memory and queue modules map device memory; the backend takes no dependency on the device crate's private FFI, and the kernel fixes the number, so the two cannot drift; `tenta-backend-nvidia`'s driver maps a one-depth tier's file read-only for the card's reads in place (TF-P02-104, 2026-11-27, `driver::MappedFile`), in its own FFI boundary, aarch64 Linux's number being the same
PROT_WRITE | 2 | tenta-backend-amd, tenta-device = the Linux x86-64 mmap/madvise ABI number, in each crate's own reviewed unsafe FFI boundary (TF-P02-104 A1, ABI 54): `tenta-device`'s `ffi::TransferRegion` maps the host's transfer regions and `tenta-backend-amd`'s memory and queue modules map device memory; the backend takes no dependency on the device crate's private FFI, and the kernel fixes the number, so the two cannot drift
MADV_NOHUGEPAGE | 15 | tenta-backend-amd, tenta-device = the Linux x86-64 mmap/madvise ABI number, in each crate's own reviewed unsafe FFI boundary (TF-P02-104 A1, ABI 54): `tenta-device`'s `ffi::TransferRegion` maps the host's transfer regions and `tenta-backend-amd`'s memory and queue modules map device memory; the backend takes no dependency on the device crate's private FFI, and the kernel fixes the number, so the two cannot drift
MAP_SHARED | 1 | tenta-backend-amd, tenta-backend-nvidia = the Linux mmap ABI number, in each crate's own reviewed unsafe FFI boundary: `tenta-backend-amd`'s memory and queue modules map device memory, `tenta-backend-nvidia`'s driver maps a one-depth tier's file read-only for the card's reads in place (TF-P02-104, 2026-11-27, `driver::MappedFile`); the two backends are separate plugins that depend on neither each other, and the kernel fixes the number, so the two cannot drift
READ_IN_PLACE_BLOCKS | std::sync::atomic::AtomicU64::new(0) | tenta-backend-apple-gpu, tenta-backend-nvidia = two test-only counters that both start at zero, each of its own backend's tier blocks read in place (Metal's `kv_stream`, NVIDIA's `engine::kv_stream`, TF-P02-104, 2026-11-27); the two backends are separate plugins that depend on neither each other nor a shared backend crate, and each counter is read only by its own crate's card tests
ATTENTION_HEAD_WIDTH | 64 | tenta-backend-apple-gpu, tenta-kernel-forge = the one head width the post-norm encoder's attention program is written for (ADR-0043 amendment of 2026-12-01, the AMD levers of 2026-12-02), in each backend's own program: the Apple GPU's Metal attention and `tenta-kernel-forge`'s gfx1201 attention; the generator's copy is compared with the AMD host's `POST_NORM_ATTENTION_HEAD_WIDTH` by `kernel-forge --check` through `host_constants()`, and each engine refuses a block of another width
AMPLE | 1 << 40 | tenta-backend-nvidia, tenta-serving = deliberate (TF-P02-104). An account limit no test load reaches, in each crate's own integration tests of a graph load's account (`tenta-serving`'s served graph tests and the NVIDIA plugin's `tests/graph_storage_word.rs`); it is a test's 'no limit here', not a figure either crate's code holds, so the two cannot drift into a wrong answer
SECURITY | SecurityEnvelope { security_context: 11, tenant: 23, } | tenta-backend-apple-gpu, tenta-backend-nvidia = deliberate (TF-P02-104). The one security envelope of each backend's own in-process hosting test (`tests/apple_gpu_hosting.rs`, `tests/graph_storage_word.rs`); any envelope serves, the two backends' tests share no crate, and neither value is checked against the other
GROUP_ROWS | 32 | tenta-backend-amd, tenta-backend-nvidia = deliberate (TF-P02-104, ADR-0016 amendment of 2026-12-02, Gemma 4 slice 6). Each backend's own interleave of a weight plane's rows: AMD's split groups for its kernels, NVIDIA's head groups of one row a lane of a 32-lane warp. Two device layouts that happen to share the number; neither reads the other's
SEATS | 3 | tenta-backend-apple-gpu, tenta-backend-nvidia = deliberate (TF-P02-104). Unrelated counts that agree by chance: the Apple GPU's seats of one dense spine pass and NVIDIA's three seats of the Gemma 4 step test's batch (`tests/sm86_gemma4_step.rs`)
MODEL | "bench/gemma-4-E2B_q4_0-it.gguf" | tenta-backend-apple-gpu, tenta-backend-nvidia = deliberate (TF-P02-104, ADR-0016 amendment of 2026-12-02, Gemma 4 slices 6 and 7). Each backend's own engine test of Gemma 4 E2B (NVIDIA's `tests/sm86_gemma4_step.rs`, the Apple GPU's `src/gemma4_engine_tests.rs`) holds its engine to the CPU oracle by the coordinator's ruling of 2026-12-03 over the same cases, so that the two backends' tables of agreement read alike; the two tests share no crate a test constant could live in, and neither figure is read by the other: the E2B file under the one test-models directory (`tenta_test_models::path`)
TEXT_PROMPT | [2, 818, 5279, 529, 7001, 563, 236_764, 236_743] | tenta-backend-apple-gpu, tenta-backend-nvidia = deliberate (TF-P02-104, ADR-0016 amendment of 2026-12-02, Gemma 4 slices 6 and 7). Each backend's own engine test of Gemma 4 E2B (NVIDIA's `tests/sm86_gemma4_step.rs`, the Apple GPU's `src/gemma4_engine_tests.rs`) holds its engine to the CPU oracle by the coordinator's ruling of 2026-12-03 over the same cases, so that the two backends' tables of agreement read alike; the two tests share no crate a test constant could live in, and neither figure is read by the other: the ruling's real-text prompt
DRIFT_FACTOR | 2.0 | tenta-backend-apple-gpu, tenta-backend-nvidia = deliberate (TF-P02-104, ADR-0016 amendment of 2026-12-02, Gemma 4 slices 6 and 7). Each backend's own engine test of Gemma 4 E2B (NVIDIA's `tests/sm86_gemma4_step.rs`, the Apple GPU's `src/gemma4_engine_tests.rs`) holds its engine to the CPU oracle by the coordinator's ruling of 2026-12-03 over the same cases, so that the two backends' tables of agreement read alike; the two tests share no crate a test constant could live in, and neither figure is read by the other: the ruling's bound, a row within twice the oracle's own drift
LONG_PROMPT | 544 | tenta-backend-apple-gpu, tenta-backend-nvidia = deliberate (TF-P02-104, ADR-0016 amendment of 2026-12-02, Gemma 4 slices 6 and 7). Each backend's own engine test of Gemma 4 E2B (NVIDIA's `tests/sm86_gemma4_step.rs`, the Apple GPU's `src/gemma4_engine_tests.rs`) holds its engine to the CPU oracle by the coordinator's ruling of 2026-12-03 over the same cases, so that the two backends' tables of agreement read alike; the two tests share no crate a test constant could live in, and neither figure is read by the other: the longest prompt of the oracle and batch cases, past the sliding window of 512
CUT_PROMPTS | [2_560, 8_450] | tenta-backend-apple-gpu, tenta-backend-nvidia = deliberate (TF-P02-104, ADR-0016 amendment of 2026-12-02, Gemma 4 slices 6 and 7). Each backend's own engine test of Gemma 4 E2B (NVIDIA's `tests/sm86_gemma4_step.rs`, the Apple GPU's `src/gemma4_engine_tests.rs`) holds its engine to the CPU oracle by the coordinator's ruling of 2026-12-03 over the same cases, so that the two backends' tables of agreement read alike; the two tests share no crate a test constant could live in, and neither figure is read by the other: the cut cases' prompts, the second past 8,192 positions
