# TentaForge command reference

Run `tenta --help` for a first launch. Use `tenta run --help` to ask a
question, `tenta serve --help` to start the HTTP API or `tenta models --help`
to find a model. Each option below can require a particular model, command
or device. Unsupported combinations fail with a reason.

- [Models](#models)
- [Generation](#generation)
- [HTTP server](#http-server)
- [Vision and audio](#vision-and-audio)
- [Placement and memory](#placement-and-memory)
- [Precision](#precision)
- [Speculative decoding](#speculative-decoding)
- [Prefix cache](#prefix-cache)
- [Measurement](#measurement)
- [Diagnostics](#diagnostics)

## Models

```text
tenta --version
tenta models list [--role <role>] [--json]
tenta models info <id> [--json]
tenta models pull <id>... [--keep-source] [--json]
tenta models verify [<id>...] [--json]
tenta models remove <id>... [--yes]
tenta models path
```

A catalogue ID fetches pinned files on first use. Check the ID with
`models info` first to see the download. Files are verified by length and
SHA-256. A mismatch removes the bad file and stops the operation.
`models path` prints the cache location. `TENTA_MODEL_CACHE` overrides it.
Gated repositories use `HF_TOKEN` or the Hub token file. `HF_ENDPOINT` can
select an HTTPS mirror.

```text
  --model <id|path>     select a catalogue entry or an existing local model
  --model <name>=<path> give a file an explicit name for API requests
  --no-download         require local files, including requested drafters
  --drafter-cache <dir> choose the cache directory for pinned drafters
```

A local model normally uses its filename stem. Resolve duplicate names with
`--model <name>=<path>`. For multiple models, repeat `--model` with `serve`.
Use `<name>=<path>@<device-budget>,<host-budget>` to limit each model's
share. Omit the comma and host budget for a device limit alone, or use
`@,<host-budget>` for a host limit alone.

## Generation

```text
tenta --model <id|path> run --text <question> [--predict <n>]
tenta --model <id|path> run --prompt <tokens|ids|@file> [--predict <n>]

  --text <s>            one user turn, tokenized by the selected model
  --prompt <p>          synthetic length, comma-separated token IDs or @file
  --predict <n>         requested number of output tokens
  --max-output-tokens <n>   cap a request at up to half the served window
  --temperature <t>     use 0 for greedy selection
  --top-p <p>           nucleus mass in (0, 1]
  --seed <n>            generator seed, with --temperature or --top-p
  --sampler <mode>      device or host, which may differ at the same seed
  --response-format <s> text, json, json-schema:<path>, regex:<pattern>,
                        grammar-bnf:<path> or grammar-ebnf:<path>
  --framing <mode>      none-added or as-model-declares
  --chat-template <c>   model template (as-model-declares) or none
  --reasoning <r>       none or two comma-separated markers, e.g. <think>,</think>
```

With a text prompt the engine detects the model's chat template as it
does for HTTP. When overriding framing, template or reasoning, specify
both `--framing` and `--chat-template`. Select `as-model-declares` for
at most one of them to avoid applying framing twice.

## HTTP server

```text
tenta --model <id|path> serve [--bind <host:port>] [--mmproj <file>]

  --bind <host:port>       API listener, default 127.0.0.1:8080
  --credential-file <file> read the bearer token from a private file
  --requests <n>           stop after n requests, or 0 to keep serving
  --positions <n>          request a context window
  --kv-positions <n>       set total KV positions for one served model
  --max-sequences <n>      cap concurrent sequences where supported
  --no-ui                  start the API alone
  --ui-bind <host:port>    UI listener, default 127.0.0.1:8090
  --ui-bin <path>          use a specific tenta-ui executable
```

Send a bearer token with each request to `/v1/chat/completions`. Set
`model` to the name printed at launch and `stream` to `true` for incremental
output. `/v1/serve` accepts the native request format.

By default the server generates and prints a fresh token. Protect logs
containing it. A credential file supplies one line of 32 to 256 letters,
digits or `-._~+/` characters with optional trailing `=` padding. The
server reads it at each launch and never prints that token.

## Vision and audio

```text
tenta --model <name>=<graph.onnx> run --image <photo> [--out <answer.json>]
tenta --model <name>=<graph.onnx> run --tensors <frame> --out <frame>
tenta --model <file> run --audio <input.wav>
tenta --model <voice> run --speech <text> --out <answer.wav>

  --mmproj <file>    for `serve` with one compatible text model, load its
                     matching vision projector to accept image_url parts
  --image <file>     JPEG or PNG input
  --ocr <det>,<rec>  name the OCR detector and recognizer
  --tensors <file>   read a canonical tensor frame
  --out <path>       output file for the chosen task
  --encoder-role <role>   last-token or yes-no
  --voice <name>          Supertonic voice style
  --voice-language <code> language code for a supported voice
  --speech-windows <mode> independent or sequential
  --speech-max-chars <n>  bound the text passed to speech synthesis
  --speech-max-chunks <n> bound the number of speech chunks
```

## Placement and memory

```text
tenta placement [--backend <backend>]
tenta --model <path> serve --devices 0,1 --span tensor

  --backend <backend>   cpu, amd, nvidia or apple-gpu, subject to the build
  --devices <list>      device indices in order, e.g. 0,1
  --span <mode>         tensor, layers or replicas
  --split <s>           auto or starting layers for subsequent cards
  --topology <file>     supply machine and link information
  --member <first>/<ranks>,listen=<addr>|dial=<addr>,secret=<file>
                        join a tensor group spanning multiple processes
  --cpu-simd-level <l>  cap CPU instructions at scalar, avx2, avx512 or neon
  --cpu-participants <n>   CPU threads per request, 1 to 8
  --cpu-load <mode>     system or ignore
  --vram <size|N%>      limit device memory
  --ram <size|N%>       limit host memory, exclusive with --host-budget
  --host-budget <size>  host allowance for a single model
  --weights-on-card <size>   set a device weight allowance
  --kv-in-host <size>   host KV allowance, optionally as <model>=<size>
  --embedding-in-host <on|off>   host embedding table on supported NVIDIA models
  --swap-ram <size>     host space to swap out live requests, 0 to disable
  --nvme <size|N%>      disk tier budget, off by default
  --nvme-dir <dir>      storage location for the disk tier
  --nvme-seal <on|off>  control sealing for supported disk data
  --demote-to-ram-after <duration|off>   idle delay before moving to RAM
  --demote-to-disk-after <duration|off>  idle delay before moving to disk
```

Sizes accept bytes or KiB, MiB and GiB. Unified devices share one pool
between the host and the device. Tensor parallelism shards a model across
cards. A layer split assigns ranges of layers. Replicas each hold the
whole model. For multi-process tensor groups use a trusted network.
Members authenticate frames but the transport does not encrypt them.
Give members the same command and server bind address, varying only
`--member` and `--devices`.

## Precision

Model file encoding, compute precision and KV storage are separate.
Leave choices unset for the model and backend policy. `--precision exact`
requests reference arithmetic. It cannot restore information already
lost when a file was quantized. Individual controls override the preset.
Use only settings supported by the loaded backend and model.

For the original Nano safetensors release on Apple GPU, the default prompt
plan uses FP16 operands and FP32 accumulation. The weights stay in BF16
and MXFP4. Use `--prompt-precision exact` for ordered products while
keeping the model's FP8 cache. The GGUF prompt policy is separate.

```text
  --precision <p>                   auto, exact or fp8
  --prompt-precision <p>            exact, fp16, bf16, fp8, q8 or w8a8
  --decode-precision <p>            exact, fp8, fp8-exchange or q8-copy
  --decode-activation-precision <p> exact, int16, fp8 or q8
  --kv-cache <c>                    f16 or fp8, or per model as <model>=<c>
  --state-precision <p>             exact, f32, fp16 or bf16
  --attention-precision <p>         exact, f16 or f32
  --attention-accumulate <p>        native, f16 or f32
  --delta-precision <p>             exact or bf16x3
  --exchange-precision <p>          native, bf16 or f32
  --activation-storage <p>          half or f32 for graph activations
```

Nano uses an FP8 KV cache even with reference arithmetic. Use either one
global cache setting or separate named settings. The optional `q8-copy`
decode setting creates a lossy copy for supported Gemma models.

## Speculative decoding

```text
  --speculation <on|off>    control speculative decoding and prompt lookup
  --drafter <on|off>        enable a compatible model drafter when available
  --drafter-id <id>         select a catalogue entry, including embedded heads
  --drafter-split <mode>    group or one-card
  --draft-judge <mode>      rejection or equality for sampled requests
  --batched-decode <on|off> batch ready generation steps
```

Use `--drafter off --speculation off` for plain generation. With
speculation on, prompt lookup can still propose tokens without a model
drafter. Loading a drafter does not guarantee its use on every step.

For the original Nano safetensors release on Apple GPU, add
`--drafter on --drafter-id nemochonk-nano-mtp` to use the prediction head in the model
with the default FP16 prompt plan. No download is needed.
Leave the ID unset to run without this head. An ID alone lets automatic
placement skip a drafter to leave room for more users.

To use the separate BF16 draft `tlwu/NemoChonk-Nano-95B-A7B-DFlash2`
on Apple GPU, add `--drafter on --drafter-id tlwu-nemochonk-nano-dflash2`.
Choose the original Nano Preview MXFP4 safetensors directory (FP16 prompts)
or its named, single-file MXFP4 GGUF (Q8_0 vocabulary tables, q8 prompts).
Leave prompt precision at its default. For offline use, populate the
drafter cache first and add `--no-download`. Automatic selection skips
this draft.

For the same GGUF on one Apple GPU, use
`--drafter on --drafter-id tlwu-nemochonk-nano-dflash2-af4g64` to run
the draft with four-bit projections. It uses the same cached BF16 files
and converts those projections in memory at load time. The target model
stays unchanged.

## Prefix cache

```text
  --share-prefixes <scope>   none, tenant or all
  --prefix-reuse <on|off>    reuse eligible prompt prefixes
  --prefix-grid <n>          round reuse down to a grid in tokens
  --prefix-cache <on|off>    share eligible cached prompt blocks
  --prefix-cache-ram <size>  host budget for reusable prefixes
  --prefix-snapshot-ram <size>   budget for recurrent snapshots
  --prefix-cache-disk-persist    keep the disk prefix store between runs
  --prefix-cache-key-file <file> master key file outside that store
  --prefix-cache-remote <addr>   remote prefix cache address
  --prefix-cache-remote-secret-file <file>  shared client authentication secret
  --prefix-cache-remote-key-file <file>     client-side cluster key
  --blend <on|off>       splice a stored span after the prefix, which can change answers
  --blend-recompute <r>  fraction of the spliced span to recompute
```

The default scope `none` keeps reuse within a security context.
Cross-context sharing can reveal a repeated prefix through timing.
Protect key files separately from cache contents.

```text
tenta cache-server --listen <host:port> --dir <path> --size <size> --secret-file <file>
```

The cache server handles sealed entries. Its private authentication file
holds the same 32 bytes or 64 hex digits as the clients' remote secret.
Keep the cluster key on clients only.

## Measurement

```text
tenta --model <path> bench --prompt <tokens> [--predict <n>] [--clients <n>]
tenta --model <path> agreement --corpus <file> [--emit <file>] [--against <file>]
tenta --model <path> quality --prompt <ids> [--prefill <n>] [--positions <n>]
tenta --model <path> gate --prompt <tokens>
tenta --model <path> gate-device --prompt <tokens>
tenta --model <path> batch-device --prompt <ids> [--sequences <n>]

  --repeat <n>         counted repetitions
  --warmup <n>         discarded runs, subject to the gate minimum
  --warmup-schedule <a>:<n>,<b>:<m>   two warm-up stages for bench
  --clients <n>        simultaneous bench requests
  --reference-clean <path>   clean reference binary for gate
  --reference-tuned <path>   tuned reference binary for gate
  --bind <addr> --bearer-file <file>   contact a running server for a graph gate
  --cycle <file>       photograph list for a correctness gate
  --reference <file>   expected answer for gate --image
  --keep-alive         keep a remote gate connection open
```

Use HTTP clients for end-to-end comparisons. `bench` is a local timing
check. `gate` runs the serving protocol. Device and batch probes expose
lower-level work. `quality` scores a known continuation.

## Diagnostics

Enabling instruments changes timing. Separate names with commas in one
`--diagnostics` argument. Each instrument can be named once.

```text
  --diagnostics <name[=n],..>  switch instruments on for this run (diagnostic: their timings are not
                     serving timings; none is on without the flag). One comma-separated list,
                     written once; an unknown name, a name twice or a value on a name that takes
                     none is refused by name. Apple GPU:
                     apple-profile[=<GB/s>]  every dispatch its own command buffer, device time
                       summed by kernel and printed; the value is the device's read peak and
                       ranks the table by the time lost against it
                     apple-segments  a command buffer at every buffer barrier, so each is one
                       segment of the pass as it serves; device time summed by the segment's
                       kernels, printed every 128 batches (not beside apple-profile)
                     apple-graph-profile  a tensor graph's device time by kernel, each kernel's
                       dispatches priced together, and the host's side of a run
                     stage-times  the hybrid engine prints each pass's device time per stage
                       (the CPU's hybrid engine prints its row too, below)
                     step-clock  every command buffer's device span, the device idle before it and
                       the host time, as means of every 128
                     apple-keep-warm  the keep-warm and the residency set say when they start,
                       tick and rest (both run without it)
                     dump-features=<dir>  the hybrid engine writes the target's f32 residuals after
                       the DSpine target layers (1, 16, 31, 46, 61) of every pass, each request
                       pass by pass into <dir>/<n>, for the DSpine oracle (no comma in <dir>; no
                       DFlash drafter attaches beside it: write --drafter off)
                     AMD:
                     round-clock  the host clock of a round's words, doorbells and waits
                     dispatch-timing  each program's time, every timed plan serialized
                     gpu-stamps  a pass priced program by program on the device's own clock
                     gpu-timeline=<n>  with gpu-stamps, every stamp of six harvests from harvest n
                     timing-grid  the stamps and dispatch-timing labelled by program and grid
                     tp-trace  a tensor group's per-pass trace lines (segments, publish, total)
                     tp-segments  every tensor pass times its segments on a host clock both
                       cards share (slower passes, the same answers)
                     tp-census  a tensor pass's census of its exchange dispatches
                     plan-dump  every tensor group's plan printed
                     pass-histogram  passes counted by kind, width and rows, MXFP4 products by
                       program, printed every 200 passes
                     logit-margin  the two largest logits of every step and the gap between them
                     staging-timing  the weight tiers' staging times
                     memory-trace  every AMD allocation: card, kind, bytes, the card's total, call
                       site
                     seat-trace  every sequence's first prompt chunk, draft and verify of the
                       mixed engine: each seat's blocks on the card and in host memory and the
                       drafter's context of it
                     tp-emulate=<ranks>  a one-card load runs as a tensor group of <ranks> rank
                       engines on that card (emulation, bug-finding only, no speed claims)
                     tp-host-links=<a-b[+c-d]>  the named rank pairs exchange through host slots
                     tp-fault=<rank:frame>  beside an emulated group, rank <rank> fails its
                       <frame>-th tensor step (counted from zero)
                     NVIDIA:
                     nvidia-kernel-profile  every launch bracketed by events, device time summed by
                       kernel; a tensor graph's run prints its table (no decode graph, no tensor graph
                       replay and no side lane beside it, so the pool and slots are not production's)
                     nvidia-memory-audit  every card allocation, map, module load and graph by its
                       owner and the context's fall, a table at every seat's release
                     nvidia-launch-trace  every launch a tensor graph's load plans, printed
                     nvidia-graph-profile  one line a tensor graph's run of one request: its
                       dispatches, the host's time staging, preparing, queueing and reading, the
                       stream's wait and the device time of the replayed graph (several requests of
                       one call are not timed; no device time beside nvidia-kernel-profile)
                     nvidia-encoder-timing  each encoder pass's stage times, printed
                     nvidia-snapshot-pool-trace  each snapshot page copied out of the cards or back,
                       printed
                     nvidia-encode-trace  every encode word's inputs, printed
                     nvidia-skip-kernels=<Name+Name>  a tensor graph's run launches none of these
                       kernel kinds (wrong answers: what the rest costs, with the profile)
                     nvidia-whisper-timing  the Whisper engine's wall time a window (encode,
                       steps, logits copies), printed
                     nvidia-tp-fault=<rank:epoch>  rank <rank> of every tensor group runs no exchange
                       from all-reduce epoch <epoch> on (fault injection: the group fences)
                     nvidia-copy-clock  a streamed step's copies every 16 steps: bytes by kind,
                       copies, the copy stream's busy time, the step's span and wall, and a plain
                       host-to-card copy's rate over the host store's pages, printed
                     nvidia-tp-overlap-probe  a tensor group's prompt passes by rows: each layer
                       kind's products and exchanges, and a shadow of the down product and an
                       exchange alone and at once, one line a pass and rank (diagnostic)
                     nvidia-drafter-trace  Gemma 4's DFlash drafter: a prompt capture's largest
                       tap and its values past half precision, and every draft's position,
                       anchor and proposals (diagnostic)
                     CPU:
                     stage-times  the hybrid engine prints each pass's host time per stage (the
                       products by kind, attention, convolution, delta rule, norms, residuals,
                       head) against the pass's wall
                     gemma4-layers=<dir>  (the CPU, the Apple GPU and AMD) Gemma 4's residual stream after
                       each layer's attention sum and output, the rows each pass answers, one file a
                       pass in <dir>
                     gemma4-layers-against=<dir>  with gemma4-layers, each layer's distance from the
                       same pass of another run's <dir> (the CPU oracle's), printed
                     serving:
                     verify-width=<rows>  every drafting request verifies runs of <rows> rows
                       (2 to 16: its anchor and rows - 1 proposals), past the round gate and the
                       adaptive length: the verify width sweep
                     hot-trace  the serving critical path's named spans (verify word, walk, step
                       19's selection, ..), summed and printed every five seconds
                     round-trace  one line for every backend call the serving loop makes, in
                       order: its kind, seats, rows and wall
                     spec-accept  (AMD) the acceptance each judged row offers rejection
                       sampling over the sixteen candidates, the equality walk, and the target's
                       mass off the candidates, printed as running means
                     speculation-gate-trace  the round gate's speculation decisions, printed
                     whisper-timing  Whisper's load, encoder, prompt and decode times, printed
                     this binary's commands:
                     suppress-row-argmax  the declared probe: every step's largest logit is
                       suppressed, so the committed token is the runner-up
                     gate-short  a `gate-device` cell shorter than the profile, or without board
                       sensors, runs as a diagnostic instead of being refused
                     rank-ledger  an NVIDIA tensor group's pool is cut by the per-rank ledger (each
                       rank its own weights, exchange, block and working set; one block id space)
                       and each rank's spare bytes printed
                     gate-trace  the gate's per-pass trace (host counters, clocks, step gaps)
                     gate-trace-steps=<file>  beside gate-trace, every pass's step series
                       appended to <file>
                     quality-rows  `quality` prints every position's scored token beside the two
                       largest logits
                     no-warmup  `serve` sends no warm-up request before its first client
                     no-prefix-leader-hold  a newcomer does not wait for an in-flight leader's
                       prefix publication (measurement only)
                     pass-cost  `serve` prints every prompt call's stated pass cost against what
                       it took, where the backend states a row
                     packed-calls  `serve` prints every packed prompt call: its chunks, rows,
                       seats (slot@position+rows), decoders waiting, budget, and whether it
                       was cut; and every prompt chunk run
                     top5-logits  every step's five largest logits printed
                     graph-repeat=<n>  `run --tensors` serves its frame n times, each wall clock
                       printed; only the last answer is written
                     graph-symbols=<name=value[+name=value]>  `run --tensors` binds the graph's
                       free input symbols (a Supertonic length bucket)
```
