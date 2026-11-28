# TentaForge UI

A standalone web UI for the TentaForge engine: chats with streaming answers and their own live figures,
a dashboard, a model library with loading, a request inspector, settings and a command palette.
It is a separate cargo workspace (`ui/Cargo.toml`, crate `tenta-ui`) and is not a member of
`runtime/`. The process talks to the engine over HTTP only and links none of its crates.

## Build and run

```sh
cd runtime
cargo build --release -p tenta     # also builds ui/ and embeds it in the binary
tenta --model <file.gguf> serve    # engine on :8080, UI at http://127.0.0.1:8090/
```

`serve` flags: `--no-ui`, `--ui-bind <addr>`, `--ui-bin <path>`. Build switches:
`TENTA_NO_UI=1` (no UI), `TENTA_UI_SRC=<dir>` (another UI checkout), `TENTA_UI_EMBED=<file>`
(embed a prebuilt binary). The UI can also be built alone: `cd ui && cargo build --release`.

## Data

Conversations, messages, the request log and settings are stored in SQLite (bundled, with
full-text search) at `~/.tentaforge/ui.db`. The engine credential reaches the UI only through the
`TENTA_ENGINE_KEY` environment variable.

A loaded model's figures (weights on the GPU, in host memory and on disk, the KV pool, the drafter,
the devices and span) are read from the engine's `GET /v1/stats` alone, the same way whether the UI
started the engine or attached to one; the engine's output is read only for readiness, the
credential, refusals and the log.

## Figures: a chat's own, and every chat on the dashboard

The header of a chat shows the figures of that conversation alone: its turn's generation rate (live
while it streams, else the last turn's), prompt rate, time to first token, output, the context it
holds of the served window, and its turns with their average rate. A conversation open in several
tabs shows the same numbers in each, whichever tab sent the turn, because the UI keeps each turn in
flight with its conversation (`chats` of the metrics stream) and stores the measured numbers with
every answer (`GET /ui/api/conversations/<id>/stats`). While a turn runs, its tokens and context are
the engine's own counts for its request in `/v1/stats` where the engine lists it.

The dashboard's throughput chart shows the last minute: generation t/s (every chat summed) and,
in a strip of its own on the same time axis, the GPU's load from the operating system. Two units
get two panels, never two y-scales on one plot. Hovering, a tap or the arrow keys put a crosshair
on the nearest sample and read out both series there. The chart is drawn at its card's size.

Only the dashboard sums them: generation across all chats, and the KV pool read from `/v1/stats`
(blocks used and total, the pool's bytes from the placement's `cache=`, the prefix cache's hits and
reused tokens). Its squares are the pool's blocks grouped by holder (each running request in its
own colour, then blocks held by no running request, then free ones) and one square per seat; a
square's tooltip names the request and its chat, and clicking it opens that chat. A figure the
engine has not reported yet reads "—" or "Loading figures", never zero.

What the engine does not report is said, not dashed. For an attached engine on this machine, the
dashboard finds its process through the port it listens on (Linux), so it can show the PID, CPU and
resident memory; the uptime comes from the engine's own `/v1/stats`. The Devices card lists the
graphics cards the operating system shows (amdgpu sysfs, named from the system's `pci.ids`; never
opened), then each backend's probe. Beside an attached engine the UI runs no probe, because a probe
would be a second process on cards the engine holds, and the card says so. Backends are listed per
platform: the Apple GPU on macOS only. The memory card splits the placement ledger's on-card total
into weights, KV cache and working set, with the drafter shown beside it as a model of its own.

Every size is in decimal units (GB = 10⁹ bytes, MB = 10⁶), as the engine's start lines and the vendors'
tools print them; a card of 34,208,743,424 bytes reads 34.2 GB.

## Layout

- `tenta-ui/src` - HTTP server, SQLite store, engine client, model library, GPU and power sampling.
- `tenta-ui/web` - the front end (plain ES modules, no build step), shared styles and the embedded fonts.
- `tenta-ui/tests` - end-to-end streaming tests against a fake engine.

The design mockups and the plan are kept in the separate `TentaForge_UI` directory, outside this
repository.

## Tools in the chat

The lightning-bolt button beside the composer offers the model two tools it can call: `current_time` and
`calculate` (arithmetic with `+ - * / % ^` and parentheses). The UI runs them itself and sends each result
back to the model, up to four rounds per answer. The calls and their results appear in the answer as
`json` blocks. The engine must be serving a model whose chat template supports tools; otherwise it
refuses the request and the chat shows its reason.
