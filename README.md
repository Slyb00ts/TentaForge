# TentaForge

TentaForge is an inference engine written in Rust, with its own kernels on every backend. It serves
language models, speculative drafters, embedding and reranking models, speech-to-text, text-to-speech
and vision models over one OpenAI-style HTTP API.

No vendor inference runtime runs the models. There is no ROCm, no cuBLAS or cuDNN, no llama.cpp and no
ONNX Runtime:

- **AMD**: a code generator for RDNA4 (`gfx1200`, `gfx1201`) talks directly to the Linux kernel driver (KFD).
- **NVIDIA**: generated PTX through the CUDA driver. Only the display driver is needed, no CUDA Toolkit.
- **Apple**: native Metal kernels.
- **CPU**: hand-written AVX2, AVX-512, VNNI and NEON kernels, picked at run time.

## Hardware

| Backend | Tested on | OS | Multi-GPU |
| --- | --- | --- | --- |
| AMD | Radeon AI PRO R9700 (every RDNA4 card is accepted: RX 9070 and RX 9060 families, not tested yet) | Linux | tensor parallel, pipeline split, replicas |
| NVIDIA | RTX 3090 (`sm_86`), RTX 4090 (`sm_89`), DGX Spark GB10 (`sm_121a`) | Linux, Windows | tensor parallel (measured on up to 4 GPUs) |
| Apple GPU | M4, M5 Max (M1 or newer supported) | macOS | — |
| CPU | x86-64 (AVX2 / AVX-512 / VNNI), aarch64 (NEON) | Linux, Windows | — |

## Models

| Model | Task | AMD | NVIDIA | Apple | CPU |
| --- | --- | :---: | :---: | :---: | :---: |
| Qwen 3.8 27B (MXFP4, NVFP4, Q4_K_M) | chat | ✅ | ✅ | ✅ | 🟡 |
| Qwen 3.5 0.8B / 4B | chat | ✅ | ✅ | ✅ | 🟡 |
| Bielik 7B / 11B | chat | ✅ | ✅ | ✅ | ✅ |
| Gemma 4 31B, 12B, E4B, E2B (details below) | chat | ✅ | ✅ | ✅ | 🟡 |
| Qwen4-35B-A3B (mixture of experts, sparse attention) | chat | ✅ | ✅ (DGX Spark) | ✅ | — |
| OLMoE-1B-7B (mixture of experts) | chat | ✅ | — | — | — |
| Qwen3-VL vision tower | image input | ✅ | ✅ | 🟡 | 🟡 |
| DSpine, DFlash, DFlash 2, MTP drafters | speculative decoding | ✅ | ✅ | ✅ | — |
| Nemotron Embed, EmbeddingGemma 2, Jina v5 | embeddings | ✅ | ✅ | ✅ | ✅ |
| Nemotron Rerank, Qwen3-Reranker, jina-reranker-v3 | reranking | ✅ | 🟡 | ✅ | ✅ |
| Polish reranker (`sdadas/polish-reranker-roberta-v3`, F32) | reranking | ✅ | ✅ | ✅ | ✅ |
| Whisper (tiny to large-v3-turbo) | speech to text; a long recording is cut at quiet frames into independent windows decoded side by side (`--speech-windows`) | ✅ | ✅ | ✅ | ✅ |
| Piper | text to speech | ✅ | ✅ | ✅ | ✅ |
| Supertonic-3 | text to speech, selectable voices | 🟡 | 🟡 | 🟡 | 🟡 |
| YuNet, SCRFD, YOLO face / pose, YOLOX, HSEmotion, PaddleOCR (ONNX) | face, person and pose detection, emotion classification, OCR | 🟡 | 🟡 | 🟡 | ✅ |
| MoveNet Lightning (ONNX, the export as downloaded) | single-person pose, 17 keypoints | 🟡 | 🟡 | 🟡 | ✅ |
| MediaPipe palm detector and hand landmarks (ONNX, the OpenCV zoo exports) | palms with seven keypoints; a hand's 21 keypoints | 🟡 | — | — | ✅ |

✅ supported · 🟡 runs, not fully qualified yet · — not supported

### Gemma 4 and Qwen4 by device

| Model | AMD R9700 | RTX 3090 (`sm_86`) | RTX 4090 (`sm_89`) | DGX Spark (`sm_121a`) | Apple GPU | CPU |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemma 4 31B, QAT `Q4_0` GGUF | ✅ D | ✅ (one card), ✅ D (two cards) | — | ✅ D | ✅ D | 🟡 |
| Gemma 4 31B, MXFP4 (`amd/gemma-4-31B-it-MXFP4`) | ✅ D | — (no FP4 unit) | — (no FP4 unit) | ✅ | — | — |
| Gemma 4 31B, MLX 4-bit and 8-bit | ✅ (4-bit on one card, 8-bit on two) | — | — | ✅ | ✅ D | — |
| Gemma 4 12B, QAT `Q4_0` GGUF | ✅ | ✅ | ✅ | ✅ | ✅ | 🟡 |
| Gemma 4 12B, `BF16` as released (`google/gemma-4-12b-it`) | 🟡 | — | — | — | — | — |
| Gemma 4 E4B, QAT `Q4_0` GGUF | ✅ | 🟡 | ✅ | 🟡 | ✅ | 🟡 |
| Gemma 4 E2B, QAT `Q4_0` GGUF | ✅ | ✅ | ✅ | 🟡 | ✅ | 🟡 |
| Qwen4-35B-A3B, `Q4_K_M` GGUF (MLX 4-bit on the Apple GPU) | ✅ D | — | — | ✅ D | ✅ D | — |

✅ D served with its speculative drafter, on by default (DFlash for Gemma 4 31B, DFlash 2 for Qwen4) · ✅ served ·
🟡 runs, held to the reference output, not compared with another engine yet · — not yet. On the CPU, Gemma 4 is the
reference the GPUs are checked against, not a tuned road.

How each compares, measured over HTTP on the identical files with speculation off. A ratio above 1 means TentaForge
is faster. Prompt ratios are times to the first token; decode ratios are tokens a second, the total over all clients
where several decode at once.

- **Gemma 4 31B `Q4_0`.** One R9700 against llama.cpp (Vulkan): prompt 2.1× at 2K, 1.8× at 32K and 1.9× at 128K; decode
  1.03× at 2K, 1.09× at 32K and 1.24× at 128K; eight clients about 2×. DGX Spark against llama.cpp (CUDA): prompt 1.2×
  at 2K to 1.6× at 120K; decode level to 1.05×. Apple GPU (M5 Max) against llama.cpp (Metal): prompt 1.14× to 1.26×
  (2K to 32K); one client's decode 4.5 % behind, eight clients ahead.
- **Gemma 4 31B MXFP4.** No other engine measured. On the DGX Spark it runs on the FP4 tensor cores: its prompt is
  1.8× to 1.9× the `Q4_0` file's on the same machine, its decode level with it.
- **Gemma 4 31B MLX.** DGX Spark against `mlx_lm` on MLX CUDA: prompt 1.26× to 1.47×, one client's decode 1.04× to
  1.09×, eight clients 6× to 8×. Apple GPU against `mlx_lm`: prompt 12 % to 21 % behind; one client's decode level
  (−2 % at 4-bit, +4 % at 8-bit); eight clients 4× to 5×.
  No other engine serves MLX releases on AMD: one R9700 serves the 4-bit release at 0.40× to 0.44× the `Q4_0`
  file's prompt rate and 0.78× to 0.84× its one-client decode, and two R9700 cards serve the 8-bit release with prompts
  of 1,493 t/s at 2K and 1,006 t/s at 128K.
- **Gemma 4 12B.** One R9700 against llama.cpp: prompt 1.56× at 2K to 1.98× at 120K; one client's decode 1.15× to
  1.19× (2K to 128K), eight clients 1.8×. RTX 4090: prompt 1.07× to 1.63× up to 8K; one client's decode 3 % behind, 8 and 32 clients 1.4× to
  2.2×. DGX Spark: prompt 1.19× to 1.30×; one client's decode 7 % behind, 8 and 32 clients level. Apple GPU: prompt
  1.05× to 1.17×.
- **Gemma 4 E4B.** One R9700 against llama.cpp: prompt 1.3× to 2.3× (2K to 128K); one client's decode 1.04× at 2K and
  1.08× at 128K, 1 to 4 % behind at 8K and 32K; eight 2K clients 1.4×. RTX 4090: prompt 1.06× to 1.79×; decode 1.09× for one client, 1.9× to
  2.9× for 8 and 32. Apple GPU: prompt 1.12× to 1.20×; decode 1.03× for one client, 1.1× to 2.5× for 8 and 32.
- **Gemma 4 E2B.** One R9700 against llama.cpp: prompt 1.23× to 2.8× (2K to 128K); one client's decode level at 2K and
  1.02× at 128K, 3 to 4 % behind from 8K to 64K; eight 2K clients 2.1×. RTX 3090: prompt 1.14× to 2.38× (2K to the whole 131K window). RTX
  4090: prompt 1.03× to 2.21×; decode 1.23× for one client, 2.4× to 6× for 8 and 32. Apple GPU: prompt 1.24× to 1.35×.
- **Qwen4-35B-A3B.** One R9700 against llama.cpp (Vulkan): prompt 1.4× to 1.9× (2K to 128K); one client's decode level
  from 32K, 2 to 3 % behind at 2K and 8K; eight 2K clients 1.1× in aggregate, the first answering in 0.40 s against
  2.03 s. Its drafter decodes code 1.6× and arithmetic 2.6×
  faster than without it. DGX Spark against llama.cpp (CUDA): prompt 1.09× to 1.19× (2K, 8K) and 1.03× at 120K; one
  client's decode 1.04×, 8 and 32 clients 1.24× to 1.39×. Apple GPU: the drafter decodes code 1.9× and arithmetic 3.1×
  faster than without it; a 128K prompt is behind oMLX's (45.5 s against 26.3 s).

**Formats.** GGUF (every block, K-quant, IQ, MXFP4 and NVFP4 type), safetensors (sharded too), MLX
(affine 2–8 bit) and ONNX (IR 1–14). A published release keeps its own encoding: MXFP4, NVFP4, FP8 and
BF16 weights are computed as released, never re-quantized to GGUF types. Where a device has no native
instruction for a format, it computes the closest exact equivalent. When a backend cannot compute a
model's format, the model is refused by name rather than run another way.

## What makes it different

- **One answer per request, whatever the load.** A request's output does not depend on how many
  other requests share its batch, on the entry point (HTTP or CLI) or on the GPU count it runs on.
  A greedy (T=0) answer is byte-identical alone and among 128 concurrent requests. Permanent tests
  hold this on every backend. vLLM and llama.cpp do not promise it.
- **The engine fits the model to the machine.** There are no slot counts to tune. `--vram` caps
  the GPU and `--ram` caps the host, both 90 % of what is free by default. Weights, working buffers
  and the drafter are placed first, and everything else is one shared key/value pool.
  - When the pool runs short, the oldest idle data moves from the GPU to RAM, and from RAM to NVMe.
  - A live request whose context exceeds the GPU reads part of it from host memory.
  - With `--nvme`, a request whose context exceeds the GPU and the RAM together reads the rest from
    disk instead of being refused (today one copy of a model on one GPU, a Radeon R9700, an RTX
    3090, a DGX Spark or an Apple GPU, or on the CPU; replicas and models spread over several GPUs
    do not reach disk, and on NVIDIA neither do models without a recurrent state, such as Bielik).
    On a Radeon R9700 a 192K-token prompt with half of its cache on NVMe starts answering 4 %
    later than with everything in memory, with the same text.
  - Qwen 3.8 27B with its DFlash 2 drafter fits a 24 GB RTX 3090, where vLLM 0.32 runs out of memory
    with the same drafter.
- **Long sessions come back from disk.** An idle conversation's cache is kept in RAM, then on NVMe
  (AES-256-GCM sealed, optionally persistent across restarts). A returning 226K-token session
  starts answering in 7.2 s instead of re-reading its prompt for 119 s.
- **Several models share one GPU in one process.** They draw from one memory budget, and each model
  can be given its own cap (`--model name=file@6GiB`).
- **Speculative decoding is on by default.** A pinned drafter (DSpine, DFlash 2 or MTP) is fetched
  for a known model, with n-gram lookup on top. At T>0 the drafts are judged by rejection sampling
  on the GPU. On a tensor-parallel group the drafter is split across the GPUs too.
- **Task-level API.** Clients send text, a WAV file or a JPEG/PNG, and receive text, embeddings,
  scores, transcripts, audio or detections. Decoding and pre- and post-processing happen inside the
  engine.
- **A prefix cache shared across requests.** A radix tree of key/value blocks, with snapshots of the
  recurrent state for hybrid models such as Qwen 3.5/3.8. A prompt that shares its beginning with
  one still being written waits for it instead of computing it twice.

## Results: AMD against vLLM

These figures come from two Radeon AI PRO R9700 cards as one tensor-parallel pair, serving Qwen 3.8
27B MXFP4. The opponent is vllm-radiance, a vLLM 0.30 build for RDNA4.

Both engines ran with the same setup:
- an FP8 key/value cache, with the prefix cache off;
- the same prompts and the same HTTP client;
- three interleaved rounds, one engine on the GPUs at a time.

Ratios above 1 mean TentaForge is faster.

| Cell | TentaForge | vLLM | Ratio |
| --- | ---: | ---: | ---: |
| Prefill, 2K prompt, tok/s | 5,736 | 4,560 | **1.26** |
| Prefill, 32K prompt, tok/s | 5,347 | 4,170 | **1.28** |
| Prefill, 64K prompt, tok/s | 4,880 | 3,725 | **1.31** |
| Prefill, 128K prompt, tok/s | 4,173 | 3,064 | **1.36** |
| Time to first token, 512-token prompt | 0.105 s | 0.131 s | **1.25** |
| Decode, 1 client, no speculation, tok/s | 54.0 | 52.8 | **1.02** |
| Decode, 8 clients, no speculation, tok/s a client | 45.3 | 44.9 | **1.01** |
| Decode, 1 client, T=0, best drafter, tok/s | 298.5 | 143.3 | **2.08** |
| Decode, 1 client, T=1, best drafter, tok/s | 410.3 | 193.6 | **2.12** |
| Decode, 8 clients, T=0, best drafter, tok/s a client | 128.2 | 112.7 | **1.14** |
| Decode, 64K context, best drafter, tok/s | 128.0 | 114.5 | **1.12** |
| Decode, 128K context, best drafter, tok/s | 111.2 | 107.2 | **1.04** |

Notes on the table:
- "Best drafter" means DSpine for TentaForge and the faster of DFlash 2 with 5 or 7 tokens for vLLM.
- Across all 35 short and long cells, TentaForge won 33, tied 1 and lost 1. The lost cell is DSpine
  at 8 clients and T=1, at −20 % a client; TentaForge's own DFlash 2 wins that cell by 12 %.

## Install

Linux and macOS, for the user who runs it (no root, nothing outside `~/.local`):

```sh
curl -fsSL https://raw.githubusercontent.com/Slyb00ts/TentaForge/main/scripts/install/install.sh | sh
```

Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/Slyb00ts/TentaForge/main/scripts/install/install.ps1 | iex
```

The installer takes the newest release, checks its SHA-256 and puts `tenta` on the user's `PATH`.
`--version <tag>` installs a named release, `--archive <file>` a downloaded one, and
`scripts/install/uninstall.sh` removes it. `tenta --version` prints the installed release.

```sh
tenta models list                 # the catalogue of models the engine can fetch
tenta models pull <id>            # download one into the engine's cache
tenta --model <id> serve          # serve it (a catalogue id or a file path)
```

A model that is not on the machine yet is downloaded before it is served, each file checked against
its pinned SHA-256. A file the machine's Hugging Face cache already holds is used from there instead
of downloaded. On Linux and macOS, where the environment names a Hugging Face cache (`HF_HUB_CACHE`,
or `HF_HOME`), a downloaded file is also left in it in the hub's own layout, at no cost in disk
space, for the tools and engines that read that cache.

## Build

Rust 1.98 or newer.

```sh
cd runtime
cargo build --release -p tenta
```

This builds the backends of the machine it runs on: AMD and NVIDIA on Linux, NVIDIA on Windows, the
Apple GPU on macOS, and the CPU everywhere. The binary is `runtime/target/release/tenta`, and the web
UI is built into it.

## Usage

Run `tenta --help` to try a model. Use `tenta run --help` for a single answer and
`tenta serve --help` for a local API. The [command reference](runtime/tools/tenta/REFERENCE.md)
covers model management, precision, memory limits and diagnostics.

Without `--backend`, TentaForge looks for the Apple GPU on a Mac, then an RDNA4 card or an NVIDIA card.

```sh
# Chat on the machine's GPU (a catalogue id is fetched on first use, a file path is served as it is)
tenta --model qwen3.8-27b-mxfp4 serve

# One model over two GPUs, tensor parallel
tenta --model qwen38-27b-mxfp4.gguf serve --devices 0,1 --span tensor

# Qwen4-35B-A3B over four NVIDIA GPUs by layers, its prompt pipelined across the cards
tenta --backend nvidia --model Qwen4-35B-A3B-Q4_K_M.gguf serve --devices 0,1,2,3

# A named backend: NVIDIA, the Apple GPU or the CPU
tenta --backend nvidia    --model qwen38-27b-Q4_K_M.gguf serve
tenta --backend apple-gpu --model qwen38-27b-Q4_K_M.gguf serve
tenta --backend cpu       --model embeddinggemma-2-Q8_0.gguf serve

# Two models on one GPU, each with its own memory cap
tenta --model big=qwen38-27b-mxfp4.gguf@20GiB --model small=qwen35-0.8b.gguf@2GiB serve

# Memory ceilings and an NVMe tier (idle sessions, and a request larger than GPU + RAM)
tenta --model qwen38-27b-mxfp4.gguf serve --vram 80% --ram 32GiB --nvme 64GiB --nvme-dir /mnt/nvme/tenta

# A faster, lossy decode on a DGX Spark: Gemma 4's 16-bit matrices read from an 8-bit copy made at load
# (an operator's choice, never a default; `--decode-precision exact` keeps the release's own)
tenta --backend nvidia --model gemma-4-31B-it-NVFP4/ serve --decode-precision q8-copy

# Speculation is on by default; serve the model alone, without its drafter
tenta --model gemma-4-31B_q4_0-it.gguf serve --drafter off --speculation off

# One request from the command line, framed by the model's own chat template, 128 tokens out
tenta --model gemma-4-E4B_q4_0-it.gguf run --text "Explain RDNA4 in two sentences." --predict 128
```

`serve` listens on `127.0.0.1:8080` by default. In a terminal, a text server shows the model,
loaded settings and API address. Use the generated bearer token once `Ready` appears.
To supply your own token, pass `--credential-file <file>`. Put one line of 32 to 256 letters,
digits or `-._~+/` in a private file, with any `=` padding at the end. TentaForge never prints
a token read from this file.

Redirected output and diagnostic runs retain the structured records. Scripts can wait for
`tenta serve ready` and read the generated token from `tenta serve credential=<token>`.
Protect captured output or use a credential file.

| Route | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | Chat, OpenAI-compatible, with streaming |
| `POST /v1/embeddings` | Embeddings |
| `POST /v1/rerank` | Reranking |
| `POST /v1/audio/transcriptions`, `/v1/audio/translations` | Speech to text (WAV) |
| `POST /v1/audio/speech` | Text to speech |
| `POST /v1/vision/detect`, `/v1/vision/ocr` | Detection, classification and OCR from a JPEG or PNG |
| `GET /v1/models`, `GET /v1/stats` | Served models and live statistics |

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"model":"admitted-model","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

A Supertonic-3 voice (`--model voice=<bundle directory>`) speaks with the built-in `jarvis` voice by default
(at one and a half times the model's pace; a request's `"speed"` scales a voice's own pace).
`--voice <name>` changes the default and a request's `"voice"` field chooses per request: the bundle's own
styles (`F1` to `F5`, `M1` to `M5`) or any style file added to its `voice_styles` directory. It reads 31
languages; a request may name its text's language in a `"language"` field (`"pl"`, `"en"`, ...) and
`--voice-language <code>` sets the one a request that names none is read in.

The engine reads no environment variable as a setting: everything is a command-line option.

## License

Apache-2.0. Third-party material is listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
Model weights keep their own licences.
