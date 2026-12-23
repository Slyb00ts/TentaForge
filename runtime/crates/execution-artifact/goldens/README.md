# Execution-artifact goldens

Byte-exact golden files that the codec tests in `tenta-execution-artifact` and the device fixture
load at compile time with `include_bytes!`. Each golden was produced by an independent Python
generator kept beside it, not by the codec under test:

| Golden | Generator | Decision |
| --- | --- | --- |
| `golden-manifest-v1.bin` | `build_golden_manifest.py` | ADR-0017 (manifest v1, refused since v2) |
| `golden-manifest-v2.bin` | `golden_manifest_v2.py`, `kat.py` | ADR-0035 (chunk-tree hash) |
| `dense-7b.bin`, `dense-11b.bin`, `mixed-qwen38.bin` (+ `.json`) | `generate_goldens.py` | ADR-0016 resident metadata |
| `amd-dense-native-v1.bin`, `amd-qwen38-mixed-v1.bin` | `profile-bodies.json` | ADR-0016 resident profiles |
| `amd-qwen36-nvfp4-v1.bin` | `profile-bodies.json` (same packer, third row) | proposed ADR-0016 amendment, TF-P02-068 phase C item 3 |
| `amd-qwen3-dense-v3.bin` | `profile-bodies.json`, packed by `pack_profile_bodies.py` (which also re-checks the three bodies above) | ADR-0016 amendments of 2026-10-04, 2026-10-06 (version 2, the `Q8_0` row) and 2026-10-07 (version 3, the eighteen MLX affine rows), TF-P02-079 |
| `qwen35-hybrid-v1.bin` | `profile-bodies.json`, packed by `pack_profile_bodies.py` | ADR-0016 amendment of 2026-10-06 (the small Qwen3.5 hybrids), TF-P02-077 |
| `amd-llama-bidirectional-v1.bin` | `profile-bodies.json`, packed by `pack_profile_bodies.py` | ADR-0016 amendment of 2026-10-07 (PM decision D, the Llama bidirectional encoders), TF-P02-079 |
| `amd-gemma-embedding2-v3.bin` | `profile-bodies.json`, packed by `pack_profile_bodies.py` | ADR-0016 amendment of 2026-10-07, version 3 as implemented 2026-10-15 (the `Q8_0` row, the three K-quant rows and the four MLX affine rows at group 64), TF-P02-089; versions 1 and 2 are withdrawn |
| `whisper-encoder-decoder-v1.bin` | `profile-bodies.json`, packed by `pack_profile_bodies.py` | ADR-0016 amendment of 2026-10-27 (Whisper speech recognition, one `fp16` row-major row), TF-P02-118 |
| `whisper-speech-v3.bin` | `profile-bodies.json` (`whisper_speech_v3`), packed by `pack_profile_bodies.py` | the same amendment: metadata version 3's speech block for base's geometry, weight form 0 and three vocabulary entries |
| `piper-vits-v1.bin` | `profile-bodies.json`, packed by `pack_profile_bodies.py` | ADR-0016 amendment of 2026-11-01 (Piper voices, one `F32` row) |
| `piper-voice-v4.bin` | `profile-bodies.json` (`piper_voice_v4`), packed by `pack_profile_bodies.py` | the same amendment: metadata version 4's voice block for a fixture voice of three phonemes and two convolutions |
| `qwen3vl-vision-tower-v1.bin` | `profile-bodies.json`, packed by `pack_profile_bodies.py` | ADR-0016 amendment of 2026-11-01 (the Qwen3-VL vision tower, one `BF16` row-major row), ADR-0065 |
| `qwen-vision-v5.bin` | `profile-bodies.json` (`qwen_vision_v5`), packed by `pack_profile_bodies.py` | the same amendment: metadata version 5's vision block for the Qwen 3.8 mmproj's geometry |
| `routed-experts-v1.bin` | `profile-bodies.json`, packed by `pack_profile_bodies.py` | ADR-0016 amendment of 2026-11-05 (the routed-experts decoders, kind 11, schedule class 4: the mixed profile's `Q4_K` and `Q6_K` rows), ADR-0066 |
| `olmoe-routed-v6.bin` | `profile-bodies.json` (`routed_moe_v6`), packed by `pack_profile_bodies.py` | the same amendment: metadata version 6's routed block for OLMoE-1B-7B |
| `qwen4-exp-v1.bin` | `profile-bodies.json`, packed by `pack_profile_bodies.py` | ADR-0016 amendment of 2026-11-12 (Qwen3.8-Flash-Next, kind 14, schedule class 5: BF16 as stored, the expert unit and ggml `MXFP4` re-laid into `mxfp4-unit-r16`), ADR-0068 |
| `qwen4-exp-v3.bin` | `profile-bodies.json`, packed by `pack_profile_bodies.py` | ADR-0068 amendment of 2026-12-09, version 3 (a llama.cpp `qwen4exp` GGUF kept row-major as stored, `F32`, `BF16`, `F16`, `Q4_K`, `Q6_K` and raw `Q8_0`, and an MLX release's affine rows as stored, the source's form in the stream block), TF-P02-140 |
| `qwen4-exp-stream-v8.bin` | `profile-bodies.json` (`qwen4_exp_stream_v8`), packed by `pack_profile_bodies.py` | the same amendment: the fixed part of metadata version 8's stream block (router, stream shape, unit layout, the n-gram table's constants derived by the packer) |
| `gemma4-text-v1.bin` | `profile-bodies.json`, packed by `pack_profile_bodies.py` | ADR-0016 amendment of 2026-12-02 (Gemma 4's text decoder, kind 16, schedule class 1: `F32`, `F16`, `Q6_K` and `Q4_0` kept row-major as stored) |
| `gemma4-text-v10.bin` | `profile-bodies.json` (`gemma4_text_v10`), packed by `pack_profile_bodies.py` | the same amendment: metadata version 10's Gemma 4 text block for E2B, its per-layer table derived by the packer from the layer pattern and the shared count, each layer with its kind's key/value heads and value road |
| `voxcpm2-v3.bin` | `profile-bodies.json`, packed by `pack_profile_bodies.py` | ADR-0016 amendment of 2026-12-18 (VoxCPM2, kind 17, schedule class 6: `F32` and `F16` kept, a 256-wide `Q8_0` matrix in the Q8 step padded to 32 rows, any other `Q8_0` kept; version 2, the `Q4_K` release: a `Q4_K` matrix in the `Q4_K` step padded to 32 rows, `Q4_K` and `Q4_0` kept; version 3, the MLX int4 release: a 4-bit group-64 affine matrix of whole 128-value steps in the affine layout with half pairs, padded to 128 rows, any other affine matrix's code words kept), ADR-0071; versions 1 and 2 are withdrawn |
| `voxcpm2-v12.bin` | `profile-bodies.json` (`voxcpm2_v12`), packed by `pack_profile_bodies.py` | the same amendment: metadata version 12's VoxCPM2 block for `cstr/voxcpm2-GGUF`'s `Q8_0` release, its rotation's 64 short factors at the end (`config.json`'s of the MLX int4 release, the GGUF plane's bit for bit) |
| `muse-glimmer-text-v1.bin` | `profile-bodies.json`, packed by `pack_profile_bodies.py` | ADR-0016 amendment of 2026-12-19 (Muse Glimmer's text decoder, kind 18, schedule class 1: `F32` and `Q4_K` kept row-major as stored) |
| `muse-glimmer-text-v13.bin` | `profile-bodies.json` (`muse_glimmer_text_v13`), packed by `pack_profile_bodies.py` | the same amendment: metadata version 13's Muse Glimmer text block for the 30B's `UD-Q4_K_XL` GGUF, its per-layer table derived by the packer from the layer pattern (a sliding layer rotates, a full one does not) |
| `nemochonk-vision-tower-v1.bin` | `profile-bodies.json`, packed by `pack_profile_bodies.py` | ADR-0016 amendment of 2026-12-23 (NemoChonk Nano's vision tower, kind 20, schedule class 2: `F32`, `F16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` and `BF16` kept row-major as stored) |
| `nemochonk-vision-v15.bin` | `profile-bodies.json` (`nemochonk_vision_v15`), packed by `pack_profile_bodies.py` | the same amendment: metadata version 15's vision block for the Preview's mmproj |

They live here, not under `evidence/**/raw/`, because raw captures are not versioned and a fresh
clone must build its own tests.
