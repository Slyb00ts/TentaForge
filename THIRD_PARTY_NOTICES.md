# Third-Party Notices

## llama.cpp literal quantization data

This notice covers the imported literal quantization data from `llama.cpp` revision `153d324bcf86d220b235ca010eeb11213f32b5d1`, retained from the upstream source path `ggml/src/ggml-common.h`. The data is stored in `runtime/crates/quant/tests/fixtures/indexed-grid/ggml-*.raw` and compiled through `runtime/crates/quant/src/grid_facts.rs`. This notice applies to the imported literal data; the surrounding Rust implementation and independently authored expected outputs are authored in this repository.

Provenance receipt: the full original license text was retained from `runtime/target/tf-universal-seven-iq-contract-proposed-20261002/PRIMARY-LICENSE.txt`; SHA-256: `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`.

## MIT License

MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## YuNet face detector (face_detection_yunet_2023mar.onnx)

This notice covers the vendored model file
`runtime/crates/model-runtime/tests/fixtures/models/face_detection_yunet_2023mar.onnx`, obtained from
https://huggingface.co/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx
(repository `opencv/face_detection_yunet`, commit `3cc26e7f1014a5ee5d74a42acee58bafc9d0a310`).
File SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.
License file at that commit: `LICENSE`, SHA-256
`c83b8120c50ccbd4c4f96edf53141bdd566ebb8f8e9227e415326aa1b1aba958`.

MIT License

Copyright (c) 2020 Shiqi Yu <shiqi.yu@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## PaddleOCR PP-OCRv5 recognition dictionary

`runtime/crates/tensor-processors/assets/ppocrv5_dict.txt` is the unmodified PaddleOCR
recognition dictionary, 74,012 bytes, SHA-256
`d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b`.
Its exact source is [PaddleOCR revision a38c087bcb2579f9ccc2068aea02ec893b1c2311](https://github.com/PaddlePaddle/PaddleOCR/blob/a38c087bcb2579f9ccc2068aea02ec893b1c2311/ppocr/utils/dict/ppocrv5_dict.txt).
The bytes were compared with that pinned upstream file on 2026-10-08 and with the retained
TF-P02-080 census download; both are identical. It is source content of that repository,
whose [license at the same revision](https://github.com/PaddlePaddle/PaddleOCR/blob/a38c087bcb2579f9ccc2068aea02ec893b1c2311/LICENSE)
is Apache-2.0, Copyright (c) 2016 PaddlePaddle Authors. All Rights Reserved.
The full unmodified license is retained in
`runtime/crates/tensor-processors/assets/PaddleOCR-LICENSE` (SHA-256
`ff6311c56c1b22c9209c96cc8afc16da91c24ee55a15e14ebc46fe1960dbd856`).
That revision has no root `NOTICE` file (upstream returned 404). This entry covers the
source dictionary only, and grants no license or execution claim for third-party model weights.

## Image decoder crates (`image-decode` v1)

`runtime/crates/tensor-processors` uses these crates from crates.io, pinned in
`runtime/Cargo.toml` and `runtime/Cargo.lock` (TF-P02-080 S4d step 4; evaluation in
`decisions/ADR-0047-amendment-2026-10-09-task-level-vision-api.md`). Since slice B1 (2026-10-12)
JPEG is decoded by the crate's own code and `zune-jpeg`/`zune-core` are test-only dependencies
(the differential oracle), not linked into the server. The project-owned decoder includes the
typical Huffman tables of ITU-T T.81 Annex K (Tables K.3–K.6) for motion-JPEG frames. Each crate
is distributed under the licence named, whose full text ships in the crate's own source package:

| Crate | Version | Licence |
| --- | --- | --- |
| `zune-jpeg` (test only) | 0.5.15 | MIT OR Apache-2.0 OR Zlib |
| `zune-core` (test only) | 0.5.3 | MIT OR Apache-2.0 OR Zlib |
| `png` | 0.18.1 | MIT OR Apache-2.0 |
| `fdeflate` | 0.3.7 | MIT OR Apache-2.0 |
| `flate2` | 1.1.9 | MIT OR Apache-2.0 |
| `crc32fast` | 1.5.1 | MIT OR Apache-2.0 |
| `simd-adler32` | 0.3.10 | MIT |
| `bitflags` | 2.13.1 | MIT OR Apache-2.0 |

## SQLite manifest crates (persistent prefix cache disk tier)

`runtime/crates/serving` keeps the manifest of `tenta serve --prefix-cache-disk-persist` (ADR-0054
amendment of 2026-10-25) in SQLite through `rusqlite`, the crate and version the standalone UI
already uses (`ui/tenta-ui/Cargo.toml`), pinned in `runtime/Cargo.toml` with SQLite compiled in
(`bundled`). Each crate is distributed under the licence named, whose full text ships in the
crate's own source package; SQLite itself is in the public domain.

| Crate | Version | Licence |
| --- | --- | --- |
| `rusqlite` | 0.32.1 | MIT |
| `libsqlite3-sys` (SQLite 3 amalgamation, public domain) | 0.30.1 | MIT |
| `hashlink` | 0.9.1 | MIT OR Apache-2.0 |
| `hashbrown` | 0.14.5 | MIT OR Apache-2.0 |
| `ahash` | 0.8.12 | MIT OR Apache-2.0 |
| `zerocopy` | 0.8.63 | BSD-2-Clause OR Apache-2.0 OR MIT |
| `once_cell` | 1.21.4 | MIT OR Apache-2.0 |
| `fallible-iterator` | 0.3.0 | MIT OR Apache-2.0 |
| `fallible-streaming-iterator` | 0.1.9 | MIT OR Apache-2.0 |
| `smallvec` | 1.16.4 | MIT OR Apache-2.0 |
| `bitflags` | 2.13.1 | MIT OR Apache-2.0 |
| `version_check` (build) | 0.9.5 | MIT OR Apache-2.0 |
| `cc` (build) | 1.10.0 | MIT OR Apache-2.0 |
| `find-msvc-tools` (build) | 0.1.15 | MIT OR Apache-2.0 |
| `shlex` (build) | 2.0.1 | MIT OR Apache-2.0 |
| `pkg-config` (build) | 0.3.34 | MIT OR Apache-2.0 |
| `vcpkg` (build) | 0.2.15 | MIT OR Apache-2.0 |

## Unicode normalization crates (`tenta-tokenizer`)

`runtime/crates/tokenizer` normalizes the Polish reranker's text to NFKC with these crates from crates.io, pinned in
`runtime/Cargo.toml` and `runtime/Cargo.lock` (owner's approval of 2026-12-01). Each crate is distributed under the
licence named, whose full text ships in the crate's own source package; the normalization tables are derived from the
Unicode Character Database (see the Unicode section below).

| Crate | Version | Licence |
| --- | --- | --- |
| `unicode-normalization` | 0.1.25 | MIT OR Apache-2.0 |
| `tinyvec` | 1.13.3 | Zlib OR Apache-2.0 OR MIT |

## Test photographs (`runtime/crates/tensor-processors/tests/fixtures/images`)

The JPEG and PNG fixtures are derived (resized, cropped, re-encoded, rotated) from two
public-domain photographs on Wikimedia Commons, by
`evidence/TF-P02-080/s4d-design-20261009/scripts/make_image_fixtures.py`:

- `File:L.N.Tolstoy Prokudin-Gorsky.jpg`, Sergei Prokudin-Gorskii, 1908 (the photographer died in
  1944); Commons SHA-1 `e13a18824102fc750776bdb6b80a88615908a5b7`; licence: public domain.
- `File:PinkertonLincolnMcClernand.jpg`, Alexander Gardner, 1862 (died 1882); Commons SHA-1
  `ccd39e96f0652f7ada8d5a8d39ba4e2c64ab0edd`; licence: public domain.

Every person shown died before 1911. `gradient-1024-progressive.jpg` is synthetic. The fixtures'
SHA-256 values and Pillow's reference decodes are in that directory's `MANIFEST.txt`.

## Kernel layouts followed from MLX (`runtime/backends/apple-gpu/src/kernels_mpp.metal`)

The prefill attention (`attention_prefill_nax_paged_f16`) and product (`nax_gemm_h`) kernels follow
the structure of MLX's `steel_attention_nax` and `qmm_t_nax` kernels (per-SIMD-group 16 x 32 x 16
`matmul2d` on cooperative tensors, the fragment coordinate map, activations read straight from
device memory, weights staged with a padded row, the exp2 online softmax). The code in this
repository is written for the project's Q4_K/Q6_K layouts and paged cache; MLX is MIT-licensed,
Copyright (c) 2023 ml-explore, https://github.com/ml-explore/mlx (and Copyright 2024-25 Apple Inc.
in the files read).

## Web UI (`ui/tenta-ui`)

The UI process is built from `ui/Cargo.toml` and `ui/Cargo.lock` (its own workspace, embedded into the
`tenta` binary by `runtime/tools/tenta/build.rs`). Its direct dependencies and the licence each is
distributed under (the full text ships in the crate's own source package):

| Crate | Version | Licence |
| --- | --- | --- |
| `rusqlite` (feature `bundled`) | 0.32.1 | MIT |
| `libsqlite3-sys` (bundles the SQLite 3.46.0 amalgamation) | 0.30.1 | MIT (the wrapper); SQLite itself is in the public domain |
| `serde_json` | 1.0.154 | MIT OR Apache-2.0 |
| `libc` | 0.2.191 | MIT OR Apache-2.0 |
| `core-foundation-sys` (macOS only) | 0.8.7 | MIT OR Apache-2.0 |

Their transitive dependencies are recorded in `ui/Cargo.lock`; all are MIT, Apache-2.0, Unlicense or
BSD-2-Clause alternatives, plus `unicode-ident` (Unicode-3.0 data) and `zmij` (MIT).

### Embedded web fonts (`ui/tenta-ui/web/fonts`)

The UI serves two variable fonts from its own binary, Latin and Latin-Extended subsets in WOFF2 form,
both under the SIL Open Font License 1.1. The unmodified license texts are kept beside the fonts.

- Manrope: Copyright 2018 The Manrope Project Authors (https://github.com/googlefonts/manrope);
  license `ui/tenta-ui/web/fonts/OFL-manrope.txt`.
- JetBrains Mono: Copyright 2020 The JetBrains Mono Project Authors (https://github.com/JetBrains/JetBrainsMono);
  license `ui/tenta-ui/web/fonts/OFL-jetbrainsmono.txt`.

## CMU Pronouncing Dictionary (English phonemizer)

`runtime/crates/tts/data/cmudict.dict` is the CMU Pronouncing Dictionary (`cmusphinx/cmudict`, `cmudict.dict`), Copyright (C) 1993-2015 Carnegie Mellon University, BSD-2-Clause style licence; the full text is retained in `runtime/crates/tts/data/CMUDICT-LICENSE` and compiled into `tenta-tts` (`english.rs`). The ARPAbet-to-IPA table, stress placement, flap, weak forms, suffix fallbacks, letter-to-sound rules and number reading are authored in this repository. espeak-ng (GPL) is used only as a black-box comparison oracle by `evidence/TF-P02-082/phonemizer/compare.py`; none of its source, data or tables is in the repository.

## Piper voice `en_US-lessac-low` (local test oracle only)

Trained on the Lessac Blizzard 2013 dataset, whose licence is a custom CSTR one (not MIT/CC0/CC-BY). It is used only as a local test oracle and is not shipped or a default; the owner decides whether to ship or replace it.

## Piper voices used as test oracles and defaults

`en_US-ljspeech-medium` (dataset LJ Speech, public domain), `pl_PL-darkman-medium` (dataset CC0) and `de_DE-thorsten-medium` (dataset CC0), from the Piper voices collection (`rhasspy/piper-voices`). SHA-256 of the `.onnx` files as downloaded 2026-11-01: ljspeech `6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22`, darkman `db505438a5364e8e2e0242c4324130a873ed660dfbe8d9689cef428ffb1b645f`, thorsten `7e64762d8e5118bb578f2eea6207e1a35a8e0c30595010b666f983fc87bb7819`. The voice files are not stored in the repository.

## Polish phonemizer

`runtime/crates/tts/src/polish.rs` is rules only, written in this repository from Polish orthography; espeak-ng (GPL) is used only as a black-box comparison oracle by `evidence/TF-P02-082/phonemizer/compare.py`; no espeak-ng source, data or tables are in the repository.

## German phonemizer

`runtime/crates/tts/src/german.rs` is rules and a short list of function words, written in this repository from German orthography; espeak-ng (GPL) is used only as a black-box comparison oracle by `evidence/TF-P02-082/phonemizer/compare.py`; no espeak-ng source, data or tables are in the repository.

## Supertonic-3 voice (BigScience Open RAIL-M; model not in the repository)

`tenta serve --model voice=<bundle directory>` speaks with the public Supertonic-3 ONNX bundle (four graphs, `unicode_indexer.json`, voice styles). The bundle is supplied by the operator and is not stored in this repository; `runtime/crates/tts/src/supertonic.rs` and `runtime/tools/tenta/src/supertonic_road.rs` are original code that runs the graphs. The model is governed by the **BigScience Open RAIL-M License** (dated August 18, 2022), which the bundle carries as `LICENSE`.

What an operator who hosts the voice for others must carry on (section 4 and Attachment A of that licence; read the licence itself, this is a pointer):

- give every recipient of the model a copy of the licence and notice of its use restrictions, and include those restrictions as an enforceable provision in the agreement that governs their use;
- do not use the model or its output to break a law, to exploit or harm minors, to spread verifiably false content meant to harm others, to generate personal identifiable information that can be used to harm a person, to defame or harass, to impersonate a person without their consent, for fully automated decisions that affect an individual's legal rights, to discriminate, to exploit the vulnerabilities of a group, to give medical advice, or in administration of justice, law enforcement or immigration processes;
- do not place machine-generated content in any context (a bot, a broadcast) without expressly disclaiming that it is machine generated.

`tenta serve` prints `license=OpenRAIL-M` on the voice's start line.

**The text preparation.** `tenta_tts::supertonic::normalise` follows, step for step, the text preparation of the public Supertonic reference pipeline (decomposition, the list of replaced marks, the language tag); it is original Rust written from that list, no file of the reference is in the repository.

**The built-in voice.** `runtime/crates/tts/data/supertonic/jarvis.json` is a Supertonic-3 voice style (two tensors, `style_ttl` and `style_dp`, about 13,000 numbers) that the project's owner supplied and ordered built in as the default voice on 2026-11-28. It is the owner's own style file, extracted from the owner's reference recording with the Supertonic style tooling; the recording, and the note of where the file was made, are not in the repository. It is data the Supertonic-3 graphs read, so the audio made with it falls under the same use restrictions as any other output of the model. No other voice that belongs to a person (recordings, reference clips, style files made from them) is stored in the repository: an operator's own style files are read from the bundle directory the operator names.

## Unicode Character Database (decomposition table of `tenta-tts`)

`runtime/crates/tts/data/unicode/nfkd.txt` and `nfkd-vectors.txt` are derived from the Unicode Character Database, version 16.0.0 (the compatibility decomposition mappings and canonical combining classes), written by `evidence/TF-P02-082/scripts/unicode_nfkd_table.py` from the database a Python interpreter carries. Unicode data files are distributed under the **Unicode License V3**:

```text
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2024 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```

## Linux KFD UAPI header (test fixture)

`runtime/backends/amd/fixtures/kfd_ioctl.h` is an unmodified copy of the Linux kernel's public UAPI header `include/uapi/linux/kfd_ioctl.h` (Copyright 2014 Advanced Micro Devices, Inc., MIT licence; the licence text is the file's own header). The AMD backend's tests compare the runtime's KFD structure layouts and ioctl numbers against it, so the contract is the repository's and not the host's libc-dev package (ADR-0030). It is test data only and is not compiled into any binary.
