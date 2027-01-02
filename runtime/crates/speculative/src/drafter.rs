// =============================================================================
// File: drafter.rs
// Description: The pinned catalogue of draft models (DFlash block-diffusion drafters) and the
//              fetch that downloads one entry into its own empty directory and verifies every byte.
// Example: let fetched = fetch(entry, Path::new("/models/drafters/x"), &mut CurlTransport)?;
// =============================================================================

//! **Which drafter a target uses is decided here, in source, and nowhere else** (owner decision of
//! 2026-10-12, TF-P02-021).
//!
//! A target model speculates with, in order of preference: a DFlash block-diffusion drafter from
//! [`CATALOGUE`], the MTP heads its own checkpoint carries, or no model-based speculation at all;
//! prompt lookup ([`crate::LookupDrafter`]) runs in every case. The catalogue is a `const` table
//! reviewed like any other source: an entry pins a repository at an exact commit and every file it
//! downloads by length and SHA-256. Nothing searches a hub for "a drafter for this model", and
//! nothing a download contains is ever executed — an entry may name only weight and metadata files
//! (`.safetensors`, `.gguf`, `.json`), which this runtime reads as data through its own bounded
//! readers.
//!
//! Lossless verification is what makes a drafter a speed question and never a correctness one: a
//! wrong or even hostile drafter can only make speculation slower, because every committed token is
//! the target's own selection. The pinning is about supply chain (what lands on disk), not about
//! answers.
//!
//! [`fetch`] downloads an entry into a directory it creates itself (mode 0700; a path that already
//! exists, a symlink included, is refused), one file at a time into a `.part` file created
//! exclusively and without following symlinks, checks the exact length and the SHA-256 of what that
//! open file holds, and only then renames it into place. On any failure everything the fetch
//! created is removed, so a retry starts clean. The transport is a trait that writes into the file
//! it is handed, so a test can serve bytes from memory; [`CurlTransport`] is the production one and
//! spawns `curl` with a fixed argument list (no `.curlrc`, HTTPS only, redirects held to HTTPS,
//! connect and total timeouts, no shell) whose standard output is that file.

use sha2::{Digest, Sha256};
use std::fmt;
use std::fs;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// What kind of draft model an entry is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterKind {
    /// A DFlash block-diffusion drafter: proposes a block of tokens in one pass, conditioned on the
    /// target's hidden states.
    DFlash,
    /// The target's own multi-token-prediction head: one extra block its checkpoint carries, drafted
    /// one token a pass from the target's last hidden state. Where the served target file holds the
    /// block, the entry pins no file and nothing is downloaded for it; where its publisher keeps the
    /// block in a file of its own (NemoChonk Nano's sidecar), the entry pins that file.
    Mtp,
    /// A DSpine drafter (TF-P02-104): a causal block of sixteen over the target's hidden states, a
    /// code bridge after every layer, and a head refined serially over the target's own head.
    DSpine,
}

impl DrafterKind {
    /// The word a start-up line names the kind by.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::DFlash => "dflash",
            Self::Mtp => "mtp",
            Self::DSpine => "dspine",
        }
    }

    /// **Whether each token it proposes costs it a pass**: a prediction head does, a block drafter proposes its block in one.
    #[must_use]
    pub const fn pays_a_pass_a_token(self) -> bool {
        matches!(self, Self::Mtp)
    }
}

/// **A class of target file an entry was measured on** (ADR-0070): the resident kind its matrices' encodings name,
/// the encoding most of its matrix bytes are stored in, its decoder layers and its width. A drafter only weighs speed,
/// so it keys on this coarse class: a fine-tune of a measured release in the same class inherits the drafter, and a
/// file of another class (another quantization family, another size) is offered none it was not measured on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftClass {
    pub kind: tenta_execution_artifact::ResidentProfileKind,
    pub bulk: tenta_model_formats::QuantizationType,
    pub decoder_layers: usize,
    pub hidden: usize,
}

/// **Which target files an entry drafts for** (ADR-0070, item 4 of the decision), matched against what the target
/// file's own metadata says, never against its length or digest:
///
/// - its architecture (`general.architecture`) and its vocabulary's digest (tokens and merges,
///   `tenta_model_formats::vocabulary_digest`), so the drafter's token ids are the target's;
/// - its class, one of those the entry was measured on ([`DraftClass`]);
/// - its lineage ([`tenta_model_formats::Lineage`]): a base model it declares, or where it declares none its own name,
///   is one of `lineages`. Two models of one architecture, vocabulary and shape (Qwen 3.6 and Qwen 3.8 27B) are told
///   apart only so.
///
/// An entry built from the target (an MTP head that pins no file) matches a file of one of its classes that carries a
/// prediction block, whatever its vocabulary or lineage: the head is the file's own.
///
/// Not an authority: a wrong match can only cost speed, see the module note.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetMatch {
    pub architecture: &'static str,
    /// The vocabulary's SHA-256s, lowercase hexadecimal, one for each door its target's token list is read through
    /// ([`tenta_model_formats::vocabulary_digest`] of a GGUF's `tokenizer.ggml.*` arrays, or of the arrays an MLX
    /// release's door writes from its own tokenizer: the same ids, other bytes); empty for an entry built from its target.
    pub vocabularies: &'static [&'static str],
    pub classes: &'static [DraftClass],
    /// The base models (hub repository ids) or the own names a target may name; empty for an entry built from its
    /// target.
    pub lineages: &'static [&'static str],
}

/// **What a target file says of itself for a drafter's match** ([`TargetMatch`]), read from its header alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftTarget {
    pub architecture: String,
    pub vocabulary: [u8; 32],
    pub class: DraftClass,
    /// Whether the file carries a prediction block after its decoder layers.
    pub predicts: bool,
    pub lineage: tenta_model_formats::Lineage,
}

/// One file of an entry, pinned by its exact length and SHA-256.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedFile {
    /// The path inside the repository, `/`-separated.
    pub path: &'static str,
    pub bytes: u64,
    /// Lowercase hexadecimal, 64 digits.
    pub sha256: &'static str,
}

/// One pinned drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrafterEntry {
    /// This catalogue's own name for the entry.
    pub id: &'static str,
    pub kind: DrafterKind,
    pub target: TargetMatch,
    /// `owner/name` on the Hugging Face hub.
    pub repository: &'static str,
    /// The exact commit, lowercase hexadecimal, 40 digits. Never a branch or a tag.
    pub revision: &'static str,
    /// The SPDX identifier of the licence the files are published under.
    pub license: &'static str,
    pub files: &'static [PinnedFile],
}

/// **The pinned drafters.**
///
/// An entry is added only together with the review of its numbers — the repository, the exact
/// commit, and every file's length and SHA-256, each resolved by downloading it once — and
/// [`DrafterEntry::admit`] is the shape check every entry passes in a test.
///
/// - `mirai-qwen3.8-27b-dflash2`: Mirai's DFlash2 speculator for Qwen 3.8 27B, the `speculator/`
///   directory of `trymirai/Qwen3.8-27B-M` (Apache-2.0), resolved 2026-10-13. Five layers of 5120
///   conditioned on the target's residual after layers 5, 19, 33, 47 and 61, a block of sixteen,
///   the target's embedding and head. `shapes.json` holds the publisher's tree-building settings,
///   which this runtime does not use (it drafts linear chains); it is pinned because it is part of
///   the published directory.
/// - `incoai-qwen3.8-27b-dflash2-fp8`: Inco's DFlash 2 drafter for Qwen 3.8 27B, the FP8 export
///   `tcclaviger/Qwen3.8-27B-DFlash2-FP8` (Apache-2.0 mirror of `incoai/Qwen3.8-27B-DFlash2`),
///   resolved 2026-10-16 (TF-P02-095): five layers of 5120 over the same five target layers, a
///   block of eight, FP8 e4m3 matrices with 128 × 128 block scales, a top-16 candidate selector,
///   the target's embedding and head. `model-kvscales.safetensors` is a vLLM KV-cache calibration
///   this runtime does not read and is not pinned.
///
/// **Order is the default of one-stream commands**: a target several entries name drafts with the
/// first of them unless the operator names another by its id ([`drafter_by_id`]) or the command
/// serves ([`SERVING_DEFAULT`]). Mirai's stays first for `tenta run`, whose whole-block policy its
/// block of sixteen wins on code (262.7 against 164.6 tok/s, TF-P02-095).
///
/// - `mtp-qwen38-27b`: the multi-token-prediction head of a file of the stock Qwen 3.8 27B Q4_K_M class (the
///   hybrid profile, 64 layers of 5,120) that carries its prediction block, its extra block
///   `blk.<block_count - 1>`. It pins no file and has no repository: the host copies the head's tensors out of the
///   served file, so it drafts for any file of that class with its block, whatever its lineage (a Qwen 3.6 of the
///   class drafts with its own head). It precedes every entry the stock class names, so it is that file's default
///   under every command that names no other.
/// - `tencent-qwen3.8-27b-dspine-b16`: Tencent's DSpine drafter for Qwen 3.8 27B
///   (`tencent/Qwen3.8-27B-DSpine-b16`, Apache-2.0, BF16), resolved 2026-11-08 (TF-P02-104): the
///   DFlash backbone without convolutions, causal in a block of sixteen and a window of 8,192, over
///   the target's residuals after layers 1, 16, 31, 46 and 61, with a code bridge after every layer
///   and a serial refinement of the head's sixteen candidates
///   (`evidence/TF-P02-104/amd-dspine-drafter-design-20261108.md`). Last, so the one-stream
///   default does not move; a serving command chooses it first on a backend that runs DSpine
///   ([`SERVING_DSPINE`]). The repository's `README.md` and `LICENSE` are not read and not pinned.
/// - `speakleash-bielik-minitron-7b-v3.0-dflash` and `speakleash-bielik-11b-v3.0-dflash`: SpeakLeash's and
///   ACK Cyfronet's DFlash drafters for the dense Bielik v3.0 targets (Apache-2.0, BF16), resolved
///   2026-11-10 (TF-P02-104): the published DFlash with no convolutions and no selector, five Qwen 3
///   layers of 4096 over five target residuals (after layers 1, 10, 19, 28, 37 of the 40 of the
///   Minitron 7B; 1, 12, 23, 34, 45 of the 50 of the 11B), a block of sixteen, attending the whole
///   context non-causally, the target's embedding and head. They name the Bielik v3.0 classes and lineages
///   (the 7B's own names, the 11B's declared base); a backend that does not run them never selects them
///   (`serving_drafters`).
/// - `tencent-qwen3.8-27b-dspine-b16-stock`: the same pinned files under the stock Qwen 3.8 27B
///   Q4_K_M class, the Apple GPU's target (TF-P02-104
///   Apple port slice A0, as the DFlash entries' `-stock` twins). Last, so no default moves: a
///   serving command takes it first only on a backend that has measured it ([`SERVING_DSPINE_STOCK`]: the
///   Apple GPU); the stock file keeps its own default, DFlash 2 and its head, elsewhere.
/// - `radixark-qwen4-35b-a3b-dflash2`: RadixArk's DFlash 2 drafter for Qwen4 35B-A3B
///   (`RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0, BF16), resolved 2026-12-09 (TF-P02-140, ADR-0016 amendment of
///   2026-12-09): five causal sliding layers of 2,048 (window 2,048) with the convolutions and a top-16 selector, a block
///   of eight, conditioned on the attention reads of the target's layers 20, 24, 28, 32 and 36 (its ids 19 to 35, each
///   the next layer's read), the target's embedding and head. Taken only where a backend lists it ([`LISTED_BY_BACKEND`]).
/// - `meta-muse-glimmer-1.5-30b-dflash2-int4-q4k`: Meta's INT4 DFlash 2 drafter for Muse Glimmer 1.5 30B as its GGUF
///   (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` of `meta-models/Muse-Glimmer-1.5-30B-GGUF`, Apache-2.0), resolved
///   2026-12-19 (TF-P02-141, ADR-0012 amendment of 2026-12-19): the INT4 assistant's codes and scales as `Q4_K`, the
///   BF16 assistant's shape, its image keeping the file's `Q4_K` blocks. First of the two for the Muse Glimmer files, so
///   it is their default. Taken only where a backend lists it ([`LISTED_BY_BACKEND`]).
/// - `meta-muse-glimmer-1.5-30b-dflash2`: Meta's DFlash 2 assistant for Muse Glimmer 1.5 30B
///   (`meta-models/Muse-Glimmer-1.5-30B-assistant`, Apache-2.0, BF16), resolved 2026-12-19 (TF-P02-141, ADR-0016
///   amendment of 2026-12-19): five non-causal sliding Qwen 3 layers of 6,656 (window 2,048) with the convolutions and a
///   top-16 selector, a block of sixteen, conditioned on the target's residuals after its layers 1, 13, 25, 37 and 49,
///   the target's raw embedding and its head before the logit scale and the cap. The exact road's drafter
///   ([`SERVING_MUSE_GLIMMER_EXACT_DFLASH`]). Taken only where a backend lists it ([`LISTED_BY_BACKEND`]).
/// - `ggml-org-nemochonk-nano-mtp`, `unsloth-nemochonk-nano-mtp-q8_0` and `unsloth-nemochonk-nano-mtp-bf16`: NemoChonk
///   Nano 95B A7B Preview's own prediction head, block 40 of its checkpoint, in a sidecar GGUF
///   beside the target; resolved 2026-12-21 (TF-P02-142, ADR-0016 amendment of 2026-12-24). The first two hold the same
///   `Q8_0` matrices and differ in the storage of the index's weighing (`BF16`, `F32`); the third keeps them in `BF16`. The
///   head is the model's, so each drafts for every quantization of it; the first is the default. The sidecar's embedding
///   and output head are the target's and are not loaded. Taken only where a backend lists it ([`LISTED_BY_BACKEND`]).
/// - `nemochonk-nano-mtp` reads the authenticated prediction tensors of the original Nano release.
///   It fetches no file. A sidecar can only be used with a GGUF target.
pub const CATALOGUE: &[DrafterEntry] = &[
    MIRAI_QWEN38_27B,
    INCOAI_QWEN38_27B_FP8,
    MTP_QWEN38_27B_STOCK,
    MIRAI_QWEN38_27B_STOCK,
    INCOAI_QWEN38_27B_FP8_STOCK,
    ZLAB_QWEN38_27B_STOCK,
    TENCENT_QWEN38_27B_DSPINE,
    TENCENT_QWEN38_27B_DSPINE_STOCK,
    SPEAKLEASH_BIELIK_MINITRON_7B,
    SPEAKLEASH_BIELIK_11B,
    ZLAB_GEMMA4_31B,
    RADIXARK_QWEN4_35B_A3B,
    ZLAB_GEMMA4_12B,
    META_MUSE_GLIMMER_30B_INT4,
    META_MUSE_GLIMMER_30B,
    GGML_ORG_NEMOCHONK_NANO_MTP,
    UNSLOTH_NEMOCHONK_NANO_MTP_Q8_0,
    UNSLOTH_NEMOCHONK_NANO_MTP_BF16,
    RELEASE_NEMOCHONK_NANO_MTP,
    TLWU_NEMOCHONK_DFLASH,
    TLWU_NEMOCHONK_AFFINE,
];

/// **The entry `tenta serve` drafts with when the operator names none and it drafts for the
/// target** (TF-P02-095 slice S10): under the serving policy, which drafts only as many tokens a
/// step as pay, DFlash 2's cheaper pass and higher per-token acceptance win on both Qwen 3.8 27B
/// files, at one client and at eight (`evidence/TF-P02-095/s10-drafter-default/`).
pub const SERVING_DEFAULT: &str = INCOAI_QWEN38_27B_FP8.id;

/// **The entry a serving command drafts with first where its backend runs DSpine** (TF-P02-104 S4,
/// the owner's strategy of choosing the best matching drafter): on the frozen Qwen 3.8 27B Q4_K_M and
/// MXFP4 files it names, ahead of [`SERVING_DEFAULT`], which every other file and backend keeps. Window
/// a49-dspine-split4 (2 x R9700, Qwen 3.8 27B MXFP4 W4A4, the 8K ladder, the drafter split over the pair):
/// each request's decode 233.1 / 134.1 / 77.3 / 41.9 tok/s against DFlash 2's 168.7 / 117.8 / 71.4 / 39.2
/// at 1 / 2 / 4 / 8 clients with 256 tokens, 162.6 / 102.1 / 65.4 against 127.5 / 85.5 / 60.6 at 2 / 4 /
/// 8 with 1,024, every answer speculation off's. The stock Q4_K_M file is not one it names and keeps its
/// own default. A backend whose DSpine drafter cannot read a named file's head passes it over for that file (AMD
/// reads a BF16 head only, so its frozen Q4_K_M, whose head is `Q6_K`, keeps [`SERVING_DEFAULT`]; window a49-dsone).
pub const SERVING_DSPINE: &str = TENCENT_QWEN38_27B_DSPINE.id;

/// **The DSpine twin a serving command prefers for the stock Qwen 3.8 27B Q4_K_M file on a backend that has
/// measured it** (the Apple GPU, TF-P02-104 slice A5, `evidence/TF-P02-104/apple-dspine-a5-vs-dflash-20261109.md`:
/// per client decode +2 to +31 % over DFlash 2 at 1, 2, 4 and 8 clients with 256 and 1,024 tokens, 3.87 against
/// 3.26 tokens a round, every text speculation off's). Other backends keep the stock file's own default.
pub const SERVING_DSPINE_STOCK: &str = TENCENT_QWEN38_27B_DSPINE_STOCK.id;

/// **The SpeakLeash DFlash drafters a serving command prefers for the Bielik v3.0 files on a backend that has
/// measured them** (the Apple GPU, TF-P02-104 slice B1, `evidence/TF-P02-104/b1-apple-bielik-dflash.md`: per client
/// decode +80 / +100 / +30 % at 1 / 3 / 6 clients on Bielik 7B and +73 / +79 % at 1 / 4 on 11B, every text speculation
/// off's). Other backends keep the file's own default.
pub const SERVING_BIELIK_DFLASH: [&str; 2] =
    [SPEAKLEASH_BIELIK_MINITRON_7B.id, SPEAKLEASH_BIELIK_11B.id];

/// **z-lab's Gemma 4 31B drafter**, which a serving command takes only where its backend lists it (none yet: no
/// backend's drafter computes its causal sliding layers, ADR-0016 amendment of 2026-12-07).
pub const SERVING_GEMMA4_DFLASH: &str = ZLAB_GEMMA4_31B.id;

/// **z-lab's Gemma 4 12B drafter**, which a serving command takes only where its backend lists it (NVIDIA's dense engine,
/// on one card and on a pair of sequence slices; ADR-0016 amendment of 2026-12-16).
pub const SERVING_GEMMA4_12B_DFLASH: &str = ZLAB_GEMMA4_12B.id;

/// **Every Gemma 4 DFlash drafter** (the 31B's and the 12B's): a dense target's, whose context starts where a prefix hit
/// leaves its seat, so a snapshot carries none.
pub const GEMMA4_DFLASH: [&str; 2] = [SERVING_GEMMA4_DFLASH, SERVING_GEMMA4_12B_DFLASH];

/// **RadixArk's Qwen4 35B-A3B drafter**, which a serving command takes only where its backend lists it (NVIDIA's
/// `Stream` engine on one card, TF-P02-140; ADR-0016 amendment of 2026-12-09).
pub const SERVING_QWEN4_DFLASH: &str = RADIXARK_QWEN4_35B_A3B.id;

/// **Muse Glimmer 1.5 30B's drafter** (TF-P02-141): its publisher's INT4 DFlash 2 drafter GGUF, the default of the INT4
/// target, taken where a backend lists it; its image keeps the file's `Q4_K` blocks, which a backend whose drafter pass
/// reads `Q8_0` only refuses by name at its load.
pub const SERVING_MUSE_GLIMMER_DFLASH: &str = META_MUSE_GLIMMER_30B_INT4.id;

/// **Muse Glimmer 1.5 30B's exact road's drafter** (TF-P02-141): its publisher's BF16 DFlash 2 assistant, its image
/// interleaved `Q8_0` as every BF16 drafter's, the drafter of a target served under the exact activation road.
pub const SERVING_MUSE_GLIMMER_EXACT_DFLASH: &str = META_MUSE_GLIMMER_30B.id;

/// **NemoChonk Nano's own prediction head** (TF-P02-142), ggml-org's sidecar: the default of every Nano file where a
/// backend lists it.
pub const SERVING_NEMOCHONK_MTP: &str = GGML_ORG_NEMOCHONK_NANO_MTP.id;

/// The head embedded in the Nano release. Select it by name until the backend lists it.
pub const EMBEDDED_NEMOCHONK_MTP: &str = RELEASE_NEMOCHONK_NANO_MTP.id;

/// The opt-in BF16 variant taking the target's normalized mixer inputs.
pub const NANO_MIXER_DFLASH: &str = TLWU_NEMOCHONK_DFLASH.id;
/// Explicitly prepare group-64 affine draft projections for the named GGUF only.
pub const NANO_MIXER_AFFINE: &str = TLWU_NEMOCHONK_AFFINE.id;

/// **The entries a command takes only where its backend's serving preference lists them, or the operator names them**:
/// never a file's catalogue default elsewhere (the Bielik drafters run on the Apple GPU alone; the Gemma 4 drafter where a
/// dense engine hosts it; the Qwen4 drafter on NVIDIA's `Stream` engine), so a start on a backend that does not run one
/// fetches nothing for it.
pub const LISTED_BY_BACKEND: [&str; 13] = [
    TLWU_NEMOCHONK_DFLASH.id,
    TLWU_NEMOCHONK_AFFINE.id,
    EMBEDDED_NEMOCHONK_MTP,
    SPEAKLEASH_BIELIK_MINITRON_7B.id,
    SPEAKLEASH_BIELIK_11B.id,
    SERVING_GEMMA4_DFLASH,
    SERVING_QWEN4_DFLASH,
    SERVING_GEMMA4_12B_DFLASH,
    SERVING_MUSE_GLIMMER_DFLASH,
    SERVING_MUSE_GLIMMER_EXACT_DFLASH,
    SERVING_NEMOCHONK_MTP,
    UNSLOTH_NEMOCHONK_NANO_MTP_Q8_0.id,
    UNSLOTH_NEMOCHONK_NANO_MTP_BF16.id,
];

/// The resident kinds and encodings the catalogue's classes name.
use tenta_execution_artifact::ResidentProfileKind as Kind;
use tenta_model_formats::QuantizationType as Encoding;

/// The vocabulary of every Qwen 3.5, 3.6 and 3.8 file (tokens and merges).
const QWEN35_VOCABULARY: &str = "61f08feeb12a0a6f8ce0bb64db4b9a872cc65a2b3a4cb79c60975d60399b0b12";

/// The lineages a Qwen 3.8 27B file names: the base model a fine-tune's card declares, the frozen conversions' own
/// `general.name`, and the stock llama.cpp file's `general.basename`.
const QWEN38_27B_LINEAGES: &[&str] = &["Qwen/Qwen3.8-27B", "Qwen3.8-27B", "Qwen_Qwen3.8"];

/// The mixed `Q4_K_M` conversion of Qwen 3.8 27B (`amd-qwen38-mixed`).
const QWEN38_27B_MIXED: DraftClass = DraftClass {
    kind: Kind::Qwen38Mixed,
    bulk: Encoding::Q4K,
    decoder_layers: 64,
    hidden: 5120,
};

/// AMD's Quark W4A4 export of Qwen 3.8 27B.
const QWEN38_27B_MXFP4: DraftClass = DraftClass {
    kind: Kind::Qwen38Mxfp4,
    bulk: Encoding::Mxfp4,
    ..QWEN38_27B_MIXED
};

/// The NVFP4 conversion of Qwen 3.8 27B whose activation scales are `I8` blocks.
const QWEN38_27B_NVFP4: DraftClass = DraftClass {
    kind: Kind::Qwen36Nvfp4Mixed,
    bulk: Encoding::I8,
    ..QWEN38_27B_MIXED
};

/// The stock llama.cpp `Q4_K_M` of Qwen 3.8 27B, its prediction block kept (the hybrid profile).
const QWEN38_27B_STOCK: DraftClass = DraftClass {
    kind: Kind::Qwen35Hybrid,
    ..QWEN38_27B_MIXED
};

/// The Qwen 3.8 27B classes the plain (not `-stock`) entries were measured on.
const QWEN38_27B_CONVERSIONS: &[DraftClass] =
    &[QWEN38_27B_MIXED, QWEN38_27B_MXFP4, QWEN38_27B_NVFP4];

/// The vocabulary of every Gemma 4 file (the GGUF's tokens and merges, and a release's `tokenizer.json` as the door
/// writes it).
const GEMMA4_VOCABULARY: &str = "9067c3e15a9261c57a0eb753ed7829fccfe9bf36d00c77b59fabfc0ed3c569e2";

/// The QAT `Q4_0` GGUF of Gemma 4 31B it (`gemma4-text`, 60 layers of 5376).
const GEMMA4_31B_Q4_0: DraftClass = DraftClass {
    kind: Kind::Gemma4Text,
    bulk: Encoding::Q4_0,
    decoder_layers: 60,
    hidden: 5376,
};

/// AMD's Quark MXFP4 release of Gemma 4 31B it.
const GEMMA4_31B_MXFP4: DraftClass = DraftClass {
    bulk: Encoding::Mxfp4,
    ..GEMMA4_31B_Q4_0
};

/// A release of Gemma 4 31B it whose bulk is `BF16`: NVIDIA's ModelOpt NVFP4 release (its attention products `BF16`, 17 GB,
/// past its NVFP4 feed-forward), and a `BF16` release of the base itself. Measured drafting on NVIDIA's sm_121a alone
/// (`evidence/TF-P02-104/gb10-gemma4-31b-nvfp4-drafter-20261212.md`); the class matches on every backend that loads the
/// release, which no other backend has served yet.
const GEMMA4_31B_BF16: DraftClass = DraftClass {
    bulk: Encoding::Bf16,
    ..GEMMA4_31B_Q4_0
};

/// An MLX affine release of Gemma 4 31B it (`mlx-community`'s 4-bit, 8-bit and QAT 4-bit): the release door keeps each
/// matrix's code words as `I32` tensors, the bulk of the file whatever the width (ADR-0016 amendment of 2026-12-07,
/// the release door).
const GEMMA4_31B_MLX: DraftClass = DraftClass {
    bulk: Encoding::I32,
    ..GEMMA4_31B_Q4_0
};

const ZLAB_GEMMA4_31B: DrafterEntry = DrafterEntry {
    id: "zlab-gemma-4-31b-it-dflash",
    kind: DrafterKind::DFlash,
    target: TargetMatch {
        architecture: "gemma4",
        vocabularies: &[GEMMA4_VOCABULARY],
        classes: &[
            GEMMA4_31B_Q4_0,
            GEMMA4_31B_MXFP4,
            GEMMA4_31B_MLX,
            GEMMA4_31B_BF16,
        ],
        lineages: &["google/gemma-4-31B-it", "google/gemma-4-31B"],
    },
    repository: "z-lab/gemma-4-31B-it-DFlash",
    revision: "eabd648301ce28583cc14757912e5e0f84e152e1",
    license: "Apache-2.0",
    files: &[
        PinnedFile {
            path: "config.json",
            bytes: 1_096,
            sha256: "325f2a18894994b19f916e551b6f13a6904e961ae59a818d2b1dec18458e97f8",
        },
        PinnedFile {
            path: "model.safetensors",
            bytes: 3_071_941_240,
            sha256: "b3f28580103d6e8a0a1d9389646957b9309df5982558afd754b9810357f425b7",
        },
    ],
};

/// The QAT `Q4_0` GGUF of Gemma 4 12B it (`gemma4-text`, 48 layers of 3840).
const GEMMA4_12B_Q4_0: DraftClass = DraftClass {
    kind: Kind::Gemma4Text,
    bulk: Encoding::Q4_0,
    decoder_layers: 48,
    hidden: 3840,
};

/// **z-lab's Gemma 4 12B drafter** (`z-lab/gemma4-12B-it-DFlash`, BF16), resolved 2026-12-16 (ADR-0016 amendment of
/// 2026-12-16): the 31B drafter's form at the 12B's widths (five layers of 3840, four causal sliding layers of 2,048 and a
/// full one, 32 query and 8 key heads of 128), a block of sixteen, conditioned on the target's layers 1, 10, 19, 27, 36
/// and 45 of 48, the target's embedding and head. The repository publishes no card and names no licence (z-lab's 31B
/// drafter is Apache-2.0), so the entry states none.
const ZLAB_GEMMA4_12B: DrafterEntry = DrafterEntry {
    id: "zlab-gemma-4-12b-it-dflash",
    kind: DrafterKind::DFlash,
    target: TargetMatch {
        architecture: "gemma4",
        vocabularies: &[GEMMA4_VOCABULARY],
        classes: &[GEMMA4_12B_Q4_0],
        lineages: &["google/gemma-4-12B-it", "google/gemma-4-12B"],
    },
    repository: "z-lab/gemma4-12B-it-DFlash",
    revision: "541d351de6dc9cd698fc348612bd5cdf03c636d0",
    license: "NOASSERTION",
    files: &[
        PinnedFile {
            path: "config.json",
            bytes: 1_130,
            sha256: "2af84de3a8ffc5766640494a5fe4144657b8b75363809be108650682b0e8a13c",
        },
        PinnedFile {
            path: "model.safetensors",
            bytes: 1_455_000_120,
            sha256: "8b32507dcff3ca4c1bbbb6c1cca7d17749bbf394480024e505228b6ed40afa02",
        },
    ],
};

/// The `Q4_K_M` GGUF of Qwen4 35B-A3B (`qwen4exp`, the routed stream profile, 40 layers of 2,048).
const QWEN4_35B_A3B_Q4K: DraftClass = DraftClass {
    kind: Kind::RoutedStream,
    bulk: Encoding::Q4K,
    decoder_layers: 40,
    hidden: 2048,
};

/// An MLX affine release of Qwen4 35B-A3B (the `oQ4e` release with its MTP head): the release door keeps each matrix's
/// code words as `I32` tensors, the bulk of the file, as [`GEMMA4_31B_MLX`]'s.
const QWEN4_35B_A3B_MLX: DraftClass = DraftClass {
    bulk: Encoding::I32,
    ..QWEN4_35B_A3B_Q4K
};

/// The vocabulary digest of an MLX release of Qwen4 35B-A3B: its `tiktoken.model` written by the release door as
/// `tokenizer.ggml.*` arrays (the Qwen 3.5 ids, no merges), so not the GGUF's [`QWEN35_VOCABULARY`].
const QWEN4_RELEASE_VOCABULARY: &str =
    "b3c50415d2596e0438f83b82e23a8e7082fc549c1feff26ff8995c430df17c9b";

/// **RadixArk's DFlash 2 drafter for Qwen4 35B-A3B**: its target ids name layers 19 to 35, each tap the attention read of
/// the layer after it (the last, 36, inside the class's 40). The GGUF names itself `Qwen4-35B-A3B` and declares no base;
/// a fine-tune names the hub repository as its base. Its vocabulary is the Qwen 3.5 one.
const RADIXARK_QWEN4_35B_A3B: DrafterEntry = DrafterEntry {
    id: "radixark-qwen4-35b-a3b-dflash2",
    kind: DrafterKind::DFlash,
    target: TargetMatch {
        architecture: "qwen4exp",
        vocabularies: &[QWEN35_VOCABULARY, QWEN4_RELEASE_VOCABULARY],
        classes: &[QWEN4_35B_A3B_Q4K, QWEN4_35B_A3B_MLX],
        lineages: &["Qwen/Qwen4-35B-A3B", "Qwen4-35B-A3B"],
    },
    repository: "RadixArk/Qwen4-35B-A3B-Dflash2",
    revision: "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
    license: "Apache-2.0",
    files: &[
        PinnedFile {
            path: "config.json",
            bytes: 2_072,
            sha256: "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
        },
        PinnedFile {
            path: "model.safetensors",
            bytes: 790_326_352,
            sha256: "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
        },
    ],
};

/// A `Q4_K` GGUF of Muse Glimmer 1.5 30B (`muse-glimmer`, 52 layers of 6,656, every matrix `Q4_K`): Meta's INT4 release
/// and unsloth's `UD-Q4_K_XL`.
const MUSE_GLIMMER_30B_Q4K: DraftClass = DraftClass {
    kind: Kind::MuseGlimmerText,
    bulk: Encoding::Q4K,
    decoder_layers: 52,
    hidden: 6656,
};

/// The vocabulary of Muse Glimmer 1.5 (the `inkling2` tokens and merges).
const MUSE_GLIMMER_VOCABULARY: &str =
    "8a714a963992603463dcac3bfad25088ad5c95692a13ba01a2043bf11613ef1c";

/// The target of both Muse Glimmer drafters: Meta's INT4 release and unsloth's `UD-Q4_K_XL`, by their names or a base.
const MUSE_GLIMMER_30B_TARGET: TargetMatch = TargetMatch {
    architecture: "muse-glimmer",
    vocabularies: &[MUSE_GLIMMER_VOCABULARY],
    classes: &[MUSE_GLIMMER_30B_Q4K],
    lineages: &[
        "meta-models/Muse-Glimmer-1.5-30B",
        "Muse-Glimmer-1.5-30B",
        "Muse-Glimmer-1.5",
    ],
};

/// **Meta's INT4 DFlash 2 drafter for Muse Glimmer 1.5 30B, as its GGUF**: the INT4 assistant's codes and scales as `Q4_K`
/// (`evidence/TF-P02-141/gb10-muse-glimmer-skeleton-20261219.md`, section 3), the BF16 assistant's shape; its
/// `dflash.target_layers` `[2, 14, 26, 38, 50]` count from one, the assistant's layers 1, 13, 25, 37 and 49. The hub
/// listed the file at the target release's commit on 2026-12-19 (`x-linked-size` and `x-linked-etag` equal to the pin).
const META_MUSE_GLIMMER_30B_INT4: DrafterEntry = DrafterEntry {
    id: "meta-muse-glimmer-1.5-30b-dflash2-int4-q4k",
    kind: DrafterKind::DFlash,
    target: MUSE_GLIMMER_30B_TARGET,
    repository: "meta-models/Muse-Glimmer-1.5-30B-GGUF",
    revision: "916bf4e6737f6e99751310a7d4c569f21da516aa",
    license: "Apache-2.0",
    files: &[PinnedFile {
        path: "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        bytes: 1_883_980_192,
        sha256: "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2",
    }],
};

/// **Meta's DFlash 2 assistant for Muse Glimmer 1.5 30B**: its target ids name layers 1, 13, 25, 37 and 49 (the GGUF
/// export's `dflash.target_layers` are the same layers counted from one). Meta's GGUF names itself
/// `Muse Glimmer 1.5 30B INT4 (Q4_K)` with the basename `Muse-Glimmer-1.5`, unsloth's `Muse-Glimmer-1.5-30B`; neither
/// declares a base, and a fine-tune names the hub repository as its base.
const META_MUSE_GLIMMER_30B: DrafterEntry = DrafterEntry {
    id: "meta-muse-glimmer-1.5-30b-dflash2",
    kind: DrafterKind::DFlash,
    target: MUSE_GLIMMER_30B_TARGET,
    repository: "meta-models/Muse-Glimmer-1.5-30B-assistant",
    revision: "f8417c127ef82fd30337acd210ea2a89c9f9f65c",
    license: "Apache-2.0",
    files: &[
        PinnedFile {
            path: "config.json",
            bytes: 1_173,
            sha256: "95cc5118840ab82671bce4f68b05d670b27794a1c7eedc4fdfe15e39a404f92c",
        },
        PinnedFile {
            path: "model.safetensors",
            bytes: 5_544_328_424,
            sha256: "8efd4ed1bdafd9f0b606a58a5c6d7fe36ae56cc0b64989140a0c5f1a8cbeecfa",
        },
    ],
};

const SPEAKLEASH_BIELIK_MINITRON_7B: DrafterEntry = DrafterEntry {
    id: "speakleash-bielik-minitron-7b-v3.0-dflash",
    kind: DrafterKind::DFlash,
    target: TargetMatch {
        architecture: "llama",
        vocabularies: &["81a19905d6b04a04b7bf1f4d163bcbb705929fb2cf95dc21e84573fd90289d96"],
        classes: &[DraftClass {
            kind: Kind::DenseNative,
            bulk: Encoding::Q4K,
            decoder_layers: 40,
            hidden: 4096,
        }],
        lineages: &[
            "speakleash/minitron-Bielik-7B-v3.0-Instruct",
            "minitron-Bielik-7B-v3.0",
        ],
    },
    repository: "speakleash/Bielik-Minitron-7B-v3.0-DFlash",
    revision: "36ac8a321a25ef3e522f1205db137204e78109d6",
    license: "Apache-2.0",
    files: &[
        PinnedFile {
            path: "config.json",
            bytes: 1_004,
            sha256: "3bccab7166d7a83edbb46fab9dbd963a6310a4fd89f3371c7c03dde466927605",
        },
        PinnedFile {
            path: "model.safetensors",
            bytes: 1_971_429_984,
            sha256: "f1cb5d90f0a7d3538bf624a25786267bf217f42d8c3c387a190bff2a67a22593",
        },
    ],
};

const SPEAKLEASH_BIELIK_11B: DrafterEntry = DrafterEntry {
    id: "speakleash-bielik-11b-v3.0-dflash",
    kind: DrafterKind::DFlash,
    target: TargetMatch {
        architecture: "llama",
        vocabularies: &["669b6a6a9bf9fcec5fb94f73cd45f3fcdec6b2929dfdf32840266300f0daa24a"],
        classes: &[DraftClass {
            kind: Kind::DenseNative,
            bulk: Encoding::Q4K,
            decoder_layers: 50,
            hidden: 4096,
        }],
        lineages: &[
            "speakleash/Bielik-11B-v3-Base-20250730",
            "speakleash/Bielik-11B-v3.0-Instruct",
            "Bielik-11B-v3.0",
        ],
    },
    repository: "speakleash/Bielik-11B-v3.0-DFlash",
    revision: "f7833c78bb9b15a617959bf691e662d31ebc6c93",
    license: "Apache-2.0",
    files: &[
        PinnedFile {
            path: "config.json",
            bytes: 1_004,
            sha256: "aa872928da2557c315c5c48234d40ae4d9f1dab03dc564d4cf707342b970e5c3",
        },
        PinnedFile {
            path: "model.safetensors",
            bytes: 2_348_917_352,
            sha256: "425db244e9c60ead4524a91a0fea5b5e53b7449aed3e31fccddb368a87738c8b",
        },
    ],
};

const MIRAI_QWEN38_27B: DrafterEntry = DrafterEntry {
    id: "mirai-qwen3.8-27b-dflash2",
    kind: DrafterKind::DFlash,
    target: TargetMatch {
        architecture: "qwen35",
        vocabularies: &[QWEN35_VOCABULARY],
        classes: QWEN38_27B_CONVERSIONS,
        lineages: QWEN38_27B_LINEAGES,
    },
    repository: "trymirai/Qwen3.8-27B-M",
    revision: "8b878f57094a616c0ea4c214fe774af0cbfb4353",
    license: "Apache-2.0",
    files: &[
        PinnedFile {
            path: "speculator/config.json",
            bytes: 16_395,
            sha256: "7f0c522b423d2b9f1d5e003fcc165b5073aaac471f8e5299290bb17ddbec5858",
        },
        PinnedFile {
            path: "speculator/model.safetensors",
            bytes: 1_032_178_224,
            sha256: "6dc095b54b82be959f1c087136284e5df8322b661410df1a51f5395e26e89eeb",
        },
        PinnedFile {
            path: "speculator/shapes.json",
            bytes: 959,
            sha256: "6797422a8ea193baae615bff23543133fe8e4d06c2a79e0ddc6b21e42ddb93fb",
        },
    ],
};

/// **Mirai's speculator for the stock Qwen 3.8 27B Q4_K_M file** (TF-P02-096 S4b): the same pinned
/// files as [`MIRAI_QWEN38_27B`] under another target identity. It is last in the catalogue, after
/// the stock file's own MTP head, so the head stays that file's default and this entry is chosen
/// by `--drafter-id mirai-qwen3.8-27b-dflash2-stock` alone. Measured on the Apple GPU against a
/// thinking-mode target it accepts about as much as the head does (evidence/TF-P02-096/s4b-dflash).
const MIRAI_QWEN38_27B_STOCK: DrafterEntry = DrafterEntry {
    id: "mirai-qwen3.8-27b-dflash2-stock",
    target: TargetMatch {
        classes: &[QWEN38_27B_STOCK],
        ..MIRAI_QWEN38_27B.target
    },
    ..MIRAI_QWEN38_27B
};

/// **Inco's DFlash 2 drafter for the stock Qwen 3.8 27B Q4_K_M file** (TF-P02-096 S4b): the same
/// pinned files as [`INCOAI_QWEN38_27B_FP8`] under the stock target identity, after the stock
/// file's own MTP head (chosen by `--drafter-id incoai-qwen3.8-27b-dflash2-fp8-stock`).
const INCOAI_QWEN38_27B_FP8_STOCK: DrafterEntry = DrafterEntry {
    id: "incoai-qwen3.8-27b-dflash2-fp8-stock",
    target: TargetMatch {
        classes: &[QWEN38_27B_STOCK],
        ..INCOAI_QWEN38_27B_FP8.target
    },
    ..INCOAI_QWEN38_27B_FP8
};

/// **The reference DFlash 2 drafter for Qwen 3.8 27B, trained against the base model**
/// (`z-lab/Qwen3.8-27B-DFlash2`, Apache-2.0, BF16, resolved 2026-10-19; TF-P02-096 S4b), pinned for the
/// stock Q4_K_M file. Chosen by `--drafter-id zlab-qwen3.8-27b-dflash2-stock`.
const ZLAB_QWEN38_27B_STOCK: DrafterEntry = DrafterEntry {
    id: "zlab-qwen3.8-27b-dflash2-stock",
    kind: DrafterKind::DFlash,
    target: TargetMatch {
        architecture: "qwen35",
        vocabularies: &[QWEN35_VOCABULARY],
        classes: &[QWEN38_27B_STOCK],
        lineages: QWEN38_27B_LINEAGES,
    },
    repository: "z-lab/Qwen3.8-27B-DFlash2",
    revision: "50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
    license: "Apache-2.0",
    files: &[
        PinnedFile {
            path: "config.json",
            bytes: 1_239,
            sha256: "873e3556509b0da06e29654ba00d4944888d4b5e8a33afde25f7eb27d321e980",
        },
        PinnedFile {
            path: "model.safetensors",
            bytes: 3_848_817_896,
            sha256: "67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c",
        },
    ],
};

const INCOAI_QWEN38_27B_FP8: DrafterEntry = DrafterEntry {
    id: "incoai-qwen3.8-27b-dflash2-fp8",
    kind: DrafterKind::DFlash,
    target: TargetMatch {
        architecture: "qwen35",
        vocabularies: &[QWEN35_VOCABULARY],
        classes: QWEN38_27B_CONVERSIONS,
        lineages: QWEN38_27B_LINEAGES,
    },
    repository: "tcclaviger/Qwen3.8-27B-DFlash2-FP8",
    revision: "f02593d0ea2e3b7eedbb831fb26f465b1e6238bb",
    license: "Apache-2.0",
    files: &[
        PinnedFile {
            path: "config.json",
            bytes: 3_256,
            sha256: "5b5668a00b26aaebd88c7e3d961f7d1cdef025867fee158dfccb84f29fd8caec",
        },
        PinnedFile {
            path: "model.safetensors",
            bytes: 2_118_882_784,
            sha256: "7dbb99a8d0120f502e66b256aa7c0866d933ceeee4a02463d9db591811e8404e",
        },
    ],
};

const TENCENT_QWEN38_27B_DSPINE: DrafterEntry = DrafterEntry {
    id: "tencent-qwen3.8-27b-dspine-b16",
    kind: DrafterKind::DSpine,
    target: TargetMatch {
        architecture: "qwen35",
        vocabularies: &[QWEN35_VOCABULARY],
        classes: &[QWEN38_27B_MIXED, QWEN38_27B_MXFP4],
        lineages: QWEN38_27B_LINEAGES,
    },
    repository: "tencent/Qwen3.8-27B-DSpine-b16",
    revision: "ea909c0f5fab8865f9e14600334f55f7ce47308f",
    license: "Apache-2.0",
    files: &[
        PinnedFile {
            path: "config.json",
            bytes: 2_302,
            sha256: "c2aa9e3ff22766ea7df0fa5b5f5f7d2035ae722671c6b7eb58b65578705e6815",
        },
        PinnedFile {
            path: "model.safetensors",
            bytes: 4_051_831_880,
            sha256: "ac90f1df842ea66b23e4224f3e86624add547526f689ffe9e9c6b7a5937116b1",
        },
    ],
};

/// **Tencent's DSpine drafter for the stock Qwen 3.8 27B Q4_K_M file** (TF-P02-104, Apple port slice
/// A0): the same pinned files as [`TENCENT_QWEN38_27B_DSPINE`] under the stock target identity, last in
/// the catalogue, chosen by `--drafter-id tencent-qwen3.8-27b-dspine-b16-stock` alone. Acceptance on
/// that file's own residuals: `evidence/TF-P02-104/apple-dspine-a1-acceptance-20261109.md`.
const TENCENT_QWEN38_27B_DSPINE_STOCK: DrafterEntry = DrafterEntry {
    id: "tencent-qwen3.8-27b-dspine-b16-stock",
    target: TargetMatch {
        classes: &[QWEN38_27B_STOCK],
        ..TENCENT_QWEN38_27B_DSPINE.target
    },
    ..TENCENT_QWEN38_27B_DSPINE
};

/// The vocabulary of every NemoChonk Nano file (tokens and merges), its MTP sidecars' among them.
const NEMOCHONK_VOCABULARY: &str =
    "2fc8d80c260b029acb031b49ba5c9d76eeb332476f0cee891ee7bb5fb41f5fa0";

/// A NemoChonk Nano file whose bytes are most in `bulk`, one of the types its experts come in.
const fn nemochonk_nano(bulk: Encoding) -> DraftClass {
    DraftClass {
        kind: Kind::NemoChonkNano,
        bulk,
        decoder_layers: 40,
        hidden: 3072,
    }
}

/// Every quantization of the model: the head is the model's own, whatever its target's experts are stored in.
const NEMOCHONK_NANO: TargetMatch = TargetMatch {
    architecture: "nemochonk",
    vocabularies: &[NEMOCHONK_VOCABULARY],
    classes: &[
        nemochonk_nano(Encoding::Mxfp4),
        nemochonk_nano(Encoding::Iq3S),
        nemochonk_nano(Encoding::Iq3Xxs),
        nemochonk_nano(Encoding::Iq2S),
        nemochonk_nano(Encoding::Iq2Xs),
        nemochonk_nano(Encoding::Iq2Xxs),
        nemochonk_nano(Encoding::Iq1S),
    ],
    lineages: &[
        "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "NemoChonk-Nano-95B-A7B-Preview",
    ],
};

/// A second execution profile of the same authenticated files. Selection
/// is explicit, and the original files occupy a single cache directory.
const TLWU_NEMOCHONK_AFFINE: DrafterEntry = DrafterEntry {
    id: "tlwu-nemochonk-nano-dflash2-af4g64",
    ..TLWU_NEMOCHONK_DFLASH
};

/// What the model's publisher and both repositories name its licence.
const NEMOCHONK_LICENSE: &str = "LicenseRef-mistral-5-ecosystem-open-weight-license";

/// The original causal Nano DFlash2 source, with normalized mixer inputs.
/// Its files and projections are independent of the TensorFold drafter.
pub const TLWU_NEMOCHONK_DFLASH: DrafterEntry = DrafterEntry {
    id: "tlwu-nemochonk-nano-dflash2",
    kind: DrafterKind::DFlash,
    target: TargetMatch {
        classes: &[nemochonk_nano(Encoding::Mxfp4)],
        ..NEMOCHONK_NANO
    },
    repository: "tlwu/NemoChonk-Nano-95B-A7B-DFlash2",
    revision: "9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6",
    license: NEMOCHONK_LICENSE,
    files: &[
        PinnedFile {
            path: "config.json",
            bytes: 1_234,
            sha256: "4503db6fc925dc2df52ffd43067e93304b526c1e0c46a9d72ca1ab7c77bba2d3",
        },
        PinnedFile {
            path: "model.safetensors",
            bytes: 1_119_685_744,
            sha256: "928390b772c95b052c76b27d497ac7e5ba568f4556c11dc439517a38f58bcf53",
        },
    ],
};

const RELEASE_NEMOCHONK_NANO_MTP: DrafterEntry = DrafterEntry {
    id: "nemochonk-nano-mtp",
    kind: DrafterKind::Mtp,
    target: TargetMatch {
        architecture: "nemochonk",
        vocabularies: &[],
        classes: &[nemochonk_nano(Encoding::Mxfp4)],
        lineages: &[],
    },
    repository: "",
    revision: "",
    license: NEMOCHONK_LICENSE,
    files: &[],
};

const GGML_ORG_NEMOCHONK_NANO_MTP: DrafterEntry = DrafterEntry {
    id: "ggml-org-nemochonk-nano-mtp",
    kind: DrafterKind::Mtp,
    target: NEMOCHONK_NANO,
    repository: "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF",
    revision: "f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b",
    license: NEMOCHONK_LICENSE,
    files: &[PinnedFile {
        path: "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
        bytes: 3_530_462_432,
        sha256: "36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19",
    }],
};

const UNSLOTH_NEMOCHONK_NANO_MTP_Q8_0: DrafterEntry = DrafterEntry {
    id: "unsloth-nemochonk-nano-mtp-q8_0",
    repository: "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
    revision: "230bd63684ec5070de38c6feecec8ce2767de429",
    files: &[PinnedFile {
        path: "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
        bytes: 3_530_492_736,
        sha256: "634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce",
    }],
    ..GGML_ORG_NEMOCHONK_NANO_MTP
};

const UNSLOTH_NEMOCHONK_NANO_MTP_BF16: DrafterEntry = DrafterEntry {
    id: "unsloth-nemochonk-nano-mtp-bf16",
    files: &[PinnedFile {
        path: "mtp/mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf",
        bytes: 5_113_063_712,
        sha256: "fd94a3c4b2356cc464654dba3e5be4dce522ee69fc35f9d073be4e8e92fc0869",
    }],
    ..UNSLOTH_NEMOCHONK_NANO_MTP_Q8_0
};

const MTP_QWEN38_27B_STOCK: DrafterEntry = DrafterEntry {
    id: "mtp-qwen38-27b",
    kind: DrafterKind::Mtp,
    target: TargetMatch {
        architecture: "qwen35",
        vocabularies: &[],
        classes: &[QWEN38_27B_STOCK],
        lineages: &[],
    },
    repository: "",
    revision: "",
    license: "target-file",
    files: &[],
};

/// **The catalogue entry named `id`**, the operator's explicit choice among the entries that
/// draft for one target.
#[must_use]
pub fn drafter_by_id(
    catalogue: &'static [DrafterEntry],
    id: &str,
) -> Option<&'static DrafterEntry> {
    catalogue.iter().find(|entry| entry.id == id)
}

/// The largest single file an entry may pin: 64 GiB.
pub const MAX_PINNED_FILE_BYTES: u64 = 64 << 30;

/// The extensions an entry may download: data only.
pub const ALLOWED_EXTENSIONS: &[&str] = &["safetensors", "gguf", "json"];

/// Why an entry or a fetch was refused.
#[derive(Debug)]
pub enum DrafterError {
    /// The entry itself is malformed.
    Entry {
        id: &'static str,
        reason: &'static str,
    },
    /// The destination path already exists (a directory, a file or a symlink); a drafter is fetched
    /// only into a directory this fetch creates.
    DestinationExists(PathBuf),
    /// A downloaded file is not the length the entry pins.
    Length {
        path: &'static str,
        expected: u64,
        found: u64,
    },
    /// A downloaded file's SHA-256 is not the one the entry pins.
    Digest {
        path: &'static str,
        expected: &'static str,
        found: String,
    },
    /// Downloads are switched off (`--no-download`); the text names what was refused.
    DownloadsOff(String),
    Io(io::Error),
}

impl fmt::Display for DrafterError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Entry { id, reason } => write!(formatter, "drafter entry {id}: {reason}"),
            Self::DestinationExists(path) => write!(
                formatter,
                "{} already exists; a drafter is fetched only into a directory the fetch creates",
                path.display()
            ),
            Self::Length {
                path,
                expected,
                found,
            } => write!(
                formatter,
                "{path} is {found} bytes where the catalogue pins {expected}"
            ),
            Self::Digest {
                path,
                expected,
                found,
            } => write!(
                formatter,
                "{path} has SHA-256 {found} where the catalogue pins {expected}"
            ),
            Self::DownloadsOff(text) => formatter.write_str(text),
            Self::Io(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for DrafterError {}

impl From<io::Error> for DrafterError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

fn is_lower_hex(text: &str, digits: usize) -> bool {
    text.len() == digits
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_name_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && !segment.starts_with('.')
        && segment
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

impl DrafterEntry {
    /// Whether the entry's weights are files to download. An MTP head that names none is cut from the target's own file.
    #[must_use]
    pub const fn pins_files(&self) -> bool {
        !(matches!(self.kind, DrafterKind::Mtp) && self.files.is_empty())
    }

    /// Checks the entry's shape: an exact commit, a plain `owner/name`, and files that are data,
    /// with safe relative names, nonzero bounded lengths and well-formed digests, none twice.
    pub fn admit(&self) -> Result<(), DrafterError> {
        let refuse = |reason| {
            Err(DrafterError::Entry {
                id: self.id,
                reason,
            })
        };
        if !is_name_segment(self.id) {
            return refuse("its id is not a plain name");
        }
        if !self.pins_files() {
            // The weights are the target file's own: no repository, no commit, no download.
            if !self.repository.is_empty() || !self.revision.is_empty() || !self.files.is_empty() {
                return refuse(
                    "an entry built from its target names no repository, revision or file",
                );
            }
            if self.target.classes.is_empty() {
                return refuse("an entry built from its target names the classes it drafts for");
            }
            if !self.target.vocabularies.is_empty() || !self.target.lineages.is_empty() {
                return refuse(
                    "an entry built from its target reads the target's own head, whatever its vocabulary",
                );
            }
            return Ok(());
        }
        if self.target.vocabularies.is_empty()
            || !self
                .target
                .vocabularies
                .iter()
                .all(|digest| is_lower_hex(digest, 64))
        {
            return refuse("its target vocabulary is not a 64-digit SHA-256");
        }
        if self.target.classes.is_empty() || self.target.lineages.is_empty() {
            return refuse("it names no target class or no lineage it drafts for");
        }
        if !is_lower_hex(self.revision, 40) {
            return refuse("its revision is not an exact 40-digit commit");
        }
        let mut parts = self.repository.split('/');
        let (Some(owner), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
            return refuse("its repository is not owner/name");
        };
        if !is_name_segment(owner) || !is_name_segment(name) {
            return refuse("its repository is not owner/name");
        }
        if self.files.is_empty() {
            return refuse("it pins no file");
        }
        for (index, file) in self.files.iter().enumerate() {
            if !file.path.split('/').all(is_name_segment) {
                return refuse("a file path is not a plain relative path");
            }
            let extension = file.path.rsplit_once('.').map(|(_, extension)| extension);
            if !extension.is_some_and(|extension| ALLOWED_EXTENSIONS.contains(&extension)) {
                return refuse("a file is not .safetensors, .gguf or .json");
            }
            if file.bytes == 0 || file.bytes > MAX_PINNED_FILE_BYTES {
                return refuse("a file length is zero or past the bound");
            }
            if !is_lower_hex(file.sha256, 64) {
                return refuse("a file digest is not 64 lowercase hexadecimal digits");
            }
            if self.files.get(..index).is_some_and(|before| {
                before
                    .iter()
                    .any(|other| other.path.eq_ignore_ascii_case(file.path))
            }) {
                return refuse("a file is pinned twice (compared case-insensitively)");
            }
        }
        Ok(())
    }

    /// The download address of one of this entry's files, at the pinned commit.
    #[must_use]
    pub fn url_of(&self, file: &PinnedFile) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repository, self.revision, file.path
        )
    }

    /// Whether this entry may be offered without an operator selecting it.
    #[must_use]
    pub fn drafts_for(&self, target: &DraftTarget) -> bool {
        self.requested_for(target, None)
    }

    /// One pinned source per cache key, even with separate draft compute profiles.
    #[must_use]
    pub fn source_id(&self) -> &'static str {
        if self == &TLWU_NEMOCHONK_AFFINE {
            NANO_MIXER_DFLASH
        } else {
            self.id
        }
    }

    /// Check a possible entry against the target, including an explicit-only
    /// choice. A backend preference is never an operator's request.
    #[must_use]
    pub fn requested_for(&self, target: &DraftTarget, choice: Option<&str>) -> bool {
        let mixer = match self.id {
            NANO_MIXER_DFLASH => Some(&TLWU_NEMOCHONK_DFLASH),
            NANO_MIXER_AFFINE if target.predicts => return false,
            NANO_MIXER_AFFINE => Some(&TLWU_NEMOCHONK_AFFINE),
            _ => None,
        };
        if let Some(expected) = mixer
            && (choice != Some(self.id) || self != expected)
        {
            return false;
        }
        let matched = &self.target;
        if !matched
            .architecture
            .eq_ignore_ascii_case(&target.architecture)
            || !matched.classes.contains(&target.class)
        {
            return false;
        }
        if !self.pins_files() {
            return target.predicts;
        }
        // Only a GGUF target can take an MTP sidecar, even when its vocabulary matches.
        if self.kind == DrafterKind::Mtp
            && target.class.kind == Kind::NemoChonkNano
            && target.predicts
        {
            return false;
        }
        let vocabulary: String = target
            .vocabulary
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        if !matched.vocabularies.contains(&vocabulary.as_str()) {
            return false;
        }
        if mixer.is_some() {
            // ADR-0070 §4. Only the release with its own prediction block can
            // omit its base name. A GGUF must positively identify the target.
            let lineage = &target.lineage;
            return (target.predicts || lineage.names_one_of(matched.lineages))
                && lineage
                    .base_models
                    .iter()
                    .chain(&lineage.names)
                    .all(|name| {
                        matched
                            .lineages
                            .iter()
                            .any(|known| known.eq_ignore_ascii_case(name))
                    });
        }
        target.lineage.names_one_of(matched.lineages)
    }
}

/// **The catalogue entries that draft for `target`**, in catalogue order.
#[must_use]
pub fn drafters_for(
    catalogue: &'static [DrafterEntry],
    target: &DraftTarget,
) -> Vec<&'static DrafterEntry> {
    catalogue
        .iter()
        .filter(|entry| entry.drafts_for(target))
        .collect()
}

/// How a file reaches the disk. The transport writes the body into `sink`, a file the caller
/// created exclusively, and nothing else; it refuses a body longer than `max_bytes` where it can
/// tell.
pub trait Transport {
    fn fetch(&mut self, url: &str, sink: &mut fs::File, max_bytes: u64) -> io::Result<()>;
}

/// Seconds `curl` may spend establishing a connection.
const CONNECT_TIMEOUT_SECONDS: &str = "30";
/// Seconds `curl` may spend on one whole file.
const MAX_TIME_SECONDS: &str = "21600";

/// The production transport: `curl`, HTTPS only, spawned with a fixed argument list and no shell,
/// its standard output the sink.
#[derive(Clone, Copy, Debug, Default)]
pub struct CurlTransport;

impl Transport for CurlTransport {
    fn fetch(&mut self, url: &str, sink: &mut fs::File, max_bytes: u64) -> io::Result<()> {
        if tenta_core_types::download::forbidden() {
            return Err(io::Error::other(tenta_core_types::download::refusal(url)));
        }
        let status = std::process::Command::new("curl")
            // `-q` must be the first argument: it keeps `~/.curlrc` from adding options.
            .arg("-q")
            .args([
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--connect-timeout",
                CONNECT_TIMEOUT_SECONDS,
                "--max-time",
                MAX_TIME_SECONDS,
                "--max-filesize",
            ])
            .arg(max_bytes.to_string())
            .arg("--")
            .arg(url)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::from(sink.try_clone()?))
            .status()?;
        if status.success() {
            Ok(())
        } else {
            Err(io::Error::other(format!("curl exited with {status}")))
        }
    }
}

/// The length and SHA-256 of a file, read in 1 MiB pieces.
pub fn digest_file(path: &Path) -> io::Result<(u64, String)> {
    digest_reader(&mut fs::File::open(path)?)
}

/// The length and SHA-256 of everything `reader` yields, read in 1 MiB pieces.
fn digest_reader(file: &mut impl Read) -> io::Result<(u64, String)> {
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1 << 20];
    let mut length = 0_u64;
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(buffer.get(..read).unwrap_or_default());
        length = length.saturating_add(read as u64);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        hex.push_str(&format!("{byte:02x}"));
    }
    Ok((length, hex))
}

/// Checks one file on disk against its pin.
pub fn verify_file(path: &Path, pinned: &PinnedFile) -> Result<(), DrafterError> {
    check_pin(digest_file(path)?, pinned)
}

fn check_pin((length, digest): (u64, String), pinned: &PinnedFile) -> Result<(), DrafterError> {
    if length != pinned.bytes {
        return Err(DrafterError::Length {
            path: pinned.path,
            expected: pinned.bytes,
            found: length,
        });
    }
    if digest != pinned.sha256 {
        return Err(DrafterError::Digest {
            path: pinned.path,
            expected: pinned.sha256,
            found: digest,
        });
    }
    Ok(())
}

/// Checks a directory a fetch filled: every pinned file present and matching.
pub fn verify(entry: &DrafterEntry, directory: &Path) -> Result<(), DrafterError> {
    entry.admit()?;
    for file in entry.files {
        verify_file(&directory.join(file.path), file)?;
    }
    Ok(())
}

/// `O_NOFOLLOW` where the platform's value is known; `O_EXCL` alone already refuses a symlink.
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
const O_NOFOLLOW: i32 = 0x20000;
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const O_NOFOLLOW: i32 = 0x8000;
#[cfg(target_os = "macos")]
const O_NOFOLLOW: i32 = 0x100;
#[cfg(not(any(
    all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "aarch64",
            target_arch = "arm"
        )
    ),
    target_os = "macos"
)))]
#[cfg_attr(not(unix), allow(dead_code))]
const O_NOFOLLOW: i32 = 0;

fn create_private_directory(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(path)
    }
    // Windows has no mode bits: the directory inherits its parent's ACL, owner-only in a profile.
    #[cfg(not(unix))]
    fs::DirBuilder::new().create(path)
}

/// Creates `path` for writing and reading back: exclusively, without following a symlink, 0600.
fn create_private_file(path: &Path) -> io::Result<fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW)
            .open(path)
    }
    // `create_new` refuses an existing name, a link included; the profile's ACL keeps it private.
    #[cfg(not(unix))]
    fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path)
}

/// **Downloads `entry` into `directory`**, a path that must not exist: the fetch creates it (mode
/// 0700, its missing parents aside) and refuses an existing path of any kind, a symlink to a
/// directory included. Every file is verified, from the open file the transport wrote, before it
/// takes its final name. Answers the directory. An entry that pins no file ([`DrafterEntry::pins_files`])
/// downloads nothing and creates nothing. On any failure the directory and everything in it
/// are removed, so a retry can use the same path.
pub fn fetch(
    entry: &DrafterEntry,
    directory: &Path,
    transport: &mut dyn Transport,
    downloads_off: bool,
) -> Result<PathBuf, DrafterError> {
    entry.admit()?;
    if !entry.pins_files() {
        // Nothing to download: no directory is created.
        return Ok(directory.to_path_buf());
    }
    if downloads_off {
        // Before the directory exists and before the transport is touched.
        return Err(DrafterError::DownloadsOff(
            tenta_core_types::download::refusal(&format!(
                "the pinned drafter {} ({}@{})",
                entry.id, entry.repository, entry.revision
            )),
        ));
    }
    if let Some(parent) = directory
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    match create_private_directory(directory) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            return Err(DrafterError::DestinationExists(directory.to_path_buf()));
        }
        Err(error) => return Err(error.into()),
    }
    match fetch_into(entry, directory, transport) {
        Ok(()) => Ok(directory.to_path_buf()),
        Err(error) => {
            // The directory is this fetch's own, created a moment ago; `remove_dir_all` does not
            // follow symlinks.
            let _removed = fs::remove_dir_all(directory);
            Err(error)
        }
    }
}

fn fetch_into(
    entry: &DrafterEntry,
    directory: &Path,
    transport: &mut dyn Transport,
) -> Result<(), DrafterError> {
    for file in entry.files {
        let target = directory.join(file.path);
        if let Some(parent) = target.parent().filter(|parent| *parent != directory) {
            // Each missing segment is created by this fetch with the same mode.
            let mut built = directory.to_path_buf();
            for segment in parent
                .strip_prefix(directory)
                .unwrap_or(parent)
                .components()
            {
                built.push(segment);
                match create_private_directory(&built) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                    Err(error) => return Err(error.into()),
                }
            }
        }
        let mut partial = target.clone().into_os_string();
        partial.push(".part");
        let partial = PathBuf::from(partial);
        let mut sink = create_private_file(&partial)?;
        transport.fetch(&entry.url_of(file), &mut sink, file.bytes)?;
        sink.seek(SeekFrom::Start(0))?;
        check_pin(digest_reader(&mut sink)?, file)?;
        drop(sink);
        fs::rename(&partial, &target)?;
    }
    Ok(())
}

#[cfg(test)]
mod drafter_tests {
    use super::*;
    use std::collections::BTreeMap;

    const BODY: &[u8] = b"not really a safetensors file";
    /// SHA-256 of [`BODY`], computed independently with `sha256sum`.
    const BODY_SHA256: &str = "3960fe6967e7a63aa2ccb8d28246b10b8cb0f27775d0f2847564246ad7da9510";

    fn entry(files: &'static [PinnedFile]) -> DrafterEntry {
        DrafterEntry {
            id: "test-dflash",
            kind: DrafterKind::DFlash,
            target: TargetMatch {
                architecture: "qwen35",
                vocabularies: &[QWEN35_VOCABULARY],
                classes: &[QWEN38_27B_MIXED],
                lineages: &["Qwen/Qwen3.8-27B"],
            },
            repository: "example/drafter",
            revision: "0123456789abcdef0123456789abcdef01234567",
            license: "Apache-2.0",
            files,
        }
    }

    struct Memory(BTreeMap<String, Vec<u8>>);

    impl Transport for Memory {
        fn fetch(&mut self, url: &str, sink: &mut fs::File, _max: u64) -> io::Result<()> {
            use std::io::Write;
            let body = self
                .0
                .get(url)
                .ok_or_else(|| io::Error::other("no such url"))?;
            sink.write_all(body)
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("tenta-drafter-{name}-{}", std::process::id()));
        let _cleared = fs::remove_dir_all(&directory);
        directory
    }

    #[test]
    fn the_shipped_catalogue_is_well_formed() {
        for entry in CATALOGUE {
            entry.admit().expect("a well-formed entry");
        }
    }

    #[test]
    fn the_body_digest_is_what_the_test_pins() {
        let directory = scratch("digest");
        fs::create_dir_all(&directory).expect("a scratch directory");
        let path = directory.join("body");
        fs::write(&path, BODY).expect("written");
        let (length, digest) = digest_file(&path).expect("read back");
        assert_eq!(length, BODY.len() as u64);
        assert_eq!(digest, BODY_SHA256);
        fs::remove_dir_all(&directory).expect("cleaned");
    }

    #[test]
    fn malformed_entries_are_refused() {
        const GOOD: &[PinnedFile] = &[PinnedFile {
            path: "model.safetensors",
            bytes: 29,
            sha256: BODY_SHA256,
        }];
        entry(GOOD).admit().expect("the good entry");
        let mut branch = entry(GOOD);
        branch.revision = "main";
        assert!(branch.admit().is_err(), "a branch name is not a pin");
        let mut slash = entry(GOOD);
        slash.repository = "a/b/c";
        assert!(slash.admit().is_err());
        for path in [
            "../x.safetensors",
            "run.py",
            "model.bin",
            ".hidden.json",
            "a//b.gguf",
        ] {
            let files: &'static [PinnedFile] = Box::leak(Box::new([PinnedFile {
                path,
                bytes: 29,
                sha256: BODY_SHA256,
            }]));
            assert!(entry(files).admit().is_err(), "{path} was admitted");
        }
        const UPPER: &[PinnedFile] = &[PinnedFile {
            path: "model.safetensors",
            bytes: 29,
            sha256: "3960FE6967E7A63AA2CCB8D28246B10B8CB0F27775D0F2847564246AD7DA9510",
        }];
        assert!(entry(UPPER).admit().is_err());
        const TWICE: &[PinnedFile] = &[
            PinnedFile {
                path: "a.json",
                bytes: 1,
                sha256: BODY_SHA256,
            },
            PinnedFile {
                path: "a.json",
                bytes: 1,
                sha256: BODY_SHA256,
            },
        ];
        assert!(entry(TWICE).admit().is_err());
    }

    #[test]
    fn a_fetch_verifies_every_byte_and_keeps_nothing_that_fails() {
        const FILES: &[PinnedFile] = &[PinnedFile {
            path: "model.safetensors",
            bytes: 29,
            sha256: BODY_SHA256,
        }];
        let pinned = entry(FILES);
        let url = pinned.url_of(&FILES[0]);
        assert_eq!(
            url,
            "https://huggingface.co/example/drafter/resolve/0123456789abcdef0123456789abcdef01234567/model.safetensors"
        );

        let good = scratch("good");
        let mut transport = Memory(BTreeMap::from([(url.clone(), BODY.to_vec())]));
        fetch(&pinned, &good, &mut transport, false).expect("a verified fetch");
        verify(&pinned, &good).expect("the directory verifies");
        // Fetching again into the same, now existing, directory is refused and leaves it alone.
        assert!(matches!(
            fetch(&pinned, &good, &mut transport, false),
            Err(DrafterError::DestinationExists(_))
        ));
        verify(&pinned, &good).expect("the refused fetch left the directory untouched");
        fs::remove_dir_all(&good).expect("cleaned");

        let tampered = scratch("tampered");
        let mut body = BODY.to_vec();
        body[0] ^= 1;
        let mut transport = Memory(BTreeMap::from([(url.clone(), body)]));
        assert!(matches!(
            fetch(&pinned, &tampered, &mut transport, false),
            Err(DrafterError::Digest { .. })
        ));
        assert!(
            !tampered.exists(),
            "a failed fetch left its directory behind, so a retry would be refused"
        );
        // The same path is usable again.
        let mut transport = Memory(BTreeMap::from([(url.clone(), BODY.to_vec())]));
        fetch(&pinned, &tampered, &mut transport, false).expect("the retry succeeds");
        fs::remove_dir_all(&tampered).expect("cleaned");

        let short = scratch("short");
        let mut transport = Memory(BTreeMap::from([(url, BODY[..10].to_vec())]));
        assert!(matches!(
            fetch(&pinned, &short, &mut transport, false),
            Err(DrafterError::Length { .. })
        ));
        assert!(!short.exists());
    }

    #[test]
    #[cfg(unix)]
    fn a_fetch_refuses_every_existing_destination_and_follows_no_symlink() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        const FILES: &[PinnedFile] = &[PinnedFile {
            path: "model.safetensors",
            bytes: 29,
            sha256: BODY_SHA256,
        }];
        let pinned = entry(FILES);
        let url = pinned.url_of(&FILES[0]);
        let mut transport = Memory(BTreeMap::from([(url, BODY.to_vec())]));

        // An existing empty directory, a file and a symlink to a directory are all refused.
        let root = scratch("existing");
        fs::create_dir_all(&root).expect("a scratch root");
        let empty = root.join("empty");
        fs::create_dir(&empty).expect("an empty directory");
        assert!(matches!(
            fetch(&pinned, &empty, &mut transport, false),
            Err(DrafterError::DestinationExists(_))
        ));
        let elsewhere = root.join("elsewhere");
        fs::create_dir(&elsewhere).expect("the symlink's target");
        let link = root.join("link");
        symlink(&elsewhere, &link).expect("a symlink");
        assert!(matches!(
            fetch(&pinned, &link, &mut transport, false),
            Err(DrafterError::DestinationExists(_))
        ));
        assert_eq!(fs::read_dir(&elsewhere).expect("listed").count(), 0);

        // The directory a fetch creates is private.
        let fresh = root.join("fresh");
        fetch(&pinned, &fresh, &mut transport, false).expect("a fetch");
        let mode = fs::metadata(&fresh).expect("metadata").permissions().mode();
        assert_eq!(mode & 0o777, 0o700);

        // A `.part` name already taken, as a symlink or as a file, is refused, not written through.
        let victim = root.join("victim");
        fs::write(&victim, b"keep").expect("a victim");
        let planted = root.join("planted.part");
        symlink(&victim, &planted).expect("a planted symlink");
        assert!(create_private_file(&planted).is_err());
        assert!(create_private_file(&victim).is_err());
        assert_eq!(fs::read(&victim).expect("read"), b"keep");
        fs::remove_dir_all(&root).expect("cleaned");
    }

    #[test]
    fn a_pinned_path_taken_twice_in_another_case_is_refused() {
        const FILES: &[PinnedFile] = &[
            PinnedFile {
                path: "Model.json",
                bytes: 1,
                sha256: BODY_SHA256,
            },
            PinnedFile {
                path: "model.JSON",
                bytes: 1,
                sha256: BODY_SHA256,
            },
        ];
        assert!(entry(FILES).admit().is_err());
    }

    /// The digest of the Qwen files' vocabulary, as a target reads it.
    fn qwen_vocabulary() -> [u8; 32] {
        let mut bytes = [0; 32];
        for (at, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&QWEN35_VOCABULARY[2 * at..2 * at + 2], 16).expect("hex");
        }
        bytes
    }

    /// A Qwen target of `class` naming `names` and declaring the base models `bases`.
    fn qwen(class: DraftClass, predicts: bool, names: &[&str], bases: &[&str]) -> DraftTarget {
        DraftTarget {
            architecture: "qwen35".to_owned(),
            vocabulary: qwen_vocabulary(),
            class,
            predicts,
            lineage: tenta_model_formats::Lineage {
                base_models: bases.iter().map(|base| (*base).to_owned()).collect(),
                names: names.iter().map(|name| (*name).to_owned()).collect(),
            },
        }
    }

    /// **z-lab's Gemma 4 31B drafter drafts for the 31B's QAT GGUF, its Quark MXFP4 release, its MLX releases and NVIDIA's
    /// ModelOpt NVFP4 release (bulk `BF16`), and its 12B drafter for the 12B's QAT GGUF alone** (the 12B and the 31B's
    /// headers as they read on 2026-12-07; a release names its base by its card).
    #[test]
    fn each_gemma4_drafter_drafts_for_its_own_classes_alone() {
        let mut vocabulary = [0; 32];
        for (at, byte) in vocabulary.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&GEMMA4_VOCABULARY[2 * at..2 * at + 2], 16).expect("hex");
        }
        let gemma = |class: DraftClass, base: &str| DraftTarget {
            architecture: "gemma4".to_owned(),
            vocabulary,
            class,
            predicts: false,
            lineage: tenta_model_formats::Lineage {
                base_models: vec![base.to_owned()],
                names: vec!["Hf".to_owned()],
            },
        };
        let ids = |target: &DraftTarget| -> Vec<&str> {
            drafters_for(CATALOGUE, target)
                .iter()
                .map(|entry| entry.id)
                .collect()
        };
        assert_eq!(
            ids(&gemma(GEMMA4_31B_Q4_0, "google/gemma-4-31B-it")),
            [ZLAB_GEMMA4_31B.id]
        );
        assert_eq!(
            ids(&gemma(GEMMA4_31B_MXFP4, "google/gemma-4-31B-it")),
            [ZLAB_GEMMA4_31B.id]
        );
        // the MLX affine releases (4-bit, 8-bit, QAT 4-bit) read their code words as `I32`
        assert_eq!(
            ids(&gemma(GEMMA4_31B_MLX, "google/gemma-4-31B-it")),
            [ZLAB_GEMMA4_31B.id]
        );
        // NVIDIA's ModelOpt NVFP4 release, whose `BF16` attention outweighs its NVFP4 feed-forward
        assert_eq!(
            ids(&gemma(GEMMA4_31B_BF16, "google/gemma-4-31B-it")),
            [ZLAB_GEMMA4_31B.id]
        );
        let twelve = DraftClass {
            decoder_layers: 48,
            hidden: 3840,
            ..GEMMA4_31B_Q4_0
        };
        assert_eq!(twelve, GEMMA4_12B_Q4_0);
        assert_eq!(
            ids(&gemma(twelve, "google/gemma-4-12B-it")),
            [ZLAB_GEMMA4_12B.id]
        );
        assert_eq!(
            ids(&gemma(twelve, "google/gemma-4-12B")),
            [ZLAB_GEMMA4_12B.id]
        );
        // the 31B's lineage on the 12B's shape, and the 12B's on the 31B's, are offered nothing
        assert!(ids(&gemma(twelve, "google/gemma-4-31B-it")).is_empty());
        assert!(ids(&gemma(GEMMA4_31B_Q4_0, "google/gemma-4-12B-it")).is_empty());
        // a 31B-shaped file of another lineage, or one naming none, is offered nothing
        assert!(ids(&gemma(GEMMA4_31B_Q4_0, "someone/other-31B")).is_empty());
        ZLAB_GEMMA4_31B.admit().expect("a well-formed entry");
        ZLAB_GEMMA4_12B.admit().expect("a well-formed entry");
        assert!(LISTED_BY_BACKEND.contains(&SERVING_GEMMA4_12B_DFLASH));
    }

    /// **Meta's two drafters draft for both Muse Glimmer 1.5 30B GGUFs and for nothing else, the INT4 GGUF first** (their
    /// headers as they read on 2026-12-19: `muse-glimmer`, no base, one vocabulary, 52 layers of 6,656; Meta's names
    /// `Muse Glimmer 1.5 30B INT4 (Q4_K)` and `Muse-Glimmer-1.5`, unsloth's `Muse-Glimmer-1.5-30B`).
    ///
    /// **Mutation caught:** another architecture, class, vocabulary or lineage matched, the BF16 assistant first (the
    /// default), or either entry left out of the listed ones.
    #[test]
    fn the_muse_glimmer_drafter_drafts_for_both_ggufs_alone() {
        let muse = |names: &[&str]| {
            let mut vocabulary = [0_u8; 32];
            for (at, byte) in vocabulary.iter_mut().enumerate() {
                *byte = u8::from_str_radix(&MUSE_GLIMMER_VOCABULARY[2 * at..2 * at + 2], 16)
                    .expect("hex");
            }
            DraftTarget {
                architecture: "muse-glimmer".to_owned(),
                vocabulary,
                class: MUSE_GLIMMER_30B_Q4K,
                predicts: false,
                lineage: tenta_model_formats::Lineage {
                    base_models: Vec::new(),
                    names: names.iter().map(|name| (*name).to_owned()).collect(),
                },
            }
        };
        let meta = muse(&["Muse Glimmer 1.5 30B INT4 (Q4_K)", "Muse-Glimmer-1.5"]);
        let both = [
            SERVING_MUSE_GLIMMER_DFLASH,
            SERVING_MUSE_GLIMMER_EXACT_DFLASH,
        ];
        assert_eq!(ids(&meta), both);
        assert_eq!(ids(&muse(&["Muse-Glimmer-1.5-30B"])), both);
        assert!(ids(&muse(&["Other-30B"])).is_empty());
        let mut wider = meta.clone();
        wider.class.decoder_layers = 60;
        assert!(ids(&wider).is_empty());
        let mut other = meta.clone();
        other.vocabulary[0] ^= 1;
        assert!(ids(&other).is_empty());
        other = meta.clone();
        other.architecture = "gemma4".to_owned();
        assert!(ids(&other).is_empty());
        assert!(LISTED_BY_BACKEND.contains(&SERVING_MUSE_GLIMMER_DFLASH));
        assert!(LISTED_BY_BACKEND.contains(&SERVING_MUSE_GLIMMER_EXACT_DFLASH));
        META_MUSE_GLIMMER_30B.admit().expect("a well-formed entry");
        META_MUSE_GLIMMER_30B_INT4
            .admit()
            .expect("a well-formed entry");
    }

    /// **RadixArk's drafter drafts for the Qwen4 35B-A3B `Q4_K_M` file and for nothing else** (its header as it reads on
    /// 2026-12-09: `qwen4exp`, `general.name` `Qwen4-35B-A3B`, no base, the Qwen 3.5 vocabulary, 40 layers of 2,048); its
    /// last tap, the attention read of layer 36, is a layer of every class it names.
    ///
    /// **Mutation caught:** another architecture, class or lineage matched, or the entry left out of the listed ones.
    #[test]
    fn the_qwen4_drafter_drafts_for_the_qwen4_file_alone() {
        let qwen4 = |class: DraftClass, names: &[&str]| DraftTarget {
            architecture: "qwen4exp".to_owned(),
            vocabulary: qwen_vocabulary(),
            class,
            predicts: false,
            lineage: tenta_model_formats::Lineage {
                base_models: Vec::new(),
                names: names.iter().map(|name| (*name).to_owned()).collect(),
            },
        };
        assert_eq!(
            ids(&qwen4(QWEN4_35B_A3B_Q4K, &["Qwen4-35B-A3B"])),
            [SERVING_QWEN4_DFLASH]
        );
        let wider = DraftClass {
            decoder_layers: 48,
            ..QWEN4_35B_A3B_Q4K
        };
        assert!(ids(&qwen4(wider, &["Qwen4-35B-A3B"])).is_empty());
        assert!(ids(&qwen4(QWEN4_35B_A3B_Q4K, &["Other-35B"])).is_empty());
        // the MLX release, as its door reads it: its own vocabulary digest, `I32` bulk, its base named, its MTP head
        let mut release = qwen4(QWEN4_35B_A3B_MLX, &[]);
        release.lineage.base_models = vec!["Qwen/Qwen4-35B-A3B".to_owned()];
        release.predicts = true;
        for (at, byte) in release.vocabulary.iter_mut().enumerate() {
            *byte =
                u8::from_str_radix(&QWEN4_RELEASE_VOCABULARY[2 * at..2 * at + 2], 16).expect("hex");
        }
        assert_eq!(ids(&release), [SERVING_QWEN4_DFLASH]);
        release.vocabulary[0] ^= 1;
        assert!(ids(&release).is_empty());
        let mut other = qwen4(QWEN4_35B_A3B_Q4K, &["Qwen4-35B-A3B"]);
        other.architecture = "qwen35".to_owned();
        assert!(ids(&other).is_empty());
        assert!(LISTED_BY_BACKEND.contains(&SERVING_QWEN4_DFLASH));
        assert!(
            RADIXARK_QWEN4_35B_A3B
                .target
                .classes
                .iter()
                .all(|class| class.decoder_layers > 35 + 1)
        );
        RADIXARK_QWEN4_35B_A3B.admit().expect("a well-formed entry");
    }

    /// The frozen mixed conversion as its header reads (`general.name` alone).
    fn mixed() -> DraftTarget {
        qwen(QWEN38_27B_MIXED, false, &["Qwen3.8-27B"], &[])
    }

    /// The stock llama.cpp file as its header reads.
    fn stock() -> DraftTarget {
        qwen(
            QWEN38_27B_STOCK,
            true,
            &["Qwen_Qwen3.8 27B", "Qwen_Qwen3.8"],
            &[],
        )
    }

    fn ids(target: &DraftTarget) -> Vec<&'static str> {
        drafters_for(CATALOGUE, target)
            .into_iter()
            .map(|entry| entry.id)
            .collect()
    }

    /// **A target is matched by what its file says of itself** (ADR-0070): its architecture (any case), its
    /// vocabulary, its class and its lineage, a declared base model before its own names; a renamed file says the
    /// same.
    #[test]
    fn a_target_is_matched_by_its_metadata() {
        const FILES: &[PinnedFile] = &[PinnedFile {
            path: "model.safetensors",
            bytes: 29,
            sha256: BODY_SHA256,
        }];
        let entry = entry(FILES);
        let fine_tune = qwen(
            QWEN38_27B_MIXED,
            false,
            &["Some-Lab Qwen3.8 27B Coder"],
            &["Qwen/Qwen3.8-27B"],
        );
        assert!(entry.drafts_for(&fine_tune));
        let shouting = DraftTarget {
            architecture: "QWEN35".to_owned(),
            ..fine_tune.clone()
        };
        assert!(entry.drafts_for(&shouting));
        // another class, another vocabulary, another architecture, another lineage: none
        let mut other = fine_tune.clone();
        other.class = QWEN38_27B_STOCK;
        assert!(!entry.drafts_for(&other));
        let mut other = fine_tune.clone();
        other.vocabulary[0] ^= 1;
        assert!(!entry.drafts_for(&other));
        let mut other = fine_tune.clone();
        other.architecture = "llama".to_owned();
        assert!(!entry.drafts_for(&other));
        let qwen36 = qwen(
            QWEN38_27B_MIXED,
            false,
            &["Qwen3.8-27B"],
            &["Qwen/Qwen3.6-27B"],
        );
        assert!(
            !entry.drafts_for(&qwen36),
            "a declared base model is read before the file's own name"
        );
        // a file that declares no base model is matched by its own name
        assert!(entry.drafts_for(&qwen(QWEN38_27B_MIXED, false, &["qwen/qwen3.8-27b"], &[])));
        assert!(!entry.drafts_for(&qwen(QWEN38_27B_MIXED, false, &[], &[])));
    }

    /// **The Qwen 3.6 NVFP4 file is offered no Qwen 3.8 drafter** (coordinator, 2026-12-04): one architecture,
    /// vocabulary and shape, but another class and another lineage; its prediction block is not the stock class
    /// the MTP planner reads, so it drafts with nothing, as before.
    #[test]
    fn the_qwen36_nvfp4_file_is_offered_no_qwen38_drafter() {
        let qwen36 = qwen(
            DraftClass {
                kind: Kind::Qwen36Nvfp4Mixed,
                bulk: Encoding::Nvfp4,
                decoder_layers: 64,
                hidden: 5120,
            },
            true,
            &["ThinkingCap Qwen3.6 27B NVFP4", "ThinkingCap-Qwen3.6"],
            &[],
        );
        assert!(ids(&qwen36).is_empty());
        // a Qwen 3.6 of the stock class still drafts with its own head, and with nothing of Qwen 3.8's
        let stock36 = qwen(
            QWEN38_27B_STOCK,
            true,
            &["Qwen3.6-27B"],
            &["Qwen/Qwen3.6-27B"],
        );
        assert_eq!(ids(&stock36), ["mtp-qwen38-27b"]);
    }

    #[test]
    fn the_frozen_qwen38_target_drafts_with_the_pinned_mirai_entry_and_bielik_with_its_dflash() {
        let entry = drafters_for(CATALOGUE, &mixed())[0];
        assert_eq!(entry.id, "mirai-qwen3.8-27b-dflash2");
        assert_eq!(
            entry.url_of(&entry.files[1]),
            "https://huggingface.co/trymirai/Qwen3.8-27B-M/resolve/\
             8b878f57094a616c0ea4c214fe774af0cbfb4353/speculator/model.safetensors"
        );
        let bielik = |vocabulary: &str, layers, names: &[&str], bases: &[&str]| {
            let mut digest = [0; 32];
            for (at, byte) in digest.iter_mut().enumerate() {
                *byte = u8::from_str_radix(&vocabulary[2 * at..2 * at + 2], 16).expect("hex");
            }
            DraftTarget {
                architecture: "llama".to_owned(),
                vocabulary: digest,
                class: DraftClass {
                    kind: Kind::DenseNative,
                    bulk: Encoding::Q4K,
                    decoder_layers: layers,
                    hidden: 4096,
                },
                predicts: false,
                lineage: tenta_model_formats::Lineage {
                    base_models: bases.iter().map(|base| (*base).to_owned()).collect(),
                    names: names.iter().map(|name| (*name).to_owned()).collect(),
                },
            }
        };
        assert_eq!(
            ids(&bielik(
                SPEAKLEASH_BIELIK_MINITRON_7B.target.vocabularies[0],
                40,
                &[
                    "minitron-Bielik-7B-v3.0-Instruct",
                    "minitron-Bielik-7B-v3.0"
                ],
                &[]
            )),
            ["speakleash-bielik-minitron-7b-v3.0-dflash"]
        );
        assert_eq!(
            ids(&bielik(
                SPEAKLEASH_BIELIK_11B.target.vocabularies[0],
                50,
                &["Bielik-11B-v3.0-Instruct", "Bielik-11B-v3.0"],
                &["speakleash/Bielik-11B-v3-Base-20250730"]
            )),
            ["speakleash-bielik-11b-v3.0-dflash"]
        );
    }

    /// **Mirai's drafter stays the one-stream default and Inco's FP8 one is chosen by its id**
    /// (TF-P02-095): both draft for the mixed Qwen 3.8 27B class, the first is what a `run` without a
    /// choice takes, and
    /// the second's pins are the hub's (`x-repo-commit`, `x-linked-etag`, `x-linked-size`).
    #[test]
    fn the_fp8_dflash2_entry_is_chosen_only_by_its_id() {
        assert_eq!(
            ids(&mixed()),
            [
                "mirai-qwen3.8-27b-dflash2",
                "incoai-qwen3.8-27b-dflash2-fp8",
                "tencent-qwen3.8-27b-dspine-b16"
            ]
        );
        let entry = drafter_by_id(CATALOGUE, "incoai-qwen3.8-27b-dflash2-fp8").expect("pinned");
        assert_eq!(
            entry.url_of(&entry.files[1]),
            "https://huggingface.co/tcclaviger/Qwen3.8-27B-DFlash2-FP8/resolve/\
             f02593d0ea2e3b7eedbb831fb26f465b1e6238bb/model.safetensors"
        );
        assert!(drafter_by_id(CATALOGUE, "no-such-drafter").is_none());
    }

    /// **The DSpine drafter is chosen by its id alone** (TF-P02-104): it drafts for the mixed and the
    /// MXFP4 classes, it and its stock twin are last among the Qwen entries, neither is a default of any
    /// command, and its pins are the hub's at the resolved commit (`x-linked-etag` of the weights,
    /// the computed SHA-256 of both); the twin pins the same files for the stock class
    /// alone, whose default stays its MTP head.
    #[test]
    fn the_dspine_entry_is_chosen_only_by_its_id() {
        let entry = drafter_by_id(CATALOGUE, "tencent-qwen3.8-27b-dspine-b16").expect("pinned");
        assert!(entry.admit().is_ok());
        let stock_twin =
            drafter_by_id(CATALOGUE, "tencent-qwen3.8-27b-dspine-b16-stock").expect("pinned");
        assert!(stock_twin.admit().is_ok());
        let dspine: Vec<&str> = CATALOGUE
            .iter()
            .filter(|listed| listed.kind == DrafterKind::DSpine)
            .map(|listed| listed.id)
            .collect();
        assert_eq!(dspine, [entry.id, stock_twin.id]);
        assert_ne!(SERVING_DEFAULT, entry.id);
        assert_ne!(SERVING_DEFAULT, stock_twin.id);
        assert_eq!(stock_twin.kind, DrafterKind::DSpine);
        assert_eq!(stock_twin.files, entry.files);
        assert_eq!(
            (stock_twin.repository, stock_twin.revision),
            (entry.repository, entry.revision)
        );
        assert_eq!(stock_twin.target.classes, [QWEN38_27B_STOCK]);
        assert_eq!(ids(&stock())[0], "mtp-qwen38-27b");
        for class in [QWEN38_27B_MIXED, QWEN38_27B_MXFP4] {
            let target = qwen(class, false, &["Qwen3.8-27B"], &[]);
            assert!(entry.drafts_for(&target), "{class:?}");
            assert_ne!(ids(&target)[0], entry.id);
        }
        assert_eq!(
            entry.url_of(&entry.files[1]),
            "https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16/resolve/\
             ea909c0f5fab8865f9e14600334f55f7ce47308f/model.safetensors"
        );
    }

    /// **`serve` defaults to DFlash 2 FP8 on both Qwen 3.8 27B conversions** (TF-P02-095 S10): the
    /// serving default is a pinned entry that drafts for the mixed and the MXFP4 classes, and it
    /// is not the catalogue's first, which one-stream commands keep.
    #[test]
    fn the_serving_default_is_dflash2_for_both_qwen38_files() {
        let entry = drafter_by_id(CATALOGUE, SERVING_DEFAULT).expect("pinned");
        assert_eq!(entry.id, "incoai-qwen3.8-27b-dflash2-fp8");
        for class in [QWEN38_27B_MIXED, QWEN38_27B_MXFP4] {
            assert!(
                entry.drafts_for(&qwen(class, false, &["Qwen3.8-27B"], &[])),
                "{class:?}"
            );
        }
        assert_ne!(
            CATALOGUE.first().map(|first| first.id),
            Some(SERVING_DEFAULT)
        );
    }

    /// **The stock Qwen 3.8 27B file drafts with its own MTP head first; every other
    /// class keeps the entry it had** (MTP slice S4a): the MTP entry pins no file, precedes every entry the stock
    /// class names (so `CATALOGUE.first()` and `SERVING_DEFAULT` are unchanged), and a stock-class file without its
    /// prediction block is offered no head.
    #[test]
    fn the_stock_file_drafts_with_its_mtp_head_and_the_other_files_are_unchanged() {
        let head = drafters_for(CATALOGUE, &stock())[0];
        assert_eq!(head.id, "mtp-qwen38-27b");
        assert_eq!(head.kind, DrafterKind::Mtp);
        assert!(head.files.is_empty());
        assert!(head.admit().is_ok());
        assert_eq!(head.kind.name(), "mtp");
        assert_eq!(
            CATALOGUE
                .iter()
                .position(|entry| entry.id == "mtp-qwen38-27b"),
            Some(2),
            "the head precedes every entry that names the stock class"
        );
        assert_ne!(SERVING_DEFAULT, head.id);
        let headless = DraftTarget {
            predicts: false,
            ..stock()
        };
        assert!(!head.drafts_for(&headless));
        for class in [QWEN38_27B_MIXED, QWEN38_27B_MXFP4] {
            let chosen = drafters_for(CATALOGUE, &qwen(class, false, &["Qwen3.8-27B"], &[]))[0];
            assert_eq!(chosen.kind, DrafterKind::DFlash, "{class:?}");
        }
        assert_eq!(
            CATALOGUE
                .iter()
                .filter(|entry| !entry.pins_files())
                .map(|entry| entry.id)
                .collect::<Vec<_>>(),
            ["mtp-qwen38-27b", EMBEDDED_NEMOCHONK_MTP]
        );
        assert!(drafter_by_id(CATALOGUE, "mtp-qwen38-27b").is_some());
    }

    /// **Every quantization of NemoChonk Nano drafts with the model's own head, ggml-org's sidecar first, and nothing else
    /// does**: the vocabulary of the published files is the entry's, each names the model by itself or by its base.
    ///
    /// **Mutation caught:** another architecture, class, vocabulary or lineage matched, Unsloth's file first, or an entry
    /// left out of the listed ones, so a backend that runs none would fetch it.
    #[test]
    fn only_a_written_mixer_id_can_match_the_original_unnamed_nano() {
        let entry = &TLWU_NEMOCHONK_DFLASH;
        assert_eq!(drafter_by_id(CATALOGUE, entry.id), Some(entry));
        assert!(LISTED_BY_BACKEND.contains(&entry.id));
        let target = DraftTarget {
            architecture: "nemochonk".to_owned(),
            class: nemochonk_nano(Encoding::Mxfp4),
            predicts: true,
            lineage: tenta_model_formats::Lineage::default(),
            vocabulary: std::array::from_fn(|i| {
                u8::from_str_radix(&NEMOCHONK_VOCABULARY[i * 2..i * 2 + 2], 16).expect("hex")
            }),
        };
        let explicit = |target: &DraftTarget| entry.requested_for(target, Some(entry.id));
        assert_eq!(ids(&target), [EMBEDDED_NEMOCHONK_MTP]);
        assert!(!entry.requested_for(&target, Some(EMBEDDED_NEMOCHONK_MTP)));
        assert!(!entry.requested_for(&target, None));
        assert!(explicit(&target));
        let mut named = target.clone();
        named
            .lineage
            .names
            .push(NEMOCHONK_NANO.lineages[1].to_owned());
        assert!(explicit(&named));
        assert!(!entry.drafts_for(&named));
        let mut gguf = target.clone();
        gguf.predicts = false;
        assert!(!explicit(&gguf));
        gguf.lineage = named.lineage.clone();
        let automatic = ids(&gguf);
        assert!(automatic.contains(&SERVING_NEMOCHONK_MTP));
        assert!(!automatic.contains(&entry.id));
        assert!(explicit(&gguf));
        assert!(!entry.requested_for(&gguf, None));
        let compact = drafter_by_id(CATALOGUE, NANO_MIXER_AFFINE).unwrap();
        assert_eq!(compact.source_id(), entry.id);
        assert!(LISTED_BY_BACKEND.contains(&compact.id));
        assert!(!automatic.contains(&compact.id));
        let affine = |t: &DraftTarget| compact.requested_for(t, Some(compact.id));
        assert!(!affine(&target));
        assert!(!affine(&named));
        assert!(affine(&gguf));
        assert!(!compact.requested_for(&gguf, Some(entry.id)));
        assert!(!compact.requested_for(&gguf, None));
        let mut fake = *compact;
        fake.revision = "wrong";
        assert!(!fake.requested_for(&gguf, Some(compact.id)));
        assert_eq!(fake.source_id(), fake.id);
        let mut forged = *entry;
        forged.files = &[];
        assert!(!forged.requested_for(&target, Some(entry.id)));
        for edit in [
            |t: &mut DraftTarget| t.architecture = "other".to_owned(),
            |t: &mut DraftTarget| t.vocabulary[31] ^= 1,
            |t: &mut DraftTarget| t.class.bulk = Encoding::Iq2Xxs,
            |t: &mut DraftTarget| t.class.decoder_layers -= 1,
            |t: &mut DraftTarget| t.class.hidden += 1,
            |t: &mut DraftTarget| t.lineage.base_models.push("other".to_owned()),
            |t: &mut DraftTarget| t.lineage.names.push("other".to_owned()),
        ] {
            for mut other in [named.clone(), gguf.clone()] {
                edit(&mut other);
                assert!(!explicit(&other));
                assert!(!affine(&other));
            }
        }
    }

    #[test]
    fn the_nemochonk_head_drafts_for_every_quantization_of_its_model_alone() {
        let nano = |bulk, base_models: &[&str], names: &[&str]| {
            let mut vocabulary = [0_u8; 32];
            for (at, byte) in vocabulary.iter_mut().enumerate() {
                *byte =
                    u8::from_str_radix(&NEMOCHONK_VOCABULARY[2 * at..2 * at + 2], 16).expect("hex");
            }
            let owned = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect();
            DraftTarget {
                architecture: "nemochonk".to_owned(),
                vocabulary,
                class: nemochonk_nano(bulk),
                predicts: false,
                lineage: tenta_model_formats::Lineage {
                    base_models: owned(base_models),
                    names: owned(names),
                },
            }
        };
        let every = [
            GGML_ORG_NEMOCHONK_NANO_MTP,
            UNSLOTH_NEMOCHONK_NANO_MTP_Q8_0,
            UNSLOTH_NEMOCHONK_NANO_MTP_BF16,
        ];
        let named = every.map(|entry| entry.id);
        assert_eq!(named[0], SERVING_NEMOCHONK_MTP);
        for entry in every {
            entry.admit().expect("a well-formed entry");
            assert!(entry.pins_files() && LISTED_BY_BACKEND.contains(&entry.id));
        }
        let released = nano(Encoding::Mxfp4, &[], &["NemoChonk-Nano-95B-A7B-Preview"]);
        assert_eq!(ids(&released), named);
        let mut embedded = released.clone();
        embedded.predicts = true;
        assert_eq!(ids(&embedded), [EMBEDDED_NEMOCHONK_MTP]);
        let head = RELEASE_NEMOCHONK_NANO_MTP;
        head.admit().expect("the original release has its own head");
        assert!(!head.pins_files() && LISTED_BY_BACKEND.contains(&head.id));
        embedded.vocabulary = [0; 32];
        embedded.lineage.names.clear();
        assert_eq!(ids(&embedded), [EMBEDDED_NEMOCHONK_MTP]);
        embedded.class.bulk = Encoding::Iq2Xxs;
        assert!(ids(&embedded).is_empty());
        let base = &["mistralai/NemoChonk-Nano-95B-A7B-Preview"];
        assert_eq!(ids(&nano(Encoding::Iq2Xxs, base, &["a fine-tune"])), named);
        assert!(ids(&nano(Encoding::Mxfp4, &[], &["another model"])).is_empty());
        assert!(ids(&nano(Encoding::Q4K, base, &[])).is_empty());
        let mut other = released.clone();
        other.vocabulary[0] ^= 1;
        assert!(ids(&other).is_empty());
        other = released.clone();
        other.architecture = "qwen35".to_owned();
        assert!(ids(&other).is_empty());
        other = released;
        other.class.decoder_layers = 41;
        assert!(ids(&other).is_empty());
    }

    /// **An entry built from its target pins nothing, and a fetch of it downloads nothing; one of any other kind that
    /// pins no file is refused.**
    #[test]
    fn an_entry_built_from_its_target_pins_nothing_and_fetches_nothing() {
        for kind in [DrafterKind::DFlash, DrafterKind::DSpine] {
            let mut empty = MTP_QWEN38_27B_STOCK;
            empty.kind = kind;
            assert!(empty.pins_files() && empty.admit().is_err());
        }
        let mut mtp = MTP_QWEN38_27B_STOCK;
        assert!(mtp.admit().is_ok());
        mtp.repository = "owner/name";
        assert!(mtp.admit().is_err());
        mtp.repository = "";
        mtp.target = TargetMatch {
            classes: &[],
            ..mtp.target
        };
        assert!(mtp.admit().is_err());

        struct Refusing;
        impl Transport for Refusing {
            fn fetch(&mut self, _url: &str, _sink: &mut fs::File, _max: u64) -> io::Result<()> {
                Err(io::Error::other("an MTP head must not be downloaded"))
            }
        }
        let directory = scratch("mtp-skip");
        let answered =
            fetch(&MTP_QWEN38_27B_STOCK, &directory, &mut Refusing, false).expect("skipped");
        assert_eq!(answered, directory);
        assert!(!directory.exists(), "no directory is created");
        assert!(verify(&MTP_QWEN38_27B_STOCK, &directory).is_ok());
        let release = &RELEASE_NEMOCHONK_NANO_MTP;
        assert_eq!(
            fetch(release, &directory, &mut Refusing, false).unwrap(),
            directory
        );
        assert!(verify(release, &directory).is_ok());
        assert!(!directory.exists());
    }

    /// **`--no-download` stops a drafter fetch before any transport call and before the
    /// directory exists**, and names the flag and the drafter.
    ///
    /// **Mutation.** Drop the `downloads_off` check from `fetch`: the transport is called.
    #[test]
    fn a_drafter_fetch_with_downloads_off_calls_no_transport_and_creates_nothing() {
        struct Counting(usize);
        impl Transport for Counting {
            fn fetch(&mut self, _url: &str, _sink: &mut fs::File, _max: u64) -> io::Result<()> {
                self.0 += 1;
                Ok(())
            }
        }
        const FILES: &[PinnedFile] = &[PinnedFile {
            path: "model.safetensors",
            bytes: 29,
            sha256: BODY_SHA256,
        }];
        let pinned = entry(FILES);
        let directory = scratch("downloads-off");
        let mut transport = Counting(0);
        let refused = fetch(&pinned, &directory, &mut transport, true)
            .expect_err("refused")
            .to_string();
        assert_eq!(transport.0, 0);
        assert!(
            refused.starts_with("download refused by --no-download: "),
            "{refused}"
        );
        assert!(refused.contains(pinned.id), "{refused}");
        assert!(!directory.exists(), "a directory was created");
    }
}
