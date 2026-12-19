// =============================================================================
// File: lib.rs
// Description: The catalogue of what a user can download from Hugging Face and serve (TF-P02-137): one entry per model, voice, vision graph or drafter, with the pins that decide whether a file is the right one. Const data, no I/O.
// Example: let entry = tenta_catalog::by_id("qwen3.5-4b-q4km");
// =============================================================================
#![forbid(unsafe_code)]

//! **One source of truth for "what do we serve, and where does it come from".** The served GGUF files are already pinned by
//! [`ReleasePin`] (exact length and SHA-256, and for a converted file the [`WeightLineage`] of its sources); the drafters by
//! the drafter catalogue of `tenta-speculative` (listed beside this one by `tenta models`, which is where both are in reach). This crate does not copy those numbers: an entry *points at* its profile and the accessors read them
//! through, so a pin cannot drift from the file the engine admits. What it adds is what a downloader needs and no profile holds: a user-facing id, the role, how
//! the file is obtained ([`Acquire`]), where the project's own hosted copy lives ([`HOSTED`]), the licence **as information** (the owner's decision: shown, never
//! gated) and what else a model needs beside it.
//!
//! **An entry that is not pinned is not downloadable.** [`ModelEntry::pin`] answers `Pinned` or `Unpinned(reason)`; the downloader refuses the second by name
//! (`no-pin`). A pin is added with the review of its numbers, each resolved by downloading the file once with the owner's approval, as the drafter catalogue was.
//!
//! **Completeness is tested**: every [`ReleasePin`] has exactly one entry ([`tenta_core_types::releases::ALL`]), ids are plain names and unique, and every
//! `needs` names an entry. That every pinned drafter is listed, and that no drafter id is a model id, is tested where both are in reach (`tenta models`).

use tenta_core_types::{PinnedSourceFile, PublishedRebuild, ReleasePin, WeightLineage};

/// What a catalogue entry is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Chat,
    Embedding,
    Rerank,
    SpeechToText,
    TextToSpeech,
    VisionDetect,
    Ocr,
    VisionTower,
}

impl Role {
    /// The word the CLI and the API use.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Embedding => "embedding",
            Self::Rerank => "rerank",
            Self::SpeechToText => "speech-to-text",
            Self::TextToSpeech => "text-to-speech",
            Self::VisionDetect => "vision-detect",
            Self::Ocr => "ocr",
            Self::VisionTower => "vision-tower",
        }
    }
}

/// **The project's own copy of the converted files** (owner decision of 2026-11-02): a repository on the hub that the owner fills with the files the converter
/// makes. Empty until they are uploaded; the downloader tries it first for an entry whose [`Acquire`] is [`Acquire::HostedThenConvert`] and, while it is empty or
/// does not hold the file, converts the pinned sources locally. The values are configuration, not pins: the served file's length and digest come from the
/// profile either way, so a hosted file is verified exactly like a converted one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostedCopy {
    /// `owner/name` on the hub, or empty while nothing is hosted.
    pub repository: &'static str,
    /// The exact commit (40 lowercase hexadecimal digits), or empty.
    pub revision: &'static str,
}

/// The hosted repository, to be filled when the owner uploads the converted files.
pub const HOSTED: HostedCopy = HostedCopy {
    repository: "",
    revision: "",
};

impl HostedCopy {
    /// Whether a hosted copy is configured at all.
    #[must_use]
    pub const fn configured(&self) -> bool {
        !self.repository.is_empty() && !self.revision.is_empty()
    }
}

/// One file of a repository, pinned by length and SHA-256.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectFile {
    /// The path inside the repository, `/`-separated.
    pub path: &'static str,
    pub bytes: u64,
    /// Lowercase hexadecimal, 64 digits.
    pub sha256: &'static str,
}

/// Where a repository's files are served from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceHost {
    /// The Hugging Face hub (or the mirror `HF_ENDPOINT` names): `<endpoint>/<name>/resolve/<revision>/<path>`; the user's hub token may be sent here.
    Hub,
    /// A GitHub release (owner decision of 2026-11-02, for the two models the census names there): `https://github.com/<name>/releases/download/<revision>/<path>`,
    /// `revision` the release tag. https only, and **no token is ever sent**.
    GithubRelease,
}

/// A file taken out of a downloaded archive, pinned by its own length and SHA-256: the archive is a pinned file of the same repository, the member is found by its
/// exact name, and the output is written under a name this catalogue chooses (never one the archive names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtractedFile {
    /// The pinned archive's path among the repository's files.
    pub archive: &'static str,
    /// The member's exact name inside the archive.
    pub member: &'static str,
    /// The path of the extracted file inside the entry's directory.
    pub output: &'static str,
    pub bytes: u64,
    /// Lowercase hexadecimal, 64 digits.
    pub sha256: &'static str,
}

/// A repository, its exact commit and the files taken from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Repository {
    /// `owner/name` on the hub, or on GitHub for [`SourceHost::GithubRelease`].
    pub name: &'static str,
    /// The exact commit, 40 lowercase hexadecimal digits, never a branch or a tag; for a GitHub release the release tag.
    pub revision: &'static str,
    pub host: SourceHost,
    pub files: &'static [DirectFile],
    /// Files taken out of archives among `files`.
    pub extract: &'static [ExtractedFile],
}

/// **How the files of an entry are obtained.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Acquire {
    /// Published as it is served: the one file of the entry's [`ReleasePin`] is downloaded from `repository` when it is pinned there. `None`: the
    /// profile pins the file but not where the project got it, so the entry is `Unpinned` until a repository, a revision and a path are recorded.
    Direct(Option<Repository>),
    /// Served only as a converted file: the project's [`HOSTED`] copy first, and when that is not configured or does not hold it the entry's pinned sources
    /// ([`ModelEntry::sources`]: the published file of the profile's [`PublishedRebuild`] where it has one, else the files of its [`WeightLineage`]) are downloaded
    /// and the served file is written from them locally (`convert_fetched`), the result checked against the profile's length and digest.
    HostedThenConvert,
    /// A directory of pinned files (a voice, a vision graph set, a tower); empty `files` is `Unpinned`.
    Bundle(Repository),
}

/// **The task a dense `qwen3` encoder file is served under where the file declares no `pooling_type`** (ADR-0070): an
/// operator's word, written as `--encoder-role` after the model or carried by the catalogue entry the operator served it
/// by. A file that declares its pooling is served by its own word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderRole {
    /// The last position's state is the embedding (llama.cpp's `pooling_type` 3).
    LastToken,
    /// The yes/no cross-encoder over the model's own head (llama.cpp's `pooling_type` 4).
    YesNo,
}

impl EncoderRole {
    /// The word the CLI writes.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LastToken => "last-token",
            Self::YesNo => "yes-no",
        }
    }

    /// The role `word` names, where it names one.
    #[must_use]
    pub fn of_word(word: &str) -> Option<Self> {
        [Self::LastToken, Self::YesNo]
            .into_iter()
            .find(|role| role.as_str() == word)
    }
}

/// **One thing a user can download.**
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelEntry {
    /// The user-facing name: lowercase letters, digits, `.`, `-`, `_`.
    pub id: &'static str,
    pub role: Role,
    /// The model family, for grouping in lists.
    pub family: &'static str,
    /// The pin of the served file (length, SHA-256, and for a converted file its lineage and recipe), where there is one.
    pub release: Option<&'static ReleasePin>,
    pub source: Acquire,
    /// The SPDX identifier or the publisher's name for the licence, **as information only**; empty where the tree records none.
    pub license: &'static str,
    /// Where the publisher's terms are, when the tree records the repository.
    pub terms_url: &'static str,
    /// Whether the hub asks for a token (and an agreement accepted on the user's account) before it serves the files.
    pub gated: bool,
    /// Ids of the entries this one needs beside it (a tower for a vision chat model).
    pub needs: &'static [&'static str],
    /// A line of free text shown by `info`.
    pub note: &'static str,
    /// The role a dense encoder whose file declares no pooling is served under when the operator serves it by this
    /// entry ([`EncoderRole`]); `None` where the file says it itself or is no such encoder.
    pub encoder_role: Option<EncoderRole>,
}

/// Whether the files of an entry can be fetched, and if not why not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pin {
    Pinned,
    /// The reason, as the CLI prints it after `no-pin`.
    Unpinned(&'static str),
}

impl ModelEntry {
    /// **The framing a text request to this entry is served with when the operator wrote none** (owner decision of 2026-11-02, extended to every encoder on
    /// 2026-11-03): `Some((framing, chat_template))` for every embedding and rerank entry, so text works by id. The Nemotron and EmbeddingGemma 2 files declare
    /// their begin and end tokens and take `as-model-declares`, and so does the Polish reranker, which writes its own frame and is served `none-added`
    /// whatever the word says (so beside a Nemotron reranker the two agree); the Qwen3-based encoders (Jina v5, the Qwen3 and Jina rerankers) declare their end-of-sequence
    /// token but not `add_eos_token`, which `as-model-declares` refuses (at the first request), so they take `none-added`. No encoder renders a chat template
    /// (the host builds the embedding input and the rerank prompt itself), so the template is `none`. `None` for every other entry (a server with no framing
    /// word reads token ids, as before). An explicit `--framing`, `--chat-template` or `--reasoning` of the operator always wins over this.
    #[must_use]
    pub const fn default_framing(&self) -> Option<(&'static str, &'static str)> {
        // the Polish reranker writes its whole RoBERTa frame itself and is served `none-added` whatever this says, so it
        // takes the word Nemotron needs: served together, the two agree on one framing and Nemotron keeps its begin token
        const DECLARES_FRAMING: &[&str] = &["nemotron", "embeddinggemma2", "polish-roberta"];
        match self.role {
            Role::Embedding | Role::Rerank => {}
            _ => return None,
        }
        let mut at = 0;
        while at < DECLARES_FRAMING.len() {
            if str_eq(DECLARES_FRAMING[at], self.family) {
                return Some(("as-model-declares", "none"));
            }
            at += 1;
        }
        Some(("none-added", "none"))
    }

    /// The name the served file takes in the cache directory.
    #[must_use]
    pub fn served_file(&self) -> String {
        match (self.release, self.source) {
            // a file published as it is served keeps the name the hub gives it
            (Some(_), Acquire::Direct(Some(repository))) => repository
                .files
                .first()
                .map_or_else(String::new, |file| file.path.to_owned()),
            (Some(_), _) => format!("{}.gguf", self.id),
            (None, _) => String::new(),
        }
    }

    /// The exact length of the served file, from its profile.
    #[must_use]
    pub const fn served_bytes(&self) -> Option<u64> {
        match self.release {
            Some(release) => Some(release.file_len()),
            None => None,
        }
    }

    /// The exact SHA-256 of the served file, from its profile.
    #[must_use]
    pub const fn served_sha256(&self) -> Option<[u8; 32]> {
        match self.release {
            Some(release) => Some(release.sha256()),
            None => None,
        }
    }

    /// The lineage of the sources a converted file is made from.
    #[must_use]
    pub const fn lineage(&self) -> Option<&'static WeightLineage> {
        match self.release {
            Some(release) => release.lineage(),
            None => None,
        }
    }

    /// The published file a download rebuilds the served file from, where the profile names one.
    #[must_use]
    pub const fn rebuilt_from(&self) -> Option<&'static PublishedRebuild> {
        match self.release {
            Some(release) => release.rebuilt_from(),
            None => None,
        }
    }

    /// **The pinned files a download takes for a converted entry**: the published file its served file is rebuilt from where the profile names one, else the
    /// sources of its lineage.
    #[must_use]
    pub fn sources(&self) -> &'static [PinnedSourceFile] {
        match self.rebuilt_from() {
            Some(published) => published.files,
            None => self.lineage().map_or(&[], |lineage| lineage.files),
        }
    }

    /// The commit [`Self::sources`] are pinned at.
    #[must_use]
    pub fn sources_revision(&self) -> Option<&'static str> {
        match self.rebuilt_from() {
            Some(published) => Some(published.revision),
            None => self.lineage().map(|lineage| lineage.revision),
        }
    }

    /// **Whether the entry can be fetched.**
    #[must_use]
    pub fn pin(&self) -> Pin {
        match self.source {
            Acquire::Direct(Some(repository)) | Acquire::Bundle(repository) => {
                if repository.files.is_empty() {
                    Pin::Unpinned("no file of it is pinned yet")
                } else {
                    Pin::Pinned
                }
            }
            Acquire::Direct(None) => Pin::Unpinned(
                "the release pin names the file but no repository, revision and path are recorded for it",
            ),
            Acquire::HostedThenConvert => {
                if HOSTED.configured() {
                    // the served file is pinned by its profile: a hosted copy needs no source
                    Pin::Pinned
                } else if self.lineage().is_none() || self.release.is_none() {
                    Pin::Unpinned("it has no recorded sources to convert")
                } else if self.sources_repository().is_none() {
                    Pin::Unpinned(
                        "its sources come from several repositories and where each file lives is not recorded yet",
                    )
                } else {
                    Pin::Pinned
                }
            }
        }
    }

    /// The one repository [`Self::sources`] come from: the published file's where the profile names one; else the lineage's, or `None` when the lineage names
    /// several (`owner/a (weights); owner/b (metadata)`) or a file that is not on the hub: the lineage records one revision, so which repository a file lives in is
    /// then not known.
    #[must_use]
    pub fn sources_repository(&self) -> Option<&'static str> {
        if let Some(published) = self.rebuilt_from() {
            return Some(published.repository);
        }
        let repository = self.lineage()?.repository;
        let single = repository.split_once('/').is_some_and(|(owner, name)| {
            !owner.is_empty()
                && !name.is_empty()
                && !repository.contains(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | ';'))
        });
        single.then_some(repository)
    }

    /// **The disk an entry needs at its peak**: the files fetched, plus for a converted entry the output beside the sources.
    #[must_use]
    pub fn disk_bytes(&self) -> u64 {
        match self.source {
            Acquire::Direct(Some(repository)) | Acquire::Bundle(repository) => {
                repository.files.iter().map(|file| file.bytes).sum()
            }
            Acquire::Direct(None) => self.served_bytes().unwrap_or(0),
            Acquire::HostedThenConvert => {
                let sources: u64 = self.sources().iter().map(|file| file.bytes).sum();
                sources.saturating_add(self.served_bytes().unwrap_or(0))
            }
        }
    }

    /// The repository the entry is taken from, where one is recorded.
    #[must_use]
    pub fn repository(&self) -> Option<&'static str> {
        match self.source {
            Acquire::Direct(Some(repository)) | Acquire::Bundle(repository) => {
                Some(repository.name).filter(|name| !name.is_empty())
            }
            Acquire::Direct(None) => None,
            // where the download comes from; a lineage of several repositories names them all
            Acquire::HostedThenConvert => self
                .sources_repository()
                .or_else(|| self.lineage().map(|lineage| lineage.repository)),
        }
    }
}

const fn entry(
    id: &'static str,
    role: Role,
    family: &'static str,
    release: &'static ReleasePin,
    source: Acquire,
) -> ModelEntry {
    ModelEntry {
        id,
        role,
        family,
        release: Some(release),
        source,
        license: "",
        terms_url: "",
        gated: false,
        needs: &[],
        note: "",
        encoder_role: None,
    }
}

impl ModelEntry {
    /// The same entry, serving a file that declares no pooling as `role`.
    const fn serving_as(mut self, role: EncoderRole) -> Self {
        self.encoder_role = Some(role);
        self
    }
}

/// A converted entry: the hosted copy first, the pinned sources as the fallback.
const fn converted(
    id: &'static str,
    role: Role,
    family: &'static str,
    release: &'static ReleasePin,
) -> ModelEntry {
    entry(id, role, family, release, Acquire::HostedThenConvert)
}

/// A file published as it is served, whose repository is not recorded in the tree.
const fn direct(
    id: &'static str,
    role: Role,
    family: &'static str,
    release: &'static ReleasePin,
) -> ModelEntry {
    entry(id, role, family, release, Acquire::Direct(None))
}

/// A file published as it is served, found on the hub: the repository, the commit and the path, whose length and SHA-256 are the profile's.
const fn direct_from(
    id: &'static str,
    role: Role,
    family: &'static str,
    release: &'static ReleasePin,
    repository: Repository,
) -> ModelEntry {
    entry(id, role, family, release, Acquire::Direct(Some(repository)))
}

/// `ggml-base.bin` of `ggerganov/whisper.cpp` at the commit of 2026-11-02: the length and SHA-256 are the hub's own (LFS) listing and the first download
/// (the owner-approved test of TF-P02-137) verified them.
const WHISPER_BASE: Repository = Repository {
    name: "ggerganov/whisper.cpp",
    revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "ggml-base.bin",
        bytes: 147_951_465,
        sha256: "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
    }],
};

/// `Bielik-11B-v3.0-Instruct.Q4_K_M.gguf` of `speakleash/Bielik-11B-v3.0-Instruct-GGUF` at the commit the hub listed it at on 2026-11-02; the hub's LFS length and SHA-256 equal the profile's pin.
const PIN_BIELIK_11B_Q4KM: Repository = Repository {
    name: "speakleash/Bielik-11B-v3.0-Instruct-GGUF",
    revision: "518fbbc2e677bf490776e4a98a300a822faca1a2",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "Bielik-11B-v3.0-Instruct.Q4_K_M.gguf",
        bytes: 6724051584,
        sha256: "c16841621efe93c7c8ebf1b374709a96276f3741e649f83ed90131a7b5ad23a8",
    }],
};

/// `minitron-Bielik-7B-v3.0-Instruct-GGUF.Q4_K_M.gguf` of `speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF` at the commit the hub listed it at on 2026-11-02; the hub's LFS length and SHA-256 equal the profile's pin.
const PIN_BIELIK_7B_Q4KM: Repository = Repository {
    name: "speakleash/Bielik-Minitron-7B-v3.0-Instruct-GGUF",
    revision: "8f973025458d5119b688e3b60ee1ca40ffd8313d",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "minitron-Bielik-7B-v3.0-Instruct-GGUF.Q4_K_M.gguf",
        bytes: 4501556256,
        sha256: "0c1475426645924970b9ed1383df1ce89c47b991e7b78ce9a12d3fde94455b16",
    }],
};

/// `Qwen3.8-27B-Q4_K_M.gguf` of `lmstudio-community/Qwen3.8-27B-GGUF` at the commit the hub listed it at on 2026-11-02; the hub's LFS length and SHA-256 equal the profile's pin.
const PIN_QWEN3_8_27B_STOCK_Q4KM: Repository = Repository {
    name: "lmstudio-community/Qwen3.8-27B-GGUF",
    revision: "5a7da681f60570ab5b439a587e912d2e5eddb582",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "Qwen3.8-27B-Q4_K_M.gguf",
        bytes: 16810714336,
        sha256: "e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520",
    }],
};

/// `Qwen3.5-0.8B-Q4_K_M.gguf` of `unsloth/Qwen3.5-0.8B-GGUF` at the commit the hub listed it at on 2026-11-02; the hub's LFS length and SHA-256 equal the profile's pin.
const PIN_QWEN3_5_0_8B_Q4KM: Repository = Repository {
    name: "unsloth/Qwen3.5-0.8B-GGUF",
    revision: "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "Qwen3.5-0.8B-Q4_K_M.gguf",
        bytes: 532517120,
        sha256: "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517",
    }],
};

/// `gemma-4-E2B_q4_0-it.gguf` of `google/gemma-4-E2B-it-qat-q4_0-gguf` (ADR-0016 amendment of 2026-12-02): Apache-2.0 and not
/// gated; its length and SHA-256 equal the profile's pin.
const PIN_GEMMA_4_E2B_QAT_Q4_0: Repository = Repository {
    name: "google/gemma-4-E2B-it-qat-q4_0-gguf",
    revision: "675cff42a74c774d6cb76f76d8eacb49b48c9b93",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "gemma-4-E2B_q4_0-it.gguf",
        bytes: 3_349_516_256,
        sha256: "fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634",
    }],
};

/// `gemma-4-E4B_q4_0-it.gguf` of `google/gemma-4-E4B-it-qat-q4_0-gguf` (ADR-0016 amendment of 2026-12-02, slice 9):
/// Apache-2.0 and not gated; its length and SHA-256 equal the profile's pin.
const PIN_GEMMA_4_E4B_QAT_Q4_0: Repository = Repository {
    name: "google/gemma-4-E4B-it-qat-q4_0-gguf",
    revision: "4b4a2c1d584be7264f87aac328a1bc739ce81b6c",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "gemma-4-E4B_q4_0-it.gguf",
        bytes: 5_154_941_280,
        sha256: "676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee",
    }],
};

/// `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` of `meta-models/Muse-Glimmer-1.5-30B-GGUF` (ADR-0016 amendment of 2026-12-19):
/// Apache-2.0 and not gated; Meta's own INT4 file, the reference of the oracle's goldens; its length and SHA-256 equal the
/// profile's pin.
const PIN_MUSE_GLIMMER_30B_INT4_Q4_K: Repository = Repository {
    name: "meta-models/Muse-Glimmer-1.5-30B-GGUF",
    revision: "916bf4e6737f6e99751310a7d4c569f21da516aa",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        bytes: 15_686_273_440,
        sha256: "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
    }],
};

/// `Qwen3.5-4B-Q4_K_M.gguf` of `unsloth/Qwen3.5-4B-GGUF` at the commit the hub listed it at on 2026-11-02; the hub's LFS length and SHA-256 equal the profile's pin.
const PIN_QWEN3_5_4B_Q4KM: Repository = Repository {
    name: "unsloth/Qwen3.5-4B-GGUF",
    revision: "e87f176479d0855a907a41277aca2f8ee7a09523",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "Qwen3.5-4B-Q4_K_M.gguf",
        bytes: 2740937888,
        sha256: "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
    }],
};

/// `v5-small-retrieval-Q5_K_M.gguf` of `jinaai/jina-embeddings-v5-text-small-retrieval-GGUF` at the commit the hub listed it at on 2026-11-02; the hub's LFS length and SHA-256 equal the profile's pin.
const PIN_JINA_V5_SMALL_Q5KM: Repository = Repository {
    name: "jinaai/jina-embeddings-v5-text-small-retrieval-GGUF",
    revision: "78b0ebcb4c870fdfef409e578b65288b49a4fa90",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "v5-small-retrieval-Q5_K_M.gguf",
        bytes: 444415360,
        sha256: "a0780ce70c26a89122ab2dd1e65f5a0cb4180f6654de1878f89b0a97420b1138",
    }],
};

/// `embeddinggemma-2-UD-Q4_K_XL.gguf` of `unsloth/embeddinggemma-2-GGUF` at the commit the hub listed it at on 2026-11-02; the hub's LFS length and SHA-256 equal the profile's pin.
const PIN_EMBEDDINGGEMMA2_UD_Q4KXL: Repository = Repository {
    name: "unsloth/embeddinggemma-2-GGUF",
    revision: "031f0d4b35536f69ab3509d4893c923264fcf253",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "embeddinggemma-2-UD-Q4_K_XL.gguf",
        bytes: 175673856,
        sha256: "ea905fd08e8061db77a0031cbb5096d459d7cfd2bdd0ad2ba66e483f16719493",
    }],
};

/// `embeddinggemma-2-UD-Q5_K_XL.gguf` of `unsloth/embeddinggemma-2-GGUF` at the commit the hub listed it at on 2026-11-02; the hub's LFS length and SHA-256 equal the profile's pin.
const PIN_EMBEDDINGGEMMA2_UD_Q5KXL: Repository = Repository {
    name: "unsloth/embeddinggemma-2-GGUF",
    revision: "031f0d4b35536f69ab3509d4893c923264fcf253",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "embeddinggemma-2-UD-Q5_K_XL.gguf",
        bytes: 210055680,
        sha256: "a9d7a3b7eb421113f05e964e10882676f10fff83811b7876d5bb983db7c7ac41",
    }],
};

/// `Qwen3-Reranker-0.6B-q5_k_m.gguf` of `Mungert/Qwen3-Reranker-0.6B-GGUF` at the commit the hub listed it at on 2026-11-02; the hub's LFS length and SHA-256 equal the profile's pin.
const PIN_QWEN3_RERANKER_0_6B_Q5KM: Repository = Repository {
    name: "Mungert/Qwen3-Reranker-0.6B-GGUF",
    revision: "041387f8ed7ead711b9496b153b682c5b2f5d158",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "Qwen3-Reranker-0.6B-q5_k_m.gguf",
        bytes: 445856096,
        sha256: "176f8665e460ffd1d1c6a24c48a8e795441eb7b9df0849d5730bc89a55d61065",
    }],
};

/// The tokenizer of `openbmb/VoxCPM2` (Apache-2.0), the original release, at the commit the hub listed on 2026-12-17: the
/// byte-fallback BPE (`tokenizer.json`, merges and all) upstream's `LlamaTokenizerFast` reads. The GGUF releases carry no
/// tokenizer that reproduces it (`cstr/voxcpm2-GGUF` keeps the bare token texts, `ggml-org/VoxCPM2-GGUF` an SPM table
/// whose scores are not the merges), so they are served beside it (ADR-0071). Digests of the download of 2026-12-17
/// (their sizes equal the hub's; `tokenizer.json` is byte for byte `mlx-community/VoxCPM2-8bit`'s).
const PIN_VOXCPM2_TOKENIZER: Repository = Repository {
    name: "openbmb/VoxCPM2",
    revision: "7936080b41163874f38610f46f438e2c0757f9fd",
    host: SourceHost::Hub,
    extract: &[],
    files: &[
        DirectFile {
            path: "tokenizer.json",
            bytes: 3676772,
            sha256: "f8984687e4a92a3503d521396d454b7d68e9fdaab2a0288eb3536c7c1aa4bc20",
        },
        DirectFile {
            path: "tokenizer_config.json",
            bytes: 5059,
            sha256: "e78a3ebb48a0b9437efd1823b6b726c823da89e49dd8bcc90c02419d9baa772b",
        },
        DirectFile {
            path: "special_tokens_map.json",
            bytes: 1632,
            sha256: "068594063e37662c02b21acf42ebb334ef6a74fb810e68a2368f88f08351de76",
        },
    ],
};

/// `voxcpm2-q8_0.gguf` of `cstr/voxcpm2-GGUF` (Apache-2.0) at the commit the hub listed on 2026-12-17: VoxCPM2's LMs and
/// LocDiT in `Q8_0`, its projections in F16 and its AudioVAE in F32, arch `voxcpm2` (ADR-0071); the hub's LFS length and
/// SHA-256.
const PIN_VOXCPM2_Q8_0: Repository = Repository {
    name: "cstr/voxcpm2-GGUF",
    revision: "fb5f9e6c592f86638e474b7076ac684e0491d854",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "voxcpm2-q8_0.gguf",
        bytes: 2827049792,
        sha256: "142f29c4dff1c0ad3f71d9353a03f7cbf08080bee3ab73c577c0219e4094fc4b",
    }],
};

/// `voxcpm2-q4_k.gguf` of `cstr/voxcpm2-GGUF` (Apache-2.0) at the Q8_0 file's commit: VoxCPM2's LMs, LocDiT and LocEnc in
/// `Q4_K` (the four 64-wide in-projections `Q4_0`), its projections in F16 and its AudioVAE in F32, arch `voxcpm2`
/// (ADR-0071 amendment of 2026-12-18); the hub's LFS length and SHA-256.
const PIN_VOXCPM2_Q4_K: Repository = Repository {
    name: "cstr/voxcpm2-GGUF",
    revision: "fb5f9e6c592f86638e474b7076ac684e0491d854",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "voxcpm2-q4_k.gguf",
        bytes: 1689498432,
        sha256: "502efe74f6a59c370b3abf5a3fcfd7c3955ca6c167b411c8aee3977e9e46c079",
    }],
};

/// `ggml-org/VoxCPM2-GGUF` at the commit the hub listed on 2026-12-17: the `minicpm` LM in `Q8_0` and its `voxcpm2_gen`
/// projector in BF16, llama.cpp's `llama-tts` files (ADR-0071); the hub's LFS lengths and SHA-256.
const PIN_VOXCPM2_GGML_Q8_0: Repository = Repository {
    name: "ggml-org/VoxCPM2-GGUF",
    revision: "7ea3060b0878d56dc14325b24daadd18de7a943c",
    host: SourceHost::Hub,
    extract: &[],
    files: &[
        DirectFile {
            path: "VoxCPM2-Q8_0.gguf",
            bytes: 1565764064,
            sha256: "b09cd3afab454f23922632fd474aa0d5d667e128e8bf36e81e77ec7e71fac64b",
        },
        DirectFile {
            path: "mmproj-VoxCPM2-BF16.gguf",
            bytes: 2007741504,
            sha256: "2d0be367461d11e12a8544487491936a8f1d61d70d5313bb25dd50a4693be2ee",
        },
    ],
};

/// `mlx-community/VoxCPM2-8bit` at the commit the hub listed on 2026-12-17: MLX's affine 8-bit release (group 64) and its
/// tokenizer (ADR-0071); the safetensors' digest is the hub's LFS one, the small files' are those of the download of
/// 2026-12-17 (their sizes equal the hub's).
const PIN_VOXCPM2_MLX_8BIT: Repository = Repository {
    name: "mlx-community/VoxCPM2-8bit",
    revision: "d52725898a0675703f7f9ddc5a4d1a3cdbb99032",
    host: SourceHost::Hub,
    extract: &[],
    files: &[
        DirectFile {
            path: "model.safetensors",
            bytes: 3221772935,
            sha256: "c07c59aca742fe8f53384a3da4d8a3b3fd98ddc77066dd4bd35b51e08c34a72f",
        },
        DirectFile {
            path: "config.json",
            bytes: 5332,
            sha256: "005406ee534a26bc1821055f8c38ffa46fa6c3d3362bd04af5673a44689d92b8",
        },
        DirectFile {
            path: "tokenizer.json",
            bytes: 3676772,
            sha256: "f8984687e4a92a3503d521396d454b7d68e9fdaab2a0288eb3536c7c1aa4bc20",
        },
        DirectFile {
            path: "tokenizer_config.json",
            bytes: 4952,
            sha256: "466575c55f0cf49530666c2e46ed14f26237dbd227ba7f4bb3bbec93df90edfc",
        },
        DirectFile {
            path: "special_tokens_map.json",
            bytes: 1632,
            sha256: "068594063e37662c02b21acf42ebb334ef6a74fb810e68a2368f88f08351de76",
        },
    ],
};

const PIN_SUPERTONIC_3: Repository = Repository {
    name: "Supertone/supertonic-3",
    revision: "3cadd1ee6394adea1bd021217a0e650ede09a323",
    host: SourceHost::Hub,
    extract: &[],
    files: &[
        DirectFile {
            path: "onnx/duration_predictor.onnx",
            bytes: 3700147,
            sha256: "c3eb91414d5ff8a7a239b7fe9e34e7e2bf8a8140d8375ffb14718b1c639325db",
        },
        DirectFile {
            path: "onnx/text_encoder.onnx",
            bytes: 36416150,
            sha256: "c7befd5ea8c3119769e8a6c1486c4edc6a3bc8365c67621c881bbb774b9902ff",
        },
        DirectFile {
            path: "onnx/vector_estimator.onnx",
            bytes: 256534781,
            sha256: "883ac868ea0275ef0e991524dc64f16b3c0376efd7c320af6b53f5b780d7c61c",
        },
        DirectFile {
            path: "onnx/vocoder.onnx",
            bytes: 101424195,
            sha256: "085de76dd8e8d5836d6ca66826601f615939218f90e519f70ee8a36ed2a4c4ba",
        },
        DirectFile {
            path: "onnx/tts.json",
            bytes: 8253,
            sha256: "42078d3aef1cd43ab43021f3c54f47d2d75ceb4e75f627f118890128b06a0d09",
        },
        DirectFile {
            path: "onnx/unicode_indexer.json",
            bytes: 277676,
            sha256: "9bf7346e43883a81f8645c81224f786d43c5b57f3641f6e7671a7d6c493cb24f",
        },
        DirectFile {
            path: "voice_styles/F1.json",
            bytes: 292046,
            sha256: "bbdec6ee00231c2c742ad05483df5334cab3b52fda3ba38e6a07059c4563dbc2",
        },
        DirectFile {
            path: "voice_styles/M1.json",
            bytes: 291748,
            sha256: "e35604687f5d23694b8e91593a93eec0e4eca6c0b02bb8ed69139ab2ea6b0a5b",
        },
        DirectFile {
            path: "LICENSE",
            bytes: 15007,
            sha256: "0d944a9110fed9a9602d60e0423a272903e7bd21ab060490774efc77c2275e9f",
        },
        DirectFile {
            path: "voice_styles/F2.json",
            bytes: 292423,
            sha256: "7c722c6a72707b1a77f035d67f0d1351ba187738e06f7683e8c72b1df3477fc6",
        },
        DirectFile {
            path: "voice_styles/F3.json",
            bytes: 290794,
            sha256: "12f6ef2573baa2defa1128069cb59f203e3ab67c92af77b42df8a0e3a2f7c6ab",
        },
        DirectFile {
            path: "voice_styles/F4.json",
            bytes: 291808,
            sha256: "c2fa764c1225a76dfc3e2c73e8aa4f70d9ee48793860eb34c295fff01c2e032b",
        },
        DirectFile {
            path: "voice_styles/F5.json",
            bytes: 291479,
            sha256: "45966e73316415626cf41a7d1c6f3b4c70dbc1ba2bee5c1978ef0ce33244fc8d",
        },
        DirectFile {
            path: "voice_styles/M2.json",
            bytes: 292055,
            sha256: "b76cbf62bac707c710cf0ae5aba5e31eea1a6339a9734bfae33ab98499534a50",
        },
        DirectFile {
            path: "voice_styles/M3.json",
            bytes: 290198,
            sha256: "ea1ac35ccb91b0d7ecad533a2fbd0eec10c91513d8951e3b25fbba99954e159b",
        },
        DirectFile {
            path: "voice_styles/M4.json",
            bytes: 291522,
            sha256: "ca8eefad4fcd989c9379032ff3e50738adc547eeb5e221b82593a6d7b3bac303",
        },
        DirectFile {
            path: "voice_styles/M5.json",
            bytes: 291469,
            sha256: "dd22b92740314321f8ae11c5e87f8dd60d060f15dd3a632b5adf77f471f77af2",
        },
    ],
};

const PIN_YUNET: Repository = Repository {
    name: "opencv/face_detection_yunet",
    revision: "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "face_detection_yunet_2023mar.onnx",
        bytes: 232589,
        sha256: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    }],
};

const PIN_PPOCR_V5_DETECTION: Repository = Repository {
    name: "ilaylow/PP_OCRv5_mobile_onnx",
    revision: "f97b337b3ac256f9dffcac5fc53955082d919d58",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "ppocrv5_det.onnx",
        bytes: 4826518,
        sha256: "1eb7b4f7ab657ebd1c66d5f79bca7497f29768a2e3c15e52daecbba1a8e4a039",
    }],
};

const PIN_PPOCR_V5_RECOGNITION: Repository = Repository {
    name: "ilaylow/PP_OCRv5_mobile_onnx",
    revision: "f97b337b3ac256f9dffcac5fc53955082d919d58",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "ppocrv5_rec.onnx",
        bytes: 16562373,
        sha256: "243a0f06d826761323e9045e9b113ab2c191c3aa50565585e628300b8eda0224",
    }],
};

const PIN_YOLOV8N_POSE: Repository = Repository {
    name: "Xenova/yolov8n-pose",
    revision: "da4224085e2f6ce4c9ff9b670e28765194619db2",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "onnx/model.onnx",
        bytes: 13484153,
        sha256: "04f6d2416266f2aba6c5ba8b26de33ed9eba3279f972ac02e33f9f1366547586",
    }],
};

const PIN_YOLO11N_FACE: Repository = Repository {
    name: "AdamCodd/YOLOv11n-face-detection",
    revision: "0e97fea5eacb1460b35725c929d813c7095841b5",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "model.onnx",
        bytes: 10583429,
        sha256: "2dfe14171f5b76a05f9bcf0dac7f94b7bff4416b1f29eff7c9ef5830f51c5719",
    }],
};

const PIN_WHISPER_TINY: Repository = Repository {
    name: "ggerganov/whisper.cpp",
    revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "ggml-tiny.bin",
        bytes: 77691713,
        sha256: "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21",
    }],
};

const PIN_WHISPER_SMALL: Repository = Repository {
    name: "ggerganov/whisper.cpp",
    revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "ggml-small.bin",
        bytes: 487601967,
        sha256: "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b",
    }],
};

const PIN_WHISPER_MEDIUM: Repository = Repository {
    name: "ggerganov/whisper.cpp",
    revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "ggml-medium.bin",
        bytes: 1533763059,
        sha256: "6c14d5adee5f86394037b4e4e8b59f1673b6cee10e3cf0b11bbdbee79c156208",
    }],
};

const PIN_WHISPER_LARGE_V3: Repository = Repository {
    name: "ggerganov/whisper.cpp",
    revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "ggml-large-v3.bin",
        bytes: 3095033483,
        sha256: "64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2",
    }],
};

const PIN_WHISPER_LARGE_V3_TURBO: Repository = Repository {
    name: "ggerganov/whisper.cpp",
    revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "ggml-large-v3-turbo.bin",
        bytes: 1624555275,
        sha256: "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
    }],
};

const PIN_QWEN3_8_MMPROJ_Q8: Repository = Repository {
    name: "ggml-org/Qwen3.8-27B-GGUF",
    revision: "a316ea527fde32c12487be7574e2db5ac2ad2a7e",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "mmproj-Qwen3.8-27B-Q8_0.gguf",
        bytes: 629247008,
        sha256: "2e968a6af97ce35d8971890b257b9b7edabf20ad91450501fa53162a19ee33eb",
    }],
};

const PIN_QWEN3_8_MMPROJ_BF16: Repository = Repository {
    name: "ggml-org/Qwen3.8-27B-GGUF",
    revision: "a316ea527fde32c12487be7574e2db5ac2ad2a7e",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "mmproj-Qwen3.8-27B-BF16.gguf",
        bytes: 931145888,
        sha256: "de2a49866988ea272c43dc2a43ee2662c25725a717ca5b9059ea420a97f53fe8",
    }],
};

const PIN_PIPER_EN_US_LJSPEECH_MEDIUM: Repository = Repository {
    name: "rhasspy/piper-voices",
    revision: "b4e358ffcb232591bf73a540e70f7de528e4174a",
    host: SourceHost::Hub,
    extract: &[],
    files: &[
        DirectFile {
            path: "en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx",
            bytes: 63531379,
            sha256: "6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22",
        },
        DirectFile {
            path: "en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx.json",
            bytes: 4972,
            sha256: "141d612cc0a95ed7efc1ca936b845c2364967f2e9217c5dbfcf69fc4d6c65860",
        },
    ],
};

const PIN_PIPER_PL_PL_DARKMAN_MEDIUM: Repository = Repository {
    name: "rhasspy/piper-voices",
    revision: "b4e358ffcb232591bf73a540e70f7de528e4174a",
    host: SourceHost::Hub,
    extract: &[],
    files: &[
        DirectFile {
            path: "pl/pl_PL/darkman/medium/pl_PL-darkman-medium.onnx",
            bytes: 63201294,
            sha256: "db505438a5364e8e2e0242c4324130a873ed660dfbe8d9689cef428ffb1b645f",
        },
        DirectFile {
            path: "pl/pl_PL/darkman/medium/pl_PL-darkman-medium.onnx.json",
            bytes: 4816,
            sha256: "70f999f11fa8ad13d3ef779041ee93c9f38be5abdbacdfad42449712fe91c81b",
        },
    ],
};

const PIN_PIPER_DE_DE_THORSTEN_MEDIUM: Repository = Repository {
    name: "rhasspy/piper-voices",
    revision: "b4e358ffcb232591bf73a540e70f7de528e4174a",
    host: SourceHost::Hub,
    extract: &[],
    files: &[
        DirectFile {
            path: "de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx",
            bytes: 63201294,
            sha256: "7e64762d8e5118bb578f2eea6207e1a35a8e0c30595010b666f983fc87bb7819",
        },
        DirectFile {
            path: "de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx.json",
            bytes: 4819,
            sha256: "974adee790533adb273a1ac88f49027d2a1b8f0f2cf4905954a4791e79264e85",
        },
    ],
};

const PIN_WHISPER_TINY_EN: Repository = Repository {
    name: "ggerganov/whisper.cpp",
    revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "ggml-tiny.en.bin",
        bytes: 77704715,
        sha256: "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f",
    }],
};
const PIN_WHISPER_BASE_EN: Repository = Repository {
    name: "ggerganov/whisper.cpp",
    revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "ggml-base.en.bin",
        bytes: 147964211,
        sha256: "a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002",
    }],
};
const PIN_WHISPER_SMALL_EN: Repository = Repository {
    name: "ggerganov/whisper.cpp",
    revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "ggml-small.en.bin",
        bytes: 487614201,
        sha256: "c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d",
    }],
};
const PIN_WHISPER_MEDIUM_EN: Repository = Repository {
    name: "ggerganov/whisper.cpp",
    revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
    host: SourceHost::Hub,
    extract: &[],
    files: &[DirectFile {
        path: "ggml-medium.en.bin",
        bytes: 1533774781,
        sha256: "cc37e93478338ec7700281a7ac30a10128929eb8f427dda2e865faa8f6da4356",
    }],
};

/// `yolox_tiny.onnx` of the YOLOX release `0.1.1rc0` (owner decision of 2026-11-02: GitHub releases are a source for this and for SCRFD); the length and SHA-256 are
/// the operator census's and equal what the first download gave.
const PIN_YOLOX: Repository = Repository {
    name: "Megvii-BaseDetection/YOLOX",
    revision: "0.1.1rc0",
    host: SourceHost::GithubRelease,
    extract: &[],
    files: &[DirectFile {
        path: "yolox_tiny.onnx",
        bytes: 20_219_662,
        sha256: "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
    }],
};

/// `det_500m.onnx` (SCRFD) out of `buffalo_s.zip` of the insightface release `v0.7`: the archive (127,607,557 bytes) is pinned, and so is the member, whose length and
/// SHA-256 are the operator census's and equal what the first download gave.
const PIN_SCRFD: Repository = Repository {
    name: "deepinsight/insightface",
    revision: "v0.7",
    host: SourceHost::GithubRelease,
    files: &[DirectFile {
        path: "buffalo_s.zip",
        bytes: 127_607_557,
        sha256: "d85a87f503f691807cd8bb97128bdf7a0660326cd9cd02657127fa978bab8b5e",
    }],
    extract: &[ExtractedFile {
        archive: "buffalo_s.zip",
        member: "det_500m.onnx",
        output: "det_500m.onnx",
        bytes: 2_524_817,
        sha256: "5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a",
    }],
};

use Role::{Chat, Embedding, Ocr, Rerank, SpeechToText, TextToSpeech, VisionDetect, VisionTower};
use tenta_core_types::releases as P;

/// **The catalogue.** The order is the order `tenta models list` prints.
///
/// The licence column is filled only where the tree records one (`THIRD_PARTY_NOTICES.md`, the pinned drafters); an empty licence reads "not recorded" and is
/// not a claim that there is none. Nothing here is gated by a licence: the field is information.
pub const CATALOGUE: &[ModelEntry] = &[
    // chat models, published as served
    direct_from(
        "bielik-11b-q4km",
        Chat,
        "bielik",
        &P::BIELIK_11B_Q4_K_M,
        PIN_BIELIK_11B_Q4KM,
    ),
    direct_from(
        "bielik-7b-q4km",
        Chat,
        "bielik",
        &P::BIELIK_7B_Q4_K_M,
        PIN_BIELIK_7B_Q4KM,
    ),
    direct("qwen3.6-nvfp4", Chat, "qwen3.6", &P::QWEN36_27B_NVFP4),
    direct("qwen3.8-27b-q4km", Chat, "qwen3.8", &P::QWEN38_27B_Q4_K_M),
    direct_from(
        "qwen3.8-27b-stock-q4km",
        Chat,
        "qwen3.8",
        &P::QWEN38_27B_STOCK_Q4_K_M,
        PIN_QWEN3_8_27B_STOCK_Q4KM,
    ),
    converted("qwen3.8-27b-mxfp4", Chat, "qwen3.8", &P::QWEN38_27B_MXFP4),
    converted("qwen3.8-27b-nvfp4", Chat, "qwen3.8", &P::QWEN38_27B_NVFP4),
    direct_from(
        "qwen3.5-0.8b-q4km",
        Chat,
        "qwen3.5",
        &P::QWEN35_08B_Q4_K_M,
        PIN_QWEN3_5_0_8B_Q4KM,
    ),
    direct_from(
        "qwen3.5-4b-q4km",
        Chat,
        "qwen3.5",
        &P::QWEN35_4B_Q4_K_M,
        PIN_QWEN3_5_4B_Q4KM,
    ),
    // OLMoE-1B-7B (ADR-0066): admitted by exact identity; no hub source is pinned yet, so it says so.
    // It is listed but refused by name at the resident profile until its engines land.
    direct("olmoe-1b-7b-q4km", Chat, "olmoe", &P::OLMOE_1B_7B_Q4_K_M),
    // Gemma 4 E2B's QAT file (ADR-0016 amendment of 2026-12-02): admitted by identity; refused by name at the
    // resident profile until the Gemma 4 text engine lands.
    direct_from(
        "gemma-4-e2b-it-qat-q4_0",
        Chat,
        "gemma4",
        &P::GEMMA4_E2B_QAT_Q4_0,
        PIN_GEMMA_4_E2B_QAT_Q4_0,
    ),
    // Gemma 4 E4B's QAT file (the amendment's slice 9).
    direct_from(
        "gemma-4-e4b-it-qat-q4_0",
        Chat,
        "gemma4",
        &P::GEMMA4_E4B_QAT_Q4_0,
        PIN_GEMMA_4_E4B_QAT_Q4_0,
    ),
    // Muse Glimmer 1.5 30B, Meta's INT4 file (ADR-0016 amendment of 2026-12-19, kind 18).
    direct_from(
        "muse-glimmer-1.5-30b-int4-q4_k",
        Chat,
        "muse-glimmer",
        &P::MUSE_GLIMMER_30B_INT4_Q4_K,
        PIN_MUSE_GLIMMER_30B_INT4_Q4_K,
    ),
    // embeddings
    direct_from(
        "jina-v5-small-q5km",
        Embedding,
        "jina-v5",
        &P::JINA_V5_SMALL_Q5_K_M,
        PIN_JINA_V5_SMALL_Q5KM,
    ),
    converted(
        "jina-v5-small-retrieval-q8",
        Embedding,
        "jina-v5",
        &P::JINA_V5_SMALL_RETRIEVAL_Q8_0,
    ),
    converted(
        "jina-v5-small-retrieval-mlx4",
        Embedding,
        "jina-v5",
        &P::JINA_V5_SMALL_RETRIEVAL_MLX_4BIT,
    ),
    converted(
        "jina-v5-small-retrieval-mlx8",
        Embedding,
        "jina-v5",
        &P::JINA_V5_SMALL_RETRIEVAL_MLX_8BIT,
    ),
    converted(
        "jina-v5-small-text-matching-q8",
        Embedding,
        "jina-v5",
        &P::JINA_V5_SMALL_TEXT_MATCHING_Q8_0,
    ),
    converted(
        "nemotron-embed-1b-q8",
        Embedding,
        "nemotron",
        &P::NEMOTRON_EMBED_1B_Q8_0,
    ),
    converted(
        "embeddinggemma2-q8",
        Embedding,
        "embeddinggemma2",
        &P::EMBEDDINGGEMMA2_Q8_0,
    ),
    direct_from(
        "embeddinggemma2-ud-q4kxl",
        Embedding,
        "embeddinggemma2",
        &P::EMBEDDINGGEMMA2_UD_Q4_K_XL,
        PIN_EMBEDDINGGEMMA2_UD_Q4KXL,
    ),
    direct_from(
        "embeddinggemma2-ud-q5kxl",
        Embedding,
        "embeddinggemma2",
        &P::EMBEDDINGGEMMA2_UD_Q5_K_XL,
        PIN_EMBEDDINGGEMMA2_UD_Q5KXL,
    ),
    converted(
        "embeddinggemma2-ud-q6kxl",
        Embedding,
        "embeddinggemma2",
        &P::EMBEDDINGGEMMA2_UD_Q6_K_XL_Q8_PLE,
    ),
    converted(
        "embeddinggemma2-bf16-q8",
        Embedding,
        "embeddinggemma2",
        &P::EMBEDDINGGEMMA2_BF16_Q8_0,
    ),
    converted(
        "embeddinggemma2-safetensors-q8",
        Embedding,
        "embeddinggemma2",
        &P::EMBEDDINGGEMMA2_SAFETENSORS_Q8_0,
    ),
    converted(
        "embeddinggemma2-mlx4",
        Embedding,
        "embeddinggemma2",
        &P::EMBEDDINGGEMMA2_MLX_4BIT,
    ),
    converted(
        "embeddinggemma2-mlx5",
        Embedding,
        "embeddinggemma2",
        &P::EMBEDDINGGEMMA2_MLX_5BIT,
    ),
    converted(
        "embeddinggemma2-mlx6",
        Embedding,
        "embeddinggemma2",
        &P::EMBEDDINGGEMMA2_MLX_6BIT,
    ),
    converted(
        "embeddinggemma2-mlx8",
        Embedding,
        "embeddinggemma2",
        &P::EMBEDDINGGEMMA2_MLX_8BIT,
    ),
    // rerankers
    direct_from(
        "qwen3-reranker-0.6b-q5km",
        Rerank,
        "qwen3-reranker",
        &P::QWEN3_RERANKER_06B_Q5_K_M,
        PIN_QWEN3_RERANKER_0_6B_Q5KM,
    )
    .serving_as(EncoderRole::YesNo),
    converted(
        "qwen3-reranker-0.6b-q8",
        Rerank,
        "qwen3-reranker",
        &P::QWEN3_RERANKER_06B_Q8_0,
    )
    .serving_as(EncoderRole::YesNo),
    converted(
        "qwen3-reranker-4b-q8",
        Rerank,
        "qwen3-reranker",
        &P::QWEN3_RERANKER_4B_Q8_0,
    )
    .serving_as(EncoderRole::YesNo),
    converted(
        "qwen3-reranker-4b-bf16",
        Rerank,
        "qwen3-reranker",
        &P::QWEN3_RERANKER_4B_BF16,
    )
    .serving_as(EncoderRole::YesNo),
    converted(
        "jina-reranker-v3-q8",
        Rerank,
        "jina-reranker",
        &P::JINA_RERANKER_V3_Q8_0,
    ),
    converted(
        "jina-reranker-v3-mlx-q8",
        Rerank,
        "jina-reranker",
        &P::JINA_RERANKER_V3_MLX_Q8_0,
    ),
    converted(
        "nemotron-rerank-1b-q8",
        Rerank,
        "nemotron",
        &P::NEMOTRON_RERANK_1B_Q8_0,
    ),
    converted(
        "polish-reranker-roberta-v3",
        Rerank,
        "polish-roberta",
        &P::POLISH_RERANKER_ROBERTA_V3_F32,
    ),
    // speech to text: the GGML files of whisper.cpp
    ModelEntry {
        id: "whisper-tiny",
        role: SpeechToText,
        family: "whisper",
        release: None,
        source: Acquire::Bundle(PIN_WHISPER_TINY),
        license: "MIT",
        terms_url: "https://huggingface.co/ggerganov/whisper.cpp",
        gated: false,
        needs: &[],
        note: "pinned from the hub's listing at this commit (length and SHA-256 of the LFS file); the first pull verifies it",
        encoder_role: None,
    },
    ModelEntry {
        id: "whisper-base",
        role: SpeechToText,
        family: "whisper",
        release: None,
        source: Acquire::Bundle(WHISPER_BASE),
        license: "MIT",
        terms_url: "https://huggingface.co/ggerganov/whisper.cpp",
        gated: false,
        needs: &[],
        note: "ggml-base.bin of whisper.cpp; pinned from the hub's listing at this revision and checked by the first download (TF-P02-137)",
        encoder_role: None,
    },
    ModelEntry {
        id: "whisper-small",
        role: SpeechToText,
        family: "whisper",
        release: None,
        source: Acquire::Bundle(PIN_WHISPER_SMALL),
        license: "MIT",
        terms_url: "https://huggingface.co/ggerganov/whisper.cpp",
        gated: false,
        needs: &[],
        note: "pinned from the hub's listing at this commit (length and SHA-256 of the LFS file); the first pull verifies it",
        encoder_role: None,
    },
    ModelEntry {
        id: "whisper-medium",
        role: SpeechToText,
        family: "whisper",
        release: None,
        source: Acquire::Bundle(PIN_WHISPER_MEDIUM),
        license: "MIT",
        terms_url: "https://huggingface.co/ggerganov/whisper.cpp",
        gated: false,
        needs: &[],
        note: "pinned from the hub's listing at this commit (length and SHA-256 of the LFS file); the first pull verifies it",
        encoder_role: None,
    },
    ModelEntry {
        id: "whisper-large-v3",
        role: SpeechToText,
        family: "whisper",
        release: None,
        source: Acquire::Bundle(PIN_WHISPER_LARGE_V3),
        license: "MIT",
        terms_url: "https://huggingface.co/ggerganov/whisper.cpp",
        gated: false,
        needs: &[],
        note: "pinned from the hub's listing at this commit (length and SHA-256 of the LFS file); the first pull verifies it",
        encoder_role: None,
    },
    ModelEntry {
        id: "whisper-large-v3-turbo",
        role: SpeechToText,
        family: "whisper",
        release: None,
        source: Acquire::Bundle(PIN_WHISPER_LARGE_V3_TURBO),
        license: "MIT",
        terms_url: "https://huggingface.co/ggerganov/whisper.cpp",
        gated: false,
        needs: &[],
        note: "pinned from the hub's listing at this commit (length and SHA-256 of the LFS file); the first pull verifies it",
        encoder_role: None,
    },
    ModelEntry {
        id: "whisper-tiny-en",
        role: SpeechToText,
        family: "whisper",
        release: None,
        source: Acquire::Bundle(PIN_WHISPER_TINY_EN),
        license: "MIT",
        terms_url: "https://huggingface.co/ggerganov/whisper.cpp",
        gated: false,
        needs: &[],
        note: "the English-only ggml-tiny.en.bin of whisper.cpp, pinned from the hub's listing at this commit",
        encoder_role: None,
    },
    ModelEntry {
        id: "whisper-base-en",
        role: SpeechToText,
        family: "whisper",
        release: None,
        source: Acquire::Bundle(PIN_WHISPER_BASE_EN),
        license: "MIT",
        terms_url: "https://huggingface.co/ggerganov/whisper.cpp",
        gated: false,
        needs: &[],
        note: "the English-only ggml-base.en.bin of whisper.cpp, pinned from the hub's listing at this commit",
        encoder_role: None,
    },
    ModelEntry {
        id: "whisper-small-en",
        role: SpeechToText,
        family: "whisper",
        release: None,
        source: Acquire::Bundle(PIN_WHISPER_SMALL_EN),
        license: "MIT",
        terms_url: "https://huggingface.co/ggerganov/whisper.cpp",
        gated: false,
        needs: &[],
        note: "the English-only ggml-small.en.bin of whisper.cpp, pinned from the hub's listing at this commit",
        encoder_role: None,
    },
    ModelEntry {
        id: "whisper-medium-en",
        role: SpeechToText,
        family: "whisper",
        release: None,
        source: Acquire::Bundle(PIN_WHISPER_MEDIUM_EN),
        license: "MIT",
        terms_url: "https://huggingface.co/ggerganov/whisper.cpp",
        gated: false,
        needs: &[],
        note: "the English-only ggml-medium.en.bin of whisper.cpp, pinned from the hub's listing at this commit",
        encoder_role: None,
    },
    // text to speech
    ModelEntry {
        id: "piper-en_us-ljspeech-medium",
        role: TextToSpeech,
        family: "piper",
        release: None,
        source: Acquire::Bundle(PIN_PIPER_EN_US_LJSPEECH_MEDIUM),
        license: "public domain (LJ Speech)",
        terms_url: "https://huggingface.co/rhasspy/piper-voices",
        gated: false,
        needs: &[],
        note: "the voice's .onnx (its digest is the one recorded in THIRD_PARTY_NOTICES.md and equals the hub's) and its .onnx.json (digest of the first download, 2026-11-02; the size equals the hub's)",
        encoder_role: None,
    },
    ModelEntry {
        id: "piper-pl_pl-darkman-medium",
        role: TextToSpeech,
        family: "piper",
        release: None,
        source: Acquire::Bundle(PIN_PIPER_PL_PL_DARKMAN_MEDIUM),
        license: "CC0-1.0",
        terms_url: "https://huggingface.co/rhasspy/piper-voices",
        gated: false,
        needs: &[],
        note: "the voice's .onnx (its digest is the one recorded in THIRD_PARTY_NOTICES.md and equals the hub's) and its .onnx.json (digest of the first download, 2026-11-02; the size equals the hub's)",
        encoder_role: None,
    },
    ModelEntry {
        id: "piper-de_de-thorsten-medium",
        role: TextToSpeech,
        family: "piper",
        release: None,
        source: Acquire::Bundle(PIN_PIPER_DE_DE_THORSTEN_MEDIUM),
        license: "CC0-1.0",
        terms_url: "https://huggingface.co/rhasspy/piper-voices",
        gated: false,
        needs: &[],
        note: "the voice's .onnx (its digest is the one recorded in THIRD_PARTY_NOTICES.md and equals the hub's) and its .onnx.json (digest of the first download, 2026-11-02; the size equals the hub's)",
        encoder_role: None,
    },
    ModelEntry {
        id: "voxcpm2",
        role: TextToSpeech,
        family: "voxcpm2",
        release: None,
        source: Acquire::Bundle(PIN_VOXCPM2_Q8_0),
        license: "Apache-2.0",
        terms_url: "https://huggingface.co/cstr/voxcpm2-GGUF",
        gated: false,
        needs: &["voxcpm2-tokenizer"],
        note: "VoxCPM2 (OpenBMB) in Q8_0 with its F32 AudioVAE (ADR-0071); its tokenizer is the original release's",
        encoder_role: None,
    },
    ModelEntry {
        id: "voxcpm2-q4_k",
        role: TextToSpeech,
        family: "voxcpm2",
        release: None,
        source: Acquire::Bundle(PIN_VOXCPM2_Q4_K),
        license: "Apache-2.0",
        terms_url: "https://huggingface.co/cstr/voxcpm2-GGUF",
        gated: false,
        needs: &["voxcpm2-tokenizer"],
        note: "VoxCPM2 (OpenBMB) in Q4_K with its F32 AudioVAE, the operator's choice of a smaller release (ADR-0071 amendment of 2026-12-18); its tokenizer is the original release's",
        encoder_role: None,
    },
    ModelEntry {
        id: "voxcpm2-ggml",
        role: TextToSpeech,
        family: "voxcpm2",
        release: None,
        source: Acquire::Bundle(PIN_VOXCPM2_GGML_Q8_0),
        license: "Apache-2.0",
        terms_url: "https://huggingface.co/ggml-org/VoxCPM2-GGUF",
        gated: false,
        needs: &["voxcpm2-tokenizer"],
        note: "VoxCPM2 as llama.cpp's llama-tts reads it: the minicpm LM in Q8_0 and its voxcpm2_gen projector in BF16 (ADR-0071)",
        encoder_role: None,
    },
    ModelEntry {
        id: "voxcpm2-tokenizer",
        role: TextToSpeech,
        family: "voxcpm2",
        release: None,
        source: Acquire::Bundle(PIN_VOXCPM2_TOKENIZER),
        license: "Apache-2.0",
        terms_url: "https://huggingface.co/openbmb/VoxCPM2",
        gated: false,
        needs: &[],
        note: "the tokenizer of the original VoxCPM2 release, which the GGUF releases are served beside (ADR-0071)",
        encoder_role: None,
    },
    ModelEntry {
        id: "voxcpm2-mlx-8bit",
        role: TextToSpeech,
        family: "voxcpm2",
        release: None,
        source: Acquire::Bundle(PIN_VOXCPM2_MLX_8BIT),
        license: "Apache-2.0",
        terms_url: "https://huggingface.co/mlx-community/VoxCPM2-8bit",
        gated: false,
        needs: &[],
        note: "VoxCPM2 in MLX's affine 8-bit encoding, group 64, with its tokenizer (ADR-0071)",
        encoder_role: None,
    },
    ModelEntry {
        id: "supertonic-3",
        role: TextToSpeech,
        family: "supertonic",
        release: None,
        source: Acquire::Bundle(PIN_SUPERTONIC_3),
        license: "OpenRAIL-M",
        terms_url: "https://huggingface.co/Supertone/supertonic-3",
        gated: false,
        needs: &[],
        note: "the four graphs (hub LFS digests), the indexer, the configuration, two voice styles (F1, M1) and the LICENSE; the non-LFS files are pinned from the owner-approved download of 2026-11-01 (their sizes equal the hub's) and the first pull verifies them; all ten voice styles are pinned, the other eight from the owner-approved download of 2026-11-02",
        encoder_role: None,
    },
    // vision
    ModelEntry {
        id: "yunet",
        role: VisionDetect,
        family: "yunet",
        release: None,
        source: Acquire::Bundle(PIN_YUNET),
        license: "",
        terms_url: "https://huggingface.co/opencv/face_detection_yunet",
        gated: false,
        needs: &[],
        note: "the repository's own fixture of the tree is this file (same SHA-256)",
        encoder_role: None,
    },
    ModelEntry {
        id: "scrfd",
        role: VisionDetect,
        family: "scrfd",
        release: None,
        source: Acquire::Bundle(PIN_SCRFD),
        license: "",
        terms_url: "https://github.com/deepinsight/insightface",
        gated: false,
        needs: &[],
        note: "det_500m.onnx out of buffalo_s.zip (insightface release v0.7, a GitHub release); the archive and the member are both pinned and the member is extracted by exact name",
        encoder_role: None,
    },
    ModelEntry {
        id: "yolox",
        role: VisionDetect,
        family: "yolox",
        release: None,
        source: Acquire::Bundle(PIN_YOLOX),
        license: "",
        terms_url: "https://github.com/Megvii-BaseDetection/YOLOX",
        gated: false,
        needs: &[],
        note: "yolox_tiny.onnx of the YOLOX release 0.1.1rc0 (a GitHub release)",
        encoder_role: None,
    },
    ModelEntry {
        id: "yolov8n-pose",
        role: VisionDetect,
        family: "yolo",
        release: None,
        source: Acquire::Bundle(PIN_YOLOV8N_POSE),
        license: "",
        terms_url: "https://huggingface.co/Xenova/yolov8n-pose",
        gated: false,
        needs: &[],
        note: "the model.onnx of the operator census",
        encoder_role: None,
    },
    ModelEntry {
        id: "yolo11n-face",
        role: VisionDetect,
        family: "yolo",
        release: None,
        source: Acquire::Bundle(PIN_YOLO11N_FACE),
        license: "",
        terms_url: "https://huggingface.co/AdamCodd/YOLOv11n-face-detection",
        gated: false,
        needs: &[],
        note: "the model.onnx of the operator census",
        encoder_role: None,
    },
    ModelEntry {
        id: "ppocr-v5-detection",
        role: Ocr,
        family: "paddleocr",
        release: None,
        source: Acquire::Bundle(PIN_PPOCR_V5_DETECTION),
        license: "",
        terms_url: "https://huggingface.co/ilaylow/PP_OCRv5_mobile_onnx",
        gated: false,
        needs: &[],
        note: "equals the detection file of evidence/TF-P02-080/operator-census-20261004.md",
        encoder_role: None,
    },
    ModelEntry {
        id: "ppocr-v5-recognition",
        role: Ocr,
        family: "paddleocr",
        release: None,
        source: Acquire::Bundle(PIN_PPOCR_V5_RECOGNITION),
        license: "",
        terms_url: "https://huggingface.co/ilaylow/PP_OCRv5_mobile_onnx",
        gated: false,
        needs: &[],
        note: "equals the recognition file of the operator census",
        encoder_role: None,
    },
    ModelEntry {
        id: "qwen3.8-mmproj-q8",
        role: VisionTower,
        family: "qwen3.8",
        release: None,
        source: Acquire::Bundle(PIN_QWEN3_8_MMPROJ_Q8),
        license: "",
        terms_url: "https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF",
        gated: false,
        needs: &[],
        note: "the vision tower (mmproj) of Qwen 3.8 27B; its length and SHA-256 are those dumped in evidence/TF-P02-104/mmproj-qwen38-metadata.txt and equal the hub's; image input needs it beside a Qwen 3.8 text model",
        encoder_role: None,
    },
    ModelEntry {
        id: "qwen3.8-mmproj-bf16",
        role: VisionTower,
        family: "qwen3.8",
        release: None,
        source: Acquire::Bundle(PIN_QWEN3_8_MMPROJ_BF16),
        license: "",
        terms_url: "https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF",
        gated: false,
        needs: &[],
        note: "the vision tower (mmproj) of Qwen 3.8 27B; its length and SHA-256 are those dumped in evidence/TF-P02-104/mmproj-qwen38-metadata.txt and equal the hub's; image input needs it beside a Qwen 3.8 text model",
        encoder_role: None,
    },
];

/// The entry an id names.
#[must_use]
pub fn by_id(id: &str) -> Option<&'static ModelEntry> {
    CATALOGUE.iter().find(|entry| entry.id == id)
}

/// Every id, in list order.
pub fn ids() -> impl Iterator<Item = &'static str> {
    CATALOGUE.iter().map(|entry| entry.id)
}

/// Whether `id` is a plain catalogue name: 1 to 64 characters of lowercase letters, digits, `.`, `-` and `_`, starting with a letter or a digit.
#[must_use]
pub fn is_plain_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'_')
        })
        && id
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// **Every release pin has exactly one entry**, so a new pin without a way to be downloaded fails here.
    #[test]
    fn every_release_has_exactly_one_entry() {
        for release in tenta_core_types::releases::ALL {
            let count = CATALOGUE
                .iter()
                .filter(|entry| {
                    entry
                        .release
                        .is_some_and(|pinned| std::ptr::eq(pinned, release) || pinned == release)
                })
                .count();
            assert_eq!(count, 1, "{} has {count} entries", release.label());
        }
        let pinned = CATALOGUE.iter().filter(|e| e.release.is_some()).count();
        assert_eq!(pinned, tenta_core_types::releases::ALL.len());
    }

    /// **Ids are plain names and unique.**
    #[test]
    fn ids_are_plain_and_unique() {
        let mut seen = BTreeSet::new();
        for id in ids() {
            assert!(is_plain_id(id), "{id:?} is not a plain id");
            assert!(seen.insert(id), "{id:?} appears twice");
        }
        assert!(!is_plain_id(""));
        assert!(!is_plain_id("../x"));
        assert!(!is_plain_id("A"));
        assert!(!is_plain_id("a/b"));
        assert!(!is_plain_id(".hidden"));
    }

    /// **A converted entry has the sources its profile records, and every pin is well formed.**
    #[test]
    fn pins_are_well_formed() {
        for entry in CATALOGUE {
            let hex = |text: &str, digits: usize| {
                text.len() == digits
                    && text
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            };
            if let Some(profile) = entry.release {
                assert!(profile.file_len() > 0, "{} has no length", entry.id);
                assert_eq!(
                    entry.served_bytes(),
                    Some(profile.file_len()),
                    "{}",
                    entry.id
                );
            }
            match entry.source {
                Acquire::HostedThenConvert => {
                    let lineage = entry.lineage().expect("a converted entry has a lineage");
                    assert!(!entry.sources().is_empty(), "{} has no sources", entry.id);
                    assert!(hex(lineage.revision, 40) || lineage.revision.contains(' '));
                    if entry.pin() == Pin::Pinned {
                        assert!(
                            entry
                                .sources_revision()
                                .is_some_and(|revision| hex(revision, 40)),
                            "{}",
                            entry.id
                        );
                    }
                    assert!(entry.disk_bytes() > entry.served_bytes().unwrap_or(0));
                    // pinned exactly when its sources come from one repository
                    assert_eq!(
                        entry.pin() == Pin::Pinned,
                        entry.sources_repository().is_some(),
                        "{}",
                        entry.id
                    );
                }
                Acquire::Direct(Some(repository)) | Acquire::Bundle(repository) => {
                    if entry.release.is_some() {
                        // a file published as it is served: the pin IS the profile's
                        let [file] = repository.files else {
                            panic!("{} is one file", entry.id);
                        };
                        assert_eq!(Some(file.bytes), entry.served_bytes(), "{}", entry.id);
                        assert_eq!(
                            Some(file.sha256.to_owned()),
                            entry.served_sha256().map(|sha| sha
                                .iter()
                                .map(|b| format!("{b:02x}"))
                                .collect::<String>()),
                            "{}",
                            entry.id
                        );
                    }
                    if !repository.files.is_empty() {
                        if repository.host == SourceHost::Hub {
                            assert!(hex(repository.revision, 40), "{} revision", entry.id);
                        } else {
                            assert!(
                                !repository.revision.is_empty()
                                    && repository
                                        .revision
                                        .bytes()
                                        .all(|b| b.is_ascii_graphic() && b != b'/')
                            );
                        }
                        for extracted in repository.extract {
                            assert!(
                                repository.files.iter().any(|f| f.path == extracted.archive),
                                "{} archive",
                                entry.id
                            );
                            assert!(hex(extracted.sha256, 64) && extracted.bytes > 0);
                            assert!(
                                !extracted.output.starts_with('/')
                                    && !extracted
                                        .output
                                        .split('/')
                                        .any(|p| p.is_empty() || p == "..")
                            );
                        }
                        for file in repository.files {
                            assert!(hex(file.sha256, 64), "{} {}", entry.id, file.path);
                            assert!(file.bytes > 0);
                            assert!(!file.path.starts_with('/'));
                            assert!(
                                !file
                                    .path
                                    .split('/')
                                    .any(|part| part == ".." || part.is_empty())
                            );
                        }
                    }
                }
                Acquire::Direct(None) => {
                    assert!(matches!(entry.pin(), Pin::Unpinned(_)));
                }
            }
        }
    }

    /// **`needs` names entries that exist.**
    #[test]
    fn needs_exist() {
        for entry in CATALOGUE {
            for need in entry.needs {
                assert!(by_id(need).is_some(), "{} needs {need}", entry.id);
            }
        }
    }

    /// **Nothing is downloadable without a pin**, and the hosted copy is unconfigured until the owner fills it.
    #[test]
    fn what_is_unpinned_says_so() {
        let unpinned: Vec<_> = CATALOGUE
            .iter()
            .filter(|entry| matches!(entry.pin(), Pin::Unpinned(_)))
            .map(|entry| entry.id)
            .collect();
        assert!(unpinned.contains(&"qwen3.6-nvfp4"));
        assert!(!unpinned.contains(&"scrfd") && !unpinned.contains(&"yolox"));
        assert!(!unpinned.contains(&"whisper-base") && !unpinned.contains(&"supertonic-3"));
        // lineages that name several repositories are not fetched from one: they say so
        assert!(unpinned.contains(&"qwen3.8-27b-nvfp4"));
        // unless one published file is pinned to rebuild the served file from: that file is the download, the lineage stays the record of how the file was made
        let rebuilt = by_id("qwen3.8-27b-mxfp4").expect("found");
        assert_eq!(rebuilt.pin(), Pin::Pinned);
        assert_eq!(
            rebuilt.sources_repository(),
            Some("magiccodingman/Qwen3.8-27B-MXFP4-MagicQuant-GGUF")
        );
        let [published] = rebuilt.sources() else {
            panic!("one published file");
        };
        assert_eq!(published.path, "Qwen3.8-27B-Quark-AWQ-MXFP4-native.gguf");
        assert_eq!(
            rebuilt.disk_bytes(),
            published.bytes + rebuilt.served_bytes().expect("a profile")
        );
        let lineage = rebuilt.lineage().expect("a lineage");
        assert_ne!(rebuilt.sources_revision(), Some(lineage.revision));
        assert!(lineage.files.len() > 1 && lineage.repository.contains(';'));
        let converted = by_id("qwen3-reranker-0.6b-q8").expect("found");
        assert!(converted.rebuilt_from().is_none());
        assert_eq!(
            converted.sources_revision(),
            converted.lineage().map(|lineage| lineage.revision)
        );
        assert!(unpinned.contains(&"embeddinggemma2-safetensors-q8"));
        assert!(!unpinned.contains(&"qwen3-reranker-0.6b-q8"));
        assert!(!HOSTED.configured());
        assert!(
            !CATALOGUE
                .iter()
                .any(|entry| entry.id.contains("jarvis")
                    || entry.note.to_lowercase().contains("jarvis")),
            "the owner's private voices are in no catalogue"
        );
    }
}

const fn str_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut at = 0;
    while at < a.len() {
        if a[at] != b[at] {
            return false;
        }
        at += 1;
    }
    true
}

#[cfg(test)]
mod framing_tests {
    use super::{CATALOGUE, Role, by_id};

    /// **The public Qwen3-Reranker files are served as yes/no cross-encoders by their entries** (ADR-0070): those files
    /// declare no `pooling_type`, so the entry is the operator's word for them; no other entry speaks for its file.
    #[test]
    fn the_qwen3_rerankers_declare_yes_no_and_no_other_entry_declares_a_role() {
        use super::EncoderRole;
        for entry in CATALOGUE {
            let expected = (entry.family == "qwen3-reranker").then_some(EncoderRole::YesNo);
            assert_eq!(entry.encoder_role, expected, "{}", entry.id);
        }
        assert_eq!(EncoderRole::of_word("yes-no"), Some(EncoderRole::YesNo));
        assert_eq!(
            EncoderRole::of_word("last-token"),
            Some(EncoderRole::LastToken)
        );
        assert_eq!(EncoderRole::of_word("mean"), None);
    }

    /// **Every embedding and rerank entry carries a default framing** (a text request works by id), the Qwen3-based encoders take
    /// `none-added`, the Nemotron and EmbeddingGemma 2 files take the framing they declare (and the Polish reranker the same word, so it
    /// never makes a Nemotron reranker beside it drop its begin token), and no other entry carries one.
    #[test]
    fn every_encoder_carries_a_default_framing() {
        for id in ["jina-v5-small-q5km", "qwen3-reranker-0.6b-q5km"] {
            assert_eq!(
                by_id(id).expect("an entry").default_framing(),
                Some(("none-added", "none")),
                "{id}"
            );
        }
        let mut encoders = 0;
        for entry in CATALOGUE {
            let framing = entry.default_framing();
            if matches!(entry.role, Role::Embedding | Role::Rerank) {
                encoders += 1;
                assert!(framing.is_some(), "{}", entry.id);
                let declares = matches!(
                    entry.family,
                    "nemotron" | "embeddinggemma2" | "polish-roberta"
                );
                let expected = if declares {
                    "as-model-declares"
                } else {
                    "none-added"
                };
                assert_eq!(framing, Some((expected, "none")), "{}", entry.id);
            } else {
                assert_eq!(framing, None, "{}", entry.id);
            }
        }
        assert!(encoders >= 20);
        for id in [
            "bielik-7b-q4km",
            "whisper-tiny",
            "qwen3.5-4b-q4km",
            "piper-pl_pl-darkman-medium",
        ] {
            assert_eq!(by_id(id).expect("an entry").default_framing(), None, "{id}");
        }
    }
}
