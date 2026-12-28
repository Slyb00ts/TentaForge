// =============================================================================
// File: tokenizer.rs
// Description: Step five of the request flow: text to tokens and tokens back to text.
// Example: tokenizer.encode(b"Ala ma kota", EncodeOptions::as_model_declares())
// =============================================================================

//! The tokenizer a request actually goes through. It reads which algorithm to run out of the
//! model's own metadata, refuses one it does not implement rather than falling back to the nearest
//! thing, and splits the model's markers out of raw text before either algorithm sees it.
//!
//! Nothing here has a default. Whether a beginning-of-sequence token is added is the model's
//! declaration, and where the model declares nothing the caller has to say so out loud — because
//! the failure mode of guessing is a prompt that is one token different from the one the model was
//! trained on, and that failure is silent.

use crate::bpe;
use crate::contract::{GEMMA4_MODEL, TokenizerContract, TokenizerKind, UNIGRAM_MODEL, UNIGRAM_PRE};
use crate::decode::{
    DecodeOptions, DecodeStream, PieceRole, SpecialTokenRendering, piece_text, token_bytes,
    token_piece, unescape_run,
};
use crate::error::TokenizerError;
use crate::gemma4;
use crate::source::{VocabularyLimits, read_vocabulary};
use crate::spm;
use crate::unigram::Unigram;
use crate::vocabulary::Vocabulary;
use tenta_model_formats::{GgufDocument, GgufLimits};

/// Longest text one call may encode.
///
/// Sixteen mebibytes is far past the longest context these models admit and far short of a length
/// that lets a caller choose an allocation. A longer input is refused, not truncated: a truncated
/// prompt is a different prompt.
pub const MAX_ENCODE_BYTES: usize = 16 * 1024 * 1024;

/// Which tokenization algorithm a model's metadata names.
///
/// The pair `(tokenizer.ggml.model, tokenizer.ggml.pre)` names it. Both halves matter: `gpt2` says
/// byte-level byte-pair encoding and `qwen35` says which of the eleven mutually incompatible
/// pre-tokenizers that family uses. `gemma4` is the one model that names its algorithm alone and
/// declares no `tokenizer.ggml.pre`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerAlgorithm {
    /// `llama` + `default`: SentencePiece over raw bytes, spaces written as U+2581.
    LlamaSentencePiece,
    /// `gpt2` + `qwen35`: byte-level byte-pair encoding behind the Qwen 3.5 pre-tokenizer.
    QwenByteLevel,
    /// `gpt2` + `qwen4` (Qwen4-35B-A3B, ADR-0068 amendment of 2026-12-08; its MLX release's `tiktoken.model` through
    /// the release door): the Qwen 3.5 pre-tokenizer and tiktoken's join ([`crate::bpe::MergeRule::Joined`]): a word
    /// the vocabulary holds whole is that one token, any other joins the pair whose joined spelling is the lowest
    /// ordinary token. llama.cpp (`src/llama-vocab.cpp`, `tokenizer_pre == "qwen4"`) maps the name to
    /// `LLAMA_VOCAB_PRE_TYPE_QWEN35` with `ignore_merges = true` and then merges by its list; the release's own
    /// tokenizer (`tokenization_qwen4.py`, tiktoken) joins by rank, and that is the rule here.
    Qwen4ByteLevel,
    /// `gpt2` + `qwen2`: byte-level byte-pair encoding behind the Qwen 2 pre-tokenizer, which
    /// Qwen3 models declare (TF-P02-079). It differs from [`Self::QwenByteLevel`] only in that a
    /// combining mark does not join a word.
    Qwen2ByteLevel,
    /// `gpt2` + `llama-bpe`: byte-level byte-pair encoding behind Llama 3's pre-tokenizer, which
    /// Nemotron declares (TF-P02-079 slice 4): Qwen 2's pattern taking digits three at a time.
    Llama3ByteLevel,
    /// `gpt2` + `olmo`: byte-level byte-pair encoding behind GPT-2's pre-tokenizer, which OLMoE
    /// declares (ADR-0066).
    Gpt2ByteLevel,
    /// `gpt2` + `inkling2` (Muse Glimmer, ADR-0016 amendment of 2026-12-19): byte-level byte-pair encoding behind
    /// GPT-4o's pre-tokenizer, merged by the list, no beginning-of-text token added whatever the file declares: the release's chat template writes its `bos_token`
    /// itself and `transformers` applies it without special tokens (llama.cpp's `inkling2` sets none at all).
    Gpt4oByteLevel,
    /// Tekken v15 ordinary ranks, with numbers grouped from the right.
    TekkenNum3,
    /// `gemma4` with no `tokenizer.ggml.pre` (EmbeddingGemma 2, TF-P02-089; Gemma 4): spaces
    /// written as U+2581 with no prefix space, the text between two markers cut into runs of
    /// newlines and runs of anything else as llama.cpp cuts it, each run merged by rank on its own
    /// (a newline run that is one token taken whole), and a piece no token covers spelled by its
    /// `<0xNN>` byte tokens. See `gemma4.rs`.
    Gemma4,
    /// `unigram` + `nfkc-metaspace` (the Polish reranker, `sdadas/polish-reranker-roberta-v3`; ADR-0043
    /// amendment of 2026-12-01): NFKC, spaces written as U+2581 with no prefix, each word segmented by
    /// the best sum of its pieces' scores. See `unigram.rs`.
    Unigram,
}

impl TokenizerAlgorithm {
    fn from_metadata(
        contract: &TokenizerContract,
        model_reply: &mut Option<String>,
        pre_reply: &mut Option<String>,
    ) -> Result<Self, TokenizerError> {
        let algorithm = match (contract.model.as_str(), contract.pre_tokenizer.as_str()) {
            ("llama", "default") => Self::LlamaSentencePiece,
            ("gpt2", "qwen35") => Self::QwenByteLevel,
            ("gpt2", "qwen4") => Self::Qwen4ByteLevel,
            ("gpt2", "qwen2") => Self::Qwen2ByteLevel,
            ("gpt2", "llama-bpe") => Self::Llama3ByteLevel,
            ("gpt2", "olmo") => Self::Gpt2ByteLevel,
            ("gpt2", "tekken-num3") => Self::TekkenNum3,
            ("gpt2", "inkling2") => Self::Gpt4oByteLevel,
            // The empty pre-tokenizer is the contract's spelling of an absent key, which it admits
            // for `gemma4` alone. A `gemma4` file that does declare one names something this crate
            // has not compared against the model's own tokenizer, and is refused below.
            (GEMMA4_MODEL, "") => Self::Gemma4,
            (UNIGRAM_MODEL, UNIGRAM_PRE) => Self::Unigram,
            _ => {
                return Err(Self::unsupported(contract, model_reply, pre_reply));
            }
        };
        // The metadata and the frozen profile must agree. They are two independent readings of the
        // same file, and a tokenizer that trusted one of them alone would be assuming exactly what
        // this card exists to stop assuming. `gemma4` shares the SentencePiece spelling with
        // `llama`/`default` and differs in what it merges by, so the profile's merges are part of
        // the agreement: a rank-merging algorithm under a profile that read no merges, or a
        // score-merging one under a profile that did, is the wrong algorithm for the file.
        let (from_metadata, expected, merges) = match algorithm {
            Self::LlamaSentencePiece => ("llama/default", TokenizerKind::SentencePiece, false),
            Self::QwenByteLevel => ("gpt2/qwen35", TokenizerKind::BytePairEncoding, true),
            Self::Qwen4ByteLevel => ("gpt2/qwen4", TokenizerKind::BytePairEncoding, true),
            Self::Qwen2ByteLevel => ("gpt2/qwen2", TokenizerKind::BytePairEncoding, true),
            Self::Llama3ByteLevel => ("gpt2/llama-bpe", TokenizerKind::BytePairEncoding, true),
            Self::Gpt2ByteLevel => ("gpt2/olmo", TokenizerKind::BytePairEncoding, true),
            Self::TekkenNum3 => ("gpt2/tekken-num3", TokenizerKind::BytePairEncoding, true),
            Self::Gpt4oByteLevel => ("gpt2/inkling2", TokenizerKind::BytePairEncoding, true),
            Self::Gemma4 => ("gemma4", TokenizerKind::SentencePiece, true),
            Self::Unigram => (
                "unigram/nfkc-metaspace",
                TokenizerKind::SentencePiece,
                false,
            ),
        };
        if contract.kind != expected || contract.merge_count.is_some() != merges {
            return Err(TokenizerError::AlgorithmDisagreesWithProfile {
                from_metadata,
                from_profile: match (contract.kind, contract.merge_count.is_some()) {
                    (TokenizerKind::SentencePiece, false) => "SentencePiece",
                    (TokenizerKind::SentencePiece, true) => "SentencePiece with merges",
                    (TokenizerKind::BytePairEncoding, _) => "BytePairEncoding",
                },
            });
        }
        Ok(algorithm)
    }

    fn unsupported(
        contract: &TokenizerContract,
        model_reply: &mut Option<String>,
        pre_reply: &mut Option<String>,
    ) -> TokenizerError {
        *model_reply = Some(contract.model.clone());
        *pre_reply = Some(contract.pre_tokenizer.clone());
        match (model_reply.take(), pre_reply.take()) {
            (Some(model), Some(pre_tokenizer)) => TokenizerError::UnsupportedAlgorithm {
                model,
                pre_tokenizer,
            },
            (model, pre_tokenizer) => {
                *model_reply = model;
                *pre_reply = pre_tokenizer;
                TokenizerError::MalformedSource("original algorithm strings are absent")
            }
        }
    }

    /// The model whose decoding this crate refuses, for an algorithm it only encodes.
    const fn refused_decode(self) -> Option<&'static str> {
        match self {
            Self::Unigram => Some(UNIGRAM_MODEL),
            Self::LlamaSentencePiece
            | Self::Gemma4
            | Self::QwenByteLevel
            | Self::Qwen4ByteLevel
            | Self::Qwen2ByteLevel
            | Self::Llama3ByteLevel
            | Self::Gpt2ByteLevel
            | Self::TekkenNum3
            | Self::Gpt4oByteLevel => None,
        }
    }

    fn decodable(self) -> Result<TokenizerKind, TokenizerError> {
        match self.refused_decode() {
            Some(model) => Err(TokenizerError::UnsupportedDecode { model }),
            None => Ok(self.kind()),
        }
    }

    /// **Whether the space escape is undone in each text piece the vocabulary spells**, a byte token's byte copied as it
    /// is: `gemma4`'s decoding, as llama.cpp's (an SPM-style BPE vocabulary: a normal token's `▁` read as a space, a
    /// byte token's byte raw) and `transformers`' (`Replace`, then `ByteFallback`) both read it, so a U+2581 spelled by
    /// three byte tokens reads back as `▁`. Every other SentencePiece algorithm undoes the escape over a whole run.
    pub(crate) const fn spaces_per_piece(self) -> bool {
        matches!(self, Self::Gemma4)
    }

    const fn kind(self) -> TokenizerKind {
        match self {
            Self::LlamaSentencePiece | Self::Gemma4 | Self::Unigram => TokenizerKind::SentencePiece,
            Self::QwenByteLevel
            | Self::Qwen4ByteLevel
            | Self::Qwen2ByteLevel
            | Self::Llama3ByteLevel
            | Self::Gpt2ByteLevel
            | Self::TekkenNum3
            | Self::Gpt4oByteLevel => TokenizerKind::BytePairEncoding,
        }
    }
}

/// What the model says about a token that framing adds, which is not always something.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddedTokenDeclaration {
    /// The file carries the key and it says this.
    Declared(bool),
    /// The file does not carry the key. This is not `Declared(false)`.
    Undeclared,
}

impl AddedTokenDeclaration {
    const fn of(declared: Option<bool>) -> Self {
        match declared {
            Some(value) => Self::Declared(value),
            None => Self::Undeclared,
        }
    }

    fn resolve(
        self,
        resolution: Option<bool>,
        which: &'static str,
    ) -> Result<bool, TokenizerError> {
        match self {
            Self::Declared(value) => Ok(value),
            Self::Undeclared => resolution.ok_or(TokenizerError::UndeclaredAddedToken { which }),
        }
    }
}

/// Whether the model's markers are pulled out of the input as markers or left as ordinary text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecialTokenParsing {
    /// `<|im_start|>` in the input becomes the marker token.
    AsMarkers,
    /// `<|im_start|>` in the input is eleven characters of text.
    ///
    /// Tokens the model's own tooling defined are split out even here, which is what the model's
    /// tokenizer does and not a choice this crate makes.
    AsText,
}

/// Which framing tokens the encoder adds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddedTokens {
    /// Exactly what the model declares, refusing where it declares nothing.
    AsModelDeclares,
    /// What the model declares, and the caller's answer only where the model declares nothing.
    ///
    /// This can never contradict the model: a declared value wins over the resolution.
    ResolvingUndeclared {
        /// The caller's answer for a beginning-of-sequence token the model does not mention.
        beginning: bool,
        /// The caller's answer for an end-of-sequence token the model does not mention.
        end: bool,
    },
    /// No framing at all, whatever the model declares.
    None,
}

/// How text turns into tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeOptions {
    /// What to do with the model's markers written out in the input.
    pub special_tokens: SpecialTokenParsing,
    /// Which framing tokens to add.
    pub added: AddedTokens,
}

impl EncodeOptions {
    /// Markers parsed, framing exactly as the model declares it.
    #[must_use]
    pub const fn as_model_declares() -> Self {
        Self {
            special_tokens: SpecialTokenParsing::AsMarkers,
            added: AddedTokens::AsModelDeclares,
        }
    }

    /// Markers parsed, no framing tokens at all.
    #[must_use]
    pub const fn without_framing() -> Self {
        Self {
            special_tokens: SpecialTokenParsing::AsMarkers,
            added: AddedTokens::None,
        }
    }
}

/// A prompt whose every byte is either the deployment's text or a client's.
///
/// **The model's control markers are parsed only in the deployment's part.** A chat template writes
/// `<|im_start|>` on purpose and it must become the marker token; a user who pastes a document that
/// contains the same eleven characters wrote text, and must not open a turn. A `PromptText` is
/// built part by part — [`Self::push_markup`] for what the deployment wrote, [`Self::push_content`]
/// for what a client wrote — and [`Tokenizer::encode_prompt`] reads it in **one** pass, so the
/// parts are tokenized exactly as their concatenation would be wherever no marker is involved: the
/// boundary between a template's text and a client's is never a token boundary it would not
/// otherwise be.
///
/// The ranges are recorded by construction, so they always lie on character boundaries of the text
/// and in order.
///
/// **A cut** ([`Self::push_cut`]) is the one exception to the single pass: a renderer whose model's own encoder
/// tokenizes its prompt piece by piece (Qwen4's `Qwen4ChatEncoder`, each `EncodeSegment` on its own) cuts the text
/// where a piece ends, and nothing is joined or split across it. A prompt with no cut is read as one pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PromptText {
    text: String,
    /// The client's byte ranges, in order, disjoint, non-empty and never adjacent.
    content: Vec<std::ops::Range<usize>>,
    /// The byte offsets the text is cut at, strictly increasing, each inside the text (never 0 or its end).
    cuts: Vec<usize>,
}

impl PromptText {
    /// An empty prompt.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            text: String::new(),
            content: Vec::new(),
            cuts: Vec::new(),
        }
    }

    /// A prompt the deployment wrote whole: markers in it are markers.
    #[must_use]
    pub fn markup(text: &str) -> Self {
        let mut prompt = Self::new();
        prompt.push_markup(text);
        prompt
    }

    /// A prompt a client wrote whole: markers in it are text.
    #[must_use]
    pub fn content(text: &str) -> Self {
        let mut prompt = Self::new();
        prompt.push_content(text);
        prompt
    }

    /// Appends text the deployment wrote.
    pub fn push_markup(&mut self, text: &str) {
        self.text.push_str(text);
    }

    /// Appends text a client wrote.
    pub fn push_content(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let start = self.text.len();
        self.text.push_str(text);
        let end = self.text.len();
        match self.content.last_mut() {
            Some(last) if last.end == start => last.end = end,
            _ => self.content.push(start..end),
        }
    }

    /// The whole text, the parts concatenated.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Whether the prompt holds no byte at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// The byte ranges a client wrote, in order.
    #[must_use]
    pub fn content_ranges(&self) -> &[std::ops::Range<usize>] {
        &self.content
    }

    /// Cuts the text where it ends now: what follows is tokenized as a piece of its own. A cut at the start, at the
    /// place of the last cut or of an empty text cuts nothing.
    pub fn push_cut(&mut self) {
        let at = self.text.len();
        if at > 0 && self.cuts.last() != Some(&at) {
            self.cuts.push(at);
        }
    }

    /// The byte offsets the text is cut at, in order.
    #[must_use]
    pub fn cuts(&self) -> &[usize] {
        &self.cuts
    }
}

/// Where a marker the caller asks to be parsed may be recognised.
#[derive(Clone, Copy, Debug)]
pub(crate) enum MarkerGate<'a> {
    /// Anywhere: [`SpecialTokenParsing::AsMarkers`].
    Everywhere,
    /// Nowhere: [`SpecialTokenParsing::AsText`].
    Nowhere,
    /// Only where the whole spelling lies outside every one of these client ranges.
    OutsideOf(&'a [std::ops::Range<usize>]),
}

impl<'a> MarkerGate<'a> {
    const fn of(parsing: SpecialTokenParsing) -> Self {
        match parsing {
            SpecialTokenParsing::AsMarkers => Self::Everywhere,
            SpecialTokenParsing::AsText => Self::Nowhere,
        }
    }

    /// The client ranges no searched marker touches: a prompt's, and none for a text with one author.
    const fn client(self) -> &'a [std::ops::Range<usize>] {
        match self {
            Self::Everywhere | Self::Nowhere => &[],
            Self::OutsideOf(content) => content,
        }
    }
}

/// **The stretches of `within` that lie outside every one of the `client` ranges**, in order: a marker stands whole in
/// one of them or is a client's text, so nothing else is searched, and a prompt costs what its template wrote.
///
/// The client ranges are sorted and disjoint ([`PromptText`] builds them so), so the first that ends after the start
/// of `within` is found by one binary search.
fn outside<'a>(
    client: &'a [std::ops::Range<usize>],
    within: std::ops::Range<usize>,
) -> impl Iterator<Item = std::ops::Range<usize>> + 'a {
    let first = client.partition_point(|range| range.end <= within.start);
    let mut from = within.start;
    let last = std::iter::once(within.end..within.end);
    client[first..]
        .iter()
        .cloned()
        .take_while(move |range| range.start < within.end)
        .chain(last)
        .map(move |range| {
            let stretch = from..range.start.max(from);
            from = range.end;
            stretch
        })
}

/// A frozen model's tokenizer: its contract, its vocabulary and the algorithm it declares.
#[derive(Clone, Debug)]
pub struct Tokenizer {
    contract: TokenizerContract,
    vocabulary: Vocabulary,
    algorithm: TokenizerAlgorithm,
    add_bos: AddedTokenDeclaration,
    add_eos: AddedTokenDeclaration,
    add_space_prefix: bool,
    /// The segmenter of a [`TokenizerAlgorithm::Unigram`] vocabulary, built once at admission.
    unigram: Option<Unigram>,
}

mod source_seal {
    pub trait TokenizerSourceSeal {}
}

pub trait TokenizerDocumentSource: source_seal::TokenizerSourceSeal {
    fn document(&self) -> Option<&GgufDocument>;
    fn source_refusal(&self) -> Option<tenta_model_formats::GgufRefusalView<'_>>;
}

impl source_seal::TokenizerSourceSeal for tenta_model_formats::FrozenGguf {}
impl TokenizerDocumentSource for tenta_model_formats::FrozenGguf {
    fn document(&self) -> Option<&GgufDocument> {
        Some(self.document())
    }
    fn source_refusal(&self) -> Option<tenta_model_formats::GgufRefusalView<'_>> {
        None
    }
}
impl<R: std::io::Read> source_seal::TokenizerSourceSeal for tenta_model_formats::GgufReadReady<R> {}
impl<R: std::io::Read> TokenizerDocumentSource for tenta_model_formats::GgufReadReady<R> {
    fn document(&self) -> Option<&GgufDocument> {
        Some(self.document())
    }
    fn source_refusal(&self) -> Option<tenta_model_formats::GgufRefusalView<'_>> {
        None
    }
}
impl source_seal::TokenizerSourceSeal for GgufDocument {}
impl TokenizerDocumentSource for GgufDocument {
    fn document(&self) -> Option<&GgufDocument> {
        Some(self)
    }
    fn source_refusal(&self) -> Option<tenta_model_formats::GgufRefusalView<'_>> {
        None
    }
}
impl source_seal::TokenizerSourceSeal for &GgufDocument {}
impl TokenizerDocumentSource for &GgufDocument {
    fn document(&self) -> Option<&GgufDocument> {
        Some(*self)
    }
    fn source_refusal(&self) -> Option<tenta_model_formats::GgufRefusalView<'_>> {
        None
    }
}

#[cfg(test)]
impl source_seal::TokenizerSourceSeal for () {}
#[cfg(test)]
impl TokenizerDocumentSource for () {
    fn document(&self) -> Option<&GgufDocument> {
        None
    }
    fn source_refusal(&self) -> Option<tenta_model_formats::GgufRefusalView<'_>> {
        None
    }
}

pub struct TokenizerOpenInput {
    entered: bool,
    returned: bool,
    construction: Option<tenta_model_formats::GgufReadConstruction<std::io::Empty>>,
    outcome: Option<tenta_model_formats::GgufReadOutcome<std::io::Empty>>,
}
impl TokenizerOpenInput {
    pub fn prepare(path: std::path::PathBuf, gguf_limits: GgufLimits) -> Self {
        Self {
            entered: false,
            returned: false,
            construction: Some(tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Path { path },
                gguf_limits,
            )),
            outcome: None,
        }
    }
}
impl source_seal::TokenizerSourceSeal for TokenizerOpenInput {}
impl TokenizerDocumentSource for TokenizerOpenInput {
    fn document(&self) -> Option<&GgufDocument> {
        if let Some(outcome) = self.outcome.as_ref() {
            outcome.document()
        } else {
            self.construction
                .as_ref()
                .and_then(|original| original.document())
        }
    }
    fn source_refusal(&self) -> Option<tenta_model_formats::GgufRefusalView<'_>> {
        if let Some(outcome) = self.outcome.as_ref() {
            outcome.refusal()
        } else {
            self.construction
                .as_ref()
                .and_then(|original| original.refusal())
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerConstructionPurpose {
    ContractOnly,
    Tokenizer { vocabulary_limits: VocabularyLimits },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerConstructionCause {
    Source,
    SourceNotReady,
    Contract,
    RawVocabulary,
    Vocabulary,
    Assembly,
    Reentry,
    Panic,
}

pub struct TokenizerConstruction<S: TokenizerDocumentSource> {
    pub(crate) source: S,
    purpose: TokenizerConstructionPurpose,
    pub(crate) contract: crate::contract::ContractConstruction,
    raw: crate::source::RawVocabularyConstruction,
    pub(crate) vocabulary: crate::vocabulary::VocabularyConstruction,
    full_entered: bool,
    full_returned: bool,
    assembly_entered: bool,
    assembly_returned: bool,
    assembly_refusal: Option<TokenizerError>,
    assembly_model_reply: Option<String>,
    assembly_pre_reply: Option<String>,
    /// Shared, so a caller on another thread reads the one vocabulary instead of a copy of it.
    tokenizer: Option<std::sync::Arc<Tokenizer>>,
    first_cause: Option<TokenizerConstructionCause>,
    pub(crate) panic: Option<Box<dyn std::any::Any + Send>>,
}

pub struct TokenizerContractReady<S: TokenizerDocumentSource> {
    original: TokenizerConstruction<S>,
}
pub struct TokenizerReady<S: TokenizerDocumentSource> {
    original: TokenizerConstruction<S>,
}
pub enum TokenizerConstructionOutcome<S: TokenizerDocumentSource> {
    ContractReady(TokenizerContractReady<S>),
    TokenizerReady(TokenizerReady<S>),
    Interrupted(TokenizerConstruction<S>),
}

impl<S: TokenizerDocumentSource> TokenizerConstruction<S> {
    pub fn prepare(source: S, purpose: TokenizerConstructionPurpose) -> Self {
        Self {
            source,
            purpose,
            contract: crate::contract::ContractConstruction::prepare(),
            raw: crate::source::RawVocabularyConstruction::prepare(),
            vocabulary: crate::vocabulary::VocabularyConstruction::prepare(),
            full_entered: false,
            full_returned: false,
            assembly_entered: false,
            assembly_returned: false,
            assembly_refusal: None,
            assembly_model_reply: None,
            assembly_pre_reply: None,
            tokenizer: None,
            first_cause: None,
            panic: None,
        }
    }
    pub(crate) fn refuse(&mut self, cause: TokenizerConstructionCause) {
        if self.first_cause.is_none() {
            self.first_cause = Some(cause);
        }
    }
    pub(crate) fn has_cause(&self) -> bool {
        self.first_cause.is_some()
            || self.refusal().is_some()
            || self.source_refusal().is_some()
            || self.panic.is_some()
    }
    pub fn cause(&self) -> Option<TokenizerConstructionCause> {
        self.first_cause
    }
    pub fn refusal(&self) -> Option<&TokenizerError> {
        self.contract
            .refusal
            .as_ref()
            .or(self.raw.refusal.as_ref())
            .or(self.vocabulary.refusal.as_ref())
            .or(self.assembly_refusal.as_ref())
    }
    pub fn source_refusal(&self) -> Option<tenta_model_formats::GgufRefusalView<'_>> {
        self.source.source_refusal()
    }
    pub const fn source(&self) -> &S {
        &self.source
    }

    pub fn tokenizer(&self) -> Option<&Tokenizer> {
        self.tokenizer.as_deref()
    }

    /// The same tokenizer as a shared handle: another owner reads it without a copy of its vocabulary.
    pub fn shared_tokenizer(&self) -> Option<std::sync::Arc<Tokenizer>> {
        self.tokenizer.clone()
    }

    pub fn into_ready(self) -> TokenizerConstructionOutcome<S> {
        let valid = !self.has_cause()
            && self.source.document().is_some()
            && self.contract.entered
            && self.contract.returned
            && self.contract.source_verified;
        match self.purpose {
            TokenizerConstructionPurpose::ContractOnly
                if valid
                    && self.contract.completed.is_some()
                    && !self.full_entered
                    && !self.raw.entered
                    && !self.vocabulary.entered
                    && !self.assembly_entered =>
            {
                TokenizerConstructionOutcome::ContractReady(TokenizerContractReady {
                    original: self,
                })
            }
            TokenizerConstructionPurpose::Tokenizer { .. }
                if valid
                    && self.full_entered
                    && self.full_returned
                    && self.raw.entered
                    && self.raw.returned
                    && self.vocabulary.entered
                    && self.vocabulary.returned
                    && self.assembly_entered
                    && self.assembly_returned
                    && self.tokenizer.is_some()
                    && self.raw.pending_string.is_none()
                    && self.vocabulary.pending_key.is_none()
                    && self.assembly_model_reply.is_none()
                    && self.assembly_pre_reply.is_none() =>
            {
                TokenizerConstructionOutcome::TokenizerReady(TokenizerReady { original: self })
            }
            _ => TokenizerConstructionOutcome::Interrupted(self),
        }
    }
}
impl<S: TokenizerDocumentSource> TokenizerContractReady<S> {
    pub const fn source(&self) -> &S {
        &self.original.source
    }
    pub fn contract(&self) -> Option<&TokenizerContract> {
        self.original.contract.completed.as_ref()
    }
}
impl<S: TokenizerDocumentSource> TokenizerReady<S> {
    pub const fn source(&self) -> &S {
        &self.original.source
    }
    pub fn tokenizer(&self) -> Option<&Tokenizer> {
        self.original.tokenizer.as_deref()
    }

    /// The same tokenizer as a shared handle: another owner reads it without a copy of its vocabulary.
    pub fn shared_tokenizer(&self) -> Option<std::sync::Arc<Tokenizer>> {
        self.original.tokenizer.clone()
    }
}
impl<S: TokenizerDocumentSource + std::fmt::Debug> std::fmt::Debug for TokenizerReady<S> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TokenizerReady")
            .field("source", &self.original.source)
            .field("tokenizer", &self.original.tokenizer)
            .finish()
    }
}

impl Tokenizer {
    /// Admits a frozen model file and reads its whole tokenizer out of it.
    ///
    /// Use [`Self::from_admitted_document`] where the caller has already admitted the same file:
    /// this opens, reads and hashes it again.
    pub fn open_frozen(original: &mut TokenizerConstruction<TokenizerOpenInput>) -> bool {
        if original.has_cause() {
            return false;
        }
        if original.source.entered
            || matches!(original.purpose, TokenizerConstructionPurpose::ContractOnly)
        {
            original.refuse(TokenizerConstructionCause::Reentry);
            return false;
        }
        original.source.entered = true;
        let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Some(source) = original.source.construction.as_mut() else {
                original.refuse(TokenizerConstructionCause::Reentry);
                return false;
            };
            let reply = GgufDocument::read(source, None);
            original.source.returned = true;
            if reply.is_err() {
                original.refuse(TokenizerConstructionCause::Source);
                return false;
            }
            if !source.is_complete() {
                original.refuse(TokenizerConstructionCause::Source);
                return false;
            }
            let Some(source) = original.source.construction.take() else {
                original.refuse(TokenizerConstructionCause::Reentry);
                return false;
            };
            original.source.outcome = Some(source.into_ready());
            if original.source.source_refusal().is_some() || original.source.document().is_none() {
                original.refuse(TokenizerConstructionCause::Source);
                return false;
            }
            true
        }));
        match reply {
            Err(payload) => {
                original.panic = Some(payload);
                original.refuse(TokenizerConstructionCause::Panic);
                return false;
            }
            Ok(false) => return false,
            Ok(true) => {}
        }
        Self::from_admitted_document(original)
    }

    pub fn from_admitted_document<S: TokenizerDocumentSource>(
        original: &mut TokenizerConstruction<S>,
    ) -> bool {
        if original.has_cause() {
            return false;
        }
        let TokenizerConstructionPurpose::Tokenizer { vocabulary_limits } = original.purpose else {
            original.refuse(TokenizerConstructionCause::Reentry);
            return false;
        };
        if original.full_entered {
            original.refuse(TokenizerConstructionCause::Reentry);
            return false;
        }
        if original.contract.entered {
            if !original.contract.returned
                || original.contract.completed.is_none()
                || !original.contract.source_verified
            {
                original.refuse(TokenizerConstructionCause::Contract);
                return false;
            }
        } else if !TokenizerContract::from_gguf(original) {
            return false;
        }
        original.full_entered = true;
        let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Some(document) = original.source.document() else {
                original.refuse(TokenizerConstructionCause::SourceNotReady);
                return false;
            };
            if !read_vocabulary(&mut original.raw, document, vocabulary_limits) {
                original.refuse(TokenizerConstructionCause::RawVocabulary);
                return false;
            }
            original.vocabulary.raw = original.raw.raw.take();
            Self::assemble(original)
        }));
        match reply {
            Ok(completed) => {
                original.full_returned = true;
                completed
            }
            Err(payload) => {
                original.panic = Some(payload);
                original.full_returned = true;
                original.refuse(TokenizerConstructionCause::Panic);
                false
            }
        }
    }

    pub(crate) fn assemble<S: TokenizerDocumentSource>(
        original: &mut TokenizerConstruction<S>,
    ) -> bool {
        if original.has_cause() {
            return false;
        }
        if original.assembly_entered {
            original.refuse(TokenizerConstructionCause::Reentry);
            return false;
        }
        original.assembly_entered = true;
        let reply = (|| -> Result<(), TokenizerError> {
            let contract =
                original
                    .contract
                    .completed
                    .as_ref()
                    .ok_or(TokenizerError::MalformedSource(
                        "the original tokenizer contract is absent",
                    ))?;
            let raw = original
                .vocabulary
                .raw
                .as_ref()
                .ok_or(TokenizerError::MalformedSource(
                    "the original tokenizer raw input is absent",
                ))?;
            let algorithm = TokenizerAlgorithm::from_metadata(
                contract,
                &mut original.assembly_model_reply,
                &mut original.assembly_pre_reply,
            )?;
            let add_bos = if algorithm == TokenizerAlgorithm::Gpt4oByteLevel {
                AddedTokenDeclaration::Declared(false)
            } else {
                AddedTokenDeclaration::of(raw.declared_add_bos)
            };
            let add_eos = AddedTokenDeclaration::of(raw.declared_add_eos);
            let add_space_prefix = match algorithm {
                TokenizerAlgorithm::LlamaSentencePiece => {
                    raw.declared_add_space_prefix
                        .ok_or(TokenizerError::MissingKey(
                            "tokenizer.ggml.add_space_prefix",
                        ))?
                }
                TokenizerAlgorithm::QwenByteLevel
                | TokenizerAlgorithm::Qwen4ByteLevel
                | TokenizerAlgorithm::Qwen2ByteLevel
                | TokenizerAlgorithm::Llama3ByteLevel
                | TokenizerAlgorithm::Gpt2ByteLevel
                | TokenizerAlgorithm::TekkenNum3
                | TokenizerAlgorithm::Gpt4oByteLevel => {
                    if raw.declared_add_space_prefix.is_some() {
                        return Err(TokenizerAlgorithm::unsupported(
                            contract,
                            &mut original.assembly_model_reply,
                            &mut original.assembly_pre_reply,
                        ));
                    }
                    false
                }
                // A rank-merged SentencePiece vocabulary takes the prefix its file declares:
                // Gemma 4's says `false` (its `tokenizer.json` has no prepend step), VoxCPM2's
                // `true` (its normalizer's `Prepend` of U+2581, ADR-0071); absent is `false`.
                TokenizerAlgorithm::Gemma4 => raw.declared_add_space_prefix.unwrap_or(false),
                // The Unigram pipeline adds no prefix space. A file that asks for one asks for a
                // pipeline nobody has compared this crate against.
                TokenizerAlgorithm::Unigram => {
                    if raw.declared_add_space_prefix == Some(true) {
                        return Err(TokenizerAlgorithm::unsupported(
                            contract,
                            &mut original.assembly_model_reply,
                            &mut original.assembly_pre_reply,
                        ));
                    }
                    false
                }
            };
            if !Vocabulary::build(&mut original.vocabulary, contract) {
                return Ok(());
            }
            let unigram = match (algorithm, original.vocabulary.completed.as_ref()) {
                (TokenizerAlgorithm::Unigram, Some(vocabulary)) => {
                    Some(unigram_of(vocabulary, contract.special_tokens.unknown)?)
                }
                _ => None,
            };
            let parts = (
                original.contract.completed.take(),
                original.vocabulary.completed.take(),
            );
            match parts {
                (Some(contract), Some(vocabulary)) => {
                    original.tokenizer = Some(std::sync::Arc::new(Self {
                        contract,
                        vocabulary,
                        algorithm,
                        add_bos,
                        add_eos,
                        add_space_prefix,
                        unigram,
                    }))
                }
                (contract, vocabulary) => {
                    original.contract.completed = contract;
                    original.vocabulary.completed = vocabulary;
                    return Err(TokenizerError::MalformedSource(
                        "original tokenizer components are absent",
                    ));
                }
            }
            Ok(())
        })();
        if let Err(cause) = reply {
            original.assembly_refusal = Some(cause);
        }
        original.assembly_returned = true;
        if original.vocabulary.refusal.is_some() {
            original.refuse(TokenizerConstructionCause::Vocabulary);
            return false;
        }
        if original.assembly_refusal.is_some() {
            original.refuse(TokenizerConstructionCause::Assembly);
            return false;
        }
        original.tokenizer.is_some()
    }

    /// The frozen contract this tokenizer was admitted against.
    #[must_use]
    pub const fn contract(&self) -> &TokenizerContract {
        &self.contract
    }

    /// The model's own token list.
    #[must_use]
    pub const fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }

    /// **Whether [`Self::encode_prompt`] puts one space before each text fragment that opens the text or follows a
    /// marker**: the SentencePiece prefix of a vocabulary that declares `add_space_prefix`. The encoder's own
    /// statement of what it adds, for a caller that holds its tokens back to the text they were made from: that
    /// space is in the decoded pieces and not in the text.
    #[must_use]
    pub const fn prefixes_text_after_markers(&self) -> bool {
        matches!(self.algorithm, TokenizerAlgorithm::LlamaSentencePiece) && self.add_space_prefix
    }

    /// **Whether `token` decodes as a marker and not as text**: a control, unknown, user-defined or unused entry,
    /// the kinds [`Self::stream`] copies out as the vocabulary spells them. These are the tokens the encoder emits
    /// for a marker it parsed (a control spelling in a prompt's markup, a user-defined piece anywhere); a control
    /// spelling inside a client's content is encoded as text and comes back as text tokens.
    pub fn decodes_as_marker(&self, token: u32) -> Result<bool, TokenizerError> {
        Ok(matches!(
            self.vocabulary.kind(token)?,
            crate::TokenKind::Control
                | crate::TokenKind::Unknown
                | crate::TokenKind::UserDefined
                | crate::TokenKind::Unused
        ))
    }

    /// The algorithm the model's metadata names.
    #[must_use]
    pub const fn algorithm(&self) -> TokenizerAlgorithm {
        self.algorithm
    }

    /// What the file says about a beginning-of-sequence token, including saying nothing.
    #[must_use]
    pub const fn declared_add_beginning(&self) -> AddedTokenDeclaration {
        self.add_bos
    }

    /// What the file says about an end-of-sequence token, including saying nothing.
    #[must_use]
    pub const fn declared_add_end(&self) -> AddedTokenDeclaration {
        self.add_eos
    }

    /// How many tokens the vocabulary holds.
    #[must_use]
    pub fn token_count(&self) -> u32 {
        self.vocabulary.token_count()
    }

    /// The bytes one token spells, with a byte token spelling its one byte.
    ///
    /// This is the per-token view. It is not the same as the token's contribution to a decoded
    /// sequence: three byte-fallback tokens can spell one escaped space, which reads as a space
    /// only once [`Tokenizer::decode`] has put the run back together.
    pub fn token_bytes(&self, token: u32) -> Result<Vec<u8>, TokenizerError> {
        token_bytes(
            &self.vocabulary,
            self.algorithm.decodable()?,
            token,
            SpecialTokenRendering::AsWrittenInTheVocabulary,
        )
    }

    /// Undoes the model's own escape over a run of piece bytes.
    ///
    /// This is the difference between the per-token view ([`Self::token_bytes`]) and the sequence
    /// view ([`Self::decode`]), and it is public so that a check that the two agree can name the
    /// transform instead of writing the escape rule out a third time. For byte-level models it is
    /// the identity.
    #[must_use]
    pub fn unescape_piece_run(&self, pieces: &[u8]) -> Vec<u8> {
        unescape_run(self.algorithm.kind(), pieces)
    }

    /// The token that ends a sequence.
    #[must_use]
    pub const fn end_of_sequence(&self) -> u32 {
        self.contract.special_tokens.eos
    }

    /// Turns text into the tokens this model would have been given.
    pub fn encode(&self, text: &[u8], options: EncodeOptions) -> Result<Vec<u32>, TokenizerError> {
        self.encode_gated(text, MarkerGate::of(options.special_tokens), options.added)
    }

    /// Turns a prompt into tokens, parsing the model's control markers only in the deployment's
    /// part of it (see [`PromptText`]).
    ///
    /// A marker spelled wholly in the deployment's part is the marker, exactly as
    /// [`SpecialTokenParsing::AsMarkers`] reads it; a spelling that touches any byte a client wrote
    /// is text, exactly as [`SpecialTokenParsing::AsText`] reads it. Tokens the model's own tooling
    /// splits out of every input whatever the caller asks — the `UserDefined` kind — are split out
    /// of the deployment's part only: one that touches a client's byte is that client's text too,
    /// so a client cannot write a turn or a tool response a model reads as its own (Gemma 4's
    /// `<|turn>` and `<|tool_response>` are user-defined). For a prompt with no marker spelling in
    /// its client part the tokens are exactly `encode(prompt.as_str(), AsMarkers)`'s.
    ///
    /// A prompt's cuts ([`PromptText::push_cut`]) end a piece: no marker is found across one and no word runs over it.
    pub fn encode_prompt(
        &self,
        prompt: &PromptText,
        added: AddedTokens,
    ) -> Result<Vec<u32>, TokenizerError> {
        self.encode_cut(
            prompt.as_str().as_bytes(),
            MarkerGate::OutsideOf(prompt.content_ranges()),
            added,
            prompt.cuts(),
        )
    }

    fn encode_gated(
        &self,
        text: &[u8],
        gate: MarkerGate<'_>,
        added: AddedTokens,
    ) -> Result<Vec<u32>, TokenizerError> {
        self.encode_cut(text, gate, added, &[])
    }

    fn encode_cut(
        &self,
        text: &[u8],
        gate: MarkerGate<'_>,
        added: AddedTokens,
        cuts: &[usize],
    ) -> Result<Vec<u32>, TokenizerError> {
        let options = EncodeOptions {
            special_tokens: match gate {
                MarkerGate::Nowhere => SpecialTokenParsing::AsText,
                MarkerGate::Everywhere | MarkerGate::OutsideOf(_) => SpecialTokenParsing::AsMarkers,
            },
            added,
        };
        if text.len() > MAX_ENCODE_BYTES {
            return Err(TokenizerError::TextTooLong {
                bytes: text.len(),
                limit: MAX_ENCODE_BYTES,
            });
        }
        let (beginning, end) = self.framing(options.added)?;
        // **A BOS asked for of a file that declares none is refused**, naming the key: a caller
        // that resolves an undeclared `add_bos_token` to "add" has no token to add (the ADR-0012
        // amendment of 2026-10-07). A file that declares the flag true has one, by its contract.
        let beginning = match (beginning, self.contract.special_tokens.bos) {
            (false, _) => None,
            (true, Some(token)) => Some(token),
            (true, None) => {
                return Err(TokenizerError::MissingKey("tokenizer.ggml.bos_token_id"));
            }
        };
        let fragments = self.partition(text, gate, cuts)?;

        let mut output = Vec::new();
        if let Some(token) = beginning {
            output.push(token);
        }
        match self.algorithm {
            TokenizerAlgorithm::LlamaSentencePiece => {
                let mut after_marker = true;
                for fragment in fragments {
                    match fragment {
                        Fragment::Marker(token) => {
                            output.push(token);
                            after_marker = true;
                        }
                        Fragment::Text { start, length } => {
                            let mut piece = Vec::with_capacity(length + 1);
                            if self.add_space_prefix && after_marker {
                                piece.push(b' ');
                            }
                            piece.extend_from_slice(&text[start..start + length]);
                            let escaped = spm::escape_spaces(&piece);
                            spm::encode(&self.vocabulary, &escaped, &mut output)?;
                            after_marker = false;
                        }
                    }
                }
            }
            TokenizerAlgorithm::QwenByteLevel
            | TokenizerAlgorithm::Qwen4ByteLevel
            | TokenizerAlgorithm::Qwen2ByteLevel
            | TokenizerAlgorithm::Llama3ByteLevel
            | TokenizerAlgorithm::Gpt2ByteLevel
            | TokenizerAlgorithm::TekkenNum3
            | TokenizerAlgorithm::Gpt4oByteLevel => {
                let rule = if matches!(
                    self.algorithm,
                    TokenizerAlgorithm::Qwen4ByteLevel | TokenizerAlgorithm::TekkenNum3
                ) {
                    bpe::MergeRule::Joined
                } else {
                    bpe::MergeRule::Listed
                };
                let pre_tokenizer = match self.algorithm {
                    TokenizerAlgorithm::Qwen2ByteLevel => bpe::QwenPreTokenizer::Qwen2,
                    TokenizerAlgorithm::Llama3ByteLevel => bpe::QwenPreTokenizer::Llama3,
                    TokenizerAlgorithm::Gpt2ByteLevel => bpe::QwenPreTokenizer::Gpt2,
                    TokenizerAlgorithm::TekkenNum3 => bpe::QwenPreTokenizer::TekkenNum3,
                    TokenizerAlgorithm::Gpt4oByteLevel => bpe::QwenPreTokenizer::Gpt4o,
                    _ => bpe::QwenPreTokenizer::Qwen35,
                };
                for fragment in fragments {
                    match fragment {
                        Fragment::Marker(token) => output.push(token),
                        Fragment::Text { start, length } => {
                            let piece = &text[start..start + length];
                            // Byte-level encoding splits on codepoint classes, so it needs
                            // codepoints. Bytes that are not a UTF-8 sequence are refused rather
                            // than replaced: U+FFFD is a character the input did not contain.
                            let piece = std::str::from_utf8(piece).map_err(|error| {
                                TokenizerError::InvalidUtf8 {
                                    offset: start + error.valid_up_to(),
                                }
                            })?;
                            bpe::encode(&self.vocabulary, piece, pre_tokenizer, rule, &mut output)?;
                        }
                    }
                }
            }
            TokenizerAlgorithm::Unigram => {
                let unigram = self
                    .unigram
                    .as_ref()
                    .ok_or(TokenizerError::MalformedSource(
                        "the Unigram segmenter is absent",
                    ))?;
                for fragment in fragments {
                    match fragment {
                        Fragment::Marker(token) => output.push(token),
                        Fragment::Text { start, length } => {
                            let piece = std::str::from_utf8(&text[start..start + length]).map_err(
                                |error| TokenizerError::InvalidUtf8 {
                                    offset: start + error.valid_up_to(),
                                },
                            )?;
                            unigram.encode(piece, &mut output);
                        }
                    }
                }
            }
            TokenizerAlgorithm::Gemma4 => {
                // A declared prefix space goes before every fragment that opens the text or
                // follows a marker, as `tokenizers` prepends it to every segment it normalizes.
                let mut after_marker = true;
                for fragment in fragments {
                    match fragment {
                        Fragment::Marker(token) => {
                            output.push(token);
                            after_marker = true;
                        }
                        Fragment::Text { start, length } => {
                            gemma4::encode(
                                &self.vocabulary,
                                &text[start..start + length],
                                start,
                                self.add_space_prefix && after_marker,
                                &mut output,
                            )?;
                            after_marker = false;
                        }
                    }
                }
            }
        }
        if end {
            output.push(self.contract.special_tokens.eos);
        }
        Ok(output)
    }

    /// Turns tokens back into the bytes they spell.
    pub fn decode(
        &self,
        tokens: &[u32],
        options: DecodeOptions,
    ) -> Result<Vec<u8>, TokenizerError> {
        let kind = self.algorithm.decodable()?;
        let per_piece = self.algorithm.spaces_per_piece();
        let mut bytes = Vec::new();
        // The SentencePiece space escape is undone over a whole run of text, because that is the
        // domain `encode` applied it over. A marker ends the run: the encoder split markers out of
        // the text and never escaped their spellings, so the decoder must not unescape them.
        let mut run = Vec::new();
        for token in tokens {
            let (piece, role) =
                token_piece(&self.vocabulary, kind, *token, options.special_tokens)?;
            match role {
                PieceRole::Text if per_piece => {
                    bytes.extend_from_slice(&piece_text(&self.vocabulary, kind, *token, piece)?);
                }
                PieceRole::Text => run.extend_from_slice(&piece),
                PieceRole::Marker => {
                    bytes.extend_from_slice(&unescape_run(kind, &run));
                    run.clear();
                    bytes.extend_from_slice(&piece);
                }
            }
        }
        bytes.extend_from_slice(&unescape_run(kind, &run));
        // The model's own prefix is the first byte of the decoded bytes, and it is a space only
        // after the escape has been undone.
        if options.leading_space == crate::decode::LeadingSpace::Stripped
            && bytes.first() == Some(&b' ')
        {
            bytes.remove(0);
        }
        Ok(bytes)
    }

    /// A decoder that takes tokens one at a time and never splits a character across a boundary.
    ///
    /// For an algorithm whose decoding is refused, every token pushed is refused by the model's
    /// name ([`TokenizerError::UnsupportedDecode`]).
    #[must_use]
    pub fn stream(&self, options: DecodeOptions) -> DecodeStream<'_> {
        let mut stream = DecodeStream::new(&self.vocabulary, self.algorithm.kind(), options);
        if self.algorithm.spaces_per_piece() {
            stream = stream.spaces_per_piece();
        }
        match self.algorithm.refused_decode() {
            Some(model) => stream.refusing(model),
            None => stream,
        }
    }

    fn framing(&self, added: AddedTokens) -> Result<(bool, bool), TokenizerError> {
        match added {
            AddedTokens::None => Ok((false, false)),
            AddedTokens::AsModelDeclares => Ok((
                self.add_bos.resolve(None, "BOS")?,
                self.add_eos.resolve(None, "EOS")?,
            )),
            AddedTokens::ResolvingUndeclared { beginning, end } => Ok((
                self.add_bos.resolve(Some(beginning), "BOS")?,
                self.add_eos.resolve(Some(end), "EOS")?,
            )),
        }
    }

    pub(crate) fn partition(
        &self,
        text: &[u8],
        gate: MarkerGate<'_>,
        cuts: &[usize],
    ) -> Result<Vec<Fragment>, TokenizerError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        // the pieces a prompt's cuts make, each searched for markers and encoded on its own
        let mut fragments = Vec::with_capacity(cuts.len() + 1);
        let mut start = 0_usize;
        for cut in cuts.iter().copied().chain(std::iter::once(text.len())) {
            if cut <= start || cut > text.len() {
                if cut == text.len() && start == text.len() {
                    break;
                }
                return Err(TokenizerError::MalformedSource(
                    "a prompt's cuts are not increasing offsets inside its text",
                ));
            }
            fragments.push(Fragment::Text {
                start,
                length: cut - start,
            });
            start = cut;
        }
        // **a client's text never yields a marker** (ADR-0051, Gemma 4's row 8): under a prompt's gate a user-defined
        // spelling (Gemma 4's `<|turn>`, `<|tool_response>`, `<|channel>`) touching a client's byte is that client's
        // text, as a control spelling is; outside a prompt it is split as the model's tokenizer does
        let client = gate.client();
        let asked = !matches!(gate, MarkerGate::Nowhere);
        // one pass says which spellings stand there at all; a vocabulary holds up to two thousand, a text a handful
        let standing = self.vocabulary.specials_standing_in(
            text,
            outside(client, 0..text.len()),
            asked,
            || (),
        );
        for special in &standing {
            let marker = self.vocabulary.token_spelling(*special)?;
            let mut next = Vec::with_capacity(fragments.len());
            for fragment in fragments {
                let Fragment::Text { start, length } = fragment else {
                    next.push(fragment);
                    continue;
                };
                let end = start + length;
                let mut cursor = start;
                while let Some(at) = outside(client, cursor..end)
                    .find_map(|part| Some(part.start + find(&text[part], marker)?))
                {
                    if at > cursor {
                        next.push(Fragment::Text {
                            start: cursor,
                            length: at - cursor,
                        });
                    }
                    next.push(Fragment::Marker(*special));
                    cursor = at + marker.len();
                }
                if cursor < end {
                    next.push(Fragment::Text {
                        start: cursor,
                        length: end - cursor,
                    });
                }
            }
            fragments = next;
        }
        Ok(fragments)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fragment {
    Text { start: usize, length: usize },
    Marker(u32),
}

/// The first occurrence of `needle` in `haystack`, scanning on the first byte.
fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    let last_start = haystack.len() - needle.len();
    let first = needle[0];
    let mut index = 0usize;
    while index <= last_start {
        let offset = haystack[index..=last_start]
            .iter()
            .position(|byte| *byte == first)?;
        let at = index + offset;
        if &haystack[at..at + needle.len()] == needle {
            return Some(at);
        }
        index = at + 1;
    }
    None
}

#[cfg(feature = "fixture")]
pub mod test_support {
    use super::*;

    /// Assembles fieldwise fixture metadata without asserting source admission.
    pub fn assemble_original_document<S: TokenizerDocumentSource>(
        original: &mut TokenizerConstruction<S>,
        supplied_contract_identity: [u8; 32],
    ) -> bool {
        if original.has_cause() {
            return false;
        }
        if original.full_entered || original.contract.entered {
            original.refuse(TokenizerConstructionCause::Reentry);
            return false;
        }
        let TokenizerConstructionPurpose::Tokenizer { vocabulary_limits } = original.purpose else {
            original.refuse(TokenizerConstructionCause::Reentry);
            return false;
        };
        original.full_entered = true;
        let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Some(document) = original.source.document() else {
                original.refuse(TokenizerConstructionCause::SourceNotReady);
                return false;
            };
            if !TokenizerContract::from_metadata(
                &mut original.contract,
                document.metadata_entries(),
                supplied_contract_identity,
            ) {
                original.refuse(TokenizerConstructionCause::Contract);
                return false;
            }
            if !read_vocabulary(&mut original.raw, document, vocabulary_limits) {
                original.refuse(TokenizerConstructionCause::RawVocabulary);
                return false;
            }
            original.vocabulary.raw = original.raw.raw.take();
            Tokenizer::assemble(original)
        }));
        match reply {
            Ok(completed) => {
                original.full_returned = true;
                completed
            }
            Err(payload) => {
                original.panic = Some(payload);
                original.full_returned = true;
                original.refuse(TokenizerConstructionCause::Panic);
                false
            }
        }
    }
}

/// The Unigram segmenter of an admitted vocabulary: every normal piece at its score, the unknown id
/// as the file declares it. A control, unknown, unused or user-defined entry is no piece of a word: a
/// user-defined piece is split out of the text before the segmenter, and a control spelling in a
/// client's text is text (ADR-0051), never the marker.
fn unigram_of(vocabulary: &Vocabulary, declared: Option<u32>) -> Result<Unigram, TokenizerError> {
    // the declared id, and it must be the vocabulary's unknown entry
    let unknown = declared
        .filter(|&token| matches!(vocabulary.kind(token), Ok(crate::TokenKind::Unknown)))
        .ok_or(TokenizerError::MissingKey(
            "tokenizer.ggml.unknown_token_id",
        ))?;
    let mut pieces = Vec::with_capacity(vocabulary.token_count() as usize);
    for token in 0..vocabulary.token_count() {
        let spelling = std::str::from_utf8(vocabulary.token_spelling(token)?)
            .map_err(|_| TokenizerError::MalformedSource("a Unigram piece is not UTF-8"))?;
        let score = vocabulary
            .score(token)
            .ok_or(TokenizerError::InvalidCardinality("scores"))?;
        let admitted = matches!(vocabulary.kind(token)?, crate::TokenKind::Normal);
        pieces.push((spelling.to_owned(), f64::from(score), admitted));
    }
    Unigram::new(&pieces, unknown)
        .map_err(|_| TokenizerError::MalformedSource("the Unigram vocabulary is refused"))
}

#[cfg(test)]
mod ownership_tests {
    use super::*;

    #[test]
    #[ignore = "requires the original frozen Bielik 7B model file"]
    fn actual_frozen_source_becomes_whole_tokenizer_ready() {
        let mut source = tenta_model_formats::FrozenGgufConstruction::holding(
            std::path::PathBuf::from(tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf")),
            GgufLimits::default(),
        );
        tenta_model_formats::FrozenGguf::open(&mut source, None).expect("the actual frozen source");
        let tenta_model_formats::FrozenOutcome::Ready(source) = source.into_ready() else {
            panic!("the actual frozen source must retain its whole completion");
        };
        let metadata = source.document().metadata_entries().as_ptr();
        let tensors = source.document().tensors().as_ptr();
        let digest = source.digest();
        let file_len = source.file_len();
        let mut original = TokenizerConstruction::prepare(
            source,
            TokenizerConstructionPurpose::Tokenizer {
                vocabulary_limits: crate::VocabularyLimits::default(),
            },
        );
        assert!(Tokenizer::from_admitted_document(&mut original));
        assert!(original.contract.source_verified);
        assert!(original.raw.entered && original.vocabulary.entered);
        assert!(original.full_entered && original.full_returned);
        assert!(original.assembly_entered && original.assembly_returned);
        assert!(original.cause().is_none());
        let TokenizerConstructionOutcome::TokenizerReady(ready) = original.into_ready() else {
            panic!("the actual completed tokenizer must yield only TokenizerReady");
        };
        assert_eq!(
            ready.source().document().metadata_entries().as_ptr(),
            metadata
        );
        assert_eq!(ready.source().document().tensors().as_ptr(), tensors);
        assert_eq!(ready.source().digest(), digest);
        assert_eq!(ready.source().file_len(), file_len);
        let tokenizer = ready.tokenizer().expect("the actual ready tokenizer");
        assert_eq!(tokenizer.contract().source_model_digest, digest);
        let text = b"Ala ma kota";
        let tokens = tokenizer
            .encode(text, EncodeOptions::without_framing())
            .expect("the actual unframed encoding");
        assert_eq!(
            tokenizer
                .decode(&tokens, DecodeOptions::as_reader_text(true))
                .expect("the actual decoded encoding"),
            text
        );
        assert_eq!(
            tokenizer
                .decode(&[28708, 294, 424, 28717, 296], DecodeOptions::verbatim())
                .expect("the original frozen token bytes"),
            b"aictecion"
        );
    }

    #[test]
    fn admitted_source_owner_layouts_are_measured() {
        fn measure<S: TokenizerDocumentSource>(source: &str) {
            let construction = std::mem::size_of::<TokenizerConstruction<S>>();
            let contract_ready = std::mem::size_of::<TokenizerContractReady<S>>();
            let tokenizer_ready = std::mem::size_of::<TokenizerReady<S>>();
            let outcome = std::mem::size_of::<TokenizerConstructionOutcome<S>>();
            println!(
                "source={source} construction={construction}/{} contract_ready={contract_ready}/{} tokenizer_ready={tokenizer_ready}/{} outcome={outcome}/{}",
                std::mem::align_of::<TokenizerConstruction<S>>(),
                std::mem::align_of::<TokenizerContractReady<S>>(),
                std::mem::align_of::<TokenizerReady<S>>(),
                std::mem::align_of::<TokenizerConstructionOutcome<S>>()
            );
            assert_eq!(contract_ready, construction);
            assert_eq!(tokenizer_ready, construction);
            assert_eq!(
                std::mem::align_of::<TokenizerContractReady<S>>(),
                std::mem::align_of::<TokenizerConstruction<S>>()
            );
            assert_eq!(
                std::mem::align_of::<TokenizerReady<S>>(),
                std::mem::align_of::<TokenizerConstruction<S>>()
            );
            assert!(outcome >= construction.max(contract_ready).max(tokenizer_ready));
        }
        measure::<tenta_model_formats::FrozenGguf>("FrozenGguf");
        measure::<GgufDocument>("GgufDocument");
        measure::<&GgufDocument>("borrowed_GgufDocument");
        measure::<TokenizerOpenInput>("TokenizerOpenInput");
    }

    #[test]
    fn contract_only_owning_open_refuses_before_original_file_entry() {
        let mut original = TokenizerConstruction::prepare(
            TokenizerOpenInput::prepare(
                std::path::PathBuf::from("/nonexistent/tenta-tokenizer/contract-only.gguf"),
                GgufLimits::default(),
            ),
            TokenizerConstructionPurpose::ContractOnly,
        );
        assert!(!Tokenizer::open_frozen(&mut original));
        assert!(!original.source.entered && !original.source.returned);
        assert!(original.source.outcome.is_none());
        assert!(
            !original.contract.entered
                && !original.raw.entered
                && !original.vocabulary.entered
                && !original.assembly_entered
        );
        assert_eq!(original.cause(), Some(TokenizerConstructionCause::Reentry));
        assert!(!TokenizerContract::from_gguf(&mut original));
        let TokenizerConstructionOutcome::Interrupted(original) = original.into_ready() else {
            panic!("an unentered source cannot become either ready branch");
        };
        assert!(!original.source.entered);
    }

    #[test]
    #[ignore = "requires the original frozen Bielik 7B model file"]
    fn actual_contract_only_ready_retains_same_owned_source_without_vocabulary() {
        let path = std::path::Path::new(tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"));
        let mut source = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
            tenta_model_formats::GgufReadInput::Path {
                path: path.to_path_buf(),
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut source, None).expect("the actual frozen document");
        let tenta_model_formats::GgufReadOutcome::Ready(document) = source.into_ready() else {
            panic!("the actual frozen source must be complete");
        };
        let metadata = document.document().metadata_entries().as_ptr();
        let digest = document.document().digest();
        let mut original =
            TokenizerConstruction::prepare(document, TokenizerConstructionPurpose::ContractOnly);
        assert!(TokenizerContract::from_gguf(&mut original));
        assert!(
            !original.raw.entered && !original.vocabulary.entered && !original.assembly_entered
        );
        let TokenizerConstructionOutcome::ContractReady(ready) = original.into_ready() else {
            panic!("the original completed contract must yield only ContractReady");
        };
        assert_eq!(
            ready.source().document().metadata_entries().as_ptr(),
            metadata
        );
        assert_eq!(ready.source().document().digest(), digest);
        assert_eq!(
            ready
                .contract()
                .expect("the actual ready contract")
                .source_model_digest,
            digest
        );
    }

    #[test]
    #[ignore = "requires the original frozen Bielik 7B model file"]
    fn successful_contract_reentry_preserves_completion_and_denies_ready() {
        let mut source = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
            tenta_model_formats::GgufReadInput::Path {
                path: std::path::PathBuf::from(tenta_test_models::path(
                    "bench/bielik-7b-Q4_K_M.gguf",
                )),
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut source, None).expect("the actual frozen document");
        let tenta_model_formats::GgufReadOutcome::Ready(document) = source.into_ready() else {
            panic!("the actual frozen source must be complete");
        };
        let metadata = document.document().metadata_entries().as_ptr();
        let mut original =
            TokenizerConstruction::prepare(document, TokenizerConstructionPurpose::ContractOnly);
        assert!(TokenizerContract::from_gguf(&mut original));
        let template = original
            .contract
            .completed
            .as_ref()
            .expect("actual completed contract")
            .chat_template
            .as_ptr();
        assert!(!TokenizerContract::from_gguf(&mut original));
        assert_eq!(original.cause(), Some(TokenizerConstructionCause::Reentry));
        assert_eq!(
            original
                .contract
                .completed
                .as_ref()
                .expect("same completed contract")
                .chat_template
                .as_ptr(),
            template
        );
        assert!(
            !original.raw.entered && !original.vocabulary.entered && !original.assembly_entered
        );
        let TokenizerConstructionOutcome::Interrupted(original) = original.into_ready() else {
            panic!("successful reentry cannot become either ready branch");
        };
        assert_eq!(
            original.source().document().metadata_entries().as_ptr(),
            metadata
        );
        assert_eq!(
            original
                .contract
                .completed
                .as_ref()
                .expect("retained completed contract")
                .chat_template
                .as_ptr(),
            template
        );
    }
}
