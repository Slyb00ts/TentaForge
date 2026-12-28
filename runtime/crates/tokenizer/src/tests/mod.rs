// =============================================================================
// File: mod.rs
// Description: Tests for the tokenizer, and the synthetic models they are run against.
// Example: cargo test -p tenta-tokenizer
// =============================================================================

//! The proof that this crate agrees with the three frozen models is a differential run against an
//! external reference, and it lives in `evidence/TF-P02-033/` because it needs twenty-six gigabytes
//! of model files. What lives here is everything that does not: the refusals, the byte arithmetic
//! of the stream, and hand-built vocabularies small enough that the expected token sequence can be
//! worked out on paper rather than copied out of a run.

mod fail_closed;
mod gemma4;
mod markers;
mod muse_glimmer;
mod qwen4;
mod streaming;
mod synthetic;
mod tekken;
mod vocabulary_source;

use crate::contract::{SpecialTokenIds, TokenizerContract, TokenizerKind};
use crate::source::RawVocabulary;
use crate::source::VocabularyLimits;
use crate::tokenizer::{Tokenizer, TokenizerConstruction, TokenizerConstructionPurpose};

/// The GGUF token-type value for each kind, spelled out so the tests read like the file does.
pub(crate) const NORMAL: i32 = 1;
pub(crate) const CONTROL: i32 = 3;
pub(crate) const USER_DEFINED: i32 = 4;
pub(crate) const BYTE: i32 = 6;

/// A synthetic vocabulary under construction.
pub(crate) struct Builder {
    tokens: Vec<Box<[u8]>>,
    types: Vec<i32>,
    scores: Vec<f32>,
    merges: Vec<Box<[u8]>>,
    add_bos: Option<bool>,
    add_eos: Option<bool>,
    add_space_prefix: Option<bool>,
    model: String,
    pre_tokenizer: String,
    kind: TokenizerKind,
    /// Whether a SentencePiece-spelled contract also declares merges, as `gemma4`'s does.
    merges_declared: bool,
    bos: Option<u32>,
    eos: u32,
}

impl Builder {
    /// A SentencePiece model spelled `llama`/`default`, like both Bielik files.
    pub(crate) fn sentence_piece() -> Self {
        Self {
            tokens: Vec::new(),
            types: Vec::new(),
            scores: Vec::new(),
            merges: Vec::new(),
            add_bos: Some(false),
            add_eos: Some(false),
            add_space_prefix: Some(false),
            model: "llama".to_owned(),
            pre_tokenizer: "default".to_owned(),
            kind: TokenizerKind::SentencePiece,
            merges_declared: false,
            bos: Some(0),
            eos: 0,
        }
    }

    /// A `gemma4` model like EmbeddingGemma 2's: SentencePiece spellings with merges and scores,
    /// no `tokenizer.ggml.pre` (the contract's empty string), no prefix space, BOS and EOS added.
    pub(crate) fn gemma4() -> Self {
        Self {
            tokens: Vec::new(),
            types: Vec::new(),
            scores: Vec::new(),
            merges: Vec::new(),
            add_bos: Some(true),
            add_eos: Some(true),
            add_space_prefix: Some(false),
            model: "gemma4".to_owned(),
            pre_tokenizer: String::new(),
            kind: TokenizerKind::SentencePiece,
            merges_declared: true,
            bos: Some(0),
            eos: 0,
        }
    }

    /// A byte-level model spelled `gpt2`/`qwen35`, like the Qwen file.
    pub(crate) fn byte_level() -> Self {
        Self {
            tokens: Vec::new(),
            types: Vec::new(),
            scores: Vec::new(),
            merges: Vec::new(),
            add_bos: Some(false),
            add_eos: None,
            add_space_prefix: None,
            model: "gpt2".to_owned(),
            pre_tokenizer: "qwen35".to_owned(),
            kind: TokenizerKind::BytePairEncoding,
            merges_declared: true,
            bos: Some(0),
            eos: 0,
        }
    }

    pub(crate) fn token(mut self, spelling: &[u8], kind: i32, score: f32) -> Self {
        self.tokens.push(spelling.to_vec().into_boxed_slice());
        self.types.push(kind);
        self.scores.push(score);
        self
    }

    pub(crate) fn text(self, spelling: &str, score: f32) -> Self {
        self.token(spelling.as_bytes(), NORMAL, score)
    }

    /// The 256 `<0xNN>` byte tokens a SentencePiece fallback needs.
    pub(crate) fn byte_fallback(mut self) -> Self {
        for byte in 0u16..256 {
            let spelling = format!("<0x{byte:02X}>");
            self.tokens.push(spelling.into_bytes().into_boxed_slice());
            self.types.push(BYTE);
            self.scores.push(0.0);
        }
        self
    }

    /// The 256 characters of the byte-level alphabet, each its own token.
    pub(crate) fn byte_alphabet(mut self) -> Self {
        for byte in 0u16..256 {
            let spelling = crate::bpe::byte_to_alphabet(byte as u8).to_string();
            self.tokens.push(spelling.into_bytes().into_boxed_slice());
            self.types.push(NORMAL);
            self.scores.push(0.0);
        }
        self
    }

    pub(crate) fn merge(mut self, left: &str, right: &str) -> Self {
        self.merges
            .push(format!("{left} {right}").into_bytes().into_boxed_slice());
        self
    }

    pub(crate) fn model(mut self, model: &str, pre_tokenizer: &str) -> Self {
        self.model = model.to_owned();
        self.pre_tokenizer = pre_tokenizer.to_owned();
        self
    }

    pub(crate) fn kind(mut self, kind: TokenizerKind) -> Self {
        self.kind = kind;
        self
    }

    /// Whether the contract declares merges, independently of the spelling kind.
    pub(crate) fn merges_declared(mut self, declared: bool) -> Self {
        self.merges_declared = declared;
        self
    }

    pub(crate) fn framing(mut self, bos: Option<bool>, eos: Option<bool>) -> Self {
        self.add_bos = bos;
        self.add_eos = eos;
        self
    }

    pub(crate) fn space_prefix(mut self, declared: Option<bool>) -> Self {
        self.add_space_prefix = declared;
        self
    }

    pub(crate) fn special_ids(mut self, bos: u32, eos: u32) -> Self {
        self.bos = Some(bos);
        self.eos = eos;
        self
    }

    /// A model that declares no beginning-of-sequence token (the Qwen3.5 files).
    pub(crate) fn no_bos(mut self) -> Self {
        self.bos = None;
        self
    }

    pub(crate) fn build(self) -> TokenizerConstruction<()> {
        let contract = TokenizerContract {
            kind: self.kind,
            source_model_digest: [0; 32],
            model: self.model,
            pre_tokenizer: self.pre_tokenizer,
            vocabulary_size: self.tokens.len() as u64,
            score_count: match self.kind {
                TokenizerKind::SentencePiece => Some(self.tokens.len() as u64),
                TokenizerKind::BytePairEncoding => None,
            },
            token_type_count: self.types.len() as u64,
            merge_count: self.merges_declared.then_some(self.merges.len() as u64),
            special_tokens: SpecialTokenIds {
                bos: self.bos,
                eos: self.eos,
                unknown: None,
                padding: None,
            },
            add_bos: self.add_bos.unwrap_or(false),
            add_eos: self.add_eos.unwrap_or(false),
            chat_template: "{{bos_token}}".to_owned(),
            chat_template_sha256: [0; 32],
            chat_format: String::new(),
        };
        let raw = RawVocabulary {
            tokens: self.tokens,
            token_types: self.types,
            scores: match self.kind {
                TokenizerKind::SentencePiece => self.scores,
                TokenizerKind::BytePairEncoding => Vec::new(),
            },
            merges: self.merges,
            declared_add_bos: self.add_bos,
            declared_add_eos: self.add_eos,
            declared_add_space_prefix: self.add_space_prefix,
        };
        let mut original = TokenizerConstruction::prepare(
            (),
            TokenizerConstructionPurpose::Tokenizer {
                vocabulary_limits: VocabularyLimits::default(),
            },
        );
        original.contract.completed = Some(contract);
        original.vocabulary.raw = Some(raw);
        Tokenizer::assemble(&mut original);
        original
    }
}

impl Builder {
    /// Adds a merge rule exactly as written, including one that is not a valid pair.
    pub(crate) fn merge_raw(mut self, rule: &[u8]) -> Self {
        self.merges.push(rule.to_vec().into_boxed_slice());
        self
    }
}
