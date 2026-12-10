// =============================================================================
// File: contract.rs
// Description: The frozen tokenizer identity a model file declares, read and not assumed.
// Example: TokenizerContract::from_gguf(&mut original)
// =============================================================================

use crate::error::TokenizerError;
use sha2::{Digest, Sha256};
use tenta_model_formats::{MetadataEntry, MetadataValue, ValueType};

use crate::tokenizer::{
    TokenizerConstruction, TokenizerConstructionCause, TokenizerDocumentSource,
};

pub(crate) struct ContractConstruction {
    pub(crate) entered: bool,
    pub(crate) returned: bool,
    pub(crate) source_verified: bool,
    pub(crate) model: Option<String>,
    pub(crate) pre_tokenizer: Option<String>,
    pub(crate) template: Option<String>,
    pub(crate) completed: Option<TokenizerContract>,
    pub(crate) refusal: Option<TokenizerError>,
}

impl ContractConstruction {
    pub(crate) const fn prepare() -> Self {
        Self {
            entered: false,
            returned: false,
            source_verified: false,
            model: None,
            pre_tokenizer: None,
            template: None,
            completed: None,
            refusal: None,
        }
    }
}

/// How the vocabulary spells its pieces, which is what decoding and the byte fallback read.
///
/// `SentencePiece` pieces write a space as U+2581 and a raw byte as the token `<0xNN>`;
/// `BytePairEncoding` pieces write every byte in the 256-character byte-level alphabet. The merge
/// order is a separate question: `gemma4` spells its pieces the SentencePiece way and merges them
/// by rank (`TokenizerAlgorithm::Gemma4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerKind {
    SentencePiece,
    BytePairEncoding,
}

/// The `tokenizer.ggml.model` value whose files declare no `tokenizer.ggml.pre`.
///
/// A `gemma4` vocabulary is one algorithm, not a family with several pre-tokenizers, and the files
/// that carry it (`ggml-org`'s EmbeddingGemma 2 GGUF, TF-P02-089) have no `tokenizer.ggml.pre` key.
/// For this model alone the key may be absent; every other model must still declare it.
pub(crate) const GEMMA4_MODEL: &str = "gemma4";

/// The `tokenizer.ggml.model` and `tokenizer.ggml.pre` of a Unigram vocabulary behind NFKC and a
/// `Metaspace` that prepends nothing (the Polish reranker's file, written by this project's converter).
pub(crate) const UNIGRAM_MODEL: &str = "unigram";
pub(crate) const UNIGRAM_PRE: &str = "nfkc-metaspace";

/// Which tokenizer arrays and framing keys a file must declare.
///
/// The file's own `tokenizer.ggml.model` chooses the rule (ADR-0070: nothing is read from a pinned identity), and its
/// `tokenizer.ggml.pre` then chooses the algorithm; `TokenizerAlgorithm::from_metadata` refuses a pair that does not fit
/// the rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ContractRule {
    /// Scores for every token, no merges, BOS and EOS framing declared (`llama`, SentencePiece; `unigram`).
    ScoredPieces,
    /// Merges, no scores, framing optional (`gpt2`, the byte-level files).
    RankedByteLevel,
    /// Merges, scores accepted when present (the algorithm never reads them), BOS and EOS framing
    /// declared, SentencePiece spellings (`gemma4`).
    Gemma4,
}

impl ContractRule {
    /// The rule a file's `tokenizer.ggml.model` names; `None` for a model this crate computes no algorithm for.
    pub(crate) fn of_model(model: &str) -> Option<Self> {
        match model {
            "llama" | UNIGRAM_MODEL => Some(Self::ScoredPieces),
            "gpt2" => Some(Self::RankedByteLevel),
            GEMMA4_MODEL => Some(Self::Gemma4),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecialTokenIds {
    /// **The beginning-of-sequence token, when the file declares one** (the ADR-0012 amendment of
    /// 2026-10-07, accepted by the PM). The Qwen3.5 files declare none, and `None` is what they
    /// say: no token is invented for them. A file that declares none is refused if it asks for a
    /// BOS to be added or its template spells `bos_token`, because a token would then be needed.
    pub bos: Option<u32>,
    pub eos: u32,
    pub unknown: Option<u32>,
    pub padding: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizerContract {
    pub kind: TokenizerKind,
    pub source_model_sha256: [u8; 32],
    pub model: String,
    /// `tokenizer.ggml.pre` as the file spells it.
    ///
    /// **Empty means the file declares none**, which only a `gemma4` file may do: a declared empty
    /// string is refused, so the two cannot be confused here.
    pub pre_tokenizer: String,
    pub vocabulary_size: u64,
    pub score_count: Option<u64>,
    pub token_type_count: u64,
    pub merge_count: Option<u64>,
    pub special_tokens: SpecialTokenIds,
    pub add_bos: bool,
    pub add_eos: bool,
    /// The conversation template the file declares, verbatim.
    ///
    /// **Kept, not only hashed.** `tokenizer.chat_template` was read here from the first version of
    /// this file and immediately reduced to [`Self::chat_template_sha256`], so the contract could
    /// say *that* the template had not changed and nothing in the tree could say *what it was*.
    /// Chapter 20 puts the conversation template inside the model configuration, which makes it a
    /// property of the file exactly as the vocabulary and the architecture are — so it is read and
    /// carried, and a file that declares none is refused at [`Self::from_metadata`] rather than
    /// served under a shape somebody chose for it.
    ///
    /// It is untrusted input: `tenta-templates` bounds it at `MAX_TEMPLATE_SOURCE_BYTES` and
    /// evaluates it only inside a metered sandbox. This field is the bytes, and nothing here
    /// parses them.
    pub chat_template: String,
    pub chat_template_sha256: [u8; 32],
    /// **The chat format a release declares in place of a template** (`tokenizer.chat_format`, the release door's key):
    /// the name of a format `tenta-templates` renders in its own code because the release's encoder is a program and
    /// no Jinja (Qwen4's `Qwen4ChatEncoder`, `qwen4-chat`). Empty where the file declares a template; a file that
    /// declares a format declares no template, and its [`Self::chat_template`] is empty.
    pub chat_format: String,
}

/// **A GGUF file declares no chat format** (ADR-0051's amendment of 2026-12-10, ADR-0070): `tokenizer.chat_format` is
/// written only by the release door for a release whose chat is a program, and a GGUF's chat is its own template. The key
/// in a GGUF read is ignored, so such a file is served by its template or refused for lacking one, exactly as detection
/// of its template sees it, and a file that carries both still loads.
pub(crate) fn without_declared_format(metadata: &[MetadataEntry]) -> Vec<MetadataEntry> {
    metadata
        .iter()
        .filter(|entry| entry.key != "tokenizer.chat_format")
        .cloned()
        .collect()
}

/// The metadata a document declares to the contract: a release directory's whole (`GgufDocument::is_release`), a GGUF
/// file's without the release door's chat format.
fn declared_by(document: &tenta_model_formats::GgufDocument) -> Vec<MetadataEntry> {
    if document.is_release() {
        document.metadata_entries().to_vec()
    } else {
        without_declared_format(document.metadata_entries())
    }
}

impl TokenizerContract {
    pub fn from_gguf<S: TokenizerDocumentSource>(original: &mut TokenizerConstruction<S>) -> bool {
        if original.has_cause() {
            return false;
        }
        if original.contract.entered {
            original.refuse(TokenizerConstructionCause::Reentry);
            return false;
        }
        let Some(document) = original.source.document() else {
            original.refuse(TokenizerConstructionCause::SourceNotReady);
            return false;
        };
        let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Self::from_metadata(
                &mut original.contract,
                &declared_by(document),
                document.sha256(),
            )
        }));
        match reply {
            Ok(true) => {
                original.contract.source_verified = true;
                true
            }
            Ok(false) => {
                original.refuse(TokenizerConstructionCause::Contract);
                false
            }
            Err(payload) => {
                original.panic = Some(payload);
                original.refuse(TokenizerConstructionCause::Panic);
                false
            }
        }
    }

    pub(crate) fn from_metadata(
        original: &mut ContractConstruction,
        metadata: &[MetadataEntry],
        source_model_sha256: [u8; 32],
    ) -> bool {
        // **An encoder may declare no template** (jina's MLX embedding repository declares none; TF-P02-079 slice 4): an
        // encoder never frames a conversation, so for a family served as one an absent template is an empty one. Every
        // generator still has to declare one, and a declared one must not be empty.
        let encoder = tenta_model_formats::family_of_metadata(metadata)
            .is_some_and(tenta_core_types::ModelFamily::is_encoder);
        Self::from_declared(original, metadata, source_model_sha256, None, encoder)
    }

    /// The contract a file declares under a rule: the one its `tokenizer.ggml.model` names when `rule` is `None`.
    ///
    /// [`Self::from_metadata`] is the only production caller and names no rule. A named rule lets this crate's own
    /// tests read a vocabulary under a rule its model key does not name, through exactly the same checks.
    pub(crate) fn from_declared(
        original: &mut ContractConstruction,
        metadata: &[MetadataEntry],
        source_model_sha256: [u8; 32],
        rule: Option<ContractRule>,
        template_may_be_absent: bool,
    ) -> bool {
        if original.entered || original.refusal.is_some() {
            return false;
        }
        original.entered = true;
        let reply = (|| -> Result<Self, TokenizerError> {
            let tokens = required_array(metadata, "tokenizer.ggml.tokens", ValueType::String)?;
            if tokens == 0 {
                return Err(TokenizerError::InvalidCardinality("vocabulary"));
            }
            let token_types =
                required_array(metadata, "tokenizer.ggml.token_type", ValueType::Int32)?;
            if token_types != tokens {
                return Err(TokenizerError::InvalidCardinality("token types"));
            }
            let model = required_string(metadata, "tokenizer.ggml.model")?;
            // `None` only for `gemma4`, which declares no pre-tokenizer; any other model without
            // the key is refused here, as it always was.
            let pre_tokenizer = if model == GEMMA4_MODEL {
                optional_string(metadata, "tokenizer.ggml.pre")?
            } else {
                Some(required_string(metadata, "tokenizer.ggml.pre")?)
            };
            let chat_format = optional_string(metadata, "tokenizer.chat_format")?.unwrap_or("");
            let template_declared = metadata
                .iter()
                .any(|entry| entry.key == "tokenizer.chat_template");
            if !chat_format.is_empty() && template_declared {
                return Err(TokenizerError::MalformedSource(
                    "a file declares both a chat template and a chat format",
                ));
            }
            let template =
                if (template_may_be_absent || !chat_format.is_empty()) && !template_declared {
                    ""
                } else {
                    let template = required_string(metadata, "tokenizer.chat_template")?;
                    if template.is_empty() {
                        return Err(TokenizerError::EmptyRequiredString);
                    }
                    template
                };
            // A declared pre-tokenizer must say something; only an absent one may be empty, and
            // only for `gemma4`.
            if model.is_empty() || pre_tokenizer.is_some_and(str::is_empty) {
                return Err(TokenizerError::EmptyRequiredString);
            }
            let rule = match rule.or_else(|| ContractRule::of_model(model)) {
                Some(rule) => rule,
                None => {
                    return Err(TokenizerError::UnsupportedAlgorithm {
                        model: model.to_owned(),
                        pre_tokenizer: pre_tokenizer.unwrap_or("").to_owned(),
                    });
                }
            };
            // **A beginning-of-sequence token only when the file declares one** (the ADR-0012
            // amendment of 2026-10-07): a file without `bos_token_id` holds `None`, and one whose
            // template spells `bos_token` while declaring none is refused, naming the key.
            let bos = optional_u32(metadata, "tokenizer.ggml.bos_token_id")?;
            if bos.is_none()
                && (rule != ContractRule::RankedByteLevel || template.contains("bos_token"))
            {
                return Err(TokenizerError::MissingKey("tokenizer.ggml.bos_token_id"));
            }
            let pre_tokenizer = pre_tokenizer.unwrap_or("");
            let special_tokens = SpecialTokenIds {
                bos,
                eos: required_u32(metadata, "tokenizer.ggml.eos_token_id")?,
                unknown: optional_u32(metadata, "tokenizer.ggml.unknown_token_id")?,
                padding: optional_u32(metadata, "tokenizer.ggml.padding_token_id")?,
            };
            for token in [
                special_tokens.bos,
                Some(special_tokens.eos),
                special_tokens.unknown,
                special_tokens.padding,
            ]
            .into_iter()
            .flatten()
            {
                if u64::from(token) >= tokens {
                    return Err(TokenizerError::SpecialTokenOutOfRange(token));
                }
            }

            let (kind, score_count, merge_count, add_bos, add_eos) = match rule {
                ContractRule::ScoredPieces => {
                    let scores =
                        required_array(metadata, "tokenizer.ggml.scores", ValueType::Float32)?;
                    if scores != tokens {
                        return Err(TokenizerError::InvalidCardinality("scores"));
                    }
                    (
                        TokenizerKind::SentencePiece,
                        Some(scores),
                        None,
                        required_bool(metadata, "tokenizer.ggml.add_bos_token")?,
                        required_bool(metadata, "tokenizer.ggml.add_eos_token")?,
                    )
                }
                ContractRule::RankedByteLevel => {
                    let merges =
                        required_array(metadata, "tokenizer.ggml.merges", ValueType::String)?;
                    if merges == 0 {
                        return Err(TokenizerError::InvalidCardinality("merges"));
                    }
                    (
                        TokenizerKind::BytePairEncoding,
                        None,
                        Some(merges),
                        optional_bool(metadata, "tokenizer.ggml.add_bos_token")?.unwrap_or(false),
                        optional_bool(metadata, "tokenizer.ggml.add_eos_token")?.unwrap_or(false),
                    )
                }
                // **Both arrays.** The merges are the algorithm; the scores are carried by the
                // file (every one is -1000 in EmbeddingGemma 2's) and never read, so they are
                // admitted when their count is right and their absence changes nothing. The
                // beginning is declared. The end is declared by EmbeddingGemma 2's file, whose
                // pipeline adds an EOS; Gemma 4's chat file states no `add_eos_token`, and an absent
                // key adds none, as llama.cpp and the release's own tokenizer both read it.
                ContractRule::Gemma4 => {
                    let merges =
                        required_array(metadata, "tokenizer.ggml.merges", ValueType::String)?;
                    if merges == 0 {
                        return Err(TokenizerError::InvalidCardinality("merges"));
                    }
                    let scores =
                        optional_array(metadata, "tokenizer.ggml.scores", ValueType::Float32)?;
                    if scores.is_some_and(|scores| scores != tokens) {
                        return Err(TokenizerError::InvalidCardinality("scores"));
                    }
                    (
                        TokenizerKind::SentencePiece,
                        scores,
                        Some(merges),
                        required_bool(metadata, "tokenizer.ggml.add_bos_token")?,
                        optional_bool(metadata, "tokenizer.ggml.add_eos_token")?.unwrap_or(false),
                    )
                }
            };
            // A file that asks for a BOS to be added must name it.
            if special_tokens.bos.is_none() && add_bos {
                return Err(TokenizerError::MissingKey("tokenizer.ggml.bos_token_id"));
            }

            original.model = Some(model.to_owned());
            original.pre_tokenizer = Some(pre_tokenizer.to_owned());
            original.template = Some(template.to_owned());
            let chat_template_sha256 = Sha256::digest(template.as_bytes()).into();
            let parts = (
                original.model.take(),
                original.pre_tokenizer.take(),
                original.template.take(),
            );
            let (model, pre_tokenizer, chat_template) = match parts {
                (Some(model), Some(pre_tokenizer), Some(template)) => {
                    (model, pre_tokenizer, template)
                }
                (model, pre_tokenizer, template) => {
                    original.model = model;
                    original.pre_tokenizer = pre_tokenizer;
                    original.template = template;
                    return Err(TokenizerError::MalformedSource(
                        "original contract strings are absent",
                    ));
                }
            };
            Ok(Self {
                kind,
                source_model_sha256,
                model,
                pre_tokenizer,
                vocabulary_size: tokens,
                score_count,
                token_type_count: token_types,
                merge_count,
                special_tokens,
                add_bos,
                add_eos,
                chat_template,
                chat_template_sha256,
                chat_format: chat_format.to_owned(),
            })
        })();
        match reply {
            Ok(contract) => original.completed = Some(contract),
            Err(cause) => original.refusal = Some(cause),
        }
        original.returned = true;
        original.refusal.is_none()
    }
}

fn required_entry<'a>(
    metadata: &'a [MetadataEntry],
    key: &'static str,
) -> Result<&'a MetadataEntry, TokenizerError> {
    metadata
        .iter()
        .find(|entry| entry.key == key)
        .ok_or(TokenizerError::MissingKey(key))
}

fn required_string<'a>(
    metadata: &'a [MetadataEntry],
    key: &'static str,
) -> Result<&'a str, TokenizerError> {
    let entry = required_entry(metadata, key)?;
    match (&entry.value_type, &entry.value) {
        (ValueType::String, MetadataValue::String(value)) => Ok(value),
        _ => Err(TokenizerError::WrongType(key)),
    }
}

fn optional_string<'a>(
    metadata: &'a [MetadataEntry],
    key: &'static str,
) -> Result<Option<&'a str>, TokenizerError> {
    if !metadata.iter().any(|entry| entry.key == key) {
        return Ok(None);
    }
    required_string(metadata, key).map(Some)
}

fn optional_array(
    metadata: &[MetadataEntry],
    key: &'static str,
    expected_element: ValueType,
) -> Result<Option<u64>, TokenizerError> {
    if !metadata.iter().any(|entry| entry.key == key) {
        return Ok(None);
    }
    required_array(metadata, key, expected_element).map(Some)
}

fn required_array(
    metadata: &[MetadataEntry],
    key: &'static str,
    expected_element: ValueType,
) -> Result<u64, TokenizerError> {
    let entry = required_entry(metadata, key)?;
    match (&entry.value_type, &entry.value) {
        (
            ValueType::Array,
            MetadataValue::Array {
                element_type,
                elements,
            },
        ) if *element_type == expected_element => Ok(*elements),
        _ => Err(TokenizerError::WrongType(key)),
    }
}

fn required_u32(metadata: &[MetadataEntry], key: &'static str) -> Result<u32, TokenizerError> {
    optional_u32(metadata, key)?.ok_or(TokenizerError::MissingKey(key))
}

fn optional_u32(
    metadata: &[MetadataEntry],
    key: &'static str,
) -> Result<Option<u32>, TokenizerError> {
    let Some(entry) = metadata.iter().find(|entry| entry.key == key) else {
        return Ok(None);
    };
    match (&entry.value_type, &entry.value) {
        (ValueType::Uint32, MetadataValue::Unsigned(value)) => u32::try_from(*value)
            .map(Some)
            .map_err(|_| TokenizerError::WrongType(key)),
        _ => Err(TokenizerError::WrongType(key)),
    }
}

fn required_bool(metadata: &[MetadataEntry], key: &'static str) -> Result<bool, TokenizerError> {
    optional_bool(metadata, key)?.ok_or(TokenizerError::MissingKey(key))
}

fn optional_bool(
    metadata: &[MetadataEntry],
    key: &'static str,
) -> Result<Option<bool>, TokenizerError> {
    let Some(entry) = metadata.iter().find(|entry| entry.key == key) else {
        return Ok(None);
    };
    match (&entry.value_type, &entry.value) {
        (ValueType::Bool, MetadataValue::Bool(value)) => Ok(Some(*value)),
        _ => Err(TokenizerError::WrongType(key)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(key: &str, value_type: ValueType, value: MetadataValue) -> MetadataEntry {
        MetadataEntry {
            key: key.to_owned(),
            value_type,
            value,
        }
    }

    /// The three vocabularies a fixture is written as.
    #[derive(Clone, Copy, Debug)]
    enum Vocabulary {
        /// `llama`: scores, framing declared.
        Scored,
        /// `gpt2`: merges.
        ByteLevel,
    }

    fn base(vocabulary: Vocabulary) -> Vec<MetadataEntry> {
        let model = match vocabulary {
            Vocabulary::Scored => "llama",
            Vocabulary::ByteLevel => "gpt2",
        };
        let mut metadata = vec![
            entry(
                "tokenizer.ggml.model",
                ValueType::String,
                MetadataValue::String(model.to_owned()),
            ),
            entry(
                "tokenizer.ggml.pre",
                ValueType::String,
                MetadataValue::String("pre".to_owned()),
            ),
            entry(
                "tokenizer.ggml.tokens",
                ValueType::Array,
                MetadataValue::Array {
                    element_type: ValueType::String,
                    elements: 4,
                },
            ),
            entry(
                "tokenizer.ggml.token_type",
                ValueType::Array,
                MetadataValue::Array {
                    element_type: ValueType::Int32,
                    elements: 4,
                },
            ),
            entry(
                "tokenizer.ggml.bos_token_id",
                ValueType::Uint32,
                MetadataValue::Unsigned(1),
            ),
            entry(
                "tokenizer.ggml.eos_token_id",
                ValueType::Uint32,
                MetadataValue::Unsigned(2),
            ),
            entry(
                "tokenizer.chat_template",
                ValueType::String,
                MetadataValue::String("template".to_owned()),
            ),
        ];
        match vocabulary {
            Vocabulary::Scored => {
                metadata.extend([
                    entry(
                        "tokenizer.ggml.scores",
                        ValueType::Array,
                        MetadataValue::Array {
                            element_type: ValueType::Float32,
                            elements: 4,
                        },
                    ),
                    entry(
                        "tokenizer.ggml.add_bos_token",
                        ValueType::Bool,
                        MetadataValue::Bool(true),
                    ),
                    entry(
                        "tokenizer.ggml.add_eos_token",
                        ValueType::Bool,
                        MetadataValue::Bool(false),
                    ),
                ]);
            }
            Vocabulary::ByteLevel => metadata.push(entry(
                "tokenizer.ggml.merges",
                ValueType::Array,
                MetadataValue::Array {
                    element_type: ValueType::String,
                    elements: 3,
                },
            )),
        }
        metadata
    }

    #[test]
    fn both_profile_contracts_are_accepted() {
        let bielik_metadata = base(Vocabulary::Scored);
        let mut bielik_original = ContractConstruction::prepare();
        assert!(TokenizerContract::from_metadata(
            &mut bielik_original,
            &bielik_metadata,
            [7; 32],
        ));
        let bielik = bielik_original.completed.as_ref().expect("Bielik contract");
        assert_eq!(bielik.kind, TokenizerKind::SentencePiece);
        assert_eq!(bielik.score_count, Some(4));

        let qwen_metadata = base(Vocabulary::ByteLevel);
        let mut qwen_original = ContractConstruction::prepare();
        assert!(TokenizerContract::from_metadata(
            &mut qwen_original,
            &qwen_metadata,
            [7; 32],
        ));
        let qwen = qwen_original.completed.as_ref().expect("Qwen contract");
        assert_eq!(qwen.kind, TokenizerKind::BytePairEncoding);
        assert_eq!(qwen.merge_count, Some(3));
    }

    /// **The rule is the file's own `tokenizer.ggml.model`, and only an encoder may leave out its template** (ADR-0070):
    /// a model this crate computes no algorithm for is refused by name, and the template's absence is read by the family
    /// `general.architecture` names, never by a pinned identity.
    #[test]
    fn the_rule_and_the_templates_absence_are_read_from_the_file() {
        let mut unknown = base(Vocabulary::Scored);
        unknown
            .iter_mut()
            .find(|entry| entry.key == "tokenizer.ggml.model")
            .expect("the model key")
            .value = MetadataValue::String("bert".to_owned());
        let mut original = ContractConstruction::prepare();
        assert!(!TokenizerContract::from_metadata(
            &mut original,
            &unknown,
            [7; 32]
        ));
        assert_eq!(
            original.refusal,
            Some(TokenizerError::UnsupportedAlgorithm {
                model: "bert".to_owned(),
                pre_tokenizer: "pre".to_owned(),
            })
        );
        for (architecture, admitted) in [("qwen3", true), ("qwen35", false), ("unnamed", false)] {
            let mut metadata = base(Vocabulary::ByteLevel);
            metadata.retain(|entry| entry.key != "tokenizer.chat_template");
            metadata.push(entry(
                "general.architecture",
                ValueType::String,
                MetadataValue::String(architecture.to_owned()),
            ));
            let mut original = ContractConstruction::prepare();
            assert_eq!(
                TokenizerContract::from_metadata(&mut original, &metadata, [7; 32]),
                admitted,
                "{architecture}: {:?}",
                original.refusal
            );
        }
    }

    #[test]
    fn missing_keys_fail_closed() {
        let mut metadata = base(Vocabulary::Scored);
        metadata.retain(|entry| entry.key != "tokenizer.ggml.tokens");
        let mut original = ContractConstruction::prepare();
        assert!(!TokenizerContract::from_metadata(
            &mut original,
            &metadata,
            [7; 32],
        ));
        assert_eq!(
            original.refusal.as_ref(),
            Some(&TokenizerError::MissingKey("tokenizer.ggml.tokens"))
        );
    }

    #[test]
    fn wrong_types_and_cardinalities_fail_closed() {
        let mut metadata = base(Vocabulary::ByteLevel);
        let types = metadata
            .iter_mut()
            .find(|entry| entry.key == "tokenizer.ggml.token_type")
            .expect("token types");
        types.value = MetadataValue::Array {
            element_type: ValueType::Int32,
            elements: 3,
        };
        let mut original = ContractConstruction::prepare();
        assert!(!TokenizerContract::from_metadata(
            &mut original,
            &metadata,
            [7; 32],
        ));
        assert_eq!(
            original.refusal.as_ref(),
            Some(&TokenizerError::InvalidCardinality("token types"))
        );
    }

    /// A key that is present but empty is not a key that is present.
    ///
    /// `required_string` only refuses an *absent* key; the emptiness check is a second guard, and
    /// it had no test. An empty `tokenizer.ggml.model` would otherwise reach
    /// `TokenizerAlgorithm::from_metadata` and be refused there as an unsupported algorithm, which
    /// names the wrong problem — and an empty `tokenizer.chat_template` would be hashed into the
    /// contract as the digest of nothing.
    #[test]
    fn a_required_string_that_is_present_but_empty_is_refused() {
        for key in [
            "tokenizer.ggml.model",
            "tokenizer.ggml.pre",
            "tokenizer.chat_template",
        ] {
            let mut metadata = base(Vocabulary::Scored);
            let entry = metadata
                .iter_mut()
                .find(|entry| entry.key == key)
                .expect("the key under test");
            entry.value = MetadataValue::String(String::new());
            let mut original = ContractConstruction::prepare();
            assert!(!TokenizerContract::from_metadata(
                &mut original,
                &metadata,
                [7; 32],
            ));
            assert_eq!(
                original.refusal.as_ref(),
                Some(&TokenizerError::EmptyRequiredString),
                "{key} is empty and that is not a value"
            );
        }
    }

    /// The template the contract keeps is the one its digest was taken over.
    ///
    /// **The contract read `tokenizer.chat_template` from its first version and threw the bytes
    /// away**, keeping only the digest — so the tree could say that the template had not changed
    /// and nothing in it could say what the template was. Chapter 20 puts the conversation template
    /// inside the model configuration, which makes it a property of the file exactly as the
    /// vocabulary is, so it is carried. This asserts the two halves are one fact: the bytes kept
    /// are the bytes hashed.
    ///
    /// **Mutation, `contract.rs`: keep `String::new()` instead of `template.to_owned()`.** The
    /// first assertion fails; the digest, taken over the metadata string rather than over the
    /// field, still matches nothing that is readable.
    ///
    /// **Mutation, `contract.rs`: hash `self.chat_template` after trimming it.** The second
    /// assertion fails, which is the half that makes a template change a contract change.
    #[test]
    fn the_kept_template_is_the_one_the_digest_was_taken_over() {
        const DECLARED: &str = "{{bos_token}}{% for m in messages %}{{ m['role'] }}{% endfor %}";
        let mut metadata = base(Vocabulary::Scored);
        let entry = metadata
            .iter_mut()
            .find(|entry| entry.key == "tokenizer.chat_template")
            .expect("the declared template");
        entry.value = MetadataValue::String(DECLARED.to_owned());

        let mut contract_original = ContractConstruction::prepare();
        assert!(TokenizerContract::from_metadata(
            &mut contract_original,
            &metadata,
            [7; 32],
        ));
        let contract = contract_original
            .completed
            .as_ref()
            .expect("a contract over a file that declares a template");

        assert_eq!(contract.chat_template, DECLARED);
        assert_eq!(
            contract.chat_template_sha256,
            <[u8; 32]>::from(Sha256::digest(DECLARED.as_bytes()))
        );

        // A file that declares no template at all is refused, not served under a shape somebody
        // chose for it: `required_string` names the key that is missing.
        let mut without = base(Vocabulary::Scored);
        without.retain(|entry| entry.key != "tokenizer.chat_template");
        let mut original = ContractConstruction::prepare();
        assert!(!TokenizerContract::from_metadata(
            &mut original,
            &without,
            [7; 32],
        ));
        assert_eq!(
            original.refusal.as_ref(),
            Some(&TokenizerError::MissingKey("tokenizer.chat_template"))
        );
    }

    /// **A GGUF's `tokenizer.chat_format` is ignored** (ADR-0051 amendment of 2026-12-10): a file that carries both a
    /// template and the key loads as it did before, by its template, and a file with the key and no template is
    /// refused for the missing template; only a release directory's document (`GgufDocument::is_release`) keeps the key.
    #[test]
    fn a_gguf_read_ignores_a_declared_chat_format() {
        let format = entry(
            "tokenizer.chat_format",
            ValueType::String,
            MetadataValue::String("qwen4-chat".to_owned()),
        );
        let mut both = base(Vocabulary::ByteLevel);
        both.push(format.clone());
        let mut original = ContractConstruction::prepare();
        assert!(TokenizerContract::from_metadata(
            &mut original,
            &without_declared_format(&both),
            [7; 32],
        ));
        let contract = original.completed.as_ref().expect("a contract");
        assert_eq!(contract.chat_format, "");
        assert_eq!(contract.chat_template, "template");

        let mut format_only = base(Vocabulary::ByteLevel);
        format_only.retain(|entry| entry.key != "tokenizer.chat_template");
        format_only.push(format);
        let mut original = ContractConstruction::prepare();
        assert!(!TokenizerContract::from_metadata(
            &mut original,
            &without_declared_format(&format_only),
            [7; 32],
        ));
        assert_eq!(
            original.refusal.as_ref(),
            Some(&TokenizerError::MissingKey("tokenizer.chat_template"))
        );
        // the release door's read keeps the key
        let mut original = ContractConstruction::prepare();
        assert!(TokenizerContract::from_metadata(
            &mut original,
            &format_only,
            [7; 32],
        ));
        assert_eq!(
            original.completed.as_ref().expect("a contract").chat_format,
            "qwen4-chat"
        );
    }

    /// EmbeddingGemma 2's keys, shrunk: `gemma4`, no `tokenizer.ggml.pre`, scores and merges, and
    /// both framing flags declared.
    fn gemma4_metadata() -> Vec<MetadataEntry> {
        let mut metadata = base(Vocabulary::Scored);
        metadata.retain(|entry| entry.key != "tokenizer.ggml.pre");
        let model = metadata
            .iter_mut()
            .find(|entry| entry.key == "tokenizer.ggml.model")
            .expect("the model key");
        model.value = MetadataValue::String(GEMMA4_MODEL.to_owned());
        metadata.push(entry(
            "tokenizer.ggml.merges",
            ValueType::Array,
            MetadataValue::Array {
                element_type: ValueType::String,
                elements: 3,
            },
        ));
        metadata
    }

    fn gemma4_contract(metadata: &[MetadataEntry]) -> ContractConstruction {
        let mut original = ContractConstruction::prepare();
        TokenizerContract::from_declared(
            &mut original,
            metadata,
            [7; 32],
            Some(ContractRule::Gemma4),
            false,
        );
        original
    }

    /// **Mutation caught (`contract.rs`): `tokenizer.ggml.pre` read with `required_string` for
    /// `gemma4` as for every other model.** The first contract refused
    /// `MissingKey("tokenizer.ggml.pre")` and the test failed at its first `expect`.
    #[test]
    fn a_gemma4_file_declares_no_pre_tokenizer_and_both_arrays() {
        let original = gemma4_contract(&gemma4_metadata());
        let contract = original.completed.as_ref().expect("the gemma4 contract");
        assert_eq!(contract.model, "gemma4");
        assert_eq!(
            contract.pre_tokenizer, "",
            "absent, which only gemma4 may be"
        );
        assert_eq!(contract.kind, TokenizerKind::SentencePiece);
        assert_eq!(
            (contract.score_count, contract.merge_count),
            (Some(4), Some(3))
        );
        assert!(contract.add_bos && !contract.add_eos);

        // The scores are never read, so a file without them loses nothing; a wrong count is
        // still a wrong file.
        let mut without_scores = gemma4_metadata();
        without_scores.retain(|entry| entry.key != "tokenizer.ggml.scores");
        let original = gemma4_contract(&without_scores);
        let contract = original
            .completed
            .as_ref()
            .expect("a contract without scores");
        assert_eq!(
            (contract.score_count, contract.merge_count),
            (None, Some(3))
        );
        let mut short_scores = gemma4_metadata();
        short_scores
            .iter_mut()
            .find(|entry| entry.key == "tokenizer.ggml.scores")
            .expect("the scores")
            .value = MetadataValue::Array {
            element_type: ValueType::Float32,
            elements: 3,
        };
        assert_eq!(
            gemma4_contract(&short_scores).refusal,
            Some(TokenizerError::InvalidCardinality("scores"))
        );

        // A declared pre-tokenizer must still say something.
        let mut empty_pre = gemma4_metadata();
        empty_pre.push(entry(
            "tokenizer.ggml.pre",
            ValueType::String,
            MetadataValue::String(String::new()),
        ));
        assert_eq!(
            gemma4_contract(&empty_pre).refusal,
            Some(TokenizerError::EmptyRequiredString)
        );
    }

    /// The merges are the algorithm and the beginning is the model's own: neither may be absent. The end
    /// may be: Gemma 4's chat file (ADR-0016 amendment of 2026-12-02) states no `add_eos_token`, and the
    /// contract reads an absent key as no end, as llama.cpp and the release's own tokenizer do; the
    /// tokenizer still holds it undeclared (`AddedTokenDeclaration::Undeclared`), so a caller that asks for
    /// the model's own framing is refused rather than handed a guess.
    ///
    /// **Mutation caught (`contract.rs`): the `gemma4` rule reading `add_bos_token` with
    /// `optional_bool(..).unwrap_or(false)`.** The second refusal below became a contract that adds no BOS,
    /// and the assertion failed.
    #[test]
    fn a_gemma4_file_must_declare_its_merges_and_its_beginning() {
        for key in ["tokenizer.ggml.merges", "tokenizer.ggml.add_bos_token"] {
            let mut metadata = gemma4_metadata();
            metadata.retain(|entry| entry.key != key);
            assert_eq!(
                gemma4_contract(&metadata).refusal,
                Some(TokenizerError::MissingKey(key)),
                "{key}"
            );
        }
        let mut metadata = gemma4_metadata();
        metadata.retain(|entry| entry.key != "tokenizer.ggml.add_eos_token");
        let contract = gemma4_contract(&metadata);
        assert_eq!(contract.refusal, None);
        let contract = contract.completed.expect("a contract with no stated end");
        assert!(contract.add_bos && !contract.add_eos);
    }

    #[test]
    fn gemma4_requires_bos_when_declared_framing_is_disabled() {
        let mut metadata = gemma4_metadata();
        metadata.retain(|entry| entry.key != "tokenizer.ggml.bos_token_id");
        let framing = metadata
            .iter_mut()
            .find(|entry| entry.key == "tokenizer.ggml.add_bos_token")
            .expect("framing key");
        framing.value = MetadataValue::Bool(false);
        assert_eq!(
            gemma4_contract(&metadata).refusal,
            Some(TokenizerError::MissingKey("tokenizer.ggml.bos_token_id"))
        );
    }

    /// **The relaxation is `gemma4`'s alone.** Every other model, under every rule — the `gemma4`
    /// rule included — still has to declare its pre-tokenizer, and a model name that is merely
    /// close to `gemma4` gets nothing.
    ///
    /// **Mutation caught (`contract.rs`): `tokenizer.ggml.pre` read with `optional_string` for
    /// every model.** The first contract below (`llama` under Bielik's rule) completed and the
    /// test failed.
    #[test]
    fn every_other_model_still_has_to_declare_its_pre_tokenizer() {
        for (profile, model) in [
            (Vocabulary::Scored, "llama"),
            (Vocabulary::ByteLevel, "gpt2"),
            (Vocabulary::Scored, "gemma"),
            (Vocabulary::ByteLevel, "gemma4 "),
            (Vocabulary::Scored, "GEMMA4"),
        ] {
            let mut metadata = base(profile);
            metadata.retain(|entry| entry.key != "tokenizer.ggml.pre");
            metadata
                .iter_mut()
                .find(|entry| entry.key == "tokenizer.ggml.model")
                .expect("the model key")
                .value = MetadataValue::String(model.to_owned());
            let mut original = ContractConstruction::prepare();
            assert!(!TokenizerContract::from_metadata(
                &mut original,
                &metadata,
                [7; 32],
            ));
            assert_eq!(
                original.refusal,
                Some(TokenizerError::MissingKey("tokenizer.ggml.pre")),
                "{model} under {profile:?}"
            );
        }
        let mut llama = gemma4_metadata();
        llama
            .iter_mut()
            .find(|entry| entry.key == "tokenizer.ggml.model")
            .expect("the model key")
            .value = MetadataValue::String("llama".to_owned());
        assert_eq!(
            gemma4_contract(&llama).refusal,
            Some(TokenizerError::MissingKey("tokenizer.ggml.pre")),
            "the gemma4 rule does not relax the key for another model"
        );
    }

    #[test]
    fn special_tokens_must_be_inside_the_vocabulary() {
        let mut metadata = base(Vocabulary::Scored);
        let bos = metadata
            .iter_mut()
            .find(|entry| entry.key == "tokenizer.ggml.bos_token_id")
            .expect("BOS token");
        bos.value = MetadataValue::Unsigned(4);
        let mut original = ContractConstruction::prepare();
        assert!(!TokenizerContract::from_metadata(
            &mut original,
            &metadata,
            [7; 32],
        ));
        assert_eq!(
            original.refusal.as_ref(),
            Some(&TokenizerError::SpecialTokenOutOfRange(4))
        );
    }

    /// **BOS is optional: a file that declares none holds `None`, one that declares it holds its
    /// id, and a file is refused, naming the key, only when a BOS would be needed and it declares
    /// none** (the ADR-0012 amendment of 2026-10-07, accepted by the PM): a template that spells
    /// `bos_token`, or a file that asks for a BOS to be added. The rule is the same for every
    /// identity — the Qwen3.5 files are one case of it, not an exception.
    ///
    /// **Mutations.** Read an absent BOS as the end token (the alias this replaced), drop either
    /// refusal branch, or require the key again: an assertion below fails.
    #[test]
    fn bos_is_optional_and_refused_only_when_a_file_needs_one() {
        let without_bos = |profile| {
            let mut metadata = base(profile);
            metadata.retain(|entry| entry.key != "tokenizer.ggml.bos_token_id");
            metadata
        };
        let contract_of = |metadata: &[MetadataEntry], _: Vocabulary| {
            let mut original = ContractConstruction::prepare();
            let built = TokenizerContract::from_metadata(&mut original, metadata, [7; 32]);
            (built, original)
        };
        // Missing: `None`, for the Qwen3.5 file and for any other identity alike.
        let vocabulary = Vocabulary::ByteLevel;
        let (built, original) = contract_of(&without_bos(vocabulary), vocabulary);
        assert!(built, "{vocabulary:?}: {:?}", original.refusal);
        let contract = original.completed.as_ref().expect("a contract");
        assert_eq!(contract.special_tokens.bos, None, "{vocabulary:?}");
        assert!(!contract.add_bos);
        // Present: its id.
        let profile = Vocabulary::ByteLevel;
        let (built, original) = contract_of(&base(profile), profile);
        assert!(built);
        assert_eq!(
            original
                .completed
                .as_ref()
                .expect("a contract")
                .special_tokens
                .bos,
            Some(1)
        );

        let mut spelled = without_bos(profile);
        spelled
            .iter_mut()
            .find(|entry| entry.key == "tokenizer.chat_template")
            .expect("the template")
            .value = MetadataValue::String("{{ bos_token }}{{ messages }}".to_owned());
        let mut added = without_bos(profile);
        added.push(entry(
            "tokenizer.ggml.add_bos_token",
            ValueType::Bool,
            MetadataValue::Bool(true),
        ));
        for (why, metadata, profile) in [
            ("a template that spells bos_token", spelled, profile),
            ("a file that asks for a BOS", added, profile),
            (
                "Bielik, which asks for one, without the key",
                without_bos(Vocabulary::Scored),
                Vocabulary::Scored,
            ),
        ] {
            let (built, original) = contract_of(&metadata, profile);
            assert!(!built, "{why} was admitted");
            assert_eq!(
                original.refusal.as_ref(),
                Some(&TokenizerError::MissingKey("tokenizer.ggml.bos_token_id")),
                "{why}"
            );
        }
    }
}
