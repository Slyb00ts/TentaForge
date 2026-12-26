// =============================================================================
// File: vocabulary_source.rs
// Description: Lifting the vocabulary out of an admitted GGUF document, and the bounds on it.
// Example: cargo test -p tenta-tokenizer vocabulary_source
// =============================================================================

//! There is one parser over a model file, and it is `tenta_model_formats`'. This crate used to
//! carry a second walk over the metadata block because the document counted array elements and
//! walked past their contents; `TF-P02-023` made the reader keep them, and the walk is gone.
//!
//! These tests build a GGUF byte for byte, admit it with the real reader, and then ask this crate
//! for the vocabulary — so what they exercise is the whole path from bytes to pieces, and the
//! refusals they assert are refusals a crafted file actually produces rather than ones a struct
//! literal was posed into.

use crate::error::TokenizerError;
use crate::source::{RawVocabularyConstruction, VocabularyLimits, read_vocabulary};
use tenta_model_formats::{GgufDocument, GgufLimits, MetadataValue};

/// A GGUF container written by hand, with the metadata entries in the order they are added.
struct GgufWriter {
    entries: Vec<Vec<u8>>,
    tensors: Vec<String>,
}

impl GgufWriter {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            tensors: Vec::new(),
        }
    }

    /// Adds one 32-element `F32` tensor, which is 128 bytes of payload.
    fn tensor(mut self, name: &str) -> Self {
        self.tensors.push(name.to_owned());
        self
    }

    fn string(mut self, key: &str, value: &str) -> Self {
        let mut entry = key_header(key, 8);
        push_string(&mut entry, value.as_bytes());
        self.entries.push(entry);
        self
    }

    fn boolean(mut self, key: &str, value: bool) -> Self {
        let mut entry = key_header(key, 7);
        entry.push(u8::from(value));
        self.entries.push(entry);
        self
    }

    fn unsigned(mut self, key: &str, value: u32) -> Self {
        let mut entry = key_header(key, 4);
        entry.extend_from_slice(&value.to_le_bytes());
        self.entries.push(entry);
        self
    }

    fn strings(self, key: &str, values: &[&str]) -> Self {
        let raw: Vec<&[u8]> = values.iter().map(|value| value.as_bytes()).collect();
        self.byte_strings(key, &raw)
    }

    /// A string array whose elements are bytes, which is what a vocabulary piece is.
    fn byte_strings(mut self, key: &str, values: &[&[u8]]) -> Self {
        let mut entry = key_header(key, 9);
        entry.extend_from_slice(&8u32.to_le_bytes());
        entry.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            push_string(&mut entry, value);
        }
        self.entries.push(entry);
        self
    }

    fn signed_array(mut self, key: &str, values: &[i32]) -> Self {
        let mut entry = key_header(key, 9);
        entry.extend_from_slice(&5u32.to_le_bytes());
        entry.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            entry.extend_from_slice(&value.to_le_bytes());
        }
        self.entries.push(entry);
        self
    }

    fn float_array(mut self, key: &str, values: &[f32]) -> Self {
        let mut entry = key_header(key, 9);
        entry.extend_from_slice(&6u32.to_le_bytes());
        entry.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            entry.extend_from_slice(&value.to_le_bytes());
        }
        self.entries.push(entry);
        self
    }

    fn finish(self) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.entries.len() as u64).to_le_bytes());
        for entry in &self.entries {
            bytes.extend_from_slice(entry);
        }
        for (index, name) in self.tensors.iter().enumerate() {
            push_string(&mut bytes, name.as_bytes());
            bytes.extend_from_slice(&1u32.to_le_bytes());
            bytes.extend_from_slice(&32u64.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&(index as u64 * 128).to_le_bytes());
        }
        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
        bytes.extend(std::iter::repeat_n(0u8, 128 * self.tensors.len()));
        bytes
    }
}

fn key_header(key: &str, value_type: u32) -> Vec<u8> {
    let mut entry = Vec::new();
    push_string(&mut entry, key.as_bytes());
    entry.extend_from_slice(&value_type.to_le_bytes());
    entry
}

fn push_string(entry: &mut Vec<u8>, value: &[u8]) {
    entry.extend_from_slice(&(value.len() as u64).to_le_bytes());
    entry.extend_from_slice(value);
}

fn sentence_piece_file(tokens: &[&str], add_eos: bool) -> Vec<u8> {
    let types: Vec<i32> = tokens.iter().map(|_| 1).collect();
    let scores: Vec<f32> = tokens
        .iter()
        .enumerate()
        .map(|(index, _)| -(index as f32))
        .collect();
    let mut writer = GgufWriter::new()
        .string("tokenizer.ggml.model", "llama")
        .string("tokenizer.ggml.pre", "default")
        .strings("tokenizer.ggml.tokens", tokens)
        .signed_array("tokenizer.ggml.token_type", &types)
        .float_array("tokenizer.ggml.scores", &scores)
        .unsigned("tokenizer.ggml.bos_token_id", 0)
        .unsigned("tokenizer.ggml.eos_token_id", 0)
        .boolean("tokenizer.ggml.add_bos_token", true)
        .boolean("tokenizer.ggml.add_space_prefix", true)
        .string("tokenizer.chat_template", "{{bos_token}}")
        .tensor("output.weight")
        .tensor("token_embd.weight");
    if add_eos {
        writer = writer.boolean("tokenizer.ggml.add_eos_token", false);
    }
    writer.finish()
}

fn document(bytes: &[u8]) -> tenta_model_formats::GgufReadReady<&[u8]> {
    let mut original = tenta_model_formats::GgufReadConstruction::holding(
        tenta_model_formats::GgufReadInput::Reader {
            reader: bytes,
            file_len: bytes.len() as u64,
        },
        GgufLimits::default(),
    );
    GgufDocument::read(&mut original, None).expect("a hand-written GGUF must parse");
    let tenta_model_formats::GgufReadOutcome::Ready(ready) = original.into_ready() else {
        panic!("a hand-written GGUF must retain its completed source");
    };
    ready
}

#[test]
fn the_vocabulary_arrays_come_back_exactly_as_the_file_spells_them() {
    let tokens = ["<unk>", "\u{2581}Ala", "ma", "kota"];
    let bytes = sentence_piece_file(&tokens, true);
    let source = document(&bytes);
    let document = source.document();
    let mut original = RawVocabularyConstruction::prepare();
    assert!(read_vocabulary(
        &mut original,
        document,
        VocabularyLimits::default()
    ));
    let raw = original.raw.as_ref().expect("the actual raw vocabulary");

    let spelled: Vec<&[u8]> = raw.tokens.iter().map(|token| &**token).collect();
    let expected: Vec<&[u8]> = tokens.iter().map(|token| token.as_bytes()).collect();
    assert_eq!(spelled, expected, "the token texts are the file's");
    assert_eq!(raw.token_types, vec![1, 1, 1, 1]);
    assert_eq!(raw.scores, vec![-0.0, -1.0, -2.0, -3.0]);
    assert!(raw.merges.is_empty(), "a SentencePiece file declares none");
    assert_eq!(raw.declared_add_bos, Some(true));
    assert_eq!(raw.declared_add_eos, Some(false));
    assert_eq!(raw.declared_add_space_prefix, Some(true));
}

#[test]
fn a_piece_that_is_not_valid_utf8_on_its_own_survives_the_lift() {
    // The two halves of `ą`, as two pieces. A vocabulary is a list of byte strings, and a piece
    // that is only half a character is ordinary — the reader must not have turned these into text.
    let halves: &[&[u8]] = &[b"\xc4", b"\x85"];
    let bytes = GgufWriter::new()
        .string("tokenizer.ggml.model", "llama")
        .string("tokenizer.ggml.pre", "default")
        .byte_strings("tokenizer.ggml.tokens", halves)
        .signed_array("tokenizer.ggml.token_type", &[1, 1])
        .float_array("tokenizer.ggml.scores", &[0.0, -1.0])
        .unsigned("tokenizer.ggml.bos_token_id", 0)
        .unsigned("tokenizer.ggml.eos_token_id", 0)
        .boolean("tokenizer.ggml.add_bos_token", true)
        .boolean("tokenizer.ggml.add_space_prefix", true)
        .string("tokenizer.chat_template", "{{bos_token}}")
        .tensor("token_embd.weight")
        .finish();
    let source = document(&bytes);
    let document = source.document();
    let mut original = RawVocabularyConstruction::prepare();
    assert!(read_vocabulary(
        &mut original,
        document,
        VocabularyLimits::default()
    ));
    let raw = original.raw.as_ref().expect("the actual raw vocabulary");
    let spelled: Vec<&[u8]> = raw.tokens.iter().map(|token| &**token).collect();
    assert_eq!(spelled, halves);
}

#[test]
fn an_absent_key_reads_back_as_absent_and_not_as_false() {
    let bytes = sentence_piece_file(&["a"], false);
    let source = document(&bytes);
    let document = source.document();
    let mut original = RawVocabularyConstruction::prepare();
    assert!(read_vocabulary(
        &mut original,
        document,
        VocabularyLimits::default()
    ));
    let raw = original.raw.as_ref().expect("the actual raw vocabulary");
    assert_eq!(
        raw.declared_add_eos, None,
        "a file that says nothing about EOS must not be read as saying no"
    );
}

#[test]
fn the_count_the_document_reports_and_the_elements_it_hands_over_are_one_fact() {
    // What used to need a second walk and an entry-by-entry comparison is now a property of one
    // structure: the number `MetadataValue::Array` carries is computed from the elements beside it,
    // so there is no pair of numbers left that could drift apart.
    let bytes = sentence_piece_file(&["<unk>", "ala", "ma", "kota", "burego"], true);
    let source = document(&bytes);
    let document = source.document();
    let mut original = RawVocabularyConstruction::prepare();
    assert!(read_vocabulary(
        &mut original,
        document,
        VocabularyLimits::default()
    ));
    let raw = original.raw.as_ref().expect("the actual raw vocabulary");

    for (key, lifted) in [
        ("tokenizer.ggml.tokens", raw.tokens.len()),
        ("tokenizer.ggml.token_type", raw.token_types.len()),
        ("tokenizer.ggml.scores", raw.scores.len()),
    ] {
        let Some(MetadataValue::Array { elements, .. }) = document.metadata(key) else {
            panic!("{key} must be an array");
        };
        assert_eq!(*elements as usize, lifted, "{key} counts what it holds");
        assert_eq!(
            document.array(key).expect("elements are kept").len(),
            *elements,
            "{key} hands over as many elements as it counts"
        );
    }
}

#[test]
fn a_vocabulary_array_of_the_wrong_element_type_is_refused() {
    let bytes = GgufWriter::new()
        .string("tokenizer.ggml.model", "llama")
        .string("tokenizer.ggml.pre", "default")
        // The token list written as numbers. Nothing in it spells a piece.
        .signed_array("tokenizer.ggml.tokens", &[1, 2, 3])
        .signed_array("tokenizer.ggml.token_type", &[1, 1, 1])
        .float_array("tokenizer.ggml.scores", &[0.0, -1.0, -2.0])
        .unsigned("tokenizer.ggml.bos_token_id", 0)
        .unsigned("tokenizer.ggml.eos_token_id", 0)
        .boolean("tokenizer.ggml.add_bos_token", true)
        .boolean("tokenizer.ggml.add_space_prefix", true)
        .string("tokenizer.chat_template", "{{bos_token}}")
        .tensor("token_embd.weight")
        .finish();
    let source = document(&bytes);
    let document = source.document();
    let mut original = RawVocabularyConstruction::prepare();
    assert!(!read_vocabulary(
        &mut original,
        document,
        VocabularyLimits::default()
    ));
    assert_eq!(
        original.refusal.as_ref(),
        Some(&TokenizerError::WrongType("tokenizer.ggml.tokens"))
    );
}

#[test]
fn a_file_with_no_token_array_is_refused_by_name() {
    let bytes = GgufWriter::new()
        .string("tokenizer.ggml.model", "llama")
        .string("tokenizer.ggml.pre", "default")
        .signed_array("tokenizer.ggml.token_type", &[1, 1])
        .unsigned("tokenizer.ggml.bos_token_id", 0)
        .unsigned("tokenizer.ggml.eos_token_id", 0)
        .string("tokenizer.chat_template", "{{bos_token}}")
        .tensor("token_embd.weight")
        .finish();
    let source = document(&bytes);
    let document = source.document();
    let mut original = RawVocabularyConstruction::prepare();
    assert!(!read_vocabulary(
        &mut original,
        document,
        VocabularyLimits::default()
    ));
    assert_eq!(
        original.refusal.as_ref(),
        Some(&TokenizerError::MissingKey("tokenizer.ggml.tokens"))
    );
}

#[test]
fn an_array_past_the_allowance_is_refused() {
    let bytes = sentence_piece_file(&["a", "b", "c"], true);
    let source = document(&bytes);
    let document = source.document();
    let limits = VocabularyLimits {
        tokens: 2,
        ..VocabularyLimits::default()
    };
    let mut original = RawVocabularyConstruction::prepare();
    assert!(!read_vocabulary(&mut original, document, limits));
    assert_eq!(
        original.refusal.as_ref(),
        Some(&TokenizerError::LimitExceeded {
            what: "tokens",
            limit: 2,
            observed: 3,
        })
    );
}

#[test]
fn a_token_longer_than_the_entry_allowance_is_refused() {
    let long = "x".repeat(40);
    let bytes = sentence_piece_file(&["a", long.as_str()], true);
    let source = document(&bytes);
    let document = source.document();
    let limits = VocabularyLimits {
        entry_bytes: 16,
        ..VocabularyLimits::default()
    };
    let mut original = RawVocabularyConstruction::prepare();
    assert!(!read_vocabulary(&mut original, document, limits));
    assert_eq!(
        original.refusal.as_ref(),
        Some(&TokenizerError::LimitExceeded {
            what: "string bytes",
            limit: 16,
            observed: 40,
        })
    );
}

/// The constructor that does not open the file reads the vocabulary its own keys name (ADR-0070).
///
/// `TF-P02-024` routed a measured defect into this card: `tenta-tokenizer` could only be built from
/// a **path**, so a caller that had already admitted the model read and hashed the whole file a
/// second time. `Tokenizer::from_admitted_document` is that missing door. A file of any digest is
/// read by its own `tokenizer.ggml.model` and `tokenizer.ggml.pre`, never compared with a pinned identity, and its
/// contract carries the digest the reader computed.
#[test]
fn a_tokenizer_built_from_an_admitted_document_reads_the_files_own_keys() {
    let bytes = sentence_piece_file(&["<unk>", "\u{2581}Ala"], true);
    let source = document(&bytes);
    let document = source.document();
    let mut original = crate::tokenizer::TokenizerConstruction::prepare(
        document,
        crate::tokenizer::TokenizerConstructionPurpose::Tokenizer {
            vocabulary_limits: VocabularyLimits::default(),
        },
    );
    assert!(
        crate::tokenizer::Tokenizer::from_admitted_document(&mut original),
        "{:?}",
        original.refusal()
    );
}

#[test]
fn raw_score_refusal_retains_prior_tokens_and_types_and_fences_reentry() {
    let bytes = GgufWriter::new()
        .byte_strings("tokenizer.ggml.tokens", &[b"a", b"b"])
        .signed_array("tokenizer.ggml.token_type", &[1, 1])
        .signed_array("tokenizer.ggml.scores", &[0, 1])
        .tensor("token_embd.weight")
        .finish();
    let source = document(&bytes);
    let document = source.document();
    let mut original = RawVocabularyConstruction::prepare();
    assert!(!read_vocabulary(
        &mut original,
        document,
        VocabularyLimits::default()
    ));
    let raw = original.raw.as_ref().expect("the original prior arrays");
    assert_eq!(raw.tokens.len(), 2);
    assert_eq!(raw.token_types, [1, 1]);
    assert!(raw.scores.is_empty());
    let tokens = raw.tokens.as_ptr();
    let types = raw.token_types.as_ptr();
    let first = original.refusal.as_ref().expect("the actual score refusal") as *const _;
    assert_eq!(
        original.refusal.as_ref(),
        Some(&TokenizerError::WrongType("tokenizer.ggml.scores"))
    );
    assert!(!read_vocabulary(
        &mut original,
        document,
        VocabularyLimits::default()
    ));
    assert_eq!(
        original.refusal.as_ref().expect("same first cause") as *const _,
        first
    );
    let raw = original.raw.as_ref().expect("same original backing");
    assert_eq!(raw.tokens.as_ptr(), tokens);
    assert_eq!(raw.token_types.as_ptr(), types);
    assert!(raw.merges.is_empty());
}

#[test]
fn successful_reader_retry_keeps_tokenizer_source_healthy() {
    struct InterruptedOnce<'a> {
        bytes: &'a [u8],
        stage: u8,
    }
    impl std::io::Read for InterruptedOnce<'_> {
        fn read(&mut self, target: &mut [u8]) -> std::io::Result<usize> {
            if self.stage == 0 && !target.is_empty() {
                self.stage = 1;
                let prefix = target.len().min(2);
                return std::io::Read::read(&mut self.bytes, &mut target[..prefix]);
            }
            if self.stage == 1 {
                self.stage = 2;
                return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
            }
            std::io::Read::read(&mut self.bytes, target)
        }
    }
    let bytes = sentence_piece_file(&["<unk>", "\u{2581}Ala", "ma", "kota"], true);
    let mut read = tenta_model_formats::GgufReadConstruction::holding(
        tenta_model_formats::GgufReadInput::Reader {
            reader: InterruptedOnce {
                bytes: &bytes,
                stage: 0,
            },
            file_len: bytes.len() as u64,
        },
        GgufLimits::default(),
    );
    GgufDocument::read(&mut read, None).expect("the original reader retries Interrupted");
    assert!(
        read.refusal().is_none(),
        "a transient reply is not terminal"
    );
    let tenta_model_formats::GgufReadOutcome::Ready(source) = read.into_ready() else {
        panic!("the successful reader retains its whole completed source");
    };
    let healthy = document(&bytes);
    assert_eq!(source.document().digest(), healthy.document().digest());
    let metadata = source.document().metadata_entries().as_ptr();
    let original = crate::tokenizer::TokenizerConstruction::prepare(
        source,
        crate::tokenizer::TokenizerConstructionPurpose::ContractOnly,
    );
    assert!(original.source_refusal().is_none());
    assert_eq!(
        original.source().document().metadata_entries().as_ptr(),
        metadata,
    );
    assert!(original.cause().is_none());
}

#[test]
fn tekken_score_placeholders_are_zero_and_one_per_token_only_for_tekken() {
    let reads = |model, pre, scores: &[i32]| {
        let bytes = GgufWriter::new()
            .string("tokenizer.ggml.model", model)
            .string("tokenizer.ggml.pre", pre)
            .byte_strings("tokenizer.ggml.tokens", &[b"a", b"b"])
            .signed_array("tokenizer.ggml.token_type", &[1, 1])
            .signed_array("tokenizer.ggml.scores", scores)
            .tensor("token_embd.weight")
            .finish();
        let source = document(&bytes);
        let mut original = RawVocabularyConstruction::prepare();
        let accepted = read_vocabulary(
            &mut original,
            source.document(),
            VocabularyLimits::default(),
        );
        assert!(original.raw.as_ref().unwrap().scores.is_empty());
        accepted
    };
    assert!(reads("gpt2", "tekken-num3", &[0, 0]));
    assert!(!reads("gpt2", "tekken-num3", &[0]));
    assert!(!reads("gpt2", "tekken-num3", &[0, 1]));
    assert!(!reads("gpt2", "inkling2", &[0, 0]));
    assert!(!reads("llama", "tekken-num3", &[0, 0]));
}
