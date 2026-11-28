// =============================================================================
// File: components_meta.rs
// Description: The tokenizer and processor components of a bundle, and where a bundle came from.
// Example: TokenizerComponentContract::of(component, &contract)?
// =============================================================================

use crate::canonical::CanonicalWrite;
use crate::component::ModelComponentRef;
use crate::error::{ComponentCheck, ModelRuntimeRefusal, ModelRuntimeResult};
use crate::irbind::encode_semantic;
use std::fmt;
use tenta_core_types::{ContentHash, SchemaId, SecureTimestamp};
use tenta_kernels::{ProducerIdentity, PublisherIdentity};
use tenta_quant::RegisteredSemanticId;
use tenta_security::CanonicalWriter;
use tenta_tokenizer::{SpecialTokenIds, TokenizerContract, TokenizerKind};

/// How a tokenizer normalises text before it segments it.
///
/// The two strings a GGUF tokenizer carries — the model and the pre-tokenizer — are the normalising
/// facts, and chapter 19 makes the loader check them. They are kept as declared text rather than
/// parsed into a closed enum, because the set of pre-tokenizers is open and an unrecognised one
/// must compare unequal rather than fold into a nearest match.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizerNormalization {
    model: String,
    pre_tokenizer: String,
}

impl TokenizerNormalization {
    /// Records the pair. Only the Gemma4 contract may represent an absent pre-tokenizer by an
    /// empty string; tokenizer admission refuses a declared empty key before this signed claim.
    pub fn declared(model: &str, pre_tokenizer: &str) -> ModelRuntimeResult<Self> {
        if model.is_empty() || (pre_tokenizer.is_empty() && model != "gemma4") {
            return Err(ModelRuntimeRefusal::ComponentContractViolated {
                component: String::from("tokenizer"),
                check: ComponentCheck::TokenizerNormalization,
            });
        }
        Ok(Self {
            model: model.to_owned(),
            pre_tokenizer: pre_tokenizer.to_owned(),
        })
    }

    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    #[must_use]
    pub fn pre_tokenizer(&self) -> &str {
        &self.pre_tokenizer
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(&self.model);
        writer.text(&self.pre_tokenizer);
    }
}

/// The tokenizer as a component of the signed bundle.
///
/// Built from a `tenta_tokenizer::TokenizerContract` rather than from loose numbers, so the vocabulary
/// size, the special tokens and the chat template digest in the bundle are the ones the tokenizer
/// crate read out of the artifact — not a second transcription of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizerComponentContract {
    component: ModelComponentRef,
    kind: TokenizerKind,
    vocabulary_size: u64,
    special_tokens: SpecialTokenIds,
    normalization: TokenizerNormalization,
    chat_template_hash: ContentHash,
    add_bos: bool,
    add_eos: bool,
}

impl TokenizerComponentContract {
    /// Takes what the tokenizer crate read out of the artifact.
    pub fn of(
        component: ModelComponentRef,
        contract: &TokenizerContract,
    ) -> ModelRuntimeResult<Self> {
        let domain =
            SchemaId::new("tokenizer-chat-template", 1).map_err(ModelRuntimeRefusal::Core)?;
        Ok(Self {
            component,
            kind: contract.kind,
            vocabulary_size: contract.vocabulary_size,
            special_tokens: contract.special_tokens,
            normalization: TokenizerNormalization::declared(
                &contract.model,
                &contract.pre_tokenizer,
            )?,
            chat_template_hash: ContentHash::new(domain, contract.chat_template_sha256),
            add_bos: contract.add_bos,
            add_eos: contract.add_eos,
        })
    }

    #[must_use]
    pub const fn component(&self) -> &ModelComponentRef {
        &self.component
    }

    #[must_use]
    pub const fn kind(&self) -> TokenizerKind {
        self.kind
    }

    #[must_use]
    pub const fn vocabulary_size(&self) -> u64 {
        self.vocabulary_size
    }

    #[must_use]
    pub const fn special_tokens(&self) -> SpecialTokenIds {
        self.special_tokens
    }

    #[must_use]
    pub const fn normalization(&self) -> &TokenizerNormalization {
        &self.normalization
    }

    #[must_use]
    pub const fn chat_template_hash(&self) -> &ContentHash {
        &self.chat_template_hash
    }

    /// Replaces the tokenizer's declared facts, keeping the component identity.
    ///
    /// This is what "a change of tokenizer" means for a fingerprint test: same component slot,
    /// different vocabulary or special tokens.
    #[must_use]
    pub fn with_vocabulary_size(&self, vocabulary_size: u64) -> Self {
        let mut next = self.clone();
        next.vocabulary_size = vocabulary_size;
        next
    }

    /// The loader's check that the artifact on disk is the tokenizer the bundle was signed over.
    ///
    /// Compares every field after the lookup rather than trusting that the component identity
    /// resolved to the right file. Called from
    /// [`BundleLoader::activate`](crate::loader::BundleLoader::activate) through
    /// `validate_tokenizer_component`, on the facts the store read out of the resolved artifact —
    /// which is what makes it chapter 19's check rather than a method nothing runs.
    ///
    /// Each disagreement answers with its own [`ComponentCheck`], so a refusal says *which* of the
    /// vocabulary, the special tokens, the normalization or the chat template did not line up.
    pub fn agrees_with(&self, contract: &TokenizerContract) -> ModelRuntimeResult<()> {
        let component = self.component.id().to_string();
        if self.vocabulary_size != contract.vocabulary_size {
            return Err(ModelRuntimeRefusal::ComponentContractViolated {
                component,
                check: ComponentCheck::VocabularySize,
            });
        }
        if self.special_tokens != contract.special_tokens
            || self.add_bos != contract.add_bos
            || self.add_eos != contract.add_eos
        {
            return Err(ModelRuntimeRefusal::ComponentContractViolated {
                component,
                check: ComponentCheck::SpecialTokens,
            });
        }
        if self.kind != contract.kind
            || self.normalization.model != contract.model
            || self.normalization.pre_tokenizer != contract.pre_tokenizer
        {
            return Err(ModelRuntimeRefusal::ComponentContractViolated {
                component,
                check: ComponentCheck::TokenizerNormalization,
            });
        }
        // The chat template is part of the tokenizer's identity, not decoration: chapter 19 makes
        // "the bundle version, tokenizer, processor, prompt and generation settings" one identity, and a
        // template swapped under a signed bundle changes every prompt the model is handed. It is
        // compared through the same digest the manifest carries, in the same domain, so a template
        // read under a different rule refuses instead of comparing unequal.
        let read = ContentHash::new(
            self.chat_template_hash.domain().clone(),
            contract.chat_template_sha256,
        );
        let same = self
            .chat_template_hash
            .try_equals(&read)
            .map_err(ModelRuntimeRefusal::Core)?;
        if !same {
            return Err(ModelRuntimeRefusal::ComponentContractViolated {
                component,
                check: ComponentCheck::ChatTemplate,
            });
        }
        Ok(())
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        self.component.encode(writer);
        self.encode_facts(writer);
    }

    pub(crate) fn encode_semantic(&self, writer: &mut CanonicalWriter) {
        self.component.encode_semantic(writer);
        self.encode_facts(writer);
    }

    fn encode_facts(&self, writer: &mut CanonicalWriter) {
        writer.text(match self.kind {
            TokenizerKind::SentencePiece => "sentence-piece",
            TokenizerKind::BytePairEncoding => "byte-pair-encoding",
        });
        writer.u64(self.vocabulary_size);
        // **Optional since the ADR-0012 amendment of 2026-10-07**: a file that declares no BOS
        // carries none here, and no token is invented for it. The presence tag changes every
        // tokenizer component's bytes, which is why the bundle's body and fingerprint domains
        // moved to version 3 with it.
        writer.optional(self.special_tokens.bos.as_ref(), |writer, token| {
            writer.u32(*token);
        });
        writer.u32(self.special_tokens.eos);
        writer.optional(self.special_tokens.unknown.as_ref(), |writer, token| {
            writer.u32(*token);
        });
        writer.optional(self.special_tokens.padding.as_ref(), |writer, token| {
            writer.u32(*token);
        });
        self.normalization.encode(writer);
        writer.digest(&self.chat_template_hash);
        writer.flag(self.add_bos);
        writer.flag(self.add_eos);
    }
}

/// One processor as a component of the signed bundle.
///
/// Which transformations a processor performs and in what order is `TF-P02-022`'s contract. What is
/// here is the binding: the identity, the version and the digest of the configuration it runs
/// under, so that changing any of them changes the bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcessorComponentContract {
    component: ModelComponentRef,
    processor: RegisteredSemanticId,
    configuration_hash: ContentHash,
}

impl ProcessorComponentContract {
    #[must_use]
    pub const fn new(
        component: ModelComponentRef,
        processor: RegisteredSemanticId,
        configuration_hash: ContentHash,
    ) -> Self {
        Self {
            component,
            processor,
            configuration_hash,
        }
    }

    #[must_use]
    pub const fn component(&self) -> &ModelComponentRef {
        &self.component
    }

    #[must_use]
    pub const fn processor(&self) -> &RegisteredSemanticId {
        &self.processor
    }

    #[must_use]
    pub const fn configuration_hash(&self) -> &ContentHash {
        &self.configuration_hash
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        self.component.encode(writer);
        encode_semantic(&self.processor, writer);
        writer.digest(&self.configuration_hash);
    }

    pub(crate) fn encode_semantic(&self, writer: &mut CanonicalWriter) {
        self.component.encode_semantic(writer);
        encode_semantic(&self.processor, writer);
        writer.digest(&self.configuration_hash);
    }
}

/// Whether a bundle was built for production or for a developer's machine.
///
/// Chapter 19: a trusted local build "creates an envelope signed with the emitter identity or
/// explicitly marked with a development policy not admitted to multi-tenant serving". The class is in the
/// body, so it is signed; it cannot be argued about after the fact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BundlePolicyClass {
    Production,
    Development,
}

impl BundlePolicyClass {
    pub const ALL: &'static [Self] = &[Self::Production, Self::Development];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Production => "production",
            Self::Development => "development",
        }
    }
}

impl fmt::Display for BundlePolicyClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Who a bundle is being served to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ServingMode {
    /// One tenant, on a machine that tenant controls.
    SingleTenant,
    /// More than one tenant on one deployment.
    MultiTenant,
}

impl ServingMode {
    pub const ALL: &'static [Self] = &[Self::SingleTenant, Self::MultiTenant];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleTenant => "single-tenant",
            Self::MultiTenant => "multi-tenant",
        }
    }
}

impl fmt::Display for ServingMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Where a bundle came from.
///
/// Producer and publisher are separate, following chapter 13 and `tenta-kernels`, which owns both
/// identities. The source location is carried as a digest rather than as text: a URI is untrusted
/// input, and a provenance record that quoted it would put attacker-chosen text into every log line
/// that prints the record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactProvenance {
    producer: ProducerIdentity,
    publisher: PublisherIdentity,
    policy_class: BundlePolicyClass,
    source_hash: ContentHash,
    built_at: SecureTimestamp,
}

impl ArtifactProvenance {
    #[must_use]
    pub const fn new(
        producer: ProducerIdentity,
        publisher: PublisherIdentity,
        policy_class: BundlePolicyClass,
        source_hash: ContentHash,
        built_at: SecureTimestamp,
    ) -> Self {
        Self {
            producer,
            publisher,
            policy_class,
            source_hash,
            built_at,
        }
    }

    #[must_use]
    pub const fn producer(&self) -> &ProducerIdentity {
        &self.producer
    }

    #[must_use]
    pub const fn publisher(&self) -> &PublisherIdentity {
        &self.publisher
    }

    #[must_use]
    pub const fn policy_class(&self) -> BundlePolicyClass {
        self.policy_class
    }

    #[must_use]
    pub const fn source_hash(&self) -> &ContentHash {
        &self.source_hash
    }

    #[must_use]
    pub const fn built_at(&self) -> SecureTimestamp {
        self.built_at
    }

    /// The same provenance under a different policy class.
    #[must_use]
    pub fn under_policy(&self, policy_class: BundlePolicyClass) -> Self {
        let mut next = self.clone();
        next.policy_class = policy_class;
        next
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(self.producer.name().as_str());
        writer.u32(self.producer.version());
        writer.text(self.publisher.name().as_str());
        writer.u32(self.publisher.version());
        writer.text(self.policy_class.as_str());
        writer.digest(&self.source_hash);
        writer.u64(self.built_at.seconds());
    }
}
