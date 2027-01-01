// ======================================================================// File: model.rs
// Description: Admission of a frozen model file — steps 1 to 3 of chapter 38.1 on the file side —
//              and the tokenizer that admission pins, both owned by the serving core.
// Example: AdmittedModel::admit(&mut original, Path::new("bielik-11b-Q4_K_M.gguf"));
// ======================================================================
//! **Opening a model file is admission, so it happens here and nowhere else.**
//!
//! Until this module existed, `runtime/tools/tenta` opened the GGUF itself: it depended on
//! `tenta-model-formats` directly, decided the frozen profile from a file length written in two
//! places, and read tensors through its own bounded reader. That is steps 1 to 3 of
//! `ARCH-REQUEST-FLOW` — identify the artefact, check it against the frozen contract, pin the
//! versions the request will be answered under — performed outside the one entry `ADR-0004` gives
//! the measured path. The gate said so: `E139` fired on
//! `runtime/tools/tenta/Cargo.toml` the moment `tenta-model-formats` became reachable from this
//! crate, and the lead's ruling of 2026-08-21 chose the direction — the binary reaches the format
//! crate **through** the core.
//!
//! So the core owns it. [`AdmittedModel::admit`] is the only door in this tree through which a
//! model file is opened for serving, and what comes back is not a file handle: it is an admitted
//! model, with its profile identified, its rotary base read from the file rather than assumed, and
//! its tokenizer already built. A caller that wants bytes asks [`AdmittedModel::tensor`] and gets a
//! reader whose every read is bounded by `tenta-model-formats`' own limit.
//!
//! ## What this module deliberately does not re-export
//!
//! `FrozenGguf`, `GgufDocument`, `GgufLimits` and `TensorPayload` stay behind this boundary. Handing
//! them out would close `E139` on paper and change nothing: the binary would still be the thing that
//! opens files, one call further down. What crosses the boundary is the *vocabulary of an admitted
//! value* — the profile, a tensor descriptor and its quantization — because a caller that receives
//! an admitted tensor has to be able to say what shape it is.

use crate::config::{ConfigKey, ServingConfiguration};
use crate::error::{ServingRefusal, ServingResult};
use crate::ports::{PromptEncoder, PromptText};
use std::path::Path;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{ProfileDescriptor, ResidentProfileKind, lookup_resident_profile};
use tenta_model_formats::{FrozenGguf, GgufLimits, MAX_PAYLOAD_READ_BYTES, TensorPayload};
use tenta_request_runtime::intake::PinnedVersions;
use tenta_security::CanonicalWriter;
use tenta_tokenizer::{
    AddedTokens, DecodeOptions, LeadingSpace, SpecialTokenRendering, Tokenizer,
    TokenizerConstruction, TokenizerConstructionOutcome, TokenizerConstructionPurpose,
    TokenizerReady, VocabularyLimits,
};

use crate::error::ServingRefusalView;
pub use tenta_model_formats::{QuantizationType, TensorDescriptor};
pub use tenta_tokenizer::TokenizerAlgorithm;

/// The first original admission phase that refused; it carries no financial authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelAdmissionCause {
    FrozenFile,
    Tokenizer,
    TokenizerVersion,
    ModelVersion,
    Context,
    Reentry,
    Panic,
}

/// Original completed predecessors and first causes of one admission and context query.
pub struct ModelAdmissionBody {
    admission_entered: bool,
    admission_returned: bool,
    file_entered: bool,
    file_returned: bool,
    file_path: Option<std::path::PathBuf>,
    file_construction: Option<tenta_model_formats::FrozenGgufConstruction>,
    file_outcome: Option<tenta_model_formats::FrozenOutcome>,
    tokenizer_entered: bool,
    tokenizer_returned: bool,
    tokenizer_construction: Option<TokenizerConstruction<FrozenGguf>>,
    tokenizer_reply: Option<TokenizerConstructionOutcome<FrozenGguf>>,
    tokenizer_eos: Option<u32>,
    tokenizer_version_entered: bool,
    tokenizer_version_returned: bool,
    tokenizer_version: Option<ContentHash>,
    model_version_entered: bool,
    model_version_returned: bool,
    model_version: Option<ContentHash>,
    pending_model: Option<AdmittedModel>,
    share_entered: bool,
    share_returned: bool,
    model: Option<std::rc::Rc<AdmittedModel>>,
    context_entered: bool,
    context_returned: bool,
    declared_context: Option<u32>,
    first_refusal: Option<ServingRefusal>,
    first_cause: Option<ModelAdmissionCause>,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

impl ModelAdmissionBody {
    #[must_use]
    pub const fn prepare() -> Self {
        Self {
            admission_entered: false,
            admission_returned: false,
            file_entered: false,
            file_returned: false,
            file_path: None,
            file_construction: None,
            file_outcome: None,
            tokenizer_entered: false,
            tokenizer_returned: false,
            tokenizer_construction: None,
            tokenizer_reply: None,
            tokenizer_eos: None,
            tokenizer_version_entered: false,
            tokenizer_version_returned: false,
            tokenizer_version: None,
            model_version_entered: false,
            model_version_returned: false,
            model_version: None,
            pending_model: None,
            share_entered: false,
            share_returned: false,
            model: None,
            context_entered: false,
            context_returned: false,
            declared_context: None,
            first_refusal: None,
            first_cause: None,
            panic: None,
        }
    }

    fn refuse(&mut self, cause: ModelAdmissionCause) {
        if self.first_cause.is_none() {
            self.first_cause = Some(cause);
        }
    }

    fn retain_refusal(&mut self, cause: ModelAdmissionCause, refusal: ServingRefusal) {
        if self.first_refusal.is_none() {
            self.first_refusal = Some(refusal);
        }
        self.refuse(cause);
    }

    #[must_use]
    pub fn model(&self) -> Option<&std::rc::Rc<AdmittedModel>> {
        self.model.as_ref()
    }

    #[must_use]
    pub const fn declared_context(&self) -> Option<u32> {
        self.declared_context
    }

    #[must_use]
    pub fn refusal(&self) -> Option<ServingRefusalView<'_>> {
        self.first_refusal
            .as_ref()
            .map(ServingRefusalView::Serving)
            .or_else(|| {
                self.tokenizer_construction
                    .as_ref()
                    .and_then(TokenizerConstruction::refusal)
                    .or_else(|| match self.tokenizer_reply.as_ref() {
                        Some(TokenizerConstructionOutcome::Interrupted(original)) => {
                            original.refusal()
                        }
                        _ => None,
                    })
                    .map(ServingRefusalView::Tokenizer)
            })
    }

    #[must_use]
    pub const fn first_cause(&self) -> Option<ModelAdmissionCause> {
        self.first_cause
    }

    #[must_use]
    pub fn frozen_refusal(&self) -> Option<tenta_model_formats::FrozenRefusalView<'_>> {
        if let Some(outcome) = self.file_outcome.as_ref() {
            outcome.refusal()
        } else {
            self.file_construction
                .as_ref()
                .and_then(|original| original.refusal())
        }
    }

    #[must_use]
    pub fn panic_payload(&self) -> Option<tenta_model_formats::RetainedPanicView<'_>> {
        self.panic
            .as_deref()
            .map(tenta_model_formats::RetainedPanicView::new)
            .or_else(|| match self.frozen_refusal() {
                Some(tenta_model_formats::FrozenRefusalView::Panic(payload))
                | Some(tenta_model_formats::FrozenRefusalView::Read(
                    tenta_model_formats::GgufRefusalView::Panic(payload),
                )) => Some(payload),
                _ => None,
            })
    }
}

/// A model file admitted against the frozen contract, with the tokenizer that admission pinned.
///
/// Not `Clone`: an admitted model is one reading of one file, and a second copy would be a second
/// thing that could disagree with the first about what was admitted.
#[cfg(all(test, feature = "fixture"))]
enum AdmittedModelSource {
    SourceAdmitted(TokenizerReady<FrozenGguf>),
    FieldwiseFixture(TokenizerConstruction<FrozenGguf>),
}

pub struct AdmittedModel {
    #[cfg(not(all(test, feature = "fixture")))]
    tokenized_source: TokenizerReady<FrozenGguf>,
    #[cfg(all(test, feature = "fixture"))]
    tokenized_source: AdmittedModelSource,
    tokenizer_version: ContentHash,
    model_version: ContentHash,
    eos_token: u32,
}

impl std::fmt::Debug for AdmittedModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AdmittedModel")
            .field("family", &self.recognised().family)
            .field("tokenizer_version", &self.tokenizer_version)
            .field("model_version", &self.model_version)
            .field("eos_token", &self.eos_token)
            .finish_non_exhaustive()
    }
}

/// The sampling defaults a model file declares under `general.sampling.*` (the keys llama.cpp
/// writes). Every field is the file's own number; nothing here is a default of this build.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeclaredSampling {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u64>,
    pub min_p: Option<f64>,
    pub repeat_penalty: Option<f64>,
}

impl DeclaredSampling {
    /// Whether the file declared none of them.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// `tokenizer.ggml.token_type`'s control kind (llama.cpp's `LLAMA_TOKEN_TYPE_CONTROL`).
const CONTROL_TOKEN_TYPE: i32 = 3;

impl AdmittedModel {
    /// The sampling defaults the file declares.
    #[must_use]
    pub fn declared_sampling(&self) -> DeclaredSampling {
        use tenta_model_formats::MetadataValue;
        let float = |key: &str| {
            self.source().metadata(key).and_then(|value| match value {
                MetadataValue::Unsigned(number) => Some(*number as f64),
                other => other.as_f64(),
            })
        };
        DeclaredSampling {
            temperature: float("general.sampling.temp"),
            top_p: float("general.sampling.top_p"),
            top_k: match self.source().metadata("general.sampling.top_k") {
                Some(MetadataValue::Unsigned(count)) => Some(*count),
                Some(MetadataValue::Signed(count)) => u64::try_from(*count).ok(),
                _ => None,
            },
            min_p: float("general.sampling.min_p"),
            repeat_penalty: float("general.sampling.repeat_penalty"),
        }
    }

    /// **Where the file's end tokens disagree with its family's** (ADR-0070, decision 1.5 and its amendment of
    /// 2026-12-17), named (admission refuses it): the file's end-of-sequence token a marker of its vocabulary, each of
    /// `ModelFamily::turn_stop_spellings` found in the file's vocabulary, and an end-of-turn or end-of-message id the
    /// file declares (`tokenizer.ggml.eot_token_id`, `tokenizer.ggml.eom_token_id`) against the end tokens where the
    /// family names any. `None` where they agree, or the family expects nothing.
    fn end_tokens_disagreement(&self) -> Option<String> {
        use tenta_model_formats::MetadataValue;
        let kind = |id: u32| {
            self.tokenizer()
                .ok()
                .and_then(|tokenizer| tokenizer.vocabulary().kind(id).ok())
        };
        let find = |spelled: &str| self.token_for(spelled);
        let declared = |key: &str| match self.source().metadata(key) {
            Some(MetadataValue::Unsigned(id)) => Some(u32::try_from(*id).unwrap_or(u32::MAX)),
            _ => None,
        };
        let family = self.recognised().family;
        end_tokens_disagreement(
            family.turn_stop_spellings(),
            self.eos_token,
            &kind,
            &find,
            &declared,
        )
    }

    /// The id the file's vocabulary gives `spelling`, if any.
    fn token_for(&self, spelling: &str) -> Option<u32> {
        self.tokenizer()
            .ok()
            .and_then(|tokenizer| tokenizer.vocabulary().token_for(spelling.as_bytes()))
    }

    /// The end-of-generation tokens the file declares **besides** its end-of-sequence token
    /// ([`stop_tokens_beside`]): `tokenizer.ggml.eot_token_id` and `tokenizer.ggml.eom_token_id`, when present and
    /// inside the vocabulary, then the family's turn stops (`ModelFamily::turn_stop_spellings`) as the file's
    /// vocabulary numbers them, which admission held present. The end-of-sequence token ends a run on its own.
    #[must_use]
    pub fn declared_stop_tokens(&self) -> Vec<u32> {
        use tenta_model_formats::MetadataValue;
        let declared = |key: &str| match self.source().metadata(key) {
            Some(MetadataValue::Unsigned(id)) => u32::try_from(*id).ok(),
            _ => None,
        };
        stop_tokens_beside(
            self.eos_token,
            &declared,
            &|id| self.token_spelling(id).is_ok(),
            self.recognised().family.turn_stop_spellings(),
            &|spelling| self.token_for(spelling),
        )
    }

    /// **The words a drafter never proposes for this file** (ADR-0016 amendment of 2026-12-16), ascending: the tokens
    /// its own `tokenizer.ggml.token_type` marks control (3) other than its end-of-sequence token and its declared stops
    /// ([`Self::declared_stop_tokens`]), so a draft can still end a turn. Empty where the file states no token types.
    #[must_use]
    pub fn draft_never_proposed(&self) -> Vec<u32> {
        use tenta_model_formats::MetadataArray;
        let Some(MetadataArray::Int32(types)) =
            self.source().document().array("tokenizer.ggml.token_type")
        else {
            return Vec::new();
        };
        let stops = self.declared_stop_tokens();
        types
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind == CONTROL_TOKEN_TYPE)
            .filter_map(|(id, _)| u32::try_from(id).ok())
            .filter(|id| *id != self.eos_token && !stops.contains(id))
            .collect()
    }

    /// The end-of-sequence token's identifier, for the startup line that names what ends a run.
    #[must_use]
    pub const fn end_of_sequence_token(&self) -> u32 {
        self.eos_token
    }

    pub(crate) const fn source(&self) -> &FrozenGguf {
        #[cfg(not(all(test, feature = "fixture")))]
        {
            self.tokenized_source.source()
        }
        #[cfg(all(test, feature = "fixture"))]
        {
            match &self.tokenized_source {
                AdmittedModelSource::SourceAdmitted(original) => original.source(),
                AdmittedModelSource::FieldwiseFixture(original) => original.source(),
            }
        }
    }

    /// Admits the file at `path`: opens it, recognises it by its own metadata (ADR-0070: its family, shape and tensor
    /// grammar; no pinned length or digest is compared), and builds the tokenizer the same file declares.
    ///
    /// The tokenizer is opened here rather than lazily because step 3 pins the processor version,
    /// and a version pinned from something not yet read is a pin over nothing.
    pub fn admit(body: &mut ModelAdmissionBody, path: &Path) -> bool {
        Self::admit_with(body, path, None)
    }

    /// Admits once into the original body while lending its original directory callback.
    pub(crate) fn admit_with(
        body: &mut ModelAdmissionBody,
        path: &Path,
        mut directory: Option<&mut tenta_model_formats::OriginalFrozenDirectoryTarget<'_>>,
    ) -> bool {
        if body.first_cause.is_some() {
            return false;
        }
        if body.admission_entered {
            body.refuse(ModelAdmissionCause::Reentry);
            return false;
        }
        body.admission_entered = true;
        let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            body.file_entered = true;
            body.file_path = Some(path.to_path_buf());
            let Some(owned_path) = body.file_path.take() else {
                body.refuse(ModelAdmissionCause::Reentry);
                return false;
            };
            body.file_construction = Some(tenta_model_formats::FrozenGgufConstruction::holding(
                owned_path,
                GgufLimits::default(),
            ));
            let Some(source) = body.file_construction.as_mut() else {
                body.refuse(ModelAdmissionCause::Reentry);
                return false;
            };
            let reply = FrozenGguf::open(source, directory.as_deref_mut());
            if reply.is_ok() {
                let Some(source) = body.file_construction.take() else {
                    body.refuse(ModelAdmissionCause::Reentry);
                    return false;
                };
                body.file_outcome = Some(source.into_ready());
            }
            body.file_returned = true;
            let Some(tenta_model_formats::FrozenOutcome::Ready(file)) = body.file_outcome.as_ref()
            else {
                body.refuse(ModelAdmissionCause::FrozenFile);
                let reason = body.frozen_refusal().map_or_else(
                    || "the original frozen file reply is absent".to_owned(),
                    |cause| cause.to_string(),
                );
                body.first_refusal = Some(ServingRefusal::ModelAdmissionRefused {
                    subject: "frozen model file",
                    reason,
                });
                return false;
            };
            // the versions pin the admitted bytes: the digest the reader took of the file
            let content = file.digest();
            let file = match body.file_outcome.take() {
                Some(tenta_model_formats::FrozenOutcome::Ready(file)) => file,
                reply => {
                    body.file_outcome = reply;
                    body.refuse(ModelAdmissionCause::Reentry);
                    return false;
                }
            };
            body.tokenizer_construction = Some(TokenizerConstruction::prepare(
                file,
                TokenizerConstructionPurpose::Tokenizer {
                    vocabulary_limits: VocabularyLimits::default(),
                },
            ));
            body.tokenizer_entered = true;
            let Some(original) = body.tokenizer_construction.as_mut() else {
                body.refuse(ModelAdmissionCause::Reentry);
                return false;
            };
            if !Tokenizer::from_admitted_document(original) {
                body.tokenizer_returned = true;
                body.refuse(ModelAdmissionCause::Tokenizer);
                return false;
            }
            let Some(tokenizer) = body
                .tokenizer_construction
                .as_ref()
                .and_then(|original| original.tokenizer())
            else {
                body.retain_refusal(
                    ModelAdmissionCause::Tokenizer,
                    ServingRefusal::ModelAdmissionRefused {
                        subject: "completed tokenizer",
                        reason: "the original completed tokenizer is absent".to_owned(),
                    },
                );
                body.tokenizer_returned = true;
                return false;
            };
            body.tokenizer_eos = Some(tokenizer.end_of_sequence());
            let Some(original) = body.tokenizer_construction.take() else {
                body.refuse(ModelAdmissionCause::Reentry);
                return false;
            };
            body.tokenizer_reply = Some(original.into_ready());
            body.tokenizer_returned = true;
            if !matches!(
                body.tokenizer_reply,
                Some(TokenizerConstructionOutcome::TokenizerReady(_))
            ) {
                body.refuse(ModelAdmissionCause::Tokenizer);
                return false;
            }
            body.tokenizer_version_entered = true;
            match version_of(TOKENIZER_VERSION_DOMAIN, content) {
                Ok(version) => {
                    body.tokenizer_version = Some(version);
                    body.tokenizer_version_returned = true;
                }
                Err(refusal) => {
                    body.retain_refusal(ModelAdmissionCause::TokenizerVersion, refusal);
                    body.tokenizer_version_returned = true;
                    return false;
                }
            }
            body.model_version_entered = true;
            match version_of(MODEL_VERSION_DOMAIN, content) {
                Ok(version) => {
                    body.model_version = Some(version);
                    body.model_version_returned = true;
                }
                Err(refusal) => {
                    body.retain_refusal(ModelAdmissionCause::ModelVersion, refusal);
                    body.model_version_returned = true;
                    return false;
                }
            }
            let parts = (
                body.tokenizer_reply.take(),
                body.tokenizer_version.take(),
                body.model_version.take(),
                body.tokenizer_eos.take(),
            );
            match parts {
                (
                    Some(TokenizerConstructionOutcome::TokenizerReady(tokenized_source)),
                    Some(tokenizer_version),
                    Some(model_version),
                    Some(eos_token),
                ) => {
                    body.pending_model = Some(Self {
                        #[cfg(not(all(test, feature = "fixture")))]
                        tokenized_source,
                        #[cfg(all(test, feature = "fixture"))]
                        tokenized_source: AdmittedModelSource::SourceAdmitted(tokenized_source),
                        tokenizer_version,
                        model_version,
                        eos_token,
                    });
                }
                (tokenizer, tokenizer_version, model_version, tokenizer_eos) => {
                    body.tokenizer_reply = tokenizer;
                    body.tokenizer_version = tokenizer_version;
                    body.model_version = model_version;
                    body.tokenizer_eos = tokenizer_eos;
                    body.refuse(ModelAdmissionCause::Reentry);
                    return false;
                }
            }
            let Some(model) = body.pending_model.take() else {
                body.refuse(ModelAdmissionCause::Reentry);
                return false;
            };
            if let Some(reason) = model.end_tokens_disagreement() {
                body.retain_refusal(
                    ModelAdmissionCause::Tokenizer,
                    ServingRefusal::ModelAdmissionRefused {
                        subject: "the file's end tokens",
                        reason,
                    },
                );
                return false;
            }
            body.share_entered = true;
            body.model = Some(std::rc::Rc::new(model));
            body.share_returned = true;
            true
        }));
        match reply {
            Ok(completed) => {
                body.admission_returned = true;
                completed
            }
            Err(payload) => {
                body.panic = Some(payload);
                body.admission_returned = true;
                body.refuse(ModelAdmissionCause::Panic);
                false
            }
        }
    }

    /// **The model the file is recognised as by its own metadata** (ADR-0070): its family, its tensors and what they
    /// make of it (a vocabulary head, a score or classifier head, a listwise projector, its activation format).
    #[must_use]
    pub fn recognised(&self) -> &tenta_model_formats::RecognisedModel {
        self.source().recognised()
    }

    /// **The file's class** ([`ModelClass::of`] its recognition and its own directory).
    #[must_use]
    pub fn class(&self) -> ModelClass {
        ModelClass::of(self.recognised(), self.source().document())
    }

    /// **What the admitted file says of itself for a drafter's match** ([`ModelClass::draft_target`]).
    #[must_use]
    pub fn draft_target(&self) -> tenta_speculative::drafter::DraftTarget {
        self.class().draft_target(self.recognised())
    }

    /// **The resident profile kind the file loads under** ([`resident_profile_kind`] of its own directory).
    #[must_use]
    pub fn resident_kind(&self) -> ResidentProfileKind {
        resident_profile_kind(self.recognised().family, self.source().document().tensors())
    }

    /// The rotary frequency base the file declares, checked against the profile at admission.
    #[must_use]
    pub const fn rope_frequency_base(&self) -> f32 {
        self.source().rope_frequency_base()
    }

    /// The RMS-normalization epsilon the file declares, checked against the profile at admission.
    #[must_use]
    pub const fn rms_norm_epsilon(&self) -> f32 {
        self.source().rms_norm_epsilon()
    }

    /// The query-head count the file declares.
    ///
    /// A refusal rather than a default: a head count decides two dispatch grids and the attention
    /// scratch, and an engine handed a guessed one dispatches a grid that does not cover the model.
    pub fn attention_head_count(&self) -> ServingResult<u32> {
        self.shape("the query-head count", self.source().attention_head_count())
    }

    /// **The longest context the file declares, which is what a caller naming none takes.**
    ///
    /// `ADR-0011`: the extent of a request's reach is the one limit this runtime keeps, and it is
    /// the model's rather than a number written into a binary. A caller that says nothing gets the
    /// whole of what the file was trained for.
    pub fn declared_context(&self) -> ServingResult<u32> {
        self.shape(
            "the declared context length",
            self.source().context_length(),
        )
    }

    /// **The pooling the file declares**, llama.cpp's `<arch>.pooling_type` (1 mean, 2 first, 3 last, 4 rank): `None`
    /// where the file declares none, which llama.cpp reads as a causal model's logits (ADR-0070: an encoder's task is
    /// the file's own word, never its release's name).
    #[must_use]
    pub fn declared_pooling(&self) -> Option<u64> {
        match self
            .source()
            .metadata(&self.recognised().family.key("pooling_type"))
        {
            Some(tenta_model_formats::MetadataValue::Unsigned(value)) => Some(*value),
            Some(tenta_model_formats::MetadataValue::Signed(value)) => u64::try_from(*value).ok(),
            _ => None,
        }
    }

    /// Reads the context of the model retained by the same original admission body.
    pub fn declared_context_of(body: &mut ModelAdmissionBody) -> bool {
        if body.first_cause.is_some() {
            return false;
        }
        if body.context_entered {
            body.refuse(ModelAdmissionCause::Reentry);
            return false;
        }
        let Some(model) = body.model.as_ref() else {
            body.refuse(ModelAdmissionCause::Reentry);
            return false;
        };
        body.context_entered = true;
        let reply =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| model.declared_context()));
        match reply {
            Ok(Ok(context)) => {
                body.declared_context = Some(context);
                body.context_returned = true;
                true
            }
            Ok(Err(refusal)) => {
                body.retain_refusal(ModelAdmissionCause::Context, refusal);
                body.context_returned = true;
                false
            }
            Err(payload) => {
                body.panic = Some(payload);
                body.refuse(ModelAdmissionCause::Panic);
                body.context_returned = true;
                false
            }
        }
    }

    /// The model width the file declares.
    pub fn embedding_length(&self) -> ServingResult<u32> {
        self.shape("the model width", self.source().embedding_length())
    }

    /// The elements one cache position occupies, as the file's own two factors give it.
    pub fn kv_elements(&self) -> ServingResult<u32> {
        self.shape(
            "the key-and-value elements per position",
            self.source().kv_elements(),
        )
    }

    /// The complete content identity of the admitted source.
    ///
    /// This is the retained document's hash under its source's domain: `gguf-artifact`/2, `gguf-set`/2 for a split
    /// Nano or `nemochonk-release`/1 for its original release. It is a
    /// source identity only; snapshot, binding-schema and publication identities are supplied by
    /// their respective owners in a later integration step.
    pub fn source_artifact_hash(&self) -> ServingResult<ContentHash> {
        let domain = SchemaId::of_source(self.source().source_domain()).map_err(|error| {
            ServingRefusal::ModelAdmissionRefused {
                subject: "source artifact identity schema",
                reason: error.to_string(),
            }
        })?;
        Ok(ContentHash::new(domain, self.source().digest()))
    }

    /// ADR-0035: the `tentaforge-model-source`/2 hash of one tensor's exact source bytes.
    ///
    /// Taken by admission from the same byte stream as [`Self::source_artifact_hash`], so the pair
    /// names one reading of the file; nothing reads the tensor again to answer it.
    pub fn tensor_source_hash(&self, name: &str) -> ServingResult<ContentHash> {
        let document = self.source().document();
        let digest = document
            .tensors()
            .iter()
            .position(|tensor| tensor.name == name)
            .and_then(|index| document.tensor_digest(index))
            .ok_or_else(|| ServingRefusal::ModelTensorRefused {
                tensor: name.to_owned(),
                reason: "has no admitted source hash".to_owned(),
            })?;
        let domain = SchemaId::of_source("tentaforge-model-source").map_err(|error| {
            ServingRefusal::ModelAdmissionRefused {
                subject: "tensor source identity schema",
                reason: error.to_string(),
            }
        })?;
        Ok(ContentHash::new(domain, digest))
    }

    /// **The digest the reader took of the file while it admitted the bytes** (ADR-0070: the content identity of the source,
    /// never compared with a pin). It is over the file's leaves: a release's pin is the plain SHA-256.
    #[must_use]
    pub const fn source_digest(&self) -> [u8; 32] {
        self.source().digest()
    }

    /// The exact byte length captured by the admitted GGUF document.
    #[must_use]
    pub const fn source_artifact_length(&self) -> u64 {
        self.source().file_len()
    }

    /// **Whether the file holds `release`'s bytes**: its length, then the plain SHA-256 the release pins, which reads the
    /// whole file. An instrument's question: no start asks it.
    ///
    /// # Errors
    ///
    /// A file that can no longer be read.
    pub fn is_release(&self, release: &tenta_core_types::ReleasePin) -> ServingResult<bool> {
        use sha2::{Digest, Sha256};
        let length = self.source_artifact_length();
        if length != release.file_len() {
            return Ok(false);
        }
        let mut hasher = Sha256::new();
        let mut piece = vec![0_u8; 1 << 20];
        let mut offset = 0_u64;
        while offset < length {
            let take = (length - offset).min(1 << 20) as usize;
            let bytes = piece.get_mut(..take).unwrap_or_default();
            self.read_into(offset, bytes)?;
            hasher.update(&*bytes);
            offset += take as u64;
        }
        let pinned: [u8; 32] = hasher.finalize().into();
        Ok(pinned == release.sha256())
    }

    /// Reads a bounded range from the retained admitted source into caller-owned storage.
    pub fn read_into(&self, offset: u64, destination: &mut [u8]) -> ServingResult<()> {
        self.source()
            .read_into(offset, destination)
            .map_err(|error| ServingRefusal::ModelAdmissionRefused {
                subject: "admitted model artifact read",
                reason: error.to_string(),
            })
    }

    fn shape(
        &self,
        subject: &'static str,
        read: Result<u32, tenta_model_formats::PayloadError>,
    ) -> ServingResult<u32> {
        read.map_err(|error| ServingRefusal::ModelAdmissionRefused {
            subject,
            reason: error.to_string(),
        })
    }

    /// **The model's final logit soft-cap** (ABI 71, ADR-0016 amendment of 2026-12-02, decision 8): Gemma 4's
    /// `final_logit_softcapping` (30) and Muse Glimmer's (20, its head's rows already multiplied by its logit scale,
    /// ADR-0016 amendment of 2026-12-19), zero for every other model. A parameter of the model that every sampled pick
    /// reads its row through (`tenta_numerics::tenta_soft_cap`), never a request's.
    pub fn final_logit_soft_cap(&self) -> ServingResult<f32> {
        match self.recognised().family {
            tenta_core_types::ModelFamily::Gemma4Text => Ok(f32::from_bits(
                crate::gemma4_artifact::gemma4_block(self.source().document())?.soft_cap_bits,
            )),
            tenta_core_types::ModelFamily::MuseGlimmerText => Ok(f32::from_bits(
                crate::muse_glimmer_artifact::muse_glimmer_block(self.source().document())?
                    .soft_cap_bits,
            )),
            _ => Ok(0.0),
        }
    }

    /// **Every width this file declares, in the one form an engine takes.**
    ///
    /// `TF-P02-055`: the accessors above answer one question each and were read one at a time by
    /// two engines that each assembled their own struct out of them. This assembles it once, and a
    /// model with no recurrence is a schedule of full attention rather than a separate kind.
    pub fn declared_shape(&self) -> ServingResult<tenta_core_types::ModelShape> {
        // Gemma 4's per-layer widths are its Gemma 4 text block's (ADR-0016 amendment of 2026-12-02): the shape is the
        // block's, the widest of each figure
        if self.recognised().family == tenta_core_types::ModelFamily::Gemma4Text {
            return crate::gemma4_artifact::gemma4_block(self.source().document())?
                .model_shape()
                .map_err(|error| ServingRefusal::ModelAdmissionRefused {
                    subject: "the model shape",
                    reason: error.to_string(),
                });
        }
        // Muse Glimmer's sliding and full layers are two attention kinds of one width (ADR-0016 amendment of 2026-12-19):
        // the shape carries its block's `KvLayout`
        if self.recognised().family == tenta_core_types::ModelFamily::MuseGlimmerText {
            return crate::muse_glimmer_artifact::muse_glimmer_block(self.source().document())?
                .model_shape()
                .map_err(|error| ServingRefusal::ModelAdmissionRefused {
                    subject: "the model shape",
                    reason: error.to_string(),
                });
        }
        self.source()
            .shape()
            .map_err(|error| ServingRefusal::ModelAdmissionRefused {
                subject: "the model shape",
                reason: error.to_string(),
            })
    }

    /// **Whether a seat serving this model can be cut back to a shorter prefix and resumed.**
    ///
    /// [`tenta_core_types::ModelShape::rewinds`] of the declared shape, and `false` for a shape
    /// that cannot be read: the answer that reuses nothing it would have to rewind. What every
    /// executor answers [`crate::ModelStepExecutor::seats_rewind`] from.
    #[must_use]
    pub fn seats_rewind(&self) -> bool {
        self.declared_shape().is_ok_and(|shape| shape.rewinds())
    }

    /// **Whether the admitted model's recurrence folds its rows one by one** (a GDP schedule): a delta recurrence folds a
    /// prompt's rows in groups, so its passes start on a group's origin alone.
    #[must_use]
    pub fn folds_row_by_row(&self) -> bool {
        self.declared_shape().is_ok_and(|shape| {
            shape
                .recurrence
                .is_some_and(|recurrence| recurrence.gdp.is_some())
        })
    }

    /// **Whether any layer of the admitted model reads its keys and values through a window** (a sliding layer): the
    /// model a device declaring `prefix-at-own-end` (ABI 73) holds as rings, whose handles attach only at their own end.
    #[must_use]
    pub fn has_windowed_layers(&self) -> bool {
        self.declared_shape()
            .is_ok_and(|shape| shape_has_windowed_layers(&shape))
    }

    /// **The lanes a device that holds rings lays this model's pool out by on each rank of a group of `ranks`** (ADR-0069
    /// amendment of 2026-12-05): its key/value rows grouped by window, a rank's cut by the shared rule past one card
    /// ([`crate::slots::rank_lanes`]); `None` for a shape that states no rows.
    ///
    /// # Errors
    ///
    /// The shared rule's refusal of a rank's cut.
    pub fn kv_lanes(&self, ranks: usize) -> ServingResult<Option<tenta_pool_runtime::KvLanes>> {
        let Ok(shape) = self.declared_shape() else {
            return Ok(None);
        };
        crate::slots::rank_lanes(&shape, ranks).map_err(|refusal| {
            ServingRefusal::ModelAdmissionRefused {
                subject: "a rank's key/value lanes",
                reason: refusal.to_string(),
            }
        })
    }

    /// One tensor of the admitted file, by the name the file spells it with.
    pub fn tensor(&self, name: &str) -> ServingResult<AdmittedTensor<'_>> {
        AdmittedTensor::of(self.source().payload_source(), name)
    }

    /// Whether the file carries a tensor of this name. Used to count layers by walking them.
    #[must_use]
    pub fn has_tensor(&self, name: &str) -> bool {
        self.source().tensor(name).is_ok()
    }

    /// The tokenizer this file declares.
    pub fn tokenizer(&self) -> ServingResult<&Tokenizer> {
        #[cfg(not(all(test, feature = "fixture")))]
        let tokenizer = self.tokenized_source.tokenizer();
        #[cfg(all(test, feature = "fixture"))]
        let tokenizer = match &self.tokenized_source {
            AdmittedModelSource::SourceAdmitted(original) => original.tokenizer(),
            AdmittedModelSource::FieldwiseFixture(original) => original.tokenizer(),
        };
        tokenizer.ok_or_else(absent_tokenizer)
    }

    /// **The tokenizer this file declares, as a shared handle**: an owner on another thread (a gatherer making a
    /// prompt ahead, `crate::gathered_prompt`) reads the one vocabulary [`Self::tokenizer`] lends, never a copy.
    pub fn shared_tokenizer(&self) -> ServingResult<std::sync::Arc<Tokenizer>> {
        #[cfg(not(all(test, feature = "fixture")))]
        let tokenizer = self.tokenized_source.shared_tokenizer();
        #[cfg(all(test, feature = "fixture"))]
        let tokenizer = match &self.tokenized_source {
            AdmittedModelSource::SourceAdmitted(original) => original.shared_tokenizer(),
            AdmittedModelSource::FieldwiseFixture(original) => original.shared_tokenizer(),
        };
        tokenizer.ok_or_else(absent_tokenizer)
    }

    /// How many tokens the model's vocabulary holds.
    pub fn vocabulary_size(&self) -> ServingResult<u32> {
        Ok(self.tokenizer()?.token_count())
    }

    /// The token that ends a sequence, as the file declares it.
    #[must_use]
    pub const fn end_of_sequence(&self) -> u32 {
        self.eos_token
    }

    /// The model version step 3 pins for this admitted file.
    #[must_use]
    pub fn model_version(&self) -> ContentHash {
        self.model_version.clone()
    }

    /// The tokenizer version step 3 pins for this admitted file.
    #[must_use]
    pub fn tokenizer_version(&self) -> ContentHash {
        self.tokenizer_version.clone()
    }

    /// Step 5 of chapter 38.1 over this model's own tokenizer, framed as the model declares.
    ///
    /// **This refuses on a file that declares no framing, and that refusal is the contract.** Qwen
    /// 3.8 27B is such a file: it carries no `tokenizer.ggml.add_eos_token`, so
    /// `AddedTokens::AsModelDeclares` answers `UndeclaredAddedToken { which: "EOS" }` rather than
    /// choosing for it. Measured, not assumed —
    /// `evidence/TF-P02-024/raw/admit-frozen-model.txt` carries the run. A deployment serving that
    /// file has to say what its framing is; [`Self::encoder_without_framing`] is the form for a
    /// prompt whose framing the chat template already wrote.
    pub fn encoder(&self) -> ServingResult<FrozenPromptEncoder<'_>> {
        self.encoder_framed(AddedTokens::AsModelDeclares)
    }

    /// Step 5 with no framing tokens added at all.
    ///
    /// For the case where the framing is already in the text — a rendered chat template writes the
    /// model's markers itself, and adding a second beginning-of-sequence token on top of one the
    /// template wrote would change the prompt the model sees.
    pub fn encoder_without_framing(&self) -> ServingResult<FrozenPromptEncoder<'_>> {
        self.encoder_framed(AddedTokens::None)
    }

    /// Step 5 with the framing chapter 40 resolved, and no other way to get an encoder from a
    /// configuration.
    ///
    /// The consumer the framing key was missing. [`PromptFraming`] is a closed set of two, the
    /// configuration value is an ordinal of it, and an ordinal outside the set is
    /// [`ServingRefusal::UnknownPromptFraming`] rather than the nearer of the two.
    pub fn encoder_with(&self, framing: PromptFraming) -> ServingResult<FrozenPromptEncoder<'_>> {
        self.encoder_framed(framing.added_tokens())
    }

    /// What step 3 pins for this admitted file, over a context window an operator declared.
    ///
    /// Here rather than in the composition root because the three digests are this module's: the
    /// model version and the tokenizer version are what admission derived, and a caller that built
    /// its own would be pinning something admission never saw.
    pub fn pinned_versions(&self, context_window_tokens: usize) -> ServingResult<PinnedVersions> {
        Ok(PinnedVersions::pin(
            self.model_version(),
            self.tokenizer_version(),
            version_of(CONFIGURATION_VERSION_DOMAIN, self.source().digest())?,
            context_window_tokens,
        ))
    }

    /// Creates the immutable identity used by a production manifest.
    pub fn snapshot(&self) -> ServingResult<AdmittedModelSnapshot> {
        if self.recognised().family == tenta_core_types::ModelFamily::NemoChonkNano {
            return Err(model_identity_refusal(
                "Nano uses its authenticated target snapshot".to_owned(),
            ));
        }
        if self.recognised().family == tenta_core_types::ModelFamily::Gemma4Text {
            // one snapshot a model: a Gemma 4 text file's is its resident metadata's
            return Err(ServingRefusal::ModelAdmissionRefused {
                subject: "model snapshot",
                reason: "a Gemma 4 text model's load snapshot is its resident metadata's \
                         (gemma4_artifact::gemma4_load_snapshot)"
                    .to_owned(),
            });
        }
        if self.recognised().family == tenta_core_types::ModelFamily::MuseGlimmerText {
            // one snapshot a model: a Muse Glimmer text file's is its resident metadata's
            return Err(ServingRefusal::ModelAdmissionRefused {
                subject: "model snapshot",
                reason: "a Muse Glimmer text model's load snapshot is its resident metadata's \
                         (muse_glimmer_artifact::muse_glimmer_load_snapshot)"
                    .to_owned(),
            });
        }
        if self.recognised().family == tenta_core_types::ModelFamily::Qwen4Exp {
            // one snapshot a model: a `qwen4exp` file's is its resident metadata's
            return Err(ServingRefusal::ModelAdmissionRefused {
                subject: "model snapshot",
                reason: "a qwen4exp model's load snapshot is its resident metadata's                          (qwen4exp_artifact::qwen4exp_load_snapshot)"
                    .to_owned(),
            });
        }
        if self.recognised().family == tenta_core_types::ModelFamily::RobertaPostNorm {
            // one snapshot a model: a post-norm file's is its resident metadata's
            return Err(ServingRefusal::ModelAdmissionRefused {
                subject: "model snapshot",
                reason: "a post-norm encoder's load snapshot is its resident metadata's \
                         (post_norm_artifact::post_norm_load_snapshot)"
                    .to_owned(),
            });
        }
        if self.recognised().family.routes_experts() {
            // one snapshot a model: a routed file's is its resident metadata's
            return Err(ServingRefusal::ModelAdmissionRefused {
                subject: "model snapshot",
                reason: "a routed-experts model's load snapshot is its resident metadata's \
                         (moe_artifact::routed_load_snapshot)"
                    .to_owned(),
            });
        }
        self.canonical_snapshot()
    }

    /// Build the unattached Nano target snapshot from the same retained
    /// source set as the manifest. The ordinary snapshot stays unavailable.
    /// No sidecar identity can be inferred from this target.
    ///
    /// # Errors
    /// A different profile, invalid directory, suppression or pin mismatch.
    pub fn nano_target_snapshot(&self) -> ServingResult<AdmittedModelSnapshot> {
        if self.recognised().family != tenta_core_types::ModelFamily::NemoChonkNano
            || !self.recognised().suppressed.is_empty()
        {
            return Err(model_identity_refusal(
                "expected an unsuppressed Nano target".to_owned(),
            ));
        }
        let set = self
            .source()
            .nano_target()
            .map_err(model_identity_refusal)?;
        let snapshot = self.canonical_snapshot()?;
        let (length, identity) = set.identity();
        if snapshot.shape != tenta_core_types::ModelShape::nemochonk_nano()
            || snapshot.source_length != length
            || snapshot.source() != identity
            || snapshot.profile() != &resident_profile(ResidentProfileKind::NemoChonkNano)?
        {
            return Err(model_identity_refusal(
                "inconsistent Nano snapshot".to_owned(),
            ));
        }
        check_nano_pins(&set, &self.pinned_versions(snapshot.shape.context)?)?;
        Ok(snapshot)
    }

    fn canonical_snapshot(&self) -> ServingResult<AdmittedModelSnapshot> {
        let shape = self.declared_shape()?;
        validate_snapshot_shape(&shape)?;
        let pins = self.pinned_versions(shape.context)?;
        if pins.context_window() != shape.context {
            return Err(ServingRefusal::ModelAdmissionRefused {
                subject: "model snapshot pins",
                reason: "pinned context does not match the declared shape".to_owned(),
            });
        }
        let profile = resident_profile(self.resident_kind())?;
        let shape_hash = hash_shape(&shape)?;
        let source = self.source_artifact_hash()?;
        let source_length = self.source_artifact_length();
        let hash = hash_snapshot(&source, source_length, &profile, &shape, &shape_hash, &pins)?;
        let suppressed = crate::whisper_artifact::suppressed_block(&self.recognised().suppressed)?;
        Ok(AdmittedModelSnapshot {
            source,
            source_length,
            profile,
            shape,
            shape_hash,
            model_pin: pins.model().clone(),
            processors_pin: pins.processors().clone(),
            configuration_pin: pins.configuration().clone(),
            hash,
            suppressed,
        })
    }

    pub(crate) fn source_data_offset(&self) -> u64 {
        self.source().document().data_offset()
    }

    pub(crate) fn tensor_descriptors(&self) -> Vec<TensorDescriptor> {
        self.source().document().tensors().to_vec()
    }

    /// Step 5 with the framing named explicitly.
    fn encoder_framed(&self, added: AddedTokens) -> ServingResult<FrozenPromptEncoder<'_>> {
        Ok(FrozenPromptEncoder {
            tokenizer: self.tokenizer()?,
            version: &self.tokenizer_version,
            added,
        })
    }

    /// The bytes one token spells, verbatim.
    ///
    /// **Verbatim, and that word is load-bearing.** `DecodeOptions::as_reader_text(true)` drops one
    /// leading space from the *first piece of a sequence*; calling it per token would drop a space
    /// from every piece, because a per-token call is always at the start of its own sequence. The
    /// first-piece decision is a property of the stream and is made once, in
    /// [`LeadingSpacePolicy`], never here.
    pub fn token_bytes(&self, token: u32) -> ServingResult<Vec<u8>> {
        self.tokenizer()?
            .decode(&[token], DecodeOptions::verbatim())
            .map_err(ServingRefusal::Tokenizer)
    }

    /// The text one token spells, for a template that has to write the marker itself.
    ///
    /// A `String` rather than the bytes, because what it feeds is
    /// `tenta_templates::BosEosPolicy`, which holds spellings and not byte strings. A token whose
    /// vocabulary entry is not UTF-8 is refused rather than replaced: a begin-of-sequence marker
    /// spelled with a replacement character would put a different token in the prompt than the one
    /// the file declares, which is the whole class of defect an exact frozen contract exists to
    /// stop.
    pub fn token_spelling(&self, token: u32) -> ServingResult<String> {
        let bytes = self.token_bytes(token)?;
        String::from_utf8(bytes).map_err(|error| ServingRefusal::ModelAdmissionRefused {
            subject: "the spelling of a special token",
            reason: error.to_string(),
        })
    }

    /// Whether this token spells nothing a reader sees — a marker, rendered suppressed.
    ///
    /// Read from the vocabulary, never from the text: a token whose *content* is the eleven
    /// characters `<tool_call>` spells those eleven characters and is not a marker. See
    /// [`LeadingSpacePolicy`] and this crate's `marker_looking_text_is_content` test.
    pub fn spells_nothing_visible(&self, token: u32) -> ServingResult<bool> {
        let suppressed = self
            .tokenizer()?
            .decode(
                &[token],
                DecodeOptions {
                    special_tokens: SpecialTokenRendering::Suppressed,
                    leading_space: LeadingSpace::Kept,
                },
            )
            .map_err(ServingRefusal::Tokenizer)?;
        Ok(suppressed.is_empty())
    }
}

/// The refusal of a model whose ready tokenizer is absent.
fn absent_tokenizer() -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject: "completed tokenizer",
        reason: "the original ready tokenizer is absent".to_owned(),
    }
}

/// Immutable identity of an admitted model and its declared shape.
#[derive(Clone, Debug, PartialEq)]
pub struct AdmittedModelSnapshot {
    source: ContentHash,
    source_length: u64,
    profile: ProfileDescriptor,
    shape: tenta_core_types::ModelShape,
    shape_hash: ContentHash,
    model_pin: ContentHash,
    processors_pin: ContentHash,
    configuration_pin: ContentHash,
    hash: ContentHash,
    /// The tokens the file's picks never answer (ABI 85), as the load's shape carries them.
    suppressed: tenta_device::plugin::repr::SuppressedTokensRepr,
}

impl AdmittedModelSnapshot {
    /// **The tokens the model's picks never answer** (ABI 85, ADR-0013 amendment of 2026-12-17): the file's own
    /// `tokenizer.ggml.suppress_tokens`, the block the load's shape carries.
    #[must_use]
    pub const fn suppressed(&self) -> tenta_device::plugin::repr::SuppressedTokensRepr {
        self.suppressed
    }

    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.hash
    }

    #[must_use]
    pub const fn source(&self) -> &ContentHash {
        &self.source
    }

    #[must_use]
    pub const fn source_length(&self) -> u64 {
        self.source_length
    }

    #[must_use]
    pub const fn profile(&self) -> &ProfileDescriptor {
        &self.profile
    }

    #[must_use]
    pub const fn shape(&self) -> &tenta_core_types::ModelShape {
        &self.shape
    }

    #[must_use]
    pub const fn shape_hash(&self) -> &ContentHash {
        &self.shape_hash
    }

    #[must_use]
    pub const fn model_pin(&self) -> &ContentHash {
        &self.model_pin
    }

    #[must_use]
    pub const fn processors_pin(&self) -> &ContentHash {
        &self.processors_pin
    }

    #[must_use]
    pub const fn configuration_pin(&self) -> &ContentHash {
        &self.configuration_pin
    }
}

pub(crate) fn resident_profile(kind: ResidentProfileKind) -> ServingResult<ProfileDescriptor> {
    let profiles = tenta_execution_artifact::resident_profiles()
        .map_err(|error| model_identity_refusal(error.to_string()))?;
    let profile = profiles
        .iter()
        .find(|candidate| {
            candidate
                .decode_body()
                .is_ok_and(|body| body.profile_kind == kind)
        })
        .ok_or_else(|| model_identity_refusal("resident profile is not registered".to_owned()))?;
    lookup_resident_profile(&profile.descriptor())
        .map(|registered| registered.descriptor())
        .map_err(|error| model_identity_refusal(error.to_string()))
}

/// **The resident profile kind a file of `family` with these tensors loads under** (ADR-0016, ADR-0070): the family's
/// kind, and for the Qwen 3.5 hybrid the one its matrices' encodings name: NVFP4 matrices load under the NVFP4
/// profile, MXFP4 matrices under the Quark W4A4 profile, the mixed `Q4_K_M` mix AMD's mixed engine fixes (every
/// projection of attention and the recurrence `Q8_0`, the attention output and the untied head `Q6_K`, the
/// feed-forward and the embedding `Q4_K`, no prediction block) under the mixed profile, and every other mix under the
/// hybrid profile. Read from the directory alone, so the producer's pass over a file still streaming reads the kind
/// the load will.
#[must_use]
pub fn resident_profile_kind(
    family: tenta_core_types::ModelFamily,
    tensors: &[TensorDescriptor],
) -> ResidentProfileKind {
    use tenta_core_types::ModelFamily;
    match family {
        ModelFamily::LlamaDense => ResidentProfileKind::DenseNative,
        ModelFamily::LlamaBidirectional => ResidentProfileKind::LlamaBidirectional,
        ModelFamily::Qwen3Dense => ResidentProfileKind::Qwen3Dense,
        ModelFamily::GemmaEmbedding2 => ResidentProfileKind::GemmaEmbedding2,
        ModelFamily::OlmoeRouted => ResidentProfileKind::RoutedExperts,
        ModelFamily::RobertaPostNorm => ResidentProfileKind::PostNormEncoder,
        ModelFamily::Gemma4Text => ResidentProfileKind::Gemma4Text,
        ModelFamily::NemoChonkNano => ResidentProfileKind::NemoChonkNano,
        ModelFamily::MuseGlimmerText => ResidentProfileKind::MuseGlimmerText,
        // a `qwen4exp` member kept as stored (a llama.cpp file or an MLX release): the routed-stream kind's version 3
        // (ADR-0068 amendments of 2026-12-08 and 2026-12-09)
        ModelFamily::Qwen4Exp => ResidentProfileKind::RoutedStream,
        ModelFamily::Qwen35Hybrid => hybrid_kind(tensors),
    }
}

/// **What a start-up decision knows of a model before admission** (ADR-0070): its family, the resident kind its
/// matrices' encodings name, the encoding most of its matrix bytes are stored in, its activation format, its shape
/// essentials, whether it carries a prediction block, and two digests: its layout's (every geometry key and every
/// tensor's name, dimensions and encoding, [`tenta_model_formats::layout_digest`]) and its vocabulary's. All of it is
/// read from the file's header and directory alone ([`ModelClass::read`]).
///
/// Two kinds of table read it (ADR-0070, item 4 of the decision): a row that chooses a kernel path whose bits a
/// permanent test held (the Apple GPU's 512-row pass) keys on the whole layout, so another quantization recipe of the
/// same base is another row; a row that only weighs speed (a wide pass on NVIDIA, a drafter) keys on the coarse class,
/// family, kind, bulk encoding and shape, so a fine-tune of a measured release inherits it. A class no row lists takes
/// the table's conservative default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelClass {
    /// The family the file's architecture names.
    pub family: tenta_core_types::ModelFamily,
    /// The resident kind it loads under ([`resident_profile_kind`]).
    pub kind: ResidentProfileKind,
    /// The encoding most of its matrix bytes are stored in.
    pub bulk: QuantizationType,
    /// **The bits a code of an MLX release's affine matrices** (its bulk the `I32` code words: a first layer's gate
    /// stores `hidden · bits / 32` words a row), zero for any other file.
    pub affine_bits: u32,
    /// **The columns a group of an MLX release's affine matrices shares one scale and bias over** (a first layer's
    /// gate stores `hidden / group` of them a row), zero for any other file.
    pub affine_group: u32,
    /// The format its products read activations in.
    pub activation: tenta_core_types::ActivationFormat,
    /// Its decoder layers.
    pub decoder_layers: usize,
    /// Its model width.
    pub hidden: usize,
    /// Whether it carries a prediction block (a multi-token-prediction head after its decoder layers).
    pub predicts: bool,
    /// The digest of its layout ([`tenta_model_formats::layout_digest`]).
    pub layout: [u8; 32],
    /// The digest of its vocabulary ([`tenta_model_formats::vocabulary_digest`]).
    pub vocabulary: [u8; 32],
    /// **Whether the backend that serves it computes the FP8 prompt products a class declares** (not the file's: the
    /// start-up sets it for its backend, [`Self::served_by`]): a class's own declaration ([`Self::class_precision`])
    /// is its default only where it is computed; an activation format's ([`tenta_core_types::ActivationFormat`]) is
    /// declared everywhere, as it was.
    pub class_prompt_computed: bool,
    /// **Whether the release declares an FP8 key/value cache** (its `config.json` or `hf_quant_config.json`, written
    /// into the header as [`tenta_model_formats::RELEASE_KV_CACHE_KEY`]; a GGUF file declares none): the served cache's
    /// default where the backend takes a release's declaration (ADR-0050 amendment of 2026-12-15).
    pub release_cache_fp8: bool,
    /// Whether the file names tokens that no pick answers (ABI 85, `tokenizer.ggml.suppress_tokens`).
    pub suppresses: bool,
}

impl ModelClass {
    /// **The class of a recognised model read from `document`.**
    #[must_use]
    pub fn of(
        model: &tenta_model_formats::RecognisedModel,
        document: &dyn tenta_model_formats::GgufMetadata,
    ) -> Self {
        let tensors = document.tensors();
        let mut bytes: Vec<(QuantizationType, u64)> = Vec::new();
        for tensor in tensors.iter().filter(|tensor| tensor.dimensions.len() >= 2) {
            match bytes
                .iter_mut()
                .find(|(encoding, _)| *encoding == tensor.quantization)
            {
                Some((_, sum)) => *sum += tensor.byte_len,
                None => bytes.push((tensor.quantization, tensor.byte_len)),
            }
        }
        let bulk = bytes
            .iter()
            .max_by_key(|(_, sum)| *sum)
            .map_or(QuantizationType::F32, |(encoding, _)| *encoding);
        let affine_bits = tensors
            .iter()
            .find(|tensor| tensor.name == "blk.0.ffn_gate.weight")
            .filter(|tensor| bulk == QuantizationType::I32 && tensor.quantization == bulk)
            .and_then(|tensor| tensor.dimensions.first())
            .and_then(|words| {
                let hidden = u64::try_from(model.hidden)
                    .ok()
                    .filter(|hidden| *hidden > 0)?;
                (words * 32)
                    .is_multiple_of(hidden)
                    .then(|| u32::try_from(words * 32 / hidden).ok())
                    .flatten()
            })
            .unwrap_or(0);
        let affine_group = tensors
            .iter()
            .find(|tensor| tensor.name == "blk.0.ffn_gate.scales")
            .filter(|_| affine_bits > 0)
            .and_then(|tensor| tensor.dimensions.first())
            .and_then(|groups| {
                let hidden = u64::try_from(model.hidden).ok()?;
                (*groups > 0 && hidden.is_multiple_of(*groups))
                    .then(|| u32::try_from(hidden / groups).ok())
                    .flatten()
            })
            .unwrap_or(0);
        Self {
            family: model.family,
            kind: resident_profile_kind(model.family, tensors),
            bulk,
            affine_bits,
            affine_group,
            activation: model.activation_format(),
            decoder_layers: model.decoder_layers,
            hidden: model.hidden,
            // Release prediction tensors are kept outside the 40 execution layers. GGUF
            // targets take a separate sidecar even if they advertise an extra block.
            predicts: if model.family == tenta_core_types::ModelFamily::NemoChonkNano {
                document.is_release()
            } else {
                model.blocks > model.decoder_layers
            },
            layout: tenta_model_formats::layout_digest(document),
            vocabulary: tenta_model_formats::vocabulary_digest(document),
            class_prompt_computed: false,
            release_cache_fp8: release_declares_its_cache(document),
            suppresses: !model.suppressed.is_empty(),
        }
    }

    /// **This class as served by a backend that does (or does not) compute a class-declared FP8 prompt.**
    #[must_use]
    pub const fn served_by(self, computes_class_prompt: bool) -> Self {
        Self {
            class_prompt_computed: computes_class_prompt,
            ..self
        }
    }

    /// **The lossy precision the class itself declares** (ADR-0070: its architecture and shape, never a file's hash):
    /// Gemma 4 31B (`gemma4`, sixty decoder layers of width 5,376) whose matrices are `Q4_0` (the QAT GGUF), MXFP4
    /// (AMD's Quark release) or an MLX release's 4-bit affine codes in groups of 64, the one setting AMD's W4A8 affine
    /// product runs (2026-12-11; its 8-bit release and any other group keep the exact prompt) takes the FP8 prompt products ([`tenta_core_types::GEMMA4_31B_PROMPT_PRECISION`], the
    /// owner's word of 2026-12-07); every other class declares nothing of its own.
    #[must_use]
    pub const fn class_precision(&self) -> Option<&'static tenta_core_types::PrecisionLineage> {
        if matches!(self.family, tenta_core_types::ModelFamily::Gemma4Text)
            && self.decoder_layers == GEMMA4_31B_LAYERS
            && self.hidden == GEMMA4_31B_HIDDEN
            && (matches!(self.bulk, QuantizationType::Q4_0 | QuantizationType::Mxfp4)
                || (matches!(self.bulk, QuantizationType::I32)
                    && self.affine_bits == 4
                    && self.affine_group == 64))
        {
            Some(&tenta_core_types::GEMMA4_31B_PROMPT_PRECISION)
        } else {
            None
        }
    }

    /// **Whether a tensor group serves this class at its own declaration**: every class but an MLX release's (its
    /// group's FP8 prompt is not measured, 2026-12-11), whose ranks keep the exact prompt and the half-precision cache.
    #[must_use]
    pub const fn group_takes_class_precision(&self) -> bool {
        !matches!(self.bulk, QuantizationType::I32)
    }

    /// **Whether a written FP8 prompt narrows this class's products**: an MXFP4-activation file's (the W4A4 model's),
    /// or a class whose own declaration names the FP8 prompt where its backend computes it.
    #[must_use]
    pub fn takes_fp8_prompt(&self) -> bool {
        self.activation == tenta_core_types::ActivationFormat::Mxfp4Block32
            || (self.class_prompt_computed
                && self
                    .class_precision()
                    .is_some_and(|lineage| lineage.prompt_fp8))
    }

    /// Recognise a model from its header and tensor directory without reading its payload.
    ///
    /// # Errors
    ///
    /// Returns an error if the model cannot be read or recognised.
    pub fn read(path: &std::path::Path) -> Result<Self, String> {
        Self::read_with_source(path).map(|(class, _)| class)
    }

    /// Return the model class and whether its source is a safetensors release.
    /// The same recognised header supplies both values. Names and file
    /// extensions play no part in this distinction.
    ///
    /// # Errors
    ///
    /// Returns an error if the model cannot be read or recognised.
    pub fn read_with_source(path: &std::path::Path) -> Result<(Self, bool), String> {
        read_header(path).map(|(class, _, release)| (class, release))
    }

    /// **The coarse class a drafter's match reads** (family-free: the architecture is matched beside it).
    #[must_use]
    pub const fn draft_class(&self) -> tenta_speculative::drafter::DraftClass {
        tenta_speculative::drafter::DraftClass {
            kind: self.kind,
            bulk: self.bulk,
            decoder_layers: self.decoder_layers,
            hidden: self.hidden,
        }
    }

    /// **What the file of `path` says of itself for a drafter's match**, read from its header alone (ADR-0070).
    ///
    /// # Errors
    ///
    /// The refusal of [`ModelClass::read`].
    pub fn read_draft_target(
        path: &std::path::Path,
    ) -> Result<tenta_speculative::drafter::DraftTarget, String> {
        read_header(path).map(|(_, target, _)| target)
    }

    /// **The drafter's view of a file of this class recognised as `model`.**
    #[must_use]
    pub fn draft_target(
        &self,
        model: &tenta_model_formats::RecognisedModel,
    ) -> tenta_speculative::drafter::DraftTarget {
        tenta_speculative::drafter::DraftTarget {
            architecture: self.family.architecture().to_owned(),
            vocabulary: self.vocabulary,
            class: self.draft_class(),
            predicts: self.predicts,
            lineage: model.lineage.clone(),
        }
    }

    /// **The precision the class is served at when the operator chooses none**: its activation format's, else its own
    /// declaration ([`Self::class_precision`]) where its backend computes it.
    #[must_use]
    pub const fn default_precision(&self) -> Option<&'static tenta_core_types::PrecisionLineage> {
        match self.activation.default_precision() {
            Some(lineage) => Some(lineage),
            None if self.class_prompt_computed => self.class_precision(),
            None => None,
        }
    }
}

/// Gemma 4 31B's decoder layers and model width: the class that declares the FP8 prompt products.
const GEMMA4_31B_LAYERS: usize = 60;
const GEMMA4_31B_HIDDEN: usize = 5_376;

/// The model class, its drafter's view and the source container share one header read.
type HeaderAnswer = Result<(ModelClass, tenta_speculative::drafter::DraftTarget, bool), String>;

fn safetensors_source(header: &dyn tenta_model_formats::GgufMetadata) -> bool {
    header.is_release()
}

/// **A file's class and drafter view, read from the header of the file as it is opened now**: never remembered by path,
/// so a decision that bears on a row's bits (the Apple GPU's prompt pass, the precision) reads the bytes it will load,
/// whatever replaced the file under its name.
fn read_header(path: &std::path::Path) -> HeaderAnswer {
    use tenta_model_formats::{GgufHeader, GgufLimits, GgufReadConstruction, GgufReadInput};
    if tenta_model_formats::is_release_directory(path) {
        let header = tenta_model_formats::read_release_header(path)
            .map_err(|cause| format!("the release does not read: {cause}"))?;
        let model = tenta_model_formats::recognise(&header).map_err(|cause| cause.to_string())?;
        let class = ModelClass::of(&model, &header);
        let target = class.draft_target(&model);
        return Ok((class, target, safetensors_source(&header)));
    }
    if tenta_model_formats::names_two_members(path) {
        let header = GgufHeader::nano_pair(path, GgufLimits::default())?;
        let model = tenta_model_formats::recognise(&header).map_err(|e| e.to_string())?;
        let class = ModelClass::of(&model, &header);
        return Ok((
            class,
            class.draft_target(&model),
            safetensors_source(&header),
        ));
    }
    let mut original = GgufReadConstruction::<std::fs::File>::holding(
        GgufReadInput::Path {
            path: path.to_path_buf(),
        },
        GgufLimits::default(),
    );
    let header = GgufHeader::read(&mut original)
        .map_err(|cause| format!("the file's header does not read: {cause:?}"))?;
    let model = tenta_model_formats::recognise(&header).map_err(|cause| cause.to_string())?;
    let class = ModelClass::of(&model, &header);
    let target = class.draft_target(&model);
    Ok((class, target, safetensors_source(&header)))
}

/// **Whether a header carries a release's FP8 cache declaration** ([`ModelClass::release_cache_fp8`]): the release door's
/// key, read from the door's own header alone; a GGUF file's header declares nothing, whatever keys it writes.
fn release_declares_its_cache(document: &dyn tenta_model_formats::GgufMetadata) -> bool {
    document.is_release()
        && matches!(
            document.metadata(tenta_model_formats::RELEASE_KV_CACHE_KEY),
            Some(tenta_model_formats::MetadataValue::String(value))
                if value == tenta_model_formats::RELEASE_KV_CACHE_FP8
        )
}

/// The hybrid's kind by its matrices' encodings ([`resident_profile_kind`]).
fn hybrid_kind(tensors: &[TensorDescriptor]) -> ResidentProfileKind {
    use QuantizationType::{Mxfp4, Nvfp4, Q4K, Q6K, Q8_0};
    if tensors.iter().any(|tensor| tensor.quantization == Nvfp4) {
        return ResidentProfileKind::Qwen36Nvfp4Mixed;
    }
    if tensors.iter().any(|tensor| tensor.quantization == Mxfp4) {
        return ResidentProfileKind::Qwen38Mxfp4;
    }
    // the encoding the mixed engine fixes for a tensor of this name, `None` for a tensor outside its matrices
    let mixed = |name: &str| {
        let suffix = name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
            .map_or(name, |(_, suffix)| suffix);
        match suffix {
            "token_embd.weight" | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight" => {
                Some(Q4K)
            }
            "output.weight" | "attn_output.weight" => Some(Q6K),
            "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_qkv.weight"
            | "attn_gate.weight" | "ssm_alpha.weight" | "ssm_beta.weight" | "ssm_out.weight" => {
                Some(Q8_0)
            }
            _ => None,
        }
    };
    let untied = tensors.iter().any(|tensor| tensor.name == "output.weight");
    let predicts = tensors.iter().any(|tensor| tensor.name.contains(".nextn."));
    // the mixed engine's closed shape: 64 layers of 5,120 (another size of the same mix is the hybrid's)
    let width = tensors
        .iter()
        .find(|tensor| tensor.name == "token_embd.weight")
        .and_then(|tensor| tensor.dimensions.first().copied());
    let layers = tensors
        .iter()
        .filter_map(|tensor| {
            tensor
                .name
                .strip_prefix("blk.")?
                .split_once('.')?
                .0
                .parse::<u64>()
                .ok()
        })
        .max()
        .map(|last| last + 1);
    let closed_shape = width == Some(5120) && layers == Some(64);
    let fixed_mix = tensors
        .iter()
        .all(|tensor| mixed(&tensor.name).is_none_or(|encoding| encoding == tensor.quantization));
    if untied && !predicts && fixed_mix && closed_shape {
        ResidentProfileKind::Qwen38Mixed
    } else {
        ResidentProfileKind::Qwen35Hybrid
    }
}

fn model_identity_refusal(reason: String) -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject: "resident model profile",
        reason,
    }
}

fn validate_snapshot_shape(shape: &tenta_core_types::ModelShape) -> ServingResult<()> {
    if shape == &tenta_core_types::ModelShape::nemochonk_nano() && shape.rope_base.to_bits() == 0 {
        return Ok(());
    }
    let valid = shape.layers > 0
        && shape.hidden > 0
        && shape.feed_forward > 0
        && shape.query_heads > 0
        && shape.kv_heads > 0
        && shape.head_dim > 0
        && shape.kv_elements == shape.kv_heads.checked_mul(shape.head_dim).unwrap_or(0)
        && shape.rotary_dim > 0
        && shape.rotary_dim <= shape.head_dim
        && shape.rotary_dim.is_multiple_of(2)
        && shape.context > 0
        && shape.vocabulary > 0
        && shape.rope_base.is_finite()
        && shape.epsilon.is_finite()
        && shape.epsilon > 0.0
        && shape.recurrence.is_none_or(|recurrence| {
            recurrence.gdp.is_none()
                && recurrence.state > 0
                && recurrence.key_heads > 0
                && recurrence.value_heads > 0
                && recurrence.conv_kernel > 0
                && recurrence.full_attention_interval > 0
                && recurrence.full_attention_interval <= shape.layers
        });
    if valid {
        Ok(())
    } else {
        Err(ServingRefusal::ModelAdmissionRefused {
            subject: "model snapshot shape",
            reason: "declared shape is outside the admitted geometry".to_owned(),
        })
    }
}

fn as_u64(value: usize, subject: &'static str) -> ServingResult<u64> {
    u64::try_from(value).map_err(|_| ServingRefusal::ModelAdmissionRefused {
        subject,
        reason: "shape value does not fit the canonical width".to_owned(),
    })
}

fn write_shape(
    writer: &mut CanonicalWriter,
    shape: &tenta_core_types::ModelShape,
) -> ServingResult<()> {
    for value in [
        shape.layers,
        shape.hidden,
        shape.feed_forward,
        shape.query_heads,
        shape.kv_heads,
        shape.head_dim,
        shape.kv_elements,
        shape.rotary_dim,
    ] {
        writer.u64(as_u64(value, "model snapshot shape")?);
    }
    writer.u32(shape.rope_base.to_bits());
    writer.u32(shape.epsilon.to_bits());
    writer.u64(as_u64(shape.context, "model snapshot context")?);
    writer.u64(as_u64(shape.vocabulary, "model snapshot vocabulary")?);
    match shape.recurrence {
        Some(recurrence) => {
            writer.u32(1);
            for value in [
                recurrence.state,
                recurrence.key_heads,
                recurrence.value_heads,
                recurrence.conv_kernel,
                recurrence.full_attention_interval,
            ] {
                writer.u64(as_u64(value, "model snapshot recurrence")?);
            }
        }
        None => writer.u32(0),
    }
    if let Some(schedule) = shape.recurrence.and_then(|r| r.gdp) {
        for word in schedule.words() {
            writer.u64(word);
        }
        let moe = shape
            .moe
            .ok_or_else(|| model_identity_refusal("missing Nano experts".to_owned()))?;
        for width in [
            moe.expert_count,
            moe.top_k,
            moe.expert_width,
            moe.shared_experts,
            moe.shared_width,
            moe.moe_layers,
            usize::from(moe.shared_gate),
        ] {
            writer.u64(as_u64(width, "Nano MoE width")?);
        }
    }
    Ok(())
}

/// Verified metadata and the canonical load snapshot for one Nano target.
/// Keep the destination private until all writes and the final seal succeed.
pub struct NanoPreparedTarget {
    resident: tenta_execution_artifact::ResidentMetadata,
    snapshot: AdmittedModelSnapshot,
    manifest: tenta_execution_artifact::ExecutionManifest,
    metadata: Vec<u8>,
}

/// A physical upload plan tied to the exact prepared manifest that produced it.
/// Discard every destination on error. No transfer makes a model visible.
pub struct NanoRankUpload<'a> {
    target: &'a NanoPreparedTarget,
    layout: tenta_tensor_parallel::nemochonk::NanoRankLayout,
}

impl NanoRankUpload<'_> {
    #[must_use]
    pub fn layout(&self) -> &tenta_tensor_parallel::nemochonk::NanoRankLayout {
        &self.layout
    }

    /// Divide a verified leaf only at rank boundaries. Deliver the metadata
    /// after all tensor digests and member identities have been checked.
    /// Alignment gaps are unwritten. Initialize the destination first if a
    /// consumer requires zero padding.
    pub fn upload(
        &self,
        set: &mut tenta_model_formats::NanoTargetSource<'_>,
        scratch: &mut [u8],
        mut cancelled: impl FnMut() -> bool,
        mut put: impl FnMut(usize, u64, &[u8]) -> Result<(), String>,
    ) -> ServingResult<()> {
        self.target
            .upload(set, scratch, &mut cancelled, |span, offset, bytes, _| {
                self.layout.write_verified(span, offset, bytes, &mut put)
            })?;
        if cancelled() {
            return Err(model_identity_refusal(
                "interrupted Nano metadata upload".to_owned(),
            ));
        }
        let section = self
            .target
            .manifest
            .sections
            .first()
            .ok_or_else(|| model_identity_refusal("missing Nano metadata".to_owned()))?;
        let (rank, local, remaining) = self
            .layout
            .locate(section.span, section.offset)
            .map_err(|e| model_identity_refusal(e.to_string()))?;
        if remaining != self.target.metadata.len() as u64 {
            return Err(model_identity_refusal(
                "invalid Nano metadata placement".to_owned(),
            ));
        }
        put(rank, local, &self.target.metadata).map_err(model_identity_refusal)
    }
}

impl NanoPreparedTarget {
    pub(crate) fn into_production(
        self,
    ) -> (
        tenta_execution_artifact::ExecutionManifest,
        Vec<u8>,
        tenta_execution_artifact::ResidentMetadata,
    ) {
        (self.manifest, self.metadata, self.resident)
    }

    /// Plan only within the per-rank space left for target bytes.
    pub fn rank_upload(&self, limits: &[u64]) -> ServingResult<NanoRankUpload<'_>> {
        let layout = tenta_tensor_parallel::nemochonk::NanoRankLayout::new(&self.manifest, limits)
            .map_err(|e| model_identity_refusal(e.to_string()))?;
        Ok(NanoRankUpload {
            target: self,
            layout,
        })
    }

    #[must_use]
    pub fn snapshot(&self) -> &AdmittedModelSnapshot {
        &self.snapshot
    }

    #[must_use]
    pub fn manifest(&self) -> &tenta_execution_artifact::ExecutionManifest {
        &self.manifest
    }

    #[must_use]
    pub fn metadata(&self) -> &[u8] {
        &self.metadata
    }

    /// Emit one contiguous, authenticated write per leaf. The section bytes
    /// above are supplied separately from tensor uploads.
    pub fn upload(
        &self,
        set: &mut tenta_model_formats::NanoTargetSource<'_>,
        scratch: &mut [u8],
        cancelled: impl FnMut() -> bool,
        mut put: impl FnMut(u32, u64, &[u8], &ContentHash) -> Result<(), String>,
    ) -> ServingResult<()> {
        use tenta_execution_artifact::{LeafLedger, TREE_CHUNK_BYTES, write_tree_hash};
        if set.identity() != (self.snapshot.source_length(), self.snapshot.source()) {
            return Err(model_identity_refusal(
                "different Nano upload source".to_owned(),
            ));
        }
        let ledgers = [0, 1].map(|span| LeafLedger::of_span(&self.manifest, span));
        let [weights, constants] = ledgers;
        let mut ledgers = [
            weights.map_err(|e| model_identity_refusal(e.to_string()))?,
            constants.map_err(|e| model_identity_refusal(e.to_string()))?,
        ];
        let destinations = self
            .manifest
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect::<std::collections::BTreeMap<_, _>>();
        set.stream_authenticated(scratch, cancelled, |src, relative, bytes| {
            let t = destinations
                .get(src.tensor().name.as_str())
                .ok_or("missing Nano destination")?;
            let start = t
                .offset
                .checked_add(relative)
                .ok_or("Nano upload offset overflow")?;
            let leaf = usize::try_from(relative / TREE_CHUNK_BYTES).map_err(|e| e.to_string())?;
            let expected = t
                .chunks
                .get(leaf)
                .ok_or("missing Nano destination digest")?;
            let len = bytes.len() as u64;
            let hash =
                write_tree_hash(len, std::slice::from_ref(expected)).map_err(|e| e.to_string())?;
            let ledger = ledgers
                .get_mut(t.span as usize)
                .ok_or("unexpected Nano span")?;
            let range = ledger.locate(start, len).map_err(|e| format!("{e:?}"))?;
            ledger
                .verify(range, bytes, &hash)
                .map_err(|e| format!("{e:?}"))?;
            put(t.span, start, bytes, &hash)?;
            ledger.mark(range);
            Ok(())
        })
        .map_err(model_identity_refusal)?;
        if ledgers
            .iter()
            .any(|ledger| ledger.first_unverified().is_some())
        {
            return Err(model_identity_refusal(
                "incomplete Nano tensor upload".to_owned(),
            ));
        }
        Ok(())
    }
}

fn check_nano_pins(
    set: &tenta_model_formats::NanoTargetSource<'_>,
    pins: &PinnedVersions,
) -> ServingResult<()> {
    let (_, source) = set.identity();
    if pins.context_window() != tenta_core_types::ModelShape::nemochonk_nano().context
        || pins.model() != &version_of(MODEL_VERSION_DOMAIN, *source.digest())?
        || pins.processors() != &version_of(TOKENIZER_VERSION_DOMAIN, *source.digest())?
        || pins.configuration() != &version_of(CONFIGURATION_VERSION_DOMAIN, *source.digest())?
        || set.tensors().len() != 1048
    {
        return Err(model_identity_refusal(
            "inconsistent Nano target or context".to_owned(),
        ));
    }
    Ok(())
}

/// Prepare a bound Nano target without publishing it to any backend.
pub fn prepare_nano_target(
    set: &mut tenta_model_formats::NanoTargetSource<'_>,
    pins: &PinnedVersions,
) -> ServingResult<NanoPreparedTarget> {
    use tenta_execution_artifact::{
        BindingSchemaExpectation, ExecutionManifest, NEMOCHONK_BINDING_ID, NanoSourceSpan,
        ResidentMetadata, ResidentMetadataContext, nemochonk_manifest, nemochonk_resident_metadata,
    };
    let shape = tenta_core_types::ModelShape::nemochonk_nano();
    validate_snapshot_shape(&shape)?;
    let (length, source) = set.identity();
    check_nano_pins(set, pins)?;
    let profile = resident_profile(ResidentProfileKind::NemoChonkNano)?;
    let snapshot = hash_snapshot(source, length, &profile, &shape, &hash_shape(&shape)?, pins)?;
    let block = set.origin().clone();
    let admitted = block
        .identity()
        .map_err(|e| model_identity_refusal(e.to_string()))?;
    if (&admitted.identity, admitted.length) != (source, length) {
        return Err(model_identity_refusal(
            "inconsistent Nano source set".to_owned(),
        ));
    }
    let spans = set
        .tensors()
        .map(|entry| {
            let t = entry.tensor();
            NanoSourceSpan {
                name: t.name.clone(),
                offset: entry.aggregate_offset(),
                length: t.byte_len,
                dimensions: t.dimensions.clone(),
                ggml_type: t.quantization.ggml_type(),
                digest: entry.digest(),
            }
        })
        .collect();
    let metadata = nemochonk_resident_metadata(snapshot.clone(), block, spans)
        .map_err(|e| model_identity_refusal(e.to_string()))?;
    let id = tenta_plan::BindingSchemaId::new(NEMOCHONK_BINDING_ID)
        .map_err(|e| model_identity_refusal(e.to_string()))?;
    let schema = tenta_plan::BindingSchema::seal(
        id,
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .map_err(|e| model_identity_refusal(e.to_string()))?;
    let binding = BindingSchemaExpectation {
        id: NEMOCHONK_BINDING_ID.to_owned(),
        version: 1,
        hash: schema.canonical_hash().clone(),
    };
    let ctx = ResidentMetadataContext {
        profile: lookup_resident_profile(&profile)
            .map_err(|e| model_identity_refusal(e.to_string()))?,
        manifest: None,
        admitted_source: &admitted,
        expected_model_snapshot: &snapshot,
        expected_binding_schema: &binding,
    };
    let bytes = metadata
        .encode(&ctx)
        .map_err(|e| model_identity_refusal(e.to_string()))?;
    let leaves = set.tensors().map(|own| own.leaves().to_vec()).collect();
    let manifest = nemochonk_manifest(&metadata, &bytes, &ctx, leaves)
        .map_err(|e| model_identity_refusal(e.to_string()))?;
    let encoded = manifest
        .encode()
        .map_err(|e| model_identity_refusal(e.to_string()))?;
    let decoded =
        ExecutionManifest::decode(&encoded).map_err(|e| model_identity_refusal(e.to_string()))?;
    let roundtrip = ResidentMetadata::decode(
        &bytes,
        &ResidentMetadataContext {
            manifest: Some(&decoded),
            ..ctx
        },
    )
    .map_err(|e| model_identity_refusal(e.to_string()))?;
    if roundtrip != metadata || decoded != manifest {
        return Err(model_identity_refusal(
            "Nano manifest round trip changed".to_owned(),
        ));
    }
    Ok(NanoPreparedTarget {
        resident: roundtrip,
        snapshot: AdmittedModelSnapshot {
            source: admitted.identity,
            source_length: length,
            profile,
            shape_hash: hash_shape(&shape)?,
            shape,
            model_pin: pins.model().clone(),
            processors_pin: pins.processors().clone(),
            configuration_pin: pins.configuration().clone(),
            hash: snapshot,
            suppressed: tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        },
        manifest,
        metadata: bytes,
    })
}

fn shape_schema_version(shape: &tenta_core_types::ModelShape) -> u32 {
    if shape.recurrence.is_some_and(|r| r.gdp.is_some()) {
        2
    } else {
        1
    }
}

fn hash_shape(shape: &tenta_core_types::ModelShape) -> ServingResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    write_shape(&mut writer, shape)?;
    let schema = SchemaId::new("model-shape", shape_schema_version(shape))
        .map_err(|error| model_identity_refusal(error.to_string()))?;
    writer
        .hash(schema)
        .map_err(|error| model_identity_refusal(error.to_string()))
}

fn hash_snapshot(
    source: &ContentHash,
    source_length: u64,
    profile: &ProfileDescriptor,
    shape: &tenta_core_types::ModelShape,
    shape_hash: &ContentHash,
    pins: &PinnedVersions,
) -> ServingResult<ContentHash> {
    hash_snapshot_with_attachments(
        source,
        source_length,
        profile,
        shape,
        shape_hash,
        pins,
        [None; 3],
    )
}

/// Configuration and weights in vision, native MTP and DFlash2 order.
type Attachments<'a> = [Option<(&'a ContentHash, &'a ContentHash)>; 3];

fn hash_snapshot_with_attachments(
    source: &ContentHash,
    source_length: u64,
    profile: &ProfileDescriptor,
    shape: &tenta_core_types::ModelShape,
    shape_hash: &ContentHash,
    pins: &PinnedVersions,
    attachments: Attachments<'_>,
) -> ServingResult<ContentHash> {
    let version = shape_schema_version(shape);
    if (version == 2) != (profile.name == tenta_execution_artifact::NEMOCHONK_PROFILE_NAME)
        || (version == 1 && attachments.iter().any(Option::is_some))
    {
        return Err(model_identity_refusal(
            "inconsistent Nano identity inputs".to_owned(),
        ));
    }
    let mut writer = CanonicalWriter::new();
    writer.digest(source);
    writer.u64(source_length);
    writer.text(&profile.name);
    writer.u32(profile.version);
    writer.digest(&profile.body_hash);
    writer.digest(&profile.schema_ref);
    writer.digest(shape_hash);
    write_shape(&mut writer, shape)?;
    writer.digest(pins.model());
    writer.digest(pins.processors());
    writer.digest(pins.configuration());
    if version == 2 {
        for attachment in attachments {
            writer.u32(u32::from(attachment.is_some()));
            if let Some((config, weights)) = attachment {
                writer.digest(config);
                writer.digest(weights);
            }
        }
    }
    let schema = SchemaId::new("model-snapshot", version)
        .map_err(|error| model_identity_refusal(error.to_string()))?;
    writer
        .hash(schema)
        .map_err(|error| model_identity_refusal(error.to_string()))
}

/// Which framing tokens step 5 adds, as chapter 40 declares it.
///
/// **This type exists because a frozen file refused to decide for itself and the tree had nowhere
/// to put the answer.** `qwen38-27b-Q4_K_M.gguf` carries no `tokenizer.ggml.add_eos_token`, so
/// `AddedTokens::AsModelDeclares` answers `UndeclaredAddedToken { which: "EOS" }` — correctly,
/// because a tokenizer that guessed would change the tokens the model reads without anyone saying
/// so. `AdmittedModel` then offered exactly two encoders and nothing chose between them per file,
/// which `evidence/TF-P02-024/routed-out.md` §11 recorded as an open finding rather than closing
/// with a default.
///
/// The closure is here: a value of the model hierarchy, [`ConfigKey::PromptFramingOrdinal`], with
/// **no compiled default at any level**. A deployment that has not written it is refused with
/// `ConfigurationValueMissing`; a deployment that writes an ordinal this build has no framing for
/// is refused with [`ServingRefusal::UnknownPromptFraming`]. Neither answer is a guess, which is
/// the whole requirement.
///
/// `AddedTokens::ResolvingUndeclared { beginning, end }` is deliberately **not** a variant here.
/// It carries two independent booleans and would need two keys of its own to have a source and a
/// priority for each; giving it one ordinal would hide one of the two decisions inside the other.
/// Recorded as an open item rather than half-built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptFraming {
    /// The model's own rule. Refuses on a file that declares none, and the refusal stands.
    AsModelDeclares,
    /// No framing token is added at all — for a prompt whose framing the chat template already
    /// wrote, and for a prompt that is already token identifiers.
    NoneAdded,
}

impl PromptFraming {
    /// Every framing this build has, in ordinal order. The ordinal *is* the index.
    pub const ALL: &'static [Self] = &[Self::AsModelDeclares, Self::NoneAdded];

    /// The framing an ordinal names, refusing one this build has no framing for.
    pub fn of_ordinal(ordinal: u64) -> ServingResult<Self> {
        usize::try_from(ordinal)
            .ok()
            .and_then(|index| Self::ALL.get(index))
            .copied()
            .ok_or(ServingRefusal::UnknownPromptFraming { ordinal })
    }

    /// The framing this configuration resolved, with its source, its priority and its status.
    ///
    /// A configuration that declares the key at no level refuses here, and that refusal is the
    /// point: it is the same refusal an operator gets for any value chapter 40 requires and nobody
    /// wrote.
    pub fn of_configuration(configuration: &ServingConfiguration) -> ServingResult<Self> {
        let resolved = configuration.model(ConfigKey::PromptFramingOrdinal)?;
        Self::of_ordinal(resolved.value())
    }

    /// What the tokenizer is told, and the one place the two vocabularies meet.
    #[must_use]
    pub const fn added_tokens(self) -> AddedTokens {
        match self {
            Self::AsModelDeclares => AddedTokens::AsModelDeclares,
            Self::NoneAdded => AddedTokens::None,
        }
    }

    /// The word this framing is reported under, for a trace and for evidence.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AsModelDeclares => "as-model-declares",
            Self::NoneAdded => "none-added",
        }
    }
}

/// One tensor of an admitted model, read through the format crate's own bound.
///
/// The reader is here rather than in the caller because the bound is an admission bound:
/// `MAX_PAYLOAD_READ_BYTES` is `tenta-model-formats`' statement about how much of an untrusted file
/// it will hand over in one call, and a caller that loops around it is a second place holding that
/// rule. `runtime/tools/tenta` had two such loops — one in `session.rs`, one in `qwen.rs` — and they
/// were the same eight lines twice.
#[derive(Debug)]
pub struct AdmittedTensor<'model> {
    name: String,
    payload: TensorPayload<'model>,
    source: tenta_model_formats::FrozenPayloadSource<'model>,
}

impl<'model> AdmittedTensor<'model> {
    pub(crate) fn of(
        source: tenta_model_formats::FrozenPayloadSource<'model>,
        name: &str,
    ) -> ServingResult<Self> {
        let payload = source
            .tensor(name)
            .map_err(|error| ServingRefusal::ModelTensorRefused {
                tensor: name.to_owned(),
                reason: error.to_string(),
            })?;
        Ok(Self {
            name: name.to_owned(),
            payload,
            source,
        })
    }

    /// The descriptor the file spells for this tensor.
    #[must_use]
    pub const fn descriptor(&self) -> &TensorDescriptor {
        self.payload.descriptor()
    }

    /// The quantization this tensor is stored in.
    #[must_use]
    pub const fn quantization(&self) -> QuantizationType {
        self.payload.descriptor().quantization
    }

    /// One dimension of the tensor, refusing an index the descriptor does not hold and a value a
    /// `usize` cannot name.
    pub fn dimension(&self, index: usize) -> ServingResult<usize> {
        let raw = self
            .payload
            .descriptor()
            .dimensions
            .get(index)
            .copied()
            .ok_or(ServingRefusal::ModelTensorRefused {
                tensor: self.name.clone(),
                reason: format!("has no dimension {index}"),
            })?;
        usize::try_from(raw).map_err(|_| ServingRefusal::ModelTensorRefused {
            tensor: self.name.clone(),
            reason: format!("declares dimension {index} as {raw}, which a usize cannot name"),
        })
    }

    /// The leaves admission took of this tensor, for a record that keeps its bytes as the file has them.
    pub(crate) fn stored_leaves(
        &self,
        source: &tenta_execution_artifact::ResidentMetadataSource,
    ) -> ServingResult<Vec<[u8; 32]>> {
        let document = self.source.document();
        let own = { document.tensors().iter() }.position(|own| own.name == self.name);
        own.filter(|own| {
            document.tensor_digest(*own).as_ref() == Some(source.source_content_hash.digest())
        })
        .and_then(|own| document.tensor_leaves(own))
        .map(<[_]>::to_vec)
        .ok_or_else(|| ServingRefusal::ModelTensorRefused {
            tensor: self.name.clone(),
            reason: format!("tensor {} changed after admission", self.name),
        })
    }

    /// Reads a bounded tensor range into caller-owned storage.
    pub fn read_into(&self, offset: u64, destination: &mut [u8]) -> ServingResult<()> {
        self.payload
            .read_into(offset, destination)
            .map_err(|error| ServingRefusal::ModelTensorRefused {
                tensor: self.name.clone(),
                reason: error.to_string(),
            })
    }

    /// `length` bytes from `offset`, taken in reads no larger than the format crate admits.
    pub fn read(&self, offset: u64, length: usize) -> ServingResult<Vec<u8>> {
        if length == 0 {
            return Ok(Vec::new());
        }
        self.payload
            .validate_extent(offset, length)
            .map_err(|error| ServingRefusal::ModelTensorRefused {
                tensor: self.name.clone(),
                reason: error.to_string(),
            })?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| ServingRefusal::ModelTensorRefused {
                tensor: self.name.clone(),
                reason: format!("could not allocate {length} bytes"),
            })?;
        bytes.resize(length, 0);
        let mut read = 0usize;
        while read < length {
            let chunk = (length - read).min(MAX_PAYLOAD_READ_BYTES);
            let chunk_offset = offset.checked_add(read as u64).ok_or_else(|| {
                ServingRefusal::ModelTensorRefused {
                    tensor: self.name.clone(),
                    reason: "tensor read offset overflowed".to_owned(),
                }
            })?;
            let chunk_end =
                read.checked_add(chunk)
                    .ok_or_else(|| ServingRefusal::ModelTensorRefused {
                        tensor: self.name.clone(),
                        reason: "tensor read length overflowed".to_owned(),
                    })?;
            let destination = bytes.get_mut(read..chunk_end).ok_or_else(|| {
                ServingRefusal::ModelTensorRefused {
                    tensor: self.name.clone(),
                    reason: "tensor read destination was too short".to_owned(),
                }
            })?;
            self.read_into(chunk_offset, destination)?;
            read = chunk_end;
        }
        Ok(bytes)
    }

    /// The tensor read as little-endian `f32`, refusing a length that is not a whole number of them.
    pub fn read_f32(&self, count: usize) -> ServingResult<Vec<f32>> {
        let byte_count =
            count
                .checked_mul(4)
                .ok_or_else(|| ServingRefusal::ModelTensorRefused {
                    tensor: self.name.clone(),
                    reason: "f32 tensor read length overflowed".to_owned(),
                })?;
        let bytes = self.read(0, byte_count)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| ServingRefusal::ModelTensorRefused {
                tensor: self.name.clone(),
                reason: format!("could not allocate {count} f32 values"),
            })?;
        for word in bytes.as_chunks::<4>().0 {
            values.push(f32::from_le_bytes(*word));
        }
        Ok(values)
    }
}

/// Step 5 of chapter 38.1, over a frozen model's own tokenizer.
///
/// This is what the entry's [`crate::ports::PromptEncoder`] port was waiting for. Before
/// `TF-P02-033` the only encoder in the tree was the fixture's byte-class mapping, and the entry
/// drove a step that had no algorithm behind it; the encoder here is the model's own, proved
/// against an external reference in `evidence/TF-P02-033/differential-correctness.md`.
#[derive(Debug)]
pub struct FrozenPromptEncoder<'model> {
    tokenizer: &'model Tokenizer,
    version: &'model ContentHash,
    /// Which framing tokens this encoder adds. Named, never inferred at the call site.
    added: AddedTokens,
}

impl<'model> FrozenPromptEncoder<'model> {
    /// **Step 5 over `tokenizer`**, a model's own ([`AdmittedModel::shared_tokenizer`]), pinned as `version` and
    /// framed as `framing`: what [`AdmittedModel::encoder_with`] answers, for [`AdmittedPromptEncoder`], which holds
    /// the tokenizer itself.
    const fn over(
        tokenizer: &'model Tokenizer,
        version: &'model ContentHash,
        framing: PromptFraming,
    ) -> Self {
        Self {
            tokenizer,
            version,
            added: framing.added_tokens(),
        }
    }

    /// Which framing tokens this encoder adds.
    #[must_use]
    pub const fn framing(&self) -> AddedTokens {
        self.added
    }
}

impl PromptEncoder for FrozenPromptEncoder<'_> {
    /// A prepared prompt into the model's tokens.
    ///
    /// **Control markers are parsed in the prompt's markup and never in its content.** The chat
    /// template, a rerank template and the deployment's own marker probes write markup, and there
    /// `<|im_start|>` is the marker token, as the model's own tooling reads it. A client's text —
    /// every turn's content, an embedding input, a query or a document — is content, and there the
    /// same spelling is eleven characters of text (`Tokenizer::encode_prompt`), so pasted text
    /// cannot open a turn or end the sequence. The `UserDefined` pieces the model's tooling splits
    /// out of every input (`<tool_call>`, `<think>`) are split out of both, as before. What must
    /// also never happen is deciding downstream framing by looking at *delivered text*, and this
    /// crate does not: see [`LeadingSpacePolicy`] and the `marker_looking_text_is_content` test.
    fn encode(&self, prompt: &PromptText) -> ServingResult<Vec<u32>> {
        if prompt.is_empty() {
            return Err(ServingRefusal::RequestFieldMissing { field: "messages" });
        }
        self.tokenizer
            .encode_prompt(prompt, self.added)
            .map_err(ServingRefusal::Tokenizer)
    }

    fn tokenizer_version(&self) -> ContentHash {
        self.version.clone()
    }

    fn token_id_of(&self, spelling: &str) -> Option<u32> {
        self.tokenizer.vocabulary().token_for(spelling.as_bytes())
    }

    /// The tokenizer's own streaming decoder over the tokens, control tokens as the vocabulary spells them and
    /// the leading space kept, each piece held to the rendered text (`crate::entry::tokens_within`).
    fn tokens_ending_within(&self, tokens: &[u32], rendered: &str, bytes: usize) -> Option<usize> {
        let mut stream = self
            .tokenizer
            .stream(tenta_tokenizer::DecodeOptions::verbatim());
        crate::entry::tokens_within(
            tokens.iter().map(|token| {
                let marker = self.tokenizer.decodes_as_marker(*token).ok()?;
                let piece = stream.push(*token).ok()?;
                Some(crate::entry::DecodedToken {
                    piece,
                    whole: stream.pending().is_empty(),
                    marker,
                })
            }),
            rendered,
            bytes,
            // the encoder's own statement of the space it puts before each fragment, never read off the text
            self.tokenizer.prefixes_text_after_markers(),
        )
    }
}

/// **Step 5 over an admitted model's own tokenizer, held apart from the model**, framed as chapter 40 resolved.
///
/// A thin holder rather than a second tokenizer: `encode` delegates to [`FrozenPromptEncoder`], as
/// [`AdmittedModel::encoder_with`] builds it. What this adds is the shared handle on the model's tokenizer
/// ([`AdmittedModel::shared_tokenizer`]): the one the admitted model holds, read by a serving loop's ports and by
/// the gatherers that make a prompt ahead of it ([`crate::gathered_prompt`]), never a copy of its vocabulary.
#[derive(Debug)]
pub struct AdmittedPromptEncoder {
    tokenizer: ServingResult<std::sync::Arc<Tokenizer>>,
    version: ContentHash,
    framing: PromptFraming,
}

impl AdmittedPromptEncoder {
    /// The encoder over `model`'s own tokenizer, framed as `framing`.
    #[must_use]
    pub fn over(model: &AdmittedModel, framing: PromptFraming) -> Self {
        Self {
            tokenizer: model.shared_tokenizer(),
            version: model.tokenizer_version(),
            framing,
        }
    }

    /// The frozen encoder over the shared tokenizer, or the admitted model's refusal of an absent one.
    fn frozen(&self) -> ServingResult<FrozenPromptEncoder<'_>> {
        let tokenizer = self.tokenizer.as_ref().map_err(Clone::clone)?;
        Ok(FrozenPromptEncoder::over(
            tokenizer,
            &self.version,
            self.framing,
        ))
    }
}

impl PromptEncoder for AdmittedPromptEncoder {
    fn encode(&self, prompt: &PromptText) -> ServingResult<Vec<u32>> {
        self.frozen()?.encode(prompt)
    }

    fn tokenizer_version(&self) -> ContentHash {
        self.version.clone()
    }

    fn token_id_of(&self, spelling: &str) -> Option<u32> {
        self.frozen().ok()?.token_id_of(spelling)
    }

    // the frozen encoder's, as `encode` is: without this word a served model's prompt has no stable prefix at all
    fn tokens_ending_within(&self, tokens: &[u32], rendered: &str, bytes: usize) -> Option<usize> {
        self.frozen()
            .ok()?
            .tokens_ending_within(tokens, rendered, bytes)
    }
}

/// What happens to the one leading space a SentencePiece model writes into its first piece.
///
/// **The defect this type exists to stop being silent.** `.campaign/LEDGER.md` records it:
/// "Reader-text rendering drops one leading space versus the verbatim stream the constraint
/// validated (Bielik only, first piece)." The mechanism is exact.
/// `tenta_tokenizer::DecodeOptions::as_reader_text(true)` removes one `b' '` from the first piece
/// that spells any bytes; `DecodeOptions::verbatim()` keeps it. A constraint walks the **verbatim**
/// stream, so a client shown reader text is shown one byte less than the constraint proved
/// something about. On the frozen files this is Bielik only — `evidence/TF-P02-022/` records
/// `verbatim_is_the_document false` / `reader_text_is_the_document true` for both Bielik files and
/// `true` / `true` for Qwen.
///
/// The serving core does not choose silently. It delivers the verbatim stream — the one the
/// constraint was a statement about — and reports the leading space it saw, so a renderer that
/// wants to drop it drops it deliberately and a reader of a trace can see that it happened.
///
/// There is no third option and no default. A stream that has not yet produced a piece has not yet
/// answered the question, which is [`Self::NoPieceYet`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeadingSpacePolicy {
    /// No piece has spelled a byte yet, so the question has no answer.
    NoPieceYet,
    /// The first piece that spelled bytes began with a space. Reader-text rendering would drop it;
    /// the verbatim stream this core delivers keeps it.
    FirstPieceBeganWithSpace,
    /// The first piece that spelled bytes did not begin with a space, so the two renderings agree.
    FirstPieceHadNoSpace,
}

impl LeadingSpacePolicy {
    /// Folds one piece's bytes into the answer. Only the first piece that spells anything decides.
    ///
    /// Exhaustive over the enum with no catch-all arm, so a state added later has to be given an
    /// answer here rather than inheriting "already decided" from a binding pattern.
    #[must_use]
    pub const fn observe(self, bytes: &[u8]) -> Self {
        match self {
            Self::NoPieceYet if bytes.is_empty() => Self::NoPieceYet,
            // The wildcard below is over a byte value, not over an enum: every byte that is not
            // `b' '` answers the same way, and there are two hundred and fifty-five of them.
            Self::NoPieceYet => match bytes.first() {
                Some(b' ') => Self::FirstPieceBeganWithSpace,
                _ => Self::FirstPieceHadNoSpace,
            },
            Self::FirstPieceBeganWithSpace => Self::FirstPieceBeganWithSpace,
            Self::FirstPieceHadNoSpace => Self::FirstPieceHadNoSpace,
        }
    }

    /// Whether reader-text rendering of this stream would show one byte less than the verbatim
    /// stream a constraint validated.
    #[must_use]
    pub const fn reader_text_would_lose_a_byte(self) -> bool {
        matches!(self, Self::FirstPieceBeganWithSpace)
    }

    /// The word this policy is reported under, for a trace and for the wire.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoPieceYet => "no-piece-yet",
            Self::FirstPieceBeganWithSpace => "first-piece-began-with-space",
            Self::FirstPieceHadNoSpace => "first-piece-had-no-space",
        }
    }
}

/// **Every schema domain a pin of this module is taken under, written once.**
///
/// The three constants below are views of this array, so the names admission passes to
/// [`version_of`] and the names `every_pin_domain_crosses_the_abi` puts through the ABI conversion
/// are the same values. The first version of that test carried its own literals for two of the
/// three: lengthening the production tokenizer domain to thirty-six bytes left it green, which is
/// the defect class a card run had already found once.
///
/// **Twenty-seven characters for the configuration domain, because thirty-two is the ABI limit.**
/// `ContentHashRepr` carries a schema name in thirty-two bytes and refuses a longer one
/// (`SchemaNameTooLong`), so a pin named past that cannot cross to a plugin at all — the model
/// snapshot would be unrepresentable and every load would refuse. The name that pin used to carry,
/// `tenta-serving-configuration-version`, was thirty-five, and the refusal it produced is what found
/// it. The other two were already inside the limit.
const PIN_DOMAINS: [&str; 3] = [
    "tenta-serving-tokenizer-version",
    "tenta-serving-model-version",
    "tenta-serving-configuration",
];

/// The schema domain of the tokenizer pin. See [`PIN_DOMAINS`].
const TOKENIZER_VERSION_DOMAIN: &str = PIN_DOMAINS[0];

/// The schema domain of the model pin. See [`PIN_DOMAINS`].
const MODEL_VERSION_DOMAIN: &str = PIN_DOMAINS[1];

/// The schema domain of the configuration pin. See [`PIN_DOMAINS`].
const CONFIGURATION_VERSION_DOMAIN: &str = PIN_DOMAINS[2];

/// A version identifier for one admitted file, in a named domain: the file's whole SHA-256, which the reader computed
/// while it admitted the bytes (ADR-0070: the content identity, never compared with a pin). Two files that differ in one
/// byte pin two versions, and a renamed file pins the same one.
///
/// It returns a result rather than swallowing `SchemaId::new`'s refusal, so a domain name that
/// stopped being canonical is a refusal at admission and not a version pin nobody looked at.
fn version_of(domain: &str, content: [u8; 32]) -> ServingResult<ContentHash> {
    let schema = SchemaId::of_source(domain).map_err(|error| {
        ServingRefusal::Authorization(tenta_security::SecurityRefusal::Core(error))
    })?;
    Ok(ContentHash::new(schema, content))
}

/// **The end tokens' agreement, from what the profile expects and what the file says** (a function of its
/// inputs, so a disagreement is testable without a file): where the family names end tokens, the file's
/// end-of-sequence token `eos` a marker of its vocabulary (`kind` answers a control or user-defined token: whichever
/// marker it is, the file's own, as llama.cpp takes it, but never a word of text, a byte or an unused slot, which
/// would end every answer at its first use), each of `turn_stops` found by the file's spelling of it, and the file's
/// declared end-of-turn and end-of-message ids against the profile's end tokens where it names any.
fn end_tokens_disagreement(
    turn_stops: &[&str],
    eos: u32,
    kind: &dyn Fn(u32) -> Option<tenta_tokenizer::TokenKind>,
    find: &dyn Fn(&str) -> Option<u32>,
    declared: &dyn Fn(&str) -> Option<u32>,
) -> Option<String> {
    use tenta_tokenizer::TokenKind;
    if !turn_stops.is_empty() {
        match kind(eos) {
            Some(TokenKind::Control | TokenKind::UserDefined) => {}
            Some(other) => {
                return Some(format!(
                    "the file's end-of-sequence token {eos} is a {other:?} token, no marker: it would end every \
                     answer where the text uses it"
                ));
            }
            None => {
                return Some(format!(
                    "the file's end-of-sequence token {eos} lies outside its vocabulary"
                ));
            }
        }
    }
    let mut stops = Vec::with_capacity(turn_stops.len());
    for &expected in turn_stops {
        match find(expected) {
            Some(id) => stops.push(id),
            None => {
                return Some(format!(
                    "the file's vocabulary has no `{expected}`, a turn stop of its family"
                ));
            }
        }
    }
    if !turn_stops.is_empty() {
        for key in ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
            if let Some(id) = declared(key)
                && id != eos
                && !stops.contains(&id)
            {
                return Some(format!(
                    "the file declares `{key}` {id}, which is none of its family's end tokens"
                ));
            }
        }
    }
    None
}

/// **The tokens that end a run beside the file's end-of-sequence token `eos`** (a function of its inputs, so the rule
/// is testable without a file): the declared end-of-turn and end-of-message ids (`declared`) inside the vocabulary,
/// then each of `turn_stops` the vocabulary numbers (`find`), in that order, `eos` and repeats left out. A Gemma 4
/// file that declares `<turn|>` its end-of-sequence token so ends a run on `<eos>` too, and one that declares `<eos>`
/// on `<turn|>` (ADR-0070 amendment of 2026-12-17).
fn stop_tokens_beside(
    eos: u32,
    declared: &dyn Fn(&str) -> Option<u32>,
    in_vocabulary: &dyn Fn(u32) -> bool,
    turn_stops: &[&str],
    find: &dyn Fn(&str) -> Option<u32>,
) -> Vec<u32> {
    let mut tokens = Vec::new();
    let declared_ids = ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"]
        .into_iter()
        .filter_map(declared)
        .filter(|id| in_vocabulary(*id));
    for id in declared_ids.chain(turn_stops.iter().filter_map(|spelling| find(spelling))) {
        if id != eos && !tokens.contains(&id) {
            tokens.push(id);
        }
    }
    tokens
}

/// **Whether an owning layer of `shape` reads its keys and values through a window** (a sliding layer): the rule of
/// [`AdmittedModel::has_windowed_layers`].
fn shape_has_windowed_layers(shape: &tenta_core_types::ModelShape) -> bool {
    (0..shape.layers).any(|layer| {
        shape
            .layer_kv(layer)
            .is_some_and(|kv| kv.owns(layer) && kv.widths.window.is_some())
    })
}

#[cfg(all(test, feature = "fixture"))]
pub(crate) mod tests {
    use super::*;
    use tenta_core_types::{ReleasePin, releases};
    use tenta_device::plugin::repr::ContentHashRepr;

    use std::fs::{OpenOptions, remove_file};
    use std::io::Write;
    use tenta_model_formats::{GgufDocument, ValueType, test_support};

    fn push_string(bytes: &mut Vec<u8>, value: &[u8]) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value);
    }

    fn push_key(bytes: &mut Vec<u8>, key: &[u8], value_type: ValueType) {
        push_string(bytes, key);
        bytes.extend_from_slice(&(value_type as u32).to_le_bytes());
    }

    fn push_array_header(bytes: &mut Vec<u8>, element_type: ValueType, count: u64) {
        bytes.extend_from_slice(&(element_type as u32).to_le_bytes());
        bytes.extend_from_slice(&count.to_le_bytes());
    }

    fn tiny_model_bytes() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&11u64.to_le_bytes());

        push_key(&mut bytes, b"tokenizer.ggml.model", ValueType::String);
        push_string(&mut bytes, b"llama");
        push_key(&mut bytes, b"tokenizer.ggml.pre", ValueType::String);
        push_string(&mut bytes, b"default");
        push_key(&mut bytes, b"tokenizer.ggml.tokens", ValueType::Array);
        push_array_header(&mut bytes, ValueType::String, 1);
        push_string(&mut bytes, b"a");
        push_key(&mut bytes, b"tokenizer.ggml.token_type", ValueType::Array);
        push_array_header(&mut bytes, ValueType::Int32, 1);
        bytes.extend_from_slice(&1i32.to_le_bytes());
        push_key(&mut bytes, b"tokenizer.ggml.scores", ValueType::Array);
        push_array_header(&mut bytes, ValueType::Float32, 1);
        bytes.extend_from_slice(&0.0f32.to_le_bytes());
        push_key(
            &mut bytes,
            b"tokenizer.ggml.bos_token_id",
            ValueType::Uint32,
        );
        bytes.extend_from_slice(&0u32.to_le_bytes());
        push_key(
            &mut bytes,
            b"tokenizer.ggml.eos_token_id",
            ValueType::Uint32,
        );
        bytes.extend_from_slice(&0u32.to_le_bytes());
        push_key(&mut bytes, b"tokenizer.ggml.add_bos_token", ValueType::Bool);
        bytes.push(0);
        push_key(&mut bytes, b"tokenizer.ggml.add_eos_token", ValueType::Bool);
        bytes.push(0);
        push_key(
            &mut bytes,
            b"tokenizer.ggml.add_space_prefix",
            ValueType::Bool,
        );
        bytes.push(0);
        push_key(&mut bytes, b"tokenizer.chat_template", ValueType::String);
        push_string(&mut bytes, b"{{bos_token}}");

        push_string(&mut bytes, b"weight");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        let data_offset = bytes.len().next_multiple_of(32);
        bytes.resize(data_offset, 0);
        bytes.extend_from_slice(&[1, 2, 3, 4]);
        bytes
    }

    fn q8_model_bytes() -> Vec<u8> {
        let mut bytes = tiny_model_bytes();
        let mut old_tensor_info = Vec::new();
        push_string(&mut old_tensor_info, b"weight");
        old_tensor_info.extend_from_slice(&1u32.to_le_bytes());
        old_tensor_info.extend_from_slice(&1u64.to_le_bytes());
        old_tensor_info.extend_from_slice(&0u32.to_le_bytes());
        old_tensor_info.extend_from_slice(&0u64.to_le_bytes());
        let tensor_info_start = bytes
            .windows(old_tensor_info.len())
            .position(|window| window == old_tensor_info)
            .expect("tiny tensor info");
        bytes.truncate(tensor_info_start);
        push_string(&mut bytes, b"weight");
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&512u64.to_le_bytes());
        bytes.extend_from_slice(&33u64.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        let data_offset = bytes.len().next_multiple_of(32);
        bytes.resize(data_offset, 0);
        for row in 0..33 {
            for step in 0..2 {
                for block in 0..8 {
                    let source_start = ((row * 2 + step) * 8 + block) * 34;
                    let scale =
                        0x1200_u16 + (row as u16) * 0x40 + (step as u16) * 0x10 + block as u16;
                    bytes.extend_from_slice(&scale.to_le_bytes());
                    for byte in 0..32 {
                        bytes.push((row * 53 + step * 37 + block * 11 + byte) as u8);
                    }
                    debug_assert_eq!(bytes.len(), data_offset + source_start + 34);
                }
            }
        }
        bytes
    }

    fn temporary_path(label: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "tentaforge-serving-model-{label}-{}",
            std::process::id()
        ))
    }

    fn admitted_fixture(
        label: &str,
        bytes: Vec<u8>,
        family: tenta_core_types::ModelFamily,
    ) -> (std::path::PathBuf, AdmittedModel) {
        let path = temporary_path(label);
        let mut output = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("temporary model file");
        output.write_all(&bytes).expect("temporary model bytes");
        drop(output);

        let mut read = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
            tenta_model_formats::GgufReadInput::Path {
                path: path.to_path_buf(),
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).expect("fixture model document");
        let tenta_model_formats::GgufReadOutcome::Ready(read) = read.into_ready() else {
            panic!("the fixture retains its whole actual path read");
        };
        let expected_digest = read.document().digest();
        let tenta_model_formats::FrozenOutcome::Ready(frozen) = test_support::frozen(read, family)
        else {
            panic!("the fieldwise fixture retains its actual completed source");
        };
        let mut original = TokenizerConstruction::prepare(
            frozen,
            TokenizerConstructionPurpose::Tokenizer {
                vocabulary_limits: VocabularyLimits::default(),
            },
        );
        assert!(tenta_tokenizer::test_support::assemble_original_document(
            &mut original,
            expected_digest,
        ));
        let eos_token = original
            .tokenizer()
            .expect("assembled fixture tokenizer")
            .end_of_sequence();
        let model = AdmittedModel {
            tokenized_source: AdmittedModelSource::FieldwiseFixture(original),
            eos_token,
            tokenizer_version: version_of(TOKENIZER_VERSION_DOMAIN, expected_digest)
                .expect("tokenizer version"),
            model_version: version_of(MODEL_VERSION_DOMAIN, expected_digest)
                .expect("model version"),
        };
        assert_eq!(model.source().digest(), expected_digest);
        assert_eq!(
            model.end_of_sequence(),
            model
                .tokenizer()
                .expect("fixture tokenizer")
                .end_of_sequence()
        );
        (path, model)
    }

    #[test]
    fn fieldwise_tokenizer_fixture_retains_real_source_without_ready_admission() {
        let (path, model) = admitted_fixture(
            "fieldwise-not-admitted",
            tiny_model_bytes(),
            tenta_core_types::ModelFamily::LlamaDense,
        );
        let digest = model.source().digest();
        let tokenizer = model.tokenizer().expect("the actual fixture tokenizer");
        assert_eq!(tokenizer.contract().source_model_digest, digest);
        let tokens = tokenizer.token_count();
        let AdmittedModelSource::FieldwiseFixture(original) = model.tokenized_source else {
            panic!("fieldwise construction cannot be source admitted");
        };
        let TokenizerConstructionOutcome::Interrupted(original) = original.into_ready() else {
            panic!("fieldwise assembly cannot yield either ready branch");
        };
        assert_eq!(original.source().digest(), digest);
        assert_eq!(
            original
                .tokenizer()
                .expect("retained actual assembly")
                .token_count(),
            tokens
        );
        std::fs::remove_file(path).expect("remove the fixture path");
    }

    #[cfg(unix)]
    pub(crate) fn tiny_gemma_model(label: &str) -> (std::path::PathBuf, AdmittedModel) {
        use tenta_model_formats::WrittenValue::{
            Bool, Float32, Int32Array, String as Text, StringArray, Uint32,
        };
        let mut tokens: Vec<String> = ["<pad>", "<eos>", "<bos>", "<unk>"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let mut kinds = vec![3; 4];
        for byte in 0..=255 {
            tokens.push(format!("<0x{byte:02X}>"));
            kinds.push(6);
        }
        tokens.extend(["a", "▁", "▁a"].into_iter().map(str::to_owned));
        kinds.extend([1, 1, 1]);
        let metadata = vec![
            ("gemma-embedding2.rope.freq_base".into(), Float32(1e6)),
            (
                "gemma-embedding2.attention.layer_norm_rms_epsilon".into(),
                Float32(1e-6),
            ),
            ("tokenizer.ggml.model".into(), Text("gemma4".into())),
            ("tokenizer.ggml.tokens".into(), StringArray(tokens)),
            ("tokenizer.ggml.token_type".into(), Int32Array(kinds)),
            (
                "tokenizer.ggml.merges".into(),
                StringArray(vec!["▁ a".into()]),
            ),
            ("tokenizer.ggml.bos_token_id".into(), Uint32(2)),
            ("tokenizer.ggml.eos_token_id".into(), Uint32(1)),
            ("tokenizer.ggml.unknown_token_id".into(), Uint32(3)),
            ("tokenizer.ggml.padding_token_id".into(), Uint32(0)),
            ("tokenizer.ggml.add_bos_token".into(), Bool(true)),
            ("tokenizer.ggml.add_eos_token".into(), Bool(true)),
            ("tokenizer.ggml.add_space_prefix".into(), Bool(false)),
            (
                "tokenizer.chat_template".into(),
                Text("{{bos_token}}".into()),
            ),
        ];
        let mut bytes = Vec::new();
        tenta_model_formats::write_gguf(&mut bytes, &metadata, &[], |_, _| Ok(())).unwrap();
        admitted_fixture(label, bytes, tenta_core_types::ModelFamily::GemmaEmbedding2)
    }

    /// **A tiny Gemma 4 text vocabulary declaring `eos` its end-of-sequence token**: Google's markers (`<pad>`, `<eos>`,
    /// `<bos>`, `<unk>`, `<mask>`, `<|turn>` and `<turn|>` (6) control, `<|tool_response>` (7) user-defined), the 256
    /// bytes, then `a`, `▁` and `▁a` (264 to 266) as text.
    #[cfg(unix)]
    pub(crate) fn tiny_gemma4_model(label: &str, eos: u32) -> (std::path::PathBuf, AdmittedModel) {
        use tenta_model_formats::WrittenValue::{
            Bool, Int32Array, String as Text, StringArray, Uint32,
        };
        let mut tokens: Vec<String> = [
            "<pad>",
            "<eos>",
            "<bos>",
            "<unk>",
            "<mask>",
            "<|turn>",
            "<turn|>",
            "<|tool_response>",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let mut kinds = vec![3, 3, 3, 3, 3, 3, 3, 4];
        for byte in 0..=255 {
            tokens.push(format!("<0x{byte:02X}>"));
            kinds.push(6);
        }
        tokens.extend(["a", "▁", "▁a"].into_iter().map(str::to_owned));
        kinds.extend([1, 1, 1]);
        let metadata = vec![
            ("tokenizer.ggml.model".into(), Text("gemma4".into())),
            ("tokenizer.ggml.tokens".into(), StringArray(tokens)),
            ("tokenizer.ggml.token_type".into(), Int32Array(kinds)),
            (
                "tokenizer.ggml.merges".into(),
                StringArray(vec!["▁ a".into()]),
            ),
            ("tokenizer.ggml.bos_token_id".into(), Uint32(2)),
            ("tokenizer.ggml.eos_token_id".into(), Uint32(eos)),
            ("tokenizer.ggml.unknown_token_id".into(), Uint32(3)),
            ("tokenizer.ggml.padding_token_id".into(), Uint32(0)),
            ("tokenizer.ggml.add_bos_token".into(), Bool(true)),
            ("tokenizer.ggml.add_space_prefix".into(), Bool(false)),
            (
                "tokenizer.chat_template".into(),
                Text("{{bos_token}}".into()),
            ),
        ];
        let mut bytes = Vec::new();
        tenta_model_formats::write_gguf(&mut bytes, &metadata, &[], |_, _| Ok(())).unwrap();
        admitted_fixture(label, bytes, tenta_core_types::ModelFamily::Gemma4Text)
    }

    /// **A GGUF file's own header never declares a release's cache** (the release door's key, ADR-0050 amendment of
    /// 2026-12-15): a file that writes `tentaforge.release.kv_cache = fp8_e4m3` itself is read as declaring none. The door's
    /// header is held by the NVFP4 release's model-file test. **Mutation.** Read the key from any header: this fails.
    #[test]
    fn a_gguf_files_own_header_declares_no_release_cache() {
        use tenta_model_formats::{
            GgufHeader, GgufLimits, GgufMetadata, GgufReadConstruction, GgufReadInput,
        };
        let metadata = vec![(
            tenta_model_formats::RELEASE_KV_CACHE_KEY.to_owned(),
            tenta_model_formats::WrittenValue::String(
                tenta_model_formats::RELEASE_KV_CACHE_FP8.to_owned(),
            ),
        )];
        let mut bytes = Vec::new();
        tenta_model_formats::write_gguf(&mut bytes, &metadata, &[], |_, _| Ok(())).unwrap();
        let mut source = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: &bytes[..],
                file_len: bytes.len() as u64,
            },
            GgufLimits::default(),
        );
        let header = GgufHeader::read(&mut source).expect("the header");
        assert!(
            header
                .metadata(tenta_model_formats::RELEASE_KV_CACHE_KEY)
                .is_some()
        );
        assert!(!header.is_release());
        assert!(!release_declares_its_cache(&header));
    }

    pub(crate) fn tiny_model(label: &str) -> (std::path::PathBuf, AdmittedModel) {
        admitted_fixture(
            label,
            tiny_model_bytes(),
            tenta_core_types::ModelFamily::LlamaDense,
        )
    }

    pub(crate) fn q8_model(label: &str) -> (std::path::PathBuf, AdmittedModel) {
        admitted_fixture(
            label,
            q8_model_bytes(),
            tenta_core_types::ModelFamily::LlamaDense,
        )
    }

    /// **A model whose shape cannot be read is a model whose seats do not rewind.**
    ///
    /// `seats_rewind` is what every executor answers `ModelStepExecutor::seats_rewind` from, and
    /// `true` is the answer that reuses a truncated seat and restores parked bytes. A file that
    /// declares no readable shape — the tiny fixture declares none of the widths — is answered
    /// `false`, the answer that cannot produce a wrong row.
    ///
    /// **Mutation.** Answer `true` for a shape that cannot be read, or force `seats_rewind` to
    /// `true`: this fails.
    /// **Only Gemma 4's shapes name a window** (ABI 73: the models whose handles attach at their own end on a device
    /// declaring `prefix-at-own-end`): every registered Gemma 4 text shape answers `true`, Bielik's, Qwen's and every
    /// other registered shape `false`, and a model whose shape cannot be read `false`.
    ///
    /// **Mutation.** Answer from every layer instead of the owning ones, or `window.is_none()`: a row flips.
    #[test]
    fn only_gemma4_shapes_name_a_window() {
        let shapes = tenta_execution_artifact::registered_shapes().expect("the registered shapes");
        assert!(shapes.iter().any(|(name, _)| name.starts_with("bielik")));
        let mut gemma = 0;
        for (name, shape) in &shapes {
            let windowed = shape_has_windowed_layers(shape);
            assert_eq!(windowed, name.starts_with("gemma4"), "{name}");
            gemma += usize::from(windowed);
        }
        assert!(gemma >= 2, "the Gemma 4 shapes are registered");
        let (path, model) = tiny_model("windowed");
        assert!(!model.has_windowed_layers());
        drop(model);
        remove_file(path).expect("remove temporary model file");
    }

    #[test]
    fn a_model_whose_shape_cannot_be_read_does_not_rewind() {
        let (path, model) = tiny_model("rewind");
        assert!(
            model.declared_shape().is_err(),
            "the tiny fixture declares a shape, so this test says nothing"
        );
        assert!(
            !model.seats_rewind(),
            "a model whose shape cannot be read was said to rewind"
        );
        drop(model);
        remove_file(path).expect("remove temporary model file");
    }

    #[test]
    fn source_projection_keeps_gguf_identity_domain_and_length() {
        let (path, model) = tiny_model("identity");
        let identity = model
            .source_artifact_hash()
            .expect("source identity projection");
        assert_eq!(
            identity.domain(),
            &SchemaId::of_source("gguf-artifact").expect("a source's domain")
        );
        let bytes = tiny_model_bytes();
        let mut source = tenta_model_formats::GgufReadConstruction::holding(
            tenta_model_formats::GgufReadInput::Reader {
                reader: &bytes[..],
                file_len: bytes.len() as u64,
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut source, None).expect("tiny model document");
        let tenta_model_formats::GgufReadOutcome::Ready(source) = source.into_ready() else {
            panic!("the tiny source must retain its completed document");
        };
        let expected = source.document().digest();
        assert_eq!(identity.digest(), &expected);
        assert_eq!(
            model.source_artifact_length(),
            tiny_model_bytes().len() as u64
        );
        drop(model);
        remove_file(path).expect("remove temporary model file");
    }

    #[test]
    fn bounded_source_reads_project_refusals_and_preserve_destination() {
        let (path, model) = tiny_model("source-read");
        let offset = model.source_artifact_length() - 4;
        let mut bytes = [0xaa; 4];
        model.read_into(offset, &mut bytes).expect("source payload");
        assert_eq!(bytes, [1, 2, 3, 4]);

        let mut unchanged = [0xaa; 1];
        assert!(matches!(
            model.read_into(model.source_artifact_length(), &mut unchanged),
            Err(ServingRefusal::ModelAdmissionRefused { .. })
        ));
        assert_eq!(unchanged, [0xaa; 1]);
        drop(model);
        remove_file(path).expect("remove temporary model file");
    }

    #[test]
    fn allocating_tensor_reads_preserve_empty_results_and_refuse_invalid_extents() {
        let (path, model) = tiny_model("tensor-read");
        let tensor = model.tensor("weight").expect("tiny tensor");
        assert!(
            tensor
                .read(u64::MAX, 0)
                .expect("empty tensor read")
                .is_empty()
        );
        assert!(tensor.read_f32(0).expect("empty f32 read").is_empty());
        let error = tensor
            .read(0, usize::MAX)
            .expect_err("an invalid extent is refused before allocation");
        match error {
            ServingRefusal::ModelTensorRefused { reason, .. } => {
                assert_eq!(reason, "TensorRangeOutOfBounds")
            }
            other => panic!("expected a tensor refusal, got {other:?}"),
        }
        let mut unchanged = [0xaa; 2];
        assert!(matches!(
            tensor.read_into(3, &mut unchanged),
            Err(ServingRefusal::ModelTensorRefused { .. })
        ));
        assert_eq!(unchanged, [0xaa; 2]);
        drop(model);
        remove_file(path).expect("remove temporary model file");
    }

    #[test]
    fn snapshot_refuses_a_fixture_shape_instead_of_inventing_identity() {
        let (path, model) = tiny_model("snapshot-shape");
        let error = model.snapshot().expect_err("incomplete fixture shape");
        assert!(matches!(
            error,
            ServingRefusal::ModelAdmissionRefused {
                subject: "the model shape",
                ..
            }
        ));
        drop(model);
        remove_file(path).expect("remove temporary model file");
    }

    #[test]
    fn canonical_shape_identity_includes_float_bits_and_recurrence_tag() {
        let mut shape = tenta_core_types::ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 40,
            hidden: 4096,
            feed_forward: 11264,
            query_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            kv_elements: 1024,
            rotary_dim: 128,
            rope_base: 1_000_000.0,
            epsilon: 1.0e-5,
            context: 32768,
            vocabulary: 32128,
            recurrence: None,
        };
        let original = hash_shape(&shape).expect("shape hash");
        shape.epsilon = f32::from_bits(shape.epsilon.to_bits() ^ 1);
        assert_ne!(original, hash_shape(&shape).expect("changed float hash"));
        shape.epsilon = 1.0e-5;
        shape.recurrence = Some(tenta_core_types::RecurrenceShape {
            gdp: None,
            state: 128,
            key_heads: 16,
            value_heads: 48,
            conv_kernel: 4,
            full_attention_interval: 4,
        });
        assert_ne!(
            original,
            hash_shape(&shape).expect("changed recurrence hash")
        );
    }

    #[test]
    fn nano_shape_and_attachment_transcripts_match_independent_v2_goldens() {
        let pin = |name: &str, n| ContentHash::new(SchemaId::of_source(name).unwrap(), [n; 32]);
        let shape = tenta_core_types::ModelShape::nemochonk_nano();
        validate_snapshot_shape(&shape).unwrap();
        let profile = resident_profile(ResidentProfileKind::NemoChonkNano).unwrap();
        let source = pin("gguf-set", 1);
        let pins = PinnedVersions::pin(
            pin("tenta-serving-model-version", 1),
            pin("processor-pin", 2),
            pin("configuration-pin", 3),
            shape.context,
        );
        let identity = hash_shape(&shape).unwrap();
        assert_eq!(identity.domain().version(), 2);
        assert_eq!(
            identity.digest(),
            &[
                104, 15, 107, 18, 134, 253, 144, 124, 172, 145, 3, 41, 121, 247, 221, 83, 94, 100,
                228, 56, 77, 105, 213, 110, 95, 95, 133, 233, 189, 233, 53, 112
            ]
        );
        let snapshot = |attachments| {
            hash_snapshot_with_attachments(
                &source,
                123456,
                &profile,
                &shape,
                &identity,
                &pins,
                attachments,
            )
            .unwrap()
        };
        let alone = snapshot([None; 3]);
        assert_eq!(alone.domain().version(), 2);
        assert_eq!(
            alone.digest(),
            &[
                73, 243, 184, 34, 119, 255, 230, 209, 195, 183, 189, 54, 2, 66, 22, 20, 179, 245,
                59, 140, 212, 52, 25, 42, 145, 30, 44, 97, 53, 201, 216, 224
            ]
        );
        let image = pin("gguf-artifact", 4);
        let config = pin("draft-config", 5);
        let weights = pin("draft-weights", 6);
        let sides = [
            Some((&image, &image)),
            Some((&image, &image)),
            Some((&config, &weights)),
        ];
        let all = snapshot(sides);
        assert_eq!(
            all.digest(),
            &[
                22, 164, 116, 103, 198, 248, 202, 237, 26, 140, 100, 114, 151, 239, 86, 220, 160,
                250, 25, 152, 52, 168, 210, 43, 188, 44, 177, 119, 129, 248, 177, 171
            ]
        );
        for index in 0..3 {
            let mut fewer = sides;
            fewer[index] = None;
            assert_ne!(snapshot(fewer), all);
            let mut changed = sides;
            changed[index] = Some((&weights, &config));
            assert_ne!(snapshot(changed), all);
        }
        let mut bad = shape;
        bad.moe.as_mut().unwrap().expert_width += 1;
        assert_ne!(hash_shape(&bad).unwrap(), identity);
        assert!(validate_snapshot_shape(&bad).is_err());
        bad = shape;
        bad.rope_base = -0.0;
        assert!(validate_snapshot_shape(&bad).is_err());
    }

    #[test]
    fn canonical_snapshot_identity_uses_the_v1_prefix_and_transcript() {
        let schema = SchemaId::new("model-snapshot", 1).expect("snapshot schema");
        assert_eq!(schema.canonical_prefix(), b"tentaforge/model-snapshot/1\0");
        let hash_with_byte = |domain: &str, byte| {
            ContentHash::new(SchemaId::new(domain, 1).expect("hash schema"), [byte; 32])
        };
        let shape = tenta_core_types::ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 1,
            hidden: 2,
            feed_forward: 3,
            query_heads: 4,
            kv_heads: 5,
            head_dim: 6,
            kv_elements: 7,
            rotary_dim: 8,
            rope_base: 1.5,
            epsilon: 0.5,
            context: 9,
            vocabulary: 10,
            recurrence: None,
        };
        let profile = ProfileDescriptor {
            name: "fixture".to_owned(),
            version: 1,
            body_hash: hash_with_byte("profile-body", 2),
            schema_ref: hash_with_byte("profile-schema", 3),
        };
        let pins = PinnedVersions::pin(
            hash_with_byte("model-pin", 4),
            hash_with_byte("processor-pin", 5),
            hash_with_byte("configuration-pin", 6),
            9,
        );
        let hash = hash_snapshot(
            &ContentHash::new(
                SchemaId::of_source("gguf-artifact").expect("artifact schema"),
                [1; 32],
            ),
            11,
            &profile,
            &shape,
            &hash_shape(&shape).expect("shape hash"),
            &pins,
        )
        .expect("snapshot transcript hash");
        assert_eq!(hash.domain().name(), "model-snapshot");
        assert_eq!(
            hash.digest(),
            &[
                0x76, 0x31, 0x28, 0x70, 0x7e, 0x5b, 0xc2, 0x7e, 0x22, 0x0c, 0x1b, 0xe9, 0x20, 0xe9,
                0x2a, 0xc7, 0x84, 0x9f, 0xce, 0xc6, 0x1c, 0x68, 0x7a, 0x79, 0xed, 0x3a, 0x69, 0x57,
                0x90, 0xb8, 0x9a, 0x1f
            ]
        );
    }

    #[test]
    fn recurrent_shape_and_snapshot_match_independent_goldens() {
        let shape = tenta_core_types::ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 1,
            hidden: 2,
            feed_forward: 3,
            query_heads: 4,
            kv_heads: 5,
            head_dim: 6,
            kv_elements: 7,
            rotary_dim: 8,
            rope_base: 1.5,
            epsilon: 0.5,
            context: 9,
            vocabulary: 10,
            recurrence: Some(tenta_core_types::RecurrenceShape {
                gdp: None,
                state: 11,
                key_heads: 12,
                value_heads: 13,
                conv_kernel: 14,
                full_attention_interval: 15,
            }),
        };
        let shape_hash = hash_shape(&shape).expect("recurrent shape hash");
        assert_eq!(
            shape_hash.digest(),
            &[
                0xbe, 0x74, 0x3e, 0x0b, 0x1d, 0x93, 0xdc, 0xd5, 0xe3, 0x84, 0x2b, 0x7e, 0x8b, 0x13,
                0x33, 0x44, 0x62, 0x39, 0xdb, 0x26, 0x4e, 0x0e, 0x78, 0x4f, 0x48, 0x8e, 0x0b, 0x66,
                0xb2, 0x93, 0xa1, 0x4d,
            ]
        );
        let profile = ProfileDescriptor {
            name: "fixture".to_owned(),
            version: 1,
            body_hash: ContentHash::new(
                SchemaId::new("profile-body", 1).expect("profile body schema"),
                [2; 32],
            ),
            schema_ref: ContentHash::new(
                SchemaId::new("profile-schema", 1).expect("profile schema"),
                [3; 32],
            ),
        };
        let pins = PinnedVersions::pin(
            ContentHash::new(
                SchemaId::new("model-pin", 1).expect("model pin schema"),
                [4; 32],
            ),
            ContentHash::new(
                SchemaId::new("processor-pin", 1).expect("processor pin schema"),
                [5; 32],
            ),
            ContentHash::new(
                SchemaId::new("configuration-pin", 1).expect("configuration pin schema"),
                [6; 32],
            ),
            9,
        );
        let snapshot_hash = hash_snapshot(
            &ContentHash::new(
                SchemaId::of_source("gguf-artifact").expect("artifact schema"),
                [1; 32],
            ),
            11,
            &profile,
            &shape,
            &shape_hash,
            &pins,
        )
        .expect("recurrent snapshot hash");
        assert_eq!(
            snapshot_hash.digest(),
            &[
                0x96, 0x9f, 0x40, 0x1d, 0xe3, 0xd5, 0x9b, 0xe1, 0x2c, 0xd1, 0xe0, 0x27, 0x69, 0x25,
                0x24, 0xcb, 0x72, 0xcb, 0xc5, 0xbe, 0x00, 0x76, 0x3b, 0xcd, 0x28, 0x36, 0x34, 0xba,
                0x01, 0x1e, 0x1e, 0x31
            ]
        );

        for (label, field) in [
            ("state", 0_u8),
            ("key heads", 1),
            ("value heads", 2),
            ("convolution kernel", 3),
            ("full attention interval", 4),
        ] {
            let mut changed = shape;
            let recurrence = changed.recurrence.as_mut().expect("recurrent shape field");
            match field {
                0 => recurrence.state += 1,
                1 => recurrence.key_heads += 1,
                2 => recurrence.value_heads += 1,
                3 => recurrence.conv_kernel += 1,
                4 => recurrence.full_attention_interval += 1,
                _ => unreachable!("recurrence field index"),
            }
            assert_ne!(
                hash_shape(&changed).expect("mutated recurrent shape hash"),
                shape_hash,
                "changing {label} must change the shape identity"
            );
        }
    }

    /// **Every hash a model snapshot carries has to fit the ABI's schema-name field.**
    ///
    /// `ContentHashRepr` holds thirty-two bytes of schema name and refuses a longer one, so a pin
    /// named past that makes the snapshot unrepresentable and every model load refuses — which is
    /// exactly what `tenta-serving-configuration-version` did at thirty-five characters. The domains
    /// are read from [`PIN_DOMAINS`] — the same constants admission passes to [`version_of`] — and
    /// each is put through the conversion, so the next one that grows is caught by a test rather
    /// than by a load on the card.
    ///
    /// Mutation caught: any of the three domains lengthened past thirty-two.
    #[test]
    fn every_pin_domain_crosses_the_abi() {
        for domain in PIN_DOMAINS {
            assert!(
                domain.len() <= ContentHashRepr::SCHEMA_NAME_CAPACITY,
                "{domain} is {} bytes and the ABI carries {}",
                domain.len(),
                ContentHashRepr::SCHEMA_NAME_CAPACITY
            );
            let hash = version_of(domain, [0xa5; 32]).expect("a pin");
            ContentHashRepr::of(&hash).expect("the pin crosses the ABI");
        }
    }

    /// **Every admitted file's prompts tokenize to the same ids, before and after BOS became
    /// optional** (TF-P02-077, the PM's decision on review M-4). For each frozen file present in
    /// the bench directory (`TENTA_BENCH_MODELS` or `<test models>/bench`), three texts — Polish
    /// and English prose, and a ChatML turn with its markers — are encoded with no framing, and with
    /// the model's own framing where it declares one (an undeclared flag resolved to "add nothing"),
    /// and every id list is hashed. The digests were taken on the code before the change and pinned
    /// here; the BOS id each contract reads is pinned beside them.
    ///
    /// **What it cannot see** (the second review's LOW 5): none of these eight files asks for a BOS
    /// — the Bielik files declare `add_bos_token = false` and the others declare none or false — so
    /// no id list here begins with one, and a BOS dropped from a file that asks for it is not
    /// visible. That case is the tokenizer's fixture test
    /// `a_file_that_asks_for_its_bos_gets_exactly_one_where_framing_asks`.
    ///
    /// **Mutation.** Read an absent BOS as the end token again (the alias), change any id of the
    /// prompts' tokenization, or prepend a BOS where a file does not ask for one: a pin moves.
    #[test]
    #[ignore = "reads every frozen model file in the bench directory, up to 16 GB each"]
    fn every_admitted_file_tokenizes_its_prompts_as_before() {
        use sha2::{Digest, Sha256};
        use tenta_tokenizer::{AddedTokens, EncodeOptions, SpecialTokenParsing};
        const TEXTS: [&str; 3] = [
            "Wisła jest najdłuższą rzeką Polski: zażółć gęślą jaźń, 1047 km.",
            "The quick brown fox jumps over the lazy dog; 2 + 2 = 4.",
            "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
        ];
        let directory = std::env::var_os("TENTA_BENCH_MODELS").map_or_else(
            || std::path::PathBuf::from(tenta_test_models::path("bench")),
            Into::into,
        );
        // The digests taken on `4757d8a2`, before BOS became optional; the BOS each contract now
        // reads (`None` for the Qwen3.5 files, which declare none — the alias wrote 248046).
        const BIELIK: &str = "76e01f0036e36505ddde03aa29e5171d4236685aec48bc2ebbe66de19b790c22";
        const QWEN35_FAMILY: &str =
            "47defe5810478fe97423a468913fab14cd4fb7251e7740da7aa68efedfce436e";
        const QWEN3: &str = "e31d34923df176c1abe4c4442b1d70e316835f2c5f197a409cf486bab350d15c";
        let mut lines = Vec::new();
        let mut checked = 0;
        for (name, expected, bos) in [
            ("bielik-7b-Q4_K_M.gguf", BIELIK, Some(1)),
            ("bielik-11b-Q4_K_M.gguf", BIELIK, Some(1)),
            ("qwen38-27b-Q4_K_M.gguf", QWEN35_FAMILY, Some(248_044)),
            ("qwen36-27b-NVFP4.gguf", QWEN35_FAMILY, Some(248_044)),
            ("jina-v5-small-retrieval-Q5_K_M.gguf", QWEN3, Some(151_643)),
            ("Qwen3-Reranker-0.6B-q5_k_m.gguf", QWEN3, Some(151_643)),
            ("Qwen3.5-0.8B-Q4_K_M.gguf", QWEN35_FAMILY, None),
            ("Qwen3.5-4B-Q4_K_M.gguf", QWEN35_FAMILY, None),
        ] {
            let path = directory.join(name);
            if !path.is_file() {
                lines.push(format!("{name} absent"));
                continue;
            }
            let mut original = ModelAdmissionBody::prepare();
            assert!(
                AdmittedModel::admit(&mut original, &path),
                "{name}: {:?}",
                original.refusal().map(|cause| cause.to_string())
            );
            let model = original.model().expect("admitted");
            let tokenizer = model.tokenizer().expect("a tokenizer");
            let mut digest = Sha256::new();
            for text in TEXTS {
                for added in [
                    AddedTokens::None,
                    AddedTokens::ResolvingUndeclared {
                        beginning: false,
                        end: false,
                    },
                ] {
                    let ids = tokenizer
                        .encode(
                            text.as_bytes(),
                            EncodeOptions {
                                special_tokens: SpecialTokenParsing::AsMarkers,
                                added,
                            },
                        )
                        .expect("encoded");
                    digest.update((ids.len() as u32).to_le_bytes());
                    for id in ids {
                        digest.update(id.to_le_bytes());
                    }
                }
            }
            let hex: String = digest
                .finalize()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            lines.push(format!(
                "{name} bos={:?} eos={} ids_sha256={hex}",
                tokenizer.contract().special_tokens.bos,
                tokenizer.contract().special_tokens.eos
            ));
            assert_eq!(hex, expected, "{name}: the prompts' ids moved");
            assert_eq!(tokenizer.contract().special_tokens.bos, bos, "{name}: BOS");
            checked += 1;
        }
        println!("{}", lines.join("\n"));
        assert!(checked > 0, "no frozen file was found to check");
    }

    fn directory(entries: &[(&str, QuantizationType)]) -> Vec<TensorDescriptor> {
        entries
            .iter()
            .map(|(name, quantization)| TensorDescriptor {
                name: (*name).to_owned(),
                // the embedding is the mixed engine's width; every other matrix a square of it
                dimensions: if *name == "token_embd.weight" {
                    vec![5120, 1024]
                } else {
                    vec![5120, 5120]
                },
                quantization: *quantization,
                relative_offset: 0,
                byte_len: 0,
            })
            .collect()
    }

    /// **A hybrid's kind is its matrices' encodings** (ADR-0070): the mix AMD's mixed engine fixes loads as mixed,
    /// the stock llama.cpp mix (`Q4_K` projections, a prediction block) and a tied head as the hybrid, NVFP4 and MXFP4
    /// matrices under their own profiles, whatever the file's length or digest.
    #[test]
    fn a_hybrids_kind_is_its_matrices_encodings() {
        use QuantizationType::{F32, Mxfp4, Nvfp4, Q4K, Q6K, Q8_0};
        use tenta_core_types::ModelFamily::Qwen35Hybrid;
        let mixed = [
            ("token_embd.weight", Q4K),
            ("output.weight", Q6K),
            ("output_norm.weight", F32),
            ("blk.0.attn_qkv.weight", Q8_0),
            ("blk.0.attn_gate.weight", Q8_0),
            ("blk.0.ssm_alpha.weight", Q8_0),
            ("blk.0.ssm_out.weight", Q8_0),
            ("blk.0.ssm_conv1d.weight", F32),
            ("blk.3.attn_q.weight", Q8_0),
            ("blk.3.attn_output.weight", Q6K),
            ("blk.3.ffn_down.weight", Q4K),
            ("blk.63.ffn_down.weight", Q4K),
        ];
        let kind = |entries: &[(&str, QuantizationType)]| {
            resident_profile_kind(Qwen35Hybrid, &directory(entries))
        };
        assert_eq!(kind(&mixed), ResidentProfileKind::Qwen38Mixed);
        // the same mix in another shape is the hybrid's: fewer layers, or another width
        let shallow: Vec<_> = mixed
            .iter()
            .copied()
            .filter(|(name, _)| *name != "blk.63.ffn_down.weight")
            .collect();
        assert_eq!(kind(&shallow), ResidentProfileKind::Qwen35Hybrid);
        let mut narrow = directory(&mixed);
        narrow[0].dimensions[0] = 2560;
        assert_eq!(
            resident_profile_kind(Qwen35Hybrid, &narrow),
            ResidentProfileKind::Qwen35Hybrid
        );
        let mut stock = mixed.to_vec();
        stock[3].1 = Q4K;
        assert_eq!(kind(&stock), ResidentProfileKind::Qwen35Hybrid);
        let mut predicting = mixed.to_vec();
        predicting.push(("blk.64.nextn.eh_proj.weight", Q8_0));
        assert_eq!(kind(&predicting), ResidentProfileKind::Qwen35Hybrid);
        let tied: Vec<_> = mixed
            .iter()
            .copied()
            .filter(|(name, _)| *name != "output.weight")
            .collect();
        assert_eq!(kind(&tied), ResidentProfileKind::Qwen35Hybrid);
        let mut nvfp4 = stock.clone();
        nvfp4[8].1 = Nvfp4;
        assert_eq!(kind(&nvfp4), ResidentProfileKind::Qwen36Nvfp4Mixed);
        let mut mxfp4 = stock;
        mxfp4[8].1 = Mxfp4;
        assert_eq!(kind(&mxfp4), ResidentProfileKind::Qwen38Mxfp4);
    }

    /// **Every former release is recognised to the kind and heads its identity named** (ADR-0070 commit 3): read from
    /// the header alone, each file's recognised kind is the one its former identity loaded under, and its score
    /// head, classifier, listwise projector and activation format are the identity's. A file the machine lacks is
    /// skipped by name.
    #[test]
    #[ignore = "reads every former release's header under the test-models directory"]
    fn every_former_release_recognises_to_its_identitys_kind_and_heads() {
        use tenta_core_types::ActivationFormat;
        use tenta_model_formats::{
            GgufHeader, GgufLimits, GgufReadConstruction, GgufReadInput, recognise,
        };
        // the kind each former identity's file loaded under, the golden the recognition is held to
        fn frozen_profile_kind(profile: ReleasePin) -> ResidentProfileKind {
            match profile {
                releases::BIELIK_11B_Q4_K_M | releases::BIELIK_7B_Q4_K_M => {
                    ResidentProfileKind::DenseNative
                }
                releases::EMBEDDINGGEMMA2_Q8_0
                | releases::EMBEDDINGGEMMA2_UD_Q4_K_XL
                | releases::EMBEDDINGGEMMA2_UD_Q5_K_XL
                | releases::EMBEDDINGGEMMA2_UD_Q6_K_XL_Q8_PLE
                | releases::EMBEDDINGGEMMA2_BF16_Q8_0
                | releases::EMBEDDINGGEMMA2_SAFETENSORS_Q8_0
                | releases::EMBEDDINGGEMMA2_MLX_4BIT
                | releases::EMBEDDINGGEMMA2_MLX_5BIT
                | releases::EMBEDDINGGEMMA2_MLX_6BIT
                | releases::EMBEDDINGGEMMA2_MLX_8BIT => ResidentProfileKind::GemmaEmbedding2,
                releases::QWEN38_27B_Q4_K_M => ResidentProfileKind::Qwen38Mixed,
                // The Quark W4A4 export (ADR-0016 amendment of 2026-10-16, TF-P02-095).
                releases::QWEN38_27B_MXFP4 => ResidentProfileKind::Qwen38Mxfp4,
                // The NVFP4 profile keeps each matrix's own encoding, NVFP4 or `Q8_0`, with a tensor scale
                // beside each scaled NVFP4 matrix (ADR-0016 amendment of 2026-11-12, TF-P02-139).
                releases::QWEN36_27B_NVFP4 | releases::QWEN38_27B_NVFP4 => {
                    ResidentProfileKind::Qwen36Nvfp4Mixed
                }
                // The dense `qwen3` block with per-head norms, a tied head and `Q5_K` weights has its
                // own ADR-0016 profile (amendment of 2026-10-04); it is never read as `DenseNative`.
                // The converted `Q8_0` files are the same block in the same profile, with `Q8_0` planes.
                releases::JINA_V5_SMALL_Q5_K_M
                | releases::QWEN3_RERANKER_06B_Q5_K_M
                | releases::JINA_V5_SMALL_RETRIEVAL_Q8_0
                | releases::JINA_V5_SMALL_RETRIEVAL_MLX_4BIT
                | releases::JINA_V5_SMALL_RETRIEVAL_MLX_8BIT
                | releases::QWEN3_RERANKER_06B_Q8_0
                | releases::JINA_V5_SMALL_TEXT_MATCHING_Q8_0
                | releases::JINA_RERANKER_V3_Q8_0
                | releases::JINA_RERANKER_V3_MLX_Q8_0
                | releases::QWEN3_RERANKER_4B_Q8_0
                | releases::QWEN3_RERANKER_4B_BF16 => ResidentProfileKind::Qwen3Dense,
                // The Llama block run bidirectionally, with no Q/K norm, a tied `Q8_0` head and the
                // Llama-3 rotary divisors as a constant, has its own profile (ADR-0016 amendment of
                // 2026-10-07, PM decision D); the reranker's score row stays on the host.
                releases::NEMOTRON_EMBED_1B_Q8_0 | releases::NEMOTRON_RERANK_1B_Q8_0 => {
                    ResidentProfileKind::LlamaBidirectional
                }
                // The small Qwen3.5 hybrids: the 27B's block, `Q5_K` and a tied head (amendment of
                // 2026-10-06).
                releases::QWEN35_08B_Q4_K_M
                | releases::QWEN35_4B_Q4_K_M
                | releases::QWEN38_27B_STOCK_Q4_K_M => ResidentProfileKind::Qwen35Hybrid,
                // OLMoE-1B-7B (ADR-0066): the routed-experts profile (kind 11). Its manifest and load
                // snapshot are `moe_artifact`'s, and whether a backend may load it is the host's
                // per-backend decision (`moe_artifact::routed_admission`, ADR-0066 amendment Q3).
                releases::OLMOE_1B_7B_Q4_K_M => ResidentProfileKind::RoutedExperts,
                // The Polish reranker's post-norm block (ADR-0043 amendment of 2026-12-01): kind 15.
                releases::POLISH_RERANKER_ROBERTA_V3_F32 => ResidentProfileKind::PostNormEncoder,
                // Gemma 4 E2B's QAT file (ADR-0016 amendment of 2026-12-02): kind 16. Its manifest and load snapshot are
                // `gemma4_artifact`'s; every backend refuses the profile at its load until its engine lands.
                releases::GEMMA4_E2B_QAT_Q4_0 | releases::GEMMA4_E4B_QAT_Q4_0 => {
                    ResidentProfileKind::Gemma4Text
                }
                // Muse Glimmer 1.5 30B (ADR-0016 amendment of 2026-12-19): kind 18, `muse_glimmer_artifact`'s.
                releases::MUSE_GLIMMER_30B_INT4_Q4_K => ResidentProfileKind::MuseGlimmerText,
                other => panic!("{} has no recorded kind", other.label()),
            }
        }
        let releases = [
            ("bench/bielik-7b-Q4_K_M.gguf", releases::BIELIK_7B_Q4_K_M),
            ("bench/bielik-11b-Q4_K_M.gguf", releases::BIELIK_11B_Q4_K_M),
            ("bench/qwen36-27b-NVFP4.gguf", releases::QWEN36_27B_NVFP4),
            ("bench/qwen38-27b-Q4_K_M.gguf", releases::QWEN38_27B_Q4_K_M),
            (
                "bench-stock/qwen38-27b-stock-Q4_K_M.gguf",
                releases::QWEN38_27B_STOCK_Q4_K_M,
            ),
            (
                "bench/qwen38-27b-mxfp4-w4a4.gguf",
                releases::QWEN38_27B_MXFP4,
            ),
            (
                "a49/fp8-out/qwen38-27b-nvfp4.gguf",
                releases::QWEN38_27B_NVFP4,
            ),
            (
                "bench/Qwen3.5-0.8B-Q4_K_M.gguf",
                releases::QWEN35_08B_Q4_K_M,
            ),
            ("bench/Qwen3.5-4B-Q4_K_M.gguf", releases::QWEN35_4B_Q4_K_M),
            (
                "bench/jina-v5-small-retrieval-Q5_K_M.gguf",
                releases::JINA_V5_SMALL_Q5_K_M,
            ),
            (
                "bench/Qwen3-Reranker-0.6B-q5_k_m.gguf",
                releases::QWEN3_RERANKER_06B_Q5_K_M,
            ),
            (
                "hf-embed/converted/jina-reranker-v3-Q8_0.gguf",
                releases::JINA_RERANKER_V3_Q8_0,
            ),
            (
                "hf-embed/converted/jina-reranker-v3-mlx-Q8_0.gguf",
                releases::JINA_RERANKER_V3_MLX_Q8_0,
            ),
            (
                "hf-embed/converted/llama-nemotron-embed-1b-v2-Q8_0.gguf",
                releases::NEMOTRON_EMBED_1B_Q8_0,
            ),
            (
                "hf-embed/converted/llama-nemotron-rerank-1b-v2-Q8_0.gguf",
                releases::NEMOTRON_RERANK_1B_Q8_0,
            ),
            (
                "bench/embeddinggemma-2-Q8_0-canonical.gguf",
                releases::EMBEDDINGGEMMA2_Q8_0,
            ),
            (
                "bench/embeddinggemma-2-mlx-4bit.gguf",
                releases::EMBEDDINGGEMMA2_MLX_4BIT,
            ),
            (
                "olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf",
                releases::OLMOE_1B_7B_Q4_K_M,
            ),
            (
                "bench/polish-reranker-roberta-v3-f32.gguf",
                releases::POLISH_RERANKER_ROBERTA_V3_F32,
            ),
            (
                "bench/gemma-4-E2B_q4_0-it.gguf",
                releases::GEMMA4_E2B_QAT_Q4_0,
            ),
            (
                "bench/gemma-4-E4B_q4_0-it.gguf",
                releases::GEMMA4_E4B_QAT_Q4_0,
            ),
        ];
        let mut read = 0;
        for (name, profile) in releases {
            let path = tenta_test_models::path(name);
            if !std::path::Path::new(path).is_file() {
                eprintln!("skipped (absent): {path}");
                continue;
            }
            let mut original = GgufReadConstruction::<std::fs::File>::holding(
                GgufReadInput::Path { path: path.into() },
                GgufLimits::default(),
            );
            let header = GgufHeader::read(&mut original).unwrap_or_else(|_| panic!("{name} reads"));
            let model = recognise(&header).unwrap_or_else(|error| panic!("{name}: {error}"));
            use tenta_model_formats::GgufMetadata;
            assert_eq!(
                resident_profile_kind(model.family, header.tensors()),
                frozen_profile_kind(profile),
                "{name}"
            );
            assert_eq!(model.family, profile.family(), "{name}");
            let class = ModelClass::read(std::path::Path::new(path)).expect("the class");
            assert_eq!(class, ModelClass::of(&model, &header));
            // every backend whose product table lists the kind computes every tensor of the release
            for backend in [
                crate::graph::AMD_REALIZATION_ID,
                crate::graph::NVIDIA_REALIZATION_ID,
                crate::graph::APPLE_GPU_REALIZATION_ID,
                crate::graph::CPU_REALIZATION_ID,
            ] {
                crate::products::ProductTable::of_backend(
                    backend,
                    crate::producer::WeightBridges::NONE,
                )
                .check(class.kind, header.tensors())
                .unwrap_or_else(|refusal| panic!("{name} on {backend}: {refusal}"));
            }
            let hex = |bytes: &[u8; 32]| {
                bytes
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
            };
            eprintln!(
                "{name}: {:?} {:?} {} {} predicts={} layout={} vocabulary={}",
                class.kind,
                class.bulk,
                class.decoder_layers,
                class.hidden,
                class.predicts,
                hex(&class.layout),
                hex(&class.vocabulary)
            );
            assert_eq!(
                model.has_score_head(),
                profile == releases::NEMOTRON_RERANK_1B_Q8_0,
                "{name}"
            );
            assert_eq!(
                model.has_classifier_head(),
                profile == releases::POLISH_RERANKER_ROBERTA_V3_F32,
                "{name}"
            );
            assert_eq!(
                model.is_listwise_reranker(),
                matches!(
                    profile,
                    releases::JINA_RERANKER_V3_Q8_0 | releases::JINA_RERANKER_V3_MLX_Q8_0
                ),
                "{name}"
            );
            assert_eq!(
                model.activation_format() == ActivationFormat::Mxfp4Block32,
                profile == releases::QWEN38_27B_MXFP4,
                "{name}"
            );
            read += 1;
        }
        assert!(read > 0, "no release on this machine");
    }

    /// **Every release on this machine is offered the drafters of its class and lineage** (ADR-0070, the coordinator's
    /// rule of 2026-12-04): read from the header alone, each file's lineage is what its `general.*` keys name and the
    /// catalogue's entries for it are the ones measured on its class and lineage; Qwen 3.6 (one architecture,
    /// vocabulary and shape with Qwen 3.8) is offered none of Qwen 3.8's DFlash or DSpine drafters. A file the machine
    /// lacks is skipped by name.
    #[test]
    #[ignore = "reads release headers under the test-models directory"]
    fn every_release_is_offered_the_drafters_of_its_class_and_lineage() {
        let releases: [(&str, &[&str], &[&str]); 11] = [
            (
                "bench/bielik-7b-Q4_K_M.gguf",
                &[],
                &["speakleash-bielik-minitron-7b-v3.0-dflash"],
            ),
            (
                "bench/bielik-11b-Q4_K_M.gguf",
                &["speakleash/Bielik-11B-v3-Base-20250730"],
                &["speakleash-bielik-11b-v3.0-dflash"],
            ),
            (
                "bench/qwen38-27b-Q4_K_M.gguf",
                &[],
                &[
                    "mirai-qwen3.8-27b-dflash2",
                    "incoai-qwen3.8-27b-dflash2-fp8",
                    "tencent-qwen3.8-27b-dspine-b16",
                ],
            ),
            (
                "bench/qwen38-27b-mxfp4-w4a4.gguf",
                &[],
                &[
                    "mirai-qwen3.8-27b-dflash2",
                    "incoai-qwen3.8-27b-dflash2-fp8",
                    "tencent-qwen3.8-27b-dspine-b16",
                ],
            ),
            (
                "a49/fp8-out/qwen38-27b-nvfp4.gguf",
                &[],
                &[
                    "mirai-qwen3.8-27b-dflash2",
                    "incoai-qwen3.8-27b-dflash2-fp8",
                ],
            ),
            (
                "bench-stock/qwen38-27b-stock-Q4_K_M.gguf",
                &[],
                &[
                    "mtp-qwen38-27b",
                    "mirai-qwen3.8-27b-dflash2-stock",
                    "incoai-qwen3.8-27b-dflash2-fp8-stock",
                    "zlab-qwen3.8-27b-dflash2-stock",
                    "tencent-qwen3.8-27b-dspine-b16-stock",
                ],
            ),
            ("bench/qwen36-27b-NVFP4.gguf", &[], &[]),
            (
                "bench/gemma-4-31B_q4_0-it.gguf",
                &["google/gemma-4-31B-it"],
                &["zlab-gemma-4-31b-it-dflash"],
            ),
            (
                "hf/gemma-4-31B-it-NVFP4",
                &["google/gemma-4-31B-it"],
                &["zlab-gemma-4-31b-it-dflash"],
            ),
            (
                "bench/gemma-4-12b-it-qat-q4_0.gguf",
                &["google/gemma-4-12B-it"],
                &["zlab-gemma-4-12b-it-dflash"],
            ),
            (
                "bench/qwen36-27b-Q4_K_M.gguf",
                &["Qwen/Qwen3.6-27B"],
                &["mtp-qwen38-27b"],
            ),
        ];
        let mut read = 0;
        for (name, bases, expected) in releases {
            let path = tenta_test_models::path(name);
            // a GGUF file, or a release's directory
            if !std::path::Path::new(path).exists() {
                eprintln!("skipped (absent): {path}");
                continue;
            }
            let target = ModelClass::read_draft_target(std::path::Path::new(path))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            eprintln!("{name}: {:?} {:?}", target.class, target.lineage);
            assert_eq!(target.lineage.base_models, bases, "{name}");
            let offered: Vec<&str> = crate::dflash::drafters_for(crate::dflash::CATALOGUE, &target)
                .into_iter()
                .map(|entry| entry.id)
                .collect();
            assert_eq!(offered, expected, "{name}");
            read += 1;
        }
        assert!(read > 0, "no release on this machine");
    }

    /// **Gemma 4 text loads under kind 16** (ADR-0016 amendment of 2026-12-02, slice 2): its resident profile is
    /// `gemma4-text`, and no other family names that kind.
    #[test]
    fn gemma4_text_loads_under_kind_sixteen() {
        assert_eq!(
            resident_profile(ResidentProfileKind::Gemma4Text)
                .expect("the profile")
                .name,
            tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME
        );
        for family in tenta_core_types::ModelFamily::ALL {
            assert_eq!(
                resident_profile_kind(family, &[]) == ResidentProfileKind::Gemma4Text,
                family == tenta_core_types::ModelFamily::Gemma4Text,
                "{family:?}"
            );
        }
    }

    /// **A file's end tokens are held to its family's, by spelling** (ADR-0070, decision 1.5 and its amendment of
    /// 2026-12-17): Gemma 4's family (`<eos>`, `<turn|>`, `<|tool_response>`) against a vocabulary that spells them,
    /// one that lacks a stop, an end-of-sequence token outside the vocabulary or one that is a word of text (`▁the`)
    /// or a byte, and a declared end-of-turn id that is none of the end tokens; a file whose end-of-sequence token is
    /// `<turn|>` (a Q4_K_M conversion of the 12B) or another marker is taken, as is a vocabulary that numbers the
    /// stops otherwise (a fine-tune's added tokens), and a family that expects nothing takes any file.
    ///
    /// Mutation caught: drop the turn stops' lookup, and the second row answers `None`; restore the old rule that the
    /// end-of-sequence token is spelled `<eos>`, and the `<turn|>` file is refused; take any token in range, and
    /// `▁the` is admitted.
    #[test]
    fn a_files_end_tokens_are_held_to_its_family() {
        let stops = tenta_core_types::ModelFamily::Gemma4Text.turn_stop_spellings();
        use tenta_tokenizer::TokenKind;
        // Google's kinds: `<eos>` and `<turn|>` control, `<|tool_response>` user-defined, `▁the` (506) text, a byte
        let vocabulary = |id: u32| match id {
            1 | 106 => Some(TokenKind::Control),
            50 => Some(TokenKind::UserDefined),
            238 => Some(TokenKind::Byte),
            id if id < 262_144 => Some(TokenKind::Normal),
            _ => None,
        };
        let find = |spelled: &str| match spelled {
            "<eos>" => Some(1),
            "<turn|>" => Some(106),
            "<|tool_response>" => Some(50),
            _ => None,
        };
        let none = |_: &str| None;
        assert_eq!(
            end_tokens_disagreement(stops, 1, &vocabulary, &find, &none),
            None
        );
        assert_eq!(
            end_tokens_disagreement(stops, 106, &vocabulary, &find, &none),
            None
        );
        let lacking = |spelled: &str| {
            (spelled != "<|tool_response>")
                .then(|| find(spelled))
                .flatten()
        };
        let refusal =
            end_tokens_disagreement(stops, 1, &vocabulary, &lacking, &none).expect("refused");
        assert!(refusal.contains("no `<|tool_response>`"), "{refusal}");
        let refusal =
            end_tokens_disagreement(stops, 300_000, &vocabulary, &find, &none).expect("refused");
        assert!(
            refusal.contains("end-of-sequence token 300000"),
            "{refusal}"
        );
        // an ordinary word in range (`▁the`) or a byte declared the end-of-sequence token is refused
        for word in [506, 238] {
            let refusal =
                end_tokens_disagreement(stops, word, &vocabulary, &find, &none).expect("refused");
            assert!(refusal.contains("no marker"), "{refusal}");
        }
        assert_eq!(
            end_tokens_disagreement(stops, 50, &vocabulary, &find, &none),
            None
        );
        let eot = |key: &str| (key == "tokenizer.ggml.eot_token_id").then_some(107);
        let refusal = end_tokens_disagreement(stops, 1, &vocabulary, &find, &eot).expect("refused");
        assert!(
            refusal.contains("`tokenizer.ggml.eot_token_id` 107"),
            "{refusal}"
        );
        let eot = |key: &str| (key == "tokenizer.ggml.eot_token_id").then_some(106);
        assert_eq!(
            end_tokens_disagreement(stops, 1, &vocabulary, &find, &eot),
            None
        );
        let renumbered = |spelled: &str| match spelled {
            "<turn|>" => Some(7),
            other => find(other),
        };
        assert_eq!(
            end_tokens_disagreement(stops, 1, &vocabulary, &renumbered, &none),
            None
        );
        assert_eq!(
            end_tokens_disagreement(&[], 7, &vocabulary, &none, &eot),
            None
        );
    }

    /// **Every Gemma 4 conversion ends a run on `<eos>`, `<turn|>` and `<|tool_response>`**, whichever of the first
    /// two its file declares the end-of-sequence token (ADR-0070 amendment of 2026-12-17): Google's files (`<eos>`),
    /// a Q4_K_M conversion (`<turn|>`) and Unsloth's (`<eos>`, `<turn|>` its end-of-turn id) alike.
    ///
    /// Mutation caught: take `<eos>` out of the family's stops, and the `<turn|>` file never ends on `<eos>`.
    #[test]
    fn every_gemma4_conversion_ends_on_every_end_token() {
        let stops = tenta_core_types::ModelFamily::Gemma4Text.turn_stop_spellings();
        let find = |spelled: &str| match spelled {
            "<eos>" => Some(1),
            "<turn|>" => Some(106),
            "<|tool_response>" => Some(50),
            _ => None,
        };
        let inside = |_: u32| true;
        let none = |_: &str| None;
        let unsloth = |key: &str| (key == "tokenizer.ggml.eot_token_id").then_some(106);
        assert_eq!(
            stop_tokens_beside(1, &none, &inside, stops, &find),
            [106, 50]
        );
        assert_eq!(
            stop_tokens_beside(106, &none, &inside, stops, &find),
            [1, 50]
        );
        assert_eq!(
            stop_tokens_beside(1, &unsloth, &inside, stops, &find),
            [106, 50]
        );
        assert_eq!(
            stop_tokens_beside(1, &unsloth, &|_| false, &[], &find),
            Vec::<u32>::new()
        );
    }

    /// **A Gemma 4 file declaring `<turn|>` its end-of-sequence token is admitted and ends a run on all three
    /// markers** (ADR-0070 amendment of 2026-12-17), from its file to the stop set generation reads (the end-of-sequence
    /// token and `declared_stop_tokens`, the request flow's two checks): `<turn|>` the end-of-sequence token, `<eos>`
    /// and `<|tool_response>` the stops, none of them in the words a draft never proposes, the other control words in
    /// it; the same vocabulary declaring a word of text is refused by name.
    ///
    /// Mutation caught: take `<eos>` out of the family's stops, and the run never ends on it; leave the stops in the
    /// never-proposed list, and a draft cannot end a run.
    #[cfg(unix)]
    #[test]
    fn a_gemma4_file_ending_on_turn_ends_on_every_marker() {
        let (path, model) = tiny_gemma4_model("eos-turn", 6);
        assert_eq!(model.end_tokens_disagreement(), None);
        assert_eq!(model.end_of_sequence_token(), 6);
        assert_eq!(model.declared_stop_tokens(), [1, 7]);
        assert_eq!(model.draft_never_proposed(), [0, 2, 3, 4, 5]);
        std::fs::remove_file(path).expect("remove the fixture path");
        let (path, model) = tiny_gemma4_model("eos-text", 266);
        let refusal = model.end_tokens_disagreement().expect("refused");
        assert!(refusal.contains("token 266 is a Normal token"), "{refusal}");
        std::fs::remove_file(path).expect("remove the fixture path");
    }

    /// **Gemma 4 E2B's QAT file is admitted** — its identity, every tensor's name and encoding, its tokenizer. The
    /// stops are the file's `<eos>` and its family's `<turn|>` and `<|tool_response>`, found at ids 1, 106 and 50
    /// of its vocabulary (the golden values the family's spellings give this file). Its one snapshot is its resident metadata's, so the general snapshot is refused by name, and its
    /// shape is the Gemma 4 text block's.
    #[test]
    #[ignore = "reads Gemma 4 E2B's 3.3 GB file from <test models>"]
    fn gemma4_e2b_is_admitted_with_its_stops_and_its_block_shape() {
        let path = std::path::Path::new(tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf"));
        if !path.is_file() {
            eprintln!(
                "skipped: Gemma 4 E2B's GGUF is not present at {}",
                path.display()
            );
            return;
        }
        let mut body = ModelAdmissionBody::prepare();
        assert!(
            AdmittedModel::admit(&mut body, path),
            "admitted: {:?}",
            body.refusal().map(|cause| cause.to_string())
        );
        let model = body.model().expect("the admitted file");
        assert_eq!(
            model.recognised().family,
            tenta_core_types::ModelFamily::Gemma4Text
        );
        assert_eq!(model.end_of_sequence_token(), 1);
        assert_eq!(model.declared_stop_tokens(), vec![106, 50]);
        let refusal = model
            .snapshot()
            .map(|_| ())
            .expect_err("one snapshot a model");
        assert!(
            refusal.to_string().contains("gemma4_load_snapshot"),
            "{refusal}"
        );
        let shape = model.declared_shape().expect("the block's shape");
        assert_eq!(
            (
                shape.layers,
                shape.hidden,
                shape.feed_forward,
                shape.head_dim
            ),
            (35, 1536, 12_288, 512)
        );
        assert!(model.seats_rewind());
    }

    /// **Gemma 4 E4B's QAT file is admitted** (slice 9): its identity, every tensor's name and encoding, E2B's tokenizer
    /// and stops, its one feed-forward width read for every layer, and its resident block the closed E4B block, so the
    /// snapshot a load begins with carries 42 layers, two key/value heads and 24 owning layers.
    #[test]
    #[ignore = "reads Gemma 4 E4B's 5.2 GB file from <test models>"]
    fn gemma4_e4b_is_admitted_with_its_stops_and_its_block_shape() {
        let path = std::path::Path::new(tenta_test_models::path("bench/gemma-4-E4B_q4_0-it.gguf"));
        if !path.is_file() {
            eprintln!(
                "skipped: Gemma 4 E4B's GGUF is not present at {}",
                path.display()
            );
            return;
        }
        let mut body = ModelAdmissionBody::prepare();
        assert!(
            AdmittedModel::admit(&mut body, path),
            "admitted: {:?}",
            body.refusal().map(|cause| cause.to_string())
        );
        let model = body.model().expect("the admitted file");
        assert_eq!(
            model.recognised().family,
            tenta_core_types::ModelFamily::Gemma4Text
        );
        assert_eq!(model.end_of_sequence_token(), 1);
        assert_eq!(model.declared_stop_tokens(), vec![106, 50]);
        let block = crate::gemma4_artifact::gemma4_block(model.source().document())
            .expect("the file's block");
        assert_eq!(
            block,
            tenta_execution_artifact::gemma4_e4b_block().expect("the closed block")
        );
        let shape = model.declared_shape().expect("the block's shape");
        assert_eq!(
            (
                shape.layers,
                shape.hidden,
                shape.feed_forward,
                shape.head_dim,
                shape.kv_heads
            ),
            (42, 2560, 10_240, 512, 2)
        );
        assert!(model.seats_rewind());
        let snapshot = crate::gemma4_artifact::gemma4_load_snapshot(model).expect("the snapshot");
        assert!(
            snapshot
                .shape
                .is_exactly(&tenta_execution_artifact::gemma4_text_shapes().expect("closed")[1].0)
        );
    }

    /// **Gemma 4 12B's and 31B's QAT files are admitted by their own keys** (ADR-0070): `attention.head_count_kv` a count
    /// a layer, no `attn_v` on a full layer, no per-layer input; each block is the closed one and its snapshot's shape
    /// is the closed row. Skipped where a file is not present.
    ///
    /// **Mutation caught:** the key/value heads read as one count, or a full layer's missing `attn_v` refused; the end
    /// token or a declared stop left in the words a draft never proposes.
    #[test]
    #[ignore = "reads Gemma 4 12B's 7.0 GB and 31B's 17.7 GB files from <test models>"]
    fn gemma4_12b_and_31b_are_admitted_by_their_keys() {
        let rows = [
            (
                "bench/gemma-4-12b-it-qat-q4_0.gguf",
                tenta_execution_artifact::gemma4_12b_block().expect("the 12B block"),
                2,
            ),
            (
                "bench/gemma-4-31B_q4_0-it.gguf",
                tenta_execution_artifact::gemma4_31b_block().expect("the 31B block"),
                3,
            ),
        ];
        for (file, closed, row) in rows {
            let path = std::path::Path::new(tenta_test_models::path(file));
            if !path.is_file() {
                eprintln!("skipped: {} is not present", path.display());
                continue;
            }
            let mut body = ModelAdmissionBody::prepare();
            assert!(
                AdmittedModel::admit(&mut body, path),
                "admitted: {:?}",
                body.refusal().map(|cause| cause.to_string())
            );
            let model = body.model().expect("the admitted file");
            assert_eq!(
                model.recognised().family,
                tenta_core_types::ModelFamily::Gemma4Text
            );
            let block = crate::gemma4_artifact::gemma4_block(model.source().document())
                .expect("the file's block");
            assert_eq!(block, closed);
            let snapshot =
                crate::gemma4_artifact::gemma4_load_snapshot(model).expect("the snapshot");
            assert!(snapshot.shape.is_exactly(
                &tenta_execution_artifact::gemma4_text_shapes().expect("closed")[row].0
            ));
            // the words a draft never proposes: the file's control words less the end token and `<turn|>`
            assert_eq!(
                model.draft_never_proposed(),
                [
                    0, 2, 3, 4, 46, 47, 98, 105, 255_999, 256_000, 258_880, 258_881, 258_882,
                    258_883, 258_884
                ]
            );
        }
    }

    /// **Gemma 4 31B declares the FP8 prompt by its shape alone, where its backend computes it** (ADR-0070, ADR-0016
    /// amendment of 2026-12-07): sixty layers of 5,376 in `Q4_0` or MXFP4, never another width, layer count or
    /// encoding; a written FP8 prompt is taken only where the backend computes the class's declaration.
    ///
    /// **Mutation caught.** The layer count left out of the match declares the FP8 prompt for the 12B.
    #[test]
    fn gemma4_31b_declares_the_fp8_prompt_by_its_shape_where_computed() {
        let class = |layers: usize, hidden: usize, bulk: QuantizationType| ModelClass {
            release_cache_fp8: false,
            suppresses: false,
            family: tenta_core_types::ModelFamily::Gemma4Text,
            kind: ResidentProfileKind::Gemma4Text,
            bulk,
            affine_bits: if bulk == QuantizationType::I32 { 4 } else { 0 },
            affine_group: if bulk == QuantizationType::I32 { 64 } else { 0 },
            activation: tenta_core_types::ActivationFormat::Working,
            decoder_layers: layers,
            hidden,
            predicts: false,
            layout: [0; 32],
            vocabulary: [0; 32],
            class_prompt_computed: false,
        };
        for bulk in [
            QuantizationType::Q4_0,
            QuantizationType::Mxfp4,
            QuantizationType::I32,
        ] {
            let served = class(60, 5376, bulk).served_by(true);
            assert_eq!(
                served.class_precision(),
                Some(&tenta_core_types::GEMMA4_31B_PROMPT_PRECISION)
            );
            assert!(served.takes_fp8_prompt());
            assert!(!class(60, 5376, bulk).takes_fp8_prompt());
        }
        for other in [
            class(48, 3840, QuantizationType::Q4_0),
            class(60, 3840, QuantizationType::Q4_0),
            class(48, 5376, QuantizationType::Q4_0),
            class(60, 5376, QuantizationType::Q8_0),
            ModelClass {
                affine_bits: 8,
                ..class(60, 5376, QuantizationType::I32)
            },
            // (the W4A8 affine product runs groups of 64 alone: a 4-bit release at another group keeps the exact prompt)
            ModelClass {
                affine_group: 32,
                ..class(60, 5376, QuantizationType::I32)
            },
            ModelClass {
                affine_group: 128,
                ..class(60, 5376, QuantizationType::I32)
            },
        ] {
            assert_eq!(other.class_precision(), None, "{other:?}");
            assert!(!other.served_by(true).takes_fp8_prompt(), "{other:?}");
        }
    }
}

#[cfg(test)]
#[test]
#[ignore = "reads real Nano targets, split members and MTP weights"]
fn nano_target_admission() {
    nano_targets_are_admitted(&[
        ("", "MXFP4", true),
        ("", "UD-Q4_K_XL-00001-of-00002", true),
        ("", "UD-Q4_K_XL-00002-of-00002", false),
        ("mtp-", "MXFP4", false),
    ]);
}

#[cfg(test)]
#[test]
#[ignore = "reads Nano's UD-IQ2_XXS and UD-Q3_K_XL files, which the owner had removed from the Mac on 2026-12-27"]
fn nano_target_admission_of_two_and_three_bits() {
    nano_targets_are_admitted(&[("", "UD-IQ2_XXS", true), ("", "UD-Q3_K_XL", true)]);
}

/// The files are admitted as targets where they say so, and their weights cross.
#[cfg(test)]
fn nano_targets_are_admitted(files: &[(&str, &str, bool)]) {
    for &(prefix, weight, target) in files {
        let path = tenta_test_models::path(&format!(
            "whole/{prefix}NemoChonk-Nano-95B-A7B-Preview-{weight}.gguf"
        ));
        let path = Path::new(path);
        assert!(path.is_file());
        let mut body = ModelAdmissionBody::prepare();
        assert_eq!(
            AdmittedModel::admit(&mut body, path),
            target,
            "{path:?} {:?}",
            body.refusal().map(|cause| cause.to_string())
        );
        if target {
            let model = body.model().unwrap();
            assert_eq!(
                model.recognised().family,
                tenta_core_types::ModelFamily::NemoChonkNano
            );
            assert_eq!(
                model.declared_shape().unwrap(),
                tenta_core_types::ModelShape::nemochonk_nano()
            );
            assert_eq!(
                ModelClass::read(path).unwrap().kind,
                ResidentProfileKind::NemoChonkNano
            );
            crate::template::ModelDeclaredTemplate::of(model).unwrap();
            assert!(model.snapshot().is_err());
            assert_eq!(model.rope_frequency_base(), 10_000.0);
            assert_eq!(model.kv_elements().unwrap(), 256);
            let mut retained = model.source().nano_target().unwrap();
            let pins = model
                .pinned_versions(model.declared_shape().unwrap().context)
                .unwrap();
            for wrong in [
                PinnedVersions::pin(
                    pins.model().clone(),
                    pins.model().clone(),
                    pins.configuration().clone(),
                    pins.context_window(),
                ),
                PinnedVersions::pin(
                    pins.model().clone(),
                    pins.processors().clone(),
                    pins.model().clone(),
                    pins.context_window(),
                ),
            ] {
                assert!(prepare_nano_target(&mut retained, &wrong).is_err());
            }
            use crate::producer::ManifestProducer;
            let schema = ManifestProducer::decoder_binding_schema().unwrap();
            let produced = ManifestProducer::produce(model, &schema).unwrap();
            assert_eq!(produced.manifest().schedule_class, 7);
            assert!(produced.resident_metadata().nemochonk.is_some());
            let mut calls = 0;
            let stopped = produced.upload(model, |_| {
                calls += 1;
                Err(model_identity_refusal("interrupted upload".to_owned()))
            });
            assert!(stopped.is_err());
            assert_eq!(calls, 1);
            let mut writes = 0;
            let stopped = produced.upload(model, |part| {
                assert!(writes < 2, "writes continued after interruption");
                if part.component == crate::producer::COMPONENT_WEIGHTS {
                    writes += 1;
                    if writes == 2 {
                        return Err(model_identity_refusal(
                            "interrupted weight transfer".to_owned(),
                        ));
                    }
                }
                Ok(())
            });
            assert!(
                stopped
                    .unwrap_err()
                    .to_string()
                    .contains("interrupted weight transfer")
            );
            assert_eq!(writes, 2);
            let (counts, report) = receive_nano_target(model, &produced);
            assert_eq!(counts[0], produced.metadata().len() as u64);
            assert_eq!(report.weight_bytes, counts[1]);
            assert!(counts.iter().all(|n| *n > 0));
            assert_eq!(
                counts[1] + counts[2],
                model
                    .source()
                    .document()
                    .tensors()
                    .iter()
                    .map(|t| t.byte_len)
                    .sum::<u64>()
            );
            eprintln!(
                "{weight} verified bytes={counts:?} writes={}",
                report.chunks
            );
        } else {
            assert!(body.model().is_none());
            assert!(ModelClass::read(path).is_err());
        }
        eprintln!("{prefix}{weight} target={target}");
    }
}

#[cfg(test)]
#[test]
#[ignore = "reads the two ordered Nano Q4 members and verifies every transfer"]
fn nano_ordered_pair() {
    use crate::producer::ManifestProducer;
    let path = Path::new(tenta_test_models::path("nano-pair"));
    let class = ModelClass::read(path).unwrap();
    assert_eq!(class.kind, ResidentProfileKind::NemoChonkNano);
    use crate::producer::{OriginalModelProduction, ProducerPass, SequentialCause};
    let schema = ManifestProducer::decoder_binding_schema().unwrap();
    let mut body = OriginalModelProduction::prepare(
        crate::moe_artifact::RoutedEngine::Declared,
        crate::products::ProductTable::of_backend(
            crate::graph::AMD_REALIZATION_ID,
            crate::producer::WeightBridges::NONE,
        ),
    );
    assert!(
        ManifestProducer::admit_and_produce(&mut body, path, &schema),
        "{:?}",
        body.refusal().map(|e| e.to_string())
    );
    assert_eq!(
        body.pass(),
        Some(&ProducerPass::Sequential(SequentialCause::NemoChonkNano))
    );
    let model = body.model().unwrap();
    let identity = model.source_artifact_hash().unwrap();
    assert_eq!(identity.domain().name(), "gguf-set");
    assert_eq!(model.source_artifact_length(), 53_382_844_864);
    assert_eq!(
        model
            .source_digest()
            .iter()
            .map(|v| format!("{v:02x}"))
            .collect::<String>(),
        "0218f5766d215c3a662cad57e5215a8d8d497ac131cddc29c349b0599abfd7e5"
    );
    crate::template::ModelDeclaredTemplate::of(model).unwrap();
    let set = model.source().nano_target().unwrap();
    assert_eq!(set.identity().1, &identity);
    let tenta_execution_artifact::NemoChonkMetadata::Gguf(members) = set.origin() else {
        panic!("two GGUF members");
    };
    let boundary = members[0].0;
    for offset in [0, boundary - 1, boundary] {
        assert!(model.read_into(offset, &mut [0; 2]).is_err());
    }
    let last = set
        .tensors()
        .filter(|t| t.member() == 0)
        .map(|t| t.aggregate_offset() + t.tensor().byte_len)
        .max()
        .unwrap();
    let first = set
        .tensors()
        .filter(|t| t.member() == 1)
        .map(|t| t.aggregate_offset())
        .min()
        .unwrap();
    assert!(last <= boundary && first > boundary);
    model.read_into(last - 1, &mut [0]).unwrap();
    model.read_into(first, &mut [0]).unwrap();
    assert!(model.read_into(last - 1, &mut [0; 2]).is_err());
    assert!(model.read_into(first - 1, &mut [0; 2]).is_err());
    let produced = body.produced().unwrap();
    assert_eq!(produced.manifest().schedule_class, 7);
    let ([metadata, bytes, constants], report) = receive_nano_target(model, produced);
    assert_eq!(bytes, report.weight_bytes);
    assert_eq!(metadata, produced.metadata().len() as u64);
    assert_eq!((bytes, constants), (53_361_773_088, 1_794_076));
    assert_eq!(
        bytes + constants,
        set.tensors().map(|t| t.tensor().byte_len).sum::<u64>()
    );
    eprintln!(
        "pair boundary={boundary} first_end={last} second_start={first} weights={bytes} constants={constants} metadata={metadata} writes={}",
        report.chunks
    );
}

#[cfg(test)]
#[test]
#[ignore = "reads NemoChonk Nano's original release and verifies every transfer"]
fn nano_original_release() {
    use crate::producer::{ManifestProducer, OriginalModelProduction};
    let path = Path::new(tenta_test_models::path("whole/release"));
    let class = ModelClass::read(path).unwrap();
    assert_eq!(class.kind, ResidentProfileKind::NemoChonkNano);
    assert_eq!(class.bulk, QuantizationType::Mxfp4);
    assert!(!class.release_cache_fp8 && class.predicts);
    let schema = ManifestProducer::decoder_binding_schema().unwrap();
    let mut body = OriginalModelProduction::prepare(
        crate::moe_artifact::RoutedEngine::Declared,
        crate::products::ProductTable::of_backend(
            crate::graph::AMD_REALIZATION_ID,
            crate::producer::WeightBridges::NONE,
        ),
    );
    assert!(
        ManifestProducer::admit_and_produce(&mut body, path, &schema),
        "{:?}",
        body.refusal().map(|e| e.to_string())
    );
    let model = body.model().unwrap();
    let identity = model.source_artifact_hash().unwrap();
    assert_eq!(identity.domain().name(), "nemochonk-release");
    assert_eq!(identity.domain().version(), 1);
    assert_eq!(
        model
            .source_digest()
            .map(|byte| format!("{byte:02x}"))
            .concat(),
        "3edadc5155e296bd5823bb41b4cdaa3a1965bebfcd586efc78f94c42042c411c"
    );
    assert_eq!(
        model.declared_shape().unwrap(),
        tenta_core_types::ModelShape::nemochonk_nano()
    );
    // Exercise the admitted template and its actual framing. An extra
    // BOS or an ordinary encoding of a marker changes the first token.
    use crate::ports::ChatTemplateRenderer;
    let template = crate::template::ModelDeclaredTemplate::of(model).unwrap();
    assert_eq!(template.tool_calls(), "mistral");
    let chat = crate::wire::read_chat_completions(
        br#"{"model":"release","messages":[{"role":"user","content":"Hello"}],"reasoning_effort":"high"}"#,
        crate::auth::PresentedCredential::presented("test"),
        &tenta_structured_output::limits::GrammarLimits::strict(),
    ).unwrap();
    let request = chat.request();
    let prompt = template
        .render_with(request.turns(), &request.render_context())
        .unwrap();
    assert_eq!(
        model
            .encoder_without_framing()
            .unwrap()
            .encode(&prompt)
            .unwrap(),
        [
            1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 4
        ],
    );
    let drafters = tenta_speculative::drafter::drafters_for(
        tenta_speculative::drafter::CATALOGUE,
        &model.draft_target(),
    );
    assert_eq!(
        drafters.iter().map(|entry| entry.id).collect::<Vec<_>>(),
        [tenta_speculative::drafter::EMBEDDED_NEMOCHONK_MTP],
    );

    let set = model.source().nano_target().unwrap();
    assert_eq!(set.identity().1, &identity);
    let produced = body.produced().unwrap();
    assert_eq!(produced.manifest().schedule_class, 7);
    let ([metadata, bytes, constants], report) = receive_nano_target(model, produced);
    assert_eq!(bytes, report.weight_bytes);
    assert_eq!(metadata, produced.metadata().len() as u64);
    assert_eq!(
        bytes + constants,
        set.tensors().map(|t| t.tensor().byte_len).sum::<u64>()
    );
    eprintln!(
        "release weights={bytes} constants={constants} metadata={metadata} writes={}",
        report.chunks
    );
}

#[cfg(test)]
fn receive_nano_target(
    model: &AdmittedModel,
    produced: &crate::producer::ProducedManifest,
) -> ([u64; 3], crate::producer::UploadReport) {
    use crate::producer::{COMPONENT_CONSTANTS, COMPONENT_METADATA, COMPONENT_WEIGHTS};
    // Receive the real producer's component offsets and hashes through
    // the rank loader. Track destination extents without device memory.
    use tenta_execution_artifact::{
        AdmittedSourceDescriptor, BindingSchemaExpectation, NEMOCHONK_PROFILE_NAME,
        ResidentMetadataContext, resident_profiles,
    };
    use tenta_tensor_parallel::nemochonk::NanoUpload;
    let manifest = produced.manifest();
    let source = AdmittedSourceDescriptor {
        identity: model.source_artifact_hash().unwrap(),
        length: model.source_artifact_length(),
    };
    use tenta_execution_artifact::NEMOCHONK_BINDING_ID;
    let shape = tenta_core_types::ModelShape::nemochonk_nano();
    let pins = model.pinned_versions(shape.context).unwrap();
    let profile = resident_profile(ResidentProfileKind::NemoChonkNano).unwrap();
    let snapshot = hash_snapshot(
        &source.identity,
        source.length,
        &profile,
        &shape,
        &hash_shape(&shape).unwrap(),
        &pins,
    )
    .unwrap();
    let load = model.nano_target_snapshot().unwrap();
    assert_eq!(load.hash(), &snapshot);
    assert_eq!(load.hash(), &manifest.model_snapshot_hash);
    assert_eq!(load.source(), &source.identity);
    assert_eq!(load.source_length(), source.length);
    assert_eq!(load.shape_hash().domain().version(), 2);
    assert_eq!(load.hash().domain().version(), 2);
    let sealed = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new(NEMOCHONK_BINDING_ID).unwrap(),
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let binding = BindingSchemaExpectation {
        id: NEMOCHONK_BINDING_ID.to_owned(),
        version: 1,
        hash: sealed.canonical_hash().clone(),
    };
    let wrong_binding = BindingSchemaExpectation {
        version: 2,
        ..binding.clone()
    };
    let make_context = |snapshot, binding| ResidentMetadataContext {
        profile: resident_profiles()
            .unwrap()
            .iter()
            .find(|p| p.name == NEMOCHONK_PROFILE_NAME)
            .unwrap(),
        manifest: Some(manifest),
        admitted_source: &source,
        expected_model_snapshot: snapshot,
        expected_binding_schema: binding,
    };
    let metadata = produced.metadata();
    let address = produced.content_address();
    let limits = [64u64 << 30; 4];
    let context = make_context(&snapshot, &binding);
    for (context, pin, image, budget) in [
        (
            make_context(&source.identity, &binding),
            address,
            metadata,
            limits,
        ),
        (
            make_context(&snapshot, &wrong_binding),
            address,
            metadata,
            limits,
        ),
        (
            make_context(&snapshot, &binding),
            &source.identity,
            metadata,
            limits,
        ),
        (
            make_context(&snapshot, &binding),
            address,
            &metadata[1..],
            limits,
        ),
        (make_context(&snapshot, &binding), address, metadata, [0; 4]),
    ] {
        assert!(
            NanoUpload::open(
                &context,
                pin,
                image,
                &budget,
                |_: &mut (), _, _, _| panic!("write before admission"),
                |_| panic!("allocation before admission"),
            )
            .is_err()
        );
    }
    #[derive(Default)]
    struct Coverage {
        capacity: u64,
        ranges: Vec<(u64, u64)>,
    }
    let mut receiver = None;
    let mut counts = [0u64; 3];
    let report = produced
        .upload(model, |part| {
            let slot = match part.component {
                COMPONENT_METADATA => 0,
                COMPONENT_WEIGHTS => 1,
                COMPONENT_CONSTANTS => 2,
                _ => panic!("unexpected upload component"),
            };
            if part.component == COMPONENT_METADATA {
                // The pinned producer emits one complete metadata write. Its
                // borrow ends here, before any constants or weight callbacks.
                assert!(receiver.is_none());
                assert_eq!(part.bytes, metadata);
                let mut header = NanoUpload::open(
                    &context,
                    address,
                    part.bytes,
                    &limits,
                    |ranks: &mut Vec<Coverage>, rank, offset, part| {
                        let dest = &mut ranks[rank];
                        let end = offset.checked_add(part.len() as u64).unwrap();
                        assert!(offset < end && end <= dest.capacity);
                        dest.ranges.push((offset, end));
                        Ok(())
                    },
                    |layout| {
                        Ok(layout
                            .arena_bytes()
                            .iter()
                            .map(|&capacity| Coverage {
                                capacity,
                                ..Default::default()
                            })
                            .collect())
                    },
                )
                .unwrap();
                header
                    .put(part.component, part.offset, part.bytes, &part.hash)
                    .unwrap();
                receiver = Some(header.into_payload().unwrap());
            } else {
                receiver
                    .as_mut()
                    .unwrap()
                    .put(part.component, part.offset, part.bytes, &part.hash)
                    .unwrap();
            }
            counts[slot] += part.bytes.len() as u64;
            Ok::<_, ServingRefusal>(())
        })
        .unwrap();
    let (_, ranks) = receiver.unwrap().finish().unwrap();
    assert_eq!(ranks.len(), limits.len());
    let mut total = 0u64;
    for mut rank in ranks {
        assert!(!rank.ranges.is_empty());
        rank.ranges.sort_unstable();
        let mut previous = 0;
        for (start, end) in rank.ranges {
            assert!(start >= previous);
            total += end - start;
            previous = end;
        }
    }
    assert_eq!(total, counts.iter().sum::<u64>());
    (counts, report)
}
