// =============================================================================
// File: gathered_prompt.rs
// Description: A text request's generation prompt, made by its gatherer off the serving loop with the very chat
//              template and tokenizer the loop's entry holds, and used by the entry only where it would make the same.
// Example: let request = make_ahead(request, &makers); // on the gatherer, once the request's JSON was read
// =============================================================================

//! **Steps 4 and 5 of a generation request, made before the loop takes it** (ADR-0034 amendment of 2026-12-05).
//!
//! A text server's loop rendered each prompt's chat template and encoded it before the request was seated, and every
//! seated request's decode waited behind that work, which grows with the prompt. While the loop holds a request
//! ([`crate::keepalive::LoopHold`]), the gatherer that reads the request's bytes ([`crate::gather`])
//! now also reads its JSON and, for a generation request with no image whose model the server serves, renders and
//! encodes its prompt with the [`PromptMaker`] of that name: the same template and encoder objects the loop's ports
//! borrow, shared, never copied. An idle loop, which nothing would delay, reads and makes the request itself. The pictures of
//! a request to a model with a vision tower are read here too, behind the JSON ([`crate::pictures`]); its prompt is the loop's.
//!
//! **The loop decides what it answers.** The prompt rides on the request ([`GatheredPrompt`]); the entry's
//! preparation takes it at the place it would render and encode, after the credential, the catalogue and the
//! configuration (`crate::entry::ServingEntry::prepare`), and only where its own ports are the ports that made it
//! (by address: the request holds the maker, so the address cannot be reused while it lives) under the same
//! preprocessing versions and reasoning span. Anything else (no maker, a refusal while making, another model's
//! ports) leaves the request as the loop always read it, and the loop makes the prompt itself, refusing where it
//! always refused. The stable prefix, whose reading the loop decides from the runtime's state at the preparation, is
//! measured here only for a composition that reads it ([`PromptMaker::new`]'s `measures`) and taken only
//! where the loop reads it; what the measurement met instead of a figure is carried with it and said by the loop, once
//! a model, where it reads it. A measurement the template's wall clock cut is no figure the loop takes: the loop
//! measures again, so the figure never depends on the gatherers' load.
//!
//! **Bounded before the credential is checked.** A prompt is made only for a request whose bearer the maker's own
//! verifier takes (a hint: the loop's check stays the one that answers, in its order), on at most
//! `crate::keepalive::PROMPT_MAKERS` threads at once, and the tokens it keeps are charged to the gathered-bytes budget
//! (`crate::gather::MAX_GATHERED_BYTES`) until the loop takes the request; a prompt the budget cannot hold is dropped
//! and the loop makes it.

use crate::auth::CredentialVerifier;
use crate::encode::PreprocessingVersions;
use crate::entry::StableNote;
use crate::error::ServingRefusal;
use crate::gather::{ByteHold, GatheredBytes};
use crate::pictures::PictureReader;
use crate::ports::{ChatTemplateRenderer, PromptEncoder};
use crate::reasoning::ReasoningSpan;
use crate::request::{KeptPrompt, ServiceClass, ServingRequest};
use std::sync::Arc;

/// A chat template a gatherer renders with on its own thread.
pub type SharedTemplate = Arc<dyn ChatTemplateRenderer + Send + Sync>;

/// A prompt encoder a gatherer encodes with on its own thread.
pub type SharedEncoder = Arc<dyn PromptEncoder + Send + Sync>;

/// A credential verifier a gatherer asks on its own thread.
pub type SharedVerifier = Arc<dyn CredentialVerifier + Send + Sync>;

/// **One served name's steps 4 and 5, shared with the gatherers**: the template and encoder of each composition
/// that serves the name (one for a model served alone, the group's replicas otherwise), the verifier its ports check
/// a credential with, the reasoning span its entries declare and whether any of them reads a prompt's stable
/// prefix. The first composition's pair makes the prompt; a prompt it made is taken by any of them.
pub struct PromptMaker {
    ports: Vec<(SharedTemplate, SharedEncoder)>,
    verifier: SharedVerifier,
    reasoning: ReasoningSpan,
    measures: bool,
    /// How the model's pictures are read ahead ([`Self::reading`]); none for a model without a vision tower.
    pictures: Option<PictureReader>,
}

impl PromptMaker {
    /// The maker of one composition's prompts: its template, its encoder, its verifier, its entry's reasoning span,
    /// and whether its runtime reads a stable prefix (`crate::ports::FlowRuntime::reads_stable_prefix` at the entry's
    /// prefill chunk, fixed once the load set the snapshot store): where it does not, no gatherer measures one.
    #[must_use]
    pub fn new(
        template: SharedTemplate,
        encoder: SharedEncoder,
        verifier: SharedVerifier,
        reasoning: ReasoningSpan,
        measures: bool,
    ) -> Self {
        Self {
            ports: vec![(template, encoder)],
            verifier,
            reasoning,
            measures,
            pictures: None,
        }
    }

    /// The same maker, a request's pictures read ahead of the loop with the `reader` its entries have.
    #[must_use]
    pub fn reading(mut self, reader: PictureReader) -> Self {
        self.pictures = Some(reader);
        self
    }

    /// **Another composition of the name, which renders and encodes as the first** (a replica: one file and one set
    /// of flags, the group's admission checked by pin): a prompt this maker made is taken there too, and its stable
    /// prefix is measured where any of them can read one.
    pub fn serving_also(
        &mut self,
        template: SharedTemplate,
        encoder: SharedEncoder,
        measures: bool,
    ) {
        self.ports.push((template, encoder));
        self.measures |= measures;
    }

    /// Whether `template` and `encoder` are one of this maker's pairs, the very objects.
    fn serves(&self, template: &dyn ChatTemplateRenderer, encoder: &dyn PromptEncoder) -> bool {
        self.ports.iter().any(|(ours, theirs)| {
            std::ptr::addr_eq(Arc::as_ptr(ours), template)
                && std::ptr::addr_eq(Arc::as_ptr(theirs), encoder)
        })
    }
}

impl std::fmt::Debug for PromptMaker {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PromptMaker")
            .field("compositions", &self.ports.len())
            .field("reasoning", &self.reasoning)
            .field("measures", &self.measures)
            .finish()
    }
}

/// **The prompt makers of one server, by the name a request's `model` field gives** (empty: every prompt is made on
/// the loop, as before).
#[derive(Clone, Default)]
pub struct PromptMakers(Arc<[(String, Arc<PromptMaker>)]>);

impl PromptMakers {
    /// No maker: the loop makes every prompt.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// One maker a served name; a name written twice keeps its first.
    #[must_use]
    pub fn of(makers: Vec<(String, PromptMaker)>) -> Self {
        let mut named: Vec<(String, Arc<PromptMaker>)> = Vec::with_capacity(makers.len());
        for (name, maker) in makers {
            if named.iter().all(|(known, _)| *known != name) {
                named.push((name, Arc::new(maker)));
            }
        }
        Self(named.into())
    }

    /// Whether a model here reads pictures.
    pub(crate) fn read_pictures(&self) -> bool {
        self.0.iter().any(|(_, maker)| maker.pictures.is_some())
    }

    /// Whether the maker of `name` measures a prompt's stable prefix ahead of the loop; `None` for a name no maker
    /// serves.
    #[must_use]
    pub fn measures(&self, name: &str) -> Option<bool> {
        self.named(name).map(|maker| maker.measures)
    }

    fn named(&self, name: &str) -> Option<&Arc<PromptMaker>> {
        self.0
            .iter()
            .find(|(known, _)| known == name)
            .map(|(_, maker)| maker)
    }
}

impl std::fmt::Debug for PromptMakers {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_list()
            .entries(self.0.iter().map(|(name, _)| name))
            .finish()
    }
}

/// **The prompt a gatherer made for one request**: the maker that made it (its identity) and the prompt, kept as
/// the loop keeps one it made ([`KeptPrompt`]), its stable prefix measured where its maker can read one.
#[derive(Debug)]
pub(crate) struct GatheredPrompt {
    maker: Arc<PromptMaker>,
    kept: Arc<KeptPrompt>,
    /// Whether the stable prefix was measured to its end: no measurement where the maker reads none, and none where
    /// the template's wall clock cut it.
    measured: bool,
    /// What measuring the stable prefix met instead of a figure, for the loop to say where it reads the figure; never
    /// a wall clock's cut.
    notes: Vec<StableNote>,
}

impl GatheredPrompt {
    /// Whether this prompt was made by `template` and `encoder` (or a pair its maker declared the same) under
    /// `preprocessing`.
    pub(crate) fn made_by(
        &self,
        template: &dyn ChatTemplateRenderer,
        encoder: &dyn PromptEncoder,
        preprocessing: &PreprocessingVersions,
    ) -> bool {
        self.maker.serves(template, encoder) && self.kept.preprocessing == *preprocessing
    }

    /// [`Self::made_by`], and under the reasoning span `reasoning`.
    pub(crate) fn made_for(
        &self,
        template: &dyn ChatTemplateRenderer,
        encoder: &dyn PromptEncoder,
        preprocessing: &PreprocessingVersions,
        reasoning: &ReasoningSpan,
    ) -> bool {
        self.made_by(template, encoder, preprocessing) && self.kept.reasoning == *reasoning
    }

    /// The prompt, as the loop keeps one.
    pub(crate) const fn kept(&self) -> &Arc<KeptPrompt> {
        &self.kept
    }

    /// Whether the stable prefix was measured to its end, so a preparation that reads it takes this figure.
    pub(crate) const fn measured(&self) -> bool {
        self.measured
    }

    /// What measuring the stable prefix met instead of a figure.
    pub(crate) fn notes(&self) -> &[StableNote] {
        &self.notes
    }
}

/// Whether `refusal` is the template sandbox's wall clock: an outcome of the load the rendering met, not of the
/// conversation.
fn cut_by_the_clock(refusal: &ServingRefusal) -> bool {
    let (ServingRefusal::ChatTemplateRefusedTheConversation(template)
    | ServingRefusal::ChatTemplateNotRenderable(template)) = refusal
    else {
        return false;
    };
    matches!(
        &**template,
        tenta_templates::TemplateRefusal::Processor(processor)
            if matches!(**processor, tenta_processors::ProcessorRefusal::SandboxDeadlineExceeded { .. })
    )
}

/// The bytes a made prompt keeps until the loop takes its request: its tokens and the record around them.
fn kept_bytes(tokens: usize) -> u64 {
    let bytes = tokens
        .saturating_mul(std::mem::size_of::<u32>())
        .saturating_add(std::mem::size_of::<KeptPrompt>() + std::mem::size_of::<GatheredPrompt>());
    u64::try_from(bytes).unwrap_or(u64::MAX)
}

/// **Reads `request`'s pictures ahead of the loop** ([`crate::pictures`]), where its model has a tower and the maker's
/// verifier takes its bearer. It waits for the pictures' room until `closing`, so no permit is held here.
pub(crate) fn read_pictures_ahead(
    request: &ServingRequest,
    makers: &PromptMakers,
    closing: &std::sync::atomic::AtomicBool,
) {
    let maker = makers.named(request.model());
    let Some((reader, maker)) = maker.and_then(|maker| Some((maker.pictures.as_ref()?, maker)))
    else {
        return;
    };
    if maker.verifier.verify(request.credential()).is_some() {
        reader.read_ahead(request, closing);
    }
}

/// **Makes `request`'s prompt ahead of the loop, where its model has a maker** (on the gatherer, once its JSON was
/// read): a generation request with no image whose bearer the maker's verifier takes, rendered and encoded by
/// [`crate::entry::make_prompt`], the function the loop's own preparation calls, its kept tokens charged to `budget`.
/// A request this does not make for, whose making refuses or whose prompt the budget cannot hold is handed back
/// untouched, and the loop makes its prompt (and gives its refusal) as before. The hold is given back when the loop
/// takes the request.
pub(crate) fn make_ahead(
    request: ServingRequest,
    makers: &PromptMakers,
    budget: &GatheredBytes,
) -> (ServingRequest, Option<ByteHold>) {
    if request.service() != ServiceClass::Generation
        || request.turns().iter().any(|turn| !turn.images.is_empty())
    {
        return (request, None);
    }
    let Some(maker) = makers.named(request.model()) else {
        return (request, None);
    };
    if maker.verifier.verify(request.credential()).is_none() {
        return (request, None);
    }
    let Some((template, encoder)) = maker.ports.first() else {
        return (request, None);
    };
    let mut notes = Vec::new();
    let Ok(made) = crate::entry::make_prompt(
        template.as_ref(),
        encoder.as_ref(),
        &maker.reasoning,
        &request,
        maker.measures,
        &mut |note| notes.push(note),
    ) else {
        return (request, None);
    };
    let Some(hold) = budget.reserve(kept_bytes(made.tokens.len())) else {
        return (request, None);
    };
    let cut = notes.iter().any(|note| match note {
        StableNote::FollowingUserTurn(refusal) | StableNote::NotMeasured(refusal) => {
            cut_by_the_clock(refusal)
        }
    });
    let kept = KeptPrompt {
        preprocessing: PreprocessingVersions {
            template: template.template_version(),
            tokenizer: encoder.tokenizer_version(),
        },
        reasoning: maker.reasoning.clone(),
        tokens: made.tokens,
        reasoning_open: made.reasoning_open,
        stable_prefix_tokens: made.stable_prefix_tokens.filter(|_| !cut),
        tokenize_wall: made.encoded,
    };
    let gathered = GatheredPrompt {
        maker: Arc::clone(maker),
        kept: Arc::new(kept),
        measured: maker.measures && !cut,
        notes: if cut { Vec::new() } else { notes },
    };
    (request.with_gathered_prompt(gathered), Some(hold))
}
