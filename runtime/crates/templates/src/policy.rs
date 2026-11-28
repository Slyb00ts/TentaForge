// =============================================================================
// File: policy.rs
// Description: The BOS/EOS policy and the generation prompt a template declares, both checked so a
//              policy cannot ask for a token it has no spelling for.
// Example: let policy = BosEosPolicy::new(true, false, "<s>", "</s>")?;
// =============================================================================

//! Chapter 20 lists BOS/EOS and generation prompts among what a conversation template covers, and
//! both are places where "nearly right" is worse than an error.
//!
//! **A policy that adds a token it cannot spell is refused.** `add_bos` with an empty BOS string
//! would prepend nothing and report success, and the model would be prompted without the token its
//! training expects. There is no way to build such a policy.
//!
//! **A generation prompt and an end-of-sequence token are mutually exclusive.** A generation prompt
//! means *the assistant turn starts here and the model continues it*; an EOS means *the sequence is
//! over*. Emitting both would tell the model to continue a sequence that has ended, so
//! [`crate::template::ConversationTemplate::render`] appends the generation prompt and skips the
//! EOS. That is the one place the rule lives, and it is stated here because this is where both
//! values are defined.

use crate::error::{TemplateRefusal, TemplateResult};

/// The longest spelling either token may have.
pub const MAX_TOKEN_SPELLING_BYTES: usize = 64;
/// The longest generation prompt a template may declare.
pub const MAX_GENERATION_PROMPT_BYTES: usize = 512;

/// Whether the rendering brackets the body with a begin- and end-of-sequence token, and how those
/// are spelled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BosEosPolicy {
    add_bos: bool,
    add_eos: bool,
    bos: String,
    eos: String,
}

impl BosEosPolicy {
    /// Builds a policy, refusing one that adds a token it has no spelling for.
    ///
    /// A spelling may be given without being added — a template that places `{{ bos_token }}` in
    /// its own body needs the spelling and not the automatic prepend.
    pub fn new(add_bos: bool, add_eos: bool, bos: &str, eos: &str) -> TemplateResult<Self> {
        for spelling in [bos, eos] {
            if spelling.len() > MAX_TOKEN_SPELLING_BYTES {
                return Err(TemplateRefusal::SourceTooLong {
                    bytes: spelling.len() as u64,
                    allowed: MAX_TOKEN_SPELLING_BYTES as u64,
                });
            }
        }
        if add_bos && bos.is_empty() {
            return Err(TemplateRefusal::BosEosPolicyContradiction {
                subject: "a begin-of-sequence token",
            });
        }
        if add_eos && eos.is_empty() {
            return Err(TemplateRefusal::BosEosPolicyContradiction {
                subject: "an end-of-sequence token",
            });
        }
        Ok(Self {
            add_bos,
            add_eos,
            bos: bos.to_owned(),
            eos: eos.to_owned(),
        })
    }

    /// A policy that brackets nothing and spells nothing.
    ///
    /// A named constructor rather than `Default`: which tokens a model expects is model
    /// configuration, and a policy nobody chose is a prompt nobody chose.
    #[must_use]
    pub fn none() -> Self {
        Self {
            add_bos: false,
            add_eos: false,
            bos: String::new(),
            eos: String::new(),
        }
    }

    #[must_use]
    pub const fn add_bos(&self) -> bool {
        self.add_bos
    }

    #[must_use]
    pub const fn add_eos(&self) -> bool {
        self.add_eos
    }

    #[must_use]
    pub fn bos(&self) -> &str {
        &self.bos
    }

    #[must_use]
    pub fn eos(&self) -> &str {
        &self.eos
    }
}

/// The text that opens the turn the model is asked to continue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerationPrompt(String);

impl GenerationPrompt {
    /// Builds a generation prompt, refusing an empty or over-long one.
    ///
    /// Empty is refused because "add the generation prompt" would then be a request that does
    /// nothing while reporting that it did.
    pub fn new(text: &str) -> TemplateResult<Self> {
        if text.is_empty() {
            return Err(TemplateRefusal::MalformedSource {
                at: 0,
                reason: "declares a generation prompt with no text",
            });
        }
        if text.len() > MAX_GENERATION_PROMPT_BYTES {
            return Err(TemplateRefusal::SourceTooLong {
                bytes: text.len() as u64,
                allowed: MAX_GENERATION_PROMPT_BYTES as u64,
            });
        }
        Ok(Self(text.to_owned()))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}
