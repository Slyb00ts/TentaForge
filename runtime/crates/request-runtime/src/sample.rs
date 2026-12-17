// =============================================================================
// File: sample.rs
// Description: Step 19's two doors: the step's logits entering the flow as data, and the token the
//              ordered output transforms of chapter 21 selected from them leaving it.
// Example: let selection = transforms.apply(input, &mut logits)?;
// =============================================================================

//! Chapter 38.1's step 19 is *"constraint processing and sampling"*, and chapter 21 fixes what that
//! means: an ordered pipeline of logit processors ending in a selection. `TF-P02-022` built that
//! pipeline. Until this module existed nothing could hand it a logit, because
//! [`crate::stub::FlowBackend`] answered in finished tokens and a token is what the pipeline is for
//! producing.
//!
//! ## Why the transforms are a trait here and not a call
//!
//! `tenta-processors` and `tenta-structured-output` **depend on this crate** — the vocabulary
//! token, the canonical encoder and the streaming detokenizer are here. A call from this crate into
//! theirs would be a dependency cycle, so the direction is inverted: the flow owns the *contract*
//! for step 19 ([`OutputTransformStep`]) and the transform layer implements it.
//!
//! That inversion is also what chapter 38's invariant asks for from the other side. The backend
//! answers with [`StepLogits`] and learns nothing about temperature, constraints or selection; the
//! transform layer decides and learns nothing about commits, outboxes or leases. The flow is the
//! only place the two meet.
//!
//! ## What this module does not decide
//!
//! It does not say what a legal logit is, what the order of the transforms is, or which selection
//! methods exist. Those are `TF-P02-022`'s and restating any of them here would be the second
//! definition this tree keeps paying for. [`StepLogits`] checks a *shape* — how many numbers there
//! are — and nothing else.

use crate::error::{StepCommitRefusal, StepCommitResult};
use std::fmt;
use tenta_core_types::RequestId;

/// One position's logits, as they cross the flow boundary.
///
/// A carrier, deliberately. The only rule it enforces is that there is one number per token of the
/// vocabulary and at least one token, because that is the shape the flow itself depends on when it
/// checks that a selected token is inside the vector. Whether a particular value is a legal logit —
/// finite, or negative infinity for a token some stage suppressed — is the transform layer's rule
/// and is checked there.
#[derive(Clone, Debug, PartialEq)]
pub struct StepLogits {
    /// How many tokens the vector covers, fixed when it was accepted.
    ///
    /// Kept rather than derived from the length on every read, so that there is no conversion that
    /// could need a fallback: `of` refused a length a token identifier cannot name, and `replace`
    /// refuses a change of length, so this number is the length for the value's whole life.
    vocabulary: u32,
    values: Vec<f32>,
    /// The row's device pick when the row itself never crossed ([`Self::peak_only`]).
    pick: Option<RowPick>,
    /// The row's device-drawn token when the row itself never crossed ([`Self::sampled_only`]).
    sampled: Option<SampledRowPick>,
}

/// **What a device's sampled pick of one row holds** (ABI 45 group 42): the token the device drew
/// from the row under a request's [`DeviceDraw`] at generator counter `counter`, how many tokens
/// carried a weight above zero, and which of its draws was kept. The draw is
/// `tenta_device::plugin::repr::SampledPickRepr::of_row`'s, the one definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampledRowPick {
    /// The token, or `u32::MAX` for a row holding a `NaN`, positive infinity or no number.
    pub token: u32,
    /// How many tokens carried a weight above zero.
    pub candidates: u32,
    /// Which draw was kept, from one.
    pub draws: u32,
    /// The generator counter the token was drawn at: the generation position it answers.
    pub counter: u64,
}

impl SampledRowPick {
    /// The token a row with a `NaN`, positive infinity or no number in it carries.
    pub const NONE_TOKEN: u32 = u32::MAX;
}

/// **A request's draw on the device** (ABI 45 group 42): the temperature, the nucleus mass, the
/// top-k bound (zero for none), the model's final logit soft-cap (ABI 71; zero for none) and the
/// seed a program that declares it selects with ([`OutputTransformStep::device_draw`]). A step may
/// then be answered with the device's sampled pick ([`StepLogits::sampled_only`]) and no row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceDraw {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    /// The model's soft-cap, never a request's: every pick reads its row through it.
    pub soft_cap: f32,
    pub seed: u64,
}

/// What a device's greedy pick of one row holds (ADR-0063): the lowest token carrying the row's
/// largest value, that value, and how many tokens are above negative infinity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowPick {
    /// The token, or `u32::MAX` for a row with no number in it.
    pub token: u32,
    /// How many logits are above negative infinity.
    pub candidates: u32,
    /// The largest value.
    pub value: f32,
}

impl RowPick {
    /// The token a row with no number in it carries.
    pub const NONE_TOKEN: u32 = u32::MAX;

    /// **The token the pick chooses, if any**: `None` for a row with no number and for a row with no candidate above
    /// negative infinity (its token names a word at negative infinity), as `GreedyPickRepr::chosen` answers.
    #[must_use]
    pub const fn chosen(&self) -> Option<u32> {
        if self.token == Self::NONE_TOKEN || self.candidates == 0 {
            None
        } else {
            Some(self.token)
        }
    }
}

impl StepLogits {
    /// Takes one position's logit vector.
    ///
    /// An empty vector is refused: a step with no token to choose between has no answer, and
    /// answering it with token zero would be a default where a refusal is required.
    pub fn of(values: Vec<f32>) -> StepCommitResult<Self> {
        let vocabulary = Self::vocabulary_for(values.len())?;
        Ok(Self {
            vocabulary,
            values,
            pick: None,
            sampled: None,
        })
    }

    /// The two shape rules of [`Self::of`], over a length rather than over a vector.
    ///
    /// Split out because the second one cannot be reached through `of` in this process: refusing it
    /// takes a vector of more than `u32::MAX` floats, which is sixteen gigabytes of allocation for
    /// one assertion. Over the length it is the same branch, taken by the same call, and a test can
    /// actually run it.
    pub(crate) fn vocabulary_for(len: usize) -> StepCommitResult<u32> {
        if len == 0 {
            return Err(StepCommitRefusal::BackendAnswerRefused {
                reason: "offers a logit vector with no tokens in it",
            });
        }
        u32::try_from(len).map_err(|_| StepCommitRefusal::BackendAnswerRefused {
            reason: "offers more logits than a token identifier can name",
        })
    }

    /// A step whose row did not cross: only the device's pick of it (ADR-0063). It holds no
    /// values, so a transform that reads them finds none and refuses; only a program that declared
    /// [`OutputTransformStep::selects_row_argmax`] is handed one.
    pub fn peak_only(vocabulary: u32, pick: RowPick) -> StepCommitResult<Self> {
        if vocabulary == 0 {
            return Err(StepCommitRefusal::BackendAnswerRefused {
                reason: "offers a logit vector with no tokens in it",
            });
        }
        Ok(Self {
            vocabulary,
            values: Vec::new(),
            pick: Some(pick),
            sampled: None,
        })
    }

    /// **A step whose row did not cross: only the device's sampled pick of it** (ABI 45 group 42).
    /// It holds no values; only a program that declared [`OutputTransformStep::device_draw`] is
    /// handed one.
    pub fn sampled_only(vocabulary: u32, sampled: SampledRowPick) -> StepCommitResult<Self> {
        if vocabulary == 0 {
            return Err(StepCommitRefusal::BackendAnswerRefused {
                reason: "offers a logit vector with no tokens in it",
            });
        }
        Ok(Self {
            vocabulary,
            values: Vec::new(),
            pick: None,
            sampled: Some(sampled),
        })
    }

    /// The device's sampled pick, when this step holds one and no row.
    #[must_use]
    pub const fn sampled(&self) -> Option<SampledRowPick> {
        self.sampled
    }

    /// **Whether `token` is suppressed in this step** (its logit negative infinity), refusing a
    /// token outside the vector. A sampled pick's own token carried a weight above zero, so it is
    /// a number and not suppressed.
    pub fn suppresses(&self, token: u32) -> StepCommitResult<bool> {
        if let Some(sampled) = self.sampled
            && sampled.token == token
            && token != SampledRowPick::NONE_TOKEN
        {
            return Ok(false);
        }
        Ok(self.of_token(token)? == f32::NEG_INFINITY)
    }

    /// The device's pick, when this step holds a pick and no row.
    #[must_use]
    pub const fn pick(&self) -> Option<RowPick> {
        self.pick
    }

    /// How many tokens this vector covers.
    #[must_use]
    pub const fn vocabulary(&self) -> u32 {
        self.vocabulary
    }

    /// The values, in token order.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// The logit of one token, refusing one outside the vector.
    pub fn of_token(&self, token: u32) -> StepCommitResult<f32> {
        // a step answered with the device's pick holds one logit: its peak's
        if let Some(pick) = self.pick
            && pick.token == token
            && token != RowPick::NONE_TOKEN
        {
            return Ok(pick.value);
        }
        self.values.get(token as usize).copied().ok_or(
            StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "names a token the step's logits do not hold",
            },
        )
    }

    /// Writes the transformed values back, refusing a change of length.
    ///
    /// A transform that returned a different number of logits changed the vocabulary underneath the
    /// step, and the token identifiers on either side of it would no longer mean the same thing.
    pub fn replace(&mut self, values: Vec<f32>) -> StepCommitResult<()> {
        if values.len() != self.values.len() {
            return Err(StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "returned a different number of logits than the step gave it",
            });
        }
        self.values = values;
        Ok(())
    }

    /// Hands the row to a transform and takes the transformed row back, copying neither.
    ///
    /// Step 19's transform layer works on an owned vector — `tenta_processors::Logits` owns one,
    /// and `TF-P02-030`'s open duplication is why there are two types for one row — so until
    /// 2026-08-26 the sampled program copied the row out of here with `to_vec`, transformed the
    /// copy, and copied it back through [`Self::replace`]. Each copy is a vocabulary-sized
    /// allocation and a megabyte of `memcpy` at `qwen38-27b-Q4_K_M`, per decoded token, and
    /// neither of them defended anything: the flow builds a fresh value of this type for every
    /// position and reads nothing out of this one between handing it to the transform and reading
    /// the transformed row back. So the vector **moves** in and out instead.
    ///
    /// The length rule is [`Self::replace`]'s and is applied by the same comparison: a transform
    /// that answered with a different number of logits changed the vocabulary underneath the step,
    /// and the token identifiers on either side of it would no longer mean the same thing.
    ///
    /// **A transform that refuses keeps the row it was given.** For the length of the call this
    /// value holds no values, so a refused step answers [`Self::of_token`] with a refusal and
    /// refuses every [`Self::replace`] — which is what a value that no longer holds its row has to
    /// do, and is why the row is handed over inside a call rather than by a `take` and a `put` a
    /// caller could forget to pair. Nothing observes that state on the serving path:
    /// `RequestFlow::sample_positions` builds the value it passes here as a local of one loop
    /// iteration and drops it on the refusal that comes back out.
    pub fn transform<T>(
        &mut self,
        transform: impl FnOnce(Vec<f32>) -> StepCommitResult<(Vec<f32>, T)>,
    ) -> StepCommitResult<T> {
        let lent = self.values.len();
        let (values, answer) = transform(std::mem::take(&mut self.values))?;
        if values.len() != lent {
            return Err(StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "returned a different number of logits than the step gave it",
            });
        }
        self.values = values;
        Ok(answer)
    }

    /// The values, consumed.
    #[must_use]
    pub fn into_values(self) -> Vec<f32> {
        self.values
    }
}

/// What step 19 is given besides the logits.
///
/// Three slices rather than one history, so that a step decides from exactly what has happened and
/// nothing is copied to say it: the prompt, what previous steps committed, and what this step has
/// already selected ahead of the position being decided. A transform layer that needs them
/// contiguous joins them; the flow does not join them speculatively for one that does not.
#[derive(Clone, Copy, Debug)]
pub struct SelectionInput<'step> {
    request: RequestId,
    position: u64,
    prompt: &'step [u32],
    generated: &'step [u32],
    pending: &'step [u32],
}

impl<'step> SelectionInput<'step> {
    #[must_use]
    pub const fn new(
        request: RequestId,
        position: u64,
        prompt: &'step [u32],
        generated: &'step [u32],
        pending: &'step [u32],
    ) -> Self {
        Self {
            request,
            position,
            prompt,
            generated,
            pending,
        }
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    /// Which position of the generation is being decided.
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    /// The prompt, in order.
    #[must_use]
    pub const fn prompt(&self) -> &'step [u32] {
        self.prompt
    }

    /// The tokens previous steps committed, in order.
    #[must_use]
    pub const fn generated(&self) -> &'step [u32] {
        self.generated
    }

    /// The tokens this step has already selected, ahead of this position and not yet committed.
    #[must_use]
    pub const fn pending(&self) -> &'step [u32] {
        self.pending
    }
}

/// What step 19 decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenSelection {
    token: u32,
    candidates: u32,
}

impl TokenSelection {
    /// The token, and how many candidates survived every narrowing stage to be drawn from.
    ///
    /// A selection out of no candidates is refused rather than recorded: every stage having
    /// rejected every token is a result, and picking one anyway would publish a token the
    /// constraints denied.
    pub fn of(token: u32, candidates: u32) -> StepCommitResult<Self> {
        if candidates == 0 {
            return Err(StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "reports no surviving candidate, so there was nothing to select from",
            });
        }
        Ok(Self { token, candidates })
    }

    #[must_use]
    pub const fn token(self) -> u32 {
        self.token
    }

    /// How many candidates survived every narrowing stage.
    #[must_use]
    pub const fn candidates(self) -> u32 {
        self.candidates
    }
}

impl fmt::Display for TokenSelection {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "token {} out of {} candidates",
            self.token, self.candidates
        )
    }
}

/// Step 19, as the flow sees it.
///
/// One method, because there is one thing the flow needs: the ordered output transforms of chapter
/// 21 applied to this step's logits, and the token they selected. The order of those transforms,
/// which of them a request carries, and how a token is drawn are all the implementor's — this crate
/// has no sampler and no default, so a request whose transform configuration cannot be built has no
/// step 19 to run rather than a greedy one to fall back to.
///
/// `apply` takes the logits by `&mut` and is expected to leave the transformed values in them. The
/// flow reads them afterwards: it refuses a token every stage suppressed, and
/// [`crate::RequestFlow::last_sampling`] is how a caller sees what the step did to the numbers
/// rather than being told that it ran.
pub trait OutputTransformStep: fmt::Debug {
    /// Whether this program's whole selection is the row's largest logit, the lowest token among
    /// equals, and nothing reads the row (ADR-0063): then the step may be answered with the
    /// device's pick ([`StepLogits::peak_only`]) and no row. A program that reads the values and is
    /// handed a pick refuses.
    fn selects_row_argmax(&self) -> bool {
        false
    }

    /// **The draw this program's whole selection is on the device** (ABI 45 group 42), when it is
    /// one: then the step may be answered with the device's sampled pick
    /// ([`StepLogits::sampled_only`]) and no row, and the program answers that pick's token.
    fn device_draw(&self) -> Option<DeviceDraw> {
        None
    }

    /// **The model's final logit soft-cap this program reads its rows through** (ABI 71), zero for none: a copy of the
    /// program built for the same request (speculation's shadow) is built with it.
    fn soft_cap(&self) -> f32 {
        0.0
    }

    /// Applies the ordered output transforms to `logits` in place and selects one token.
    fn apply(
        &mut self,
        input: SelectionInput<'_>,
        logits: &mut StepLogits,
    ) -> StepCommitResult<TokenSelection>;
}

/// What one selection of step 19 left behind.
///
/// The transformed logits, not the original ones: the flow moves the vector it handed to the
/// transforms into this record rather than copying it, so keeping the evidence costs no copy on the
/// hot path. What the backend produced is still obtainable — it is a function of the request and
/// the position, and [`crate::stub::FlowBackend::logits`] is where it comes from.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingRecord {
    position: u64,
    transformed: StepLogits,
    selection: TokenSelection,
}

impl SamplingRecord {
    #[must_use]
    pub const fn new(position: u64, transformed: StepLogits, selection: TokenSelection) -> Self {
        Self {
            position,
            transformed,
            selection,
        }
    }

    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    /// The logits as the transforms left them.
    #[must_use]
    pub const fn transformed(&self) -> &StepLogits {
        &self.transformed
    }

    #[must_use]
    pub const fn selection(&self) -> TokenSelection {
        self.selection
    }

    /// **The logits, consumed — the record taken apart so its row can be given back.**
    ///
    /// A step's row is a vocabulary-wide vector: 128 KiB on `bielik-7b` and 970 KiB on
    /// `qwen38-27b`. Until 2026-09-23 the flow dropped it when the next step cleared the record,
    /// and the layer that produced it then allocated and zero-filled a fresh one for the next step
    /// — measured at 149 µs a dispatch of eight `qwen38-27b` rows, the largest single item left on
    /// the ABI path's critical path (`evidence/TF-P02-029/stage3-h2-2026-09-23.md` §6). This is
    /// how the vector leaves the record instead of being dropped inside it; see
    /// [`crate::stub::FlowBackend::recycle_row`], which is where it goes.
    #[must_use]
    pub fn into_transformed(self) -> StepLogits {
        self.transformed
    }
}
