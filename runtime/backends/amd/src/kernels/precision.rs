// =============================================================================
// File: precision.rs
// Description: What one model computes in — exact, or the FP8 modes of TF-P02-095 — as its
//              compute-precision plan asked (ABI 22, ADR-0050), and the developer variables that
//              still beat it.
// Example: let precision = ModelPrecision::resolve(Planned::NATIVE)?;
// =============================================================================

//! **The precision is the model's, received over the Plugin ABI, not a process setting.**
//!
//! TF-P02-095 built three lossy modes on the hybrid engine: the W4A8 prompt product (E4M3
//! activations under a token's scale, the E4M3 prompt attention and 2,048-row passes; S14, S16–S18),
//! the MXFP4 head with an exact BF16 rerank and, at its second level, an E4M3 exchange of a pair's
//! verify passes (S19, S20), and the FP8 key and value cache (S14). S21 made them a start-up choice
//! the host handed this crate once a process; ABI 22's group 24 (ADR-0050) carries it as each
//! model's compute-precision plan instead, so a worker-hosted backend receives it and several models
//! of one process may differ. A load's plan resolves to one [`ModelPrecision`]
//! (`plugin::precision`), which the load hands every engine it cuts; an engine reads its own copy and
//! nothing process-wide.
//!
//! A plan is the only road to a lossy part: no process-wide switch beats it.

use std::cell::Cell;
use std::io;

use crate::kernels::catalogue::CacheStreams;

/// **The prompt pass's products.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptPrecision {
    /// The checkpoint's own arithmetic: MXFP4 activations.
    Exact,
    /// MXFP4 weights by E4M3 activations under a token's scale, and the E4M3 prompt attention
    /// (TF-P02-095 S14, S17, S18).
    Fp8,
}

/// **The verify and step passes' vocabulary head and exchange.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodePrecision {
    /// The BF16 head and an `f32` exchange.
    Exact,
    /// The head read from its MXFP4 copy, each slice's sixteen largest logits recomputed on the
    /// BF16 head and every other logit masked (TF-P02-095 S19/S20, level 1).
    Fp8,
    /// [`Self::Fp8`], and a tensor-parallel pair's verify partials cross the bus as E4M3 (level 2).
    Fp8Exchange,
}

impl DecodePrecision {
    /// The mode's level: 0 exact, 1 the MXFP4 head, 2 also the E4M3 exchange.
    #[must_use]
    pub const fn level(self) -> u32 {
        match self {
            Self::Exact => 0,
            Self::Fp8 => 1,
            Self::Fp8Exchange => 2,
        }
    }

    /// The mode a level names.
    #[must_use]
    pub const fn of_level(level: u32) -> Self {
        match level {
            0 => Self::Exact,
            1 => Self::Fp8,
            _ => Self::Fp8Exchange,
        }
    }
}

/// **The step and verify passes' MXFP4 products' activations** (ADR-0050 role `decode-activation`,
/// TF-P02-104): the checkpoint's own MXFP4 blocks, or each token's row rounded to E4M3 under one
/// `f32` scale `max |x| / 448` before the product reads it (the W4A8 decode numerics vLLM's Quark
/// MXFP4 road runs, emulated on the exact half-precision products: `Fp8QuantizeHalf` in place of
/// every `MxQuantizeHalf` of a pass whose rows are not prompt rows). A prompt row keeps the prompt
/// part's arithmetic, so a token is a prompt token or a decode token, never both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeActivation {
    /// MXFP4 activations, as the checkpoint declares.
    Exact,
    /// E4M3 activations under a token's scale.
    Fp8,
}

/// **What a tensor group's partials cross the bus as** (ADR-0050 role `tensor-parallel-exchange`,
/// TF-P02-104): BF16 — every partial rounded to BF16 (ties to even, every NaN `0x7fc0`) where it is
/// written for the other cards and where this card's own is read for the sum, the leaves summed in
/// `f32` by the rank tree — the default of every group size since the owner decisions of
/// 2026-11-08, as NVIDIA's; or the exact `f32` rows. Every pass of the E4M3 exchange's mode keeps
/// `f32` rows wherever it does not send E4M3 ([`ModelPrecision::exchange_bf16_runs_on`]); the dense
/// engine's groups exchange `f32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GroupExchange {
    Bf16,
    F32,
}

/// **Which planned parts were required**: a part a plan required is one the engine either
/// computes or refuses at open, while a preferred part may fall back to the exact path, saying why
/// on the effective plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Demands {
    /// The FP8 prompt products were required.
    pub prompt: bool,
    /// The FP8 decode head was required.
    pub decode: bool,
    /// The FP8 cache was required (a written `--kv-cache fp8`).
    pub cache: bool,
}

/// **Muse Glimmer's per-token eight-bit activations** (`tenta_quant::token_int8`, ADR-0050 amendment of 2026-12-19): the
/// plan's `INT8` word on `prompt-activation` (a prompt word's products) and on `decode-activation` (a decode or verify
/// word's), each its pass's alone. Every other model answers neither.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TokenInt8 {
    /// A prompt word's products read eight-bit activations.
    pub prompt: bool,
    /// A decode or verify word's products read eight-bit activations.
    pub decode: bool,
}

impl TokenInt8 {
    /// Neither pass: the exact products.
    pub const NONE: Self = Self {
        prompt: false,
        decode: false,
    };

    /// Whether either pass reads eight-bit activations.
    #[must_use]
    pub const fn any(self) -> bool {
        self.prompt || self.decode
    }
}

/// **What a plan asked of this backend**, before the developer variables have their say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Planned {
    pub prompt: PromptPrecision,
    pub decode: DecodePrecision,
    /// The step and verify passes' MXFP4 products' activations.
    pub decode_activation: DecodeActivation,
    pub cache: CacheStreams,
    /// The rows of a prompt pass the plan named; `None` for the default of its prompt part.
    pub pass: Option<usize>,
    pub demands: Demands,
    /// **The group size the plan's `tensor-parallel-exchange` row names** (`parameters[1]`, ADR-0049
    /// S24-9): zero for any number, which a pair's E4M3 profile answers alone.
    pub exchange_participants: u64,
    /// What the partials cross as outside the E4M3 exchange's passes.
    pub exchange: GroupExchange,
    /// **Whether a pass of one decode row runs its own product** (plan role 23 `lone-decode-row`, the owner's
    /// exception of 2026-12-05, ADR-0050 amendments of 2026-12-05 and 2026-12-07): named by the plan.
    pub lone_decode_row: bool,
    /// **Whether a prompt's delta rule runs over split bfloat16 halves** (plan role 25 `delta-rule-product`, ADR-0050
    /// amendment of 2026-12-10): named by the plan.
    pub delta_split: bool,
    /// **Muse Glimmer's per-token eight-bit activations** ([`TokenInt8`]): named by the plan's activation roles.
    pub token_int8: TokenInt8,
}

impl Planned {
    /// The native path, as a load without a plan computes it.
    pub const NATIVE: Self = Self {
        prompt: PromptPrecision::Exact,
        decode: DecodePrecision::Exact,
        decode_activation: DecodeActivation::Exact,
        cache: CacheStreams::HALF,
        pass: None,
        demands: Demands {
            prompt: false,
            decode: false,
            cache: false,
        },
        exchange_participants: 0,
        exchange: GroupExchange::Bf16,
        lone_decode_row: false,
        delta_split: false,
        token_int8: TokenInt8::NONE,
    };
}

/// **What one model computes in**: its plan with the developer variables applied, one value a
/// model, copied into every engine its load cuts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelPrecision {
    pub prompt: PromptPrecision,
    pub decode: DecodePrecision,
    /// The step and verify passes' MXFP4 products' activations ([`DecodeActivation`]).
    pub decode_activation: DecodeActivation,
    pub cache: CacheStreams,
    /// The rows one prompt pass of a causal model is cut for.
    pub pass: usize,
    pub(crate) demands: Demands,
    /// The group size the plan's exchange row names, zero for any ([`Planned`]).
    pub(crate) exchange_participants: u64,
    /// What a pair's partials cross as outside the E4M3 exchange's passes ([`GroupExchange`]).
    pub(crate) exchange: GroupExchange,
    /// **Whether a pass of one decode row runs its own product** ([`Planned::lone_decode_row`]): the dense engine of a
    /// model whole on its card reads it at its cut; every other pass keeps the tile.
    pub lone_decode_row: bool,
    /// **Whether a prompt's delta rule runs over split bfloat16 halves** ([`Planned::delta_split`]): the mixed engine
    /// reads it at its cut and runs `DeltaSplit` where it would run `DeltaChunked`.
    pub delta_split: bool,
    /// **Muse Glimmer's per-token eight-bit activations** ([`Planned::token_int8`]): the Gemma 4 road's engine reads it as
    /// it is made and answers what it runs (a plane off the trained grid runs the exact products).
    pub token_int8: TokenInt8,
}

impl ModelPrecision {
    /// The exact path at the exact pass, with no variable read: what every frozen identity of this
    /// tree was measured on, and what a test that cuts an engine by hand cuts.
    pub const EXACT: Self = Self {
        prompt: PromptPrecision::Exact,
        decode: DecodePrecision::Exact,
        decode_activation: DecodeActivation::Exact,
        cache: CacheStreams::HALF,
        pass: crate::kernels::working::CHUNK_TOKENS,
        demands: Demands {
            prompt: false,
            decode: false,
            cache: false,
        },
        exchange_participants: 0,
        exchange: GroupExchange::F32,
        lone_decode_row: false,
        delta_split: false,
        token_int8: TokenInt8::NONE,
    };

    /// **What `planned` computes**: its parts, and the pass the plan named or the default of its
    /// prompt part.
    ///
    /// # Errors
    ///
    /// None today; the shape is the one every load's precision passes through.
    pub(crate) fn resolve(planned: Planned) -> io::Result<Self> {
        Ok(Self {
            prompt: planned.prompt,
            decode: planned.decode,
            decode_activation: planned.decode_activation,
            cache: planned.cache,
            pass: planned
                .pass
                .unwrap_or_else(|| default_chunk(planned.prompt)),
            demands: planned.demands,
            exchange_participants: planned.exchange_participants,
            exchange: planned.exchange,
            lone_decode_row: planned.lone_decode_row,
            delta_split: planned.delta_split,
            token_int8: planned.token_int8,
        })
    }

    /// The native path: what a load without a plan computes.
    ///
    /// # Errors
    ///
    /// As [`Self::resolve`].
    pub fn native() -> io::Result<Self> {
        Self::resolve(Planned::NATIVE)
    }

    /// The level of this model's decode part (0 exact, 1 the MXFP4 head, 2 also the E4M3 exchange).
    #[must_use]
    pub const fn decode_level(&self) -> u32 {
        self.decode.level()
    }

    /// **Whether a tensor group of `ranks` cards sends its verify partials as E4M3** (the decode
    /// part's level two; ADR-0049 S24-9): the group whose size the plan's exchange row names, or —
    /// for a row for any number (`parameters[1]` zero, the one `--precision auto` sends) — a pair
    /// alone, as S19 measured it: each group size is its own lossy profile.
    #[must_use]
    pub const fn exchange_runs_on(&self, ranks: usize) -> bool {
        self.decode_level() >= 2
            && ((self.exchange_participants == 0 && ranks == 2)
                || self.exchange_participants == ranks as u64)
    }

    /// **Whether a tensor group of `ranks` cards sends its partials as BF16** (TF-P02-104, owner
    /// decision of 2026-11-08: every group size): a group whose plan asks for the BF16 wire (the
    /// default) and does not send its verify partials as E4M3; every card sums the rank tree over
    /// the BF16 leaves in `f32`. Under the E4M3 exchange's mode the passes it does not compress keep
    /// their `f32` rows, as they always have.
    #[must_use]
    pub const fn exchange_bf16_runs_on(&self, ranks: usize) -> bool {
        matches!(self.exchange, GroupExchange::Bf16) && ranks >= 2 && !self.exchange_runs_on(ranks)
    }

    /// **Whether a step or verify pass's MXFP4 products read E4M3 activations under a token's
    /// scale** (the `decode-activation` FP8 option).
    #[must_use]
    pub fn decode_fp8(&self) -> bool {
        self.decode_activation == DecodeActivation::Fp8
    }

    /// Whether the prompt pass multiplies by E4M3 activations.
    #[must_use]
    pub fn w4a8(&self) -> bool {
        self.prompt == PromptPrecision::Fp8
    }

    /// **Whether an engine that cannot compute the FP8 prompt products must refuse**: the plan
    /// required them.
    #[must_use]
    pub const fn prompt_demanded(&self) -> bool {
        self.demands.prompt
    }

    /// **Whether an engine that cannot hold the FP8 cache must refuse**: the plan required it.
    #[must_use]
    pub const fn cache_demanded(&self) -> bool {
        self.demands.cache
    }

    /// **Whether an engine that cannot compute the FP8 decode head must refuse**: the plan required
    /// it.
    #[must_use]
    pub const fn decode_demanded(&self) -> bool {
        self.demands.decode
    }

    /// Whether any part answers differently from the exact path.
    #[must_use]
    pub fn is_lossy(&self) -> bool {
        self.prompt != PromptPrecision::Exact
            || self.decode != DecodePrecision::Exact
            || self.decode_activation != DecodeActivation::Exact
            || self.token_int8.any()
            || self.cache.is_lossy()
    }
}

// ---------------------------------------------------------------------------
// What each engine actually computes, read into its model's effective plan (TF-P02-095 S21, M1).
// ---------------------------------------------------------------------------

/// **What one engine does with one part**: the configured FP8 part, the exact path because none was
/// configured, or the exact path because the engine could not compute the configured one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// The configured FP8 part.
    Fp8,
    /// The FP8 decode head and a pair's E4M3 verify exchange (level 2).
    Fp8Exchange,
    /// The exact path, as configured.
    Exact,
    /// The exact path although an FP8 part was configured, and why.
    FellBack(&'static str),
    /// The decode head waits for a drafter: an engine whose MXFP4 head copy is built when one
    /// attaches. Reported as a fall-back for want of one.
    AwaitingDrafter,
}

/// **One engine's precision**: the model's [`ModelPrecision`] it was cut with, and what it reports
/// it computes of the two parts an engine decides — the prompt products at open, the decode head
/// when a drafter's attach builds its copy. Held by the engine; read by its model's effective plan.
#[derive(Debug)]
pub(crate) struct EngineRecord {
    config: ModelPrecision,
    prompt: Cell<Option<Outcome>>,
    decode: Cell<Option<Outcome>>,
}

impl EngineRecord {
    /// A record of `config` that reports neither part yet.
    #[must_use]
    pub(crate) fn open(config: ModelPrecision) -> Self {
        Self {
            config,
            prompt: Cell::new(None),
            decode: Cell::new(None),
        }
    }

    /// The precision this engine was cut with.
    #[must_use]
    pub(crate) const fn config(&self) -> &ModelPrecision {
        &self.config
    }

    /// Reports what this engine's prompt pass computes; `None` for an engine with no MXFP4
    /// products, which the prompt part does not concern.
    pub(crate) fn prompt(&self, outcome: Option<Outcome>) {
        self.prompt.set(outcome);
    }

    /// Reports what this engine's verify passes' head computes; `None` for an engine that runs
    /// no head.
    pub(crate) fn decode(&self, outcome: Option<Outcome>) {
        self.decode.set(outcome);
    }

    /// The two parts as reported: the prompt products and the decode head.
    #[must_use]
    pub(crate) fn outcomes(&self) -> (Option<Outcome>, Option<Outcome>) {
        (self.prompt.get(), self.decode.get())
    }
}

/// **One part over the engines of one model** (its stages, or a pair's cards): the word for what
/// they compute and, when an engine fell back from the configured FP8 part, the first reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PartReport {
    /// `exact`, `fp8`, `fp8-exchange`, or `mixed` when the engines disagree; `exact` when no
    /// engine reports the part.
    pub word: &'static str,
    /// Why an engine computes the exact path although an FP8 part was configured.
    pub fell_back: Option<&'static str>,
    /// Whether any engine reports the part at all.
    pub reported: bool,
}

pub(crate) fn part_of(outcomes: impl Iterator<Item = Outcome>) -> PartReport {
    let mut word = None;
    let mut fell_back = None;
    for outcome in outcomes {
        let (this, reason) = match outcome {
            Outcome::Fp8 => ("fp8", None),
            Outcome::Fp8Exchange => ("fp8-exchange", None),
            Outcome::Exact => ("exact", None),
            Outcome::FellBack(reason) => ("exact", Some(reason)),
            Outcome::AwaitingDrafter => ("exact", Some("no-drafter")),
        };
        fell_back = fell_back.or(reason);
        word = match word {
            None => Some(this),
            Some(held) if held == this => Some(held),
            Some(_) => Some("mixed"),
        };
    }
    PartReport {
        word: word.unwrap_or("exact"),
        fell_back,
        reported: word.is_some(),
    }
}

/// **What an engine's prompt pass computes, decided at open** (M1): the FP8 products where they
/// were asked for and the engine can run them; where it cannot — its weights stream from disk —
/// a required plan is refused and a preferred one falls back. `None` for an engine with no MXFP4
/// products.
///
/// # Errors
///
/// FP8 prompt products a plan required, on an engine whose weights stream.
pub(crate) fn prompt_outcome(
    requested: bool,
    mxfp4: bool,
    streams: bool,
    demanded: bool,
) -> io::Result<Option<Outcome>> {
    Ok(match (mxfp4, requested, streams) {
        (false, _, _) => None,
        (true, false, _) => Some(Outcome::Exact),
        (true, true, false) => Some(Outcome::Fp8),
        (true, true, true) if demanded => {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "the plan requires FP8 prompt products, and this engine's weights stream from \
                 disk: the FP8 prompt products read resident weights only. Serve it with \
                 --prompt-precision exact, or where its weights fit card and host memory",
            ));
        }
        (true, true, true) => Some(Outcome::FellBack("weights-stream")),
    })
}

/// The prompt pass a precision cuts when the plan names none: 2,048 rows in the FP8
/// prompt mode (TF-P02-095 S17, where its products were measured), the exact path's 256 otherwise.
#[must_use]
pub const fn default_chunk(prompt: PromptPrecision) -> usize {
    match prompt {
        PromptPrecision::Exact => crate::kernels::working::CHUNK_TOKENS,
        PromptPrecision::Fp8 => FP8_PROMPT_PASS,
    }
}

/// The FP8 prompt mode's pass (TF-P02-095 S17).
pub const FP8_PROMPT_PASS: usize = 2_048;

#[cfg(test)]
mod tests {
    use super::*;

    /// **The exact path is what a load without a plan computes**, and its lossy test answers
    /// false.
    #[test]
    fn the_exact_path_is_the_default_and_is_not_lossy() {
        assert!(!ModelPrecision::EXACT.is_lossy());
        assert!(
            ModelPrecision {
                cache: CacheStreams::FP8,
                ..ModelPrecision::EXACT
            }
            .is_lossy()
        );
        assert_eq!(default_chunk(PromptPrecision::Exact), 256);
        assert_eq!(default_chunk(PromptPrecision::Fp8), 2_048);
        assert_eq!(DecodePrecision::Fp8.level(), 1);
        assert_eq!(DecodePrecision::Fp8Exchange.level(), 2);
        assert_eq!(DecodePrecision::of_level(2), DecodePrecision::Fp8Exchange);
    }

    /// **Two models of one process hold two precisions**: the record is the engine's own, so a
    /// second model's plan changes nothing of the first's (the S21 set-once global is gone).
    #[test]
    fn two_records_hold_two_precisions() {
        let fp8 = ModelPrecision {
            prompt: PromptPrecision::Fp8,
            decode: DecodePrecision::Fp8,
            cache: CacheStreams::FP8,
            pass: 2_048,
            ..ModelPrecision::EXACT
        };
        let first = EngineRecord::open(fp8);
        let second = EngineRecord::open(ModelPrecision::EXACT);
        first.prompt(Some(Outcome::Fp8));
        second.prompt(Some(Outcome::Exact));
        assert_eq!(first.config().pass, 2_048);
        assert_eq!(second.config().pass, 256);
        assert_eq!(first.outcomes().0, Some(Outcome::Fp8));
        assert_eq!(second.outcomes().0, Some(Outcome::Exact));
    }

    /// **M1: required FP8 prompt products an engine cannot run are refused at open**; a preferred
    /// one falls back and says why; an engine with no MXFP4 products is not concerned. Removing
    /// the refusal guard fails the first assertion.
    #[test]
    fn a_required_fp8_prompt_on_streamed_weights_is_refused() {
        let refused = prompt_outcome(true, true, true, true).expect_err("demanded and streaming");
        assert_eq!(refused.kind(), io::ErrorKind::Unsupported);
        assert!(
            refused.to_string().contains("--prompt-precision exact"),
            "{refused}"
        );
        assert_eq!(
            prompt_outcome(true, true, true, false).expect("the model's default"),
            Some(Outcome::FellBack("weights-stream"))
        );
        assert_eq!(
            prompt_outcome(true, true, false, true).expect("resident"),
            Some(Outcome::Fp8)
        );
        assert_eq!(
            prompt_outcome(false, true, true, true).expect("exact"),
            Some(Outcome::Exact)
        );
        assert_eq!(
            prompt_outcome(true, false, false, true).expect("dense"),
            None
        );
    }

    /// **The report over engines**: one word when they agree, `mixed` when not, and the first
    /// reason an engine fell back; an engine awaiting a drafter fell back for want of one.
    #[test]
    fn the_report_names_what_the_engines_compute() {
        let report = |outcomes: &[Outcome]| part_of(outcomes.iter().copied());
        assert_eq!(report(&[]).word, "exact");
        assert!(!report(&[]).reported);
        assert_eq!(report(&[Outcome::Fp8, Outcome::Fp8]).word, "fp8");
        assert_eq!(report(&[Outcome::Fp8Exchange]).word, "fp8-exchange");
        let mixed = report(&[Outcome::Fp8, Outcome::FellBack("weights-stream")]);
        assert_eq!(mixed.word, "mixed");
        assert_eq!(mixed.fell_back, Some("weights-stream"));
        let waiting = report(&[Outcome::AwaitingDrafter]);
        assert_eq!(
            (waiting.word, waiting.fell_back),
            ("exact", Some("no-drafter"))
        );
        assert_eq!(report(&[Outcome::Exact]).fell_back, None);
    }
}
