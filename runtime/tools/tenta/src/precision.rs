// =============================================================================
// File: precision.rs
// Description: The start-up precision options of `tenta serve` and `tenta run`, and their resolution
//              against the model's own declared default.
// Example: let resolved = precision::resolve(&options, &[profile], true)?;
// =============================================================================

//! **Exact or FP8 is a start-up option, and by default it follows from the model** (TF-P02-095
//! S21).
//!
//! `--precision {auto,exact,fp8}` chooses the parts at once — `fp8` is the FP8 prompt products, the
//! FP8 decode head and the FP8 cache — and `--prompt-precision`, `--decode-precision` and
//! `--kv-cache` each override one. `auto` — the default — is the model's
//! own declaration, read from its class (`ModelClass::default_precision`, ADR-0070): a file whose
//! products read four-bit MX activations is served with FP8 activations, which are finer than its
//! own, and every other file on the exact path. What is resolved here becomes each model's
//! **compute-precision plan** ([`plan_of`], ABI 22 group 24, ADR-0050): an option's part is
//! *required*, the model's default *preferred*. The plan crosses the Plugin ABI at every load, so a
//! worker-hosted backend receives it as an in-process one does, and the backend's answer — what it
//! will compute, and after the load what it computed (`get_precision_plan`) — is what the run prints
//! and checks, never the backend's own state.

use tenta_serving::graph::GraphClass;
use tenta_serving::plugin::{PrecisionRoleRepr as Role, precision_role as role};
use tenta_serving::{ActivationFormat, ModelClass, PrecisionLineage};

/// The prompt pass's products.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Prompt {
    Exact,
    Fp8,
    /// The activations quantised to `Q8` blocks, the K-quant weights' integer dot products (the CPU backend's decoders; `--prompt-precision q8`). The CPU's dense and hybrid decoders take
    /// it without being asked (owner decisions of 2026-11-06 and 2026-11-07); `--prompt-precision exact` is their opt-out.
    Q8,
    /// The activations quantised to `int8` under one scale a token against an `int8` copy of each K-quant plane with a scale
    /// a row (the Apple GPU W8A8 prompt product, `--prompt-precision w8a8`; owner decision of 2026-11-09: a supported option,
    /// never a default). Required in the plan, so a backend that does not compute it refuses it by name.
    W8a8,
    /// With the original Nano release, use one BF16 term per prompt operand and FP32 sums.
    /// The Metal Stream program uses a separate plan with BF16 activations throughout the
    /// prompt pass, FP32 sums and FP32 recurrent state (ADR-0050, 2026-12-13). A backend
    /// that cannot honour an explicit request refuses it by name.
    Bf16,
    /// One FP16 term per prompt operand with FP32 sums (ADR-0050, 2026-12-22). An explicit
    /// request is required. The model defaults for Nano, including the original release on
    /// Apple GPU, are preferences. The backend reports the effective plan.
    Fp16,
    /// **The release's per-token INT8 activations** (`tenta_quant::token_int8`, Meta's recipe for Muse Glimmer's INT4
    /// release): every product of a prompt pass, the head's included, reads each token's row as int8 codes under one
    /// `f16` scale. The default of a profile kind a row of `backend::INT8_ACTIVATION_ROWS` lists (the owner's decision
    /// of 2026-12-19, ADR-0050 amendment of 2026-12-19), never written by an option: asked preferred, so a backend
    /// without the product answers exact; `--prompt-precision exact` is the opt-out.
    Int8Token,
}

/// The decode passes' head and exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decode {
    Exact,
    /// The MXFP4 head with an exact BF16 rerank of each slice's sixteen largest logits.
    Fp8,
    /// That, and a tensor-parallel pair's verify partials crossing the bus as E4M3.
    Fp8Exchange,
    /// **Every 16-bit matrix of the release read from a `Q8_0` copy made at load** (`--decode-precision q8-copy`, the
    /// owner's word of 2026-12-12, ADR-0050 amendment of 2026-12-12): plan role 26 `weight-copy` REQUIRED over the layers'
    /// matrices and the head, the head role itself native. Lossy (the guard's bar is missed: 0.33 to 0.84 against 0.108)
    /// and never a default; refused by name off one NVIDIA card serving Gemma 4 ([`q8_copy_refusal`]).
    Q8Copy,
    /// **The release's per-token INT8 activations in a step and a verify pass** ([`Prompt::Int8Token`]'s products, a
    /// `decode-activation` entry `INT8` asked preferred): the default of a listed profile kind, never written by an
    /// option; `--decode-precision exact` is the opt-out.
    Int8Token,
    /// **NemoChonk Nano's decode rows as 16-bit codes** (`tenta_quant::block_int16`, a `decode-activation` entry `INT16`
    /// asked preferred, ADR-0050 amendment of 2026-12-23): the default of a row of `backend::NANO_DECODE_ROWS`, never
    /// written by this option (`--decode-activation-precision int16` requires it); `--decode-precision exact` is the opt-out.
    Int16,
}

/// The key and value cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvCache {
    F16,
    Fp8,
}

/// How the recurrent state of a hybrid model is stored (`--state-precision`): `exact` (no entry in the plan: the
/// backend's own, which on NVIDIA is a sixteen-bit float, owner direction of 2026-10-31), a sixteen-bit float asked
/// for (`fp16`, `bf16`: halves the state's bytes and traffic and rounds it every token), or `f32` (the opt-out: the
/// state in single precision, required).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StatePrecision {
    F32,
    Fp16,
    Bf16,
}

/// How the prompt attention is computed (`--attention-precision`): `exact` (the default and no entry in the plan: the
/// backend's own, which on NVIDIA is half-precision operands and probabilities on the matrix unit with f32 accumulation,
/// as AMD's exact; owner decision of 2026-10-30), `f16` (that, required), or `f32` (the f32-probability attention on the
/// CUDA cores, a diagnostic: NVIDIA's dense engine, its hybrid engine on one card and its tensor groups, 3x to 9x slower at long context).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttentionPrecision {
    F16,
    F32,
}

/// What the attention's two matrix products accumulate in (`--attention-accumulate`): `native` (the default and no entry in
/// the plan: the backend's own, which on NVIDIA's sm_86 is half precision, owner decision of 2026-11-05, and `f32` elsewhere),
/// `f16` (half-precision accumulators, required) or `f32` (the exact accumulation, required).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AccumulateWidth {
    F16,
    F32,
}

/// What a tensor group's partials cross the bus as (`--exchange-precision`): `native` (the default and no entry in the
/// plan: the backend's own, which on NVIDIA (owner decision of 2026-10-31) and on an AMD hybrid group of any size (owner
/// decisions of 2026-11-08) is every partial rounded to BF16 and summed in `f32` by the rank tree), `bf16` (that,
/// required) or `f32` (the exact exchange, required).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExchangeFormat {
    Bf16,
    F32,
}

/// What a step or verify pass's MXFP4 products read (`--decode-activation-precision`, ADR-0050 role
/// `decode-activation`, TF-P02-104): `exact`, the checkpoint's MXFP4 activation blocks (a required native
/// entry), or `fp8`, each token's row rounded to E4M3 under one scale `max |x| / 448` (the W4A8 decode
/// numerics; a required entry). Nothing written writes no entry: the backend's own, the exact path.
/// `--precision` never names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodeActivationFormat {
    Exact,
    Fp8,
    /// A decode token's products and the vocabulary head read `Q8` activation blocks against the weights' own integer
    /// codes (the CPU decoders; a required entry, so a backend or a decoder that does not compute it refuses it by name).
    Q8,
    /// A decode row's products read 16-bit codes ([`Decode::Int16`]'s; a required entry, so a backend or a model that does
    /// not compute it refuses it by name).
    Int16,
}

/// **What a graph's activations rest in between two of its steps** (`--activation-storage`, the owner's decision of
/// 2026-12-02, ADR-0050 amendment of 2026-12-02): `half` writes the storage word `1` beside every `FP16` activation role a graph
/// model is planned, required, even for a class whose accuracy guard missed (lossy, the operator's word, never a default);
/// `f32` writes `0` everywhere, a row of [`HALF_ACTIVATION_CLASSES`] included. Nothing written is that table's: a graph class its
/// row lists on the load's target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ActivationStorage {
    Half,
    F32,
}

/// What a command line that writes `--precision exact` beside `--activation-storage half` is told.
pub(crate) const EXACT_NOT_HALF_STORED: &str = "--precision exact keeps every graph's activations in f32 and \
     --activation-storage half stores them in binary16: write one of the two";

/// `--precision`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Umbrella {
    Auto,
    Exact,
    Fp8,
}

/// What a command line that writes `--kv-cache` both bare and for a model by name is told.
pub(crate) const KV_CACHE_ONE_FORM: &str = "--kv-cache is written either once for every model (`--kv-cache fp8`) or \
     for models by name (`--kv-cache <model>=fp8`), not both: write the one form";

impl KvCache {
    /// The cache `--kv-cache` names by `word`.
    pub(crate) fn of_word(word: &str) -> Option<Self> {
        match word {
            "f16" => Some(Self::F16),
            "fp8" => Some(Self::Fp8),
            _ => None,
        }
    }
}

/// **What the operator wrote**, each `None` when they wrote nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Options {
    pub(crate) umbrella: Option<Umbrella>,
    pub(crate) prompt: Option<Prompt>,
    pub(crate) decode: Option<Decode>,
    pub(crate) kv_cache: Option<KvCache>,
    /// **Whether `--kv-cache` was written for a model by name** (`--kv-cache <model>=<c>`): the values are the command
    /// line's own list, a model's read into [`Self::kv_cache`] where its plan is resolved; this says only that the
    /// option was written, so a command that opens no engine refuses it as it refuses the bare form.
    pub(crate) kv_cache_named: bool,
    /// `--state-precision`: `Some(None)` is written `exact`.
    pub(crate) state: Option<Option<StatePrecision>>,
    /// `--attention-precision`: `Some(None)` is written `exact`.
    pub(crate) attention: Option<Option<AttentionPrecision>>,
    /// `--exchange-precision`: `Some(None)` is written `native`.
    pub(crate) exchange: Option<Option<ExchangeFormat>>,
    /// `--attention-accumulate`: `Some(None)` is written `native`.
    pub(crate) accumulate: Option<Option<AccumulateWidth>>,
    /// `--drafter-split`: `Some(true)` is written `group`, `Some(false)` `one-card`.
    pub(crate) drafter_split: Option<bool>,
    /// `--decode-activation-precision`.
    pub(crate) decode_activation: Option<DecodeActivationFormat>,
    /// `--activation-storage`: a graph model's alone ([`graph_plan`]); no decoder reads it.
    pub(crate) activation_storage: Option<ActivationStorage>,
    /// `--delta-precision`: `Some(true)` is written `bf16x3`, `Some(false)` `exact`.
    pub(crate) delta: Option<bool>,
}

impl Options {
    /// Whether any of the four options was written.
    pub(crate) const fn any(&self) -> bool {
        self.umbrella.is_some()
            || self.prompt.is_some()
            || self.decode.is_some()
            || self.kv_cache.is_some()
            || self.kv_cache_named
            || self.state.is_some()
            || self.attention.is_some()
            || self.exchange.is_some()
            || self.accumulate.is_some()
            || self.drafter_split.is_some()
            || self.decode_activation.is_some()
            || self.activation_storage.is_some()
            || self.delta.is_some()
    }

    /// Reads one option's value into this set, refusing a value it does not know and an option
    /// written twice.
    pub(crate) fn read(&mut self, option: &str, value: &str) -> Result<(), String> {
        let twice = || format!("{option} is named once");
        let unknown = |values: &str| format!("{option} {value} is not one of {values}");
        match option {
            "--precision" => {
                if self.umbrella.is_some() {
                    return Err(twice());
                }
                self.umbrella = Some(match value {
                    "auto" => Umbrella::Auto,
                    "exact" => Umbrella::Exact,
                    "fp8" => Umbrella::Fp8,
                    _ => return Err(unknown("auto, exact, fp8")),
                });
                if self.umbrella == Some(Umbrella::Exact)
                    && self.activation_storage == Some(ActivationStorage::Half)
                {
                    return Err(EXACT_NOT_HALF_STORED.to_owned());
                }
            }
            "--activation-storage" => {
                if self.activation_storage.is_some() {
                    return Err(twice());
                }
                self.activation_storage = Some(match value {
                    "half" => ActivationStorage::Half,
                    "f32" => ActivationStorage::F32,
                    _ => return Err(unknown("half, f32")),
                });
                if self.umbrella == Some(Umbrella::Exact)
                    && self.activation_storage == Some(ActivationStorage::Half)
                {
                    return Err(EXACT_NOT_HALF_STORED.to_owned());
                }
            }
            "--prompt-precision" => {
                if self.prompt.is_some() {
                    return Err(twice());
                }
                self.prompt = Some(match value {
                    "exact" => Prompt::Exact,
                    "fp8" => Prompt::Fp8,
                    "q8" => Prompt::Q8,
                    "w8a8" => Prompt::W8a8,
                    "bf16" => Prompt::Bf16,
                    "fp16" => Prompt::Fp16,
                    _ => return Err(unknown("exact, fp8, q8, w8a8, bf16, fp16")),
                });
            }
            "--decode-precision" => {
                if self.decode.is_some() {
                    return Err(twice());
                }
                self.decode = Some(match value {
                    "exact" => Decode::Exact,
                    "fp8" => Decode::Fp8,
                    "fp8-exchange" => Decode::Fp8Exchange,
                    "q8-copy" => Decode::Q8Copy,
                    _ => return Err(unknown("exact, fp8, fp8-exchange, q8-copy")),
                });
            }
            "--kv-cache" => {
                if self.kv_cache.is_some() {
                    return Err(twice());
                }
                if self.kv_cache_named {
                    return Err(KV_CACHE_ONE_FORM.to_owned());
                }
                self.kv_cache = Some(KvCache::of_word(value).ok_or_else(|| unknown("f16, fp8"))?);
            }
            "--state-precision" => {
                if self.state.is_some() {
                    return Err(twice());
                }
                self.state = Some(match value {
                    "exact" => None,
                    "f32" => Some(StatePrecision::F32),
                    "fp16" => Some(StatePrecision::Fp16),
                    "bf16" => Some(StatePrecision::Bf16),
                    _ => return Err(unknown("exact, f32, fp16, bf16")),
                });
            }
            "--attention-precision" => {
                if self.attention.is_some() {
                    return Err(twice());
                }
                self.attention = Some(match value {
                    "exact" => None,
                    "f16" => Some(AttentionPrecision::F16),
                    "f32" => Some(AttentionPrecision::F32),
                    _ => return Err(unknown("exact, f16, f32")),
                });
            }
            "--delta-precision" => {
                if self.delta.is_some() {
                    return Err(twice());
                }
                self.delta = Some(match value {
                    "exact" => false,
                    "bf16x3" => true,
                    _ => return Err(unknown("exact, bf16x3")),
                });
            }
            "--drafter-split" => {
                if self.drafter_split.is_some() {
                    return Err(twice());
                }
                self.drafter_split = Some(match value {
                    "one-card" => false,
                    "group" => true,
                    _ => return Err(unknown("one-card, group")),
                });
            }
            "--attention-accumulate" => {
                if self.accumulate.is_some() {
                    return Err(twice());
                }
                self.accumulate = Some(match value {
                    "native" => None,
                    "f16" => Some(AccumulateWidth::F16),
                    "f32" => Some(AccumulateWidth::F32),
                    _ => return Err(unknown("native, f16, f32")),
                });
            }
            "--exchange-precision" => {
                if self.exchange.is_some() {
                    return Err(twice());
                }
                self.exchange = Some(match value {
                    "native" => None,
                    "bf16" => Some(ExchangeFormat::Bf16),
                    "f32" => Some(ExchangeFormat::F32),
                    _ => return Err(unknown("native, bf16, f32")),
                });
            }
            "--decode-activation-precision" => {
                if self.decode_activation.is_some() {
                    return Err(twice());
                }
                self.decode_activation = Some(match value {
                    "exact" => DecodeActivationFormat::Exact,
                    "fp8" => DecodeActivationFormat::Fp8,
                    "q8" => DecodeActivationFormat::Q8,
                    "int16" => DecodeActivationFormat::Int16,
                    _ => return Err(unknown("exact, fp8, int16, q8")),
                });
            }
            other => return Err(format!("{other} is not a precision option")),
        }
        Ok(())
    }
}

/// **Who chose a part.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Chooser {
    /// Its own option, or `--precision exact|fp8`.
    Option,
    /// The model's declared default (`--precision auto`, or nothing written).
    Model,
    /// The one form the model has ([`only_cache`]): nothing else could be served, so the plan requires it.
    Only,
    /// The exact path because nothing else applies: the model declares no lossy default, the
    /// models of one server disagree, the command takes no precision, or the backend computes only
    /// the exact path.
    Exact,
}

impl Chooser {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Option => "option",
            Self::Model => "model",
            Self::Only => "only-form",
            Self::Exact => "exact-default",
        }
    }
}

/// **The resolved precision of a process**, each part with who chose it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Resolved {
    pub(crate) prompt: (Prompt, Chooser),
    pub(crate) decode: (Decode, Chooser),
    pub(crate) kv_cache: (KvCache, Chooser),
    /// The recurrent state's storage when an option lowered it; `None` is exact.
    pub(crate) state: Option<StatePrecision>,
    /// The prompt attention's precision when an option lowered it; `None` is exact.
    pub(crate) attention: Option<AttentionPrecision>,
    /// The tensor group exchange's format when an option named one; `None` is the backend's own.
    pub(crate) exchange: Option<ExchangeFormat>,
    /// The attention products' accumulation width when an option named one; `None` is the backend's own.
    pub(crate) accumulate: Option<AccumulateWidth>,
    /// Where a tensor group's drafter computes when an option named it (`--drafter-split`): `Some(true)` split over the
    /// group's cards, `Some(false)` on its one card; `None` is the backend's own (AMD: the split where it applies).
    pub(crate) drafter_split: Option<bool>,
    /// **The prompt's delta rule an option named** (`--delta-precision`, role 25 `delta-rule-product`, ADR-0050
    /// amendment of 2026-12-10): `Some(true)` the split bfloat16 halves on the matrix unit (`bf16x3`, a REQUIRED entry),
    /// `Some(false)` the exact chunked form (`exact`, no entry); `None` is the backend's own ([`delta_split_entry`]).
    pub(crate) delta_split: Option<bool>,
    /// A step or verify pass's MXFP4 products' activations when an option named them; `None` is the backend's own.
    pub(crate) decode_activation: Option<DecodeActivationFormat>,
    /// **Whether an FP8 prompt narrows the weights' products alone** (a model class's own lineage, Gemma 4 31B on AMD,
    /// ADR-0016 amendment of 2026-12-07): its attention stays the exact one and its pass the model's own, where a W4A4
    /// model's FP8 prompt mode also takes the E4M3 prompt attention and the 2,048-row pass.
    pub(crate) prompt_products_only: bool,
}

impl Resolved {
    /// The exact path, chosen by nobody.
    pub(crate) const EXACT: Self = Self {
        prompt: (Prompt::Exact, Chooser::Exact),
        decode: (Decode::Exact, Chooser::Exact),
        kv_cache: (KvCache::F16, Chooser::Exact),
        state: None,
        attention: None,
        exchange: None,
        accumulate: None,
        drafter_split: None,
        delta_split: None,
        decode_activation: None,
        prompt_products_only: false,
    };

    /// Whether the state is asked for in a sixteen-bit float (`f32` is the opt-out, not a lowering).
    pub(crate) const fn state_lowered(&self) -> bool {
        matches!(
            self.state,
            Some(StatePrecision::Fp16 | StatePrecision::Bf16)
        )
    }

    /// Whether any part answers differently from the exact path.
    pub(crate) fn is_lossy(&self) -> bool {
        self.prompt.0 != Prompt::Exact
            || self.decode.0 != Decode::Exact
            || self.kv_cache.0 != KvCache::F16
            || self.state_lowered()
            || self.attention == Some(AttentionPrecision::F16)
            || self.exchange == Some(ExchangeFormat::Bf16)
            || self.accumulate == Some(AccumulateWidth::F16)
            || self.narrows_decode_activations()
    }

    /// Whether an operator's `--decode-activation-precision` names a product that is not the exact one.
    const fn narrows_decode_activations(&self) -> bool {
        matches!(
            self.decode_activation,
            Some(
                DecodeActivationFormat::Fp8
                    | DecodeActivationFormat::Q8
                    | DecodeActivationFormat::Int16
            )
        )
    }

    /// The umbrella word the three parts amount to: `exact`, `fp8` for exactly what
    /// `--precision fp8` names (FP8 prompt products, the FP8 decode head, the FP8 cache), `mixed`
    /// for anything else.
    pub(crate) fn summary(&self) -> &'static str {
        if !self.is_lossy() {
            "exact"
        } else if self.prompt.0 == Prompt::Fp8
            && self.decode.0 == Decode::Fp8
            && self.kv_cache.0 == KvCache::Fp8
            && !self.state_lowered()
            && !self.narrows_decode_activations()
        {
            "fp8"
        } else if self.prompt.0 == Prompt::Exact
            && self.decode.0 == Decode::Exact
            && self.kv_cache.0 == KvCache::Fp8
            && !self.state_lowered()
            && self.attention != Some(AttentionPrecision::F16)
            && self.exchange != Some(ExchangeFormat::Bf16)
            && self.accumulate != Some(AccumulateWidth::F16)
            && !self.narrows_decode_activations()
        {
            // the FP8 cache alone: what `--precision fp8` names on a backend whose FP8 is the cache
            "fp8-cache"
        } else {
            "mixed"
        }
    }
}

use tenta_serving::plugin::{PLAN_FP8_E4M3 as FP8_E4M3, PLAN_FP16 as FP16, PLAN_MXFP4 as MXFP4};

use tenta_serving::plugin::PLAN_Q8_BLOCKS as Q8_BLOCKS;

use tenta_serving::plugin::{PLAN_INT8 as INT8, PLAN_INT16 as INT16};

/// `f32` as a plan format: fixed code 0 (the exact product of the CPU encoders).
const F32_ACTIVATION: u32 = 0;

/// The plan's requirement word for a part `chooser` chose: an option's is required, the model's
/// default and the exact path nobody chose are preferred.
const fn requirement(chooser: Chooser) -> u32 {
    match chooser {
        Chooser::Option | Chooser::Only => Role::REQUIRED,
        Chooser::Model | Chooser::Exact => Role::PREFERRED,
    }
}

/// **The compute-precision plan of every model this process loads** (ABI 22, ADR-0050): each part
/// as its roles, in increasing role order, and the prompt pass of `pass` rows. An option's part is
/// required and the model's default preferred; the attention operands follow the prompt products
/// (one mode on AMD) and the E4M3 exchange — a tensor-parallel group's — is preferred, so one card's
/// level-one answer is not a refusal; an operator's `--exchange-precision` is required.
/// The requirement of the attention entries: required for an operator's half precision and for the `f32` an operator's
/// `exact` asks the encoders for, else preferred.
fn attention_requirement(resolved: &Resolved, exact_f32: bool) -> u32 {
    if resolved.attention.is_some() || exact_f32 {
        Role::REQUIRED
    } else {
        Role::PREFERRED
    }
}

/// The attention entries' encoding: half precision when the operator asked, else the prompt's.
fn attention_encoding(resolved: &Resolved, prompt: u32, exact_f32: bool) -> u32 {
    if exact_f32 {
        0
    } else if let Some(attention) = resolved.attention {
        match attention {
            AttentionPrecision::F16 => FP16,
            AttentionPrecision::F32 => 0,
        }
    } else if prompt == Q8_BLOCKS || prompt == INT8 || resolved.prompt_products_only {
        // the attention's products are not the activations of the weights' integer dot products (nor, where a class's
        // FP8 prompt narrows the weights' products alone, of those)
        Role::NATIVE
    } else {
        prompt
    }
}

/// **The decode-activation entry of a decoder whose backend decodes in the integer product by default, for a plan
/// that names none** (the CPU on a target whose row of `backend::INTEGER_DECODE_BY_TARGET` is on; owner decision
/// of 2026-11-25, ADR-0050 amendment of 2026-11-26): a decode token's products and the vocabulary head read `Q8`
/// activation blocks against the weights' own codes, as the prompt's do since 2026-11-06. The caller asks it for a
/// model that decodes (never for an encoder, whose one product a decode entry would choose) and inserts the answer in
/// role order.
///
/// - The entry is **preferred**: a model whose decode the backend computes in the exact product only (Whisper) answers
///   it native, not computed, and starts.
/// - `--decode-precision exact` (or `--precision exact`) is the way back: no entry, and a decoder whose decode is a mode
///   of its own answers an unnamed role in the exact product.
/// - An operator's exact prompt with nothing written about the decode writes no entry either: the decode is exact with
///   it, and a decoder with one product for a whole program is never asked two.
/// - A plan that already names the role (an operator's `--decode-activation-precision`) is left as it is.
#[must_use]
pub(crate) fn integer_decode_entry(resolved: &Resolved, plan: &[Role]) -> Option<Role> {
    let of = |id: u32| plan.iter().find(|entry| entry.role == id);
    let exact_prompt = of(role::PROMPT_ACTIVATION).is_some_and(|entry| {
        entry.encoding == F32_ACTIVATION && entry.requirement == Role::REQUIRED
    });
    if of(role::DECODE_ACTIVATION).is_some()
        || resolved.decode == (Decode::Exact, Chooser::Option)
        || exact_prompt
    {
        return None;
    }
    Some(Role::request(
        role::DECODE_ACTIVATION,
        Role::PREFERRED,
        Q8_BLOCKS,
        [0; 4],
    ))
}

/// **The `lone-decode-row` entry of a decoder's plan** (role 23; the owner's exception of 2026-12-05, ADR-0050 amendment
/// of 2026-12-05): PREFERRED and `NATIVE`, so a pass of one decode row runs the backend's one-row order, unless the
/// operator wrote the exact decode (`--decode-precision exact` or `--precision exact`), which keeps every decode row in
/// the order a batch shares. The caller asks it only for a backend that orders a lone row by default and a model that
/// decodes, and inserts the answer in role order.
#[must_use]
pub(crate) fn lone_decode_row_entry(resolved: &Resolved) -> Option<Role> {
    (resolved.decode != (Decode::Exact, Chooser::Option))
        .then(|| Role::request(role::LONE_DECODE_ROW, Role::PREFERRED, Role::NATIVE, [0; 4]))
}

/// **The `weight-copy` entry of a load whose classes a row of `backend::WEIGHT_COPY_ROWS` lists** (role 26; the owner's
/// decision of 2026-12-12, ADR-0050 amendment of 2026-12-12): PREFERRED, `Q8_0` blocks copied from `BF16` over `scope`, so
/// the release's 16-bit matrices in that scope are read from a `Q8_0` copy made at load, unless the operator wrote the
/// exact decode (`--decode-precision exact` or `--precision exact`), which keeps the release's own matrices. `table` is
/// the scope the table names for the load (`None` where it names none).
///
/// The operator's `--decode-precision q8-copy` (the owner's word of 2026-12-12) asks the copy whatever the table says:
/// REQUIRED, over the layers' matrices and the head, so a backend that does not compute it refuses it by name. The
/// caller inserts the answer in role order.
#[must_use]
pub(crate) fn weight_copy_entry(resolved: &Resolved, table: Option<u64>) -> Option<Role> {
    let (requirement, scope) = if resolved.decode.0 == Decode::Q8Copy {
        (
            Role::REQUIRED,
            role::WEIGHT_COPY_LAYER_MATRICES | role::WEIGHT_COPY_HEAD,
        )
    } else if resolved.decode == (Decode::Exact, Chooser::Option) {
        return None;
    } else {
        (Role::PREFERRED, table.filter(|scope| *scope != 0)?)
    };
    Some(Role::request(
        role::WEIGHT_COPY,
        requirement,
        tenta_serving::plugin::PLAN_Q8_BLOCKS,
        [u64::from(tenta_serving::plugin::PLAN_BF16), scope, 0, 0],
    ))
}

/// **The `weight-copy` entry of a prompt that reads codes from a copy with one scale for 128 columns** (role 26 over
/// `Q8_0` blocks, ADR-0050 amendment of 2026-12-26 on one scale a span): PREFERRED, for a plan whose prompt reads INT8
/// activations; an exact prompt reads the file's own blocks.
#[must_use]
pub(crate) fn span_copy_entry(plan: &[Role]) -> Option<Role> {
    let coded = |entry: &Role| entry.role == role::PROMPT_ACTIVATION && entry.encoding == Q8_BLOCKS;
    plan.iter().any(coded).then(|| {
        Role::request(
            role::WEIGHT_COPY,
            Role::PREFERRED,
            Q8_BLOCKS,
            [u64::from(Q8_BLOCKS), role::WEIGHT_COPY_PROMPT, 0, 0],
        )
    })
}

/// Whether the plan of the model that is loading asks the copy of [`span_copy_entry`].
pub(crate) fn asks_the_span_copy() -> bool {
    let plan = plan_of_model(selected());
    plan.is_some_and(|plan| plan.iter().any(is_span_copy))
}

/// Keeps the copy of [`span_copy_entry`] in the plan of the model that is loading, or leaves it out: it takes room beside the
/// weights, which a small ceiling has other uses for.
pub(crate) fn keep_the_span_copy(kept: bool) {
    replan(false, |current| {
        let mut plan: Vec<_> = current
            .iter()
            .copied()
            .filter(|e| !is_span_copy(e))
            .collect();
        if let Some(entry) = span_copy_entry(&plan).filter(|_| kept) {
            insert_in_role_order(&mut plan, entry);
        }
        plan
    });
}

fn is_span_copy(entry: &Role) -> bool {
    entry.role == role::WEIGHT_COPY && entry.parameters[1] == role::WEIGHT_COPY_PROMPT
}

/// **The `weight_copy=` word of a run's precision line**: `spans` where a prompt reads its projections from a copy with one scale
/// for 128 columns, `q8` where the plan asks the load-time `Q8_0` copy of the head
/// alone, `q8-layers` where it asks the layers' matrices too, `native` where it asks none.
#[must_use]
pub(crate) fn weight_copy_word(plan: &[Role]) -> &'static str {
    match plan.iter().find(|entry| entry.role == role::WEIGHT_COPY) {
        Some(entry) if is_span_copy(entry) => "spans",
        Some(entry) if entry.parameters[1] & role::WEIGHT_COPY_LAYER_MATRICES != 0 => "q8-layers",
        Some(_) => "q8",
        None => "native",
    }
}

/// **Refuses the written `--decode-precision q8-copy` where it is not computed, by name** (the owner's word of
/// 2026-12-12): the copy is NVIDIA's dense Gemma 4 program's on one card, on a target a row of
/// `backend::WEIGHT_COPY_ROWS` names (`listed`: the backend and its target have a row; `one_card` no span, no member and
/// at most one device), so another backend or target, another family, a tensor group or a span over cards is refused
/// before any load rather than served without it. A release that keeps no `BF16` layer matrix is refused by the backend
/// at its load.
///
/// # Errors
///
/// The part that is not one NVIDIA card serving Gemma 4.
pub(crate) fn q8_copy_refusal(
    resolved: &Resolved,
    listed: bool,
    one_card: bool,
    models: &[ModelClass],
) -> Result<(), String> {
    if resolved.decode.0 != Decode::Q8Copy {
        return Ok(());
    }
    let what = if !listed {
        "this backend and target read no load-time Q8_0 copy (a row of the weight copy's table names NVIDIA's sm121a \
         alone)"
    } else if !one_card {
        "a model spanned over cards or a tensor group's member reads no Q8_0 copy (one card alone does)"
    } else if models.is_empty()
        || models
            .iter()
            .any(|model| model.family != tenta_serving::ModelFamily::Gemma4Text)
    {
        "only a Gemma 4 text model's dense program reads a Q8_0 copy"
    } else {
        return Ok(());
    };
    Err(format!(
        "--decode-precision q8-copy: {what}; serve without it (--decode-precision exact keeps the release's own matrices)"
    ))
}

/// **The default `delta-rule-product` entry** (role 25, ADR-0050 amendment of 2026-12-10): PREFERRED and `NATIVE`, so a
/// recurrent model's prompt walks its delta rule over split bfloat16 halves on the matrix unit, unless the operator
/// wrote a delta rule (`--delta-precision`: `bf16x3` is already a REQUIRED entry of the plan, `exact` asks none) or the
/// exact prompt (`--prompt-precision exact` or `--precision exact`). The caller asks it only for a backend that runs the
/// split rule by default, and inserts the answer in role order; a load whose engine walks no recurrence drops it unechoed.
#[must_use]
pub(crate) fn delta_split_entry(resolved: &Resolved) -> Option<Role> {
    (resolved.delta_split.is_none() && resolved.prompt != (Prompt::Exact, Chooser::Option)).then(
        || {
            Role::request(
                role::DELTA_RULE_PRODUCT,
                Role::PREFERRED,
                Role::NATIVE,
                [0; 4],
            )
        },
    )
}

/// **The `delta_rule=` word of a run's precision line**: `bf16x3` where the plan asks the split delta rule, `exact`
/// where it does not.
#[must_use]
pub(crate) fn delta_rule_word(plan: &[Role]) -> &'static str {
    if plan
        .iter()
        .any(|entry| entry.role == role::DELTA_RULE_PRODUCT)
    {
        "bf16x3"
    } else {
        "exact"
    }
}

/// **The `lone_decode_row=` word of a run's precision line**: `vector` where the plan asks a lone decode row in the
/// backend's one-row order, `batch` where it does not.
#[must_use]
pub(crate) fn lone_decode_row_word(plan: &[Role]) -> &'static str {
    if plan.iter().any(|entry| entry.role == role::LONE_DECODE_ROW) {
        "vector"
    } else {
        "batch"
    }
}

/// **The `decode_activation=` word of a run's precision line**: an operator's `--decode-activation-precision`, else what
/// the plan asks of the backend ([`integer_decode_entry`], or a listed profile kind's per-token INT8 road), else `native`.
#[must_use]
pub(crate) fn decode_activation_word(resolved: &Resolved, plan: &[Role]) -> &'static str {
    let asked = plan
        .iter()
        .find(|entry| entry.role == role::DECODE_ACTIVATION)
        .map(|entry| entry.encoding);
    match (resolved.decode_activation, asked) {
        (Some(DecodeActivationFormat::Exact), _) => "exact/option",
        (Some(DecodeActivationFormat::Fp8), _) => "fp8/option",
        (Some(DecodeActivationFormat::Q8), _) => "q8/option",
        (Some(DecodeActivationFormat::Int16), _) => "int16/option",
        // a listed profile kind's per-token road (ADR-0050 amendment of 2026-12-19)
        (None, Some(INT8)) => "int8-token/model",
        // NemoChonk Nano's decode rows (`backend::NANO_DECODE_ROWS`)
        (None, Some(INT16)) => "int16/model",
        (None, Some(_)) => "q8/backend-default",
        (None, None) => "native",
    }
}

/// **Whether a table's prompt default may replace this resolution** (`backend::apple_w8a8_prompt`): the exact prompt
/// the model declared (`Model`) or the one left when nothing else applies (`Exact`: a model that declares no lossy
/// default), never one an option wrote and never a lossy one.
#[must_use]
pub(crate) fn a_listed_default_may_replace(prompt: (Prompt, Chooser)) -> bool {
    prompt.0 == Prompt::Exact && prompt.1 != Chooser::Option
}

/// **Whether a table's decode default may replace this resolution** (`backend::INT8_ACTIVATION_ROWS`,
/// `backend::NANO_DECODE_ROWS`): the decode no option wrote (neither `--decode-precision` nor `--precision`) and no `--decode-activation-precision`.
#[must_use]
pub(crate) fn a_listed_decode_may_replace(resolved: &Resolved) -> bool {
    resolved.decode.0 == Decode::Exact
        && resolved.decode.1 != Chooser::Option
        && resolved.decode_activation.is_none()
}

/// **A listed profile kind's per-token INT8 road** (`backend::INT8_ACTIVATION_ROWS`, Muse Glimmer; the owner's decision
/// of 2026-12-19, ADR-0050 amendment of 2026-12-19): its prompt and its decode each take the road where nothing was
/// written of them; an operator's exact decode is asked of the decode's activations too, required, so a backend that
/// computes the kind on the INT8 road alone refuses it by name rather than run INT8 under an exact plan.
pub(crate) fn take_listed_int8_token(resolved: &mut Resolved) {
    if a_listed_default_may_replace(resolved.prompt) {
        resolved.prompt = (Prompt::Int8Token, Chooser::Model);
    }
    if a_listed_decode_may_replace(resolved) {
        resolved.decode = (Decode::Int8Token, Chooser::Model);
    } else if resolved.decode == (Decode::Exact, Chooser::Option)
        && resolved.decode_activation.is_none()
    {
        resolved.decode_activation = Some(DecodeActivationFormat::Exact);
    }
}

#[must_use]
pub(crate) fn plan_of(
    resolved: &Resolved,
    pass: usize,
    exact_is_f32: bool,
    exact_attention_f32: bool,
) -> Vec<Role> {
    let prompt = if resolved.prompt.0 == Prompt::Fp8 {
        FP8_E4M3
    } else if resolved.prompt.0 == Prompt::Q8 {
        Q8_BLOCKS
    } else if matches!(resolved.prompt.0, Prompt::W8a8 | Prompt::Int8Token) {
        // within a listed profile kind (Muse Glimmer) `INT8` is the per-token road, elsewhere the W8A8 prompt product
        INT8
    } else if resolved.prompt.0 == Prompt::Bf16 {
        tenta_serving::plugin::PLAN_BF16
    } else if resolved.prompt.0 == Prompt::Fp16 {
        FP16
    } else if exact_is_f32 && resolved.prompt.1 == Chooser::Option {
        // an operator's `exact` on a backend whose native products are not the exact ones (the CPU encoders): `f32` activations
        F32_ACTIVATION
    } else {
        Role::NATIVE
    };
    // the written `Q8_0` copy reads its head from the copy (role 26), never the MXFP4 head
    let head = if matches!(
        resolved.decode.0,
        Decode::Exact | Decode::Q8Copy | Decode::Int8Token | Decode::Int16
    ) {
        Role::NATIVE
    } else {
        MXFP4
    };
    let cache = match resolved.kv_cache.0 {
        KvCache::F16 => FP16,
        KvCache::Fp8 => FP8_E4M3,
    };
    let mut plan = vec![Role::request(
        role::PROMPT_ACTIVATION,
        requirement(resolved.prompt.1),
        prompt,
        // one binary16 term an operand
        [u64::from(resolved.prompt.0 == Prompt::Fp16), 0, 0, 0],
    )];
    if let Some(decode_activation) = resolved.decode_activation {
        // an operator's option: required, one scale a token (`parameters[0]` zero)
        plan.push(Role::request(
            role::DECODE_ACTIVATION,
            Role::REQUIRED,
            match decode_activation {
                DecodeActivationFormat::Exact => Role::NATIVE,
                DecodeActivationFormat::Fp8 => FP8_E4M3,
                DecodeActivationFormat::Q8 => Q8_BLOCKS,
                DecodeActivationFormat::Int16 => INT16,
            },
            [0; 4],
        ));
    } else if let Some(encoding) = match resolved.decode.0 {
        Decode::Int8Token => Some(INT8),
        Decode::Int16 => Some(INT16),
        _ => None,
    } {
        // a table's default: preferred, so a backend without the product answers exact
        plan.push(Role::request(
            role::DECODE_ACTIVATION,
            requirement(resolved.decode.1),
            encoding,
            [0; 4],
        ));
    }
    plan.extend([
        Role::request(
            role::VOCABULARY_HEAD,
            requirement(resolved.decode.1),
            head,
            [0; 4],
        ),
        // an operator's half-precision attention is required (the two products are one mode); otherwise the prompt's format
        Role::request(
            role::ATTENTION_QK,
            attention_requirement(resolved, exact_attention_f32),
            attention_encoding(resolved, prompt, exact_attention_f32),
            [0; 4],
        ),
        Role::request(
            role::ATTENTION_PV,
            attention_requirement(resolved, exact_attention_f32),
            attention_encoding(resolved, prompt, exact_attention_f32),
            [0; 4],
        ),
        Role::request(
            role::KV_CACHE_KEY,
            requirement(resolved.kv_cache.1),
            cache,
            [0; 4],
        ),
        Role::request(
            role::KV_CACHE_VALUE,
            requirement(resolved.kv_cache.1),
            cache,
            [0; 4],
        ),
    ]);
    if let Some(state) = resolved.state {
        // an operator's option: required, in the role order (after the cache, before the exchange)
        plan.push(Role::request(
            role::RECURRENT_STATE,
            Role::REQUIRED,
            match state {
                StatePrecision::F32 => 0,
                StatePrecision::Fp16 => FP16,
                StatePrecision::Bf16 => 1,
            },
            [0; 4],
        ));
    }
    if let Some(exchange) = resolved.exchange {
        plan.push(Role::request(
            role::TENSOR_PARALLEL_EXCHANGE,
            Role::REQUIRED,
            match exchange {
                ExchangeFormat::Bf16 => 1,
                ExchangeFormat::F32 => 0,
            },
            [0; 4],
        ));
    }
    if resolved.decode.0 == Decode::Fp8Exchange {
        plan.push(Role::request(
            role::TENSOR_PARALLEL_EXCHANGE,
            Role::PREFERRED,
            FP8_E4M3,
            [
                role::EXCHANGE_VERIFY_PARTIALS,
                0,
                role::E4M3_BLOCK16_FEATURES,
                0,
            ],
        ));
    }
    plan.push(Role::request(
        role::PROMPT_PASS,
        Role::PREFERRED,
        Role::NATIVE,
        [pass as u64, 0, 0, 0],
    ));
    if let Some(accumulate) = resolved.accumulate {
        plan.push(Role::request(
            role::ATTENTION_ACCUMULATE,
            Role::REQUIRED,
            match accumulate {
                AccumulateWidth::F16 => FP16,
                AccumulateWidth::F32 => 0,
            },
            [0; 4],
        ));
    }
    // **Where a tensor group's drafter computes** (TF-P02-104 S4): preferred, since the split is decided where the
    // drafter attaches and a group or drafter it does not fit keeps the drafter on its card, saying why
    if let Some(split) = resolved.drafter_split {
        plan.push(Role::request(
            role::DRAFTER_SPLIT,
            Role::PREFERRED,
            Role::NATIVE,
            [u64::from(split), 0, 0, 0],
        ));
    }
    // **The prompt's delta rule over split bfloat16 halves** (ADR-0050 amendment of 2026-12-10): the operator's word,
    // required, so a backend or a model that does not compute it refuses it by name
    if resolved.delta_split == Some(true) {
        plan.push(Role::request(
            role::DELTA_RULE_PRODUCT,
            Role::REQUIRED,
            Role::NATIVE,
            [0; 4],
        ));
    }
    plan
}

/// The most requests the server speculates for in one round, which the `verify-lanes` role asks a backend to hold a
/// verification copy of the recurrent state for (the 4090's measurement: a gain of at most 1.9 % at 8 clients and
/// 0.8 % at 16 with every request copying, `evidence/TF-P02-104/README.md`).
pub(crate) const SPECULATING_REQUESTS: u64 = 8;

/// **The `verify-lanes` request** (ADR-0050 amendment of 2026-10-28): how many seats the host will have a multi-token
/// run pending at once. Zero when speculation is off (the backend allocates no lane and refuses `verify_rows` by
/// name), else [`SPECULATING_REQUESTS`] (a backend holds fewer when it has fewer seats). Preferred: a backend that
/// does not know the role answers it unknown and prices nothing for it.
#[must_use]
pub(crate) fn verify_lanes_request(speculation: bool) -> Role {
    Role::request(
        role::VERIFY_LANES,
        Role::PREFERRED,
        Role::NATIVE,
        [if speculation { SPECULATING_REQUESTS } else { 0 }, 0, 0, 0],
    )
}

/// **The plan of a drafter's load** (ABI 22): only its prompt pass, the target's, which the
/// drafter's captures are cut for.
#[must_use]
pub(crate) fn drafter_plan_of(pass: usize) -> Vec<Role> {
    let mut plan = vec![Role::request(
        role::PROMPT_PASS,
        Role::PREFERRED,
        Role::NATIVE,
        [pass as u64, 0, 0, 0],
    )];
    // a drafter cut under its target's one budget names the same accounting
    if drafter_budget().is_some() {
        plan.push(Role::request(
            role::POOL_ACCOUNTING,
            Role::REQUIRED,
            Role::NATIVE,
            [1, 0, 0, 0],
        ));
    }
    plan
}

/// **Whether a backend that offers no plan group can serve `plan`**: it computes the native path
/// only, so every required entry must be native (or FP16, the native cache); a preferred lossy entry
/// is served natively.
///
/// # Errors
///
/// The first required lossy entry, named.
pub(crate) fn native_only(plan: &[Role]) -> Result<(), String> {
    match plan.iter().find(|entry| {
        entry.requirement == Role::REQUIRED && !matches!(entry.encoding, Role::NATIVE | FP16)
    }) {
        Some(entry) => Err(format!(
            "the plan requires {} in encoding {}, and this backend computes each model's own \
             arithmetic only (it offers no compute-precision group)",
            role::name(entry.role).unwrap_or("an unknown role"),
            entry.encoding
        )),
        None => Ok(()),
    }
}

/// The reason word of a plan answer.
fn reason_word(reason: u32) -> String {
    Role::reason_name(reason).map_or_else(|| format!("reason-{reason}"), str::to_owned)
}

/// The encoding word of a plan answer: the codes a plan names today by name, the rest by number.
fn encoding_word(encoding: u32) -> String {
    match encoding {
        Role::NATIVE => "native".to_owned(),
        0 => "f32".to_owned(),
        9 => "q8-blocks".to_owned(),
        INT8 => "int8".to_owned(),
        INT16 => "int16".to_owned(),
        1 => "bf16".to_owned(),
        FP16 => "fp16".to_owned(),
        FP8_E4M3 => "fp8-e4m3".to_owned(),
        74 => "fp8-e5m2".to_owned(),
        84 => "int4".to_owned(),
        92 => "nvfp4".to_owned(),
        MXFP4 => "mxfp4".to_owned(),
        other => format!("code-{other}"),
    }
}

/// **One plan answer, as the run's line prints it**: `role=encoding[:parameters]/reason` a role, the parameters up to the
/// last nonzero one joined by commas (`pool-accounting=native:1,6442450944/honoured`: a model's account cap, ABI 52,
/// AMD's ask of 2026-11-17), none where every one is zero.
#[must_use]
pub(crate) fn plan_fields(answer: &[Role]) -> String {
    answer
        .iter()
        .map(|entry| {
            let name = role::name(entry.role)
                .map_or_else(|| format!("role-{}", entry.role), str::to_owned);
            let written = entry
                .parameters
                .iter()
                .rposition(|parameter| *parameter != 0)
                .map_or(0, |last| last + 1);
            let parameter = if written == 0 {
                String::new()
            } else {
                format!(
                    ":{}",
                    entry.parameters[..written]
                        .iter()
                        .map(u64::to_string)
                        .collect::<Vec<_>>()
                        .join(",")
                )
            };
            format!(
                "{name}={}{parameter}/{}",
                encoding_word(entry.encoding),
                reason_word(entry.reason)
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// The graph classes whose detections and text held against the exact `f32` convolutions with `f16` operand pairs (the accuracy
/// guard of `evidence/TF-P02-104/graph-conv-tensor-core-sm86-20261104.md`; YOLOv8n-pose and YOLOv11n-face since 2026-12-01, the guard of
/// `9d0a645ff` and served cells on sm_86 and the GB10 that do not lose with the matrix unit's split,
/// `evidence/TF-P02-104/conv-pairs-default-pose-face-voice-20261201.md`): a file one of them lists runs its convolutions on the matrix
/// unit where nothing is written. Every other detection graph (a graph of no class or not measured) keeps the exact kernels; a
/// speech graph takes its row of [`SPEECH_OPERANDS`] instead. Keyed by the graph's class (ADR-0070 extended to `onnx-graph`), so every
/// re-training of a measured export is planned as it.
const SIXTEEN_BIT_CONV_CLASSES: &[GraphClass] = &[
    class("yolox"),
    class("ppocr-det"),
    class("yolo-pose"),
    class("yolo-face"),
];

/// The first revision of the graph class `family` (every class of the vision roads is at its first).
const fn class(family: &'static str) -> GraphClass {
    GraphClass {
        family,
        revision: 1,
    }
}

/// **Where a graph class's activations rest in half by default, a table keyed by class and target** (ADR-0050
/// amendment of 2026-12-02, its item 3; the coordinator's decision of 2026-12-02; keyed by class since ADR-0070 was extended to
/// `onnx-graph`): a graph of a row's class, loaded on the
/// row's target ([`crate::backend::graph_target`]: an NVIDIA card's kernel profile, its `Target::key`, as the golden files
/// spell it), is planned `FP16` with the storage word [`HALF_ACTIVATION_STORAGE`] (`parameters[1]`), every float value
/// between two of its steps stored as binary16, where nothing is written. A row is a measurement: the class's accuracy guard on that target
/// (item 5, `evidence/TF-P02-104/graph-conv-accuracy-thresholds.json`) and a served A/B there that the half-stored road does
/// not lose. The same class on a target with no row keeps its `f32`-stored default (the pairs of
/// [`SIXTEEN_BIT_CONV_CLASSES`] where that list names it).
///
/// A row's third column is the Conv its half storage starts at (`parameters[2]`, the ADR-0050 amendment of 2026-12-04, half
/// storage from a Conv: counted from one in the program's order, zero the whole graph): the values before it keep `f32`. It is
/// held to the class's Conv count (`tenta_serving::graph::class_convs`) where the plan is sent ([`graph_plan_sent`]).
///
/// - YOLO11n face (`yolo-face-1`) on NVIDIA's sm_121a (the GB10), the whole graph: the guard held, the worst box 0.733 px against a 2 px bar
///   (`evidence/TF-P02-104/gb10-half-storage-yolox-pose-face-20261202.md`); served at 22e30c2a0, half against the pairs,
///   +2.5 % on the means at one client with the graph run 8 % shorter, +19 % at 8 clients and +27 % at 32
///   (`evidence/TF-P02-104/gb10-half-storage-face-listed-20261202.md`).
/// - PP-OCRv5 detection (`ppocr-det-1`) on sm_121a from its 34th Conv, the neck's first (the owner's decision of 2026-12-04): the neck and the head
///   half-stored, the backbone `f32`, whose first sixteen Convs drive the OCR route's CER. The guard held: CER 0.0013 % against
///   0.01 %, no count differs on either route, the worst box 3.06 px. Served at eight and thirty-two clients 1.13 to 1.19 times
///   the `f32`-stored road, 1.00 to 1.01 times TensorRT FP16 at eight and 1.05 to 1.09 at thirty-two
///   (`evidence/TF-P02-104/gb10-ppocr-half-stages-20261204.md`, section 4).
///
/// sm_86, sm_89, AMD and the Apple GPU take a row only after their own guard and served A/B; the YOLOX and pose profiles missed
/// their guards on the GB10 and take none. Only the backends sent a graph plan ([`sends_graph_plan`]) see the word, and one that
/// does not read it answers storage `0`.
const HALF_ACTIVATION_CLASSES: &[(GraphClass, &str, u64)] = &[
    (class("yolo-face"), "sm121a", 0),
    (class("ppocr-det"), "sm121a", PPOCR_DET_NECK_CONV),
];

/// PP-OCRv5 detection's neck begins at its 34th Conv (the first lateral Conv on the backbone's outputs, ONNX node 364 of 526).
const PPOCR_DET_NECK_CONV: u64 = 34;

/// **The storage word of a half-stored graph** (ADR-0050 amendment of 2026-12-02, item 1): the activation roles' `parameters[1]`
/// beside `FP16`; `0` (`f32`) is every other plan's.
const HALF_ACTIVATION_STORAGE: u64 = 1;

/// **The compute-precision plan of a graph load** (ABI 22): the format its convolutions multiply their operands in, and the width
/// its activations rest in, as the two activation roles. An operator's `--precision exact` requires `f32`; otherwise the graph's
/// own default is preferred: half precision for a graph of a class [`SIXTEEN_BIT_CONV_CLASSES`] lists or a row of
/// [`HALF_ACTIVATION_CLASSES`] lists on the load's `target` (the second with the storage word), `f32` for any other. `class`
/// is the graph's class as its structure reads (`tenta_serving::graph::ServedFile::class`): the plan follows what the graph is,
/// never the name an operator serves it under, and every re-training of a measured export is planned as it. `target` is [`crate::backend::graph_target`]'s, `None` where no target is read. A written
/// `--activation-storage` replaces the table's storage word ([`stored_roles`]). The backend's answer names what ran.
pub(crate) fn graph_plan(
    class: Option<GraphClass>,
    speech: bool,
    target: Option<&str>,
    options: &Options,
) -> Vec<Role> {
    match speech_operands_of(class) {
        Some(operands) if speech => speech_plan_of(operands, options),
        _ => graph_plan_of(class, target, options),
    }
}

/// [`graph_plan`] for a graph of `class`, or of none, on `target`.
fn graph_plan_of(class: Option<GraphClass>, target: Option<&str>, options: &Options) -> Vec<Role> {
    graph_plan_listing(class, target, options, HALF_ACTIVATION_CLASSES)
}

/// [`graph_plan_of`] with `half_stored` as the table of [`HALF_ACTIVATION_CLASSES`]: a class it lists on `target` is planned
/// `FP16` with the storage word (the word stands only beside `FP16`, so a listed class computes its products in half too); a
/// row is its target's alone, so the class on another target, or on none read, is not listed.
fn graph_plan_listing(
    class: Option<GraphClass>,
    target: Option<&str>,
    options: &Options,
    half_stored: &[(GraphClass, &str, u64)],
) -> Vec<Role> {
    let listed = half_row(class, target, half_stored).map(|(_, _, from)| *from);
    let stored_half = listed.is_some();
    let sixteen =
        stored_half || class.is_some_and(|class| SIXTEEN_BIT_CONV_CLASSES.contains(&class));
    let (requirement, encoding) = if options.umbrella == Some(Umbrella::Exact) {
        (Role::REQUIRED, F32_ACTIVATION)
    } else if sixteen {
        (Role::PREFERRED, FP16)
    } else {
        (Role::PREFERRED, F32_ACTIVATION)
    };
    stored_roles(requirement, encoding, 0, listed, options)
}

/// The row of `half_stored` that lists `class` on `target`, if one does.
fn half_row<'t>(
    class: Option<GraphClass>,
    target: Option<&str>,
    half_stored: &'t [(GraphClass, &'t str, u64)],
) -> Option<&'t (GraphClass, &'t str, u64)> {
    let (class, on) = class.zip(target)?;
    half_stored
        .iter()
        .find(|(listed, row, _)| *listed == class && *row == on)
}

/// **A half-stored row's Conv lies in its class** (ADR-0050 amendment of 2026-12-04): `0` (the whole graph) or a Conv counted
/// from one up to the class's Conv count ([`tenta_serving::graph::class_convs`]); the `Err` names the row and the class.
///
/// The count is the export's, which is the program the backend serves wherever the host serves the export whole (every class a
/// row names today). A class whose profile cuts its export (MoveNet, the palm detector, the hand landmarks; `Profile::cut`) is
/// served as the cut program, whose Convs a backend counts: `class_convs` answers no count for it, so a row of such a class is
/// refused here until the cut program's count is listed beside its rule.
fn row_conv_holds(row: &(GraphClass, &str, u64)) -> Result<(), String> {
    let (class, on, from) = row;
    let convs = tenta_serving::graph::class_convs(*class);
    match convs {
        Some(convs) if *from <= convs as u64 => Ok(()),
        _ => Err(format!(
            "the half-stored row of {}-{} on {on} starts at Conv {from}, which the class does not run ({})",
            class.family,
            class.revision,
            convs.map_or_else(
                || "no count of the program it is served as is listed".to_owned(),
                |convs| format!("its {convs} Convs")
            )
        )),
    }
}

/// **A graph's two activation roles with their storage word**: `encoding` and its operand `terms` as the graph's plan chose
/// them, the storage word `1` beside `FP16` where the operator wrote `--activation-storage half` or, nothing written, where a
/// row lists the class on the load's target (`listed`, the Conv its storage starts at, written as `parameters[2]`: the ADR-0050
/// amendment of 2026-12-04; a written `half` is the whole graph, `0`); `--activation-storage f32` writes `0` everywhere. The word stands
/// only beside `FP16`: an `f32` plan is left as it is, so `half` never moves a graph's products to half precision too. A
/// written `half` that reaches the plan makes the whole entry required, its format with it, so a backend that does not
/// compute it refuses the load by name.
fn stored_roles(
    requirement: u32,
    encoding: u32,
    terms: u64,
    listed: Option<u64>,
    options: &Options,
) -> Vec<Role> {
    // the Conv the half storage starts at: a row's own where nothing is written, the whole graph under a written `half`
    let from = (encoding == FP16)
        .then_some(match options.activation_storage {
            Some(ActivationStorage::Half) => Some(0),
            Some(ActivationStorage::F32) => None,
            None => listed,
        })
        .flatten();
    let requirement = if from.is_some() && options.activation_storage.is_some() {
        Role::REQUIRED
    } else {
        requirement
    };
    let (storage, from) = from.map_or((0, 0), |from| (HALF_ACTIVATION_STORAGE, from));
    activation_roles(requirement, encoding, [terms, storage, from, 0])
}

/// **The plan a graph load under `realization` on `target` is sent** ([`graph_plan`] where [`sends_graph_plan`], else none;
/// `target` is [`crate::backend::graph_target`]'s). A written `--activation-storage half` that reaches the graph's plan on a
/// backend the host sends no graph plan (it computes its one `f32`-stored path) is the `Err`, naming the backend: refused,
/// never ignored.
///
/// A row of [`HALF_ACTIVATION_CLASSES`] that lists the graph's class on `target` is held to its class's Conv count first
/// ([`row_conv_holds`]): a row past it is refused by name, never sent.
///
/// # Errors
/// A half storage the backend is never asked for; a half-stored row whose Conv the class does not run.
pub(crate) fn graph_plan_sent(
    class: Option<GraphClass>,
    speech: bool,
    realization: &str,
    target: Option<&str>,
    options: &Options,
) -> Result<Option<Vec<Role>>, String> {
    if !speech && let Some(row) = half_row(class, target, HALF_ACTIVATION_CLASSES) {
        row_conv_holds(row)?;
    }
    if sends_graph_plan(realization, speech) {
        return Ok(Some(graph_plan(class, speech, target, options)));
    }
    // a backend sent no plan: the plan is built only to judge a written `half`
    if options.activation_storage != Some(ActivationStorage::Half) {
        return Ok(None);
    }
    if half_stored(&graph_plan(class, speech, target, options)) {
        return Err(format!(
            "--activation-storage half: the {realization} backend computes this graph with its activations in f32 \
             and stores none in binary16"
        ));
    }
    Ok(None)
}

/// Whether a graph's plan stores its activations as binary16 (the storage word beside `FP16`).
fn half_stored(plan: &[Role]) -> bool {
    plan.iter().any(|entry| {
        entry.role == role::PROMPT_ACTIVATION
            && entry.encoding == FP16
            && entry.parameters[1] == HALF_ACTIVATION_STORAGE
    })
}

/// **The load line of a graph's activation storage**, from the plan the backend answered: under a written `--activation-storage`,
/// which graphs it reached (`stored=half`) and which it left as they are (`stored=f32`; under `half`, a graph whose plan is `f32`,
/// `reason=f32-products`); with nothing written, a graph the backend answered half-stored by a row of [`HALF_ACTIVATION_CLASSES`]
/// (`written=none stored=half`). `None` where nothing was written and the answer is `f32`-stored.
pub(crate) fn activation_storage_line(
    name: &str,
    plan: &[Role],
    options: &Options,
) -> Option<String> {
    let stored = if half_stored(plan) { "half" } else { "f32" };
    let written = match options.activation_storage {
        Some(ActivationStorage::Half) => "half",
        Some(ActivationStorage::F32) => "f32",
        None if stored == "half" => "none",
        None => return None,
    };
    let reason = if written == "half" && stored == "f32" {
        " reason=f32-products"
    } else {
        ""
    };
    Some(format!(
        "tenta activation_storage load={name} written={written} stored={stored}{reason}"
    ))
}

/// **The operand terms of a graph's `FP16` activation roles** (`parameters[0]`, ADR-0050 amendment of 2026-12-01): `0`, the
/// pair road of 2026-11-04 (every operand two binary16 terms, the Convs alone); [`ONE_OPERAND_TERM`], one binary16 term an
/// operand, the Convs and the MatMuls, the sums `f32`; [`PAIRS_ON_BOTH`], the pairs on the Convs and on the MatMuls (the amendment
/// of 2026-12-04).
pub(crate) const ONE_OPERAND_TERM: u64 = 1;

/// The term count of the pairs on a speech graph's Convs and MatMuls (ADR-0050 amendment of 2026-12-04): two binary16 terms an
/// operand, as the pair road's Convs, and the MatMuls on the matrix unit in the same pairs where a backend's rule takes them.
pub(crate) const PAIRS_ON_BOTH: u64 = 2;

/// The term count of one binary16 term on a speech graph's Conv inputs and two on their weights and on its MatMuls (ADR-0050
/// amendment of 2026-12-16, the Convs' inputs on one term): two products a 16-step on a Conv where the pairs run three, the MatMuls
/// as [`PAIRS_ON_BOTH`]'s.
pub(crate) const CONV_INPUTS_ONE_TERM: u64 = 3;

/// **What a speech graph's products multiply** (ADR-0050 amendment of 2026-12-01).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the words the default does not name stay the served gate's candidates"
    )
)]
pub(crate) enum SpeechOperands {
    /// `f32` operands.
    Exact,
    /// Two binary16 terms an operand, the Convs alone (`FP16`, no term count).
    Pairs,
    /// Two binary16 terms an operand, the Convs and the MatMuls ([`PAIRS_ON_BOTH`]).
    PairsOnBoth,
    /// One binary16 term an operand, the Convs and the MatMuls ([`ONE_OPERAND_TERM`]).
    OneTerm,
    /// One binary16 term on the Convs' inputs, two on their weights and on the MatMuls ([`CONV_INPUTS_ONE_TERM`]).
    ConvInputsOneTerm,
}

/// **A speech graph's default operands, by its class** (the owner's decision of 2026-12-01; ADR-0070 extended to
/// `onnx-graph`): 16-bit operands with `f32` sums once the sound-quality gate (the served audio against the `f32` road, ONNX
/// Runtime's TF32 default the bar) held on the backends that compute them.
/// - **Supertonic-3's vector estimator takes one term on its Convs' inputs** and the pairs on their weights and on its MatMuls
///   ([`SpeechOperands::ConvInputsOneTerm`], ADR-0050 amendment of 2026-12-16, the Conv inputs' one term): two products a Conv 16-step
///   where the pairs ([`SpeechOperands::PairsOnBoth`], the amendment of 2026-12-04) run three. On sm_86 it holds the bar by 6.0 dB on
///   the spectrogram's p10 (37.7) and 5.2 dB on the waveform's (27.67)
///   (`evidence/TF-P02-104/sm86-speech-conv-inputs-one-term-20261216.md`). One term on every operand fails the bar there (spectrogram
///   p10 27.4 dB, waveform 16.8 against 22.5; its five flow steps compound the error), and so do one term on the Convs (30.35) and
///   one term on their weights (31.6): the weights' remainder carries the error.
/// - **Its vocoder takes one term** ([`SpeechOperands::OneTerm`], ADR-0050 amendment of 2026-12-16): on sm_86 it clears the
///   bar by 16.2 dB on the spectrogram's p10 (47.9) and 15.1 dB on the waveform's (37.6), and Polish serves 2.5 % more at eight
///   clients than the pairs, level at one (`evidence/TF-P02-104/sm86-speech-oneterm-by-graph-20261216.md`).
///
/// Its duration predictor and text encoder move a clip's length (the GB10's served gate, ADR-0050 amendment of 2026-12-01), so
/// they are no row: they are planned as any other graph of no row, and every re-training of the bundle is planned as it. The
/// Apple GPU answers every word with its exact kernels. `--precision exact` requires `f32` on every row.
const SPEECH_OPERANDS: &[(GraphClass, SpeechOperands)] = &[
    (
        class("supertonic-vector-estimator"),
        SpeechOperands::ConvInputsOneTerm,
    ),
    (class("supertonic-vocoder"), SpeechOperands::OneTerm),
];

/// **The speech operands a graph of `class` takes** ([`SPEECH_OPERANDS`]); `None` for a class of no row.
fn speech_operands_of(class: Option<GraphClass>) -> Option<SpeechOperands> {
    let class = class?;
    SPEECH_OPERANDS
        .iter()
        .find(|(row, _)| *row == class)
        .map(|&(_, operands)| operands)
}

/// **Whether a graph of `class` takes the speech default** (a row of [`SPEECH_OPERANDS`]).
pub(crate) fn takes_speech_operands(class: Option<GraphClass>) -> bool {
    speech_operands_of(class).is_some()
}

/// **The plan of a speech graph that takes the speech default**: `operands` as [`SpeechOperands`] names them, and `f32`
/// required under `--precision exact`.
fn speech_plan_of(operands: SpeechOperands, options: &Options) -> Vec<Role> {
    if options.umbrella == Some(Umbrella::Exact) {
        return activation_roles(Role::REQUIRED, F32_ACTIVATION, [0; 4]);
    }
    // no speech graph is listed among the half-stored profiles: only a written `--activation-storage half` stores one in half
    match operands {
        SpeechOperands::Exact => stored_roles(Role::PREFERRED, F32_ACTIVATION, 0, None, options),
        SpeechOperands::Pairs => stored_roles(Role::PREFERRED, FP16, 0, None, options),
        SpeechOperands::PairsOnBoth => {
            stored_roles(Role::PREFERRED, FP16, PAIRS_ON_BOTH, None, options)
        }
        SpeechOperands::OneTerm => {
            stored_roles(Role::PREFERRED, FP16, ONE_OPERAND_TERM, None, options)
        }
        SpeechOperands::ConvInputsOneTerm => {
            stored_roles(Role::PREFERRED, FP16, CONV_INPUTS_ONE_TERM, None, options)
        }
    }
}

/// The two activation roles of a graph load, one format (a graph has one pass).
fn activation_roles(requirement: u32, encoding: u32, parameters: [u64; 4]) -> Vec<Role> {
    [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION]
        .into_iter()
        .map(|which| Role::request(which, requirement, encoding, parameters))
        .collect()
}

/// Whether a graph load under `realization` is sent a compute-precision plan: every graph on the NVIDIA backend, a speech graph
/// (`speech`) on the Apple GPU (ADR-0050 amendment of 2026-12-01: the pin hashes the answered plan, so its detection graphs, which
/// compute their one path, keep the pins they always had); the other backends compute their one path and are sent none.
pub(crate) fn sends_graph_plan(realization: &str, speech: bool) -> bool {
    realization == tenta_serving::graph::NVIDIA_REALIZATION_ID
        || (speech && realization == tenta_serving::graph::APPLE_GPU_REALIZATION_ID)
}

/// **The grid a shared prefix may end on that the backend declared for one model** in that model's effective plan's
/// prompt-pass entry (`parameters[1]`, ADR-0052 amendment); zero when it declared none or the backend offers no plan.
/// Read from each model's own plan ([`crate::serve::ResidentServing::on_radix_grid`]): a grid is a model's, never the
/// process's.
pub(crate) fn reuse_grid_of(plan: Option<&[Role]>) -> usize {
    plan.and_then(|plan| plan.iter().find(|entry| entry.role == role::PROMPT_PASS))
        .map_or(0, |entry| entry.parameters[1] as usize)
}

/// **What the engines compute, as the backend's effective plan says** (ABI 22
/// `get_precision_plan`): the S21 words of each part, with the reason a part differs from what was
/// asked.
#[must_use]
pub(crate) fn effective_of(plan: &[Role]) -> Effective {
    let of = |id: u32| plan.iter().find(|entry| entry.role == id);
    let reason = |entry: Option<&Role>| {
        entry
            .filter(|entry| !entry.honoured())
            .map(|entry| reason_word_static(entry.reason))
    };
    let prompt_entry = of(role::PROMPT_ACTIVATION);
    // a decode pass's `INT8` activations are only ever the per-token road (a listed profile kind's default), so an `INT8`
    // prompt beside them is that road too
    let decode_entry = of(role::DECODE_ACTIVATION);
    let decode_int8 = decode_entry.is_some_and(|entry| entry.encoding == INT8);
    let prompt = if decode_int8 && prompt_entry.is_some_and(|entry| entry.encoding == INT8) {
        "int8-token"
    } else if prompt_entry.is_some_and(|entry| entry.encoding == FP8_E4M3) {
        "fp8"
    } else if prompt_entry.is_some_and(|entry| entry.encoding == Q8_BLOCKS) {
        // the CPU decoders' integer products (activations quantised to Q8 blocks): not the exact path, and the line says so
        "q8"
    } else if prompt_entry.is_some_and(|entry| entry.encoding == INT8) {
        // the Apple GPU's W8A8 prompt product (activations quantised to int8 under a scale a token); a listed profile
        // kind's per-token road asked of the prompt alone where [`Effective::token_int8`] names it
        "w8a8"
    } else if prompt_entry.is_some_and(|entry| entry.encoding == tenta_serving::plugin::PLAN_BF16) {
        // bf16 operands in the prompt products (the Apple GPU Stream program's expert tiles by default, as MLX; ADR-0050
        // amendment of 2026-12-10): not the exact path, and the line says so
        "bf16"
    } else if prompt_entry
        .is_some_and(|entry| entry.honoured() && (entry.encoding, entry.parameters[0]) == (FP16, 1))
    {
        // binary16 operands in a prompt's linear projections (NemoChonk Nano on NVIDIA; ADR-0050 amendment of 2026-12-22)
        "fp16"
    } else {
        "exact"
    };
    let head = of(role::VOCABULARY_HEAD);
    let exchange = of(role::TENSOR_PARALLEL_EXCHANGE);
    // the layers' `Q8_0` copy honoured (role 26, the operator's `q8-copy`): not the exact path, and the line says so; the
    // head's copy alone is the measured default that holds the bar and stays `exact` here
    let layers_copied = of(role::WEIGHT_COPY).is_some_and(|entry| {
        entry.honoured() && entry.parameters[1] & role::WEIGHT_COPY_LAYER_MATRICES != 0
    });
    let decode = match (
        head.is_some_and(|entry| entry.encoding == MXFP4),
        exchange.is_some_and(|entry| entry.encoding == FP8_E4M3),
    ) {
        (true, true) => "fp8-exchange",
        (true, false) => "fp8",
        _ if layers_copied => "q8-copy",
        _ if decode_int8 => "int8-token",
        _ if decode_entry.is_some_and(|entry| entry.encoding == INT16) => "int16",
        _ => "exact",
    };
    let kv_cache = if of(role::KV_CACHE_KEY).is_some_and(|entry| entry.encoding == FP8_E4M3) {
        "fp8"
    } else {
        "f16"
    };
    Effective {
        prompt: (prompt, reason(prompt_entry)),
        // the head's reason, else the decode activations' (a listed kind's road a backend did not compute)
        decode: (decode, reason(head).or_else(|| reason(decode_entry))),
        kv_cache,
        exchange: "none",
        chunk: of(role::PROMPT_PASS).map_or(0, |entry| entry.parameters[0] as usize),
        decode_activation: match of(role::DECODE_ACTIVATION).map(|entry| entry.encoding) {
            Some(FP8_E4M3) => "fp8",
            // the CPU decoders' integer product for a decode token and the head: not the exact path, and the line says so
            Some(Q8_BLOCKS) => "q8",
            Some(INT8) => "int8-token",
            Some(INT16) => "int16",
            _ => "exact",
        },
    }
}

/// **What a sealed model's plan says for the mixed-round decision** (TF-P02-128, review M2): whether every compute part
/// the effective plan names is exact (the prompt pass's activations, the decode head and the exchange: no FP8 or W4A8
/// prompt products, no lossy FP8 head, no compressed exchange), and the key/value cache encoding (`"f16"` or
/// `"fp8"`). A backend's mixed-round proof holds for the exact compute plan and the cache encodings it names; a backend
/// that offers no plan computes the native path (exact, f16). A prompt chunk's row reads the exact head (ADR-0058 §2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ServedMixedPlan {
    pub(crate) exact_compute: bool,
    /// True when the effective plan answers `bf16` on `prompt-activation` while every decode/exchange compute part
    /// stays exact or `q8-copy` (ADR-0050 amendment of 2026-12-13: NVIDIA dense Gemma 4 BF16 intermediate activations,
    /// proven bit-invariant for mixed riders in `gemma4_step::the_bf16_activations_road_is_bit_invariant`).
    pub(crate) prompt_bf16: bool,
    pub(crate) kv_cache: &'static str,
    /// The widest prompt word the backend took (`prompt-pass` `parameters[2]` of its effective plan), zero for none.
    pub(crate) offered_word: usize,
}

#[must_use]
pub(crate) fn served_mixed_plan(plan: Option<&[Role]>) -> ServedMixedPlan {
    plan.map_or(
        ServedMixedPlan {
            exact_compute: true,
            prompt_bf16: false,
            kv_cache: "f16",
            offered_word: 0,
        },
        |plan| {
            let effective = effective_of(plan);
            // the per-token INT8 road is a function of each row alone in every pass width (each backend's permanent
            // card test), as the `Q8_0` copy is
            let decode_in_scope = matches!(effective.decode.0, "exact" | "q8-copy" | "int8-token")
                && effective.decode_activation != "q8";
            ServedMixedPlan {
                // the layers' `Q8_0` copy (`q8-copy`) is lossy and a function of each row alone, in every row count
                // (`a_copied_rows_product_is_its_own_alone_and_in_every_row_count`): a decode row beside a prompt is its
                // bits alone, which is all the mixed-round proof reads
                exact_compute: matches!(effective.prompt.0, "exact" | "int8-token")
                    && decode_in_scope,
                prompt_bf16: effective.prompt.0 == "bf16" && decode_in_scope,
                kv_cache: effective.kv_cache,
                offered_word: plan
                    .iter()
                    .find(|entry| entry.role == role::PROMPT_PASS)
                    .map_or(0, |entry| entry.parameters[2] as usize),
            }
        },
    )
}

/// **The widest verify pass a sealed model's serving shapes** (`batch-invariance-20261023`,
/// fix 1): [`tenta_serving::execute::COMPRESSED_EXCHANGE_PASS_ROWS`] for a model whose tensor group
/// exchanges its partials in E4M3 (`--decode-precision fp8-exchange`), as its composition (ABI 24)
/// answers after the load, and zero — the serving default — for every other model.
pub(crate) fn widest_verify_pass(
    session: &crate::plugin_session::PluginSession,
) -> std::io::Result<usize> {
    Ok(session
        .composition()?
        .filter(compresses_exchange)
        .map_or(0, |_| tenta_serving::execute::COMPRESSED_EXCHANGE_PASS_ROWS))
}

/// Whether a composition is a tensor group whose exchange is compressed.
pub(crate) fn compresses_exchange(
    composition: &tenta_serving::plugin::TensorCompositionRepr,
) -> bool {
    composition.ranks > 1
        && composition.exchange_encoding
            == tenta_serving::plugin::TensorCompositionRepr::ENCODING_E4M3
}

/// The AMD prompt decision in resolve_plan. An FP8 cache alone never disables staging.
pub(crate) fn amd_fp8_prompt(plan: &[Role]) -> bool {
    plan.iter()
        .find(|entry| entry.role == role::PROMPT_ACTIVATION)
        .is_some_and(|entry| entry.encoding == FP8_E4M3 && entry.parameters[0] == 0)
}

#[test]
fn amd_staging_follows_the_prompt_activation_alone() {
    let entry = |id| Role::request(id, Role::PREFERRED, FP8_E4M3, [0; 4]);
    assert!(!amd_fp8_prompt(&[entry(role::DECODE_ACTIVATION)]));
    assert!(amd_fp8_prompt(&[entry(role::PROMPT_ACTIVATION)]));
}

/// **Whether this process's load plan asks a tensor group to compress its exchange**, before any
/// load: the slot count a server derives is held to the compressed exchange's width then
/// ([`tenta_serving::execute::COMPRESSED_EXCHANGE_PASS_ROWS`]), so no batched step is wider than
/// the exchange compresses either.
pub(crate) fn plan_compresses_exchange() -> bool {
    load_plan().is_some_and(|plan| {
        plan.iter()
            .any(|entry| entry.role == role::TENSOR_PARALLEL_EXCHANGE && entry.encoding == FP8_E4M3)
    })
}

/// **Whether this process's load plan asks for the lossy decode head** (`--decode-precision fp8`, the W4A4
/// MXFP4 model's declared `auto`): its verify passes read an MXFP4 copy of the head, which an AMD drafter's
/// attach builds ([`crate::backend::drafter_attach_bytes`]). No plan (a test) asks for none.
pub(crate) fn plan_lossy_head() -> bool {
    load_plan().is_some_and(|plan| {
        plan.iter()
            .any(|entry| entry.role == role::VOCABULARY_HEAD && entry.encoding == MXFP4)
    })
}

/// [`reason_word`] for the reasons version 1 names, as a static word.
fn reason_word_static(reason: u32) -> &'static str {
    Role::reason_name(reason).unwrap_or("unnamed-reason")
}

/// **Refuses a required entry the backend's effective plan did not honour** (ADR-0050 rule 4): a
/// run that asked for one thing must not serve another. A developer variable's outcome is the
/// variable's (`DEVELOPER_OVERRIDE`), never a refusal; a preferred part may fall back, and the line
/// says why.
///
/// # Errors
///
/// The role, what ran instead and why.
pub(crate) fn plan_honoured(effective: &[Role]) -> Result<(), String> {
    match effective
        .iter()
        .find(|entry| entry.requirement == Role::REQUIRED && !entry.honoured())
    {
        Some(entry) => Err(format!(
            "the plan requires {}, and the backend computes it {} ({}); nothing is served. \
             Choose the exact part for it, or --precision auto to let the model fall back",
            role::name(entry.role).unwrap_or("an unknown role"),
            encoding_word(entry.encoding),
            reason_word(entry.reason)
        )),
        None => Ok(()),
    }
}

/// **What a load was offered of the two key/value stores below its device, and what its backend's pool took** (ADR-0069
/// amendment of 2026-11-25, decision 6: a grant is an offer, the echo is the take). Read off the plan the load was sent
/// and the backend's effective plan after it: a store the pool took is echoed with its bytes (`kv-host-store` and
/// `kv-disk-store`, `parameters[0]`), one it cut nothing from is absent or echoed zero (a pool whose engine streams
/// nothing for this model, a grant under one extent or one slot). A host store
/// one load was offered whole and took less of is given back to the RAM plan
/// (`memory_ceiling::hold_kv_host_store_to`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StoresTaken {
    pub(crate) host_asked: u64,
    pub(crate) host_taken: u64,
    pub(crate) disk_asked: u64,
    pub(crate) disk_taken: u64,
}

impl StoresTaken {
    /// The two stores of the plan `asked` of a load and of its backend's `effective` answer.
    pub(crate) fn of(asked: &[Role], effective: &[Role]) -> Self {
        let bytes = |plan: &[Role], role: u32| {
            plan.iter()
                .find(|entry| entry.role == role)
                .map_or(0, |entry| entry.parameters[0])
        };
        Self {
            host_asked: bytes(asked, role::KV_HOST_STORE),
            host_taken: bytes(effective, role::KV_HOST_STORE),
            disk_asked: bytes(asked, role::KV_DISK_STORE),
            disk_taken: bytes(effective, role::KV_DISK_STORE),
        }
    }

    /// Whether the load was offered either store (its line is printed then).
    pub(crate) const fn offered(&self) -> bool {
        self.host_asked > 0 || self.disk_asked > 0
    }

    /// The line's fields: `host_asked= host_taken= disk_asked= disk_taken=`, in bytes.
    pub(crate) fn fields(&self) -> String {
        format!(
            "host_asked={} host_taken={} disk_asked={} disk_taken={}",
            self.host_asked, self.host_taken, self.disk_asked, self.disk_taken
        )
    }

    /// **Refuses a written disk tier the pool took nothing of**: the role is written only under `--nvme` (no byte goes
    /// to disk unless it is written), so a start that would serve without it serves something the operator did not
    /// ask for. A host store offered and not taken is no refusal: it is the default's offer, and its line says so.
    ///
    /// # Errors
    ///
    /// The bytes written and that none were taken.
    pub(crate) fn written_tier_taken(&self) -> Result<(), String> {
        if self.disk_asked > 0 && self.disk_taken == 0 {
            return Err(format!(
                "--nvme names a key/value disk tier of {} bytes and this model's pool took none of it (its engine \
                 streams no key/value below the device for this model, or the store it would lie below holds no \
                 slot); nothing is served. Serve without the key/value disk tier, or give the tier's store room (--ram, a larger --nvme)",
                self.disk_asked
            ));
        }
        Ok(())
    }
}

impl Resolved {
    /// What the operator's options say of the tensor group's exchange: `native` (the backend's own, named after the load
    /// by `effective_exchange`), `bf16`, `f32` or the compressed `e4m3-block16` of `--decode-precision fp8-exchange`.
    pub(crate) const fn exchange_word(&self) -> &'static str {
        match (self.exchange, self.decode.0) {
            (Some(ExchangeFormat::Bf16), _) => "bf16",
            (Some(ExchangeFormat::F32), _) => "f32",
            (None, Decode::Fp8Exchange) => "e4m3-block16",
            (None, _) => "native",
        }
    }
}

impl Prompt {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Fp8 => "fp8",
            Self::Q8 => "q8",
            Self::W8a8 => "w8a8",
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::Int8Token => "int8-token",
        }
    }
}

impl Decode {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Fp8 => "fp8",
            Self::Fp8Exchange => "fp8-exchange",
            Self::Q8Copy => "q8-copy",
            Self::Int8Token => "int8-token",
            Self::Int16 => "int16",
        }
    }
}

impl KvCache {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Fp8 => "fp8",
        }
    }
}

/// **The parts a model's declared default precision chooses**, each chosen by the model.
fn declared_of(lineage: &PrecisionLineage) -> Resolved {
    Resolved {
        prompt: (
            if lineage.prompt_fp8 {
                Prompt::Fp8
            } else {
                Prompt::Exact
            },
            Chooser::Model,
        ),
        decode: (
            match lineage.decode_level {
                0 => Decode::Exact,
                1 => Decode::Fp8,
                _ => Decode::Fp8Exchange,
            },
            Chooser::Model,
        ),
        kv_cache: (
            if lineage.cache_fp8 {
                KvCache::Fp8
            } else {
                KvCache::F16
            },
            Chooser::Model,
        ),
        state: None,
        attention: None,
        exchange: None,
        accumulate: None,
        drafter_split: None,
        delta_split: None,
        decode_activation: None,
        prompt_products_only: false,
    }
}

/// **The model-derived default of a set of models**: the one every model declares, the exact path
/// when they all declare it or two disagree. The second answer says whether they disagreed: two
/// declarations that resolve to the same parts agree, whatever their profiles say.
fn model_default(models: &[ModelClass]) -> (Option<Resolved>, bool) {
    let parts = |resolved: &Resolved| (resolved.prompt.0, resolved.decode.0, resolved.kv_cache.0);
    let declared = |profile: &ModelClass| {
        profile
            .default_precision()
            .map(declared_of)
            .filter(Resolved::is_lossy)
    };
    let mut answers = models.iter().map(declared);
    let Some(first) = answers.next() else {
        return (None, false);
    };
    let exact = parts(&Resolved::EXACT);
    let key = |answer: &Option<Resolved>| answer.as_ref().map_or(exact, parts);
    if answers.all(|other| key(&other) == key(&first)) {
        (first, false)
    } else {
        (None, true)
    }
}

/// **The lineage every model of a set declares**, where they agree on one ([`model_default`]'s answer).
fn declared_lineage(models: &[ModelClass]) -> Option<&'static PrecisionLineage> {
    model_default(models)
        .0
        .and(models.first().and_then(|model| model.default_precision()))
}

/// **Whether a release's declared FP8 cache replaces `cache`** (ADR-0050 amendment of 2026-12-15): where the backend takes
/// a release's declaration (`takes`), every model is a release that declares it
/// ([`tenta_serving::ModelClass::release_cache_fp8`]) and no option wrote the cache (`--kv-cache`, `--precision`).
pub(crate) fn release_cache_default(
    cache: (KvCache, Chooser),
    takes: bool,
    models: &[ModelClass],
) -> bool {
    takes
        && matches!(cache.1, Chooser::Model | Chooser::Exact)
        && !models.is_empty()
        && models.iter().all(|model| model.release_cache_fp8)
}

/// **Whether the models' declared FP8 cache goes with their prompt** (Gemma 4 31B's, ADR-0050 amendment of 2026-12-07): a
/// tensor group keeps the half-precision cache there on a backend whose ranks do not cut it
/// (`Backend::group_reads_a_models_fp8_cache`).
pub(crate) fn declared_cache_goes_with_prompt(models: &[ModelClass]) -> bool {
    declared_lineage(models).is_some_and(|lineage| lineage.cache_with_prompt)
}

/// **The one key/value cache every backend holds a model of `models` in**, none where it has a choice: NemoChonk Nano's FP8
/// E4M3 (ADR-0050 amendments of 2026-12-21 and 2026-12-27). It is the family's and not a file's declaration, so a quantization or a
/// fine-tune that says nothing of its cache is served too.
pub(crate) fn only_cache(models: &[ModelClass]) -> Option<KvCache> {
    models
        .iter()
        .any(|m| m.kind == tenta_serving::ResidentProfileKind::NemoChonkNano)
        .then_some(KvCache::Fp8)
}

/// A BF16 prompt for the authenticated Nano release multiplies one rounded
/// term per activation. The original FP32 values and the weights stay intact.
/// Other BF16 plans retain their own parameter words.
pub(crate) fn nano_release_prompt_terms(plan: &mut [Role]) {
    for entry in plan.iter_mut().filter(|entry| {
        entry.role == role::PROMPT_ACTIVATION
            && entry.encoding == tenta_serving::plugin::PLAN_BF16
            && entry.parameters == [0; 4]
    }) {
        entry.parameters[0] = 1;
    }
}

#[test]
fn the_single_bfloat_word_only_marks_the_nano_prompt_products() {
    let source = Resolved {
        prompt: (Prompt::Bf16, Chooser::Option),
        kv_cache: (KvCache::Fp8, Chooser::Only),
        ..Resolved::EXACT
    };
    assert!(check_nano_release(&source, false).is_ok());
    let mut plan = plan_of(&source, 256, false, false);
    let initial = plan.clone();
    nano_release_prompt_terms(&mut plan);
    assert_eq!(
        plan.iter()
            .filter(|r| r.role == role::PROMPT_ACTIVATION)
            .count(),
        1
    );
    for (before, after) in initial.into_iter().zip(&plan) {
        if before.role == role::PROMPT_ACTIVATION {
            assert_eq!(before.encoding, tenta_serving::plugin::PLAN_BF16);
            assert_eq!(before.parameters, [0; 4]);
            let mut required = before;
            required.parameters[0] = 1;
            assert_eq!(*after, required);
        } else {
            assert_eq!(*after, before);
        }
    }
    for kind in [Prompt::Exact, Prompt::Fp16] {
        let other = Resolved {
            prompt: (kind, Chooser::Option),
            ..source
        };
        let mut plan = plan_of(&other, 256, false, false);
        let initial = plan.clone();
        nano_release_prompt_terms(&mut plan);
        assert_eq!(plan, initial);
    }
}

/// Keep the text release separate from GGUF sidecars and products.
/// A requested conversion must fail before placement or attachment.
pub(crate) fn check_nano_release(plan: &Resolved, tower: bool) -> Result<(), String> {
    if tower {
        return Err("The Nano safetensors release serves text only. Remove --mmproj.".to_owned());
    }
    if plan.prompt.0 == Prompt::Q8 {
        return Err(
            "Nano safetensors does not use Q8 prompt blocks. Remove --prompt-precision q8."
                .to_owned(),
        );
    }
    if matches!(plan.prompt.0, Prompt::W8a8 | Prompt::Int8Token) {
        return Err(
            "Nano safetensors keeps the original matrices. Use --prompt-precision exact."
                .to_owned(),
        );
    }
    if plan.decode_activation == Some(DecodeActivationFormat::Q8) {
        return Err(
            "Nano safetensors does not use Q8 decoding. Remove --decode-activation-precision q8."
                .to_owned(),
        );
    }
    if matches!(
        plan.decode.0,
        Decode::Q8Copy | Decode::Fp8 | Decode::Fp8Exchange | Decode::Int8Token
    ) {
        return Err(
            "Nano safetensors keeps the original BF16 head. Use --decode-precision exact."
                .to_owned(),
        );
    }
    Ok(())
}

#[test]
fn original_nano_keeps_its_head_cache_and_matrix_types_separate() {
    let source = Resolved {
        kv_cache: (KvCache::Fp8, Chooser::Only),
        ..Resolved::EXACT
    };
    assert!(check_nano_release(&source, false).is_ok());
    assert!(
        check_nano_release(&source, true)
            .unwrap_err()
            .contains("--mmproj")
    );
    let prompt = Resolved {
        prompt: (Prompt::Q8, Chooser::Option),
        ..source
    };
    assert!(
        check_nano_release(&prompt, false)
            .unwrap_err()
            .contains("--prompt-precision")
    );
    for mode in [Prompt::W8a8, Prompt::Int8Token] {
        let prompt = Resolved {
            prompt: (mode, Chooser::Option),
            ..source
        };
        assert!(
            check_nano_release(&prompt, false)
                .unwrap_err()
                .contains("--prompt-precision")
        );
    }
    let decode = Resolved {
        decode_activation: Some(DecodeActivationFormat::Q8),
        ..source
    };
    assert!(
        check_nano_release(&decode, false)
            .unwrap_err()
            .contains("--decode-activation-precision")
    );
    for mode in [
        Decode::Q8Copy,
        Decode::Fp8,
        Decode::Fp8Exchange,
        Decode::Int8Token,
    ] {
        let head = Resolved {
            decode: (mode, Chooser::Option),
            ..source
        };
        assert!(
            check_nano_release(&head, false)
                .unwrap_err()
                .contains("BF16")
        );
    }
}

/// [`resolve_parts`], with the cache of a model that has one form alone ([`only_cache`]): it is served where nothing is written,
/// `--precision exact` included, and another one written is refused by name.
///
/// # Errors
///
/// Those of [`resolve_parts`], or a written cache the model has not.
pub(crate) fn resolve(
    options: &Options,
    models: &[ModelClass],
    takes_precision: bool,
    cache_alone: bool,
) -> Result<Resolved, String> {
    let mut resolved = resolve_parts(options, models, takes_precision, cache_alone)?;
    if let Some(only) = only_cache(models) {
        if options.kv_cache.is_some_and(|written| written != only) {
            return Err(format!(
                "NemoChonk Nano holds its keys and values in FP8 E4M3 alone, whichever backend serves it: leave --kv-cache out, or write \
                 --kv-cache {}",
                only.as_str()
            ));
        }
        if resolved.kv_cache != (only, Chooser::Option) {
            resolved.kv_cache = (only, Chooser::Only);
        }
    }
    Ok(resolved)
}

/// **Resolves the options against the models a process serves.**
///
/// `takes_precision` is false for every command but `serve`, `run`, a `quality` with a precision word and a `bench` or `gate` of a
/// model that has one cache alone ([`only_cache`]), and for a backend that computes only the exact path: those resolve to the exact path, and an option written for them
/// is refused rather than ignored. `--activation-storage` is the exception: it is a graph model's option, judged at each graph's
/// load (a `half` no backend computes there is refused by name), and a command or a model that loads no graph has nothing it
/// reaches, as `--help` says. A lossy prompt or decode part asked for a model whose products
/// do not read MXFP4 activations is refused too: there is nothing for it to narrow, and answering a
/// request for FP8 with the exact path would be a run that asked for one thing and got another.
/// `cache_alone` is true for a backend whose FP8 is the key/value cache alone: `--precision fp8` names that cache,
/// a model's declared default does not apply, and an FP8 prompt or decode part is refused by name.
///
/// # Errors
///
/// An option the command does not take, an FP8 part for a model that has no MXFP4 products, or an FP8 prompt or decode part on
/// a `cache_alone` backend.
fn resolve_parts(
    options: &Options,
    models: &[ModelClass],
    takes_precision: bool,
    cache_alone: bool,
) -> Result<Resolved, String> {
    if !takes_precision {
        // the recurrent state's storage is the one option a backend that computes the exact path only may take
        // (it answers the plan: a backend that offers no plan group refuses a lowered state by name)
        // **the opt-outs of a release's declared cache are every command's** (ADR-0050 amendment of 2026-12-15): `run`,
        // `bench` and `gate` are `serve` without the socket, so `--kv-cache f16` and `--precision exact` keep half
        // precision there too; they ask for nothing this branch does not compute
        let opts_out =
            options.kv_cache == Some(KvCache::F16) || options.umbrella == Some(Umbrella::Exact);
        let others = Options {
            state: None,
            attention: None,
            exchange: None,
            accumulate: None,
            drafter_split: None,
            decode_activation: None,
            // a graph model's option: the graph loads read it ([`graph_plan`]), and no decoder does
            activation_storage: None,
            umbrella: options
                .umbrella
                .filter(|umbrella| *umbrella != Umbrella::Exact),
            kv_cache: options.kv_cache.filter(|cache| *cache != KvCache::F16),
            ..*options
        };
        if others.any() {
            return Err(
                "--precision, --prompt-precision, --decode-precision and --kv-cache are options of \
                 `tenta serve`, `tenta run` and `tenta quality` on the amd, apple-gpu, cpu and nvidia backends"
                    .to_owned(),
            );
        }
        let mut resolved = Resolved::EXACT;
        if opts_out {
            resolved.kv_cache = (KvCache::F16, Chooser::Option);
        }
        // `--precision exact` is the operator's word on the prompt and the decode too, as `serve` and `run` read it, so
        // no default a model or a backend lists (a W8A8, bf16 or per-token INT8 road) replaces them
        if options.umbrella == Some(Umbrella::Exact) {
            resolved.prompt = (Prompt::Exact, Chooser::Option);
            resolved.decode = (Decode::Exact, Chooser::Option);
        }
        if let Some(state) = options.state {
            resolved.state = state;
        }
        if let Some(attention) = options.attention {
            resolved.attention = attention;
        }
        if let Some(exchange) = options.exchange {
            resolved.exchange = exchange;
        }
        if let Some(accumulate) = options.accumulate {
            resolved.accumulate = accumulate;
        }
        if options.drafter_split.is_some() {
            resolved.drafter_split = options.drafter_split;
        }
        // **The decode passes' activations are an instrument's too** (TF-P02-104): `tenta agreement` holds the option's
        // tokens to the native path's, the one part changed; a backend that offers no such row refuses the required entry
        resolved.decode_activation = options.decode_activation;
        if resolved.decode_activation == Some(DecodeActivationFormat::Fp8)
            && let Some(model) = models
                .iter()
                .find(|model| model.activation != ActivationFormat::Mxfp4Block32)
        {
            return Err(format!(
                "{} needs W4A4 activations for this option. Remove --decode-activation-precision fp8.",
                model.family.architecture()
            ));
        }
        return Ok(resolved);
    }
    // a backend whose FP8 is the cache alone answers the exact path where nothing is written, whatever a model declares
    let declared = if cache_alone {
        None
    } else {
        model_default(models).0
    };
    let mut resolved = match options.umbrella {
        Some(Umbrella::Exact) => Resolved {
            prompt: (Prompt::Exact, Chooser::Option),
            decode: (Decode::Exact, Chooser::Option),
            kv_cache: (KvCache::F16, Chooser::Option),
            state: None,
            attention: None,
            exchange: None,
            accumulate: None,
            drafter_split: None,
            delta_split: None,
            decode_activation: None,
            prompt_products_only: false,
        },
        // **`fp8` is the measured default's three parts** (owner, 2026-10-19): the FP8 prompt
        // products, the FP8 decode head and the FP8 cache. `--kv-cache f16` takes the cache back
        // (also measured); the E4M3 exchange (`--decode-precision fp8-exchange`) is its own option.
        Some(Umbrella::Fp8) if cache_alone => Resolved {
            prompt: (Prompt::Exact, Chooser::Option),
            decode: (Decode::Exact, Chooser::Option),
            kv_cache: (KvCache::Fp8, Chooser::Option),
            state: None,
            attention: None,
            exchange: None,
            accumulate: None,
            drafter_split: None,
            delta_split: None,
            decode_activation: None,
            prompt_products_only: false,
        },
        Some(Umbrella::Fp8) => Resolved {
            prompt: (Prompt::Fp8, Chooser::Option),
            decode: (Decode::Fp8, Chooser::Option),
            kv_cache: (KvCache::Fp8, Chooser::Option),
            state: None,
            attention: None,
            exchange: None,
            accumulate: None,
            drafter_split: None,
            delta_split: None,
            decode_activation: None,
            prompt_products_only: false,
        },
        Some(Umbrella::Auto) | None => declared.unwrap_or(Resolved::EXACT),
    };
    if let Some(prompt) = options.prompt {
        resolved.prompt = (prompt, Chooser::Option);
        // **a model's cache that goes with its FP8 prompt goes back with it** (Gemma 4 31B, ADR-0050 amendment of
        // 2026-12-07): a written exact prompt keeps the exact cache too, unless `--kv-cache` is written
        if prompt == Prompt::Exact
            && resolved.kv_cache == (KvCache::Fp8, Chooser::Model)
            && declared_lineage(models).is_some_and(|lineage| lineage.cache_with_prompt)
        {
            resolved.kv_cache = (KvCache::F16, Chooser::Model);
        }
    }
    if let Some(decode) = options.decode {
        resolved.decode = (decode, Chooser::Option);
    }
    if let Some(kv_cache) = options.kv_cache {
        resolved.kv_cache = (kv_cache, Chooser::Option);
    }
    if let Some(state) = options.state {
        resolved.state = state;
    }
    if let Some(attention) = options.attention {
        resolved.attention = attention;
    }
    if let Some(exchange) = options.exchange {
        resolved.exchange = exchange;
    }
    if let Some(accumulate) = options.accumulate {
        resolved.accumulate = accumulate;
    }
    if options.drafter_split.is_some() {
        resolved.drafter_split = options.drafter_split;
    }
    resolved.delta_split = options.delta;
    resolved.decode_activation = options.decode_activation;
    if resolved.exchange.is_some() && resolved.decode.0 == Decode::Fp8Exchange {
        return Err(
            "--exchange-precision and --decode-precision fp8-exchange both name the exchange's format; \
             write one of them"
                .to_owned(),
        );
    }
    // the written `Q8_0` copy is no FP8 part: a backend whose FP8 is the cache alone (NVIDIA) is the one that computes it
    if cache_alone
        && (!matches!(
            resolved.prompt.0,
            Prompt::Exact | Prompt::Bf16 | Prompt::Fp16 | Prompt::Q8
        ) || !matches!(resolved.decode.0, Decode::Exact | Decode::Q8Copy))
    {
        return Err("this backend computes the FP8 (E4M3) key/value cache alone: \
             --prompt-precision and --decode-precision fp8 are options of the amd and apple-gpu backends; \
             use --kv-cache fp8 or --precision fp8"
            .to_owned());
    }
    if cache_alone && resolved.decode_activation == Some(DecodeActivationFormat::Fp8) {
        return Err(
            "this backend computes the FP8 (E4M3) key/value cache alone: \
             --decode-activation-precision fp8 is an option of the amd backend"
                .to_owned(),
        );
    }
    // **a written FP8 prompt narrows the W4A4 model's products, or a class's that declares it where its backend computes
    // it** (Gemma 4 31B on AMD, ADR-0016 amendment of 2026-12-07); the FP8 decode parts narrow MXFP4 activations alone
    let narrows_products = matches!(resolved.decode.0, Decode::Fp8 | Decode::Fp8Exchange)
        || resolved.decode_activation == Some(DecodeActivationFormat::Fp8);
    if resolved.prompt.0 == Prompt::Fp8
        && let Some(model) = models.iter().find(|model| !model.takes_fp8_prompt())
    {
        let option = if options.prompt.is_some() {
            "--prompt-precision fp8"
        } else {
            "--precision fp8"
        };
        return Err(format!(
            "{} needs MXFP4 activations or model-specific support for FP8 prefill. Remove {option}.",
            model.family.architecture()
        ));
    }
    if narrows_products
        && let Some(model) = models
            .iter()
            .find(|model| model.activation != ActivationFormat::Mxfp4Block32)
    {
        let option = if resolved.decode_activation == Some(DecodeActivationFormat::Fp8) {
            "--decode-activation-precision fp8".to_owned()
        } else if let Some(decode) = options.decode {
            format!("--decode-precision {}", decode.as_str())
        } else {
            "--precision fp8".to_owned()
        };
        return Err(format!(
            "{} needs MXFP4 activations for FP8 decode. Remove {option}.",
            model.family.architecture()
        ));
    }
    resolved.prompt_products_only = resolved.prompt.0 == Prompt::Fp8
        && !models.is_empty()
        && models
            .iter()
            .all(|model| model.activation != ActivationFormat::Mxfp4Block32);
    Ok(resolved)
}

/// The margin [`weights_may_stream`] keeps above a file's length: the host tier's own reserve and
/// the driver's headroom, which the placement subtracts from host memory before it holds weights.
const STREAM_MARGIN_BYTES: u64 = 4 << 30;

/// **Whether a prompt the start-up withdrew stays withdrawn once the model's card was read**
/// ([`Withdrawn`]): its weights may still stream where `lengths` (its files) pass the host room the
/// prediction read and what the card leaves this server under its ceiling (`card_room`) less the
/// files of the server's other models (`others`). A card whose memory is the host's own
/// (`card_room` none) adds nothing: the prediction already read that memory.
pub(crate) fn prompt_stays_withdrawn(
    lengths: &[u64],
    host_room: Option<u64>,
    card_room: Option<u64>,
    others: u64,
) -> bool {
    let Some(card_room) = card_room else {
        return true;
    };
    let room = host_room
        .unwrap_or(0)
        .saturating_add(card_room.saturating_sub(others));
    lengths
        .iter()
        .any(|length| weights_may_stream(*length, Some(room)))
}

/// **Whether a model of `length` bytes may stream its weights from disk** on a host whose memory
/// (or declared host budget) is `room`, predicted before the placement that decides it: only a
/// model whose host weights pass what host memory may hold streams, and its host weights are at
/// most the whole file. Conservative — a card that holds the weights never streams them — and an
/// unread room is taken as one that may not hold them.
pub(crate) fn weights_may_stream(length: u64, room: Option<u64>) -> bool {
    room.is_none_or(|room| length.saturating_add(STREAM_MARGIN_BYTES) > room)
}

/// **Why `auto` resolved as it did**, for the run's line: the model's declaration, or the exact
/// path because the models of one server disagree or declare none.
pub(crate) fn auto_reason(models: &[ModelClass]) -> &'static str {
    match model_default(models) {
        (Some(_), _) => "model-declared",
        (None, true) => "models-disagree",
        (None, false) => "model-declares-exact",
    }
}

/// **What the engines compute, as the backend's effective plan reported after the load** (M1; ABI
/// 22, [`effective_of`]): each product part's word with the reason it differs from the plan, the
/// cache and the rows of a prompt pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Effective {
    pub(crate) prompt: (&'static str, Option<&'static str>),
    pub(crate) decode: (&'static str, Option<&'static str>),
    pub(crate) kv_cache: &'static str,
    /// What a tensor group's exchange carries (`bf16`, `f16`, `f32`, `e4m3-block16`), as the sealed model's composition
    /// answers it; `none` for one card, which has no exchange. [`effective_of`] leaves `none` and [`Effective::composed`]
    /// names the wire.
    pub(crate) exchange: &'static str,
    pub(crate) chunk: usize,
    /// What a step or verify pass's products read (`decode-activation`): `fp8` (AMD's MXFP4 products under a scale a
    /// token), `q8` (the CPU decoders' integer product), `int8-token` (a listed profile kind's), `int16` (NemoChonk Nano's
    /// 16-bit codes) or `exact`.
    pub(crate) decode_activation: &'static str,
}

impl Effective {
    /// **This answer read for a listed profile kind** (`listed`: every model a row of `backend::INT8_ACTIVATION_ROWS`
    /// names): there an `INT8` prompt entry is the per-token road (`int8-token`), never the W8A8 product, as its backend
    /// reads it (ADR-0050 amendment of 2026-12-19). [`effective_of`] names it so by itself beside an `INT8` decode; this
    /// names a prompt asked it alone (`--decode-precision exact`).
    #[must_use]
    pub(crate) fn token_int8(mut self, listed: bool) -> Self {
        if listed && self.prompt.0 == "w8a8" {
            self.prompt.0 = "int8-token";
        }
        self
    }

    /// This answer with the exchange the sealed model's composition (ABI 24) names: the group's wire, or `none` for a model
    /// that is no group.
    #[must_use]
    pub(crate) fn composed(
        self,
        composition: Option<&tenta_serving::plugin::TensorCompositionRepr>,
    ) -> Self {
        use tenta_serving::plugin::TensorCompositionRepr as Composition;
        let exchange = composition
            .filter(|composition| composition.is_group())
            .and_then(|composition| {
                Composition::precision_name(
                    composition.exchange_encoding,
                    composition.exchange_block,
                )
            })
            .unwrap_or("none");
        Self { exchange, ..self }
    }
}

/// The evaluation that measured the W4A4 model's FP8 product parts one by one (TF-P02-095 S21).
const QUALITY_62: &str = "evidence/TF-P02-095/s21-precision/quality-62.md";

/// The evaluation that measured the three parts together and the f16-cache variant.
const QUALITY_CACHE: &str = "evidence/TF-P02-095/s21-precision/quality-cache-fp8.md";

/// **The quality record of a listed profile kind's per-token INT8 road** (ADR-0050 amendment of 2026-12-19): the owner's
/// decision with its teacher-forced NLL figures and the guard each device holds.
const QUALITY_TOKEN_INT8: &str =
    "decisions/ADR-0050-amendment-2026-12-19-muse-glimmer-int8-activations.md";

/// **The quality profile that measured exactly this combination** (TF-P02-095 S21, M2), for the
/// line a run prints: the W4A4 model's 62-problem records — the declared default's own profile
/// for the three FP8 parts together, the row of the prompt and decode parts with the f16 cache,
/// and the row of each product part alone — the cache's state-encoding profile for the FP8 cache
/// alone, `none` for the exact path, and `unmeasured` for any other combination. An operator's explicit option needs no
/// admitting profile (ADR-0016 amendment of 2026-10-19); the line says what measured it, if
/// anything did.
pub(crate) fn quality_profile(
    prompt: &str,
    decode: &str,
    kv_cache: &str,
    models: &[ModelClass],
) -> String {
    let mxfp4 = !models.is_empty()
        && models
            .iter()
            .all(|model| model.activation == ActivationFormat::Mxfp4Block32);
    let declared = models
        .iter()
        .find_map(|model| model.default_precision())
        .filter(|lineage| {
            lineage.prompt_fp8 == (prompt == "fp8")
                && u32::from(lineage.decode_level)
                    == match decode {
                        "fp8" => 1,
                        "fp8-exchange" => 2,
                        _ => 0,
                    }
                && lineage.cache_fp8 == (kv_cache == "fp8")
        });
    match (prompt, decode, kv_cache) {
        ("exact", "exact", "f16") => "none".to_owned(),
        ("exact", "exact", "fp8") => {
            "state-encoding:resident-key-fp8-e4m3,resident-value-fp8-e4m3".to_owned()
        }
        // a listed profile kind's per-token INT8 road, prompt and decode: the owner's default and its NLL guard
        ("int8-token", "int8-token", "f16") => {
            format!("{QUALITY_TOKEN_INT8}#prompt-decode-int8-token")
        }
        _ if !mxfp4 && declared.is_none() => "unmeasured".to_owned(),
        _ if declared.is_some() => declared.map_or_else(String::new, |lineage| {
            format!("{}#model-declared-default", lineage.quality.evidence)
        }),
        ("fp8", "fp8", "f16") => format!("{QUALITY_CACHE}#prompt-decode-fp8-cache-f16"),
        ("fp8", "exact", "f16") => format!("{QUALITY_62}#prompt-fp8"),
        ("exact", "fp8", "f16") => format!("{QUALITY_62}#decode-fp8-identical-texts"),
        _ => "unmeasured".to_owned(),
    }
}

/// **What [`resolve`] answered for this process**, the models it read and the developer variables
/// set, kept at start-up for the check after each load.
#[derive(Clone, Debug)]
pub(crate) struct Startup {
    pub(crate) resolved: Resolved,
    pub(crate) models: Vec<ModelClass>,
    /// The rows a prompt pass is cut for: the serving composition's, and the plan's `prompt-pass`.
    pub(crate) pass: usize,
    /// The plan every model of this process is loaded under ([`plan_of`]).
    pub(crate) plan: Vec<Role>,
}

/// **Every served model's own [`Startup`], by model name** (AMD's decision of 2026-11-17: a model's precision is its own, so
/// a 0.8B beside a 27B leaves the 27B its declared numerics, pass and plan): one entry for a server of one model.
static STARTUPS: std::sync::OnceLock<Vec<(String, Startup)>> = std::sync::OnceLock::new();

/// The entry of [`STARTUPS`] every reader answers for, set by [`select`] before each model's placement, load, seal and
/// composition.
static SELECTED_MODEL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// **A model-chosen FP8 prompt the start-up withdrew, kept to be given back** (2026-11-24). The withdrawal is predicted
/// before any device is read, from host memory alone ([`weights_may_stream`]), and since `--ram` became the host tiers'
/// ceiling a small `--ram` is an ordinary choice: a card that holds every weight then lost the model's prompt mode and its
/// 2,048-row pass (AMD's served cells of 2026-11-23 and 24: the same prompt's first token in 143.7 s against 52.5 s, and a
/// staged request's in 287 s against 131 s). `serve` reads its card under the ceiling right after it opens the device and
/// gives the prompt back where the card's room holds the weights ([`give_the_prompt_back`]).
#[derive(Clone, Debug)]
pub(crate) struct Withdrawn {
    /// The record and the line the model would have had with its prompt kept.
    pub(crate) kept: Startup,
    pub(crate) line: String,
    /// The model's weight files' lengths and the host room the prediction read.
    pub(crate) lengths: Vec<u64>,
    pub(crate) host_room: Option<u64>,
}

/// Every model's [`Withdrawn`], in [`STARTUPS`]'s order; none for a model whose prompt was not withdrawn.
static WITHDRAWN: std::sync::OnceLock<Vec<Option<Withdrawn>>> = std::sync::OnceLock::new();

/// The models whose withdrawn prompt was given back ([`give_the_prompt_back`]).
static PROMPT_KEPT: std::sync::Mutex<Vec<bool>> = std::sync::Mutex::new(Vec::new());

/// Keeps every model's [`Withdrawn`], once, beside [`keep_startups`] and in its order.
pub(crate) fn keep_withdrawn(withdrawn: Vec<Option<Withdrawn>>) {
    let _ = WITHDRAWN.set(withdrawn);
}

/// Model `index`'s withdrawn prompt, where one was withdrawn and not given back yet.
pub(crate) fn withdrawn(index: usize) -> Option<&'static Withdrawn> {
    if prompt_kept(index) {
        return None;
    }
    WITHDRAWN.get()?.get(index)?.as_ref()
}

fn prompt_kept(index: usize) -> bool {
    PROMPT_KEPT
        .lock()
        .is_ok_and(|kept| kept.get(index).copied().unwrap_or(false))
}

/// **Gives model `index` its withdrawn prompt back**: every later reader ([`startup`], [`serving_pass`], [`load_plan`],
/// [`recorded`]) answers the record with the prompt kept. Answers the line to print, or none where nothing was
/// withdrawn, or where a setter already replanned the model (its plan was built on the withdrawn one: the prompt stays
/// withdrawn, the safe answer).
pub(crate) fn give_the_prompt_back(index: usize) -> Option<&'static str> {
    let withdrawn = withdrawn(index)?;
    let replanned = REPLANNED
        .lock()
        .is_ok_and(|plans| plans.get(index).is_some_and(Option::is_some));
    if replanned {
        return None;
    }
    let mut kept = PROMPT_KEPT.lock().ok()?;
    if kept.len() <= index {
        kept.resize(index + 1, false);
    }
    *kept.get_mut(index)? = true;
    drop(kept);
    if let Ok(mut lines) = RECORDED.lock()
        && let Some(line) = lines.get_mut(index)
    {
        line.clone_from(&withdrawn.line);
    }
    Some(withdrawn.line.as_str())
}

/// Model `index`'s record: with its prompt kept where it was given back, else as the start-up resolved it.
fn startup_of(index: usize) -> Option<&'static Startup> {
    let kept = prompt_kept(index)
        .then(|| WITHDRAWN.get()?.get(index)?.as_ref())
        .flatten()
        .map(|withdrawn| &withdrawn.kept);
    kept.or_else(|| STARTUPS.get()?.get(index).map(|(_, startup)| startup))
}

/// Keeps one model's [`Startup`] (a server of one model, a run, a test), once.
pub(crate) fn keep_startup(startup: Startup) {
    keep_startups(vec![(String::new(), startup)]);
}

/// Keeps every served model's own [`Startup`], once, the first selected.
pub(crate) fn keep_startups(startups: Vec<(String, Startup)>) {
    let models = startups.len();
    if STARTUPS.set(startups).is_ok()
        && let Ok(mut replanned) = REPLANNED.lock()
    {
        *replanned = vec![None; models];
    }
}

/// **Selects model `name`'s [`Startup`]** for every later reader ([`startup`], [`serving_pass`], [`load_plan`]); a name no
/// model has, or a process of one model, keeps the selection.
pub(crate) fn select(name: &str) {
    if let Some(index) = STARTUPS
        .get()
        .and_then(|startups| startups.iter().position(|(model, _)| model == name))
    {
        SELECTED_MODEL.store(index, std::sync::atomic::Ordering::Relaxed);
    }
}

/// **Whether `name` is a served model with a [`Startup`] of its own** (a server of several models; a process of one
/// model keeps its one startup under no name): what a reader that is asked about one model by name selects before
/// it reads that model's pass, plan or cache pair.
pub(crate) fn names_a_model(name: &str) -> bool {
    STARTUPS
        .get()
        .is_some_and(|startups| startups.iter().any(|(model, _)| model == name))
}

fn selected() -> usize {
    SELECTED_MODEL.load(std::sync::atomic::Ordering::Relaxed)
}

/// The selection now, for [`restore_selection`] after a reader that walks every model.
pub(crate) fn selection() -> usize {
    selected()
}

/// **The selection put back when this goes out of scope**, on every exit of a reader that walks the models
/// ([`hold_selection`]): a `?` in such a reader left another model selected, harmless where the error ends the start
/// and wrong where a caller reads the refusal as "does not fit" and goes on (the review of 89298d773).
pub(crate) struct HeldSelection(usize);

impl Drop for HeldSelection {
    fn drop(&mut self) {
        restore_selection(self.0);
    }
}

/// Holds the selection now, to be put back when the answer is dropped.
pub(crate) fn hold_selection() -> HeldSelection {
    HeldSelection(selected())
}

/// Puts back a selection [`selection`] answered.
pub(crate) fn restore_selection(index: usize) {
    SELECTED_MODEL.store(index, std::sync::atomic::Ordering::Relaxed);
}

/// The selected model's [`Startup`]; `None` before [`keep_startup`] (a test).
pub(crate) fn startup() -> Option<&'static Startup> {
    let models = STARTUPS.get()?.len();
    startup_of(if selected() < models { selected() } else { 0 })
}

/// The exact path's prompt pass, the rows every frozen answer of this tree was taken at.
pub(crate) const EXACT_PASS: usize = 256;

/// The FP8 prompt mode's pass (TF-P02-095 S17, where its products were measured).
pub(crate) const FP8_PASS: usize = 2_048;

/// **The prompt pass a resolution cuts**: 2,048 rows for a W4A4 model's FP8 prompt products (a class's FP8 prompt
/// keeps the model's own pass, [`Resolved::prompt_products_only`]),
/// and for the exact path `wide` where the composition names a wider exact pass
/// ([`crate::backend::wide_exact_pass`]: an NVIDIA tensor group with its prefix cache off or with snapshots inside its pass, or one big
/// card serving hybrid models), else 256.
pub(crate) fn pass_of(resolved: &Resolved, wide: Option<usize>) -> usize {
    if resolved.prompt.0 == Prompt::Fp8 && !resolved.prompt_products_only {
        FP8_PASS
    } else {
        wide.unwrap_or(EXACT_PASS)
    }
}

/// **The prompt pass this process's serving composition cuts**: the selected model's word the room cut
/// ([`cut_the_prompt_word`]), else the start-up plan's, or the exact path's before one was kept (a test).
pub(crate) fn serving_pass() -> usize {
    cut_word(selected()).unwrap_or_else(|| startup().map_or(EXACT_PASS, |startup| startup.pass))
}

/// **Each model's prompt words as the room cut them** ([`cut_the_prompt_word`]), in [`STARTUPS`]' order: the floor and
/// the widest word a seat is offered (zero for none named); none where the start-up's pass stands.
static CUT_WORDS: std::sync::Mutex<Vec<Option<(usize, usize)>>> = std::sync::Mutex::new(Vec::new());

/// Model `index`'s floor word the room cut, where one was.
fn cut_word(index: usize) -> Option<usize> {
    cut_words(index).map(|(floor, _)| floor)
}

/// Model `index`'s floor and offered words the room cut, where they were.
fn cut_words(index: usize) -> Option<(usize, usize)> {
    CUT_WORDS
        .lock()
        .ok()
        .and_then(|words| words.get(index).copied().flatten())
}

/// **The widest prompt word the selected model offers a seat** ([`cut_the_prompt_word`]'s `offered`), where one was
/// named: the engine's passes, so the host's mixed rounds, are cut to it.
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
pub(crate) fn offered_word() -> Option<usize> {
    cut_words(selected())
        .map(|(_, offered)| offered)
        .filter(|offered| *offered > 0)
}

/// **Cuts the selected model's prompt word to `rows` and offers its seats words up to `offered`** (zero: none named, the
/// engine's own passes) (`tenta_serving::slots::ring_prompt_word`: a pool of ring lanes whose room is short is served at
/// a narrower floor, decided once at the start; the coordinator's ruling of 2026-12-08: a request is seated at the widest
/// offered word its own promise fits): every later reader of the pass ([`serving_pass`], the reports' working set, the
/// window shape, the workspace policy the seal binds the rings to) answers `rows`, and the plan's `prompt-pass` entry
/// names both (`parameters[0]` and `parameters[2]`, ADR-0050 amendment of 2026-12-08). A process that kept no start-up
/// plan (a test) keeps no plan entry.
pub(crate) fn cut_the_prompt_word(rows: usize, offered: usize) {
    let index = if STARTUPS
        .get()
        .is_some_and(|startups| selected() < startups.len())
    {
        selected()
    } else {
        0
    };
    if let Ok(mut words) = CUT_WORDS.lock() {
        if words.len() <= index {
            words.resize(index + 1, None);
        }
        words[index] = Some((rows, offered));
    }
    replan(false, |current| {
        current
            .iter()
            .map(|entry| {
                let mut entry = *entry;
                if entry.role == role::PROMPT_PASS {
                    entry.parameters[0] = rows as u64;
                    entry.parameters[2] = offered as u64;
                }
                entry
            })
            .collect()
    });
}

/// **The plan of every model this process loads**, or `None` before one was kept (a test), which
/// loads every model on the native path without sending a plan.
pub(crate) fn load_plan() -> Option<&'static [Role]> {
    plan_of_model(selected())
}

/// **The widest prompt word the selected model's plan offers a seat** (`prompt-pass` `parameters[2]`, ADR-0050 amendment
/// of 2026-12-08), where one is named: the Apple GPU's Stream program cuts its scratch and a DFlash drafter's captures at
/// it (`backend::apple_stream_capture_rows`).
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn planned_prompt_word() -> Option<usize> {
    load_plan()?
        .iter()
        .find(|entry| entry.role == role::PROMPT_PASS)
        .and_then(|entry| usize::try_from(entry.parameters[2]).ok())
        .filter(|word| *word > 0)
}

/// **Whether the selected model's plan asks the bf16 activation road** (a `BF16` `prompt-activation` entry, ADR-0050
/// amendment of 2026-12-13): the Apple GPU's Stream program then keeps its recurrent state in `f32`, and its seat records
/// are priced at that width (`backend::stated_seat_records`).
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn planned_prompt_bf16() -> bool {
    load_plan().is_some_and(|plan| {
        plan.iter().any(|entry| {
            entry.role == role::PROMPT_ACTIVATION
                && entry.encoding == tenta_serving::plugin::PLAN_BF16
        })
    })
}

/// Model `index`'s plan: as a setter replanned it, else its start-up plan.
fn plan_of_model(index: usize) -> Option<&'static [Role]> {
    let changed = REPLANNED
        .lock()
        .ok()
        .and_then(|plans| plans.get(index).copied().flatten());
    changed.or_else(|| startup_of(index).map(|startup| startup.plan.as_slice()))
}

/// Each model's plan after a setter replaced an entry (leaked: a plan is a few entries and the choice is made once or a
/// few times at start-up), else its start-up plan.
static REPLANNED: std::sync::Mutex<Vec<Option<&'static [Role]>>> =
    std::sync::Mutex::new(Vec::new());

/// **Replans every model** (`every`, a setter that asks "every later load") or the selected one alone, each plan through
/// `change`. A process that kept no start-up plan (a test) keeps none.
fn replan(every: bool, change: impl Fn(&[Role]) -> Vec<Role>) {
    let models = STARTUPS.get().map_or(0, Vec::len);
    let indexes: Vec<usize> = if every {
        (0..models).collect()
    } else {
        vec![selected()]
    };
    for index in indexes {
        let Some(current) = plan_of_model(index) else {
            continue;
        };
        let plan = change(current);
        if let Ok(mut plans) = REPLANNED.lock()
            && let Some(slot) = plans.get_mut(index)
        {
            *slot = Some(Box::leak(plan.into_boxed_slice()));
        }
    }
}

/// **Asks every later load for the one-budget accounting** (the `pool-accounting` entry, ABI 50, ADR-0050 amendment of
/// 2026-11-14): REQUIRED, `NATIVE`, `[1, 0, 0, 0]`, never a zero. Written only for a server whose backend declares
/// `one-budget-pool` and whose pool the host cuts as one byte budget; the workspace policy's pool kind follows it
/// ([`names_pool_accounting`]), so the two are one statement. A process that kept no start-up plan (a test) keeps none.
pub(crate) fn set_pool_accounting() {
    replan(true, |current| {
        let mut plan = current.to_vec();
        let asked = Role::request(
            role::POOL_ACCOUNTING,
            Role::REQUIRED,
            Role::NATIVE,
            [1, 0, 0, 0],
        );
        match plan
            .iter_mut()
            .find(|entry| entry.role == role::POOL_ACCOUNTING)
        {
            Some(entry) => *entry = asked,
            None => insert_in_role_order(&mut plan, asked),
        }
        plan
    });
}

/// `plan` with no verify lane asked for.
fn without_verify_lanes(plan: &[Role]) -> Vec<Role> {
    let mut plan = plan.to_vec();
    for entry in &mut plan {
        if entry.role == role::VERIFY_LANES {
            entry.parameters[0] = 0;
        }
    }
    plan
}

/// **Asks for no verify lane in the selected model's later loads**, for a model that nobody drafts for after all: its cards
/// then keep no room for the rows of a verify.
pub(crate) fn set_no_verify_lanes() {
    replan(false, without_verify_lanes);
}

/// **Whether a model of `profile` holds no key/value cache**: a vision tower (one forward over an image's patches) and a
/// voice (no seat, no window, no pool). A Whisper decoder attends over a cache of its own and is not one.
fn holds_no_cache(profile: &str) -> bool {
    tenta_serving::vision_artifact::is_tower(profile)
        || profile == tenta_serving::piper_artifact::PIPER_PROFILE
}

/// **The plan a side load asks for, in a pool of its own** (`own_pool`) **or not**: `plan` without the entries that
/// name something the side model does not have.
///
/// - **In a pool of its own** (ABI 50: `pool-accounting` and `kv-host-store` are written exactly beside
///   `POOL_ONE_BUDGET`): without those two. A vision tower (`--mmproj`) and a speech model are cut in a pool of their
///   own (image rows, the whole workspace), never in the text model's byte budget, so a backend told either entry
///   beside their pool kind refuses the plan (the CPU tower on the GB10, 2026-11-18).
/// - **A model that holds no key/value cache** ([`holds_no_cache`]): without the `kv-cache-key` and `kv-cache-value`
///   roles, whatever its pool. The plan is the text model's, and under `--kv-cache fp8` it carries a REQUIRED FP8 cache;
///   a tower was sent it, has no cache to cut, and its backend could only answer it honoured (refusing it would refuse
///   the tower beside every decoder served that way), so its effective plan named an FP8 cache that does not exist (the
///   Mac's reading of 2026-11-19). A role the plan does not name is the backend's own, which for these models is none.
///
/// - **A speech model keeps the two cache roles as the plan has them**, required where the operator required them:
///   its decoder attends over a cache of its own, `tenta` serves a speech model alone, so `--kv-cache fp8` beside it
///   is the operator's word for that model, and a backend that does not compute it refuses the load by name
///   (ADR-0050: a required role not computed is refused).
///
/// - **A model that holds no key/value cache is not sent a decoder's integer decode** (`decode-activation` = `Q8`
///   blocks): it has no decode pass, and the CPU's one-product loads read either activation role as their product's, so
///   a tower beside a decoder asked `--prompt-precision exact --decode-activation-precision q8` would be refused for a
///   word that is not about it. Any other `decode-activation` entry is kept as it was.
///
/// - **No side model is offered a wide prompt word** (`prompt-pass` `parameters[2]`): it is a text seat's, and a backend
///   refuses it for a load whose engine runs none of its words, as the Apple GPU refused a tower beside a text model whose
///   seats are offered one. The entry's rows stay.
///
/// Every other entry is kept, in order: the roles a side model does read (its activations, its attention's operands
/// and accumulation) are the plan's, and the roles it has no use for but its backend may still size by (the verify
/// lanes, the prompt pass) are left for each backend to say.
pub(crate) fn side_load_plan<'a>(
    plan: &'a [Role],
    profile: &str,
    own_pool: bool,
) -> std::borrow::Cow<'a, [Role]> {
    let no_cache = holds_no_cache(profile);
    let dropped = |entry: &Role| {
        (own_pool
            && matches!(
                entry.role,
                role::POOL_ACCOUNTING | role::KV_HOST_STORE | role::KV_DISK_STORE
            ))
            || (no_cache && matches!(entry.role, role::KV_CACHE_KEY | role::KV_CACHE_VALUE))
            // a decoder's integer decode (`Q8` blocks, the CPU's word) names a decode pass these models do not have, and
            // a model with one product would read it as that product's
            || (no_cache && entry.role == role::DECODE_ACTIVATION && entry.encoding == Q8_BLOCKS)
            // the load-time `Q8_0` copy (role 26) is the decoder's: a tower, a speech model or a voice copies nothing, and
            // a backend that honours the entry by its spelling would answer it for a load that holds no such matrix
            || entry.role == role::WEIGHT_COPY
    };
    let offers = |entry: &Role| entry.role == role::PROMPT_PASS && entry.parameters[2] != 0;
    if !plan.iter().any(|entry| dropped(entry) || offers(entry)) {
        return std::borrow::Cow::Borrowed(plan);
    }
    std::borrow::Cow::Owned(
        plan.iter()
            .filter(|entry| !dropped(entry))
            .map(|entry| {
                let mut own = *entry;
                if offers(entry) {
                    own.parameters[2] = 0;
                }
                own
            })
            .collect(),
    )
}

/// **The plan the load of `profile` under `policy` asks for**: a vision tower's, a speech model's or a voice's load its
/// [`side_load_plan`] (a tower or a speech model in a pool kind other than `POOL_ONE_BUDGET` is in a pool of its own);
/// every other load `plan` itself, so a text model whose policy and plan disagree is still refused by name by its
/// backend (a host mistake, never hidden here).
pub(crate) fn plan_under<'a>(
    plan: &'a [Role],
    policy: &tenta_serving::plugin::WorkspacePolicyRepr,
    profile: &str,
) -> std::borrow::Cow<'a, [Role]> {
    let side = tenta_serving::vision_artifact::is_tower(profile)
        || profile == tenta_serving::whisper_artifact::WHISPER_PROFILE;
    let own_pool =
        side && policy.pool_kind != tenta_serving::plugin::WorkspacePolicyRepr::POOL_ONE_BUDGET;
    if side || holds_no_cache(profile) {
        side_load_plan(plan, profile, own_pool)
    } else {
        std::borrow::Cow::Borrowed(plan)
    }
}

/// **Caps the next load's own account of its device's budget at `bytes`** (`pool-accounting`'s `parameters[1]`, ABI 52, a
/// model's `@budget`; zero for none): set before each model's load where the accounting is named.
pub(crate) fn set_account_cap(bytes: u64) {
    // the selected model's own account, never another's
    replan(false, |current| {
        let mut plan = current.to_vec();
        if let Some(entry) = plan
            .iter_mut()
            .find(|entry| entry.role == role::POOL_ACCOUNTING)
        {
            entry.parameters[1] = bytes;
        }
        plan
    });
}

/// **States the next load's room on its device outside its one budget `P`** (`pool-accounting`'s `parameters[2]`, ABI 64,
/// ADR-0050 amendment of 2026-11-21: what the device ceiling leaves it; zero for none): set before each model's load where
/// the accounting is named, for a backend that reads it (the CPU, whose prepared Q8 tiles are held to it).
pub(crate) fn set_device_room(bytes: u64) {
    replan(false, |current| {
        let mut plan = current.to_vec();
        if let Some(entry) = plan
            .iter_mut()
            .find(|entry| entry.role == role::POOL_ACCOUNTING)
        {
            entry.parameters[2] = bytes;
        }
        plan
    });
}

/// **Asks every later load for a host key/value store of `bytes`** (the `kv-host-store` entry, role 19, ADR-0050 amendment
/// of 2026-11-14): REQUIRED, `NATIVE`, `[bytes, 0, 0, 0]`, never a zero (zero removes the entry). Written only for a
/// backend that lists the role, beside the one byte budget; the backend registers the store's pages on demand up to it.
pub(crate) fn set_kv_host_store(bytes: u64) {
    kv_host_store_in(true, bytes);
}

/// **Asks the selected model's own load for a host key/value store of `bytes`** ([`set_kv_host_store`] for one model of
/// several on one card; zero removes the entry): set before each model's load.
pub(crate) fn set_model_kv_host_store(bytes: u64) {
    kv_host_store_in(false, bytes);
}

fn kv_host_store_in(every: bool, bytes: u64) {
    replan(every, |current| {
        let mut plan: Vec<Role> = current
            .iter()
            .copied()
            .filter(|entry| entry.role != role::KV_HOST_STORE)
            .collect();
        if bytes > 0 {
            insert_in_role_order(
                &mut plan,
                Role::request(
                    role::KV_HOST_STORE,
                    Role::REQUIRED,
                    Role::NATIVE,
                    [bytes, 0, 0, 0],
                ),
            );
        }
        plan
    });
}

/// **Tells the selected model's later readings and load what the process's other workspaces register beside it** (the
/// `host-registrations` entry, role 22, ADR-0050 amendment of 2026-12-03): REQUIRED, `NATIVE`, `[beside, before, 0, 0]`,
/// the bytes its card pays for beside its own and the part of them the workspaces before it on its card register; a zero
/// `beside` removes the entry. Written only for a backend that lists the role.
pub(crate) fn set_host_registrations((beside, before): (u64, u64)) {
    replan(false, |current| {
        let mut plan: Vec<Role> = current
            .iter()
            .copied()
            .filter(|entry| entry.role != role::HOST_REGISTRATIONS)
            .collect();
        if beside > 0 {
            insert_in_role_order(
                &mut plan,
                Role::request(
                    role::HOST_REGISTRATIONS,
                    Role::REQUIRED,
                    Role::NATIVE,
                    [beside, before.min(beside), 0, 0],
                ),
            );
        }
        plan
    });
}

/// **Asks every later load for a key/value disk store of `bytes`** (the `kv-disk-store` entry, role 21, ADR-0050
/// amendments of 2026-11-22 and 2026-11-23): REQUIRED, `NATIVE`, `[bytes, seal, 0, 0]`, the bytes never a zero (zero
/// removes the entry), the seal `KV_DISK_SEAL_AES_256_GCM` under `--nvme-seal on` and `KV_DISK_SEAL_NONE` otherwise.
/// Written only for a backend that lists the role, under `--nvme` alone; the backend makes its file in the load's disk
/// directory (group 46), seals it where the role asks, and streams a request's oldest blocks into it. The host holds
/// the role to its echo, so a backend that does not seal a tier asked sealed refuses the load by name.
pub(crate) fn set_kv_disk_store(bytes: u64, directory: Option<std::path::PathBuf>, sealed: bool) {
    set_kv_disk_store_row(bytes, directory, kv_disk_store_row(bytes, sealed));
}

/// **The `kv-disk-store` entry of `bytes`, sealed or not** ([`set_kv_disk_store`]).
fn kv_disk_store_row(bytes: u64, sealed: bool) -> Role {
    Role::request(
        role::KV_DISK_STORE,
        Role::REQUIRED,
        Role::NATIVE,
        [
            bytes,
            if sealed {
                role::KV_DISK_SEAL_AES_256_GCM
            } else {
                role::KV_DISK_SEAL_NONE
            },
            0,
            0,
        ],
    )
}

fn set_kv_disk_store_row(bytes: u64, directory: Option<std::path::PathBuf>, row: Role) {
    if let Ok(mut kept) = KV_DISK_DIRECTORY.lock() {
        *kept = directory.filter(|_| bytes > 0);
    }
    replan(true, |current| {
        let mut plan: Vec<Role> = current
            .iter()
            .copied()
            .filter(|entry| entry.role != role::KV_DISK_STORE)
            .collect();
        if bytes > 0 {
            insert_in_role_order(&mut plan, row);
        }
        plan
    });
}

/// The directory the loads' own disk files are made in ([`set_kv_disk_store`]).
static KV_DISK_DIRECTORY: std::sync::Mutex<Option<std::path::PathBuf>> =
    std::sync::Mutex::new(None);

/// **The directory the load of `profile` under `policy` is told** (group 46 `set_disk_directory`, before its first
/// write): `None` where the plan that load is sent asks for no key/value disk store.
pub(crate) fn kv_disk_directory(
    policy: &tenta_serving::plugin::WorkspacePolicyRepr,
    profile: &str,
) -> Option<std::path::PathBuf> {
    // (the plan this very load is sent, [`plan_under`]: a tower or a speech model beside the served model is sent no
    // store and is told no directory; the review of this change, its latent High)
    let asked = plan_under(load_plan()?, policy, profile)
        .iter()
        .any(|entry| entry.role == role::KV_DISK_STORE && entry.parameters[0] > 0);
    if !asked {
        return None;
    }
    KV_DISK_DIRECTORY.lock().ok().and_then(|kept| kept.clone())
}

/// The key/value disk store the plan asks the selected model's load for ([`set_kv_disk_store`]), zero for none.
pub(crate) fn kv_disk_store_planned() -> u64 {
    load_plan()
        .and_then(|plan| plan.iter().find(|entry| entry.role == role::KV_DISK_STORE))
        .map_or(0, |entry| entry.parameters[0])
}

/// **The move pool every later load was told** ([`set_move_pool`]): `None` before the host told a load any (a backend that
/// does not list `move-pool`, or a test), `Some(0)` where it told a listing backend there is none.
static MOVE_POOL: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

/// **Tells every later load its move pool of `bytes`** (the `move-pool` entry, role 20, ADR-0050 amendment of 2026-11-18):
/// REQUIRED, `NATIVE`, `[bytes, 0, 0, 0]`, never a zero (zero removes the entry, and no pool will be reserved). Written only
/// for a backend that lists the role, before the first load; the reservation after the load is capped at it
/// ([`planned_move_pool`]).
pub(crate) fn set_move_pool(bytes: u64) {
    if let Ok(mut planned) = MOVE_POOL.lock() {
        *planned = Some(bytes);
    }
    replan(true, |current| with_move_pool(current, bytes));
}

/// What [`set_move_pool`] told the loads, for the reservation's cap.
pub(crate) fn planned_move_pool() -> Option<u64> {
    MOVE_POOL.lock().ok().and_then(|planned| *planned)
}

/// **`plan` with its `move-pool` entry of `bytes`**, in role order, or with none where `bytes` is zero.
pub(crate) fn with_move_pool(plan: &[Role], bytes: u64) -> Vec<Role> {
    let mut plan: Vec<Role> = plan
        .iter()
        .copied()
        .filter(|entry| entry.role != role::MOVE_POOL)
        .collect();
    if bytes > 0 {
        insert_in_role_order(
            &mut plan,
            Role::request(
                role::MOVE_POOL,
                Role::REQUIRED,
                Role::NATIVE,
                [bytes, 0, 0, 0],
            ),
        );
    }
    plan
}

/// The `P` a drafter's load is cut under (its target's), where its backend takes the drafter's rings from the target's
/// budget ([`set_drafter_budget`]); zero before one is set.
static DRAFTER_BUDGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// **Names the byte budget the drafter's own load is cut under** (the memory plan's S4b): a drafter's rings are records of
/// its target card's `P`, so its load names the same pool kind and the same accounting as its target.
pub(crate) fn set_drafter_budget(bytes: u64) {
    DRAFTER_BUDGET.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// The budget [`set_drafter_budget`] named, if any.
pub(crate) fn drafter_budget() -> Option<u64> {
    Some(DRAFTER_BUDGET.load(std::sync::atomic::Ordering::Relaxed)).filter(|bytes| *bytes > 0)
}

/// Whether the plan every load is sent names the one-budget accounting ([`set_pool_accounting`]).
pub(crate) fn names_pool_accounting() -> bool {
    load_plan().is_some_and(|plan| plan.iter().any(|entry| entry.role == role::POOL_ACCOUNTING))
}

/// `entry` placed before the first entry of a greater role (a plan's roles are strictly increasing).
pub(crate) fn insert_in_role_order(plan: &mut Vec<Role>, entry: Role) {
    let at = plan
        .iter()
        .position(|other| other.role > entry.role)
        .unwrap_or(plan.len());
    plan.insert(at, entry);
}

/// The lines [`record`] kept, one a model in [`STARTUPS`]'s order, for the lines a server and a run print per model.
static RECORDED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Keeps the next model's precision line, for [`recorded`] (one a model, in the order they were resolved).
pub(crate) fn record(line: String) {
    RECORDED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(line);
}

/// **The precision the selected model resolved**, as its start-up line printed it; `precision=exact` for a process that
/// resolved none (a test).
pub(crate) fn recorded() -> String {
    let lines = RECORDED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    lines
        .get(selected())
        .or_else(|| lines.first())
        .map_or_else(|| "precision=exact".to_owned(), Clone::clone)
}

/// What the engines computed, as [`record_effective`] kept it after each model's last load, one a model.
#[derive(Clone, Debug)]
struct Loaded {
    fields: String,
    model: Option<crate::console::StartupModel>,
    effective: Option<(Effective, &'static str)>,
}

static EFFECTIVE: std::sync::Mutex<Vec<Option<Loaded>>> = std::sync::Mutex::new(Vec::new());

/// Source and weights of the model held by the active session.
pub(crate) fn loaded_model() -> Option<crate::console::StartupModel> {
    EFFECTIVE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(selected())?
        .as_ref()?
        .model
        .clone()
}

/// Only a backend-provided plan is a confirmed compute mode.
pub(crate) fn loaded() -> Option<(Effective, &'static str)> {
    EFFECTIVE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(selected())?
        .as_ref()?
        .effective
}

/// Keeps the `effective_*` fields the backend's report gave after the selected model's load, replacing its last.
pub(crate) fn record_effective(
    fields: String,
    effective: Option<(Effective, &[Role])>,
    model: Option<crate::console::StartupModel>,
) {
    let effective = effective.map(|(computed, plan)| {
        let copy = plan
            .iter()
            .find(|entry| {
                entry.role == role::WEIGHT_COPY && entry.honoured() && entry.encoding == Q8_BLOCKS
            })
            .map_or("native", |entry| {
                weight_copy_word(std::slice::from_ref(entry))
            });
        (computed, copy)
    });
    let mut records = EFFECTIVE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let index = selected();
    if records.len() <= index {
        records.resize(index + 1, None);
    }
    records[index] = Some(Loaded {
        fields,
        model,
        effective,
    });
}

/// The first four fields of [`recorded`] — the umbrella word and the three parts with who chose
/// each — its `exchange=` field, and the `effective_*` fields the engines reported after the
/// load, for the line every served model and every run prints.
pub(crate) fn recorded_parts() -> String {
    let line = recorded();
    let mut parts: Vec<String> = line.split(' ').take(4).map(str::to_owned).collect();
    parts.extend(
        line.split(' ')
            .filter(|field| field.starts_with("exchange="))
            .map(str::to_owned),
    );
    let effective = EFFECTIVE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(selected())
        .and_then(Option::as_ref)
        .map(|entry| entry.fields.clone());
    if let Some(fields) = effective {
        parts.push(fields);
    }
    parts.join(" ")
}

/// **The `effective_*` fields of a load's report**: each part's word, the reason an engine fell
/// back, a one-card `fp8-exchange` named as the level 1 it ran, and the profile that measured what
/// ran.
pub(crate) fn effective_fields(
    resolved: &Resolved,
    effective: &Effective,
    models: &[ModelClass],
) -> String {
    let mut fields = format!("effective_prompt={}", effective.prompt.0);
    if let Some(reason) = effective.prompt.1 {
        fields.push_str(&format!(" effective_prompt_reason={reason}"));
    }
    fields.push_str(&format!(" effective_decode={}", effective.decode.0));
    if let Some(reason) = effective.decode.1 {
        fields.push_str(&format!(" effective_decode_reason={reason}"));
    } else if resolved.decode.0 == Decode::Fp8Exchange && effective.decode.0 == "fp8" {
        fields.push_str(" effective_decode_reason=one-card-runs-level-1-no-exchange");
    }
    fields.push_str(&format!(
        " effective_kv_cache={} effective_exchange={} effective_prefill_chunk={} effective_quality_profile={}",
        effective.kv_cache,
        effective.exchange,
        effective.chunk,
        quality_profile(
            effective.prompt.0,
            effective.decode.0,
            effective.kv_cache,
            models
        )
    ));
    fields.push_str(&format!(
        " effective_decode_activation={}",
        effective.decode_activation
    ));
    fields
}

#[cfg(test)]
mod tests {
    /// **A model's reuse grid is its plan's `prompt-pass` `parameters[1]`**, zero where the plan has no such entry or there is
    /// no plan.
    ///
    /// **Mutation.** Read `parameters[0]` (the pass) in `reuse_grid_of`, or answer the pass where the entry is absent: this
    /// fails.
    #[test]
    fn the_reuse_grid_is_the_prompt_pass_entrys_second_parameter() {
        use super::{Role, role};
        let pass = Role::request(
            role::PROMPT_PASS,
            Role::PREFERRED,
            Role::NATIVE,
            [1024, 256, 0, 0],
        );
        let other = Role::request(
            role::VERIFY_LANES,
            Role::PREFERRED,
            Role::NATIVE,
            [8, 7, 0, 0],
        );
        assert_eq!(super::reuse_grid_of(Some(&[other, pass])), 256);
        assert_eq!(super::reuse_grid_of(Some(&[other])), 0);
        assert_eq!(super::reuse_grid_of(Some(&[])), 0);
        assert_eq!(super::reuse_grid_of(None), 0);
    }

    /// **A model that nobody drafts for asks for no verify lane**, and the rest of its plan stays.
    ///
    /// **Mutation.** Drop the entry, leave its lanes or clear another role's parameters: this fails.
    #[test]
    fn a_plan_without_verify_lanes_keeps_every_other_entry() {
        use super::{Role, role};
        let entry =
            |role, parameters| Role::request(role, Role::PREFERRED, Role::NATIVE, parameters);
        let pass = entry(role::PROMPT_PASS, [256, 0, 0, 0]);
        let rested = super::without_verify_lanes(&[pass, super::verify_lanes_request(true)]);
        let read = |entry: &Role| {
            (
                entry.role,
                entry.requirement,
                entry.encoding,
                entry.parameters,
            )
        };
        assert_eq!(
            rested.iter().map(read).collect::<Vec<_>>(),
            [read(&pass), read(&super::verify_lanes_request(false))]
        );
    }

    /// **The `kv-disk-store` entry carries the operator's seal** (ADR-0050 amendment of 2026-11-23): the bytes and
    /// `KV_DISK_SEAL_NONE` by default, `KV_DISK_SEAL_AES_256_GCM` under `--nvme-seal on`, REQUIRED and `NATIVE`, and
    /// both spellings pass the one admission the two sides share.
    ///
    /// **Mutation.** Write the seal's code for an unsealed store, or leave it out of a sealed one: this fails.
    #[test]
    fn the_kv_disk_store_entry_carries_the_operators_seal() {
        use super::{Role, role};
        for (sealed, seal) in [
            (false, role::KV_DISK_SEAL_NONE),
            (true, role::KV_DISK_SEAL_AES_256_GCM),
        ] {
            let row = super::kv_disk_store_row(2 << 30, sealed);
            assert_eq!(
                (row.role, row.requirement, row.encoding, row.parameters),
                (
                    role::KV_DISK_STORE,
                    Role::REQUIRED,
                    Role::NATIVE,
                    [2 << 30, seal, 0, 0]
                )
            );
            assert!(
                tenta_serving::plugin::admit_precision_plan(
                    &[row],
                    tenta_serving::plugin::GroupFunction::SetPrecisionPlan
                )
                .is_ok()
            );
        }
    }

    /// **A model that holds no key/value cache is not asked the cache roles** (the Mac's reading of 2026-11-19: under
    /// `--kv-cache fp8` a vision tower was sent the text model's REQUIRED FP8 cache, has none to cut, and its effective
    /// plan named a cache that does not exist): a tower and a voice lose the two cache roles in any pool, a speech
    /// model keeps them (its decoder has a cache), a text model's plan is untouched, and the plan a side model is
    /// priced under is the plan its load asks.
    ///
    /// **Mutation.** Keep the cache roles for a tower, drop them for a speech or a text model: a row below fails.
    #[test]
    fn a_model_with_no_cache_is_not_asked_the_cache_roles() {
        use super::{FP8_E4M3, Role, plan_under, role, side_load_plan};
        use tenta_serving::plugin::WorkspacePolicyRepr;
        use tenta_serving::{
            piper_artifact::PIPER_PROFILE, vision_artifact::VISION_PROFILE,
            whisper_artifact::WHISPER_PROFILE,
        };
        let storage = Role::request(role::WEIGHT_STORAGE, Role::PREFERRED, Role::NATIVE, [0; 4]);
        let operands = Role::request(role::ATTENTION_QK, Role::PREFERRED, Role::NATIVE, [0; 4]);
        let keys = Role::request(role::KV_CACHE_KEY, Role::REQUIRED, FP8_E4M3, [0; 4]);
        let values = Role::request(role::KV_CACHE_VALUE, Role::REQUIRED, FP8_E4M3, [0; 4]);
        let accounting = Role::request(
            role::POOL_ACCOUNTING,
            Role::REQUIRED,
            Role::NATIVE,
            [1, 0, 0, 0],
        );
        let mut plan = vec![storage, operands, keys, values, accounting];
        plan.sort_by_key(|entry| entry.role);
        let roles = |plan: &[Role]| plan.iter().map(|entry| entry.role).collect::<Vec<_>>();
        let policy = |pool_kind| WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind,
            pool_reserved: 0,
            pool_value: 0,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 1,
            seats_reserved: 0,
            selected_context: 64,
            prefill_chunk_tokens: 64,
        };
        let own = policy(WorkspacePolicyRepr::POOL_POSITIONS);
        let one_budget = policy(WorkspacePolicyRepr::POOL_ONE_BUDGET);
        // a tower: no cache roles in any pool; the one-budget entries only in a pool of its own
        assert_eq!(
            roles(&plan_under(&plan, &own, VISION_PROFILE)),
            vec![role::WEIGHT_STORAGE, role::ATTENTION_QK]
        );
        assert_eq!(
            roles(&plan_under(&plan, &one_budget, VISION_PROFILE)),
            vec![
                role::WEIGHT_STORAGE,
                role::ATTENTION_QK,
                role::POOL_ACCOUNTING
            ]
        );
        // a voice: no cache roles; the rest as written
        assert_eq!(
            roles(&plan_under(&plan, &own, PIPER_PROFILE)),
            vec![
                role::WEIGHT_STORAGE,
                role::ATTENTION_QK,
                role::POOL_ACCOUNTING
            ]
        );
        // a speech model's decoder has a cache: its roles stay, required as the operator wrote them (it is served
        // alone, so the flag is its own, and a backend that does not compute it refuses by name)
        let speech = plan_under(&plan, &own, WHISPER_PROFILE);
        assert_eq!(
            roles(&speech),
            vec![
                role::WEIGHT_STORAGE,
                role::ATTENTION_QK,
                role::KV_CACHE_KEY,
                role::KV_CACHE_VALUE
            ]
        );
        assert!(
            speech
                .iter()
                .filter(|entry| matches!(entry.role, role::KV_CACHE_KEY | role::KV_CACHE_VALUE))
                .all(|entry| entry.requirement == Role::REQUIRED && entry.encoding == FP8_E4M3),
            "a speech model's required cache was loosened"
        );
        // a text model: the plan itself
        assert_eq!(
            roles(&plan_under(&plan, &own, "a-text-profile")),
            roles(&plan)
        );
        // the pricing question asks what the load asks
        assert_eq!(
            roles(&side_load_plan(&plan, VISION_PROFILE, true)),
            roles(&plan_under(&plan, &own, VISION_PROFILE))
        );
    }

    /// **A side model is offered no wide prompt word** (`prompt-pass` `parameters[2]`): the word is a text seat's, and the
    /// Apple GPU refused a tower beside NemoChonk Nano for it. The pass's rows stay.
    ///
    /// **Mutation.** Send the plan's entry as it is: the tower's row fails.
    #[test]
    fn a_side_load_is_offered_no_prompt_word() {
        let pass = Role::request(
            role::PROMPT_PASS,
            Role::PREFERRED,
            Role::NATIVE,
            [256, 0, 1024, 0],
        );
        let offered = |profile: &str| side_load_plan(&[pass], profile, true)[0].parameters;
        for tower in [
            tenta_serving::vision_artifact::VISION_PROFILE,
            tenta_serving::vision_artifact::NEMOCHONK_VISION_PROFILE_NAME,
        ] {
            assert_eq!(offered(tower), [256, 0, 0, 0]);
        }
    }

    /// **A side load in its own pool is never told the one-budget entries, a text load always keeps its plan** (ABI 50:
    /// `pool-accounting` and `kv-host-store` exactly beside `POOL_ONE_BUDGET`; the 2026-11-18 CPU `--mmproj` start, whose
    /// tower in a pool of image rows was asked the text model's accounting and refused at its plan): a tower's or a speech
    /// model's load outside one budget drops both entries, every other entry kept in order; under one budget, and for any
    /// text model whatever its pool kind, the plan is unchanged, so a backend still refuses a text load whose policy and
    /// plan disagree.
    ///
    /// **Mutation.** Keep the entries for a side load, drop them for a text load or under one budget, or leave
    /// `kv-host-store` in: a row below fails.
    #[test]
    fn a_side_load_in_its_own_pool_is_not_asked_the_one_budget_entries() {
        use super::{Role, role};
        use tenta_serving::plugin::WorkspacePolicyRepr;
        use tenta_serving::{vision_artifact::VISION_PROFILE, whisper_artifact::WHISPER_PROFILE};
        let accounting = Role::request(
            role::POOL_ACCOUNTING,
            Role::REQUIRED,
            Role::NATIVE,
            [1, 0, 0, 0],
        );
        let store = Role::request(
            role::KV_HOST_STORE,
            Role::REQUIRED,
            Role::NATIVE,
            [1 << 30, 0, 0, 0],
        );
        let storage = Role::request(role::WEIGHT_STORAGE, Role::PREFERRED, Role::NATIVE, [0; 4]);
        let mut plan = vec![storage, accounting, store];
        plan.sort_by_key(|entry| entry.role);
        let policy = |pool_kind| WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind,
            pool_reserved: 0,
            pool_value: 0,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 1,
            seats_reserved: 0,
            selected_context: 64,
            prefill_chunk_tokens: 64,
        };
        for profile in [VISION_PROFILE, WHISPER_PROFILE] {
            for kind in [
                WorkspacePolicyRepr::POOL_WHOLE,
                WorkspacePolicyRepr::POOL_POSITIONS,
            ] {
                assert_eq!(
                    &*super::plan_under(&plan, &policy(kind), profile),
                    &[storage][..],
                    "{profile} in pool kind {kind}"
                );
            }
            assert_eq!(
                &*super::plan_under(
                    &plan,
                    &policy(WorkspacePolicyRepr::POOL_ONE_BUDGET),
                    profile
                ),
                &plan[..]
            );
        }
        for kind in [
            WorkspacePolicyRepr::POOL_POSITIONS,
            WorkspacePolicyRepr::POOL_ONE_BUDGET,
        ] {
            assert_eq!(
                &*super::plan_under(&plan, &policy(kind), "amd-qwen38-mixed"),
                &plan[..]
            );
        }
    }

    /// **A graph's plan is its class's, whatever name it is served under**: the plan is a function of the graph's class, the
    /// card's target and the operator's precision alone (it is given no served name), half precision for the YOLOX, PP-OCR
    /// detection, pose and face classes on every target and `f32` for every other detector's class and for a graph of no class;
    /// `--precision exact` requires `f32` for all of them.
    ///
    /// **Mutation.** Key the plan by a served name again, list a class no accuracy guard measured, or prefer half precision under
    /// `--precision exact`: an assertion below fails.
    #[test]
    fn a_graph_plan_is_keyed_by_the_file_not_by_its_served_name() {
        let encodings = |plan: &[Role]| -> Vec<(u32, u32)> {
            plan.iter()
                .map(|entry| (entry.requirement, entry.encoding))
                .collect()
        };
        let preferred = |encoding| vec![(Role::PREFERRED, encoding); 2];
        let default = Options::default();
        let exact = Options {
            umbrella: Some(Umbrella::Exact),
            ..Options::default()
        };
        for target in [None, Some("sm86"), Some("sm89"), Some("sm121a")] {
            let mut half = 0;
            for profile in tenta_serving::graph::DETECTION_PROFILES {
                let sixteen = matches!(
                    profile.class.family,
                    "yolox" | "ppocr-det" | "yolo-pose" | "yolo-face"
                );
                assert_eq!(
                    encodings(&super::graph_plan_of(Some(profile.class), target, &default)),
                    preferred(if sixteen { FP16 } else { F32_ACTIVATION }),
                    "{} on {target:?}",
                    profile.name
                );
                assert_eq!(
                    encodings(&super::graph_plan_of(Some(profile.class), target, &exact)),
                    vec![(Role::REQUIRED, F32_ACTIVATION); 2],
                    "{} on {target:?}",
                    profile.name
                );
                half += usize::from(sixteen);
            }
            assert_eq!(half, 4, "every measured class is a detection profile's");
            assert_eq!(
                encodings(&super::graph_plan_of(None, target, &default)),
                preferred(F32_ACTIVATION)
            );
            // the graph's class decides: a graph of no class is `f32`, and a served name is no argument of the plan
            let unlisted = None;
            assert_eq!(
                encodings(&super::graph_plan(unlisted, false, target, &default)),
                preferred(F32_ACTIVATION)
            );
        }
    }

    /// **A class a half-stored row lists on the load's target is planned with the storage word** (ADR-0050 amendment of
    /// 2026-12-02, item 3): `FP16` preferred with `parameters[1] = 1` beside the pairs' zero term count, where the same class on
    /// another target or on none read, an unlisted class and a graph of no class keep storage `0`; `--precision exact`
    /// requires `f32` with no storage word, listed or not; a plan of a row passes the device's admission.
    ///
    /// **Mutation.** Leave the storage word out of a listed row's plan, write it for an unlisted class, for the row's class on
    /// another target or beside `f32` under `--precision exact`, or plan the table [`HALF_ACTIVATION_CLASSES`] rather than the one
    /// given: a row below fails.
    #[test]
    fn a_listed_half_stored_class_plans_the_storage_word() {
        let words = |plan: &[Role]| -> Vec<(u32, u32, [u64; 4])> {
            plan.iter()
                .map(|entry| (entry.requirement, entry.encoding, entry.parameters))
                .collect()
        };
        let default = Options::default();
        let exact = Options {
            umbrella: Some(Umbrella::Exact),
            ..Options::default()
        };
        let listed = [
            (super::class("ppocr-det"), "sm86", 34),
            (super::class("yunet"), "sm89", 0),
        ];
        // a listed row: half products with the storage word and the row's Conv, whether or not its products were half before
        for (name, on, from) in listed {
            let plan = super::graph_plan_listing(Some(name), Some(on), &default, &listed);
            assert_eq!(
                words(&plan),
                vec![(Role::PREFERRED, FP16, [0, HALF_ACTIVATION_STORAGE, from, 0]); 2],
                "{name:?} on {on}"
            );
            // a written `half` is the whole graph, the row's Conv or not
            let written = Options {
                activation_storage: Some(ActivationStorage::Half),
                ..Options::default()
            };
            assert_eq!(
                words(&super::graph_plan_listing(
                    Some(name),
                    Some(on),
                    &written,
                    &listed
                )),
                vec![(Role::REQUIRED, FP16, [0, HALF_ACTIVATION_STORAGE, 0, 0]); 2],
                "{name:?} on {on}: a written half"
            );
            assert!(
                tenta_serving::plugin::admit_precision_plan(
                    &plan,
                    tenta_serving::plugin::GroupFunction::SetPrecisionPlan
                )
                .is_ok(),
                "{name:?}: the device admits the plan"
            );
            assert_eq!(
                words(&super::graph_plan_listing(
                    Some(name),
                    Some(on),
                    &exact,
                    &listed
                )),
                vec![(Role::REQUIRED, F32_ACTIVATION, [0; 4]); 2],
                "{name:?}: exact"
            );
        }
        // a row is its target's alone: the class on another target, or on none read, is its own default
        for target in [Some("sm121a"), Some("sm89"), None] {
            assert_eq!(
                words(&super::graph_plan_listing(
                    Some(super::class("ppocr-det")),
                    target,
                    &default,
                    &listed
                )),
                vec![(Role::PREFERRED, FP16, [0; 4]); 2],
                "ppocr on {target:?}"
            );
        }
        assert_eq!(
            words(&super::graph_plan_listing(
                Some(super::class("yunet")),
                Some("sm86"),
                &default,
                &listed
            )),
            vec![(Role::PREFERRED, F32_ACTIVATION, [0; 4]); 2],
            "yunet off its row keeps its f32 products"
        );
        // an unlisted half-product class and a graph of no class keep storage 0
        assert_eq!(
            words(&super::graph_plan_listing(
                Some(super::class("yolox")),
                Some("sm86"),
                &default,
                &listed
            )),
            vec![(Role::PREFERRED, FP16, [0; 4]); 2]
        );
        assert_eq!(
            words(&super::graph_plan_listing(
                None,
                Some("sm86"),
                &default,
                &listed
            )),
            vec![(Role::PREFERRED, F32_ACTIVATION, [0; 4]); 2]
        );
    }

    /// **The table as it lands: face is half-stored on sm_121a alone** (the coordinator's decision of 2026-12-02; its guard and
    /// served A/B, `evidence/TF-P02-104/gb10-half-storage-face-listed-20261202.md`): `yolo-face-v1` on `sm121a` plans `FP16`
    /// preferred with storage `1`; on sm_86, sm_89 and with no target read (every backend but NVIDIA's, `backend::graph_target`)
    /// it plans the pairs with storage `0`; a written `--activation-storage f32` on sm_121a writes storage `0`, a written `half`
    /// is required; `--precision exact` requires `f32` with no storage word; the YOLOX, PP-OCR detection and pose profiles, whose
    /// guards missed, and an `f32` detector are not half-stored on sm_121a. Every row names a detection profile that
    /// [`SIXTEEN_BIT_CONV_CLASSES`] lists too (a half-stored default is a measured step past the pairs), on a target's key
    /// (`Target::key`, checked in an NVIDIA build), and is planned through the one road; no row repeats a pair.
    ///
    /// **Mutation.** Key the table by class alone: face on sm_86 or with no target is stored in half and a row below fails.
    /// Drop the row or key it `sm_121a`: face on `sm121a` keeps storage `0`. List YOLOX or pose there, or keep the row's word under
    /// `--activation-storage f32` or `--precision exact`: its row fails. List a profile the pairs list does not name, or key a row
    /// `sm_121a` in an NVIDIA build: the invariant fails.
    #[test]
    fn face_is_half_stored_by_default_on_sm121a_alone() {
        let words = |plan: &[Role]| -> Vec<(u32, u32, [u64; 4])> {
            plan.iter()
                .map(|entry| (entry.requirement, entry.encoding, entry.parameters))
                .collect()
        };
        let default = Options::default();
        let f32_stored = options(&[("--activation-storage", "f32")]).expect("f32");
        let half = options(&[("--activation-storage", "half")]).expect("half");
        let exact = options(&[("--precision", "exact")]).expect("exact");
        let face = Some(super::class("yolo-face"));
        let gb10 = Some("sm121a");
        assert_eq!(
            words(&super::graph_plan_of(face, gb10, &default)),
            vec![(Role::PREFERRED, FP16, [0, HALF_ACTIVATION_STORAGE, 0, 0]); 2]
        );
        assert!(super::half_stored(&super::graph_plan_of(
            face, gb10, &default
        )));
        for target in [Some("sm86"), Some("sm89"), None] {
            assert_eq!(
                words(&super::graph_plan_of(face, target, &default)),
                vec![(Role::PREFERRED, FP16, [0; 4]); 2],
                "face on {target:?}: the pairs"
            );
        }
        assert_eq!(
            words(&super::graph_plan_of(face, gb10, &f32_stored)),
            vec![(Role::PREFERRED, FP16, [0; 4]); 2],
            "f32 overrides the row"
        );
        assert_eq!(
            words(&super::graph_plan_of(face, gb10, &half)),
            vec![(Role::REQUIRED, FP16, [0, HALF_ACTIVATION_STORAGE, 0, 0]); 2],
            "a written half is required"
        );
        assert_eq!(
            words(&super::graph_plan_of(face, gb10, &exact)),
            vec![(Role::REQUIRED, F32_ACTIVATION, [0; 4]); 2],
            "exact"
        );
        for unlisted in ["yolox", "yolo-pose", "yunet"] {
            assert_eq!(
                super::graph_plan_of(Some(super::class(unlisted)), gb10, &default)[0].parameters[1],
                0,
                "{unlisted} on sm121a"
            );
        }
        // the invariant of every row: a detection profile's class the pairs list names, a Conv the class runs, a target the host
        // keys, planned through the road
        for (index, row) in HALF_ACTIVATION_CLASSES.iter().enumerate() {
            let (class, on, from) = row;
            let name = format!("{}-{}", class.family, class.revision);
            assert!(
                tenta_serving::graph::DETECTION_PROFILES
                    .iter()
                    .any(|profile| profile.class == *class),
                "{name} is a detection profile's class"
            );
            assert!(
                super::SIXTEEN_BIT_CONV_CLASSES.contains(class),
                "{name}: the pairs list names it"
            );
            assert_eq!(super::row_conv_holds(row), Ok(()), "{name}: its Conv");
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            assert!(
                crate::backend::nvidia_target_keys().contains(on),
                "{name}: {on} is a target's key"
            );
            assert!(
                !HALF_ACTIVATION_CLASSES[..index]
                    .iter()
                    .any(|(other, listed, _)| other == class && listed == on),
                "{name} on {on} is one row"
            );
            let planned = super::graph_plan_of(Some(*class), Some(on), &default)[0].parameters;
            assert_eq!(planned[1], HALF_ACTIVATION_STORAGE);
            assert_eq!(planned[2], *from, "{name} on {on}: the row's Conv");
        }
    }

    /// **Every half-stored row has its guard row** (ADR-0050 amendment of 2026-12-02, item 5; keyed by class since ADR-0070 was
    /// extended to `onnx-graph`): a row of [`HALF_ACTIVATION_CLASSES`] is a measurement, so the frozen accuracy counts
    /// (`evidence/TF-P02-104/graph-conv-accuracy-thresholds.json`) hold a row keyed `<family>-<revision>@<target>` for it. The
    /// file is the working repository's: a tree without it (the public one, which holds the code alone) has nothing to check.
    ///
    /// **Mutation.** List a class on a target its guard was not frozen for: the assertion names the row.
    #[test]
    fn every_half_stored_row_has_its_guard_row() {
        let thresholds = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../evidence/TF-P02-104/graph-conv-accuracy-thresholds.json");
        let frozen = match std::fs::read_to_string(&thresholds) {
            Ok(frozen) => frozen,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("skipped: the frozen accuracy counts are not in this tree");
                return;
            }
            Err(error) => panic!("{}: {error}", thresholds.display()),
        };
        for (class, on, _) in HALF_ACTIVATION_CLASSES {
            let key = format!("\"{}-{}@{on}\": {{", class.family, class.revision);
            assert!(
                frozen.contains(&key),
                "no guard row {key} for the half-stored row"
            );
        }
    }

    /// **Only the speech classes that take the speech default are planned 16-bit** (ADR-0070 extended to `onnx-graph`): Supertonic's
    /// vector estimator and vocoder take their rows of [`SPEECH_OPERANDS`]; its duration predictor and text encoder, which move a clip's length,
    /// never do, on any target, and are planned `f32` as a graph of no row; no class is taken by its file's name.
    ///
    /// **Mutation.** List the duration predictor or the text encoder among the speech classes, or take every speech graph: an
    /// assertion below fails.
    #[test]
    fn the_duration_predictor_and_the_text_encoder_are_never_sixteen_bit() {
        let default = Options::default();
        for family in ["supertonic-vector-estimator", "supertonic-vocoder"] {
            assert!(
                super::takes_speech_operands(Some(super::class(family))),
                "{family}"
            );
        }
        for family in ["supertonic-duration", "supertonic-text-encoder"] {
            let class = Some(super::class(family));
            assert!(!super::takes_speech_operands(class), "{family}");
            for target in [None, Some("sm86"), Some("sm89"), Some("sm121a")] {
                let plan =
                    super::graph_plan(class, super::takes_speech_operands(class), target, &default);
                assert!(
                    plan.iter().all(|entry| entry.encoding == F32_ACTIVATION),
                    "{family} on {target:?}"
                );
            }
        }
        assert!(!super::takes_speech_operands(None));
    }

    /// **The estimator plans the pairs and the vocoder one term** ([`super::SPEECH_OPERANDS`], the served gate of 2026-12-16):
    /// each class's default plan is its row's word, and `--precision exact` requires `f32` on both.
    ///
    /// **Mutation.** Swap the two rows' words, or plan every speech graph by one word: an assertion below fails.
    #[test]
    fn the_estimator_takes_the_weights_pairs_and_the_vocoder_one_term() {
        let default = Options::default();
        let exact = Options {
            umbrella: Some(Umbrella::Exact),
            ..Options::default()
        };
        for (family, operands) in [
            (
                "supertonic-vector-estimator",
                SpeechOperands::ConvInputsOneTerm,
            ),
            ("supertonic-vocoder", SpeechOperands::OneTerm),
        ] {
            let class = Some(super::class(family));
            assert_eq!(super::speech_operands_of(class), Some(operands), "{family}");
            assert_eq!(
                super::graph_plan(class, true, Some("sm86"), &default),
                super::speech_plan_of(operands, &default),
                "{family}"
            );
            assert!(
                super::graph_plan(class, true, Some("sm86"), &exact)
                    .iter()
                    .all(|entry| entry.encoding == F32_ACTIVATION),
                "{family} under --precision exact"
            );
        }
    }

    /// **A half-stored row's Conv is held to its class** (ADR-0070 extended to `onnx-graph`): PP-OCR detection runs 62 Convs, so
    /// a row from its 62nd and one of the whole graph hold, one from its 63rd is refused naming the row and the class, and so is a
    /// row of a class no rule names and one of a class served cut (MoveNet).
    ///
    /// **Mutation.** Compare the Conv with `<` the count, or drop the check: a row below fails.
    #[test]
    fn a_half_stored_row_names_a_conv_of_its_class() {
        let ppocr = super::class("ppocr-det");
        assert_eq!(tenta_serving::graph::class_convs(ppocr), Some(62));
        assert_eq!(super::row_conv_holds(&(ppocr, "sm121a", 0)), Ok(()));
        assert_eq!(super::row_conv_holds(&(ppocr, "sm121a", 62)), Ok(()));
        assert_eq!(
            super::row_conv_holds(&(ppocr, "sm121a", 63)),
            Err("the half-stored row of ppocr-det-1 on sm121a starts at Conv 63, which the class does not run (its 62 Convs)"
                .to_owned())
        );
        let unknown = GraphClass {
            family: "no-such-graph",
            revision: 1,
        };
        assert_eq!(
            super::row_conv_holds(&(unknown, "sm121a", 0)),
            Err("the half-stored row of no-such-graph-1 on sm121a starts at Conv 0, which the class does not run (no count of \
                 the program it is served as is listed)"
                .to_owned())
        );
        // a class served cut counts its Convs on the cut program, which no rule lists: its row is refused too
        let movenet = super::class("movenet");
        assert_eq!(tenta_serving::graph::class_convs(movenet), None);
        assert!(super::row_conv_holds(&(movenet, "sm121a", 1)).is_err());
    }

    /// **A speech graph's plan** (ADR-0050 amendments of 2026-12-01 and 2026-12-04): each word's plan as [`SpeechOperands`] names
    /// it, the estimator's default one term on the Convs' inputs and the pairs on their weights and on the MatMuls (`FP16` preferred,
    /// term count [`CONV_INPUTS_ONE_TERM`], the amendment of 2026-12-16), `f32` required
    /// under `--precision exact` either way; the file's detection profile is no argument of it.
    ///
    /// **Mutation.** Send the pair road's term count (`0`) for one term: the first assertion fails. Put the default back to
    /// `Exact`: the last assertion fails.
    #[test]
    fn the_estimator_takes_one_conv_input_term_by_default() {
        let encodings = |plan: &[Role]| -> Vec<(u32, u32)> {
            plan.iter()
                .map(|entry| (entry.requirement, entry.encoding))
                .collect()
        };
        let preferred = |encoding| vec![(Role::PREFERRED, encoding); 2];
        let default = Options::default();
        let exact = Options {
            umbrella: Some(Umbrella::Exact),
            ..Options::default()
        };
        use super::SpeechOperands;
        let on = super::speech_plan_of(SpeechOperands::OneTerm, &default);
        assert_eq!(on.len(), 2);
        for entry in &on {
            assert_eq!(
                (entry.requirement, entry.encoding, entry.parameters),
                (Role::PREFERRED, FP16, [super::ONE_OPERAND_TERM, 0, 0, 0])
            );
        }
        assert_eq!(
            encodings(&super::speech_plan_of(SpeechOperands::Exact, &default)),
            preferred(F32_ACTIVATION)
        );
        for entry in super::speech_plan_of(SpeechOperands::Pairs, &default) {
            assert_eq!(
                (entry.requirement, entry.encoding, entry.parameters),
                (Role::PREFERRED, FP16, [0; 4])
            );
        }
        for entry in super::speech_plan_of(SpeechOperands::PairsOnBoth, &default) {
            assert_eq!(
                (entry.requirement, entry.encoding, entry.parameters),
                (Role::PREFERRED, FP16, [super::PAIRS_ON_BOTH, 0, 0, 0])
            );
        }
        for operands in [
            SpeechOperands::Exact,
            SpeechOperands::Pairs,
            SpeechOperands::PairsOnBoth,
            SpeechOperands::OneTerm,
            SpeechOperands::ConvInputsOneTerm,
        ] {
            assert_eq!(
                encodings(&super::speech_plan_of(operands, &exact)),
                vec![(Role::REQUIRED, F32_ACTIVATION); 2]
            );
        }
        let estimator = super::graph_plan(
            Some(super::class("supertonic-vector-estimator")),
            true,
            None,
            &default,
        );
        assert_eq!(estimator.len(), 2);
        for entry in &estimator {
            assert_eq!(
                (entry.requirement, entry.encoding, entry.parameters),
                (
                    Role::PREFERRED,
                    FP16,
                    [super::CONV_INPUTS_ONE_TERM, 0, 0, 0]
                ),
                "the estimator's default is one term on the Convs' inputs"
            );
        }
    }

    /// **`--activation-storage` is the operator's storage word** (the owner's decision of 2026-12-02): it parses `half` and `f32`
    /// once; `half` writes `[terms, 1, 0, 0]` required beside every `FP16` plan (a sixteen-bit profile and a speech graph, the
    /// latter's term count kept) and leaves an `f32` plan as it is; `f32` writes storage `0` everywhere, a listed profile included;
    /// nothing written is the listing's; `--precision exact` beside `half` is refused by name in either order.
    ///
    /// **Mutation.** Prefer the written `half`, write the word beside an `f32` plan, keep a listed class's word under `f32`, or
    /// drop either order's refusal: a row below fails.
    #[test]
    fn the_activation_storage_option_writes_the_storage_word() {
        let words = |plan: &[Role]| -> Vec<(u32, u32, [u64; 4])> {
            plan.iter()
                .map(|entry| (entry.requirement, entry.encoding, entry.parameters))
                .collect()
        };
        let half = options(&[("--activation-storage", "half")]).expect("half");
        assert_eq!(half.activation_storage, Some(ActivationStorage::Half));
        assert!(half.any(), "the option counts as written");
        let f32_stored = options(&[("--activation-storage", "f32")]).expect("f32");
        assert_eq!(f32_stored.activation_storage, Some(ActivationStorage::F32));
        assert!(options(&[("--activation-storage", "bf16")]).is_err());
        assert!(
            options(&[
                ("--activation-storage", "half"),
                ("--activation-storage", "f32")
            ])
            .is_err()
        );
        let default = Options::default();
        let listed = [(super::class("ppocr-det"), "sm121a", 34)];
        let gb10 = Some("sm121a");
        for name in [
            super::class("yolox"),
            super::class("ppocr-det"),
            super::class("yolo-pose"),
            super::class("yolo-face"),
        ] {
            assert_eq!(
                words(&super::graph_plan_listing(Some(name), gb10, &half, &listed)),
                vec![(Role::REQUIRED, FP16, [0, HALF_ACTIVATION_STORAGE, 0, 0]); 2],
                "{name:?}: half"
            );
            assert_eq!(
                words(&super::graph_plan_listing(
                    Some(name),
                    gb10,
                    &f32_stored,
                    &listed
                )),
                vec![(Role::PREFERRED, FP16, [0; 4]); 2],
                "{name:?}: f32, listed or not"
            );
        }
        // nothing written: the listing's
        assert_eq!(
            words(&super::graph_plan_listing(
                Some(super::class("ppocr-det")),
                gb10,
                &default,
                &listed
            ))[0]
                .2[1],
            HALF_ACTIVATION_STORAGE
        );
        assert_eq!(
            words(&super::graph_plan_listing(
                Some(super::class("yolox")),
                gb10,
                &default,
                &listed
            ))[0]
                .2[1],
            0
        );
        // an `f32` plan is left as it is: `half` does not move its products to half precision
        for profile in [Some(super::class("yunet")), None] {
            assert_eq!(
                words(&super::graph_plan_listing(profile, gb10, &half, &listed)),
                vec![(Role::PREFERRED, F32_ACTIVATION, [0; 4]); 2],
                "{profile:?}"
            );
        }
        // a speech graph: its term count kept, the word beside it, required
        use super::SpeechOperands;
        for (operands, terms) in [
            (SpeechOperands::Pairs, 0),
            (SpeechOperands::PairsOnBoth, super::PAIRS_ON_BOTH),
            (SpeechOperands::OneTerm, super::ONE_OPERAND_TERM),
            (
                SpeechOperands::ConvInputsOneTerm,
                super::CONV_INPUTS_ONE_TERM,
            ),
        ] {
            let plan = super::speech_plan_of(operands, &half);
            assert_eq!(
                words(&plan),
                vec![(Role::REQUIRED, FP16, [terms, HALF_ACTIVATION_STORAGE, 0, 0]); 2]
            );
            assert!(
                tenta_serving::plugin::admit_precision_plan(
                    &plan,
                    tenta_serving::plugin::GroupFunction::SetPrecisionPlan
                )
                .is_ok(),
                "the device admits the plan"
            );
            assert_eq!(
                words(&super::speech_plan_of(operands, &f32_stored)),
                vec![(Role::PREFERRED, FP16, [terms, 0, 0, 0]); 2]
            );
        }
        assert_eq!(
            words(&super::speech_plan_of(SpeechOperands::Exact, &half)),
            vec![(Role::PREFERRED, F32_ACTIVATION, [0; 4]); 2]
        );
        // `--precision exact` and `half` are refused by name in either order; `exact` beside `f32` is not
        for words in [
            [("--precision", "exact"), ("--activation-storage", "half")],
            [("--activation-storage", "half"), ("--precision", "exact")],
        ] {
            assert_eq!(options(&words), Err(EXACT_NOT_HALF_STORED.to_owned()));
        }
        assert!(options(&[("--precision", "exact"), ("--activation-storage", "f32")]).is_ok());
        assert!(options(&[("--precision", "fp8"), ("--activation-storage", "half")]).is_ok());
        // a decoder's resolve does not read it: a command that takes no precision is not refused for it
        assert!(super::resolve(&half, &[], false, false).is_ok());
    }

    /// **A written `half` the backend is never sent is refused, and the load line names what it reached**: NVIDIA is sent the
    /// required plan; AMD and the CPU, and the Apple GPU's detection graphs, are sent none, so a sixteen-bit graph under `half`
    /// is refused by name there, where an `f32`-product graph and a written `f32` load as they always did.
    ///
    /// **Mutation.** Send nothing and refuse nothing (the word ignored), or refuse an `f32` plan: a row below fails.
    #[test]
    fn a_half_storage_no_plan_carries_is_refused_by_name() {
        use tenta_serving::graph::{
            AMD_REALIZATION_ID, APPLE_GPU_REALIZATION_ID, CPU_REALIZATION_ID, NVIDIA_REALIZATION_ID,
        };
        let half = options(&[("--activation-storage", "half")]).expect("half");
        let f32_stored = options(&[("--activation-storage", "f32")]).expect("f32");
        let unlisted = None;
        // a speech graph's plan is FP16: half reaches it
        let voice = Some(super::class("supertonic-vocoder"));
        let sent = super::graph_plan_sent(voice, true, NVIDIA_REALIZATION_ID, None, &half)
            .expect("nvidia")
            .expect("a plan");
        assert!(super::half_stored(&sent));
        assert!(
            super::graph_plan_sent(voice, true, APPLE_GPU_REALIZATION_ID, None, &half)
                .expect("the apple gpu is sent the plan and answers it")
                .is_some()
        );
        for other in [CPU_REALIZATION_ID, AMD_REALIZATION_ID] {
            let refused = super::graph_plan_sent(voice, true, other, None, &half).expect_err(other);
            assert!(refused.contains("--activation-storage half"), "{refused}");
            assert!(refused.contains(other), "{refused}");
            assert_eq!(
                super::graph_plan_sent(voice, true, other, None, &f32_stored),
                Ok(None)
            );
            // an `f32`-product graph is not reached, so not refused
            assert_eq!(
                super::graph_plan_sent(unlisted, false, other, None, &half),
                Ok(None)
            );
        }
        assert_eq!(
            super::activation_storage_line("voice", &sent, &half).as_deref(),
            Some("tenta activation_storage load=voice written=half stored=half")
        );
        let f32_plan = super::graph_plan(unlisted, false, None, &half);
        assert_eq!(
            super::activation_storage_line("raw", &f32_plan, &half).as_deref(),
            Some("tenta activation_storage load=raw written=half stored=f32 reason=f32-products")
        );
        assert_eq!(
            super::activation_storage_line("raw", &f32_plan, &Options::default()),
            None
        );
    }

    /// **A row's half-stored default says so on the load line**, from the answered plan: nothing written and the answer
    /// half-stored (face on sm_121a) prints `written=none stored=half`; nothing written and an `f32`-stored answer (face on sm_86,
    /// or a backend that answered storage `0` to the row) prints nothing; a written word prints as before.
    ///
    /// **Mutation.** Return `None` whenever nothing is written: the first row fails. Print `written=none` for an `f32`-stored
    /// answer: the second or third fails. Read the asked plan's word rather than the answer's: the third fails.
    #[test]
    fn a_half_stored_default_prints_its_load_line() {
        let default = Options::default();
        let f32_stored = options(&[("--activation-storage", "f32")]).expect("f32");
        let face = Some(super::class("yolo-face"));
        assert_eq!(
            super::activation_storage_line(
                "face",
                &super::graph_plan_of(face, Some("sm121a"), &default),
                &default
            )
            .as_deref(),
            Some("tenta activation_storage load=face written=none stored=half")
        );
        assert_eq!(
            super::activation_storage_line(
                "face",
                &super::graph_plan_of(face, Some("sm86"), &default),
                &default
            ),
            None
        );
        // a backend that answered the row's plan with storage `0`: the line follows the answer
        let mut answered = super::graph_plan_of(face, Some("sm121a"), &default);
        for entry in &mut answered {
            entry.parameters[1] = 0;
        }
        assert_eq!(
            super::activation_storage_line("face", &answered, &default),
            None
        );
        assert_eq!(
            super::activation_storage_line(
                "face",
                &super::graph_plan_of(face, Some("sm121a"), &f32_stored),
                &f32_stored
            )
            .as_deref(),
            Some("tenta activation_storage load=face written=f32 stored=f32")
        );
    }

    /// **Two plans that differ only in the storage word pin differently** (the configuration pin of
    /// `composition::graph_conv_configuration`): a graph stored in half under `--activation-storage half` shares no pin with its
    /// `f32`-stored road, and a written `f32` keeps the pin of nothing written.
    ///
    /// **Mutation.** Leave the storage word out of the plan under `half`: the first assertion fails.
    #[test]
    fn a_half_stored_plan_pins_apart() {
        use tenta_serving::composition::graph_conv_configuration;
        let schema = tenta_serving::SchemaId::new("tenta-test-configuration", 1).expect("schema");
        let configuration = tenta_serving::ContentHash::new(schema, [7; 32]);
        let pin = |words: &[(&str, &str)]| {
            let options = options(words).expect("parsed");
            graph_conv_configuration(
                &configuration,
                &super::graph_plan_of(Some(super::class("yolox")), None, &options),
            )
            .expect("pin")
        };
        let half = pin(&[("--activation-storage", "half")]);
        let f32_stored = pin(&[("--activation-storage", "f32")]);
        assert_ne!(half, f32_stored);
        assert_eq!(f32_stored, pin(&[]));
    }

    /// **Only the NVIDIA realization is sent a graph plan**, so the configuration pin of a graph on the CPU, AMD or Apple backend is untouched.
    ///
    /// **Mutation.** Send the plan to another backend's realization: its row below fails.
    #[test]
    fn nvidia_and_an_apple_speech_graph_are_sent_a_graph_plan() {
        use tenta_serving::graph::{
            AMD_REALIZATION_ID, APPLE_GPU_REALIZATION_ID, CPU_REALIZATION_ID, NVIDIA_REALIZATION_ID,
        };
        for speech in [false, true] {
            assert!(super::sends_graph_plan(NVIDIA_REALIZATION_ID, speech));
            assert_eq!(
                super::sends_graph_plan(APPLE_GPU_REALIZATION_ID, speech),
                speech,
                "the Apple GPU reads a speech graph's plan alone"
            );
            for other in [CPU_REALIZATION_ID, AMD_REALIZATION_ID] {
                assert!(!super::sends_graph_plan(other, speech), "{other}");
            }
        }
    }

    /// **Only a tensor group whose composition exchanges E4M3 shapes its verify passes narrower**
    /// (`batch-invariance-20261023`, fix 1): one card, an `f32` group and an E4M3 one.
    /// **Mutation caught:** the rank count or the encoding not read.
    #[test]
    fn only_a_compressed_exchange_narrows_the_verify_pass() {
        use tenta_serving::plugin::TensorCompositionRepr as Composition;
        let of = |ranks, exchange_encoding| Composition {
            ranks,
            exchange_encoding,
            ..Composition::UNWRITTEN
        };
        assert!(!super::compresses_exchange(&of(
            1,
            Composition::ENCODING_F32
        )));
        assert!(!super::compresses_exchange(&of(
            1,
            Composition::ENCODING_E4M3
        )));
        assert!(!super::compresses_exchange(&of(
            2,
            Composition::ENCODING_F32
        )));
        assert!(super::compresses_exchange(&of(
            2,
            Composition::ENCODING_E4M3
        )));
        assert_eq!(tenta_serving::execute::COMPRESSED_EXCHANGE_PASS_ROWS, 32);
    }

    use super::*;

    use crate::backend::release_classes::{
        BIELIK_11B as DENSE, QWEN35_4B as SMALL_HYBRID, QWEN36_NVFP4 as NVFP4, QWEN38_MIXED as Q4,
        QWEN38_MXFP4 as MXFP4,
    };

    fn options(words: &[(&str, &str)]) -> Result<Options, String> {
        let mut options = Options::default();
        for (option, value) in words {
            options.read(option, value)?;
        }
        Ok(options)
    }

    /// **A release's own FP8 cache is the default where the backend takes it and nothing is written** (ADR-0050 amendment
    /// of 2026-12-15): every model a release that declares it; a model that declares none, a backend that does not take
    /// the declaration, `--kv-cache f16` and `--precision exact` keep half precision.
    ///
    /// **Mutation caught:** the declaration taken beside a model that declares none, or over a written cache.
    #[test]
    fn a_releases_declared_cache_is_the_default_where_nothing_is_written() {
        let declared = tenta_serving::model::ModelClass {
            release_cache_fp8: true,
            ..NVFP4
        };
        let cache = |words: &[(&str, &str)]| {
            resolve(&options(words).expect("options"), &[declared], true, true)
                .expect("resolved")
                .kv_cache
        };
        assert!(release_cache_default(cache(&[]), true, &[declared]));
        // **the opt-outs are every command's**: `bench` and `gate` (no precision taken) accept `--kv-cache f16` and
        // `--precision exact`, which keep half precision, and still refuse `--kv-cache fp8`
        for written in [("--kv-cache", "f16"), ("--precision", "exact")] {
            let resolved = resolve(
                &options(&[written]).expect("options"),
                &[declared],
                false,
                false,
            )
            .expect("an opt-out");
            assert_eq!(resolved.kv_cache, (KvCache::F16, Chooser::Option));
            assert!(!release_cache_default(resolved.kv_cache, true, &[declared]));
        }
        assert!(
            resolve(
                &options(&[("--kv-cache", "fp8")]).expect("options"),
                &[declared],
                false,
                false
            )
            .is_err()
        );
        let unwritten = resolve(&options(&[]).expect("options"), &[declared], false, false)
            .expect("nothing written");
        assert!(release_cache_default(unwritten.kv_cache, true, &[declared]));
        assert!(!release_cache_default(cache(&[]), false, &[declared]));
        assert!(!release_cache_default(cache(&[]), true, &[NVFP4]));
        assert!(!release_cache_default(cache(&[]), true, &[declared, NVFP4]));
        assert!(!release_cache_default(cache(&[]), true, &[]));
        assert!(!release_cache_default(
            cache(&[("--kv-cache", "f16")]),
            true,
            &[declared]
        ));
        assert!(!release_cache_default(
            cache(&[("--precision", "exact")]),
            true,
            &[declared]
        ));
    }

    /// **Gemma 4 31B's FP8 cache goes with its FP8 prompt** (ADR-0050 amendment of 2026-12-07): its declared default is
    /// the FP8 prompt and the FP8 cache, both chosen by the model; a written `--prompt-precision exact` takes the cache
    /// back with it, a written `--kv-cache f16` the cache alone, and a written `--kv-cache fp8` beside an exact prompt
    /// keeps the cache. Qwen's declared cache stays where an exact prompt is written.
    ///
    /// **Mutation caught:** the cache left FP8 under an exact prompt, or Qwen's cache taken with its prompt.
    #[test]
    fn gemma4_31bs_cache_goes_with_its_prompt() {
        let gemma = tenta_serving::model::ModelClass {
            class_prompt_computed: true,
            ..crate::backend::release_classes::GEMMA4_31B_Q40
        };
        let resolved = |words: &[(&str, &str)], model| {
            let got = resolve(&options(words).expect("options"), &[model], true, false)
                .expect("resolved");
            (got.prompt.0, got.kv_cache)
        };
        assert_eq!(
            resolved(&[], gemma),
            (Prompt::Fp8, (KvCache::Fp8, Chooser::Model))
        );
        assert_eq!(
            resolved(&[("--prompt-precision", "exact")], gemma),
            (Prompt::Exact, (KvCache::F16, Chooser::Model))
        );
        assert_eq!(
            resolved(&[("--kv-cache", "f16")], gemma),
            (Prompt::Fp8, (KvCache::F16, Chooser::Option))
        );
        assert_eq!(
            resolved(
                &[("--prompt-precision", "exact"), ("--kv-cache", "fp8")],
                gemma
            ),
            (Prompt::Exact, (KvCache::Fp8, Chooser::Option))
        );
        assert_eq!(
            resolved(&[("--prompt-precision", "exact")], MXFP4),
            (Prompt::Exact, (KvCache::Fp8, Chooser::Model))
        );
    }

    /// **`auto` is what the model declares**: the W4A4 MXFP4 model's 62-problem profiles admitted
    /// the FP8 prompt products, the FP8 decode head and the FP8 cache, so it resolves to them *by
    /// the model*; every other model declares nothing and resolves to the exact path by default.
    #[test]
    fn auto_follows_the_model() {
        let auto = resolve(&Options::default(), &[MXFP4], true, false).expect("auto");
        assert_eq!(auto.prompt, (Prompt::Fp8, Chooser::Model));
        assert_eq!(auto.decode, (Decode::Fp8, Chooser::Model));
        assert_eq!(auto.kv_cache, (KvCache::Fp8, Chooser::Model));
        assert!(auto.is_lossy());
        assert_eq!(auto.summary(), "fp8");
        assert_eq!(auto_reason(&[MXFP4]), "model-declared");
        let named = resolve(
            &options(&[("--precision", "auto")]).unwrap(),
            &[MXFP4],
            true,
            false,
        );
        assert_eq!(named, Ok(auto));
        for model in [Q4, DENSE, NVFP4, SMALL_HYBRID] {
            let resolved = resolve(&Options::default(), &[model], true, false).expect("auto");
            assert_eq!(resolved, Resolved::EXACT, "{model:?}");
            assert_eq!(resolved.summary(), "exact");
            assert_eq!(auto_reason(&[model]), "model-declares-exact");
        }
        let measured = MXFP4.default_precision().expect("declared");
        assert_eq!(declared_of(measured), auto);
    }

    /// **NemoChonk Nano is served over its one cache where nothing is written** (ADR-0050 amendment of 2026-12-27), on every
    /// backend of this build and for every command, beside a written exact arithmetic too: both cache roles are asked FP8 E4M3 and
    /// required, as each backend's own `resolve_plan` wants them. The class says nothing of a declaration (`release_cache_fp8`), so a
    /// file that lost it is served. A written `f16` is refused by name, and a model with a choice keeps its own default.
    ///
    /// **Mutation.** Leave the part to [`Chooser::Model`], or read the release's declaration: this fails.
    #[test]
    fn nano_is_served_over_its_one_cache_where_nothing_is_written() {
        let nano = ModelClass {
            family: tenta_serving::ModelFamily::NemoChonkNano,
            kind: tenta_serving::ResidentProfileKind::NemoChonkNano,
            release_cache_fp8: false,
            ..MXFP4
        };
        for backend in [
            crate::backend::Backend::Amd,
            crate::backend::Backend::Cpu,
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            crate::backend::Backend::AppleGpu,
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            crate::backend::Backend::Nvidia,
        ] {
            let alone = backend.fp8_is_the_cache_alone();
            let of = |args: &[(&str, &str)], takes| {
                resolve(&options(args).unwrap(), &[nano], takes, alone)
            };
            let served = [
                (of(&[], true), Chooser::Only),
                (of(&[], false), Chooser::Only),
                (of(&[("--precision", "auto")], true), Chooser::Only),
                (of(&[("--precision", "exact")], true), Chooser::Only),
                (of(&[("--precision", "exact")], false), Chooser::Only),
                (of(&[("--precision", "fp8")], true), Chooser::Option),
                (of(&[("--kv-cache", "fp8")], true), Chooser::Option),
            ];
            for (at, (got, chooser)) in served.into_iter().enumerate() {
                let got = got.unwrap_or_else(|error| panic!("{backend:?} {at}: {error}"));
                assert_eq!(got.kv_cache, (KvCache::Fp8, chooser), "{backend:?} {at}");
                let plan = plan_of(&got, 512, false, false);
                for which in [role::KV_CACHE_KEY, role::KV_CACHE_VALUE] {
                    let entry = plan.iter().find(|r| r.role == which).unwrap();
                    assert_eq!(entry.requirement, Role::REQUIRED);
                    assert_eq!(entry.encoding, FP8_E4M3);
                }
            }
            for args in [
                &[("--kv-cache", "f16")][..],
                &[("--precision", "fp8"), ("--kv-cache", "f16")],
            ] {
                let refused = of(args, true).unwrap_err();
                assert!(refused.contains("FP8 E4M3 alone"), "{refused}");
            }
        }
        // the release's row of another model takes nothing from it
        let only = (KvCache::Fp8, Chooser::Only);
        let declares = ModelClass {
            release_cache_fp8: true,
            ..nano
        };
        assert!(!release_cache_default(only, true, &[declares]));
        let other = resolve(&Options::default(), &[MXFP4], true, true).unwrap();
        assert_eq!(other, Resolved::EXACT);
    }

    /// **On a backend whose FP8 is the cache alone** (NVIDIA) `--precision fp8` is the FP8 cache with exact products, the
    /// model's declared default does not apply, and an FP8 prompt or decode part is refused by name.
    #[test]
    fn fp8_is_the_cache_alone_where_the_backend_computes_no_fp8_products() {
        let fp8 = resolve(
            &options(&[("--precision", "fp8")]).unwrap(),
            &[MXFP4],
            true,
            true,
        )
        .expect("fp8");
        assert_eq!(fp8.prompt.0, Prompt::Exact);
        assert_eq!(fp8.decode.0, Decode::Exact);
        assert_eq!(fp8.kv_cache, (KvCache::Fp8, Chooser::Option));
        assert_eq!(fp8.summary(), "fp8-cache");
        let auto = resolve(&Options::default(), &[MXFP4], true, true).expect("auto");
        assert_eq!(auto, Resolved::EXACT);
        for words in [
            [("--prompt-precision", "fp8")],
            [("--decode-precision", "fp8")],
        ] {
            assert!(resolve(&options(&words).unwrap(), &[MXFP4], true, true).is_err());
        }
        let plan = plan_of(&fp8, 512, false, false);
        let cache = |which| plan.iter().find(|entry| entry.role == which).unwrap();
        assert_eq!(cache(role::KV_CACHE_KEY).encoding, FP8_E4M3);
        assert_eq!(cache(role::KV_CACHE_KEY).requirement, Role::REQUIRED);
        assert_eq!(cache(role::PROMPT_ACTIVATION).encoding, Role::NATIVE);
    }

    /// **`--precision exact` beats the model's default**, and a fine option beats the umbrella.
    #[test]
    fn an_option_beats_the_model() {
        let exact = resolve(
            &options(&[("--precision", "exact")]).unwrap(),
            &[MXFP4],
            true,
            false,
        )
        .expect("exact");
        assert!(!exact.is_lossy());
        assert_eq!(exact.prompt.1, Chooser::Option);
        let fp8 = resolve(
            &options(&[("--precision", "fp8")]).unwrap(),
            &[MXFP4],
            true,
            false,
        )
        .expect("fp8");
        assert_eq!(fp8.summary(), "fp8");
        assert_eq!(fp8.prompt, (Prompt::Fp8, Chooser::Option));
        assert_eq!(fp8.decode, (Decode::Fp8, Chooser::Option));
        assert_eq!(fp8.kv_cache, (KvCache::Fp8, Chooser::Option));
        // `--kv-cache f16` takes the cache back
        let f16_cache = resolve(
            &options(&[("--precision", "fp8"), ("--kv-cache", "f16")]).unwrap(),
            &[MXFP4],
            true,
            false,
        )
        .expect("fp8 and the f16 cache");
        assert_eq!(f16_cache.kv_cache, (KvCache::F16, Chooser::Option));
        assert_eq!(f16_cache.summary(), "mixed");
        let mixed = resolve(
            &options(&[
                ("--precision", "exact"),
                ("--decode-precision", "fp8-exchange"),
            ])
            .unwrap(),
            &[MXFP4],
            true,
            false,
        )
        .expect("mixed");
        assert_eq!(mixed.prompt, (Prompt::Exact, Chooser::Option));
        assert_eq!(mixed.decode, (Decode::Fp8Exchange, Chooser::Option));
        let kv = resolve(
            &options(&[("--kv-cache", "f16")]).unwrap(),
            &[MXFP4],
            true,
            false,
        )
        .expect("kv");
        assert_eq!(kv.prompt, (Prompt::Fp8, Chooser::Model));
        assert_eq!(kv.kv_cache, (KvCache::F16, Chooser::Option));
        let prompt_only = resolve(
            &options(&[("--prompt-precision", "fp8")]).unwrap(),
            &[MXFP4],
            true,
            false,
        )
        .expect("prompt");
        assert_eq!(prompt_only.prompt, (Prompt::Fp8, Chooser::Option));
        assert_eq!(prompt_only.decode, (Decode::Fp8, Chooser::Model));
        let decode_exact = resolve(
            &options(&[("--decode-precision", "exact")]).unwrap(),
            &[MXFP4],
            true,
            false,
        )
        .expect("decode exact");
        assert_eq!(decode_exact.prompt, (Prompt::Fp8, Chooser::Model));
        assert_eq!(decode_exact.decode, (Decode::Exact, Chooser::Option));
    }

    /// **FP8 products on a model that has no MXFP4 products are refused**, and the FP8 cache alone
    /// is not (the backend answers for its engine).
    #[test]
    fn fp8_products_need_an_mxfp4_model() {
        for words in [
            &[("--precision", "fp8")][..],
            &[("--prompt-precision", "fp8")][..],
            &[("--decode-precision", "fp8")][..],
        ] {
            let refused =
                resolve(&options(words).unwrap(), &[Q4], true, false).expect_err("refused");
            assert!(refused.contains("MXFP4"), "{refused}");
            assert!(refused.contains(words[0].0), "{refused}");
            assert!(!refused.contains("ModelClass"), "{refused}");
            // one model without them on a server of several is enough
            assert!(resolve(&options(words).unwrap(), &[MXFP4, Q4], true, false).is_err());
        }
        let kv = resolve(
            &options(&[("--kv-cache", "fp8")]).unwrap(),
            &[Q4],
            true,
            false,
        )
        .expect("kv");
        assert_eq!(kv.kv_cache, (KvCache::Fp8, Chooser::Option));
        assert_eq!(kv.prompt.0, Prompt::Exact);
    }

    /// **Models that disagree resolve `auto` to the exact path**, saying why.
    #[test]
    fn disagreeing_models_resolve_to_exact() {
        assert_eq!(
            resolve(&Options::default(), &[MXFP4, Q4], true, false),
            Ok(Resolved::EXACT)
        );
        assert_eq!(auto_reason(&[MXFP4, Q4]), "models-disagree");
        // two models that both resolve to the exact path agree
        assert_eq!(auto_reason(&[Q4, DENSE]), "model-declares-exact");
        let exact_lineage = PrecisionLineage {
            prompt_fp8: false,
            decode_level: 0,
            cache_fp8: false,
            cache_with_prompt: false,
            ..*MXFP4.default_precision().expect("declared")
        };
        // a declaration of the exact path is no lossy default, so it agrees with none
        assert!(!declared_of(&exact_lineage).is_lossy());
        assert_eq!(
            resolve(&Options::default(), &[MXFP4, MXFP4], true, false)
                .expect("agree")
                .prompt,
            (Prompt::Fp8, Chooser::Model)
        );
    }

    /// **The plan is the resolution, part by part** (ABI 22): an option's part required, the
    /// model's default preferred, the attention operands following the prompt products, the
    /// exchange only for `fp8-exchange` and always preferred, the pass last.
    #[test]
    fn the_plan_is_the_resolution() {
        let auto = resolve(&Options::default(), &[MXFP4], true, false).expect("auto");
        let plan = plan_of(&auto, pass_of(&auto, None), false, false);
        tenta_serving::plugin::admit_precision_plan(
            &plan,
            tenta_serving::plugin::GroupFunction::SetPrecisionPlan,
        )
        .expect("an admitted plan");
        let of =
            |plan: &[Role], id: u32| *plan.iter().find(|entry| entry.role == id).expect("role");
        assert_eq!(
            (
                of(&plan, role::PROMPT_ACTIVATION).encoding,
                of(&plan, role::PROMPT_ACTIVATION).requirement
            ),
            (FP8_E4M3, Role::PREFERRED)
        );
        assert_eq!(of(&plan, role::VOCABULARY_HEAD).encoding, super::MXFP4);
        assert_eq!(of(&plan, role::ATTENTION_PV).encoding, FP8_E4M3);
        assert_eq!(of(&plan, role::KV_CACHE_VALUE).encoding, FP8_E4M3);
        assert_eq!(of(&plan, role::PROMPT_PASS).parameters[0], 2_048);
        assert!(
            plan.iter()
                .all(|entry| entry.role != role::TENSOR_PARALLEL_EXCHANGE)
        );
        let exact = resolve(
            &options(&[("--precision", "exact")]).unwrap(),
            &[MXFP4],
            true,
            false,
        )
        .expect("exact");
        let plan = plan_of(&exact, pass_of(&exact, None), false, false);
        assert_eq!(
            (
                of(&plan, role::PROMPT_ACTIVATION).encoding,
                of(&plan, role::PROMPT_ACTIVATION).requirement
            ),
            (Role::NATIVE, Role::REQUIRED)
        );
        assert_eq!(of(&plan, role::KV_CACHE_KEY).encoding, FP16);
        assert_eq!(of(&plan, role::PROMPT_PASS).parameters[0], 256);
        let exchange = resolve(
            &options(&[("--decode-precision", "fp8-exchange")]).unwrap(),
            &[MXFP4],
            true,
            false,
        )
        .expect("exchange");
        let plan = plan_of(&exchange, 2_048, false, false);
        let tp = of(&plan, role::TENSOR_PARALLEL_EXCHANGE);
        assert_eq!(
            (tp.encoding, tp.requirement, tp.parameters[2]),
            (FP8_E4M3, Role::PREFERRED, 16)
        );
        assert_eq!(of(&plan, role::VOCABULARY_HEAD).requirement, Role::REQUIRED);
        // a wider exact pass (an NVIDIA tensor group with its cache off) is the exact path's alone: the FP8 pass
        // keeps its own
        assert_eq!(pass_of(&exact, Some(1_024)), 1_024);
        assert_eq!(pass_of(&auto, Some(1_024)), pass_of(&auto, None));
        // a backend with no plan group serves only a plan whose required parts are native
        assert!(native_only(&plan_of(&exact, 256, false, false)).is_ok());
        assert!(native_only(&plan_of(&auto, 2_048, false, false)).is_ok());
        let fp8 = resolve(
            &options(&[("--precision", "fp8")]).unwrap(),
            &[MXFP4],
            true,
            false,
        )
        .expect("fp8");
        assert!(native_only(&plan_of(&fp8, 2_048, false, false)).is_err());
    }

    /// **The move pool is one entry of the plan, REQUIRED and its bytes** (the `move-pool` role, ADR-0050 amendment of
    /// 2026-11-18): written in role order beside the other entries, the plan still admitted; written again it replaces
    /// itself; zero removes it, and the plan is as it was.
    ///
    /// **Mutation.** Append the entry out of order, keep a zero entry, or write it PREFERRED: this fails.
    #[test]
    fn the_move_pool_is_one_required_entry_of_the_plan() {
        let before = vec![
            Role::request(role::PROMPT_PASS, Role::PREFERRED, Role::NATIVE, [0; 4]),
            Role::request(
                role::KV_HOST_STORE,
                Role::REQUIRED,
                Role::NATIVE,
                [1 << 30, 0, 0, 0],
            ),
        ];
        let written = with_move_pool(&before, 3 << 28);
        assert_eq!(written.len(), 3);
        assert_eq!(
            written[2],
            Role::request(
                role::MOVE_POOL,
                Role::REQUIRED,
                Role::NATIVE,
                [3 << 28, 0, 0, 0]
            )
        );
        tenta_serving::plugin::admit_precision_plan(
            &written,
            tenta_serving::plugin::GroupFunction::SetPrecisionPlan,
        )
        .expect("the plan is admitted");
        let again = with_move_pool(&written, 1 << 28);
        assert_eq!(again.len(), 3);
        assert_eq!(again[2].parameters, [1 << 28, 0, 0, 0]);
        assert_eq!(with_move_pool(&again, 0), before);
    }

    /// **The host reads what a load took of the stores it was offered** (ADR-0069 amendment of 2026-11-25, decision 6):
    /// a store echoed with its bytes is taken, one absent from the effective plan or echoed zero is not; a host store
    /// offered and not taken is said and served, a written disk tier not taken is refused by name; a load offered
    /// neither prints nothing.
    ///
    /// **Mutation.** Read the take off the plan asked instead of the backend's answer, or refuse an untaken host
    /// store: this fails.
    #[test]
    fn a_load_is_held_to_the_stores_its_pool_took() {
        let row =
            |id: u32, bytes: u64| Role::request(id, Role::REQUIRED, Role::NATIVE, [bytes, 0, 0, 0]);
        let asked = [
            row(role::KV_HOST_STORE, 8 << 30),
            row(role::KV_DISK_STORE, 64 << 30),
        ];
        let both = StoresTaken::of(&asked, &asked);
        assert_eq!(
            both,
            StoresTaken {
                host_asked: 8 << 30,
                host_taken: 8 << 30,
                disk_asked: 64 << 30,
                disk_taken: 64 << 30,
            }
        );
        assert!(both.offered() && both.written_tier_taken().is_ok());
        assert_eq!(
            both.fields(),
            "host_asked=8589934592 host_taken=8589934592 disk_asked=68719476736 disk_taken=68719476736"
        );
        // the disk tier absent from the answer, and echoed zero: refused by name either way
        for effective in [
            vec![row(role::KV_HOST_STORE, 8 << 30)],
            vec![
                row(role::KV_HOST_STORE, 8 << 30),
                row(role::KV_DISK_STORE, 0),
            ],
        ] {
            let taken = StoresTaken::of(&asked, &effective);
            assert_eq!((taken.host_taken, taken.disk_taken), (8 << 30, 0));
            let refused = taken.written_tier_taken().expect_err("no tier taken");
            assert!(
                refused.contains("--nvme") && refused.contains("68719476736"),
                "{refused}"
            );
        }
        // a host store offered and not taken (an engine that streams nothing for the model): said, served
        let host_only = [row(role::KV_HOST_STORE, 8 << 30)];
        let untaken = StoresTaken::of(&host_only, &[]);
        assert_eq!((untaken.host_asked, untaken.host_taken), (8 << 30, 0));
        assert!(untaken.offered() && untaken.written_tier_taken().is_ok());
        // offered neither
        let none = StoresTaken::of(&[], &asked);
        assert!(!none.offered() && none.written_tier_taken().is_ok());
    }

    /// **M1 over the ABI: a required entry the effective plan did not honour is refused**; a
    /// preferred one falls back; a developer variable's outcome is the variable's. Removing the
    /// guard of [`plan_honoured`] fails this test.
    #[test]
    fn an_unhonoured_required_part_is_refused_and_a_model_default_falls_back() {
        let answer = |id: u32, requirement: u32, encoding: u32, reason: u32| {
            Role::answer(
                &Role::request(id, requirement, encoding, [0; 4]),
                encoding,
                [0; 4],
                reason,
            )
        };
        let head =
            |requirement, reason| answer(role::VOCABULARY_HEAD, requirement, Role::NATIVE, reason);
        let refused = plan_honoured(&[head(Role::REQUIRED, Role::REASON_AWAITING_DRAFTER)])
            .expect_err("no drafter");
        assert!(
            refused.contains("vocabulary-head") && refused.contains("no-drafter"),
            "{refused}"
        );
        assert!(plan_honoured(&[head(Role::PREFERRED, Role::REASON_AWAITING_DRAFTER)]).is_ok());
        assert!(plan_honoured(&[head(Role::REQUIRED, Role::REASON_DEVELOPER_OVERRIDE)]).is_ok());
        assert!(plan_honoured(&[head(Role::REQUIRED, Role::REASON_HONOURED)]).is_ok());
        // the effective plan's words are the S21 line's
        let effective = effective_of(&[
            answer(
                role::PROMPT_ACTIVATION,
                Role::PREFERRED,
                Role::NATIVE,
                Role::REASON_WEIGHTS_STREAM,
            ),
            answer(
                role::VOCABULARY_HEAD,
                Role::PREFERRED,
                super::MXFP4,
                Role::REASON_HONOURED,
            ),
            answer(
                role::KV_CACHE_KEY,
                Role::UNNAMED,
                FP8_E4M3,
                Role::REASON_HONOURED,
            ),
            answer(
                role::TENSOR_PARALLEL_EXCHANGE,
                Role::PREFERRED,
                Role::NATIVE,
                Role::REASON_SINGLE_DEVICE,
            ),
            Role::answer(
                &Role::request(role::PROMPT_PASS, Role::PREFERRED, Role::NATIVE, [0; 4]),
                Role::NATIVE,
                [2_048, 0, 0, 0],
                Role::REASON_HONOURED,
            ),
        ]);
        assert_eq!(effective.prompt, ("exact", Some("weights-stream")));
        assert_eq!(effective.decode, ("fp8", None));
        assert_eq!((effective.kv_cache, effective.chunk), ("fp8", 2_048));
        let auto = resolve(&Options::default(), &[MXFP4], true, false).expect("auto");
        let fields = effective_fields(&auto, &effective, &[MXFP4]);
        assert!(
            fields.contains("effective_prompt=exact effective_prompt_reason=weights-stream"),
            "{fields}"
        );
        // a role's parameters print up to the last nonzero one: a model's account cap shows beside the accounting word
        let mut accounting = head(Role::REQUIRED, Role::REASON_AWAITING_DRAFTER);
        accounting.parameters = [1, 6 << 30, 0, 0];
        assert!(plan_fields(&[accounting]).contains(":1,6442450944/"));
        accounting.parameters = [1, 0, 0, 0];
        assert!(plan_fields(&[accounting]).contains(":1/"));
        let line = plan_fields(&[head(Role::REQUIRED, Role::REASON_AWAITING_DRAFTER)]);
        assert_eq!(line, "vocabulary-head=native/no-drafter");
    }

    /// **M2: the profile printed is the one that measured exactly that combination**, `unmeasured`
    /// where none did.
    #[test]
    fn the_quality_profile_is_the_combinations_own() {
        let profile = |prompt, decode, cache| quality_profile(prompt, decode, cache, &[MXFP4]);
        assert_eq!(profile("exact", "exact", "f16"), "none");
        assert_eq!(
            profile("fp8", "fp8", "fp8"),
            "evidence/TF-P02-095/s21-precision/quality-cache-fp8.md#model-declared-default"
        );
        assert!(
            profile("fp8", "fp8", "f16")
                .ends_with("quality-cache-fp8.md#prompt-decode-fp8-cache-f16")
        );
        assert!(
            profile("exact", "fp8", "f16").ends_with("quality-62.md#decode-fp8-identical-texts")
        );
        assert!(profile("fp8", "exact", "f16").ends_with("quality-62.md#prompt-fp8"));
        assert_eq!(
            profile("exact", "exact", "fp8"),
            "state-encoding:resident-key-fp8-e4m3,resident-value-fp8-e4m3"
        );
        for (prompt, decode, cache) in [
            ("fp8", "fp8-exchange", "f16"),
            ("exact", "fp8-exchange", "fp8"),
            ("exact", "fp8", "fp8"),
            ("mixed", "fp8", "f16"),
        ] {
            assert_eq!(
                profile(prompt, decode, cache),
                "unmeasured",
                "{prompt} {decode} {cache}"
            );
        }
        // a model with no MXFP4 products has no product profile at all
        assert_eq!(quality_profile("fp8", "fp8", "f16", &[Q4]), "unmeasured");
        assert_eq!(quality_profile("exact", "exact", "f16", &[Q4]), "none");
    }

    /// **The streaming prediction is conservative**: a room that holds the file and its margin does
    /// not stream, one that does not — or one that was not read — may.
    #[test]
    fn weights_may_stream_where_host_memory_cannot_hold_the_file() {
        let file = 17 << 30;
        assert!(!weights_may_stream(file, Some(64 << 30)));
        assert!(weights_may_stream(file, Some(18 << 30)));
        assert!(weights_may_stream(file, Some(0)));
        assert!(weights_may_stream(file, None));
    }

    /// **A withdrawn prompt is given back where the card holds the weights, and only there**: the files against the host
    /// room the prediction read and what the card leaves, less the files of the other models; a card whose memory is the
    /// host's own adds nothing.
    ///
    /// **Mutation.** Leave the card's room out, count it for a one-memory card, forget the other models, read the
    /// first file alone, or drop the margin: this fails.
    #[test]
    fn a_withdrawn_prompt_stays_withdrawn_only_where_the_weights_may_still_stream() {
        let gib = |count: u64| count << 30;
        // AMD's cell of 2026-11-23: a 17 GiB file, `--ram 3GiB`, a 20 GiB ceiling on the card
        assert!(weights_may_stream(gib(17), Some(gib(3))));
        assert!(!prompt_stays_withdrawn(
            &[gib(17)],
            Some(gib(3)),
            Some(gib(20)),
            0
        ));
        // a card that leaves too little: the weights may pass the two rooms (the margin counted)
        assert!(prompt_stays_withdrawn(
            &[gib(17)],
            Some(gib(3)),
            Some(gib(17)),
            0
        ));
        assert!(!prompt_stays_withdrawn(
            &[gib(17)],
            Some(gib(3)),
            Some(gib(18)),
            0
        ));
        // the server's other models hold their files on the card
        assert!(prompt_stays_withdrawn(
            &[gib(17)],
            Some(gib(3)),
            Some(gib(20)),
            gib(4)
        ));
        // a host room nobody read holds nothing; the card alone may hold the file
        assert!(prompt_stays_withdrawn(&[gib(17)], None, Some(gib(20)), 0));
        assert!(!prompt_stays_withdrawn(&[gib(17)], None, Some(gib(21)), 0));
        // every file of the model is asked
        assert!(prompt_stays_withdrawn(
            &[gib(1), gib(30)],
            Some(gib(3)),
            Some(gib(20)),
            0
        ));
        // a card whose memory is the host's own: the prediction read that memory already
        assert!(prompt_stays_withdrawn(&[gib(17)], Some(gib(3)), None, 0));
    }

    /// **A command that takes no precision is exact, and refuses the options** but the opt-outs of a release's cache
    /// (`--kv-cache f16`, `--precision exact`: what it computes already).
    #[test]
    fn other_commands_are_exact_and_refuse_the_options() {
        assert_eq!(
            resolve(&Options::default(), &[MXFP4], false, false),
            Ok(Resolved::EXACT)
        );
        let refused = resolve(
            &options(&[("--precision", "fp8")]).unwrap(),
            &[MXFP4],
            false,
            false,
        )
        .expect_err("refused");
        assert!(refused.contains("tenta serve"), "{refused}");
    }

    /// **The parser reads the four options' words and refuses everything else.**
    #[test]
    fn the_options_parse_their_words() {
        let all = options(&[
            ("--precision", "fp8"),
            ("--prompt-precision", "exact"),
            ("--decode-precision", "fp8-exchange"),
            ("--kv-cache", "f16"),
        ])
        .expect("parsed");
        assert_eq!(
            all,
            Options {
                umbrella: Some(Umbrella::Fp8),
                prompt: Some(Prompt::Exact),
                decode: Some(Decode::Fp8Exchange),
                kv_cache: Some(KvCache::F16),
                kv_cache_named: false,
                state: None,
                attention: None,
                exchange: None,
                accumulate: None,
                drafter_split: None,
                decode_activation: None,
                activation_storage: None,
                delta: None,
            }
        );
        assert!(all.any());
        assert!(!Options::default().any());
        for (option, value) in [
            ("--precision", "fp16"),
            ("--prompt-precision", "auto"),
            ("--decode-precision", "fp4"),
            ("--kv-cache", "int4"),
        ] {
            let refused = options(&[(option, value)]).expect_err("refused");
            assert!(
                refused.contains(option) && refused.contains(value),
                "{refused}"
            );
        }
        let twice =
            options(&[("--precision", "exact"), ("--precision", "fp8")]).expect_err("twice");
        assert!(twice.contains("named once"), "{twice}");
    }

    /// **`--state-precision` is the recurrent state's storage, an operator's option and a required plan entry**:
    /// `exact` writes nothing, `fp16` and `bf16` ask for the lowered state; a backend that computes only the exact path
    /// (it takes no other precision option) still takes this one and answers the plan; the other options stay refused
    /// there.
    #[test]
    fn the_recurrent_state_is_an_option_and_a_required_plan_entry() {
        let exact = options(&[("--state-precision", "exact")]).expect("exact");
        assert_eq!(exact.state, Some(None));
        let f32_written = options(&[("--state-precision", "f32")]).expect("f32");
        assert_eq!(f32_written.state, Some(Some(StatePrecision::F32)));
        let resolved_f32 = resolve(&f32_written, &[MXFP4], false, false).expect("f32 taken");
        assert!(
            !resolved_f32.is_lossy(),
            "f32 is the opt-out, not a lowering"
        );
        let entry = plan_of(&resolved_f32, EXACT_PASS, false, false)
            .into_iter()
            .find(|entry| entry.role == role::RECURRENT_STATE)
            .expect("a state entry");
        assert_eq!((entry.requirement, entry.encoding), (Role::REQUIRED, 0));
        let bf16 = options(&[("--state-precision", "bf16")]).expect("bf16");
        assert_eq!(bf16.state, Some(Some(StatePrecision::Bf16)));
        assert!(bf16.any());
        let refused = options(&[("--state-precision", "fp8")]).expect_err("fp8");
        assert!(
            refused.contains("--state-precision") && refused.contains("fp8"),
            "{refused}"
        );
        let twice = options(&[("--state-precision", "fp16"), ("--state-precision", "bf16")])
            .expect_err("twice");
        assert!(twice.contains("named once"), "{twice}");

        // a backend that takes no precision option takes this one
        let resolved = resolve(&bf16, &[MXFP4], false, false).expect("taken");
        assert_eq!(resolved.state, Some(StatePrecision::Bf16));
        assert!(resolved.is_lossy());
        assert_eq!(resolved.summary(), "mixed");
        assert_eq!(
            resolve(&exact, &[MXFP4], false, false)
                .expect("exact")
                .state,
            None
        );
        let other = options(&[("--state-precision", "bf16"), ("--kv-cache", "fp8")]).expect("both");
        assert!(
            resolve(&other, &[MXFP4], false, false).is_err(),
            "the others stay refused"
        );

        // the plan names the state, required, in role order
        let plan = plan_of(&resolved, EXACT_PASS, false, false);
        let entry = plan
            .iter()
            .find(|entry| entry.role == role::RECURRENT_STATE)
            .expect("a state entry");
        assert_eq!((entry.requirement, entry.encoding), (Role::REQUIRED, 1));
        let roles: Vec<u32> = plan.iter().map(|entry| entry.role).collect();
        assert!(roles.windows(2).all(|pair| pair[0] < pair[1]), "{roles:?}");
        let fp16 = resolve(
            &options(&[("--state-precision", "fp16")]).unwrap(),
            &[MXFP4],
            false,
            false,
        )
        .expect("fp16");
        let entry = plan_of(&fp16, EXACT_PASS, false, false)
            .into_iter()
            .find(|entry| entry.role == role::RECURRENT_STATE)
            .expect("a state entry");
        assert_eq!(entry.encoding, FP16);
        // the exact path writes none
        assert!(
            plan_of(&Resolved::EXACT, EXACT_PASS, false, false)
                .iter()
                .all(|entry| entry.role != role::RECURRENT_STATE)
        );
    }

    /// **An operator's `exact` asks the encoders for the `f32` attention**: a required `f32` pair where the process serves
    /// encoders only, and the preferred native entry otherwise; the attention option beats it.
    ///
    /// **Mutation.** Ask `f32` of a process that serves a decoder, make it preferred, or drop either product: a row below fails.
    #[test]
    fn exact_asks_the_encoders_for_the_f32_attention() {
        for which in [role::ATTENTION_QK, role::ATTENTION_PV] {
            let asked = plan_of(&Resolved::EXACT, 256, false, true);
            let entry = asked.iter().find(|e| e.role == which).expect("entry");
            assert_eq!((entry.requirement, entry.encoding), (Role::REQUIRED, 0));
            let not_asked = plan_of(&Resolved::EXACT, 256, false, false);
            let entry = not_asked.iter().find(|e| e.role == which).expect("entry");
            assert_eq!(
                (entry.requirement, entry.encoding),
                (Role::PREFERRED, Role::NATIVE)
            );
        }
    }

    #[test]
    fn the_attention_option_is_a_required_half_precision_pair_in_the_plan() {
        let on = options(&[("--attention-precision", "f16")]).expect("f16");
        assert_eq!(on.attention, Some(Some(AttentionPrecision::F16)));
        assert!(on.any());
        let exact = options(&[("--attention-precision", "exact")]).expect("exact");
        assert_eq!(exact.attention, Some(None));
        assert!(options(&[("--attention-precision", "fp8")]).is_err());
        // f32 is the diagnostic way back to the f32-probability attention: a required f32 pair, not a lowered path
        let f32_pair = options(&[("--attention-precision", "f32")]).expect("f32");
        assert_eq!(f32_pair.attention, Some(Some(AttentionPrecision::F32)));
        let mut back = Resolved::EXACT;
        back.attention = Some(AttentionPrecision::F32);
        assert!(!back.is_lossy());
        let back_plan = plan_of(&back, 256, false, false);
        for which in [role::ATTENTION_QK, role::ATTENTION_PV] {
            let entry = back_plan.iter().find(|e| e.role == which).expect("entry");
            assert_eq!((entry.requirement, entry.encoding), (Role::REQUIRED, 0));
        }
        assert!(
            options(&[
                ("--attention-precision", "f16"),
                ("--attention-precision", "exact")
            ])
            .is_err()
        );
        let mut resolved = Resolved::EXACT;
        resolved.attention = Some(AttentionPrecision::F16);
        assert!(resolved.is_lossy());
        let plan = plan_of(&resolved, 256, false, false);
        for which in [role::ATTENTION_QK, role::ATTENTION_PV] {
            let entry = plan
                .iter()
                .find(|entry| entry.role == which)
                .expect("an attention entry");
            assert_eq!((entry.requirement, entry.encoding), (Role::REQUIRED, FP16));
        }
        let exact_plan = plan_of(&Resolved::EXACT, 256, false, false);
        let entry = exact_plan
            .iter()
            .find(|entry| entry.role == role::ATTENTION_QK)
            .expect("entry");
        assert_eq!(
            (entry.requirement, entry.encoding),
            (Role::PREFERRED, Role::NATIVE)
        );
    }

    #[test]
    fn the_exchange_option_is_a_required_entry_naming_its_format() {
        let bf16 = options(&[("--exchange-precision", "bf16")]).expect("bf16");
        assert_eq!(bf16.exchange, Some(Some(ExchangeFormat::Bf16)));
        assert!(bf16.any());
        let native = options(&[("--exchange-precision", "native")]).expect("native");
        assert_eq!(native.exchange, Some(None));
        assert!(options(&[("--exchange-precision", "fp8")]).is_err());
        assert!(
            options(&[
                ("--exchange-precision", "f32"),
                ("--exchange-precision", "bf16")
            ])
            .is_err()
        );
        let entry_of = |exchange| {
            let mut resolved = Resolved::EXACT;
            resolved.exchange = exchange;
            plan_of(&resolved, 256, false, false)
                .into_iter()
                .find(|entry| entry.role == role::TENSOR_PARALLEL_EXCHANGE)
        };
        assert!(entry_of(None).is_none());
        let bf16 = entry_of(Some(ExchangeFormat::Bf16)).expect("a bf16 entry");
        assert_eq!((bf16.requirement, bf16.encoding), (Role::REQUIRED, 1));
        let f32 = entry_of(Some(ExchangeFormat::F32)).expect("an f32 entry");
        assert_eq!((f32.requirement, f32.encoding), (Role::REQUIRED, 0));
        // the exact exchange is no lossy part; the BF16 one is named
        let mut exact = Resolved::EXACT;
        exact.exchange = Some(ExchangeFormat::F32);
        assert!(!exact.is_lossy());
        exact.exchange = Some(ExchangeFormat::Bf16);
        assert!(exact.is_lossy());
        // two options naming the exchange's format are refused
        let both = options(&[
            ("--exchange-precision", "f32"),
            ("--decode-precision", "fp8-exchange"),
        ])
        .expect("both parse");
        assert!(resolve(&both, &[], true, false).is_err());
    }

    /// **The exchange is named on the start-up line and in the effective fields**: the asked word (`native` where
    /// nothing was written, which on NVIDIA is the BF16 wire), and the wire the backend's effective plan reports
    /// (`none` on one card). An explicit `bf16` answers differently from the exact path (lossy), an explicit `f32` does
    /// not, and the unwritten default stays unflagged because the host cannot know the backend's own wire: the
    /// effective fields are what say it.
    /// **Mutation caught:** a wire mapped to another word, or the unnamed role read as `f32`.
    #[test]
    fn the_exchange_is_named_asked_and_effective() {
        let mut resolved = Resolved::EXACT;
        assert_eq!(resolved.exchange_word(), "native");
        resolved.exchange = Some(ExchangeFormat::Bf16);
        assert_eq!(resolved.exchange_word(), "bf16");
        assert!(resolved.is_lossy());
        assert_eq!(resolved.summary(), "mixed");
        resolved.exchange = Some(ExchangeFormat::F32);
        assert_eq!(resolved.exchange_word(), "f32");
        assert!(!resolved.is_lossy());
        assert_eq!(resolved.summary(), "exact");
        let mut compressed = Resolved::EXACT;
        compressed.decode = (Decode::Fp8Exchange, Chooser::Option);
        assert_eq!(compressed.exchange_word(), "e4m3-block16");

        use tenta_serving::plugin::TensorCompositionRepr as Composition;
        let wire = |ranks, exchange_encoding, exchange_block| {
            let composition = Composition {
                ranks,
                exchange_encoding,
                exchange_block,
                ..Composition::UNWRITTEN
            };
            effective_of(&[]).composed(Some(&composition)).exchange
        };
        assert_eq!(wire(2, Composition::ENCODING_BF16, 0), "bf16");
        assert_eq!(wire(2, Composition::ENCODING_F32, 0), "f32");
        assert_eq!(wire(4, Composition::ENCODING_F16, 0), "f16");
        assert_eq!(
            wire(2, Composition::ENCODING_E4M3, Composition::E4M3_BLOCK),
            "e4m3-block16"
        );
        assert_eq!(wire(1, Composition::ENCODING_BF16, 0), "none");
        assert_eq!(effective_of(&[]).composed(None).exchange, "none");

        let mut effective = effective_of(&[]);
        effective.exchange = "bf16";
        let fields = effective_fields(&Resolved::EXACT, &effective, &[]);
        assert!(
            fields.contains(" effective_exchange=bf16 effective_prefill_chunk="),
            "{fields}"
        );
    }

    /// **`--decode-activation-precision` is a required `decode-activation` entry in role order, its own part**
    /// (TF-P02-104): `fp8` asks E4M3 with one scale a token, `exact` the native blocks, nothing written writes no entry;
    /// `--precision fp8` never names it; it is lossy and printed; a model without MXFP4 products and a backend whose FP8 is
    /// the cache alone refuse it; a second spelling and an unknown word are refused.
    ///
    /// **Mutation caught:** the entry left out, written preferred, or out of role order; the umbrella taking it.
    #[test]
    fn the_decode_activation_option_is_a_required_entry_of_its_own() {
        let of = |words: &[(&str, &str)], models: &[ModelClass]| {
            resolve(&options(words).expect("parsed"), models, true, false)
        };
        let entry = |resolved: &Resolved| {
            let plan = plan_of(resolved, EXACT_PASS, false, false);
            assert!(plan.windows(2).all(|pair| pair[0].role < pair[1].role));
            plan.into_iter()
                .find(|entry| entry.role == role::DECODE_ACTIVATION)
                .map(|entry| (entry.requirement, entry.encoding, entry.parameters))
        };
        let fp8 = of(&[("--decode-activation-precision", "fp8")], &[MXFP4]).expect("fp8");
        assert_eq!(entry(&fp8), Some((Role::REQUIRED, FP8_E4M3, [0; 4])));
        assert!(fp8.is_lossy());
        // beside the model's declared default (FP8 prompt products, head and cache) the summary is mixed
        assert_eq!(fp8.summary(), "mixed");
        let exact = of(&[("--decode-activation-precision", "exact")], &[MXFP4]).expect("exact");
        assert_eq!(entry(&exact), Some((Role::REQUIRED, Role::NATIVE, [0; 4])));
        for nothing in [
            of(&[], &[MXFP4]).expect("nothing"),
            of(&[("--precision", "fp8")], &[MXFP4]).expect("umbrella"),
        ] {
            assert_eq!(entry(&nothing), None);
            assert_eq!(nothing.decode_activation, None);
        }
        assert!(of(&[("--decode-activation-precision", "fp8")], &[Q4]).is_err());
        assert!(
            resolve(
                &options(&[("--decode-activation-precision", "fp8")]).expect("parsed"),
                &[MXFP4],
                true,
                true
            )
            .is_err()
        );
        // an instrument (a command that takes no other precision) takes it alone, over the exact path
        let instrument = resolve(
            &options(&[("--decode-activation-precision", "fp8")]).expect("parsed"),
            &[MXFP4],
            false,
            false,
        )
        .expect("an instrument");
        assert_eq!(entry(&instrument), Some((Role::REQUIRED, FP8_E4M3, [0; 4])));
        assert_eq!(instrument.prompt.0, Prompt::Exact);
        assert!(
            resolve(
                &options(&[("--decode-activation-precision", "fp8")]).expect("parsed"),
                &[Q4],
                false,
                false
            )
            .is_err()
        );
        assert!(
            resolve(
                &options(&[
                    ("--decode-activation-precision", "fp8"),
                    ("--prompt-precision", "fp8")
                ])
                .expect("parsed"),
                &[MXFP4],
                false,
                false
            )
            .is_err()
        );
        assert!(options(&[("--decode-activation-precision", "fp4")]).is_err());
        assert!(
            options(&[
                ("--decode-activation-precision", "fp8"),
                ("--decode-activation-precision", "exact")
            ])
            .is_err()
        );
        // the effective plan reads the backend's answer
        let answered = [Role::answer(
            &Role::request(role::DECODE_ACTIVATION, Role::REQUIRED, FP8_E4M3, [0; 4]),
            FP8_E4M3,
            [0; 4],
            Role::REASON_HONOURED,
        )];
        let effective = effective_of(&answered);
        assert_eq!(effective.decode_activation, "fp8");
        assert!(
            effective_fields(&fp8, &effective, &[MXFP4])
                .ends_with(" effective_decode_activation=fp8")
        );
        assert_eq!(effective_of(&[]).decode_activation, "exact");
    }

    /// **`--attention-accumulate` is a required plan entry, kept in role order beside the verify lanes**; `native` writes none.
    #[test]
    fn the_accumulation_option_is_a_required_entry_in_role_order() {
        let of = |word: &str| {
            resolve(
                &options(&[("--attention-accumulate", word)]).expect("parsed"),
                &[],
                true,
                false,
            )
            .expect("resolved")
        };
        assert!(
            !plan_of(&of("native"), EXACT_PASS, false, false)
                .iter()
                .any(|entry| entry.role == role::ATTENTION_ACCUMULATE)
        );
        for (word, encoding) in [("f16", FP16), ("f32", 0)] {
            let mut plan = plan_of(&of(word), EXACT_PASS, false, false);
            insert_in_role_order(&mut plan, verify_lanes_request(true));
            assert!(plan.windows(2).all(|pair| pair[0].role < pair[1].role));
            let entry = plan
                .iter()
                .find(|entry| entry.role == role::ATTENTION_ACCUMULATE)
                .expect("the entry");
            assert_eq!(
                (entry.requirement, entry.encoding),
                (Role::REQUIRED, encoding)
            );
            assert!(plan.windows(2).all(|pair| pair[0].role <= pair[1].role));
        }
        assert!(options(&[("--attention-accumulate", "f8")]).is_err());
    }

    /// **`--drafter-split` is a preferred `drafter-split` entry, after every other role** (TF-P02-104 S4): `group` asks `1`,
    /// `one-card` `0`, nothing written no entry; another word and the option twice are refused.
    ///
    /// **Mutation caught:** the entry written required (a backend that does not list the role would refuse the load), or
    /// the two words swapped.
    #[test]
    fn the_drafter_split_option_is_a_preferred_entry() {
        let of = |words: &[(&str, &str)]| {
            plan_of(
                &resolve(&options(words).expect("parsed"), &[], true, false).expect("resolved"),
                EXACT_PASS,
                false,
                false,
            )
        };
        assert!(
            !of(&[])
                .iter()
                .any(|entry| entry.role == role::DRAFTER_SPLIT)
        );
        for (word, asked) in [("group", 1), ("one-card", 0)] {
            let plan = of(&[("--drafter-split", word)]);
            let entry = plan
                .iter()
                .find(|entry| entry.role == role::DRAFTER_SPLIT)
                .expect("the entry");
            assert_eq!(
                (entry.requirement, entry.encoding, entry.parameters),
                (Role::PREFERRED, Role::NATIVE, [asked, 0, 0, 0])
            );
            assert!(plan.windows(2).all(|pair| pair[0].role < pair[1].role));
        }
        assert!(options(&[("--drafter-split", "both")]).is_err());
        assert!(options(&[("--drafter-split", "group"), ("--drafter-split", "group")]).is_err());
    }

    /// **`--delta-precision bf16x3` is a required `delta-rule-product` entry** (ADR-0050 amendment of 2026-12-10): the
    /// operator's word, last in role order; `exact` and nothing written name no entry, and a third word is refused.
    #[test]
    fn the_split_delta_rule_is_a_required_entry() {
        let of = |words: &[(&str, &str)]| {
            plan_of(
                &resolve(&options(words).expect("parsed"), &[], true, false).expect("resolved"),
                EXACT_PASS,
                false,
                false,
            )
        };
        let named = |plan: &[Role]| {
            plan.iter()
                .find(|entry| entry.role == role::DELTA_RULE_PRODUCT)
                .map(|entry| (entry.requirement, entry.encoding, entry.parameters))
        };
        assert_eq!(named(&of(&[])), None);
        assert_eq!(named(&of(&[("--delta-precision", "exact")])), None);
        let plan = of(&[("--delta-precision", "bf16x3")]);
        assert_eq!(named(&plan), Some((Role::REQUIRED, Role::NATIVE, [0; 4])));
        assert!(plan.windows(2).all(|pair| pair[0].role < pair[1].role));
        assert!(options(&[("--delta-precision", "bf16")]).is_err());
        // **the default** (the coordinator's word on the owner's bars, 2026-12-10): PREFERRED where nothing is written,
        // none under a written delta rule or the exact prompt
        let entry = |words: &[(&str, &str)]| {
            delta_split_entry(
                &resolve(&options(words).expect("parsed"), &[], true, false).expect("resolved"),
            )
            .map(|entry| (entry.role, entry.requirement, entry.encoding))
        };
        assert_eq!(
            entry(&[]),
            Some((role::DELTA_RULE_PRODUCT, Role::PREFERRED, Role::NATIVE))
        );
        for words in [
            &[("--delta-precision", "exact")][..],
            &[("--delta-precision", "bf16x3")],
            &[("--prompt-precision", "exact")],
            &[("--precision", "exact")],
        ] {
            assert_eq!(entry(words), None, "{words:?}");
        }
        assert!(
            resolve(
                &options(&[("--delta-precision", "bf16x3")]).expect("parsed"),
                &[],
                false,
                false
            )
            .is_err()
        );
    }

    /// **The effective prompt names the integer product** (owner decision of 2026-11-06, the CPU hybrid decoder): a backend that answers the prompt activation in `Q8` blocks is reported as `q8`,
    /// not as the exact path, and is not a plan whose mixed rounds the exact proof covers.
    ///
    /// **Mutation caught:** a `q8` answer folded into `exact` in the run's line.
    #[test]
    fn an_integer_prompt_is_reported_as_q8() {
        let plan = [Role::request(
            role::PROMPT_ACTIVATION,
            Role::PREFERRED,
            Q8_BLOCKS,
            [0; 4],
        )];
        assert_eq!(effective_of(&plan).prompt.0, "q8");
        assert!(!served_mixed_plan(Some(&plan)).exact_compute);
    }

    /// **The Apple GPU Stream program's prompt roads on the start line** (ADR-0050 amendment of 2026-12-10): its default
    /// answers the prompt entry `BF16` (bf16 operands in the expert tiles) and the line says `bf16`, lossy;
    /// `--prompt-precision exact` answers native and the line says `exact`.
    ///
    /// **Mutation caught:** a bf16 answer folded into `exact` on the start line.
    #[test]
    fn a_bf16_prompt_is_reported_as_bf16_and_an_exact_one_as_exact() {
        let bf16 = [Role::request(
            role::PROMPT_ACTIVATION,
            Role::PREFERRED,
            tenta_serving::plugin::PLAN_BF16,
            [0; 4],
        )];
        assert_eq!(effective_of(&bf16).prompt.0, "bf16");
        let mixed = served_mixed_plan(Some(&bf16));
        assert!(!mixed.exact_compute);
        assert!(mixed.prompt_bf16);
        let exact = [Role::request(
            role::PROMPT_ACTIVATION,
            Role::REQUIRED,
            Role::NATIVE,
            [0; 4],
        )];
        assert_eq!(effective_of(&exact).prompt.0, "exact");
    }

    /// **A CPU decoder's integer decode** (owner decision of 2026-11-25, ADR-0050 amendment of 2026-11-26).
    /// `--decode-activation-precision q8` writes the required `Q8` entry, lossy in the summary; its `exact` stays the
    /// required native entry. Where the backend's architecture row is on, a decoder's plan with nothing written about
    /// the decode gains a preferred `Q8` entry, in role order, whatever the command (an instrument's default is the
    /// server's); `--decode-precision exact`, `--precision exact` and an operator's exact prompt write none, and an
    /// operator's own entry is left as written. The run's line names what was asked, the effective line a `Q8` answer as
    /// `q8`, and such a plan is not one the exact mixed-round proof covers. The site asks the default for a decoder on
    /// a backend whose row is on, and x86-64's row is off, as measured. A side model without a cache is not sent the
    /// integer decode.
    ///
    /// **Mutation caught (2026-11-26):** the default written required; written beside an operator's exact prompt, beside
    /// `--decode-precision exact` or over an operator's own entry; the `q8` word not counted as lossy; a `Q8` answer
    /// folded into `exact` in the effective line or in the mixed-round reading; the site asking it for an encoder or
    /// without the row; x86-64's row turned on; a tower sent the integer decode.
    #[test]
    fn a_cpu_decoders_integer_decode_is_the_operators_word_or_its_architectures_row() {
        let planned = |words: &[(&str, &str)], takes: bool, row: bool| {
            let resolved =
                resolve(&options(words).expect("parsed"), &[Q4], takes, false).expect("resolved");
            let mut plan = plan_of(&resolved, EXACT_PASS, true, false);
            if row && let Some(entry) = integer_decode_entry(&resolved, &plan) {
                insert_in_role_order(&mut plan, entry);
            }
            assert!(plan.windows(2).all(|pair| pair[0].role < pair[1].role));
            (
                plan.iter()
                    .find(|entry| entry.role == role::DECODE_ACTIVATION)
                    .map(|entry| (entry.requirement, entry.encoding, entry.parameters)),
                decode_activation_word(&resolved, &plan),
            )
        };
        let integer = (
            Some((Role::PREFERRED, Q8_BLOCKS, [0; 4])),
            "q8/backend-default",
        );
        let none = (None, "native");
        // where the row is on
        assert_eq!(planned(&[], true, true), integer);
        assert_eq!(
            planned(&[], false, true),
            integer,
            "an instrument's default"
        );
        assert_eq!(
            planned(&[("--prompt-precision", "q8")], true, true),
            integer
        );
        assert_eq!(planned(&[("--kv-cache", "f16")], true, true), integer);
        assert_eq!(
            planned(&[("--decode-precision", "exact")], true, true),
            none
        );
        assert_eq!(planned(&[("--precision", "exact")], true, true), none);
        assert_eq!(
            planned(&[("--prompt-precision", "exact")], true, true),
            none
        );
        // the operator's words, whatever the row
        for row in [false, true] {
            assert_eq!(
                planned(&[("--decode-activation-precision", "q8")], true, row),
                (Some((Role::REQUIRED, Q8_BLOCKS, [0; 4])), "q8/option")
            );
            assert_eq!(
                planned(
                    &[
                        ("--prompt-precision", "exact"),
                        ("--decode-activation-precision", "q8")
                    ],
                    true,
                    row
                ),
                (Some((Role::REQUIRED, Q8_BLOCKS, [0; 4])), "q8/option")
            );
            assert_eq!(
                planned(&[("--decode-activation-precision", "exact")], true, row),
                (Some((Role::REQUIRED, Role::NATIVE, [0; 4])), "exact/option")
            );
        }
        // where it is off, nothing written writes nothing
        assert_eq!(planned(&[], true, false), none);
        let q8 = resolve(
            &options(&[("--decode-activation-precision", "q8")]).expect("parsed"),
            &[Q4],
            true,
            false,
        )
        .expect("q8");
        assert!(q8.is_lossy());
        assert_eq!(q8.summary(), "mixed");
        assert!(options(&[("--decode-activation-precision", "q4")]).is_err());
        // the effective plan reads the backend's answer
        let answered = [Role::answer(
            &Role::request(role::DECODE_ACTIVATION, Role::PREFERRED, Q8_BLOCKS, [0; 4]),
            Q8_BLOCKS,
            [0; 4],
            Role::REASON_HONOURED,
        )];
        let effective = effective_of(&answered);
        assert_eq!(effective.decode_activation, "q8");
        assert!(
            effective_fields(&Resolved::EXACT, &effective, &[Q4])
                .ends_with(" effective_decode_activation=q8")
        );
        assert!(!served_mixed_plan(Some(&answered)).exact_compute);
        // a decode the backend did not compute in integers (Whisper: native, not computed) reads exact
        let declined = [Role::answer(
            &Role::request(role::DECODE_ACTIVATION, Role::PREFERRED, Q8_BLOCKS, [0; 4]),
            Role::NATIVE,
            [0; 4],
            Role::REASON_NOT_COMPUTED,
        )];
        assert_eq!(effective_of(&declined).decode_activation, "exact");
        // a side model without a cache is not sent the integer decode; a speech model, and any other decode word, keep theirs
        let integer_decode =
            Role::request(role::DECODE_ACTIVATION, Role::REQUIRED, Q8_BLOCKS, [0; 4]);
        let narrowed = Role::request(role::DECODE_ACTIVATION, Role::REQUIRED, FP8_E4M3, [0; 4]);
        let prompt = Role::request(
            role::PROMPT_ACTIVATION,
            Role::REQUIRED,
            F32_ACTIVATION,
            [0; 4],
        );
        for profile in [
            tenta_serving::vision_artifact::VISION_PROFILE,
            tenta_serving::piper_artifact::PIPER_PROFILE,
        ] {
            assert_eq!(
                side_load_plan(&[prompt, integer_decode], profile, false).as_ref(),
                &[prompt]
            );
            assert_eq!(
                side_load_plan(&[prompt, narrowed], profile, false).as_ref(),
                &[prompt, narrowed]
            );
        }
        assert_eq!(
            side_load_plan(&[prompt, integer_decode], "a-speech-model", false).as_ref(),
            &[prompt, integer_decode]
        );
        // Default integer activations require a matching decoder and architecture.
        // An original Nano release must keep its native input path on every CPU.
        let site: String = include_str!("main.rs")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert!(site.contains(
            "if !native_nano && arguments.backend.decodes_in_integers_by_default() && !all_encoders && let Some(entry) = \
             precision::integer_decode_entry(&resolved, &plan) { precision::insert_in_role_order(&mut plan, entry); }"
        ));
        assert!(site.contains("precision::decode_activation_word(&resolved, &plan),"));
        // the rows as measured: x86-64 loses a tenth of its decode to the integer product (7950X, 2026-11-26); the
        // GB10 gains a tenth to a quarter (2026-11-26); an Apple CPU has no served cell
        use crate::backend::integer_decode_on;
        for os in ["linux", "windows", "macos"] {
            assert!(!integer_decode_on("x86_64", os), "x86-64 on {os}");
            assert_eq!(
                integer_decode_on("aarch64", os),
                os == "linux",
                "aarch64 on {os}"
            );
            assert!(
                !integer_decode_on("riscv64", os),
                "an architecture without a row"
            );
        }
        // the host's own target reads its row, and only the CPU backend asks it
        assert_eq!(
            crate::backend::Backend::Cpu.decodes_in_integers_by_default(),
            cfg!(all(target_arch = "aarch64", target_os = "linux"))
        );
        assert!(!crate::backend::Backend::Amd.decodes_in_integers_by_default());
    }

    /// **A lone decode row's order is the plan's default on a backend that orders it so, and the exact decode's word
    /// keeps the batch's** (owner, 2026-12-05; ADR-0050 amendment of 2026-12-05): with nothing written, `auto`, `fp8` or
    /// `--decode-precision fp8` the plan carries `lone-decode-row` PREFERRED and `NATIVE` (the line's `lone_decode_row=vector`);
    /// `--decode-precision exact` and `--precision exact` write none (`batch`). The site asks it only for the backend's row and
    /// a decoder, and only the Apple GPU's row is on.
    ///
    /// **Mutation caught:** the entry written required, written under the exact decode, the word reading `vector` without the
    /// entry, the site asking it for an encoder or for every backend.
    #[test]
    fn a_lone_decode_rows_order_is_the_default_and_the_exact_decode_keeps_the_batchs() {
        let planned = |words: &[(&str, &str)]| {
            let resolved =
                resolve(&options(words).expect("parsed"), &[Q4], true, false).expect("resolved");
            let mut plan = plan_of(&resolved, EXACT_PASS, false, false);
            if let Some(entry) = lone_decode_row_entry(&resolved) {
                insert_in_role_order(&mut plan, entry);
            }
            assert!(plan.windows(2).all(|pair| pair[0].role < pair[1].role));
            (
                plan.iter()
                    .find(|entry| entry.role == role::LONE_DECODE_ROW)
                    .map(|entry| (entry.requirement, entry.encoding, entry.parameters)),
                lone_decode_row_word(&plan),
            )
        };
        let vector = (Some((Role::PREFERRED, Role::NATIVE, [0; 4])), "vector");
        let batch = (None, "batch");
        assert_eq!(planned(&[]), vector);
        assert_eq!(planned(&[("--precision", "auto")]), vector);
        assert_eq!(planned(&[("--prompt-precision", "exact")]), vector);
        assert_eq!(planned(&[("--decode-precision", "exact")]), batch);
        assert_eq!(planned(&[("--precision", "exact")]), batch);
        let site: String = include_str!("main.rs")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert!(site.contains(
            "if arguments.backend.orders_a_lone_decode_row() && !all_encoders && let Some(entry) = \
             precision::lone_decode_row_entry(&resolved) { precision::insert_in_role_order(&mut plan, entry); }"
        ));
        assert!(site.contains("precision::lone_decode_row_word(&plan),"));
        assert!(!crate::backend::Backend::Amd.orders_a_lone_decode_row());
        assert!(!crate::backend::Backend::Cpu.orders_a_lone_decode_row());
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        assert!(crate::backend::Backend::AppleGpu.orders_a_lone_decode_row());
    }

    /// **A table's prompt default replaces an exact prompt nobody wrote, never a written one**: the chooser of a model
    /// that declares no lossy default is `Exact` (the first served set of 2026-12-07 found the default never fired on
    /// Gemma 4 31B because the rule asked `Model` alone).
    ///
    /// **Mutation caught:** the rule asks `Model` alone (the first assertion fails), or lets an option's `exact` go.
    #[test]
    fn a_listed_default_replaces_an_unwritten_exact_prompt_only() {
        let resolved = resolve(&options(&[]).unwrap(), &[Q4], true, false).unwrap();
        assert!(
            a_listed_default_may_replace(resolved.prompt),
            "{:?}",
            resolved.prompt
        );
        assert!(a_listed_default_may_replace((
            Prompt::Exact,
            Chooser::Model
        )));
        let written = resolve(
            &options(&[("--prompt-precision", "exact")]).unwrap(),
            &[Q4],
            true,
            false,
        )
        .unwrap();
        assert!(!a_listed_default_may_replace(written.prompt));
        assert!(!a_listed_default_may_replace((
            Prompt::W8a8,
            Chooser::Option
        )));
        assert!(!a_listed_default_may_replace((Prompt::Fp8, Chooser::Model)));
    }

    /// **`--prompt-precision w8a8` is a required `int8` prompt activation** (owner decision of 2026-11-09: the Apple GPU W8A8
    /// prompt product is an option, never a default): the plan requires the registry's row-major `int8` code for the prompt
    /// activation, the attention entries stay the model's own, the pass is the exact path's, and the effective line names
    /// `w8a8` when the backend answers `int8`. A backend whose `fp8` is the cache alone (NVIDIA) refuses it by name before
    /// anything loads; nobody who does not write the flag is asked for it.
    ///
    /// **Mutation caught:** `w8a8` sent preferred (a backend would fall back silently), sent as `Q8` blocks or as the
    /// attention's encoding, folded into `exact` in the run's line, or admitted by the NVIDIA resolution.
    #[test]
    fn w8a8_is_a_required_int8_prompt_activation() {
        let w8a8 = resolve(
            &options(&[("--prompt-precision", "w8a8")]).unwrap(),
            &[Q4],
            true,
            false,
        )
        .expect("w8a8");
        assert_eq!(w8a8.prompt, (Prompt::W8a8, Chooser::Option));
        assert_eq!(w8a8.prompt.0.as_str(), "w8a8");
        assert_eq!(w8a8.summary(), "mixed");
        let plan = plan_of(&w8a8, pass_of(&w8a8, None), false, false);
        tenta_serving::plugin::admit_precision_plan(
            &plan,
            tenta_serving::plugin::GroupFunction::SetPrecisionPlan,
        )
        .expect("an admitted plan");
        let of = |id: u32| *plan.iter().find(|entry| entry.role == id).expect("role");
        let prompt = of(role::PROMPT_ACTIVATION);
        assert_eq!(
            (prompt.encoding, prompt.requirement),
            (INT8, Role::REQUIRED)
        );
        assert_eq!(of(role::ATTENTION_QK).encoding, Role::NATIVE);
        assert_eq!(of(role::ATTENTION_PV).encoding, Role::NATIVE);
        assert_eq!(of(role::PROMPT_PASS).parameters[0], EXACT_PASS as u64);
        assert!(native_only(&plan).is_err());
        let effective = [Role::answer(&prompt, INT8, [0; 4], Role::REASON_HONOURED)];
        assert_eq!(effective_of(&effective).prompt.0, "w8a8");
        assert!(plan_honoured(&effective).is_ok());
        assert!(!served_mixed_plan(Some(&effective)).exact_compute);
        assert!(plan_fields(&effective).contains("prompt-activation=int8/"));
        // the NVIDIA backend computes no prompt product but its own: refused by name
        let refused = resolve(
            &options(&[("--prompt-precision", "w8a8")]).unwrap(),
            &[Q4],
            true,
            true,
        )
        .expect_err("refused");
        assert!(refused.contains("--prompt-precision"), "{refused}");
        // the default asks nothing of it
        let plain = resolve(&Options::default(), &[Q4], true, false).expect("auto");
        let plan = plan_of(&plain, pass_of(&plain, None), false, false);
        assert!(plan.iter().all(|entry| entry.encoding != INT8));
    }

    /// **A listed profile kind's per-token INT8 road is a preferred `INT8` pair** (the owner's decision of 2026-12-19,
    /// ADR-0050 amendment of 2026-12-19): where nothing was written, the prompt and the decode each take it (as `tenta`'s
    /// start applies `backend::INT8_ACTIVATION_ROWS`), the plan asks `INT8` of `prompt-activation` and
    /// `decode-activation` preferred with a native head, the effective line names `int8-token` for both, the mixed-round
    /// proof holds it in scope, and a backend that answers it exact says `not-computed`. Each opt-out keeps its own pass:
    /// `--prompt-precision exact` the prompt, `--decode-precision exact` and `--decode-activation-precision` the decode,
    /// `--precision exact` both.
    ///
    /// **Mutation caught:** the pair sent required (a backend without the product would refuse the load), the decode
    /// entry left out, the head asked `MXFP4`, the prompt named `w8a8` on a listed kind, an opt-out replaced by the
    /// default, or the decode's `not-computed` dropped.
    #[test]
    fn a_listed_kinds_int8_token_is_a_preferred_int8_pair() {
        let listed_on = |written: &[(&str, &str)], takes_precision: bool| {
            let mut resolved = resolve(&options(written).unwrap(), &[Q4], takes_precision, false)
                .expect("resolved");
            take_listed_int8_token(&mut resolved);
            resolved
        };
        let listed = |written: &[(&str, &str)]| listed_on(written, true);
        let road = listed(&[]);
        assert_eq!(road.prompt, (Prompt::Int8Token, Chooser::Model));
        assert_eq!(road.decode, (Decode::Int8Token, Chooser::Model));
        assert_eq!(
            (road.prompt.0.as_str(), road.decode.0.as_str()),
            ("int8-token", "int8-token")
        );
        let plan = plan_of(&road, pass_of(&road, None), false, false);
        tenta_serving::plugin::admit_precision_plan(
            &plan,
            tenta_serving::plugin::GroupFunction::SetPrecisionPlan,
        )
        .expect("an admitted plan");
        let of = |id: u32| *plan.iter().find(|entry| entry.role == id).expect("role");
        let (prompt, decode) = (of(role::PROMPT_ACTIVATION), of(role::DECODE_ACTIVATION));
        assert_eq!(
            (prompt.encoding, prompt.requirement),
            (INT8, Role::PREFERRED)
        );
        assert_eq!(
            (decode.encoding, decode.requirement),
            (INT8, Role::PREFERRED)
        );
        assert_eq!(of(role::VOCABULARY_HEAD).encoding, Role::NATIVE);
        // honoured: both passes named `int8-token` on a listed kind, the W8A8 product's word elsewhere
        let honoured = [
            Role::answer(&prompt, INT8, [0; 4], Role::REASON_HONOURED),
            Role::answer(&decode, INT8, [0; 4], Role::REASON_HONOURED),
        ];
        let effective = effective_of(&honoured).token_int8(true);
        assert_eq!(effective.prompt, ("int8-token", None));
        assert_eq!(effective.decode, ("int8-token", None));
        assert_eq!(effective.decode_activation, "int8-token");
        assert_eq!(effective_of(&honoured).prompt.0, "int8-token");
        // asked of the prompt alone: the kind names it, the W8A8 product's word elsewhere
        assert_eq!(
            effective_of(&honoured[..1]).token_int8(true).prompt.0,
            "int8-token"
        );
        assert_eq!(
            effective_of(&honoured[..1]).token_int8(false).prompt.0,
            "w8a8"
        );
        assert!(plan_honoured(&honoured).is_ok());
        assert!(served_mixed_plan(Some(&honoured)).exact_compute);
        assert!(
            quality_profile("int8-token", "int8-token", "f16", &[])
                .contains("ADR-0050-amendment-2026-12-19")
        );
        // a backend without the product answers exact, not computed, and the line says so
        let exact = [
            Role::answer(&prompt, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED),
            Role::answer(&decode, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED),
        ];
        let effective = effective_of(&exact).token_int8(true);
        assert_eq!(effective.prompt, ("exact", Some("not-computed")));
        assert_eq!(effective.decode, ("exact", Some("not-computed")));
        assert!(plan_honoured(&exact).is_ok());
        assert_eq!(decode_activation_word(&road, &plan), "int8-token/model");
        // each opt-out keeps its own pass
        let prompt_exact = listed(&[("--prompt-precision", "exact")]);
        assert_eq!(prompt_exact.prompt, (Prompt::Exact, Chooser::Option));
        assert_eq!(prompt_exact.decode.0, Decode::Int8Token);
        let decode_exact = listed(&[("--decode-precision", "exact")]);
        assert_eq!(decode_exact.prompt.0, Prompt::Int8Token);
        assert_eq!(decode_exact.decode, (Decode::Exact, Chooser::Option));
        let activation = listed(&[("--decode-activation-precision", "exact")]);
        assert_eq!(activation.decode.0, Decode::Exact);
        let all_exact = listed(&[("--precision", "exact")]);
        assert_eq!(
            (all_exact.prompt.0, all_exact.decode.0),
            (Prompt::Exact, Decode::Exact)
        );
        let plan = plan_of(&all_exact, pass_of(&all_exact, None), false, false);
        assert!(plan.iter().all(|entry| entry.encoding != INT8));
        // an operator's exact decode is required of the decode's activations, native, so a backend that computes the
        // kind on the INT8 road alone refuses it by name
        for written in [
            &[("--decode-precision", "exact")][..],
            &[("--precision", "exact")][..],
        ] {
            let resolved = listed(written);
            let plan = plan_of(&resolved, pass_of(&resolved, None), false, false);
            let decode = *plan
                .iter()
                .find(|entry| entry.role == role::DECODE_ACTIVATION)
                .expect("a decode-activation entry");
            assert_eq!(
                (decode.encoding, decode.requirement),
                (Role::NATIVE, Role::REQUIRED),
                "{written:?}"
            );
        }
        // a command that is `serve` without the socket (`bench`, `gate`) reads `--precision exact` as `serve` does
        let bench_exact = listed_on(&[("--precision", "exact")], false);
        assert_eq!(bench_exact.prompt, (Prompt::Exact, Chooser::Option));
        assert_eq!(bench_exact.decode, (Decode::Exact, Chooser::Option));
        let plan = plan_of(&bench_exact, pass_of(&bench_exact, None), false, false);
        assert!(plan.iter().all(|entry| entry.encoding != INT8));
        let bench = listed_on(&[], false);
        assert_eq!(
            (bench.prompt.0, bench.decode.0),
            (Prompt::Int8Token, Decode::Int8Token)
        );
    }

    /// **`--prompt-precision bf16` is a required `BF16` prompt activation** (ADR-0050 amendment of 2026-12-13: the Metal
    /// Stream program's bf16 activation road, the operator's word until it holds oMLX's bar): the plan requires the `BF16`
    /// code for the prompt activation, the effective line names `bf16`, a backend whose `fp8` is the cache alone (NVIDIA)
    /// refuses it by name, and nobody who does not write it is asked for it.
    ///
    /// **Mutation caught:** `bf16` sent preferred (a backend would fall back silently) or folded into the native entry.
    #[test]
    fn bf16_is_a_required_bf16_prompt_activation() {
        let bf16 = resolve(
            &options(&[("--prompt-precision", "bf16")]).unwrap(),
            &[Q4],
            true,
            false,
        )
        .expect("bf16");
        assert_eq!(bf16.prompt, (Prompt::Bf16, Chooser::Option));
        assert_eq!(bf16.prompt.0.as_str(), "bf16");
        let plan = plan_of(&bf16, pass_of(&bf16, None), false, false);
        tenta_serving::plugin::admit_precision_plan(
            &plan,
            tenta_serving::plugin::GroupFunction::SetPrecisionPlan,
        )
        .expect("an admitted plan");
        let prompt = *plan
            .iter()
            .find(|entry| entry.role == role::PROMPT_ACTIVATION)
            .expect("role");
        assert_eq!(
            (prompt.encoding, prompt.requirement),
            (tenta_serving::plugin::PLAN_BF16, Role::REQUIRED)
        );
        let effective = [Role::answer(
            &prompt,
            tenta_serving::plugin::PLAN_BF16,
            [0; 4],
            Role::REASON_HONOURED,
        )];
        assert_eq!(effective_of(&effective).prompt.0, "bf16");
        // NVIDIA also admits --prompt-precision bf16 (Gemma 4 NVFP4's BF16 intermediate road; other models refuse it
        // in the backend), while --prompt-precision w8a8 and fp8 stay refused on cache_alone.
        let nv = resolve(
            &options(&[("--prompt-precision", "bf16")]).unwrap(),
            &[Q4],
            true,
            true,
        )
        .expect("nvidia admits bf16 prompt");
        assert_eq!(nv.prompt, (Prompt::Bf16, Chooser::Option));
        let plain = resolve(&Options::default(), &[Q4], true, false).expect("auto");
        let plan = plan_of(&plain, pass_of(&plain, None), false, false);
        assert!(
            plan.iter()
                .all(|entry| entry.encoding != tenta_serving::plugin::PLAN_BF16)
        );
    }

    /// **`--prompt-precision fp16` is FP16 activations of one term an operand, required** (ADR-0050 amendment of 2026-12-22):
    /// a backend whose FP8 is the cache alone takes it, the precision line names it, and nothing asks it unwritten.
    #[test]
    fn fp16_is_a_required_prompt_activation_of_one_term() {
        for cache_alone in [false, true] {
            let words = options(&[("--prompt-precision", "fp16")]).unwrap();
            let fp16 = resolve(&words, &[Q4], true, cache_alone).expect("fp16");
            assert_eq!(fp16.prompt, (Prompt::Fp16, Chooser::Option));
            let plan = plan_of(&fp16, pass_of(&fp16, None), false, false);
            let function = tenta_serving::plugin::GroupFunction::SetPrecisionPlan;
            tenta_serving::plugin::admit_precision_plan(&plan, function).expect("admitted");
            let asked = |plan: &[Role]| {
                let mut entries = plan.iter();
                *entries
                    .find(|it| it.role == role::PROMPT_ACTIVATION)
                    .expect("role")
            };
            let entry = asked(&plan);
            assert_eq!((entry.encoding, entry.requirement), (FP16, Role::REQUIRED));
            assert_eq!(entry.parameters, [1, 0, 0, 0]);
            let answer = Role::answer(&entry, FP16, entry.parameters, Role::REASON_HONOURED);
            assert_eq!(effective_of(&[answer]).prompt.0, "fp16");
            let plain = resolve(&Options::default(), &[Q4], true, cache_alone).expect("auto");
            let plan = plan_of(&plain, pass_of(&plain, None), false, false);
            assert_ne!(asked(&plan).encoding, FP16);
        }
    }

    /// **Nano's row is a preferred entry that every written word replaces** (`backend::NANO_PROMPT_ROWS`, ADR-0050
    /// amendment of 2026-12-23): a load of the model alone takes its backend's row, a load of another model or a backend
    /// without a row takes none, and `--prompt-precision exact` and `--precision exact` keep the exact products.
    #[test]
    fn nanos_matrix_unit_prompt_is_preferred_and_an_option_replaces_it() {
        use crate::backend::{NANO_PROMPT_ROWS, NANO_RELEASE_PROMPT_ROWS, nano_prompt};
        let nano = tenta_serving::ModelClass {
            family: tenta_serving::ModelFamily::NemoChonkNano,
            ..DENSE
        };
        for rows in [NANO_PROMPT_ROWS, NANO_RELEASE_PROMPT_ROWS] {
            for (name, prompt) in rows {
                assert_eq!(nano_prompt(rows, name, &[nano]), Some(*prompt));
                assert_eq!(nano_prompt(rows, name, &[nano, Q4]), None);
                assert_eq!(nano_prompt(rows, name, &[]), None);
                for (words, replaced) in [
                    (&[][..], true),
                    (&[("--kv-cache", "fp8")][..], true),
                    (&[("--prompt-precision", "exact")][..], false),
                    (&[("--precision", "exact")][..], false),
                ] {
                    let mut resolved =
                        resolve(&options(words).unwrap(), &[nano], true, true).unwrap();
                    assert_eq!(a_listed_default_may_replace(resolved.prompt), replaced);
                    if replaced {
                        resolved.prompt = (*prompt, Chooser::Model);
                    }
                    let plan = plan_of(&resolved, pass_of(&resolved, None), false, false);
                    let asked = plan.iter().find(|it| it.role == role::PROMPT_ACTIVATION);
                    let asked = asked.expect("role");
                    assert_eq!(asked.encoding != Role::NATIVE, replaced, "{words:?}");
                    if replaced {
                        assert_eq!(asked.requirement, Role::PREFERRED);
                        if *prompt == Prompt::Fp16 {
                            assert_eq!(asked.encoding, FP16);
                            assert_eq!(asked.parameters, [1, 0, 0, 0]);
                        }
                    }
                }
            }
            assert_eq!(nano_prompt(rows, "cpu", &[nano]), None);
        }
        let release = |name| nano_prompt(NANO_RELEASE_PROMPT_ROWS, name, &[nano]);
        assert_eq!(release("apple-gpu"), Some(Prompt::Fp16));
        assert_eq!(release("nvidia"), None);
        assert_eq!(release("amd"), None);
    }

    /// **Nano's 16-bit decode is a table's preferred entry or an option's required one** (`backend::NANO_DECODE_ROWS`,
    /// ADR-0050 amendment of 2026-12-23 on Nano's 16-bit decode): a backend with a row decodes a load of the model alone
    /// over `INT16`, and `--decode-precision exact`, `--precision exact` and `--decode-activation-precision exact` keep the
    /// exact products. `--decode-activation-precision int16` requires the codes on any backend: one without them answers a
    /// preferred entry exact and refuses a required one by name.
    ///
    /// **Mutation caught:** the row asked required, written over an option or for another model; the option asked
    /// preferred; an `int16` answer read as `exact` in the effective line or as one the mixed-round proof covers.
    #[test]
    fn nanos_coded_decode_is_a_rows_default_or_the_operators_word() {
        use crate::backend::{NANO_DECODE_ROWS, nano_decode};
        let nano = tenta_serving::ModelClass {
            family: tenta_serving::ModelFamily::NemoChonkNano,
            ..DENSE
        };
        let rows = ["amd"];
        assert_eq!(nano_decode(&rows, "amd", &[nano]), Some(Decode::Int16));
        assert_eq!(nano_decode(&rows, "cpu", &[nano]), None);
        assert_eq!(nano_decode(&rows, "amd", &[nano, Q4]), None);
        assert_eq!(nano_decode(&rows, "amd", &[]), None);
        // the rows that landed, and a backend without the kernels
        for (backend, landed) in [
            ("amd", true),
            ("apple-gpu", true),
            ("nvidia", true),
            ("cpu", false),
        ] {
            let own = nano_decode(NANO_DECODE_ROWS, backend, &[nano]);
            assert_eq!(own, landed.then_some(Decode::Int16), "{backend}");
        }
        let planned = |words: &[(&str, &str)]| {
            let mut resolved = resolve(&options(words).unwrap(), &[nano], true, true).unwrap();
            if a_listed_decode_may_replace(&resolved)
                && let Some(decode) = nano_decode(&rows, "amd", &[nano])
            {
                resolved.decode = (decode, Chooser::Model);
            }
            let plan = plan_of(&resolved, pass_of(&resolved, None), false, false);
            tenta_serving::plugin::admit_precision_plan(
                &plan,
                tenta_serving::plugin::GroupFunction::SetPrecisionPlan,
            )
            .expect("an admitted plan");
            let word = decode_activation_word(&resolved, &plan);
            let head = plan.iter().find(|it| it.role == role::VOCABULARY_HEAD);
            assert_eq!(head.expect("role").encoding, Role::NATIVE);
            let asked = plan.iter().find(|it| it.role == role::DECODE_ACTIVATION);
            (
                asked.map(|it| (it.requirement, it.encoding, it.parameters)),
                word,
            )
        };
        let cache = ("--kv-cache", "fp8");
        let preferred = Some((Role::PREFERRED, INT16, [0; 4]));
        assert_eq!(planned(&[cache]), (preferred, "int16/model"));
        let prompt = ("--prompt-precision", "exact");
        assert_eq!(planned(&[cache, prompt]), (preferred, "int16/model"));
        for exact in [("--decode-precision", "exact"), ("--precision", "exact")] {
            assert_eq!(planned(&[cache, exact]), (None, "native"), "{exact:?}");
        }
        let option = "--decode-activation-precision";
        assert_eq!(
            planned(&[cache, (option, "exact")]),
            (Some((Role::REQUIRED, Role::NATIVE, [0; 4])), "exact/option")
        );
        assert_eq!(
            planned(&[cache, (option, "int16")]),
            (Some((Role::REQUIRED, INT16, [0; 4])), "int16/option")
        );
        // lossy by itself, without the cache that Nano has to name
        let written = resolve(&options(&[(option, "int16")]).unwrap(), &[Q4], true, false);
        let written = written.expect("the option alone");
        assert!(written.is_lossy());
        assert_eq!(written.summary(), "mixed");
        // what a backend answers, and what the run prints of it
        let answers = |requirement: u32, encoding: u32, reason: u32| {
            let asked = Role::request(role::DECODE_ACTIVATION, requirement, INT16, [0; 4]);
            [Role::answer(&asked, encoding, [0; 4], reason)]
        };
        let coded = answers(Role::PREFERRED, INT16, Role::REASON_HONOURED);
        assert_eq!(effective_of(&coded).decode, ("int16", None));
        assert_eq!(effective_of(&coded).decode_activation, "int16");
        assert!(!served_mixed_plan(Some(&coded)).exact_compute);
        let fell = answers(Role::PREFERRED, Role::NATIVE, Role::REASON_NOT_COMPUTED);
        assert_eq!(effective_of(&fell).decode, ("exact", Some("not-computed")));
        assert_eq!(effective_of(&fell).decode_activation, "exact");
        assert!(plan_honoured(&fell).is_ok());
        let refused = answers(Role::REQUIRED, Role::NATIVE, Role::REASON_NOT_COMPUTED);
        let refused = plan_honoured(&refused).expect_err("a required part that did not run");
        assert!(refused.contains("decode-activation"), "{refused}");
    }

    /// **The load-time `Q8_0` copy is asked by default where the backend's table names the release, and not under the
    /// written exact decode** (plan role 26, ADR-0050 amendment of 2026-12-12): `Q8_0` blocks of `BF16` with the row's scope,
    /// `PREFERRED`; no entry for a scope of zero, `--decode-precision exact` or `--precision exact`; the precision line's
    /// word follows the plan.
    ///
    /// **Mutation.** Ask the copy under the written exact decode, or write the scope into `parameters[0]`: this fails.
    #[test]
    fn the_weight_copy_is_asked_unless_the_exact_decode_was_written() {
        let plain = resolve(&Options::default(), &[DENSE], true, false).expect("auto");
        let entry = weight_copy_entry(&plain, Some(role::WEIGHT_COPY_HEAD)).expect("asked");
        assert_eq!(
            (
                entry.role,
                entry.requirement,
                entry.encoding,
                entry.parameters
            ),
            (
                role::WEIGHT_COPY,
                Role::PREFERRED,
                tenta_serving::plugin::PLAN_Q8_BLOCKS,
                [
                    u64::from(tenta_serving::plugin::PLAN_BF16),
                    role::WEIGHT_COPY_HEAD,
                    0,
                    0
                ]
            )
        );
        assert_eq!(weight_copy_word(&[entry]), "q8");
        assert_eq!(weight_copy_word(&[]), "native");
        assert_eq!(weight_copy_entry(&plain, Some(0)), None);
        assert_eq!(weight_copy_entry(&plain, None), None);
        for words in [
            &[("--decode-precision", "exact")][..],
            &[("--precision", "exact")][..],
        ] {
            let exact = resolve(&options(words).unwrap(), &[DENSE], true, false).expect("exact");
            assert_eq!(weight_copy_entry(&exact, Some(3)), None, "{words:?}");
        }
    }

    /// **The written `--decode-precision q8-copy` asks the whole copy, REQUIRED, with the head role native** (the owner's
    /// word of 2026-12-12, ADR-0050 amendment of 2026-12-12): the parser reads the word, NVIDIA's cache-alone resolution
    /// admits it, the plan's head stays native (no MXFP4 head), role 26 is REQUIRED over the layers and the head whatever the
    /// table names (none, or the head alone), the line says `q8-layers` and the effective plan's decode `q8-copy` once it
    /// is honoured; it is lossy (`mixed`). It is refused by name off NVIDIA, on more than one card and for a family other
    /// than Gemma 4, and nothing is refused where it was not written.
    ///
    /// **Mutation.** Ask it PREFERRED, keep the table's scope, read the MXFP4 head for it, let a span or another family
    /// through, turn mixed rounds off under it, or send it to a side load: this fails.
    #[test]
    fn the_written_q8_copy_asks_the_whole_copy_and_is_refused_where_it_is_not_computed() {
        use crate::backend::release_classes::GEMMA4_31B_Q40 as GEMMA4;
        let words = options(&[("--decode-precision", "q8-copy")]).expect("a word");
        let written = resolve(&words, &[GEMMA4], true, true).expect("cache-alone admits it");
        assert_eq!(written.decode, (Decode::Q8Copy, Chooser::Option));
        assert_eq!(written.summary(), "mixed");
        let whole = role::WEIGHT_COPY_LAYER_MATRICES | role::WEIGHT_COPY_HEAD;
        for table in [None, Some(role::WEIGHT_COPY_HEAD)] {
            let entry = weight_copy_entry(&written, table).expect("asked");
            assert_eq!(
                (entry.requirement, entry.parameters[1]),
                (Role::REQUIRED, whole),
                "{table:?}"
            );
            assert_eq!(weight_copy_word(&[entry]), "q8-layers");
        }
        let plan = plan_of(&written, pass_of(&written, None), false, false);
        let head = plan
            .iter()
            .find(|entry| entry.role == role::VOCABULARY_HEAD)
            .expect("a head");
        assert_eq!(head.encoding, Role::NATIVE);
        let mut honoured = weight_copy_entry(&written, None).expect("asked");
        honoured.reason = Role::REASON_HONOURED;
        assert_eq!(effective_of(&[honoured]).decode.0, "q8-copy");
        let head_alone = Role {
            parameters: [
                u64::from(tenta_serving::plugin::PLAN_BF16),
                role::WEIGHT_COPY_HEAD,
                0,
                0,
            ],
            ..honoured
        };
        assert_eq!(effective_of(&[head_alone]).decode.0, "exact");
        assert_eq!(q8_copy_refusal(&written, true, true, &[GEMMA4]), Ok(()));
        for (nvidia, one_card, models, names) in [
            (false, true, &[GEMMA4][..], "this backend and target"),
            (true, false, &[GEMMA4][..], "spanned over cards"),
            (true, true, &[DENSE][..], "Gemma 4"),
            (true, true, &[][..], "Gemma 4"),
        ] {
            let refused = q8_copy_refusal(&written, nvidia, one_card, models).expect_err("refused");
            assert!(
                refused.contains("q8-copy") && refused.contains(names),
                "{refused}"
            );
        }
        let plain = resolve(&Options::default(), &[DENSE], true, true).expect("auto");
        assert_eq!(q8_copy_refusal(&plain, false, false, &[DENSE]), Ok(()));
        assert!(options(&[("--decode-precision", "q8")]).is_err());
        // a copied row is its own bits beside a prompt: the mixed-round proof admits the word
        assert!(served_mixed_plan(Some(&[honoured])).exact_compute);
        // a side load (a tower) asks no copy, the default's nor the word's
        let asked = [honoured];
        let side = side_load_plan(
            &asked,
            tenta_serving::vision_artifact::VISION_PROFILE,
            false,
        );
        assert!(side.iter().all(|entry| entry.role != role::WEIGHT_COPY));
    }
}
