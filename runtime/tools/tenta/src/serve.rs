// =============================================================================
// File: serve.rs
// Description: The composition root: what this binary installs behind every port of the serving
//              core so that `tenta run` carries model traffic through `ServingEntry::serve`.
// Example: let served = serve_once(&model, &tokens, predict, Selection::Greedy)?;
// =============================================================================

//! **This is where the binary stops being a client of a device and becomes a client of the serving
//! core.**
//!
//! Until this module existed, `tenta run` called `DenseEngine::prefill` and `DenseEngine::decode` directly:
//! admission happened in `tenta-serving`, and everything after it — the security context, the
//! quota, the transaction, step 19, the outbox — did not happen at all. `ADR-0004` point 1 says the
//! measured path is one public entry of `tenta-serving` realising `ARCH-REQUEST-FLOW`, and a binary
//! that answered a prompt without entering it was the second path the rule exists to forbid.
//!
//! What is here is a composition root and nothing else. It defines no flow, no scheduler, no
//! sampler order and no commit: every one of those is the core's, and this file's whole job is to
//! say which concrete thing stands behind each of the core's ports.
//!
//! ## What is device code and what is not
//!
//! **Nothing in this file is, since ADR-0034 Stage 3 S8.** `DeviceExecutor` stood here and knew a
//! device existed; it is deleted, and the executor this binary installs behind
//! `tenta_serving::ModelStepExecutor` is the serving core's own `AdapterModelStepExecutor`, which
//! reaches the card through the plugin ABI. What this file hands it is a model
//! `plugin_session.rs` sealed, an observer that turns the executor's events into the lines
//! `.campaign` parses, and an attestation provider.
//!
//! `ADR-0005` §4a's terminal condition is not a statement about the dependency graph. Chapter 6.1
//! allows a backend composed statically through features, so `tenta-backend-amd` may stay in the
//! binary's closure. What the condition forbids is a *call*: no file of the entry binary outside
//! the declared adapter may name a `tenta_backend_*` item, because chapter 37's first invariant
//! rules out model architecture calling a device API directly. This file is now on the right side
//! of it — the only `tenta_backend_*` in it is in comments, including this paragraph.
//!
//! ## The row, not the index
//!
//! The executor answers the **whole vocabulary's logits** and there is no index-returning road at
//! all: an on-device selection would be the device choosing a token this binary's ordered
//! transforms are supposed to choose, and what crosses the ABI is a row. The structural gate
//! `TF-P02-029` built — `DeviceArgmaxAdmission::for_pipeline` answering `None` for a pipeline that
//! transforms — was that rule written against the deleted engines; the rule now holds because the
//! road it refused no longer exists.

use crate::standstill::{Standstill, Watched};
use std::cell::RefCell;
use std::io;
use std::net::SocketAddr;
use std::rc::Rc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tenta_serving::ContentHash;
use tenta_serving::GrammarDialect;
use tenta_serving::ModelVersions;
use tenta_serving::execute::ExecutorEvent;
// **Only this file's own tests still name these.** They were production vocabulary while
// `DeviceExecutor` implemented `ModelStepExecutor` here; the implementation the binary ships is
// `tenta-serving`'s own adapter since ADR-0034 Stage 3 S8, and what is left of them here is the
// scripted executor the port tests drive and the card identity they attest with.
pub use tenta_serving::PrefixSharing;
use tenta_serving::model::{AdmittedModel, PromptFraming};
use tenta_serving::wire::WireDialect;
use tenta_serving::{
    Accepted, Arrived, AttemptRecoveryCapabilities, AttemptRecoveryDomainId, AttemptRecoveryLevel,
    AttemptRecoveryOperationCapability, AuditSink, BackendDeclarations, BackendIncarnationId,
    BackendOperationKind, BatchMutationCapabilities, BatchMutationSafePoint, CapabilityVerifier,
    ChatTemplateRenderer, CollectingTransport, CompactionMode, ConcurrentServing, ConfigKey,
    ConfigProvenance, CredentialVerifier, EmbeddingResultCache, EncoderModel, EnvironmentLabel,
    ExecutionConcurrencyCapabilities, ExecutionIsolationCapabilities, ExecutorFlowRuntime,
    GenerationParameters, HardSecurityLimits, HardwareLevel, Hierarchy, HostEnvironment,
    HttpLimits, HttpServer, InstalledPorts, KvStats, LevelDraft, ModelCatalog,
    ModelDeclaredTemplate, ModelLevel, ModelStats, ModelsAsk, OrderedSampling, OutputTransformStep,
    PinnedVersions, PresentedCredential, PromptEncoder, PromptText, PromptTurn, ProvisionedClock,
    ReasoningSpan, Recorded, RequestId, RequestPhase, RequestStats, ResolvedModel, ResponseFormat,
    RowPeak, Scope, ScopeSet, SeatStats, SecureTimestamp, SecurityContextId, SelectionInput,
    ServingAnswer, ServingConfiguration, ServingEntry, ServingOutcome, ServingRefusal,
    ServingRequest, ServingResult, SharedVocabulary, StateLevel, StateMoveSemantics, StatsAsk,
    StatsReport, StepCommitRefusal, StepLogits, SubjectId, TenantGovernor, TenantId, TenantQuota,
    TokenSelection, Turn, UnavailableReason, VerifiedIdentity, scan_row,
};
#[cfg(test)]
use tenta_serving::{ModelStepExecutor, PhysicalDeviceId, RequestSlotId};

use std::sync::Arc;
use tenta_serving::gathered_prompt::{
    PromptMaker, PromptMakers, SharedEncoder, SharedTemplate, SharedVerifier,
};
use tenta_serving::pictures::PictureReader;

/// The tenant this binary's local operator is.
const LOCAL_TENANT: u64 = 1;
/// The security context this binary's local operator is admitted under.
const LOCAL_CONTEXT: u64 = 1;
/// The name the local catalogue serves the admitted file under.
pub const LOCAL_MODEL: &str = "admitted-model";
/// **The answer length a slot is sized for when the operator writes no `--max-output-tokens`**
/// (TF-P02-026): the compiled output ceiling the slot count was derived under before the
/// half-window default, so a server's derived count is what it was.
pub(super) const SLOT_REFERENCE_OUTPUT_TOKENS: u64 = 4096;

/// A validated output limit for one serving composition.
///
/// **Unless the operator names one, the ceiling is half the served window** (owner decision
/// 2026-10-20): a request that names no `max_tokens` generates until the model stops or it has
/// produced half a window, and the other half stays for the prompt. `--max-output-tokens <n>` is
/// the user-settable safety cap; it may not exceed that half (checked by [`Self::resolve`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct MaxOutputTokens {
    declared: Option<u64>,
    /// A one-shot command's own pass ([`Self::for_one_shot`]): the tokens it asks, the ceiling where the operator
    /// wrote none, never half its window (the window is cut for the pass).
    pass: Option<u64>,
}

/// **The tokens a one-shot pass of `--predict` asks**: the token the prompt itself decides and `predict` more (`tenta run
/// --predict 4` has printed one token from the prompt and four from the continuation since P01). The one source of the
/// request's `max_tokens`, of the composition's ceiling ([`MaxOutputTokens::for_one_shot`]) and of the one-shot reach.
pub(super) const fn one_shot_output_tokens(predict: usize) -> usize {
    predict.saturating_add(1)
}

impl MaxOutputTokens {
    /// Validates the operator's output cap: at least one token. The upper bound is the window the
    /// composition serves, which is only known at assembly, so [`Self::resolve`] checks it.
    pub(super) fn new(value: u64) -> io::Result<Self> {
        if value >= 1 {
            return Ok(Self {
                declared: Some(value),
                pass: None,
            });
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--max-output-tokens must be at least 1 (and at most half the served context window)",
        ))
    }

    /// The ceiling over a served window of `window` tokens: the operator's cap, or half the
    /// window (at least one token).
    pub(super) fn resolve(self, window: u64) -> io::Result<u64> {
        // a one-shot pass's window is its own reach: its ceiling is what it asks, or the operator's cap
        if let Some(pass) = self.pass {
            return Ok(self.declared.unwrap_or(pass));
        }
        let half = (window / 2).max(1);
        match self.declared {
            None => Ok(half),
            Some(value) if value <= half => Ok(value),
            Some(value) => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "--max-output-tokens {value} is larger than half the served context window \
                     ({window} tokens); it must be between 1 and {half}"
                ),
            )),
        }
    }

    /// **The answer a reference request is sized for when a server derives its slot count**
    /// (TF-P02-026): the operator's cap, or [`SLOT_REFERENCE_OUTPUT_TOKENS`] when none was written.
    /// Not the half-window ceiling: a request that names no `max_tokens` is promised what it needs
    /// now and topped up as it grows (ADR-0039 amendment of 2026-10-20), so sizing every slot for
    /// half a window would derive a handful of slots on a long-window model for answers that are
    /// almost never that long, and the pool is shared whatever the count.
    pub(super) fn reference_output(self) -> u64 {
        self.declared.unwrap_or(SLOT_REFERENCE_OUTPUT_TOKENS)
    }

    /// **The ceiling of a one-shot command's pass of `predict`**: the tokens it asks
    /// ([`one_shot_output_tokens`]), where the operator wrote no cap.
    #[must_use]
    pub(super) fn for_one_shot(self, predict: usize) -> Self {
        Self {
            pass: Some(u64::try_from(one_shot_output_tokens(predict)).unwrap_or(u64::MAX)),
            ..self
        }
    }

    /// The cap as written for a log line: the number, or `half-window`.
    #[must_use]
    pub(super) fn written(self) -> String {
        self.declared
            .or(self.pass)
            .map_or_else(|| "half-window".to_owned(), |value| value.to_string())
    }

    /// Whether the operator supplied the limit explicitly, or a one-shot pass asks it.
    #[must_use]
    pub(super) const fn provenance(self) -> &'static str {
        if self.declared.is_some() {
            "operator"
        } else if self.pass.is_some() {
            "one_shot_pass"
        } else {
            "compiled_default"
        }
    }
}

/// How long, in seconds from admission, a local request's operations stay authorised.
const AUTHORIZATION_HORIZON_SECONDS: u64 = 3_600;
/// How many requests the local tenant's quota admits inside one window, and how long that window
/// is.
///
/// Named rather than written at the call site, because a test has to be able to ask what the
/// number is: `no_rate_window_refuses_a_request_this_deployment_admits` drives one request past it.
/// It is the old wall, not the enforced figure — that is [`DEPLOYED_REQUESTS_PER_WINDOW`] — so only
/// the test names it.
#[cfg(test)]
pub const REQUESTS_PER_WINDOW: u32 = 16;
/// The window those requests are counted inside, in seconds.
pub const RATE_WINDOW_SECONDS: u64 = 60;
/// **What this binary hands the tenant governor**: no rate window, by the owner's decision
/// (`decisions/ADR-0011`). The startup line prints this, not [`REQUESTS_PER_WINDOW`], so it says
/// what is enforced (TF-P02-079 Nemotron review, the pre-existing L-8).
pub const DEPLOYED_REQUESTS_PER_WINDOW: u32 = u32::MAX;
/// How long the process-local credential is a credential for.
const CREDENTIAL_LIFETIME_SECONDS: u64 = 86_400;
/// The `--diagnostics` instrument that declares the suppression probe.
pub const SUPPRESSION_PROBE: &str = "suppress-row-argmax";

// ---------------------------------------------------------------------------
// Step 19: the ordered output transforms
// ---------------------------------------------------------------------------

/// Which ordered output transform program a run installs.
///
/// Two, and the second one is a **declared probe**. `.campaign/CRITIC-PROTOCOL.md`: "a probe that
/// deliberately corrupts an answer requires an explicit declaration; a run that reports a result
/// sets none." [`Self::SuppressingTheRowArgmax`] is only reachable by naming
/// [`SUPPRESSION_PROBE`] in `--diagnostics`, and every line the run prints carries the declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    /// Chapter 21's ordered pipeline with no narrowing stage installed, ending in the largest
    /// remaining logit. The answer of a request whose temperature is one and whose nucleus is the
    /// whole distribution — which is what this binary's `run` asks for, and why the three frozen
    /// answers are expected to be unmoved by going through the entry.
    Greedy,
    /// **A declared probe.** A masking stage that suppresses the row's own largest logit, so the
    /// committed token is the runner-up and cannot be the token a device's argmax would have named.
    ///
    /// It exists to answer one question with a run rather than an argument: is the token this
    /// binary commits selected from the row, or is it the device's index wearing a row's clothes?
    /// Over the one-hot `StepLogits` this card refused to fabricate, this probe would answer
    /// `SuppressedTokenSelected` instead of a token.
    SuppressingTheRowArgmax,
}

impl Selection {
    /// The program this binary installs: the probe where `--diagnostics` declared it.
    pub fn declared() -> io::Result<Self> {
        Ok(Self::from_declaration(crate::diagnostics::host_on(
            SUPPRESSION_PROBE,
        )))
    }

    /// The same decision over a declaration already read, which is what the tests exercise.
    #[must_use]
    pub const fn from_declaration(declared: bool) -> Self {
        if declared {
            Self::SuppressingTheRowArgmax
        } else {
            Self::Greedy
        }
    }

    /// The word this program is reported under, so the raw output carries the declaration.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Greedy => "greedy",
            Self::SuppressingTheRowArgmax => "probe-suppress-row-argmax",
        }
    }

    /// Whether this program deliberately answers something other than the row's largest logit.
    #[must_use]
    pub const fn is_probe(self) -> bool {
        match self {
            Self::Greedy => false,
            Self::SuppressingTheRowArgmax => true,
        }
    }
}

/// What a request asks chapter 21's transforms for, over and above the configuration's defaults.
///
/// Four `Option`s rather than four numbers, because "not overridden" and "overridden
/// to the value the default happens to hold" are different requests and only one of them is what
/// `tenta run` makes. A field left unset does not reach `ServingRequest::overriding` at all, so the
/// model file's own `general.sampling.*` answer it. **Where the file declares none, a one-shot command
/// (`run`, `bench`, `gate`) that names none either sends temperature zero** ([`Self::temperature_of`]),
/// so its answer is the argmax and the three frozen answers of `ADR-0002` cannot move, whatever a
/// server answers a request that names nothing.
/// `Clone` and not `Copy` since the response format joined it: a schema, a pattern or a grammar is
/// a document, and a document is not a value that copies for free.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RequestedSampling {
    /// The temperature, in the thousandths the configuration hierarchy carries.
    pub temperature_milli: Option<u64>,
    /// The nucleus mass, in the same thousandths.
    pub top_p_milli: Option<u64>,
    /// The seed the request's generator is rooted at. `None` names none: a request that draws takes one of its own, as
    /// the server's does, and `tenta run` prints it. A greedy request draws nothing.
    pub seed: Option<u64>,
    /// The shape the operator required of the answer.
    ///
    /// Here rather than in a fourth parameter of every caller, because it is a step-19 declaration
    /// like the other three: it is read once on the command line and it decides what the core
    /// installs. [`ResponseFormat::Text`] is the value of a run that named none, and it is what
    /// every path that never mentions it carries.
    pub response_format: ResponseFormat,
}

impl RequestedSampling {
    /// **What a measurement asks**: nothing over the model file's own sampling, and one named seed, so that `bench`,
    /// `gate-serving` and a corpus over a file that declares a temperature draw the same tokens in every run.
    #[must_use]
    pub fn measured() -> Self {
        Self {
            seed: Some(1),
            ..Self::none()
        }
    }

    /// A request that overrides nothing: the configuration's own values, no seed named, no shape.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            temperature_milli: None,
            top_p_milli: None,
            seed: None,
            response_format: ResponseFormat::Text,
        }
    }

    /// **The temperature a one-shot command sends**, in thousandths: the one the operator wrote, and zero (greedy)
    /// where neither the command line nor the model's file names a temperature or narrows the distribution. `None`
    /// leaves it to the file, or to the draw a nucleus or a bound asks for
    /// (`tenta_serving::sampling::unnamed_temperature_milli`).
    fn temperature_of(&self, file: &tenta_serving::DeclaredSampling) -> Option<u64> {
        let file = FileSampling::of(file);
        let narrows = self
            .top_p_milli
            .or(file.top_p_milli)
            .is_some_and(|mass| mass != 1_000)
            || file.top_k.is_some();
        self.temperature_milli
            .or((file.temperature_milli.is_none() && !narrows).then_some(0))
    }

    /// **What an operator asked for on the command line, validated fail-closed.**
    ///
    /// **`--temperature 0` is the greedy pick** (the coordinator's ruling of 2026-12-20): with no flag the run takes
    /// the model file's own `general.sampling.*` defaults (Muse Glimmer and Gemma 4 declare a temperature of 1), so
    /// zero is how an operator asks a sampled-default model for greedy, as HTTP's `temperature: 0` does. The value is
    /// admitted by HTTP's own function, `tenta_serving::wire::temperature_milli` (from 0 to 2, finite).
    ///
    /// Until 2026-08-26 nothing could reach this type from outside: every shipped command passed
    /// [`Self::none`], so `tenta run` and `tenta gate-serving` were answered greedily whatever the
    /// engine could do, and `evidence/TF-P02-034/sampling-on-the-card.md` §7 recorded the
    /// consequence — *"no production path can ask for a temperature at all"*, which made a
    /// before-and-after on the sampler two measurements of the argmax. This is the road in.
    ///
    /// **Nothing here clamps.** A temperature that is not a temperature, a mass outside the
    /// interval a nucleus lives in, or a seed on a run that draws nothing is a refusal naming the
    /// flag and what is wrong with it. Silently moving a value into range would answer a question
    /// nobody put, which is the defect `OrderedTransforms::for_request` already refuses one floor
    /// down and this level has no business softening.
    ///
    /// **Nothing here rounds, either.** Both values are carried through the configuration
    /// hierarchy in thousandths, so the text is read as thousandths rather than through an `f64`
    /// that cannot hold `0.7`: `--temperature 0.7` is exactly `700`, and `--temperature 0.7005` is
    /// refused rather than becoming one of the two neighbours it sits between.
    pub fn declared(
        temperature: Option<&str>,
        top_p: Option<&str>,
        seed: Option<&str>,
        response_format: Option<&str>,
    ) -> io::Result<Self> {
        let temperature_milli = match temperature {
            None => None,
            // read exactly as written, then admitted by the one definition HTTP's `temperature` is read by
            // (`tenta_serving::wire::temperature_milli`): `--temperature 0` is the greedy pick, as `temperature: 0`
            // is, whatever sampling the model file declares
            Some(word) => {
                let milli = thousandths(word, "--temperature")?;
                Some(
                    tenta_serving::wire::temperature_milli(milli as f64 / 1000.0).map_err(
                        |refusal| refused(&format!("--temperature {word} is refused: {refusal}")),
                    )?,
                )
            }
        };
        let top_p_milli = match top_p {
            None => None,
            Some(word) => {
                let milli = thousandths(word, "--top-p")?;
                if milli == 0 || milli > 1_000 {
                    return Err(refused(&format!(
                        "--top-p {word} is not a nucleus mass: it has to be greater than 0 and at \
                         most 1. A mass of 1 narrows nothing and is the identity; a mass of 0 \
                         would admit no candidate at all"
                    )));
                }
                Some(milli)
            }
        };
        let seed = match seed {
            None => None,
            Some(word) => {
                if temperature_milli.is_none() && top_p_milli.is_none() {
                    return Err(refused(
                        "--seed on its own is refused: with neither --temperature nor --top-p the \
                         run takes the model file's own sampling, and where the file declares none it \
                         is greedy, draws nothing and reads no seed. Ask for a temperature or a \
                         nucleus mass, or drop the seed",
                    ));
                }
                Some(word.trim().parse::<u64>().map_err(|_| {
                    refused(&format!(
                        "--seed {word} is not a seed: it is an unsigned 64-bit number, and this \
                         one does not parse as one"
                    ))
                })?)
            }
        };
        Ok(Self {
            temperature_milli,
            top_p_milli,
            seed,
            response_format: declared_response_format(response_format)?,
        })
    }
}

/// **The shape an operator required of the answer, read from one word or one word and a file.**
///
/// `json` is the whole declaration; the other four name where the document is, because a schema, a
/// pattern and a grammar are documents and a command line is not where a document belongs. The
/// file is read here so a path that does not exist is a refusal before a model is opened rather
/// than after four minutes of residency.
///
/// Nothing here parses the document. What it says is refused where it is compiled, against the
/// model's own vocabulary and under the grammar limits, because that is the only place those
/// questions have an answer.
fn declared_response_format(declared: Option<&str>) -> io::Result<ResponseFormat> {
    let Some(word) = declared else {
        return Ok(ResponseFormat::Text);
    };
    let read = |path: &str, what: &str| -> io::Result<String> {
        std::fs::read_to_string(path).map_err(|error| {
            refused(&format!(
                "--response-format names {what} at {path}, and this build could not read it: {error}"
            ))
        })
    };
    let (name, rest) = word.split_once(':').unwrap_or((word, ""));
    match name {
        "text" => Ok(ResponseFormat::Text),
        "json" => Ok(ResponseFormat::JsonObject),
        "json-schema" => Ok(ResponseFormat::JsonSchema {
            document: read(rest, "a JSON Schema document")?,
        }),
        "regex" => Ok(ResponseFormat::Regex {
            pattern: rest.to_owned(),
        }),
        "grammar-bnf" => Ok(ResponseFormat::Grammar {
            source: read(rest, "a BNF grammar")?,
            syntax: GrammarDialect::Bnf,
        }),
        "grammar-ebnf" => Ok(ResponseFormat::Grammar {
            source: read(rest, "an EBNF grammar")?,
            syntax: GrammarDialect::Ebnf,
        }),
        other => Err(refused(&format!(
            "--response-format {other} is not a shape this build knows. It is one of: text, json, \
             json-schema:<path>, regex:<pattern>, grammar-bnf:<path>, grammar-ebnf:<path>"
        ))),
    }
}

/// One refusal of a declared value, as this binary's error.
fn refused(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.to_owned())
}

/// A decimal written in the thousandths the configuration hierarchy carries, read exactly.
///
/// **Not `parse::<f64>()` and then a multiplication.** `0.7_f64 * 1000.0` is not `700.0`, so a
/// value an operator wrote plainly would arrive as one of the numbers either side of what they
/// meant, and the difference would be invisible in every place the number is printed. The digits
/// are read as digits: at most three after the point, and no sign, no exponent and no other
/// spelling of a number, because each of those is a value somebody meant something by that this
/// scale cannot carry.
fn thousandths(word: &str, flag: &str) -> io::Result<u64> {
    let text = word.trim();
    let refuse = |why: &str| {
        Err(refused(&format!(
            "{flag} {word} is not a value this build can carry: {why}. It is written as a plain \
             decimal with at most three digits after the point, which is the thousandths the \
             configuration hierarchy carries it in"
        )))
    };
    if text.is_empty() {
        return refuse("it is empty");
    }
    if text.starts_with('-') {
        return refuse("it is negative, and neither a temperature nor a nucleus mass can be");
    }
    if text.starts_with('+') {
        return refuse("it carries a sign");
    }
    let (whole, fraction) = match text.split_once('.') {
        None => (text, ""),
        Some((whole, fraction)) => (whole, fraction),
    };
    if whole.is_empty() && fraction.is_empty() {
        return refuse("it has no digits");
    }
    if !whole.chars().all(|digit| digit.is_ascii_digit())
        || !fraction.chars().all(|digit| digit.is_ascii_digit())
    {
        return refuse("it is not a plain decimal");
    }
    if fraction.len() > 3 {
        return refuse("it has more than three digits after the point");
    }
    let units: u64 = if whole.is_empty() {
        0
    } else {
        whole
            .parse()
            .map_err(|_| refused(&format!("{flag} {word} does not fit in this build")))?
    };
    let mut padded = fraction.to_owned();
    while padded.len() < 3 {
        padded.push('0');
    }
    let thousandths: u64 = padded
        .parse()
        .map_err(|_| refused(&format!("{flag} {word} does not fit in this build")))?;
    units
        .checked_mul(1_000)
        .and_then(|scaled| scaled.checked_add(thousandths))
        .ok_or_else(|| refused(&format!("{flag} {word} does not fit in this build")))
}

/// Chapter 21's ordered output transforms, as this binary installs them.
///
/// **This type is a decorator, not a pipeline, and that changed on 2026-08-26.** The pipeline is
/// [`tenta_serving::OrderedSampling`] — in the core, where both composition roots reach it. What
/// stays here is what belongs to *this binary*: the declared suppression probe, and the row peak a
/// run reports. A second pipeline here would be the second answer to one request depending on
/// which door it arrived through, and `runtime/tools/tenta` cannot even hold a real one:
/// `tenta-processors` is reachable from the core, so `E139` refuses a direct edge to it from here.
///
/// **What it used to be, kept because the correction is the point.** Until that date this type
/// *was* the whole of step 19 on the measured path, it installed no temperature stage and no
/// nucleus stage, and [`Self::for_request`] **refused** any request that asked for either. The
/// refusal was honest about the gap and it was still a gap: `crates/serving/src/entry.rs` read
/// `temperature-milli` and `top-p-milli` out of the configuration hierarchy, packed them into
/// `GenerationParameters`, and every request through `ServingEntry::serve` was answered greedily
/// whatever it asked for. The engine now samples; a request asking for a temperature gets one.
///
/// **The default is unmoved and has to be.** `tenta run` of a model whose file declares no sampling
/// sends temperature zero ([`RequestedSampling::temperature_of`]), and the core answers that with
/// the greedy program: the largest logit of the untouched row, ties to the lower token. That is the
/// same arithmetic, in the same order, as the code this decorator replaced — the three frozen
/// answers of `ADR-0002` are not permitted to move and this change does not move them.
#[derive(Debug)]
pub struct OrderedTransforms {
    program: Selection,
    /// The core's step 19 for this request: chapter 21's ordered transforms, built from the
    /// request's own generation parameters.
    sampling: OrderedSampling,
    /// The largest logit of the row **as the executor produced it**, before any stage ran, and the
    /// token that carried it.
    ///
    /// Kept so a probe can report what it moved away from. It is read from the row, never from a
    /// device's own scan: this binary has no access to that index on this path at all.
    last_row_peak: Rc<RefCell<Vec<(u64, u32, f32)>>>,
}

impl OrderedTransforms {
    /// The program for one request: the core's pipeline, with this binary's probe around it.
    ///
    /// A parameter the core cannot honour is refused there — a negative temperature, a nucleus
    /// mass outside `(0, 1]` — and the refusal travels out of here unchanged. There is no clamp
    /// and no descent to greedy on a configuration nobody could build.
    pub fn for_request(
        program: Selection,
        parameters: &GenerationParameters,
        peaks: Rc<RefCell<Vec<(u64, u32, f32)>>>,
        vocabulary: Option<&SharedVocabulary>,
        soft_cap: f32,
    ) -> ServingResult<Self> {
        Ok(Self {
            program,
            sampling: OrderedSampling::for_request(parameters, vocabulary, soft_cap)?,
            last_row_peak: peaks,
        })
    }

    /// Which shape this request's answer is constrained to: `text` when it named none.
    #[must_use]
    pub fn response_format(&self) -> &'static str {
        self.sampling.response_format()
    }

    /// Which program the core installed for this request: `greedy` or `sampled`.
    ///
    /// Read from the value that will actually run, so a run reports what happened rather than what
    /// was configured.
    #[must_use]
    pub const fn program_name(&self) -> &'static str {
        self.sampling.program_name()
    }
}

/// Whether `--diagnostics top5-logits` asks every step's five largest logits to be printed.
fn diag_top5() -> bool {
    crate::diagnostics::host_on("top5-logits")
}

impl OutputTransformStep for OrderedTransforms {
    /// The greedy program with nothing reading the row: no suppression probe and no top-five
    /// diagnostic, so the step's pick is the whole of its selection (ADR-0063).
    fn selects_row_argmax(&self) -> bool {
        matches!(self.program, Selection::Greedy)
            && self.sampling.selects_row_argmax()
            && !diag_top5()
    }

    /// The device draw (ABI 45 group 42) with nothing reading the row: no suppression probe and no
    /// top-five diagnostic, so the step's sampled pick is the whole of its selection.
    fn device_draw(&self) -> Option<tenta_serving::DeviceDraw> {
        if matches!(self.program, Selection::Greedy) && !diag_top5() {
            self.sampling.device_draw()
        } else {
            None
        }
    }

    fn soft_cap(&self) -> f32 {
        self.sampling.soft_cap()
    }

    fn apply(
        &mut self,
        input: SelectionInput<'_>,
        logits: &mut StepLogits,
    ) -> Result<TokenSelection, StepCommitRefusal> {
        // a step answered with the device's sampled pick holds no row to scan or probe
        if logits.sampled().is_some() {
            if self.device_draw().is_none() {
                return Err(StepCommitRefusal::OutputTransformAnswerRefused {
                    reason: "was handed a sampled pick it cannot select from",
                });
            }
            return self.sampling.apply(input, logits);
        }
        if let Some(pick) = logits.pick() {
            if !self.selects_row_argmax() || pick.token == u32::MAX {
                return Err(StepCommitRefusal::OutputTransformAnswerRefused {
                    reason: "was handed a device pick it cannot select from",
                });
            }
            if let Ok(mut record) = self.last_row_peak.try_borrow_mut() {
                record.push((input.position(), pick.token, pick.value));
            }
            return self.sampling.apply(input, logits);
        }
        // **A report, not a selection.** What the executor produced before any stage ran, so a
        // run can print the peak it moved away from and so the probe knows which logit to
        // suppress. The token that is *committed* is chosen by `OrderedSampling` and by nothing
        // here; the scan is the core's one scan, so the two cannot disagree about a tie.
        let scanned =
            scan_row(logits.values()).ok_or(StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "was handed a row with no number in it",
            })?;
        let RowPeak {
            token: peak,
            value: peak_value,
            ..
        } = scanned;
        if let Ok(mut record) = self.last_row_peak.try_borrow_mut() {
            record.push((input.position(), peak, peak_value));
        }
        // Diagnostic only (`--diagnostics top5-logits`): the row's five largest logits, ties to the lower
        // token, as token id, `f32` value and its bit pattern. It reads the row the executor
        // produced and changes nothing.
        if diag_top5() {
            let mut best: Vec<(u32, f32)> = Vec::with_capacity(6);
            for (token, value) in logits.values().iter().copied().enumerate() {
                let token = u32::try_from(token).unwrap_or(u32::MAX);
                if value.is_nan() {
                    continue;
                }
                let place = best
                    .iter()
                    .position(|(_, held)| value > *held)
                    .unwrap_or(best.len());
                if place < 5 {
                    best.insert(place, (token, value));
                    best.truncate(5);
                }
            }
            for (rank, (token, value)) in best.iter().enumerate() {
                eprintln!(
                    "tenta diag top5 position={} rank={} token={token} logit={value:?} bits=0x{:08x}",
                    input.position(),
                    rank + 1,
                    value.to_bits()
                );
            }
        }
        // Masking and suppression, ahead of the core's pipeline and installed only by the declared
        // probe. Negative infinity is how chapter 21 spells a suppressed token, and the flow
        // refuses to commit one — which is exactly why a probe that suppresses the winner proves
        // the committed token came from the row and not from a device index.
        match self.program {
            // The row is untouched, so the scan above is the core's own: an unconstrained greedy
            // program selects from it without scanning the row a second time (TF-P02-116).
            Selection::Greedy => return self.sampling.apply_scanned(input, logits, scanned),
            Selection::SuppressingTheRowArgmax => {
                let mut values = logits.values().to_vec();
                let slot = values.get_mut(peak as usize).ok_or(
                    StepCommitRefusal::OutputTransformAnswerRefused {
                        reason: "named a peak the row does not hold",
                    },
                )?;
                *slot = f32::NEG_INFINITY;
                logits.replace(values)?;
            }
        }
        // Chapter 21's ordered transforms and the selection that ends them, in the core.
        self.sampling.apply(input, logits)
    }
}

// ---------------------------------------------------------------------------
// The executor
// ---------------------------------------------------------------------------

/// The card this process's native context is open on, attested by the backend crate that opened it.
///
/// **This used to be the composition root's own virtue and is now a property of a type.** The read
/// itself was always honest — `NativeContext::open_primary` is the same cached open of this
/// process's card that the resident session's engine took, so the `gpu_id` is the one the KFD
/// acquire, the queue and every allocation were made against, and this composition opens exactly
/// one card (see `tenta_backend_amd::attest` on what that agreement now rests on) — but honesty
/// here bought nothing, because
/// `FlowRuntime::executing_device` was a default method answering `Option<PhysicalDeviceId>` and
/// anything implementing it could answer `Some`. The critic panel of 2026-08-25 did exactly that
/// from a newtype around the serving fixture and took a fully admitted `GateResult` off
/// `StubBackend` with no device on the seat.
///
/// The answer is now a `DeviceAttestation`, whose **macro** mint —
/// `tenta_core_types::attest_executing_device!` — const-asserts that the crate it expands in is a
/// `tenta-backend-*` crate, so the read moved into the backend where it compiles and this function
/// is a call to it.
///
/// **It used to say "which this binary cannot construct", and that is false.**
/// `DeviceAttestation::__attested_by_backend_crate` is `pub`, takes the crate name as an argument,
/// and compiles here — a critic built it. What refuses it is `tenta-telemetry`'s workspace sweep,
/// and `attestation.rs` says so of itself. Withdrawn here five lines above the function it is
/// about, because a false sentence beside the thing it describes is the one a reader believes. There is no argument to pass and no card to
/// name — on a host with no device the open fails and there is no attestation to be had.
fn attested_device(
    backend: crate::backend::Backend,
) -> io::Result<tenta_serving::DeviceAttestation> {
    crate::backend::attested_primary_device(backend)
}

/// The three software versions this process's measurements are stamped with, read off the machine.
///
/// `NativeContext::host_stamp` says in its own doc that "a consumer about to publish a number hands
/// these to `tenta_telemetry::HostEnvironment::new`", and this is that consumer: a cell taken from
/// the command line carries the kernel, the KFD minor and the microcode the run really happened
/// under, as provenance only (ADR-0030).
pub fn attested_host(backend: crate::backend::Backend) -> io::Result<HostEnvironment> {
    let (kernel_release, kfd_ioctl_minor, gpu_firmware) = crate::backend::host_stamp(backend)?;
    Ok(host_environment_of(
        kernel_release.as_deref(),
        kfd_ioctl_minor,
        gpu_firmware,
    ))
}

/// One host stamp as a measurement record carries it. Never refuses: a version the host did not
/// report is recorded as unavailable and a release outside the label charset is folded into it
/// (ADR-0030).
///
/// Split from the open so the mapping is exercised without a device.
/// A KFD minor is absent on a backend with no KFD (Metal): recorded unavailable, never zero.
fn host_environment_of(
    kernel_release: Option<&str>,
    kfd_ioctl_minor: Option<u32>,
    gpu_firmware: Option<u32>,
) -> HostEnvironment {
    let unreported = UnavailableReason::NotExposedByDriver;
    HostEnvironment::new(
        kernel_release
            .and_then(EnvironmentLabel::normalized)
            .map_or(Recorded::Unavailable(unreported), Recorded::Measured),
        kfd_ioctl_minor.map_or(Recorded::Unavailable(unreported), Recorded::Measured),
        gpu_firmware.map_or(Recorded::Unavailable(unreported), Recorded::Measured),
    )
}

// ---- the per-step diagnostic trace ---------------------------------------------------------

// The per-step trace of one pass: `(host gap since the previous step returned, wall clock of the
// whole call, device occupancy)` in microseconds, in step order.
//
// A thread local rather than a field on the executor because the executor is behind
// `Rc<RefCell<dyn ModelStepExecutor>>` by the time the pass loop can see it, and a downcast to
// reach one diagnostic counter would be a road round the port that ships. This path is
// single-threaded — one resident session, one request at a time — so a thread local holds the
// whole of it.
//
// Off unless `--diagnostics gate-trace`. When it is on, the cost added to a decode step is one
// `Instant::now()` and one push onto a vector, against a step of about ten milliseconds; the
// evidence measures the difference rather than asserting it is small.
thread_local! {
    static DECODE_STEPS: RefCell<std::collections::VecDeque<(u32, u32, u32)>> =
        const { RefCell::new(std::collections::VecDeque::new()) };
    static LAST_STEP_RETURNED: std::cell::Cell<Option<std::time::Instant>> =
        const { std::cell::Cell::new(None) };
}

/// **How many traced steps are kept when nobody is taking them** (the S6/S7 review's ninth
/// finding).
///
/// `tenta gate` drains the series after every pass, so the bound never bites there: a pass is a
/// few hundred steps. `tenta serve --diagnostics gate-trace` has no such loop — it prints no trace and
/// nothing calls [`take_decode_steps`] — so the series grew by one entry per token for as long as
/// the server ran, which is a server that grows until it is killed. Past the bound the **oldest**
/// step is dropped, because what a diagnostic is asked for after the fact is the recent past.
///
/// Twelve bytes an entry, so the whole of it is under a megabyte.
const MOST_RECENT_TRACED_STEPS: usize = 65_536;

/// Whether the per-step trace was asked for (`--diagnostics gate-trace`).
pub fn step_trace_requested() -> bool {
    crate::diagnostics::host_on("gate-trace")
}

/// **One decode step, recorded from the executor's own report** (ADR-0034 Stage 3, S6).
///
/// The record used to be taken from inside `DeviceExecutor::decode`, which knew when the step was
/// entered; that executor is deleted. The adapter executor is a library type: it reports the wall
/// clock of the call and the device time inside it through [`ExecutorEvent::DecodeStepTimed`], and
/// the host gap is derived here from when the previous step's event arrived — the same quantity,
/// measured one frame out.
///
/// The three are recorded together because their differences are the question: `call - occupancy`
/// is the host time inside the step the device instrument does not account for. An occupancy the
/// backend does not know is recorded as zero, which is what a step with no device time has always
/// recorded here; `gate-device`, which may not publish such a number, refuses it instead.
fn record_observed_decode_step(call: Duration, occupancy: Option<Duration>) {
    let now = std::time::Instant::now();
    let entered = now.checked_sub(call).unwrap_or(now);
    let gap = LAST_STEP_RETURNED.with(|last| {
        last.get()
            .map_or(Duration::ZERO, |at| entered.saturating_duration_since(at))
    });
    DECODE_STEPS.with(|steps| {
        let mut steps = steps.borrow_mut();
        // See [`MOST_RECENT_TRACED_STEPS`]: the oldest goes so a server that traces and never
        // takes the series stays a server.
        while steps.len() >= MOST_RECENT_TRACED_STEPS {
            steps.pop_front();
        }
        steps.push_back((
            u32::try_from(gap.as_micros()).unwrap_or(u32::MAX),
            u32::try_from(call.as_micros()).unwrap_or(u32::MAX),
            u32::try_from(occupancy.unwrap_or(Duration::ZERO).as_micros()).unwrap_or(u32::MAX),
        ));
    });
    LAST_STEP_RETURNED.with(|last| last.set(Some(std::time::Instant::now())));
}

/// Takes and clears the steps recorded since the last call.
pub fn take_decode_steps() -> Vec<(u32, u32, u32)> {
    LAST_STEP_RETURNED.with(|last| last.set(None));
    DECODE_STEPS.with(|steps| steps.borrow_mut().drain(..).collect())
}

/// **[`print_executor_event`] for a vision tower's executor.** Its pool holds the rows of pictures, and a seat that finds it
/// full waits its turn there, so a short answer of it is [`ExecutorEvent::TowerRowsWait`]: read as the text model's
/// `pool_short`, it sent two people looking for blocks the text model had (the GB10, 2026-12-24).
fn tell_tower_event(event: &ExecutorEvent) {
    match *event {
        ExecutorEvent::PoolShort {
            slot,
            positions: rows,
            wanted_blocks,
            room_blocks,
        } => print_executor_event(&ExecutorEvent::TowerRowsWait {
            slot,
            rows,
            wanted_blocks,
            room_blocks,
        }),
        _ => print_executor_event(event),
    }
}

/// **The lines an executor puts on standard error, written once.**
///
/// The adapter executor is a library type and prints nothing: it is built with an
/// [`ExecutorObserver`](tenta_serving::ExecutorObserver) that calls this with the values the
/// deleted `DeviceExecutor` used to `eprintln!` itself (ADR-0034 Stage 3, S4 and S8). One function,
/// so the two roads that build an executor — the serving composition and the diagnostic one —
/// cannot drift into two spellings of one line: `.campaign/pool-evict.sh`, `pool-refusal.sh`,
/// `seat-agreement.sh` and `narrowed-window.sh` parse these, and they must parse the same bytes
/// whichever road served the traffic.
pub fn print_executor_event(event: &ExecutorEvent) {
    if crate::console::compact()
        && matches!(
            event,
            ExecutorEvent::RecyclesBlocks { .. }
                | ExecutorEvent::BlocksReturned { .. }
                | ExecutorEvent::TierMove { .. }
                | ExecutorEvent::RoomGiven { .. }
                // Failed sizing probes also raise this event. A real request
                // refusal still reaches the operator through the server.
                | ExecutorEvent::PoolShort { .. }
                | ExecutorEvent::BatchedDecodeDispatched { .. }
        )
    {
        return;
    }
    match event {
        // **Not a line: the per-step trace's own series** (ADR-0034 Stage 3, S6). The adapter
        // executor keeps no diagnostic series of its own, so `--diagnostics gate-trace` asks it for this
        // event and the record is kept here, in the one thread local `trace_pass` reads.
        ExecutorEvent::DecodeStepTimed { call, occupancy } => {
            record_observed_decode_step(*call, *occupancy);
        }
        // Said once, where every serving road passes, so a probe reading the log can tell an engine
        // that gave nothing back from an engine that has nothing to give.
        ExecutorEvent::RecyclesBlocks { recycles } => {
            eprintln!("tenta executor recycles_blocks={recycles}");
        }
        // **A pool that gives blocks back is invisible from outside** — every answer is the same
        // whether the blocks came back or not — so this line is what lets a probe tell "the pool
        // recycles" from "the pool was never asked".
        ExecutorEvent::BlocksReturned {
            seat,
            kept_positions,
            blocks,
        } => {
            eprintln!(
                "tenta serve blocks_returned seat={seat} kept_positions={kept_positions} \
                 blocks={blocks}"
            );
        }
        // **one line a tier move, on the server's clock** (AMD's tier-move design note of 2026-11-17, H4)
        ExecutorEvent::TierMove {
            kind,
            class,
            reason,
            positions,
            landed,
            wall_micros,
            at_millis,
        } => {
            eprintln!(
                "tenta serve tier_move at_ms={at_millis} kind={kind} class={class} reason={reason} \
                 positions={positions} landed={landed} wall_ms={:.1}",
                *wall_micros as f64 / 1e3
            );
        }
        ExecutorEvent::RoomGiven {
            what,
            road,
            freed_blocks,
        } => {
            eprintln!("tenta serve room_give what={what} road={road} freed_blocks={freed_blocks}");
        }
        ExecutorEvent::PoolShort {
            slot,
            positions,
            wanted_blocks,
            room_blocks,
        } => {
            eprintln!(
                "tenta serve pool_short slot={slot} positions={positions} \
                 wanted_blocks={wanted_blocks} room_blocks={room_blocks}"
            );
        }
        ExecutorEvent::TowerRowsWait {
            slot,
            rows,
            wanted_blocks,
            room_blocks,
        } => {
            eprintln!(
                "tenta serve tower_rows_wait slot={slot} rows={rows} wanted_blocks={wanted_blocks} \
                 room_blocks={room_blocks}"
            );
        }
        // Said because the serving core takes a refused offer as "nothing prepared" and says
        // nothing: without this line a batch refused on every turn is invisible.
        ExecutorEvent::BatchedOfferRefused { width, error } => {
            eprintln!("tenta serve batched_offer_refused width={width} error=\"{error}\"");
        }
        // **Slots and regions, both.** The first version printed `seats=` and meant slots, while
        // the regions the engine was handed were never logged; a critic sent every stream to region
        // zero and the line still read `seats=[0, 1, 2]`. The comparison a probe makes is about
        // regions, so the line carries what the engine received.
        ExecutorEvent::BatchedDecodeDispatched {
            width,
            slots,
            regions,
        } => {
            eprintln!(
                "tenta serve batched_decode_dispatched width={width} slots={slots:?} \
                 regions={regions:?}"
            );
        }
        // **The refusal is named even though the client is only told a status** (ADR-0034 Stage 3
        // disposition Q8). `429` alone cannot tell an operator that it was the pool, and
        // `.campaign/pool-refusal.sh` reads this line to tell a refusal inside a flow from one at
        // the door. `wanted_blocks=0` is "the backend did not say".
        ExecutorEvent::KvPoolRanDry {
            subject,
            wanted_blocks,
            room_blocks,
        } => {
            eprintln!(
                "tenta serve kv_pool_exhausted subject=\"{subject}\" wanted_blocks={wanted_blocks} \
                 room_blocks={room_blocks}"
            );
        }
        // a step that waits for the device's own moves: no pool ran dry, and the line says what is on its way
        ExecutorEvent::KvRoomOnItsWay {
            landing_blocks,
            sinking_slots,
        } => {
            eprintln!(
                "tenta serve kv_room_on_its_way landing_blocks={landing_blocks} sinking_slots={sinking_slots}"
            );
        }
        // a step that waits for another step of its device (a rise, a transfer, a verify's commit), or for the pool's
        // one staged request
        ExecutorEvent::StepWaitsOnAStep { on } => {
            eprintln!("tenta serve step_waits on={on}");
        }
        // a step or prompt word cut short for want of room after it began: its seats are given up
        ExecutorEvent::StepCutForRoom { subject } => {
            eprintln!(
                "tenta serve step_cut_for_room subject={}",
                subject.replace(' ', "-")
            );
        }
    }
}

/// What this backend declares about itself.
///
/// **Every one of these is a statement about the AMD native path as it is today, not an aspiration,
/// and where the answer is "nothing" it is written as nothing rather than left out.**
///
/// - *Recovery*: `Submit` is declared at `NoAttemptQuery`. This backend keeps no durable attempt
///   record: a submission whose completion was not observed cannot be asked about afterwards, and
///   declaring anything stronger would let the flow replay a step that may already have run.
/// - *Isolation*: `single_context`. One process, one queue, one resident model; there is no
///   per-slot address isolation on this path, so the declaration says so and the flow refuses to
///   batch two security contexts on it.
/// - *Batch mutation*: no mutation at all — an empty safe-point list and every capability false.
///   The backend dispatches a batched step through group 15, but the composition here never
///   changes a batch's composition.
///
/// **Every composition declares the seats its own workspace was cut for** (S7).
///
/// It was a process-wide `DECLARED_SEATS` written once by the serving root and read by both
/// executors' constructors. One process now holds one composition per model, each with its own
/// cache and its own seat count, so a process-wide number would have been the first model's
/// declaration standing in front of the second's cache. There is no process-wide seat count left;
/// every caller hands the number the workspace it is over was cut for.
pub(crate) fn declarations_for(seats: u32) -> io::Result<BackendDeclarations> {
    let recovery = AttemptRecoveryCapabilities::declare(
        vec![
            AttemptRecoveryOperationCapability::new(
                BackendOperationKind::Submit,
                AttemptRecoveryLevel::None,
                None,
                None,
            ),
            AttemptRecoveryOperationCapability::new(
                BackendOperationKind::StateAppend,
                AttemptRecoveryLevel::None,
                None,
                None,
            ),
        ],
        BackendIncarnationId::new(1)
            .map_err(|error| io::Error::other(format!("backend incarnation: {error}")))?,
        AttemptRecoveryDomainId::new(1)
            .map_err(|error| io::Error::other(format!("recovery domain: {error}")))?,
        Vec::new(),
        // The status retention. `AttemptRecoveryCapabilities::declare` refuses a zero one, and this
        // backend has no durable status to retain — every level above is `None`, so the constructor
        // reads this field for nothing. One second is the smallest positive value that is not a
        // claim about anything: the retention only bounds the durable levels, and there are none.
        Duration::from_secs(1),
    )
    .map_err(|error| io::Error::other(format!("the recovery declaration refused: {error:?}")))?;
    Ok(BackendDeclarations {
        recovery,
        // *Concurrency*: `serial()`, and every field of it is true of this path today.
        // `DenseEngine` holds **one** resident key and value stream: `ModelStepExecutor::decode` names
        // a position and the session continues the sequence at it, so two requests interleaved on
        // this executor would write one another's cache and neither would notice. The session can
        // open room for several streams — `DenseEngine::open_with_cache(sequences, ..)` does, and
        // `serve_batch` selects between them with `set_sequence` — but nothing on the serving path
        // opens more than one or selects between them, so declaring more than one seat here would
        // be a capability nobody implemented. What raises it is a `DenseEngine` that carries the slot
        // into `prefill_span` and `decode_logits`; until then this number is the truth and
        // `ConcurrentServing` refuses the second seat because of it.
        // **The seat count is the cache the composition opened, not a wish.** `serial()` stood here
        // until 2026-08-28 and was true of a process that opened one stream; a process that opens
        // four regions of the key and value cache can honestly say four, and `DenseEngine::select_seat`
        // is what makes the claim checkable — a seat outside the cache is a refusal in the engine.
        concurrency: ExecutionConcurrencyCapabilities {
            request_slots: 1..=seats,
            ..ExecutionConcurrencyCapabilities::serial()
        },
        isolation: ExecutionIsolationCapabilities::single_context(),
        // **The active mask is true of this backend, and saying so is what a second seat needs.**
        // Every dispatch this path makes serves exactly one seat: `decode_step` reads one token at
        // one position of one stream's own region of the cache. So "which slots take part in this
        // step" is chosen per step, costs nothing, and is decided by which seat the scheduler
        // granted the turn. A seat joining or leaving is one change at a `CommittedSafePoint`, which
        // is what `max_changes_per_step: 1` says.
        //
        // It read `active_mask: false, max_changes_per_step: 0` until 2026-08-28, and that was
        // honest while the backend declared one slot: with one seat there is nothing to mask. With
        // four it was **inconsistent**, and `ContinuousBatch` said so at construction — *"declares
        // room for 4 requests and no active mask, so a second request could never join a batch that
        // is already running"*. The declaration was wrong, not the check.
        //
        // Everything else stays false and stays false for a reason: this path never remaps a slot,
        // never permutes one, never compacts, and moves no state between them.
        batch_mutation: BatchMutationCapabilities {
            safe_points: vec![BatchMutationSafePoint::CommittedSafePoint],
            active_mask: true,
            slot_remap: false,
            slot_permutation: false,
            compaction: CompactionMode::None,
            max_changes_per_step: 1,
            state_move: StateMoveSemantics::RemapOnly,
            deterministic_mutation: true,
        },
    })
}

/// How many requests **the executor this composition holds** declares it can hold at once.
///
/// **A function and not a constant, and that is the whole repair.** `max-concurrent-requests` was a
/// literal `1` in the hierarchy that agreed with `ExecutorFlowRuntime`'s literal `1` by nobody
/// having changed either. It is now read out of the one place that states it —
/// `BackendDeclarations::concurrency`, which is also what `ExecutorFlowRuntime` sizes its registry
/// from and what `ConcurrentServing` seats against — so there is one number and three readers
/// rather than three numbers. `the_configured_seat_count_is_the_declared_seat_count` is the test
/// that they cannot drift.
///
/// **It asks the executor rather than the process**, since 2026-08-28. It read a module function
/// over a process-wide seat declaration — which was the same answer for the two engines this binary
/// composes and would not have been for a third, or for any composition whose executor declares its
/// own bound; since S7 there is no process-wide declaration left at all. A configuration that says one while the
/// driver seats two is not a smaller mistake for being a report.
fn declared_seats(executor: &tenta_serving::SharedExecutor) -> ServingResult<u64> {
    let declarations = executor
        .try_borrow()
        .map_err(|_| ServingRefusal::ExecutorRefused {
            subject: "the backend declaration",
            reason: "the executor was already borrowed when its seat count was read".to_owned(),
        })?
        .declarations()
        .concurrency
        .clone();
    Ok(u64::from(*declarations.request_slots.end()))
}

/// **How long a request waits for a disk-tier prefix read before it is answered `429`** (ADR-0054):
/// as long as the hard limit of the whole wait, counted from when it was read (a request that has
/// waited for blocks may then meet a prefetch). The wait for the pool's *blocks* is no longer this fixed bound: it follows the
/// pool's measured drain (`tenta_serving::drain`, TF-P02-102). Not an operator setting.
const WAITING_FOR_PREFETCH: std::time::Duration = tenta_serving::drain::DRAIN_HARD_LIMIT;

/// **How often a queued client's connection is asked whether its peer has gone** (TF-P02-026 over
/// the ADR-0039 amendment's cancellation on disconnect): once a second, as a plain seated request's
/// is; at every pass in a test, so the queue's check is reached without waiting.
#[cfg(not(test))]
const QUEUED_PROBE_EVERY: std::time::Duration = std::time::Duration::from_secs(1);
#[cfg(test)]
const QUEUED_PROBE_EVERY: std::time::Duration = std::time::Duration::ZERO;

/// The most concurrent requests this deployment permits on any backend.
///
/// Separate from what any one composition declares, which is the same reason `CapabilityVerifier`
/// and `HardSecurityLimits` are two types: raising a device's declaration must not be able to raise
/// a security bound.
/// 128 since ADR-0057 (it was sixty-four). Written here as its own number, so raising the serving's
/// slot ceiling cannot raise it; the assertion below holds the two equal today.
const MAX_SEATS_THIS_DEPLOYMENT_ALLOWS: u64 = 128;

const _: () =
    assert!(MAX_SEATS_THIS_DEPLOYMENT_ALLOWS == tenta_serving::slots::SLOT_CEILING as u64);

/// **The prompt pass this composition cuts**, in the width chapter 40's hierarchy carries: the AMD
/// engine's chunk, `CHUNK_TOKENS` unless the plan names a wider one (TF-P02-095 S17), which the
/// backend reports as its pass, so the load holds the two equal
/// (`plugin_session::admit_backend_pass`). The conversion cannot fail where `usize` is 64 bits,
/// and if it did it would answer a chunk no backend admits rather than a smaller one that passes
/// its own bound.
// `pub(crate)` so the window rule's tests read the same number this composition sets as
// `ConfigKey::PrefillChunkTokens`. The padding admission charges for an engine that declares no
// minimum is that configured chunk, so a served window computed against any other constant is
// wrong by the difference — which for the mixed engine, whose `minimum_prefill_chunk` is zero by
// design, was 128 positions in every fit.
pub(crate) fn chunk_tokens_per_prefill_chunk() -> u64 {
    // `usize` is 64 bits on every target this tree builds for, so this is an identity; the chunk
    // is the plan's prompt pass (TF-P02-095 S17).
    u64::try_from(crate::backend::prefill_chunk_tokens()).unwrap_or(u64::MAX)
}

// ---------------------------------------------------------------------------
// The ports
// ---------------------------------------------------------------------------

/// The credential this process issues to itself, and the only one it accepts.
///
/// **Not a constant, and not an identity system.** A local CLI has exactly one caller — the process
/// that started it — and the material below is minted once per process from the host's clock and
/// the process identifier, never printed, never written to a file and never sent anywhere. A
/// deployment that serves anyone else installs a real verifier: this trait is implemented outside
/// `tenta-serving` precisely so that the serving core is not an identity provider.
/// **Clone since S7, and one clone per model.** A server that holds several models holds one
/// [`ServingPorts`] per model, each with its own verifier — and a process that minted a credential
/// per model would be a server whose bearer depended on which name a client asked for. The material
/// is minted once by the host and installed on every model's ports.
#[derive(Clone, Debug)]
pub struct LocalOperator {
    material: String,
    expires_at_seconds: u64,
}

/// **The credential the operator wrote for this process** (`--credential-file`), where one was
/// written: every server this process starts verifies it in place of a minted one.
static WRITTEN_CREDENTIAL: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// The fewest characters a written credential has: a bearer an operator chose is a secret a client
/// on the network may guess at, so a short one is refused.
const WRITTEN_CREDENTIAL_MIN: usize = 32;
/// The most characters a written credential has (it travels in one request header).
const WRITTEN_CREDENTIAL_MAX: usize = 256;

/// **Reads the server's credential from the operator's file** (`serve --credential-file <file>`),
/// once, before any server of this process is built. A service that starts the engine writes the
/// bearer it will present, so nothing has to read it off this process's standard output, where a
/// captured log would keep it. The file is read at every start of the process, the restart after
/// a model was fetched included, so it is a file that stays; who may read it is its writer's to
/// set.
///
/// # Errors
/// The flag and the file by name where the file cannot be read or does not hold one credential.
pub fn take_the_written_credential(file: &std::path::Path) -> Result<(), String> {
    let named =
        |cause: &dyn std::fmt::Display| format!("--credential-file {}: {cause}", file.display());
    let text = std::fs::read_to_string(file).map_err(|error| named(&error))?;
    let material = written_credential(&text).map_err(|cause| named(&cause))?;
    WRITTEN_CREDENTIAL
        .set(material.to_owned())
        .map_err(|_| named(&"a process reads its credential once"))
}

/// **The one credential a file holds**: one line of [`WRITTEN_CREDENTIAL_MIN`] to
/// [`WRITTEN_CREDENTIAL_MAX`] characters of a bearer token (RFC 6750's `b64token`: letters, digits
/// and `-._~+/`, then `=` padding alone), with at most one line end after it, `\n` or `\r\n`.
/// Anything else is refused, never trimmed into shape: a file with a space or a second line is not
/// the secret its writer meant.
fn written_credential(text: &str) -> Result<&str, &'static str> {
    let line = text
        .strip_suffix("\r\n")
        .or_else(|| text.strip_suffix('\n'))
        .unwrap_or(text);
    if !(WRITTEN_CREDENTIAL_MIN..=WRITTEN_CREDENTIAL_MAX).contains(&line.len()) {
        return Err("the file holds one line of 32 to 256 characters");
    }
    let token = line.trim_end_matches('=');
    if token.is_empty()
        || !token
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"-._~+/".contains(&byte))
    {
        return Err("a credential is one line of letters, digits and `-._~+/`, then `=` alone");
    }
    Ok(line)
}

/// **The line a server says its credential with.** A minted credential is printed, because nothing
/// else can tell the operator what to present; a written one is the operator's own and is never
/// printed, so a server whose output is kept has no bearer in it.
#[must_use]
pub fn credential_line(material: &str) -> String {
    credential_line_of(
        WRITTEN_CREDENTIAL.get().map(String::as_str),
        material,
        crate::console::compact(),
    )
}

/// [`credential_line`] over what was written, for a test.
fn credential_line_of(written: Option<&str>, material: &str, compact: bool) -> String {
    if written == Some(material) {
        if compact {
            return "Using the bearer token from --credential-file".to_owned();
        }
        "tenta serve credential-file=read note=the-bearer-is-the-operators-file-and-is-not-printed"
            .to_owned()
    } else {
        if compact {
            return format!("Bearer token  {material}");
        }
        format!(
            "tenta serve credential={material} note=process-local-bearer-printed-because-this-binary-has-no-identity-provider"
        )
    }
}

/// Whether two credentials are one, in a time that depends on their lengths alone: a written
/// credential outlives a process, and a comparison that stopped at the first unequal byte would
/// tell a client on the network how much of its guess was right.
fn same_credential(presented: &str, held: &str) -> bool {
    presented.len() == held.len()
        && presented
            .bytes()
            .zip(held.bytes())
            .fold(0_u8, |unequal, (one, other)| unequal | (one ^ other))
            == 0
}

impl LocalOperator {
    /// This process's credential: the one its operator wrote (`--credential-file`), else a minted
    /// one.
    pub fn minted(now_seconds: u64) -> Self {
        Self::of(WRITTEN_CREDENTIAL.get().map(String::as_str), now_seconds)
    }

    /// [`Self::minted`] over what was written.
    fn of(written: Option<&str>, now_seconds: u64) -> Self {
        let material = written.map_or_else(
            || {
                let nanos = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |since| since.subsec_nanos());
                format!("tenta-local-{}-{}-{nanos}", std::process::id(), now_seconds)
            },
            str::to_owned,
        );
        Self {
            material,
            expires_at_seconds: now_seconds.saturating_add(CREDENTIAL_LIFETIME_SECONDS),
        }
    }

    /// The credential to present, for the one caller entitled to present it.
    pub fn presented(&self) -> PresentedCredential {
        PresentedCredential::presented(&self.material)
    }

    /// The material itself, for the one caller that has to hand it to a client over a socket.
    ///
    /// `PresentedCredential` has no public rendering on purpose — that is what keeps the material
    /// out of every audit line, log line and panic message in this tree. This accessor is the one
    /// deliberate exception and it exists for one caller: `tenta serve` mints a process-local
    /// credential, there is no identity provider in this binary, and a server that never told the
    /// operator what bearer to present would be a server nothing could talk to. What it costs is
    /// on [`ServingHost::credential`], beside the caller that pays it.
    pub fn material(&self) -> &str {
        &self.material
    }
}

impl CredentialVerifier for LocalOperator {
    fn verify(&self, presented: &PresentedCredential) -> Option<VerifiedIdentity> {
        if !same_credential(presented.material(), &self.material) {
            return None;
        }
        Some(VerifiedIdentity {
            context: SecurityContextId::new(LOCAL_CONTEXT).ok()?,
            tenant: TenantId::new(LOCAL_TENANT).ok()?,
            subject: SubjectId::new("local-operator").ok()?,
            scopes: ScopeSet::of(&[Scope::Inference, Scope::ModelRead]),
            expires_at: SecureTimestamp::from_seconds(self.expires_at_seconds),
        })
    }
}

/// Step 4 for a prompt this binary was given directly.
///
/// **This renders no chat template and says so.** `tenta run` takes a prompt, not a conversation:
/// `--prompt` is a token-identifier list or a synthetic walk of the low vocabulary, and there is no
/// system turn, no assistant turn and no tool turn to frame. A renderer that wrapped it in role
/// markers would change the tokens the model reads and move the frozen answers, so this one
/// concatenates the turns it was given and refuses a role it was not.
///
/// **This is now one of two renderers and no longer the only one.** `--chat-template none` selects
/// it, `--chat-template as-model-declares` selects `tenta_serving::ModelDeclaredTemplate`, and
/// there is no default: see [`DeclaredChatTemplate`]. What this one is *for* did not change — a
/// prompt that is already token identifiers has no conversation to frame, and framing it would move
/// the three frozen answers.
///
/// **Whether the caller's text may carry the model's control markers is declared, never inferred.**
/// `--chat-template none` written by the operator is the deliberate raw-completions road: the
/// operator has said the caller renders its own template, so the text is markup and
/// `<|im_start|>` in it is the marker — what the exact-tokenization probes and a client-side
/// template need. When nothing was written and detection found no template to read (an encoder, a
/// file that declares none), nobody declared that, so the text is a client's content and a marker
/// spelled in it is text (see `tenta_serving::PromptText`).
#[derive(Debug)]
pub struct DirectPromptTemplate {
    version: ContentHash,
    /// `true` only for an operator's explicit `--chat-template none`.
    raw: bool,
}

/// Whether the no-template renderer hands the caller's text over as markup, decided by what the
/// operator wrote: only an explicit `--chat-template none` (see [`DirectPromptTemplate`]).
fn direct_text_is_markup(declared: DeclaredChatTemplate) -> bool {
    declared == DeclaredChatTemplate::None
}

impl ChatTemplateRenderer for DirectPromptTemplate {
    fn render(&self, turns: &[PromptTurn]) -> ServingResult<PromptText> {
        const ROLES: &[&str] = &["user"];
        let mut rendered = PromptText::new();
        for turn in turns {
            if !turn.images.is_empty() {
                return Err(ServingRefusal::ChatTemplateLacks {
                    field: "image_url".to_owned(),
                    reason: "this chat template has no image support".to_owned(),
                });
            }
            if !ROLES.contains(&turn.role.as_str()) {
                return Err(ServingRefusal::RequestFieldUnknownVariant {
                    field: "role",
                    named: turn.role.clone(),
                    known: ROLES.iter().map(|role| (*role).to_owned()).collect(),
                });
            }
            if self.raw {
                rendered.push_markup(&turn.content);
            } else {
                rendered.push_content(&turn.content);
            }
        }
        if rendered.is_empty() {
            return Err(ServingRefusal::RequestFieldMissing { field: "messages" });
        }
        Ok(rendered)
    }

    fn template_version(&self) -> ContentHash {
        self.version.clone()
    }
}

/// Step 5 for a prompt that is already token identifiers.
///
/// **Why this exists rather than the model's own tokenizer.** The three frozen answers this tree is
/// controlled by are answers to *token identifiers* — `--prompt 512` is a synthetic walk of the low
/// vocabulary and `--prompt 1,2,3` is a list — and they always have been. An entry that ran the
/// text through a tokenizer would be answering a different prompt, so the frozen control could not
/// pass through it at all. Step 5 for such a prompt is the parse of the list, and it is bounded:
/// every identifier is checked against the vocabulary and a value outside it is refused.
///
/// The model's own tokenizer is installed for `--text`, and it is
/// `tenta_serving::model::FrozenPromptEncoder` — the core's, not a second one.
#[derive(Debug)]
pub struct TokenIdEncoder {
    vocabulary: u32,
    version: ContentHash,
}

#[cfg(test)]
thread_local! {
    /// The prompts a [`TokenIdEncoder`] encoded on this thread, in order: the tests that say which requests a loop
    /// encoded read it on the loop's thread.
    static TOKEN_ID_ENCODES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl PromptEncoder for TokenIdEncoder {
    /// The identifiers are the prompt, so there is no marker to parse and the prompt's split into
    /// markup and content does not change what is read.
    fn encode(&self, prompt: &PromptText) -> ServingResult<Vec<u32>> {
        #[cfg(test)]
        TOKEN_ID_ENCODES.with(|encodes| encodes.borrow_mut().push(prompt.as_str().to_owned()));
        let text = prompt.as_str();
        if text.is_empty() {
            return Err(ServingRefusal::RequestFieldMissing { field: "messages" });
        }
        let mut tokens = Vec::new();
        for field in text.split(',') {
            let field = field.trim();
            let token: u32 = field
                .parse()
                .map_err(|_| ServingRefusal::RequestFieldWrongType {
                    field: "prompt token",
                    expected: "an unsigned token identifier",
                })?;
            if token >= self.vocabulary {
                return Err(ServingRefusal::RequestFieldOutOfRange {
                    field: "prompt token",
                    value: f64::from(token),
                    lowest: 0.0,
                    highest: f64::from(self.vocabulary.saturating_sub(1)),
                });
            }
            tokens.push(token);
        }
        Ok(tokens)
    }

    fn tokenizer_version(&self) -> ContentHash {
        self.version.clone()
    }
}

/// The catalogue: one admitted file, under one name, owned by the local tenant.
///
/// **The name is a field since S7.** `tenta serve --model a=… --model b=…` builds one composition
/// per model and one of these inside each, so the catalogue of model `a` resolves `a` and refuses
/// every other name — and the refusal lists **every** name this process was started with, which is
/// what a client that asked for a name this server does not serve has to be told. With one model
/// and no name written on the command line both fields are [`LOCAL_MODEL`], which is what every
/// script already asks for.
#[derive(Debug)]
pub struct LocalCatalog {
    owner: TenantId,
    versions: PinnedVersions,
    /// The one name this catalogue answers.
    name: String,
    /// Every name this process serves, for the refusal that lists them.
    known: Vec<String>,
}

impl ModelCatalog for LocalCatalog {
    fn resolve(&self, name: &str) -> ServingResult<ResolvedModel> {
        if name != self.name {
            return Err(ServingRefusal::RequestFieldUnknownVariant {
                field: "model",
                named: name.to_owned(),
                known: self.known.clone(),
            });
        }
        Ok(ResolvedModel {
            owner: self.owner,
            versions: ModelVersions::Text(self.versions.clone()),
            adapters: Vec::new(),
            tools: Vec::new(),
        })
    }
}

/// The encoder flow of chapter 38.2, which this binary does not serve.
///
/// A refusal rather than an implementation, and a refusal rather than an absent port: `tenta run`
/// is a generation command, and an embedding request reaching it should be told that this
/// deployment serves none rather than be answered by something that pooled a few numbers.
#[derive(Debug)]
pub struct NoEncoderModel {
    versions: PinnedVersions,
}

impl EncoderModel for NoEncoderModel {
    fn encode_and_pool(&mut self, _tokens: &[u32]) -> ServingResult<Vec<f32>> {
        Err(ServingRefusal::PortNotInstalled {
            port: "encoder model",
        })
    }

    fn current_versions(&self) -> ServingResult<PinnedVersions> {
        Ok(self.versions.clone())
    }
}

/// jina-reranker-v3's two markers, as its `modeling.py` spells them: after each document, and after
/// the query.
const LISTWISE_DOCUMENT_MARKER: &str = "<|embed_token|>";
const LISTWISE_QUERY_MARKER: &str = "<|rerank_token|>";

/// **What this composition answers an encoder request with** (TF-P02-079), declared once from
/// the admitted model's identity: nothing, last-token pooling, or a yes/no cross-encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderDeclaration {
    /// A generation model: an encoder request is refused by naming the missing port.
    None,
    /// An embedding model: the last position's `hidden`-wide state, L2-normalized.
    Pooling { hidden: usize },
    /// A Qwen3-style reranker: `σ(ℓ_yes − ℓ_no)` at the last position, over the model card's
    /// template.
    YesNo { yes: u32, no: u32 },
    /// A listwise reranker (jina-reranker-v3): every document and the query in one prompt, the
    /// two marker ids from the model's own tokenizer, the projector from the admitted file.
    Listwise { document: u32, query: u32 },
    /// A mean-pooling embedding model (Nemotron embed): the average over every position of the
    /// `hidden`-wide state (ABI 19), L2-normalized.
    MeanPooling { hidden: usize },
    /// Mean hidden states projected from 512 to 768 before L2 normalization.
    ProjectedMeanPooling,
    /// A score-row reranker (Nemotron rerank): each pair rendered as its model card writes it,
    /// mean-pooled (ABI 19) and scored by the admitted file's score row — the raw logit.
    ScoreRow,
    /// A first-position classifier (the Polish reranker, RoBERTa): each pair rendered
    /// `<s>{query}</s></s>{document}</s>`, the frame the template's own markup with nothing added by
    /// `--framing`, its first position's state (ABI 68) through the admitted file's classification
    /// head — the raw logit.
    FirstPositionClassifier,
}

/// **The role a dense `qwen3` encoder file is served under** (ADR-0070): the file's own `pooling_type` (llama.cpp's
/// 3, the last position, or 4, the yes/no cross-encoder), else the operator's word (`--encoder-role`, or the catalogue
/// entry the model was declared by). A file that declares neither, another value, or a value the operator's word
/// contradicts is refused by name: a file is never served under a role nobody declared.
fn qwen3_encoder_role(
    declared_pooling: Option<u64>,
    operator_role: Option<tenta_catalog::EncoderRole>,
) -> io::Result<tenta_catalog::EncoderRole> {
    use tenta_catalog::EncoderRole;
    /// llama.cpp's `LLAMA_POOLING_TYPE_LAST`.
    const LAST_TOKEN_POOLING: u64 = 3;
    /// llama.cpp's `LLAMA_POOLING_TYPE_RANK`.
    const RANK_POOLING: u64 = 4;
    let declared = match declared_pooling {
        Some(LAST_TOKEN_POOLING) => Some(EncoderRole::LastToken),
        Some(RANK_POOLING) => Some(EncoderRole::YesNo),
        Some(other) => {
            return Err(io::Error::other(format!(
                "a dense qwen3 file declares pooling_type {other}; this build serves 3 (the last position) \
                 and 4 (the yes/no cross-encoder over its own head)"
            )));
        }
        None => None,
    };
    match (declared, operator_role) {
        (Some(declared), Some(written)) if declared != written => Err(io::Error::other(format!(
            "a qwen3 file that declares the {} role is served as {}; the file's pooling_type is its own word",
            declared.as_str(),
            written.as_str()
        ))),
        (Some(role), _) | (None, Some(role)) => Ok(role),
        (None, None) => Err(io::Error::other(
            "qwen3 file declares no pooling_type; write --encoder-role last-token or --encoder-role yes-no \
             after its --model",
        )),
    }
}

impl EncoderDeclaration {
    /// The one word the startup line prints for it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Pooling { .. } => "last-token-pooling",
            Self::YesNo { .. } => "yes-no-cross-encoder",
            Self::Listwise { .. } => "listwise-projector-cosine",
            Self::MeanPooling { .. } => "mean-pooling",
            Self::ProjectedMeanPooling => "projected-mean-pooling",
            Self::ScoreRow => "mean-pooled-score-row",
            Self::FirstPositionClassifier => "first-position-classifier",
        }
    }

    /// **The declaration an admitted model's own file makes** (ADR-0070): read from its recognised family and the heads
    /// it carries, never from its release.
    ///
    /// A generator declares none. An EmbeddingGemma file is a projected mean pooling; a bidirectional Llama is a score-row
    /// reranker where it carries the score head and a mean pooling otherwise; a RoBERTa file with its classifier is a
    /// first-position classifier. A dense `qwen3` file is a listwise reranker where it carries the projector, a last-token
    /// pooling where it declares llama.cpp's `pooling_type` 3 and a yes/no cross-encoder over its own head where it
    /// declares 4. A file that declares no pooling (the public Qwen3-Reranker files, any Qwen3 chat file) takes the
    /// operator's word, `--encoder-role` or the catalogue entry it was served by, and is refused by name without one: a
    /// file is never served under a role nobody declared. Any other value, and an operator's word against the file's, is
    /// refused by name. The reranker's `yes` and `no`
    /// are read from the model's own tokenizer, one token each, and a tokenizer that splits either is refused rather than
    /// scored from a fragment.
    pub fn of(
        model: &AdmittedModel,
        operator_role: Option<tenta_catalog::EncoderRole>,
    ) -> io::Result<Self> {
        use tenta_serving::ModelFamily;
        let recognised = model.recognised();
        match recognised.family {
            ModelFamily::LlamaDense
            | ModelFamily::Qwen35Hybrid
            | ModelFamily::OlmoeRouted
            | ModelFamily::Gemma4Text
            | ModelFamily::MuseGlimmerText
            | ModelFamily::Qwen4Exp
            | ModelFamily::NemoChonkNano => Ok(Self::None),
            ModelFamily::GemmaEmbedding2 => Ok(Self::ProjectedMeanPooling),
            ModelFamily::LlamaBidirectional if recognised.has_score_head() => Ok(Self::ScoreRow),
            ModelFamily::LlamaBidirectional => Ok(Self::MeanPooling {
                hidden: model.declared_shape().map_err(refusal_as_io)?.hidden,
            }),
            ModelFamily::RobertaPostNorm if recognised.has_classifier_head() => {
                // the pair's frame is markup and must be the file's own begin and end of sequence, one token each
                let encoder = model.encoder_without_framing().map_err(refusal_as_io)?;
                let contract = model.tokenizer().map_err(refusal_as_io)?.contract();
                for (marker, id) in [
                    (
                        tenta_serving::encoder_model::ROBERTA_BEGIN,
                        contract.special_tokens.bos,
                    ),
                    (
                        tenta_serving::encoder_model::ROBERTA_SEPARATOR,
                        Some(contract.special_tokens.eos),
                    ),
                ] {
                    let spelled = encoder
                        .encode(&PromptText::markup(marker))
                        .map_err(refusal_as_io)?;
                    if id.is_none_or(|id| spelled != [id]) {
                        return Err(io::Error::other(format!(
                            "the reranker's tokenizer spells `{marker}` as {spelled:?}, not the \
                             file's own {id:?}"
                        )));
                    }
                }
                Ok(Self::FirstPositionClassifier)
            }
            ModelFamily::RobertaPostNorm => Err(io::Error::other(
                "a post-norm encoder without its classification head declares no task this build serves",
            )),
            ModelFamily::Qwen3Dense if recognised.is_listwise_reranker() => {
                let encoder = model.encoder_without_framing().map_err(refusal_as_io)?;
                let one = |marker: &str| -> io::Result<u32> {
                    // The deployment's own marker spelling, so it is markup and parses as the
                    // marker it names.
                    match encoder
                        .encode(&PromptText::markup(marker))
                        .map_err(refusal_as_io)?
                        .as_slice()
                    {
                        [token] => Ok(*token),
                        other => Err(io::Error::other(format!(
                            "the reranker's tokenizer spells `{marker}` as {} tokens, not one",
                            other.len()
                        ))),
                    }
                };
                Ok(Self::Listwise {
                    document: one(LISTWISE_DOCUMENT_MARKER)?,
                    query: one(LISTWISE_QUERY_MARKER)?,
                })
            }
            ModelFamily::Qwen3Dense => {
                use tenta_catalog::EncoderRole;
                let role = qwen3_encoder_role(model.declared_pooling(), operator_role)?;
                match role {
                    EncoderRole::LastToken => Ok(Self::Pooling {
                        hidden: model.declared_shape().map_err(refusal_as_io)?.hidden,
                    }),
                    EncoderRole::YesNo => {
                        let encoder = model.encoder_without_framing().map_err(refusal_as_io)?;
                        Self::yes_no_of(|word| {
                            encoder
                                .encode(&PromptText::markup(word))
                                .map_err(refusal_as_io)
                        })
                    }
                }
            }
        }
    }

    /// **A yes/no cross-encoder over the ids `spell` gives the two words**, one token each: `yes`
    /// is the logit the score rises with and `no` the one it falls with, and a word spelled as
    /// several tokens is refused rather than scored from a fragment.
    fn yes_no_of(spell: impl Fn(&str) -> io::Result<Vec<u32>>) -> io::Result<Self> {
        let one = |word: &str| -> io::Result<u32> {
            match spell(word)?.as_slice() {
                [token] => Ok(*token),
                other => Err(io::Error::other(format!(
                    "the reranker's tokenizer spells `{word}` as {} tokens, not one",
                    other.len()
                ))),
            }
        };
        Ok(Self::YesNo {
            yes: one("yes")?,
            no: one("no")?,
        })
    }
}

/// What detection decided for one model when `tenta serve` was given none of the prompt-shape flags.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct DetectedDefaults {
    /// Detection ran for this model.
    pub requested: bool,
    /// The model answers text prompts (it is not an encoder).
    pub text_model: bool,
    /// **The model's file carries a tokenizer** (detection ran): an encoder-only server whose every model tokenizes takes text
    /// requests as a text model does (the owner's task-level API of 2026-10-09: a client sends plain text).
    pub tokenizes: bool,
    /// The file declares a chat template and it is used.
    pub chat_template: bool,
    /// The `open,close` markers the template clearly declares.
    pub reasoning: Option<&'static str>,
    /// What a request that declares functions gets of a call the model makes
    /// (`tenta_serving::template::ModelDeclaredTemplate::tool_calls`): `None` where the model renders no chat template.
    pub tool_calls: Option<&'static str>,
    /// What each word a request names as `reasoning_effort` becomes there
    /// (`tenta_serving::template::ModelDeclaredTemplate::efforts`): `None` where the model renders no chat template or
    /// does not think.
    pub efforts: Option<String>,
    /// The sampling defaults the file declares (`general.sampling.*`), applied under any request.
    pub sampling: tenta_serving::DeclaredSampling,
    /// The reasoning effort the chat template falls back to when a request names none, if the
    /// template spells one (`reasoning_effort|default('xhigh')`).
    pub reasoning_effort: Option<&'static str>,
    /// What ends a run, as the startup line spells it: the end-of-sequence token and any further
    /// end-of-generation tokens the file declares.
    pub stops: String,
    /// The most tokens one request may generate on this model and where that number came from
    /// (`detected` is half the served window), set by `tenta serve` once the window is known.
    pub max_output_tokens: Option<(u64, &'static str)>,
    /// **Whether the backend computes a sampled pick on the device** (ABI 45 group 42 declared):
    /// `false` where the group is absent and every pick is computed on the host, by the same
    /// definition, from the row that crossed.
    pub sampled_rows: bool,
}

/// The reasoning effort a chat template defaults to when the request names none: the word in
/// `reasoning_effort|default('…')`, if it is one of the known efforts.
#[must_use]
pub(crate) fn template_effort_default(template: &str) -> Option<&'static str> {
    template
        .match_indices("reasoning_effort")
        .find_map(|(at, name)| {
            let rest = template[at + name.len()..]
                .trim_start()
                .strip_prefix('|')?
                .trim_start();
            let rest = rest
                .strip_prefix("default")?
                .trim_start()
                .strip_prefix('(')?
                .trim_start();
            let quote = rest.chars().next().filter(|c| *c == '\'' || *c == '"')?;
            let word: String = rest[1..].chars().take_while(|c| *c != quote).collect();
            ["minimal", "low", "medium", "high", "xhigh", "max"]
                .into_iter()
                .find(|known| *known == word)
        })
}

/// The reasoning markers a chat template source clearly declares: both `<think>` and `</think>`
/// spelled in it, Nano's `[THINK]` and `[/THINK]`, Gemma's thought channel (`tenta_serving::REASONING_SPEC_GEMMA`), or Muse Glimmer's channels (its thinking message's header written whole after the assistant's
/// `<|start|>`, `tenta_serving::REASONING_SPEC_MUSE_GLIMMER`), else none. A pair merely present in a vocabulary is
/// not a declaration.
#[must_use]
pub(crate) fn reasoning_markers_of(template: &str) -> Option<&'static str> {
    if template.contains(&format!(
        "<|start|>assistant {}",
        tenta_serving::MUSE_GLIMMER_THINKING_HEADER
    )) {
        return Some(tenta_serving::REASONING_SPEC_MUSE_GLIMMER);
    }
    if template.contains(tenta_serving::GEMMA_THINKING_OPENER.trim_end()) {
        return Some(tenta_serving::REASONING_SPEC_GEMMA);
    }
    if template.contains("[THINK]") && template.contains("[/THINK]") {
        return Some("[THINK],[/THINK]");
    }
    (template.contains("<think>") && template.contains("</think>")).then_some("<think>,</think>")
}

/// **The encoder port this composition installed**: the refusal, or the executor's encode word.
#[derive(Debug)]
enum ServedEncoder {
    Refused(NoEncoderModel),
    Executor(tenta_serving::encoder_model::ExecutorEncoderModel),
}

impl ServedEncoder {
    /// Lends the encoder the seats a driver found free; the refusal holds no seat.
    fn on_seats(&mut self, slots: &[tenta_serving::RequestSlotId]) {
        if let Self::Executor(encoder) = self {
            encoder.on_seats(slots);
        }
    }
}

impl EncoderModel for ServedEncoder {
    fn encode_and_pool(&mut self, tokens: &[u32]) -> ServingResult<Vec<f32>> {
        match self {
            Self::Refused(refused) => refused.encode_and_pool(tokens),
            Self::Executor(encoder) => encoder.encode_and_pool(tokens),
        }
    }

    fn score(&mut self, tokens: &[u32]) -> ServingResult<f32> {
        match self {
            Self::Refused(refused) => refused.score(tokens),
            Self::Executor(encoder) => encoder.score(tokens),
        }
    }

    // **The many-input forms are delegated too**: the executor's port sends every input of a
    // request through one call of the encode word, which a backend may run in one pass (varlen,
    // TF-P02-079 step 5). Left to the trait's default, they would run one input a call.
    fn encode_and_pool_many(&mut self, inputs: &[&[u32]]) -> ServingResult<Vec<Vec<f32>>> {
        match self {
            Self::Refused(refused) => refused.encode_and_pool_many(inputs),
            Self::Executor(encoder) => encoder.encode_and_pool_many(inputs),
        }
    }

    fn score_many(&mut self, inputs: &[&[u32]]) -> ServingResult<Vec<f32>> {
        match self {
            Self::Refused(refused) => refused.score_many(inputs),
            Self::Executor(encoder) => encoder.score_many(inputs),
        }
    }

    fn score_listwise(&mut self, prompt: &[u32], markers: &[usize]) -> ServingResult<Vec<f32>> {
        match self {
            Self::Refused(refused) => refused.score_listwise(prompt, markers),
            Self::Executor(encoder) => encoder.score_listwise(prompt, markers),
        }
    }

    fn score_selection(&self) -> Vec<u32> {
        match self {
            Self::Refused(refused) => refused.score_selection(),
            Self::Executor(encoder) => encoder.score_selection(),
        }
    }

    fn current_versions(&self) -> ServingResult<PinnedVersions> {
        match self {
            Self::Refused(refused) => refused.current_versions(),
            Self::Executor(encoder) => encoder.current_versions(),
        }
    }
}

/// The embedding result cache of a deployment that serves no embeddings.
///
/// It holds nothing and answers nothing, which is honest: publishing into it would build a cache
/// whose entries no lookup can ever reach, and that is a memory leak wearing a cache's name.
#[derive(Debug, Default)]
pub struct NoResultCache;

impl EmbeddingResultCache for NoResultCache {
    fn lookup(&self, _key: &ContentHash) -> Option<Vec<f32>> {
        None
    }

    fn publish(&mut self, _key: &ContentHash, _pooled: &[f32]) {}
}

/// The audit sink of a local run: it counts decisions and holds none of them.
///
/// `AuditRecord` carries no credential material by construction — `PresentedCredential` has no
/// public rendering — so what is dropped here is not a secret, it is a record nobody reads. A
/// deployment writes them somewhere; a one-shot CLI reports how many there were.
#[derive(Debug, Default)]
pub struct CountingAudit {
    allowed: usize,
    denied: usize,
}

impl CountingAudit {
    #[must_use]
    pub const fn allowed(&self) -> usize {
        self.allowed
    }

    #[must_use]
    pub const fn denied(&self) -> usize {
        self.denied
    }
}

impl AuditSink for CountingAudit {
    fn write(&mut self, record: tenta_serving::AuditRecord) {
        if record.was_allowed() {
            self.allowed += 1;
        } else {
            self.denied += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// The configuration
// ---------------------------------------------------------------------------

/// Which framing step 5 adds, as chapter 40 declares it for this run.
///
/// The `--framing` argument writes the model level of the hierarchy. There is **no default**: a run
/// that names none and whose prompt is text is refused, because `qwen38-27b-Q4_K_M.gguf` declares no
/// end-of-sequence framing and `AddedTokens::AsModelDeclares` refuses on it — so a default here
/// would be the guess `evidence/TF-P02-024/routed-out.md` §11 refused to make.
///
/// A token-identifier prompt is a different case and it is written as one: the identifiers *are*
/// the prompt, nothing is being tokenized, and the value the hierarchy carries is
/// [`PromptFraming::NoneAdded`] with `--prompt` named as its source.
#[derive(Clone, Copy, Debug)]
pub struct DeclaredFraming {
    framing: PromptFraming,
    provenance_is_argument: bool,
}

impl DeclaredFraming {
    /// The framing a token-identifier prompt carries: none, because nothing is being framed.
    #[must_use]
    pub const fn of_token_identifiers() -> Self {
        Self {
            framing: PromptFraming::NoneAdded,
            provenance_is_argument: false,
        }
    }

    /// The framing an operator named on the command line.
    pub fn named(word: &str) -> Result<Self, String> {
        let framing = PromptFraming::ALL
            .iter()
            .copied()
            .find(|candidate| candidate.as_str() == word)
            .ok_or_else(|| {
                let known: Vec<&str> = PromptFraming::ALL
                    .iter()
                    .map(|framing| framing.as_str())
                    .collect();
                format!(
                    "--framing takes one of {}, and has no default",
                    known.join(", ")
                )
            })?;
        Ok(Self {
            framing,
            provenance_is_argument: true,
        })
    }

    #[must_use]
    pub const fn framing(self) -> PromptFraming {
        self.framing
    }

    /// Where this value came from, as chapter 40 records a source.
    ///
    /// **Both arms were wrong words and `ADR-0007` is what supplies the right ones.** Neither
    /// value has ever come from a request body or from an environment variable: one is written
    /// after `--framing` on the command line, the other is decided by the *shape* of what was
    /// written after `--prompt`. The line an operator read said
    /// `source=environment --prompt (token identifiers)`, which names an artefact this process
    /// never opened — `std::env::var("--prompt (token identifiers)")` cannot succeed, and
    /// `every_provenance_this_binary_prints_is_one_it_can_produce_the_evidence_for` now asserts
    /// exactly that of every `Environment` claim this composition makes.
    fn provenance(self) -> ConfigProvenance {
        if self.provenance_is_argument {
            ConfigProvenance::CommandLine {
                argument: "--framing".to_owned(),
            }
        } else {
            ConfigProvenance::CommandLine {
                argument: "--prompt".to_owned(),
            }
        }
    }
}

/// Where step 4 takes the shape of the prompt from, as an operator declared it for this run.
///
/// **A second declaration beside [`DeclaredFraming`], and deliberately not the same one.** Step 4
/// decides the *text* the model reads — which markers open a turn, whether there is an assistant
/// header at the end. Step 5 decides which *framing tokens the tokenizer adds around whatever text
/// it was given*. They answer different questions about different steps, and the tree already has
/// the sentence that separates them: `AdmittedModel::encoder_without_framing` exists "for the case
/// where the framing is already in the text — a rendered chat template writes the model's markers
/// itself".
///
/// So `--framing as-model-declares` does **not** mean "use the model's chat template", and it was
/// never going to be made to: one ordinal cannot carry two independent decisions, which is the same
/// reason `AddedTokens::ResolvingUndeclared` is not a `PromptFraming` variant. What the two do have
/// is a contradiction the build can see, and [`Self::against`] refuses it — see there.
///
/// There is **no default**, for the reason chapter 40 gives and `--framing` already obeys: a
/// deployment that has not said what shape the prompt has is a deployment where somebody else
/// chooses it, and the model is the one thing that cannot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeclaredChatTemplate {
    /// The template the model file declares under `tokenizer.chat_template`, evaluated in
    /// `tenta-templates`' sandbox.
    AsModelDeclares,
    /// **Chosen by the model's kind when nothing was written** (`tenta serve` with none of
    /// `--framing`, `--chat-template`, `--reasoning`): the file's own template for a text model
    /// whose file declares one, none for an encoder or a file with no template. Not a word an
    /// operator can write; it is not in [`Self::ALL`].
    Detected,
    /// No template: the turns' content is the prompt, exactly as it was written.
    ///
    /// Not a fallback and not a guess about the model — a declaration that the caller's text *is*
    /// the prompt. It is what a token-identifier run needs, what the exact-tokenization probes of
    /// `evidence/TF-P02-CORRECTNESS/` need, and what a caller who renders its own template needs.
    None,
}

impl DeclaredChatTemplate {
    /// Every source this build has, in the order the reference lists them.
    pub const ALL: &'static [Self] = &[Self::AsModelDeclares, Self::None];

    /// The word this source is written and reported as.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AsModelDeclares => "as-model-declares",
            Self::Detected => "detected",
            Self::None => "none",
        }
    }

    /// The source an operator named on the command line, refusing an unknown spelling.
    pub fn named(word: &str) -> Result<Self, String> {
        Self::ALL
            .iter()
            .copied()
            .find(|candidate| candidate.as_str() == word)
            .ok_or_else(|| {
                let known: Vec<&str> = Self::ALL.iter().map(|source| source.as_str()).collect();
                format!(
                    "--chat-template takes one of {}, and has no default",
                    known.join(", ")
                )
            })
    }

    /// This source checked against the framing step 5 was told to add.
    ///
    /// **The one combination that is refused, and why it is a refusal rather than a precedence
    /// rule.** A model-declared template writes the model's own framing into the text: Bielik's
    /// opens with `{{bos_token}}` and closes every turn with `<|im_end|>`. `as-model-declares`
    /// framing then asks the tokenizer to add the model's declared framing *again*, around text
    /// that already carries it. Two begin-of-sequence tokens is a prompt no model was trained on,
    /// and the two flags would each be truthfully reporting that they did what they were told.
    ///
    /// Picking a winner would be worse than refusing: whichever of the two lost, an operator would
    /// have written a value that was read and discarded, which is the "accepted and ignored" this
    /// tree hunts. So the pairing is named and refused, and the message says which of the two to
    /// change.
    pub fn against(self, framing: PromptFraming) -> Result<Self, String> {
        match (self, framing) {
            (Self::AsModelDeclares, PromptFraming::AsModelDeclares) => Err(
                "--chat-template as-model-declares already writes the model's own framing into \
                 the prompt text, so --framing as-model-declares would add it a second time; \
                 write --framing none-added"
                    .to_owned(),
            ),
            _ => Ok(self),
        }
    }
}

/// The model file's own sampling numbers a request can take as its defaults, in the units of the configuration: a
/// number out of a sampler's range is left out, never clamped.
struct FileSampling {
    temperature_milli: Option<u64>,
    top_p_milli: Option<u64>,
    /// **The model's declared top-k is the default bound** (owner decision of 2026-11-10): a whole number from one to
    /// `TOP_K_MOST`; zero, or anything past it, sets none.
    top_k: Option<u64>,
}

impl FileSampling {
    fn of(declared: &tenta_serving::DeclaredSampling) -> Self {
        let milli = |value: f64| (value * 1000.0).round() as u64;
        Self {
            temperature_milli: declared
                .temperature
                .filter(|t| t.is_finite() && (0.0..=2.0).contains(t))
                .map(milli),
            top_p_milli: declared.top_p.filter(|p| *p > 0.0 && *p <= 1.0).map(milli),
            top_k: declared
                .top_k
                .filter(|k| (1..=tenta_serving::wire::TOP_K_MOST).contains(k)),
        }
    }
}

/// The three hierarchies this binary answers a request under.
///
/// Every value carries a source. **`max-tokens` and `context-window-tokens` are deliberately not
/// here**: they come from the run itself, so they enter as *request overrides* on the
/// `ServingRequest` and the entry installs them as the strongest model level — the same road an
/// HTTP body's `max_tokens` takes. A binary that wrote them into a level of its own would be
/// answering its own request through a second door. A request that names no `max_tokens` is
/// answered by the entry with the ceiling below, clamped by the free window.
fn configuration(
    framing: DeclaredFraming,
    seats: u64,
    max_output_tokens: u64,
    sampling: &tenta_serving::DeclaredSampling,
) -> ServingResult<ServingConfiguration> {
    // The model file's own sampling defaults, when it declares them and they are in range, sit at
    // the concrete-model level: above the compiled defaults, below any request body.
    let mut concrete = LevelDraft::at(ModelLevel::ConcreteModel).set(
        ConfigKey::PromptFramingOrdinal,
        ordinal_of(framing.framing()),
        framing.provenance(),
    );
    let file = FileSampling::of(sampling);
    if let Some(temperature) = file.temperature_milli {
        concrete = concrete.set(
            ConfigKey::TemperatureMilli,
            temperature,
            ConfigProvenance::File {
                path: "the model file's general.sampling.temp".to_owned(),
            },
        );
    }
    if let Some(top_k) = file.top_k {
        concrete = concrete.set(
            ConfigKey::TopK,
            top_k,
            ConfigProvenance::File {
                path: "the model file's general.sampling.top_k".to_owned(),
            },
        );
    }
    if let Some(top_p) = file.top_p_milli {
        concrete = concrete.set(
            ConfigKey::TopPMilli,
            top_p,
            ConfigProvenance::File {
                path: "the model file's general.sampling.top_p".to_owned(),
            },
        );
    }
    // No temperature is written here: one that neither the request nor the model's file names is the entry's to answer
    // (`tenta_serving::sampling::unnamed_temperature_milli`), the one place that default is written.
    let model = Hierarchy::of(vec![
        LevelDraft::at(ModelLevel::GlobalGenerationDefaults)
            .set(
                ConfigKey::TopPMilli,
                1000,
                ConfigProvenance::CompiledDefault,
            )
            .set(ConfigKey::TopK, 0, ConfigProvenance::CompiledDefault)
            .seal()?,
        concrete.seal()?,
    ]);
    let hardware = Hierarchy::of(vec![
        LevelDraft::at(HardwareLevel::GlobalRuntimeDefaults)
            .set(
                ConfigKey::MaxConcurrentRequests,
                // The runtime's own floor: serve one request unless something says otherwise. It
                // is a compiled default because that is what it is — a decision of this binary,
                // not a reading of any device — and the concrete-device level below is where the
                // device gets to say otherwise. The pair is the same shape `prefill-chunk-tokens`
                // already has, and chapter 40's hierarchy is what resolves between them.
                1,
                ConfigProvenance::CompiledDefault,
            )
            .set(
                ConfigKey::DeviceBudgetUnits,
                1,
                ConfigProvenance::CompiledDefault,
            )
            .set(
                ConfigKey::PrefillChunkTokens,
                64,
                ConfigProvenance::CompiledDefault,
            )
            .seal()?,
        LevelDraft::at(HardwareLevel::ConcreteDevice)
            .set(
                ConfigKey::MaxConcurrentRequests,
                // **Not a literal any more, and this line is the repair.** This key printed
                // `value=1 status=unchecked` on every `tenta run` from the day the hierarchy was
                // written: a one that no line of code read, that no capability bounded and that no
                // limit crossed. It is now the upper bound of
                // `ExecutionConcurrencyCapabilities::request_slots` — the field `tenta-device`
                // calls the only source of truth about concurrency — read off the backend this
                // binary composes, and the capability verifier below is bound to the same field.
                //
                // It is `--seats` on a Bielik server — the number of regions
                // `DenseEngine::open_with_cache` cut the key and value cache into — and one everywhere
                // else, including on the Qwen engine, which holds one region and says so. The value
                // arrives as an argument rather than being read here, because what a *composition*
                // declared is a property of the executor it holds and not of this module.
                seats,
                // **`ADR-0007`: a device declaration, which is not an autotune record.** This read
                // `ValidatedAutotune` and printed `source=autotune record
                // ExecutionConcurrencyCapabilities::request_slots, as the backend declares it` — a
                // sentence that contradicts itself out loud, since "as the backend declares it" is
                // precisely what an autotune record is not. Nothing measured this seat count;
                // `declared_seats` asks the executor and the executor answers. That is worth
                // saying and it is worth not overstating.
                ConfigProvenance::DeviceDeclaration {
                    capability: "ExecutionConcurrencyCapabilities::request_slots".to_owned(),
                },
            )
            .set(
                ConfigKey::PrefillChunkTokens,
                chunk_tokens_per_prefill_chunk(),
                // The load held the backend's reported pass (ABI 19) equal to this constant before
                // the model was loaded (`plugin_session::admit_backend_pass`).
                //
                // **`ADR-0007`: a compiled constant, which is not an autotune record either.**
                // `CHUNK_TOKENS` is `pub const CHUNK_TOKENS: usize = 256` in
                // `runtime/backends/amd/src/kernels/chunk.rs`. `tenta-autotune` is not in this
                // binary's manifest closure and never has been, so there is no record, nothing was
                // measured and nothing passed validation. The old line was self-refuting on the
                // level too: chapter 40 places autotune records at `validated autotune data`,
                // one level *above* the `concrete device` level this value is declared at, so an
                // operator reading `level=concrete device source=autotune record` was being shown
                // a record filed under the wrong level of the very chapter it cites.
                ConfigProvenance::CompiledConstant {
                    symbol: crate::backend::CHUNK_TOKENS_SYMBOL.to_owned(),
                },
            )
            .seal()?,
    ]);
    let state = Hierarchy::of(vec![
        LevelDraft::at(StateLevel::GlobalSafeEncodingDefaults)
            .set(
                ConfigKey::StepDurabilityOrdinal,
                0,
                ConfigProvenance::CompiledDefault,
            )
            .set(
                ConfigKey::StateBlockBytes,
                1024,
                ConfigProvenance::CompiledDefault,
            )
            .set(
                ConfigKey::MemoryReservationBytes,
                4096,
                ConfigProvenance::CompiledDefault,
            )
            .seal()?,
    ]);
    // What the device admits, and what no override may cross whatever the device admits. The
    // context window's bound is what the engine's cache actually holds.
    let verifier = CapabilityVerifier::new()
        .admits(ConfigKey::MaxTokens, max_output_tokens)
        .admits(ConfigKey::ContextWindowTokens, 131_072)
        // The seat count the backend declared. This is what turns `status=unchecked` into a
        // checked status for this key: `Hierarchy::resolve` reports `Unchecked` when neither a
        // capability nor a limit covers a value, and that was the true answer while nothing here
        // bounded it.
        .admits(ConfigKey::MaxConcurrentRequests, seats)
        // The widest chunk the gfx1201 kernels have code for. The bound and the declared value are
        // the same constant today, so this comparison cannot fail on today's composition — and it
        // is still the bound the key needs, because the five hardware levels *above*
        // `global runtime defaults` are where a file, a device profile or an autotune record would
        // write a wider chunk, and that is the write this refuses. `prefill_chunk_wider_than_the\
        // _kernels_is_refused` crosses it from one of those levels rather than leaving the claim
        // to this comment.
        .admits(
            ConfigKey::PrefillChunkTokens,
            chunk_tokens_per_prefill_chunk(),
        );
    let limits = HardSecurityLimits::new()
        .at_most(ConfigKey::MaxTokens, max_output_tokens)
        // The bound this deployment will not cross *whatever* a backend declares. A verifier says
        // "the device cannot do more than this"; a hard limit says "we will not, even on a device
        // that could", and chapter 40 names both. It is deliberately above what any backend in this
        // tree declares, so today it binds nothing and constrains a future one.
        .at_most(
            ConfigKey::MaxConcurrentRequests,
            MAX_SEATS_THIS_DEPLOYMENT_ALLOWS,
        )
        // what the request's own shape admits: a client's 1.5 is drawn, not refused
        .at_most(
            ConfigKey::TemperatureMilli,
            tenta_serving::wire::TEMPERATURE_MILLI_MOST,
        )
        .at_most(ConfigKey::TopPMilli, 1000)
        .at_most(ConfigKey::TopK, tenta_serving::wire::TOP_K_MOST)
        .at_most(ConfigKey::ContextWindowTokens, 131_072)
        .at_most(ConfigKey::MemoryReservationBytes, 1 << 30)
        .at_most(ConfigKey::StepDurabilityOrdinal, 2)
        .at_most(
            ConfigKey::PromptFramingOrdinal,
            u64::try_from(PromptFraming::ALL.len().saturating_sub(1)).unwrap_or(0),
        );
    Ok(ServingConfiguration::new(
        model, hardware, state, verifier, limits,
    ))
}

/// The ordinal a framing is written as. The index into `PromptFraming::ALL`, and nothing else.
fn ordinal_of(framing: PromptFraming) -> u64 {
    PromptFraming::ALL
        .iter()
        .position(|candidate| *candidate == framing)
        .and_then(|index| u64::try_from(index).ok())
        .unwrap_or(u64::MAX)
}

// ---------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------

/// Where the secure time this run is authorised against came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecureTimeSource {
    /// The host's own wall clock, which for a one-shot local process is what the operator who
    /// started it provisioned. A deployment with a real secure time source installs one and this
    /// answer stops being reachable there.
    HostWallClock,
}

impl SecureTimeSource {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostWallClock => "host-wall-clock",
        }
    }
}

/// The clock this run is authorised against, and where it came from.
pub fn secure_clock() -> io::Result<(ProvisionedClock, SecureTimeSource, u64)> {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| io::Error::other("the host clock is before the epoch"))?
        .as_secs();
    Ok((
        ProvisionedClock::at(SecureTimestamp::from_seconds(seconds)),
        SecureTimeSource::HostWallClock,
        seconds,
    ))
}

/// What one served request left behind, for the caller that has to print it.
#[derive(Debug)]
pub struct Served {
    pub answer: ServingAnswer,
    pub delivered: String,
    /// The thinking half of the answer, as the transport divided it. Empty when nothing declared a
    /// reasoning span, which is the ordinary case.
    pub reasoning: String,
    pub audit_allowed: usize,
    pub audit_denied: usize,
    pub secure_time: SecureTimeSource,
    pub program: Selection,
    /// The largest logit of each step's row **before** any transform ran, with the token that
    /// carried it.
    ///
    /// What the probe compares against: it is read from the row this host was given, and this path
    /// has no access to the device's own scan at all.
    pub row_peaks: Vec<(u64, u32, f32)>,
    /// Which of chapter 21's two programs the **core** installed for this request: `greedy` or
    /// `sampled`.
    ///
    /// Separate from `program`, which is this binary's probe declaration, and read from the value
    /// that actually ran rather than from the configuration that asked for it. A run reporting a
    /// frozen answer has to be able to say that it took an argmax and drew nothing, and until this
    /// field existed no line of the raw output said so — there was only one program and the reader
    /// had to know that.
    pub sampling_program: &'static str,
    /// The shape this request required of its answer: `text` when it required none.
    ///
    /// Read from the running constraint rather than from the request, for the same reason
    /// `sampling_program` is: a run has to be able to say what actually constrained it. A
    /// declaration the composition could not compile never reaches here — it is a refusal.
    pub response_format: &'static str,
    /// What prompt-lookup speculation did for this answer, or `None` when it was off (TF-P02-021).
    pub speculation: Option<tenta_serving::execute::SpeculationCounts>,
}

/// **The prompt phase of one `bench` pass**, read off its answers as `serve`'s clients would see
/// it: the clients of a pass are seated together, so its tokens are the seats' sums and its walls
/// the slowest seat's (with one client, the pass's own figures).
///
/// The wall is the **time to first token** (ADR-0005 point 2: from the request's seating to its
/// first fragment, [`tenta_serving::EmissionTimeline::time_to_first_token`]), the one definition
/// `serve`'s requests are measured by, and the rate is over the tokens the pass actually
/// prefilled, never the whole prompt: a pass that attached a cached prefix wrote only the rest, so
/// a rate over the whole prompt would be a rate about work nobody did (found 2026-11-12, when a pass
/// reusing 256 tokens of 512 reported 0.02 ms and seven million tokens a second).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BenchPrompt {
    pub(crate) prompt_tokens: usize,
    pub(crate) prefilled_tokens: usize,
    pub(crate) reused_tokens: usize,
    pub(crate) time_to_first_token: Duration,
    /// The prefill span (first chunk to the commit of the last, [`ServingAnswer::prefill_wall`]):
    /// inside the time to first token, without the tokenization, the admission, the prefix attach
    /// and the round that commits the first token.
    pub(crate) prefill_span: Duration,
}

impl BenchPrompt {
    /// The prompt phase of the pass whose clients answered `all`.
    ///
    /// # Errors
    ///
    /// A pass with no answer, or one whose seat emitted no fragment: it has no time to first token,
    /// and a number put in its place would be another quantity.
    pub(crate) fn of_pass(all: &[Served]) -> io::Result<Self> {
        if all.is_empty() {
            return Err(io::Error::other("a bench pass answered no client"));
        }
        let mut time_to_first_token = Duration::ZERO;
        for client in all {
            let first = client
                .answer
                .timeline()
                .time_to_first_token()
                .map_err(|_| {
                    io::Error::other(
                        "a bench pass emitted no fragment, so it has no time to first token",
                    )
                })?;
            time_to_first_token = time_to_first_token.max(first);
        }
        Ok(Self {
            prompt_tokens: all.iter().map(|client| client.answer.prompt_tokens()).sum(),
            prefilled_tokens: all
                .iter()
                .map(|client| client.answer.prefilled_tokens())
                .sum(),
            reused_tokens: all
                .iter()
                .map(|client| client.answer.reused_prefix_tokens())
                .sum(),
            time_to_first_token,
            prefill_span: all
                .iter()
                .map(|client| client.answer.prefill_wall())
                .max()
                .unwrap_or_default(),
        })
    }

    /// Whether any seat of the pass attached a prefix or found its seat warm.
    pub(crate) const fn reused(&self) -> bool {
        self.reused_tokens > 0
    }

    /// The prompt rate: tokens prefilled over the time to first token.
    pub(crate) fn prefilled_tokens_per_second(&self) -> f64 {
        self.prefilled_tokens as f64 / self.time_to_first_token.as_secs_f64()
    }
}

/// **The fastest counted pass of each kind**, cold (it prefilled its whole prompt) and reusing
/// (it attached a prefix): `bench` reports both, each on its own line named by its kind, so a cold
/// prompt rate is never taken from a pass that reused and a reusing pass still says how long its
/// client waited for the rest. The fastest is the pass with the least time to first token.
#[derive(Debug, Default)]
pub(crate) struct BenchPromptReport {
    cold: Option<BenchPrompt>,
    reusing: Option<BenchPrompt>,
    cold_passes: usize,
    reusing_passes: usize,
}

impl BenchPromptReport {
    pub(crate) fn observe(&mut self, pass: BenchPrompt) {
        let (best, count) = if pass.reused() {
            (&mut self.reusing, &mut self.reusing_passes)
        } else {
            (&mut self.cold, &mut self.cold_passes)
        };
        *count += 1;
        if best.is_none_or(|held| pass.time_to_first_token < held.time_to_first_token) {
            *best = Some(pass);
        }
    }

    #[cfg(test)]
    pub(crate) const fn cold(&self) -> Option<BenchPrompt> {
        self.cold
    }

    #[cfg(test)]
    pub(crate) const fn reusing(&self) -> Option<BenchPrompt> {
        self.reusing
    }

    /// `(cold, reusing)` counted passes.
    pub(crate) const fn passes(&self) -> (usize, usize) {
        (self.cold_passes, self.reusing_passes)
    }

    /// The prompt lines `bench` prints, the cold pass's first.
    pub(crate) fn lines(&self, next_token: u32) -> Vec<String> {
        [
            ("cold", self.cold, self.cold_passes),
            ("reusing", self.reusing, self.reusing_passes),
        ]
        .into_iter()
        .filter_map(|(kind, best, passes)| {
            best.map(|best| {
                format!(
                    "tenta bench pass_kind={kind} passes={passes} prompt_tokens={} \
                     prefilled_tokens={} reused_prefix_tokens={} next_token={next_token} \
                     time_to_first_token_ms={:.3} prefill_span_ms={:.3} \
                     prefilled_tokens_per_second={:.1} \
                     rate=prefilled-tokens-over-time-to-first-token",
                    best.prompt_tokens,
                    best.prefilled_tokens,
                    best.reused_tokens,
                    best.time_to_first_token.as_secs_f64() * 1.0e3,
                    best.prefill_span.as_secs_f64() * 1.0e3,
                    best.prefilled_tokens_per_second(),
                )
            })
        })
        .collect()
    }
}

/// The whole prompt as the one string step 4 renders and step 5 parses.
fn prompt_as_identifiers(tokens: &[usize]) -> String {
    let mut text = String::new();
    for (index, token) in tokens.iter().enumerate() {
        if index > 0 {
            text.push(',');
        }
        text.push_str(&token.to_string());
    }
    text
}

/// **The window a composition answers inside: the served one, held to what the model's workspace
/// serves** (TF-P02-079 review MEDIUM-1). `served` is the backend's report, zero for no bound; a
/// report wider than the window narrows nothing, so a causal model — whose workspace serves the
/// window it was cut for, which the pool's rule only ever narrows — keeps its window exactly.
pub(crate) fn narrowed_to_workspace(window: usize, served: u64) -> usize {
    match usize::try_from(served) {
        Ok(0) => window,
        Ok(served) => window.min(served),
        Err(_) => window,
    }
}

/// One resident model behind the core's ports, served **more than once**.
///
/// `ADR-0003` defines a cell as thirty passes of the serving path — twenty declared warm-up and
/// ten counted — and every one of them has to be a full pass through `ServingEntry::serve`. That
/// is why this type exists: the model, its pinned versions, the ports and the executor are built
/// once and each pass builds a fresh entry, a fresh governor, a fresh driver and a fresh transport
/// around them, which is exactly what one request costs and no more.
///
/// **The serving runtime is resident too** ([`PassRuntime`]): the seats' residency and the prefix
/// cache's tree live as long as the composition, as they live as long as `serve`'s server. A
/// runtime built a pass dropped the tree that indexed what its pass published, while the device
/// kept the published blocks: the next pass could neither attach them nor give them back, and on a
/// pool cut for one prompt (`bench --prompt 512`, Qwen 3.8 27B) the counted pass was refused room
/// that stood in the warm-up's cached prefix (TF-P02-120b).
///
/// It is **not** a second measurement path. Every pass goes through [`serve_through_entry`], the
/// same call `tenta run` makes; what is shared between passes is the resident model and its
/// runtime, as two requests of one server share them.
pub struct ResidentServing {
    ports: ServingPorts,
    executor: tenta_serving::SharedExecutor,
    versions: PinnedVersions,
    /// **The window this composition answers inside**, and the one a host over it reads. It was a
    /// second argument to `ServingHost::bound` beside the one `over` was given, both callers passed
    /// the declared window there, and a server whose pool narrowed its window advertised and bounded
    /// its body by the declared one — the first run with a narrowed window showed it on the card.
    context_window: usize,
    max_output_tokens: MaxOutputTokens,
    /// **The GPU target this composition runs on** (`gfx1201`, `sm_86`, ...), declared by the
    /// caller that knows the card; read by a replica group's admission (TF-P02-109), which refuses
    /// mixed targets. `None` for every composition that is not a replica of a group.
    target: Option<String>,
    /// **This model's pass rules** ([`crate::backend::pass_rules`], ADR-0069 step 6 S6-1a): the rows one batched
    /// prefill call may carry (zero: one chunk), whether its rounds mix (TF-P02-128), and its drafter's verify widths.
    rules: tenta_serving::concurrent::BackendRules,
    /// **The start-up line's words for whether this model's rounds mix and why** (`mixed_rounds=on|off ..`, and the
    /// packed-call rule's `pass_rule=` where the backend has one).
    mixed_line: String,
    /// **The runtime this composition's one-shot passes share** (`run`, `bench`, `gate`), built at
    /// the first pass. Declared before `_retained`, so the executor the runtime holds goes before
    /// the fronts it steps through.
    passes: PassRuntime,
    /// **What the executor needs kept alive**: the sealed model's typed fronts and the plugin
    /// registration. `None` only in the `cfg(test)` constructor, which is handed an executor
    /// somebody else owns. Declared after the executor, so it is dropped after it.
    _retained: Option<Box<dyn std::any::Any>>,
    /// **The vision tower's executor and what must outlive it** (TF-P02-136, `--mmproj`): paired
    /// with this composition's model by `attach_tower` when the serving runtime is built, and read
    /// for each request's images. Declared after the text model's own, so the tower is given back
    /// after the model that reads it. `None` for a model served without one.
    tower: Option<(tenta_serving::SharedExecutor, Box<dyn std::any::Any>)>,
    /// **What this model's start-up lines said of it** (`tenta placement`, `tenta weight_tiers`,
    /// the drafter and span lines, `tenta defaults`), from the values they were printed from, for
    /// `GET /v1/stats`; `None` for a composition whose start printed none (a test's).
    start: Option<tenta_serving::StartFigures>,
    /// Whether a call of this model that has not come back for ten minutes ends the server
    /// ([`crate::standstill::ends_a_stuck_call`]).
    ends_a_stuck_call: bool,
}

/// **The card an ABI-loaded model's steps run on**, attested when the executor is built and checked
/// afresh for every answer — `DeviceExecutor::attested_device`'s rule, written once because two
/// roads now build an `AdapterModelStepExecutor`: the serving composition and the device
/// instrument (ADR-0034 Stage 3, S6).
fn abi_attestation(
    backend: crate::backend::Backend,
) -> io::Result<tenta_serving::execute::AttestationProvider> {
    let device = attested_device(backend)?.device();
    Ok(Rc::new(move || {
        let attested = attested_device(backend).ok()?;
        (attested.device() == device).then_some(attested)
    }))
}

/// [`abi_attestation`] for a replica of a group loaded on card `ordinal` (ADR-0061 prerequisite
/// P1): attested against that card's context, by the same rule.
fn abi_attestation_on(
    backend: crate::backend::Backend,
    ordinal: u64,
) -> io::Result<tenta_serving::execute::AttestationProvider> {
    let attest = crate::backend::attested_device_on(backend, ordinal)?;
    let device = attest()?.device();
    Ok(Rc::new(move || {
        let attested = attest().ok()?;
        (attested.device() == device).then_some(attested)
    }))
}

/// **The adapter executor a diagnostic command drives directly**, with no serving composition
/// around it (ADR-0034 Stage 3, S6).
///
/// `gate-device`, `batch-device` and `quality` measure or score below the serving entry — that is
/// what their `-device` names and `Command::answers_requests` say — so they may not build a
/// [`ResidentServing`], and `crate::admits_a_serving_composition` refuses them if they try. They
/// still need an executor, and it is this one: the same `into_executor`, the same attestation, the
/// same observer, and **not** the entry. Nothing here opens a road into `ServingEntry::serve`;
/// [`serve_through_entry`] holds that guard itself, so an executor handed to it from one of these
/// commands is still refused.
///
/// The returned `Box` is what the executor's device resources hang from and is dropped after it.
pub(crate) fn diagnostic_executor(
    session: crate::plugin_session::PluginSession,
    seats: u32,
    versions: PinnedVersions,
) -> io::Result<(
    tenta_serving::execute::AdapterModelStepExecutor,
    Box<dyn std::any::Any>,
)> {
    attested_executor(
        session.telling(Rc::new(print_executor_event)),
        seats,
        versions,
    )
}

/// **A vision tower's executor**: [`diagnostic_executor`]'s, its events said as a tower's ([`tell_tower_event`]).
pub(crate) fn tower_executor(
    session: crate::plugin_session::PluginSession,
    seats: u32,
    versions: PinnedVersions,
) -> io::Result<(
    tenta_serving::execute::AdapterModelStepExecutor,
    Box<dyn std::any::Any>,
)> {
    attested_executor(session.telling(Rc::new(tell_tower_event)), seats, versions)
}

/// The executor of `session` with this binary's one attestation provider.
fn attested_executor(
    session: crate::plugin_session::PluginSession,
    seats: u32,
    versions: PinnedVersions,
) -> io::Result<(
    tenta_serving::execute::AdapterModelStepExecutor,
    Box<dyn std::any::Any>,
)> {
    let attestation = abi_attestation(session.chosen_backend())?;
    session.into_executor(declarations_for(seats)?, versions, Some(attestation))
}

impl ResidentServing {
    /// **Everything a composition needs before its executor, which is all of it but one line.**
    ///
    /// There were two constructors here, one per engine, standing character for character apart
    /// from the executor they built; `TF-P02-055` step six part two made them one body, and
    /// ADR-0034 Stage 3 S8 deleted the second engine road altogether. What is left is this, and
    /// the one constructor below it.
    fn assembled(
        model_handle: &Rc<tenta_serving::model::AdmittedModel>,
        vocabulary: usize,
        context_window: usize,
        framing: DeclaredFraming,
        chat_template: DeclaredChatTemplate,
        encoder_role: Option<tenta_catalog::EncoderRole>,
        session: &crate::plugin_session::PluginSession,
    ) -> io::Result<(ServingPorts, PinnedVersions)> {
        let vocabulary = u32::try_from(vocabulary).unwrap_or(u32::MAX);
        // **Recorded against what the model is composed as** (ABI 24 group 26): a tensor group's
        // pins carry its composition, so the ports and the executor hold the same pins and nothing
        // keyed by them mixes two compositions; one card's are what admission pinned
        let versions = session.composed_versions(
            &model_handle
                .pinned_versions(context_window)
                .map_err(refusal_as_io)?,
        )?;
        let ports = ServingPorts::over(
            model_handle,
            vocabulary,
            versions.clone(),
            framing.framing(),
            chat_template,
            encoder_role,
        )?;
        Ok((ports, versions))
    }

    /// **One resident model behind the ports.**
    ///
    /// Two constructors stood here, one per engine, character for character apart from the
    /// executor they built; `TF-P02-055` step six made the executor one too, so this is one
    /// constructor. ADR-0034 Stage 3 S8 deleted the second substrate it briefly took, so the
    /// model it is handed is a model sealed through the plugin ABI and there is no other kind.
    pub fn over(
        session: crate::plugin_session::PluginSession,
        context_window: usize,
        framing: DeclaredFraming,
        chat_template: DeclaredChatTemplate,
        encoder_role: Option<tenta_catalog::EncoderRole>,
    ) -> io::Result<Self> {
        // **The leading member of a server across processes** (ADR-0049 slice S24-13b): its every
        // word that changes a seat or runs a pass is stated to the other members first
        let mut session = session;
        let start = session.start_figures().cloned();
        let leading = session.take_leading_words();
        // **The vision tower loaded beside the model** (TF-P02-136), made an executor of its own
        // below, after the model's.
        let tower = session.take_tower();
        let session_seats = session.seats();
        let model = session.model_handle()?;
        let model_shape = session.model_shape()?;
        // **Never wider than the workspace serves** (TF-P02-079 review MEDIUM-1). The window the
        // pool's rule gave is positions for a prompt and its padding; a bidirectional encoder's
        // backend reads an input in one pass and reports that pass as its workspace's window. The
        // smaller of the two is the window this composition pins, advertises at start-up
        // (`context_window=`) and holds every encoder input to before the encode word, so a client
        // is refused by name and with the bound rather than by the word's bare `INVALID`.
        let context_window = narrowed_to_workspace(context_window, session.workspace_window()?);
        // **A model whose tensor group compresses its exchange shapes no verify pass wider than
        // the backend compresses** (`batch-invariance-20261023`, fix 1), read off the sealed
        // model's effective plan (ABI 22).
        let widest_verify_pass = crate::precision::widest_verify_pass(&session)?;
        let (ports, versions) = Self::assembled(
            &model,
            session.vocabulary() as usize,
            context_window,
            framing,
            chat_template,
            encoder_role,
            &session,
        )?;
        // **The chokepoint, and it is here rather than at the call sites because the call sites are
        // several.** Every road into the entry builds an executor and this is the constructor of
        // one; `serve_through_entry` holds the same guard itself, for the road that assembles the
        // parts by hand.
        crate::admits_a_serving_composition()?;
        let chosen = session.chosen_backend();
        // which verify width table the attached drafter reads, before the session becomes the executor
        let drafter_table = session.drafter_table();
        // **Whether the plan is exact in every part** (TF-P02-128), off the sealed model's
        // effective plan before the session becomes the executor. A plan that cannot be read
        // keeps today's round rather than refusing the start.
        let mixed_plan = session.precision_plan().map_or(
            crate::precision::ServedMixedPlan {
                exact_compute: false,
                prompt_bf16: false,
                kv_cache: "unread",
                offered_word: 0,
            },
            |plan| crate::precision::served_mixed_plan(plan.as_deref()),
        );
        // **One card** (TF-P02-128b review): a tensor group's composition names more than one rank,
        // and a composition that cannot be read is not taken for one card.
        let cards = session.composition().map_or(0, |composition| {
            composition.map_or(1, |composition| composition.ranks)
        });
        // **the stages of a span by layers** (group 23): stage ledgers answer up to the last stage; one card's model and a
        // tensor group (whose ranks answer theirs) count none
        let stages = if cards == 1 {
            1 + (1..tenta_serving::plugin::DEVICE_SPAN_MAX_STAGES as u32)
                .take_while(|stage| session.stage_ledger(*stage).is_ok())
                .count()
        } else {
            1
        };
        let attestation = match session.attested_card() {
            Some(card) => abi_attestation_on(chosen, card)?,
            None => abi_attestation(chosen)?,
        };
        // **The lines this binary prints for an executor's own events** (ADR-0034 Stage 3, S4).
        // The adapter executor is a library type and prints nothing; it hands the values to this
        // observer and [`print_executor_event`] writes the one spelling `.campaign` parses.
        let (executor, retained) = session
            .telling(Rc::new(print_executor_event))
            .into_executor(
                declarations_for(session_seats)?,
                versions.clone(),
                Some(attestation),
            )?;
        // **`--diagnostics gate-trace`** (ADR-0034 Stage 3, S6): the executor reports each step and
        // [`print_executor_event`] keeps the series, so a traced cell prints a trace with steps.
        let executor = executor.tracing_steps(step_trace_requested());
        let executor: tenta_serving::SharedExecutor = match leading {
            Some(words) => Rc::new(RefCell::new(
                tenta_serving::member_words::MirroredExecutor::new(executor, Box::new(words)),
            )),
            None => Rc::new(RefCell::new(executor)),
        };
        // **Mixed rounds, as this backend declares them for this model** (TF-P02-128). A leading
        // member's words mirror no mixed call, and its executor offers none.
        let (seats_rewind, drafter_attached, chunk_run) =
            executor
                .try_borrow()
                .map_or((false, true, false), |executor| {
                    (
                        executor.seats_rewind(),
                        executor.drafts(),
                        executor.runs_chunk_runs(),
                    )
                });
        // **The pass rules, built in one place** (ADR-0069 step 6 S6-1a): the driver reads its batched prefill call
        // and mixed rounds from them ([`seat_pool`]), the executor its drafter's verify widths and whether a mixed pass
        // feeds the drafter, here, before any request.
        let (mut rules, mut mixed_line) = crate::backend::pass_rules(
            chosen,
            crate::backend::PassFacts {
                seats_rewind,
                shape: &model_shape,
                cards,
                stages,
                plan: mixed_plan,
                drafter_attached,
                drafter_table,
                tower: tower.is_some(),
                chunk_run,
            },
        );
        mixed_line +=
            &crate::backend::span_rules(chosen, (stages, cards), &model_shape, &mut rules);
        if let Ok(mut executor) = executor.try_borrow_mut() {
            executor.set_pass_rules(&rules);
            // `W` of a pool of rings: the rows of one seat's prompt word, the chunk the configuration cuts and the
            // policy declared to the device (ADR-0069 amendment of 2026-12-05, decision 4)
            executor.set_prompt_word_rows(
                usize::try_from(chunk_tokens_per_prefill_chunk()).unwrap_or(usize::MAX),
            );
        }
        let mut ports = ports.shaping_verify_passes_to(widest_verify_pass);
        let tower = match tower {
            Some(tower) => {
                let name = tower.name().to_owned();
                ports.images = Some(PictureReader::of(tower.reader()));
                let (tower, kept) = tower.into_executor().map_err(|error| {
                    io::Error::new(
                        error.kind(),
                        format!("--mmproj {name}: the tower's executor: {error}"),
                    )
                })?;
                let tower: tenta_serving::SharedExecutor = Rc::new(RefCell::new(tower));
                Some((tower, kept))
            }
            None => None,
        };
        let ends_a_stuck_call = crate::standstill::ends_a_stuck_call(
            chosen,
            start.as_ref().and_then(|start| start.placement.as_ref()),
        );
        Ok(Self {
            ports,
            executor,
            versions,
            context_window,
            max_output_tokens: MaxOutputTokens::default(),
            target: None,
            rules,
            mixed_line,
            passes: PassRuntime::default(),
            _retained: Some(retained),
            tower,
            start,
            ends_a_stuck_call,
        })
    }

    /// **Sets the decisions `tenta defaults` printed for this model**: the sampler, where its picks
    /// are computed, and what drafts. A composition whose seal printed no figures starts them here.
    pub fn decided_start(&mut self, sampler: &str, picks: &str, drafter_choice: &str) {
        let start = self.start.get_or_insert_with(Default::default);
        start.composition.sampler = Some(sampler.to_owned());
        start.composition.picks = Some(picks.to_owned());
        start.composition.drafter_choice = Some(drafter_choice.to_owned());
    }

    /// What this model's start-up lines said of it, for `GET /v1/stats`.
    #[must_use]
    pub const fn start_figures(&self) -> Option<&tenta_serving::StartFigures> {
        self.start.as_ref()
    }

    /// **The composition's executor**, for a following member of a server across processes
    /// (ADR-0049 slice S24-13b), which runs the leader's words on it and serves nothing itself.
    pub(super) fn executor(&self) -> tenta_serving::SharedExecutor {
        Rc::clone(&self.executor)
    }

    /// **Reserves this model's move pool right after its load** (AMD's coordinator, 2026-11-18: `tenta replicas` loaded
    /// every replica first and only then reserved each one's pool, so after N loads only about one pool fitted under the
    /// KFD registration bound and the later ones were cut): the share its tiers will open with, never past the plan's
    /// `move-pool`, reserved before the next model's load begins so that load's plan reads it held, and printed as `tenta
    /// serve move_pool model=<model> ..`, one line a model or replica. The runtime built over this composition later adopts
    /// it ([`assemble_runtime`]) and reserves nothing of its own.
    ///
    /// # Errors
    ///
    /// The executor in use, or its reservation refused.
    pub(crate) fn reserve_move_pool_after_load(&mut self, model: &str) -> io::Result<()> {
        let planned = crate::precision::planned_move_pool();
        let pool = tenta_serving::execute::reserve_move_pool_after_load(
            &self.executor,
            &self.ports.cache_tiers,
            planned,
        )
        .map_err(refusal_as_io)?;
        if let Some(pool) = pool.as_ref() {
            detail!("{}", move_pool_line(model, pool, planned));
        } else if let Some(planned) = planned.filter(|bytes| *bytes > 0) {
            // (a pool the plan names and nobody reserves leaves every tier below the cards empty: said, not left to be seen)
            detail!(
                "tenta serve move_pool model={model} planned={planned} reserved=0 reason=no-tier-of-this-model-takes-it"
            );
        }
        self.ports.move_pool = MovePoolReserved::AfterTheLoad(pool);
        Ok(())
    }

    /// **The pool's mapped bytes now** (the executor's placement at this instant, `cache_bytes`), `None` where the
    /// backend answers no free figure or the executor is borrowed.
    pub(crate) fn pool_mapped_now(&self) -> Option<u64> {
        self.executor
            .try_borrow()
            .ok()?
            .placement_now()
            .map(|(_, cache_bytes)| cache_bytes)
    }

    /// Declares the GPU target this composition runs on, for a replica group's admission.
    #[must_use]
    pub fn on_target(mut self, target: &str) -> Self {
        self.target = Some(target.to_owned());
        self
    }

    /// Applies an explicitly validated output policy to this serving composition.
    pub(super) fn with_max_output_tokens(mut self, max_output_tokens: MaxOutputTokens) -> Self {
        self.max_output_tokens = max_output_tokens;
        self
    }

    /// The window this composition answers inside. See the field.
    #[must_use]
    pub const fn context_window(&self) -> usize {
        self.context_window
    }

    /// **The same composition under the name it is served as**, beside every name this server
    /// serves (S7). See [`ServingPorts::named`].
    #[must_use]
    pub fn named(mut self, name: &str, known: &[String]) -> Self {
        self.ports = self.ports.named(name, known);
        self
    }

    /// **The same composition verifying the credential the server minted** (S7). See
    /// [`ServingPorts::presenting`].
    #[must_use]
    pub fn presenting(mut self, operator: LocalOperator) -> Self {
        self.ports = self.ports.presenting(operator);
        self
    }

    /// The same runner, dividing a thinking model's answer at these markers.
    #[must_use]
    pub fn declaring_reasoning(mut self, span: ReasoningSpan) -> Self {
        self.ports = self.ports.declaring_reasoning(span);
        self
    }

    /// The same runner, with what the prefix cache keeps below the device (ADR-0054).
    #[must_use]
    pub fn over_cache_tiers(mut self, tiers: tenta_serving::prefix_tiers::TierBudgets) -> Self {
        self.ports = self.ports.over_cache_tiers(tiers);
        self
    }

    /// The same runner, reusing a prefix or not at all.
    #[must_use]
    pub fn reusing_prefixes(mut self, reusing: bool) -> Self {
        self.ports = self.ports.reusing_prefixes(reusing);
        self
    }

    /// The same runner, with the shared prompt prefix cache on or off (ADR-0052).
    #[must_use]
    pub fn caching_prefixes(mut self, caching: bool) -> Self {
        self.ports = self.ports.caching_prefixes(caching);
        self
    }

    /// The same runner, swapping requests out when the pool runs dry or not (ADR-0055).
    #[must_use]
    pub fn swapping_seats(mut self, swapping: bool) -> Self {
        self.ports = self.ports.swapping_seats(swapping);
        self
    }

    /// The same runner, promising a request on seats that stand only at their end its whole reach at its open, or not
    /// ([`tenta_serving::execute::ExecutorFlowRuntime::promising_whole_reach`]).
    #[must_use]
    pub fn promising_whole_reach(mut self, whole: bool) -> Self {
        self.ports = self.ports.promising_whole_reach(whole);
        self
    }

    /// Whether this composition asks for the prefix cache, for the line an operator reads.
    #[must_use]
    pub const fn caches_prefixes(&self) -> bool {
        self.ports.caches_prefixes()
    }

    /// The same runner, blending or not. `ADR-0010`.
    #[must_use]
    pub fn blending_prefixes(mut self, blending: bool) -> Self {
        self.ports = self.ports.blending_prefixes(blending);
        self
    }

    /// The same runner, batching several requests into one dispatch or not.
    #[must_use]
    pub fn batching_decode(mut self, batching: bool) -> Self {
        self.ports = self.ports.batching_decode(batching);
        self
    }

    /// Whether this composition batches, for the line an operator reads.
    #[must_use]
    pub const fn batches_decode(&self) -> bool {
        self.ports.batches_decode()
    }

    /// The same runner, speculating by prompt lookup or not (TF-P02-021).
    #[must_use]
    pub fn speculating(mut self, speculating: bool) -> Self {
        self.ports = self.ports.speculating(speculating);
        self
    }

    /// Whether this composition speculates, for the line an operator reads.
    #[must_use]
    pub const fn speculates(&self) -> bool {
        self.ports.speculates()
    }

    /// **Whether a drafter model is attached to this composition's model** (TF-P02-021), read off
    /// its executor: speculating without one drafts by prompt lookup alone.
    #[must_use]
    pub fn drafter_attached(&self) -> bool {
        self.ports.speculates()
            && self
                .executor
                .try_borrow()
                .is_ok_and(|executor| executor.drafts())
    }

    /// The same runner, leaving `ratio` of a splice to the prefill.
    #[must_use]
    pub fn recomputing_after_blend(mut self, ratio: f32) -> Self {
        self.ports = self.ports.recomputing_after_blend(ratio);
        self
    }

    /// What fraction of a splice this composition recomputes, for the line an operator reads.
    #[must_use]
    pub const fn blend_recompute(&self) -> f32 {
        self.ports.blend_recompute()
    }

    /// Whether this composition blends, for the line an operator reads.
    #[must_use]
    pub const fn blends(&self) -> bool {
        self.ports.blends()
    }

    /// Whether this composition reuses a prefix, for the line an operator reads.
    #[must_use]
    pub const fn reuses(&self) -> bool {
        self.ports.reuses()
    }

    /// The same runner, rounding a live seat's reuse to `tokens`. Zero is the prefill chunk.
    #[must_use]
    pub fn on_live_grid(mut self, tokens: usize) -> Self {
        self.ports = self.ports.on_live_grid(tokens);
        self
    }

    /// The grid a live seat's reuse is rounded to, for the line an operator reads.
    #[must_use]
    pub const fn live_grid(&self) -> usize {
        self.ports.live_grid()
    }

    /// The same runner, with the grid this model's shared prefixes end on that its backend declared in the model's own
    /// effective plan ([`crate::precision::reuse_grid_of`]). Zero is none: the prefill chunk.
    #[must_use]
    pub fn on_radix_grid(mut self, tokens: usize) -> Self {
        self.ports = self.ports.on_radix_grid(tokens);
        self
    }

    /// The same runner, permitting a warm seat to be reused across `sharing`. See `ADR-0009`.
    #[must_use]
    pub fn sharing_prefixes(mut self, sharing: PrefixSharing) -> Self {
        self.ports = self.ports.sharing_prefixes(sharing);
        self
    }

    /// What default detection decided for this model, for the startup lines.
    #[must_use]
    pub fn detected_defaults(&self) -> DetectedDefaults {
        let mut detected = self.ports.detected.clone();
        detected.sampled_rows = self
            .executor
            .try_borrow()
            .is_ok_and(|executor| executor.sampled_rows_offered());
        if detected.text_model {
            let window = u64::try_from(self.context_window()).unwrap_or(u64::MAX);
            detected.max_output_tokens = self.max_output_tokens.resolve(window).ok().map(|n| {
                (
                    n,
                    if self.max_output_tokens.provenance() == "operator" {
                        "--max-output-tokens"
                    } else {
                        "detected"
                    },
                )
            });
        }
        detected
    }

    /// What this deployment permits a warm seat to be reused across, for the line that prints it.
    #[must_use]
    pub const fn prefix_sharing(&self) -> PrefixSharing {
        self.ports.prefix_sharing()
    }

    /// The same runner over ports and an executor the caller built.
    ///
    /// `cfg(test)` because nothing that ships uses it: a shipped run always has an admitted model
    /// and a device under the port, and a constructor that let a shipped path assemble the runner
    /// out of parts would be a road round both.
    #[cfg(test)]
    pub fn over_ports(
        ports: ServingPorts,
        executor: tenta_serving::SharedExecutor,
        versions: PinnedVersions,
        context_window: usize,
    ) -> Self {
        // See [`a_test_process_serves`]: the entry refuses a process that never declared, and a
        // test binary has no `main` to declare for it.
        a_test_process_serves();
        Self {
            ports,
            executor,
            versions,
            context_window,
            max_output_tokens: MaxOutputTokens::default(),
            target: None,
            rules: tenta_serving::concurrent::BackendRules::UNBATCHED,
            mixed_line: "mixed_rounds=off reason=\"a test composition\"".to_owned(),
            passes: PassRuntime::default(),
            _retained: None,
            tower: None,
            start: None,
            ends_a_stuck_call: false,
        }
    }

    /// One pass: one whole request through the entry, asking step 19 for nothing.
    ///
    /// **`tenta gate-serving` calls this one, and it takes no sampling argument on purpose.** The
    /// cell of the P02 matrix is defined on the greedy path and its frozen `llama-bench` reference
    /// does not sample; a cell taken with a temperature in it would be compared against a reference
    /// that answered a different question. The CLI refuses `--temperature`, `--top-p` and `--seed`
    /// on that command, and this signature is the second half of the same rule: there is no
    /// argument here for such a value to arrive through, so the refusal cannot be got round by a
    /// caller that forgets it.
    pub fn serve(
        &self,
        prompt: &[usize],
        predict: usize,
        program: Selection,
        framing: DeclaredFraming,
        text_prompt: Option<&str>,
    ) -> io::Result<Served> {
        self.serve_asking(
            prompt,
            predict,
            program,
            framing,
            text_prompt,
            RequestedSampling::measured(),
        )
    }

    /// The same pass, with what the request asks chapter 21's transforms for.
    ///
    /// `tenta run` is the one command that reaches this, because it is the one command whose
    /// answer is an answer rather than a measurement.
    #[allow(clippy::too_many_arguments)]
    pub fn serve_asking(
        &self,
        prompt: &[usize],
        predict: usize,
        program: Selection,
        framing: DeclaredFraming,
        text_prompt: Option<&str>,
        sampling: RequestedSampling,
    ) -> io::Result<Served> {
        self.serve_clients(prompt, predict, program, framing, text_prompt, sampling, 1)?
            .pop()
            .ok_or_else(|| io::Error::other("a pass of one client answered nobody"))
    }

    /// **The same pass for `clients` identical requests seated at once** (`bench --clients`,
    /// diagnostic): one driver, the words `tenta serve` drives, answered in seating order.
    #[allow(clippy::too_many_arguments)]
    pub fn serve_clients(
        &self,
        prompt: &[usize],
        predict: usize,
        program: Selection,
        framing: DeclaredFraming,
        text_prompt: Option<&str>,
        sampling: RequestedSampling,
        clients: usize,
    ) -> io::Result<Vec<Served>> {
        serve_through_entry(
            &self.ports,
            Rc::clone(&self.executor),
            self.versions.clone(),
            &self.passes,
            self.pass_rules(),
            prompt,
            predict,
            program,
            framing,
            text_prompt,
            sampling,
            self.max_output_tokens,
            clients,
        )
    }

    /// What the driver of this model's seats is told besides its entry: its pass rules. See [`seat_pool`].
    pub(crate) const fn pass_rules(&self) -> tenta_serving::concurrent::BackendRules {
        self.rules
    }
}

/// Everything this binary installs behind the core's ports, held together so one request can be
/// served over any executor.
///
/// It is a struct rather than eight arguments because `InstalledPorts` borrows all of them for the
/// length of the call: they have to outlive the entry, and a caller that built them inline would be
/// building them into the same expression that borrows them.
pub struct ServingPorts {
    /// What detection decided, when it ran.
    detected: DetectedDefaults,
    /// The sampling defaults the model file declares, applied under a request when detection ran.
    sampling: tenta_serving::DeclaredSampling,
    /// End-of-generation tokens the file declares besides its end-of-sequence token.
    stop_tokens: Vec<u32>,
    operator: LocalOperator,
    /// Step 4 without a template: a [`DirectPromptTemplate`].
    template: SharedTemplate,
    /// Step 4 over the template the model file declares, built only when an operator asked for it.
    ///
    /// `Option`, and the emptiness is a declaration rather than an absence: a run that wrote
    /// `--chat-template none` has no model-declared renderer *because it said so*. Building one
    /// unconditionally would also make every run pay `ModelDeclaredTemplate::of` — parsing and
    /// probe-rendering 8 952 bytes of Jinja on `qwen38-27b-Q4_K_M.gguf` — over a step a
    /// `tenta run --prompt 512` never reaches. (Until 2026-08-27 that call *refused* on that file
    /// and this comment said so; the subset now evaluates it, and the reason for the `Option` is
    /// the cost rather than the refusal.)
    declared_template: Option<SharedTemplate>,
    /// Step 5 as the token-identifier parser: a [`TokenIdEncoder`].
    identifier_encoder: SharedEncoder,
    /// Step 5 over the admitted model's own tokenizer: an
    /// [`tenta_serving::model::AdmittedPromptEncoder`].
    admitted_encoder: Option<SharedEncoder>,
    catalog: LocalCatalog,
    clock: ProvisionedClock,
    secure_time: SecureTimeSource,
    /// The reasoning span this composition declares, and `ReasoningSpan::none()` when it declares
    /// none — which is what every path that never mentions it gets.
    reasoning: ReasoningSpan,
    /// How a client's images are read, where the composition holds a vision tower: the entry's and the gatherers' one.
    images: Option<PictureReader>,
    /// What this deployment permits a warm seat to be reused across.
    ///
    /// `PrefixSharing::Disabled` unless an operator declared otherwise, which is what every path
    /// that never mentions it gets — including every `tenta run`, which opens a fresh composition
    /// per pass and has no second request to share with.
    sharing: PrefixSharing,
    /// **What the prefix cache keeps below the device** (ADR-0054, `--prefix-cache-ram`,
    /// `--prefix-cache-disk`): nothing unless a serving command declares it.
    cache_tiers: tenta_serving::prefix_tiers::TierBudgets,
    /// **Where this model's move pool is reserved**: right after its load on every road of `serve`
    /// ([`ResidentServing::reserve_move_pool_after_load`], before the next model's load), else by the runtime.
    move_pool: MovePoolReserved,
    /// The grid a live seat's reuse is rounded down to, or nothing for the prefill chunk.
    live_grid: usize,
    /// The grid this model's shared prefixes end on that its backend declared (ADR-0052 amendment), or nothing for the
    /// prefill chunk.
    radix_grid: usize,
    /// Whether this composition reuses a prefix at all. See `ExecutorFlowRuntime::reusing`.
    reusing: bool,
    /// Whether this composition publishes and attaches shared prompt prefixes (ADR-0052). `true`
    /// unless an operator wrote `--prefix-cache off`.
    caching: bool,
    /// Whether requests are swapped out when the pool runs dry (ADR-0055, `--swap-ram`).
    swapping: bool,
    /// Whether a request on seats that stand only at their end is promised its whole reach at its open (a counted
    /// exception's pool laid out by lanes, whose seats are counted at their smallest promise and swap nothing out).
    whole_reach: bool,
    /// Whether this composition splices a stored span past the first mismatch. `ADR-0010`, and
    /// `false` unless an operator wrote `--blend on`.
    blending: bool,
    /// Whether this composition runs one dispatch for several requests. `false` unless an operator
    /// wrote `--batched-decode on`. The executor is told through its own options.
    batching: bool,
    /// Whether this composition drafts by prompt lookup and verifies the draft (TF-P02-021). `true`
    /// unless an operator wrote `--speculation off`; the runtime still speculates only for a greedy
    /// plain-text request on a model whose seats rewind.
    speculation: bool,
    /// **The widest verify pass this composition shapes**, zero for the serving default
    /// (`ExecutorFlowRuntime::with_widest_verify_pass`): the compressed exchange's width for a
    /// model whose tensor group compresses its exchange, read off the sealed model's effective
    /// precision plan.
    widest_verify_pass: usize,
    /// What fraction of a splice is left for the prefill. See `ExecutorFlowRuntime::blend_recompute`.
    blend_recompute: f32,
    /// The admitted model's vocabulary, for a request that declares the shape of its answer.
    ///
    /// **The constraint engine needs bytes, not identifiers.** A constraint over tokens is a
    /// constraint over the bytes those tokens spell, so compiling one needs the model's own
    /// vocabulary — the same one step 5 encodes with. It is shared rather than cloned per request:
    /// a frozen file's vocabulary is tens of thousands of pieces, and a request that asks for JSON
    /// should not pay for a copy of it.
    ///
    /// `None` on a composition with no model — [`ServingPorts::without_a_model`] — and a request
    /// that declares a response format on one of those is refused with that sentence rather than
    /// answered without the shape it asked for.
    vocabulary: Option<SharedVocabulary>,
    /// **The admitted model's final logit soft-cap** (ABI 71, ADR-0016 amendment of 2026-12-02, decision 8): Gemma 4's
    /// 30, zero for every other model; every sampled pick of every request reads its row through it.
    soft_cap: f32,
    /// What an encoder request is answered with. [`EncoderDeclaration::None`] unless the admitted
    /// model is an encoder (TF-P02-079).
    encoder: EncoderDeclaration,
    /// A listwise reranker's projector, read from the admitted file (TF-P02-079 slice 4).
    listwise_projector: Option<tenta_serving::encoder_model::ListwiseProjector>,
    /// The admitted file's score row, for a score-row reranker (Nemotron rerank).
    score_row: Option<tenta_serving::encoder_model::ScoreRow>,
    /// The admitted file's classification head, for a first-position classifier (the Polish
    /// reranker).
    classifier: Option<tenta_serving::encoder_model::FirstPositionClassifier>,
    /// The admitted embedding head, whose output width is independent of the hidden width.
    embedding_projection: Option<tenta_serving::encoder_model::EmbeddingProjection>,
}

impl ServingPorts {
    /// What this composition answers an encoder request with, for the line an operator reads.
    #[must_use]
    pub const fn encoder(&self) -> EncoderDeclaration {
        self.encoder
    }

    /// The same ports, permitting a warm seat to be reused across `sharing`.
    ///
    /// A builder for the same reason [`Self::declaring_reasoning`] is one: a deployment that shares
    /// nothing says nothing, and the one that shares says it once.
    #[must_use]
    pub const fn sharing_prefixes(mut self, sharing: PrefixSharing) -> Self {
        self.sharing = sharing;
        self
    }

    /// What this deployment permits a warm seat to be reused across, for the line that prints it.
    #[must_use]
    pub const fn prefix_sharing(&self) -> PrefixSharing {
        self.sharing
    }

    /// The same ports, with what the prefix cache keeps below the device (ADR-0054).
    #[must_use]
    pub fn over_cache_tiers(mut self, tiers: tenta_serving::prefix_tiers::TierBudgets) -> Self {
        self.cache_tiers = tiers;
        self
    }

    /// The same ports, reusing a prefix or not at all.
    #[must_use]
    pub const fn reusing_prefixes(mut self, reusing: bool) -> Self {
        self.reusing = reusing;
        self
    }

    /// The same ports, with the shared prompt prefix cache on or off (ADR-0052).
    #[must_use]
    pub const fn caching_prefixes(mut self, caching: bool) -> Self {
        self.caching = caching;
        self
    }

    /// The same ports, swapping requests out when the pool runs dry or not (ADR-0055).
    #[must_use]
    pub const fn swapping_seats(mut self, swapping: bool) -> Self {
        self.swapping = swapping;
        self
    }

    /// The same ports, promising a request on seats that stand only at their end its whole reach at its open, or not.
    #[must_use]
    pub const fn promising_whole_reach(mut self, whole: bool) -> Self {
        self.whole_reach = whole;
        self
    }

    /// Whether this composition asks for the prefix cache.
    #[must_use]
    pub const fn caches_prefixes(&self) -> bool {
        self.caching
    }

    /// The same ports, blending or not. `ADR-0010`: a deployment says so, nothing infers it.
    #[must_use]
    pub const fn blending_prefixes(mut self, blending: bool) -> Self {
        self.blending = blending;
        self
    }

    /// The same ports, batching several requests into one dispatch or not.
    #[must_use]
    pub const fn batching_decode(mut self, batching: bool) -> Self {
        self.batching = batching;
        self
    }

    /// Whether this composition batches, for the line an operator reads.
    #[must_use]
    pub const fn batches_decode(&self) -> bool {
        self.batching
    }

    /// The same ports, speculating by prompt lookup or not.
    #[must_use]
    pub const fn speculating(mut self, speculating: bool) -> Self {
        self.speculation = speculating;
        self
    }

    /// Whether this composition speculates, for the line an operator reads.
    #[must_use]
    pub const fn speculates(&self) -> bool {
        self.speculation
    }

    /// The same ports, shaping no verify pass wider than `rows` (zero: the serving default).
    #[must_use]
    pub const fn shaping_verify_passes_to(mut self, rows: usize) -> Self {
        self.widest_verify_pass = rows;
        self
    }

    /// Whether this composition blends, for the line an operator reads.
    #[must_use]
    pub const fn blends(&self) -> bool {
        self.blending
    }

    /// The same ports, leaving `ratio` of a splice to the prefill.
    #[must_use]
    pub const fn recomputing_after_blend(mut self, ratio: f32) -> Self {
        self.blend_recompute = ratio;
        self
    }

    /// What fraction of a splice this composition recomputes, for the line an operator reads.
    #[must_use]
    pub const fn blend_recompute(&self) -> f32 {
        self.blend_recompute
    }

    /// Whether this composition reuses a prefix, for the line an operator reads.
    #[must_use]
    pub const fn reuses(&self) -> bool {
        self.reusing
    }

    /// The same ports, rounding a live seat's reuse to `tokens`. Zero is the prefill chunk.
    #[must_use]
    pub const fn on_live_grid(mut self, tokens: usize) -> Self {
        self.live_grid = tokens;
        self
    }

    /// The grid a live seat's reuse is rounded to, for the line an operator reads.
    #[must_use]
    pub const fn live_grid(&self) -> usize {
        self.live_grid
    }

    /// The same ports, with the grid the model's shared prefixes end on that its backend declared. Zero is none.
    #[must_use]
    pub const fn on_radix_grid(mut self, tokens: usize) -> Self {
        self.radix_grid = tokens;
        self
    }

    /// The same ports, dividing a thinking model's answer at these markers.
    ///
    /// A builder rather than a parameter of both constructors: a composition that serves a model
    /// which does not think says nothing, and the one that does says it once.
    #[must_use]
    pub fn declaring_reasoning(mut self, span: ReasoningSpan) -> Self {
        // (each marker that is one token of this model is read as that token)
        self.reasoning = match &self.vocabulary {
            Some(vocabulary) => span.with_tokens(|marker| vocabulary.holds_marker(marker)),
            None => span,
        };
        self
    }

    /// **The same ports under the name this model is served as**, beside every name this process
    /// serves (S7).
    ///
    /// A builder rather than two more constructor parameters: `run`, `bench`, `gate` and
    /// `agreement` serve one model under [`LOCAL_MODEL`] and say nothing, and only a multi-model
    /// `serve` has a name to give.
    #[must_use]
    pub fn named(mut self, name: &str, known: &[String]) -> Self {
        self.catalog.name = name.to_owned();
        self.catalog.known = known.to_vec();
        self
    }

    /// **The same ports verifying the credential the server minted**, rather than their own (S7).
    #[must_use]
    pub fn presenting(mut self, operator: LocalOperator) -> Self {
        self.operator = operator;
        self
    }

    /// The credential these ports verify, for the one caller that has to print it.
    #[must_use]
    pub fn operator(&self) -> &LocalOperator {
        &self.operator
    }

    /// The ports over an admitted model: the model's own tokenizer is available for `--text`.
    pub fn over(
        model: &Rc<AdmittedModel>,
        vocabulary: u32,
        versions: PinnedVersions,
        framing: PromptFraming,
        chat_template: DeclaredChatTemplate,
        encoder_role: Option<tenta_catalog::EncoderRole>,
    ) -> io::Result<Self> {
        let (clock, secure_time, now_seconds) = secure_clock()?;
        // Read, proved and refused here rather than at the first request: the template is fixed for
        // the life of the process, so a build that cannot evaluate the one this file declares says
        // so before the socket is bound. See `ModelDeclaredTemplate::of`.
        let encoder = EncoderDeclaration::of(model, encoder_role)?;
        // detection runs where the server's flags left it to, encoder or not (the 3090's check of 2026-11-18: an encoder
        // given no template was never `requested`, so a server of EmbeddingGemma 2 alone read its text as token ids, 400)
        let mut detected = DetectedDefaults {
            requested: matches!(chat_template, DeclaredChatTemplate::Detected),
            ..DetectedDefaults::default()
        };
        // **an encoder renders no chat template, whatever the server's flags say** (AMD's card run of 2026-11-17: a text
        // model and EmbeddingGemma 2 under one `--chat-template as-model-declares` refused the start): `--chat-template`,
        // `--framing` and `--reasoning` are a generating model's, one model's settings never break another's
        let chat_template = model_chat_template(encoder, chat_template);
        let raw_completions =
            encoder == EncoderDeclaration::None && direct_text_is_markup(chat_template);
        let chat_template = match chat_template {
            DeclaredChatTemplate::Detected => {
                detected.requested = true;
                let contract = model.tokenizer().map_err(refusal_as_io)?.contract();
                let source = contract.chat_template.clone();
                // a declared format (`tokenizer.chat_format`) says its markers itself, as a Jinja source spells them
                let format = ModelDeclaredTemplate::format_reasoning(&contract.chat_format);
                if encoder == EncoderDeclaration::None
                    && (!source.trim().is_empty() || format.is_some())
                {
                    detected.chat_template = true;
                    detected.reasoning = format
                        .map(|(markers, _)| markers)
                        .or_else(|| reasoning_markers_of(&source));
                    DeclaredChatTemplate::AsModelDeclares
                } else {
                    DeclaredChatTemplate::None
                }
            }
            other => other,
        };
        detected.text_model = encoder == EncoderDeclaration::None;
        detected.tokenizes = detected.requested && model.tokenizer().is_ok();
        let mut sampling = tenta_serving::DeclaredSampling::default();
        let mut stop_tokens = Vec::new();
        if detected.text_model {
            // What ends a run is the file's own, for every text model.
            stop_tokens = model.declared_stop_tokens();
            if detected.requested {
                sampling = model.declared_sampling();
                detected.sampling = sampling;
                if let Ok(tokenizer) = model.tokenizer() {
                    let contract = tokenizer.contract();
                    detected.reasoning_effort = template_effort_default(&contract.chat_template)
                        .or_else(|| {
                            ModelDeclaredTemplate::format_reasoning(&contract.chat_format)
                                .map(|(_, effort)| effort)
                        });
                }
            }
            let name = |token: u32| {
                model
                    .token_spelling(token)
                    .unwrap_or_else(|_| token.to_string())
            };
            let eos = model.end_of_sequence_token();
            detected.stops = std::iter::once(format!("{}(eos,{eos})", name(eos)))
                .chain(
                    stop_tokens
                        .iter()
                        .map(|t| format!("{}(file,{t})", name(*t))),
                )
                .collect::<Vec<_>>()
                .join(",");
        }
        let declared_template = match chat_template {
            DeclaredChatTemplate::AsModelDeclares => Some(
                ModelDeclaredTemplate::of(model)
                    .map_err(|refusal| declared_template_refusal(encoder, refusal))?,
            ),
            DeclaredChatTemplate::None | DeclaredChatTemplate::Detected => None,
        };
        detected.tool_calls = declared_template
            .as_ref()
            .map(ModelDeclaredTemplate::tool_calls);
        // of a model that thinks: what a word becomes says nothing of one that does not
        detected.efforts = declared_template
            .as_ref()
            .filter(|_| detected.reasoning.is_some())
            .map(ModelDeclaredTemplate::efforts);
        let reasoning = match detected.reasoning {
            Some(markers) => ReasoningSpan::parse(markers).map_err(refusal_as_io)?,
            None => ReasoningSpan::none(),
        };
        Ok(Self {
            detected,
            sampling,
            stop_tokens,
            operator: LocalOperator::minted(now_seconds),
            template: Arc::new(DirectPromptTemplate {
                version: model.model_version(),
                raw: raw_completions,
            }),
            declared_template: declared_template
                .map(|declared| Arc::new(declared) as SharedTemplate),
            identifier_encoder: Arc::new(TokenIdEncoder {
                vocabulary,
                version: model.tokenizer_version(),
            }),
            admitted_encoder: Some(Arc::new(tenta_serving::model::AdmittedPromptEncoder::over(
                model,
                // RoBERTa's pair template writes its whole frame, `<s>` and every `</s>`, so nothing is added to it
                // whatever `--framing` says for a generating model beside it
                if encoder == EncoderDeclaration::FirstPositionClassifier {
                    PromptFraming::NoneAdded
                } else {
                    framing
                },
            ))),
            catalog: LocalCatalog {
                owner: TenantId::new(LOCAL_TENANT).map_err(|error| {
                    io::Error::other(format!("the local tenant identifier refused: {error}"))
                })?,
                versions,
                name: LOCAL_MODEL.to_owned(),
                known: vec![LOCAL_MODEL.to_owned()],
            },
            clock,
            secure_time,
            reasoning: ReasoningSpan::none(),
            images: None,
            sharing: PrefixSharing::Disabled,
            cache_tiers: tenta_serving::prefix_tiers::TierBudgets::default(),
            move_pool: MovePoolReserved::ByTheRuntime,
            live_grid: 0,
            radix_grid: 0,
            reusing: true,
            caching: true,
            swapping: true,
            whole_reach: false,
            blending: false,
            batching: false,
            speculation: false,
            widest_verify_pass: 0,
            blend_recompute: 0.0,
            vocabulary: Some(
                SharedVocabulary::of_model(model)
                    .map_err(|cause| io::Error::other(cause.to_string()))?,
            ),
            soft_cap: model.final_logit_soft_cap().map_err(refusal_as_io)?,
            encoder,
            embedding_projection: if encoder == EncoderDeclaration::ProjectedMeanPooling {
                Some(
                    tenta_serving::encoder_model::EmbeddingProjection::from_admitted(model)
                        .map_err(refusal_as_io)?,
                )
            } else {
                None
            },
            listwise_projector: if model.recognised().is_listwise_reranker() {
                Some(
                    tenta_serving::encoder_model::ListwiseProjector::from_admitted(model)
                        .map_err(refusal_as_io)?,
                )
            } else {
                None
            },
            score_row: if model.recognised().has_score_head() {
                Some(
                    tenta_serving::encoder_model::ScoreRow::from_admitted(model)
                        .map_err(refusal_as_io)?,
                )
            } else {
                None
            },
            classifier: if model.recognised().has_classifier_head() {
                Some(
                    tenta_serving::encoder_model::FirstPositionClassifier::from_admitted(model)
                        .map_err(refusal_as_io)?,
                )
            } else {
                None
            },
        }
        .declaring_reasoning(reasoning))
    }

    /// The four ports of one request, with step 5 chosen.
    ///
    /// One place decides which encoder stands at step 5, and both entrances ask it. When the CLI
    /// made this choice inline and the socket had no choice to make at all, `tenta serve` could
    /// only ever have installed one of the two — which is how a binary grows the second path this
    /// tree keeps paying for.
    ///
    /// `tokenize` is the request asking for the admitted model's own tokenizer: `--text` on the
    /// command line, `--framing` on the server. Without it step 5 is the token-identifier parser,
    /// which is what the three frozen answers of `ADR-0002` are answers to.
    fn installed(&self, tokenize: bool) -> io::Result<InstalledPorts<'_>> {
        let (template, encoder) = self.prompt_ports(tokenize)?;
        Ok(InstalledPorts {
            verifier: Some(&self.operator),
            template: Some(template.as_ref()),
            encoder: Some(encoder.as_ref()),
            catalog: Some(&self.catalog),
        })
    }

    /// **Steps 4 and 5, chosen in one place** for the four ports ([`Self::installed`]) and for the
    /// gatherers' prompt maker (`ServingHost::prompt_makers`), which share the very objects: a
    /// prompt a gatherer made is taken by the entry only where its ports are these.
    fn prompt_ports(&self, tokenize: bool) -> io::Result<(&SharedTemplate, &SharedEncoder)> {
        // Step 4, chosen the same way step 5 is and in the same place. Which renderer stands here
        // was declared once, when the ports were built; this reads the answer rather than taking it
        // again, because two places that decide one thing is the shape this file already documents
        // for the encoder.
        let template = self.declared_template.as_ref().unwrap_or(&self.template);
        let encoder = match (tokenize, &self.admitted_encoder) {
            (true, Some(admitted)) => admitted,
            (true, None) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a text prompt needs the admitted model's tokenizer, and this run has none",
                ));
            }
            (false, _) => &self.identifier_encoder,
        };
        Ok((template, encoder))
    }

    /// The ports over an executor that is not a model file: token identifiers only.
    ///
    /// For a run whose prompt is identifiers and whose executor is not the device — which is what a
    /// test of this wiring is. There is no admitted tokenizer, so `--text` has no encoder here and
    /// the entry refuses one rather than substituting the identifier parser.
    ///
    /// `cfg(test)` because nothing that ships uses it: the binary always has an admitted model, and
    /// a constructor that let a shipped path serve without one would be a road round admission.
    #[cfg(test)]
    pub fn without_a_model(
        vocabulary: u32,
        versions: PinnedVersions,
        template_version: ContentHash,
        tokenizer_version: ContentHash,
    ) -> io::Result<Self> {
        let (clock, secure_time, now_seconds) = secure_clock()?;
        Ok(Self {
            detected: DetectedDefaults::default(),
            sampling: tenta_serving::DeclaredSampling::default(),
            stop_tokens: Vec::new(),
            operator: LocalOperator::minted(now_seconds),
            template: Arc::new(DirectPromptTemplate {
                version: template_version,
                raw: true,
            }),
            // No model file, so no template to read out of one.
            declared_template: None,
            identifier_encoder: Arc::new(TokenIdEncoder {
                vocabulary,
                version: tokenizer_version,
            }),
            admitted_encoder: None,
            catalog: LocalCatalog {
                owner: TenantId::new(LOCAL_TENANT).map_err(|error| {
                    io::Error::other(format!("the local tenant identifier refused: {error}"))
                })?,
                versions,
                name: LOCAL_MODEL.to_owned(),
                known: vec![LOCAL_MODEL.to_owned()],
            },
            clock,
            secure_time,
            reasoning: ReasoningSpan::none(),
            images: None,
            sharing: PrefixSharing::Disabled,
            cache_tiers: tenta_serving::prefix_tiers::TierBudgets::default(),
            move_pool: MovePoolReserved::ByTheRuntime,
            live_grid: 0,
            radix_grid: 0,
            reusing: true,
            caching: true,
            swapping: true,
            whole_reach: false,
            blending: false,
            batching: false,
            speculation: false,
            widest_verify_pass: 0,
            blend_recompute: 0.0,
            // No model file, so no vocabulary to constrain against. A request that declares a
            // response format on this composition is refused, and that is the honest answer: there
            // is nothing here whose bytes a constraint could be a statement about.
            vocabulary: None,
            soft_cap: 0.0,
            encoder: EncoderDeclaration::None,
            embedding_projection: None,
            listwise_projector: None,
            score_row: None,
            classifier: None,
        })
    }
}

// ---------------------------------------------------------------------------
// The composition one request is answered over
// ---------------------------------------------------------------------------

/// Everything the entry needs beside the ports, built for exactly one request.
///
/// [`serve_through_entry`] and [`ServingHost::serve_one`] both build one of these and neither
/// builds anything else. The command line and the socket differ in **where the `ServingRequest`
/// comes from** and in nothing else: the entry, the configuration, the quota, the governor, the
/// authentication gate and the step-19 factory below are one piece of code with one caller each
/// side. A second assembly beside this one would be the second composition root `ADR-0004` point 1
/// forbids — two roots that call one function are still two paths, and their first divergence is
/// invisible.
///
/// **Who holds one, and for how long, is the caller's decision and it is not the same decision on
/// both sides.** [`serve_through_entry`] builds one per call and drops it, because a measured pass
/// is one pass: a governor carried from one pass into the next would carry that pass's accounting
/// into a number, and `run`, `bench` and `gate-serving` all go that way. [`ServingHost`] builds
/// **one for the life of the process**, because a server is not a pass — a per-request governor on
/// a server is a rate limit whose window restarts before every request, which is a rate limit that
/// refuses nobody. What that change costs and what else it moves is written on
/// [`ServingHost::serve_one`].
///
/// The transform program is not shared by either: it carries per-request state — a penalty window,
/// a grammar cursor — and `ExecutorFlowRuntime` builds a fresh one per flow through its factory, so
/// a resident runtime hands request `n + 1` its own program. That is the property that makes a
/// resident assembly safe at all, and it belongs to `ExecutorFlowRuntime` rather than to this
/// struct.
/// **What one model's turn came to** (TF-P02-117): its last turn, how many turns stepped, and the
/// refusal that ended them, if one did.
struct Driven {
    last: Turn,
    turns: usize,
    refused: Option<ServingRefusal>,
}

impl Driven {
    /// One turn, as a model served alone takes it.
    fn of(turn: ServingResult<Turn>) -> Self {
        match turn {
            Ok(last) => Self {
                last,
                turns: 1,
                refused: None,
            },
            Err(refusal) => Self {
                last: Turn::Idle,
                turns: 0,
                refused: Some(refusal),
            },
        }
    }

    /// **One whole round of a replica's own**: turns until no row of its batched pass is still to
    /// be claimed, an idle turn, a refusal, or the bound (`seats` twice over, past which a round
    /// has run away). A round is what a model served alone takes over as many turns, in the same
    /// order: the driver decides every one of them as it always does.
    fn round(
        driver: &mut ConcurrentServing<ExecutorFlowRuntime>,
        runtime: &ExecutorFlowRuntime,
        clock: &dyn tenta_serving::SecureClock,
        audit: &mut dyn AuditSink,
        seats: usize,
    ) -> Self {
        let bound = seats.saturating_mul(2).saturating_add(2);
        let mut driven = Self {
            last: Turn::Idle,
            turns: 0,
            refused: None,
        };
        while driven.turns < bound {
            match driver.advance(runtime, clock, audit) {
                Ok(turn) => {
                    driven.turns += 1;
                    driven.last = turn;
                    if turn == Turn::Idle || driver.at_round_boundary() {
                        break;
                    }
                }
                Err(refusal) => {
                    driven.refused = Some(refusal);
                    break;
                }
            }
        }
        driven
    }
}

/// **The replicas of one name step a round each, at once** (TF-P02-117, ADR-0061 P2): each on a
/// thread of its own through [`tenta_serving::plugin::overlap::overlapping`], which lets one of them
/// run host code at a time and puts that down only across a plugin step word, so the cards compute
/// together and nothing else overlaps. Each replica's turns are its own driver's, in its own order,
/// exactly as when the replicas took turns one after another; what changes is only that one card
/// no longer waits for the other's step. Answered in `group`'s order.
fn drive_replicas(
    group: &[usize],
    drivers: &mut [std::cell::RefMut<'_, ConcurrentServing<ExecutorFlowRuntime>>],
    assemblies: &mut [std::cell::RefMut<'_, Assembly>],
    room: &[usize],
    clock: &dyn tenta_serving::SecureClock,
) -> Vec<(usize, Driven)> {
    let mut bodies: Vec<Box<dyn FnOnce() -> Driven + '_>> = Vec::with_capacity(group.len());
    for (index, (driver, assembly)) in drivers.iter_mut().zip(assemblies.iter_mut()).enumerate() {
        if !group.contains(&index) {
            continue;
        }
        let seats = room.get(index).copied().unwrap_or(1);
        let Assembly { runtime, audit, .. } = &mut **assembly;
        let driver: &mut ConcurrentServing<ExecutorFlowRuntime> = driver;
        bodies.push(Box::new(move || {
            Driven::round(driver, runtime, clock, audit, seats)
        }));
    }
    group
        .iter()
        .copied()
        .zip(tenta_serving::plugin::overlap::overlapping(bodies))
        .collect()
}

struct Assembly {
    runtime: ExecutorFlowRuntime,
    encoder_model: ServedEncoder,
    results: NoResultCache,
    audit: CountingAudit,
    /// The largest logit of each step's row **before** any transform ran, with the token that
    /// carried it.
    peaks: Rc<RefCell<Vec<(u64, u32, f32)>>>,
    /// Which of chapter 21's two programs the core installed, recorded by the factory that
    /// installed it. `None` until a flow is opened, which is why a report refuses rather than
    /// printing a default.
    installed: Rc<RefCell<Option<&'static str>>>,
    /// The shape the answered request required of its answer, recorded by the same factory.
    ///
    /// `text` is the ordinary answer and is what a request that named no format carries. It is
    /// recorded rather than re-derived because the *running* constraint is what a report should
    /// name: a declaration the composition could not compile is a refusal, not a line in a report.
    response_format: Rc<RefCell<Option<&'static str>>>,
}

/// **The runtime a one-shot composition's passes share** (`run`, `bench`, `gate`), with the
/// selection it was built for: empty until the first pass, kept after it, as `serve` keeps one for
/// the life of the server. `bench` repeats one prompt, so its counted passes reuse what its
/// warm-up published (`prefix_reused_tokens_max`), and a pool cut for that one prompt still holds
/// each pass: the room road gives back a cached prefix the tree holds (TF-P02-120b), which it could
/// not while each pass built a runtime of its own and the tree went with it.
#[derive(Default)]
pub(crate) struct PassRuntime(RefCell<Option<(Selection, Assembly)>>);

/// Builds the composition one request is answered over: the runtime ([`assemble_runtime`]) and
/// the entry a driver takes ([`serving_entry`]).
fn assemble(
    ports_bag: &ServingPorts,
    (executor, tower): (
        tenta_serving::SharedExecutor,
        Option<tenta_serving::SharedExecutor>,
    ),
    versions: PinnedVersions,
    program: Selection,
    framing: DeclaredFraming,
    max_output_tokens: MaxOutputTokens,
) -> io::Result<(Assembly, ServingEntry)> {
    let entry = serving_entry(ports_bag, &executor, &versions, framing, max_output_tokens)?;
    let assembly = assemble_runtime(ports_bag, (executor, tower), versions, program)?;
    Ok((assembly, entry))
}

/// **The entry one driver takes**: the configuration, the tenant governor, the authentication gate
/// and the request counter — `serve`'s for the life of the server, a one-shot command's for one pass
/// ([`serve_through_entry`]). It holds no seat and no cache; those are the runtime's
/// ([`assemble_runtime`]), which a one-shot command's passes share.
fn serving_entry(
    ports_bag: &ServingPorts,
    executor: &tenta_serving::SharedExecutor,
    versions: &PinnedVersions,
    framing: DeclaredFraming,
    max_output_tokens: MaxOutputTokens,
) -> io::Result<ServingEntry> {
    let seats = declared_seats(executor).map_err(refusal_as_io)?;
    let window = u64::try_from(versions.context_window()).unwrap_or(u64::MAX);
    let ceiling = max_output_tokens.resolve(window)?;
    let configuration =
        configuration(framing, seats, ceiling, &ports_bag.sampling).map_err(refusal_as_io)?;
    // **This deployment sets no rate window, by the owner's decision.**
    //
    // `ARCH-SECURITY` chapter 33 asks for rate limiting and quota, and `REQUESTS_PER_WINDOW` was
    // sixteen a minute — a number nobody chose against the seat count beside it. A server opened for
    // thirty-two seats refused the seventeenth request of the minute, so any client fleet larger
    // than sixteen was half-served and said so only in the status code. It cost a measurement before
    // it could cost a user: `.campaign/http-parity.sh` divided by the requests it sent rather than
    // the answers it got, and reported a thirty-two-client rate that was the sixteen-client rate
    // counted twice.
    //
    // What remains is the concurrency limit below, and that one is physical: the cache is cut for a
    // declared number of seats and a request past them has nowhere to run. The rate window is a
    // policy, this binary has one tenant and no policy source, and the owner has said it does not
    // want one. A deployment with tenants writes a quota per tenant and sets this itself; the
    // decision is recorded in `decisions/ADR-0011`.
    let requests_per_window = DEPLOYED_REQUESTS_PER_WINDOW;
    let quota = TenantQuota::of(
        requests_per_window,
        RATE_WINDOW_SECONDS,
        // **The tenant may hold as many requests at once as the backend has seats for.**
        //
        // It was a literal `1`, and it was the *third* copy of that number — beside the
        // configuration's and the flow runtime's, both of which read the declaration. With four
        // seats opened and this left at one, the driver would seat the second request and step 8
        // would refuse it with *"tenant 1 already holds its 1 concurrent requests"*: a seat pool
        // that could hold four, a cache cut for four, and a quota that let one through.
        //
        // It is the *backend's* number rather than a policy of its own because this binary has one
        // tenant and no policy source. A deployment with several tenants writes a quota per tenant
        // and this stops being the right answer; what would be wrong in every deployment is a
        // literal that agrees with the seat count by nobody having changed either.
        u32::try_from(seats).unwrap_or(u32::MAX),
        // **And no token window either, for the reason above.** This was the context window times
        // four, which is a number about one request rather than about a tenant: at a thousand
        // positions it admitted about forty answers of a hundred tokens and refused the forty-first
        // with a `429`, which is what a sixty-four client load test found after the request window
        // was taken out from under it. Same decision, same `ADR-0011`, same mechanism left in place
        // for a deployment that has a policy to put in it.
        u64::MAX,
        AUTHORIZATION_HORIZON_SECONDS,
    )
    .map_err(refusal_as_io)?;
    let governor = TenantGovernor::new().with(ports_bag.catalog.owner, quota);
    let gate = tenta_serving::AuthenticationGate::new().map_err(refusal_as_io)?;
    let mut entry = ServingEntry::new(gate, configuration, governor)
        .declaring_reasoning(ports_bag.reasoning.clone())
        .declaring_stop_tokens(ports_bag.stop_tokens.clone());
    if let Some(reader) = ports_bag.images.clone() {
        entry = entry.reading_images(reader);
    }
    // An encoder model has no continuation: a generation request for it is refused by identity at
    // step 2 rather than after a prefill (review LOW-7).
    if ports_bag.encoder != EncoderDeclaration::None {
        entry = entry.answering_encoder_requests_only();
    }
    // A reranker's pairs are rendered by the template its model card writes.
    match ports_bag.encoder {
        EncoderDeclaration::ScoreRow => {
            entry =
                entry.declaring_rerank(tenta_serving::encoder_model::RerankScoring::CrossEncoder(
                    tenta_serving::encoder_model::RerankTemplate::nemotron_pair()
                        .map_err(refusal_as_io)?,
                ));
        }
        EncoderDeclaration::FirstPositionClassifier => {
            entry =
                entry.declaring_rerank(tenta_serving::encoder_model::RerankScoring::CrossEncoder(
                    tenta_serving::encoder_model::RerankTemplate::roberta_pair()
                        .map_err(refusal_as_io)?,
                ));
        }
        EncoderDeclaration::Listwise { document, query } => {
            entry = entry.declaring_rerank(tenta_serving::encoder_model::RerankScoring::Listwise(
                tenta_serving::encoder_model::ListwiseTemplate::jina_reranker_v3(
                    (LISTWISE_DOCUMENT_MARKER.to_owned(), document),
                    (LISTWISE_QUERY_MARKER.to_owned(), query),
                ),
            ));
        }
        EncoderDeclaration::YesNo { .. } => {
            entry =
                entry.declaring_rerank(tenta_serving::encoder_model::RerankScoring::CrossEncoder(
                    tenta_serving::encoder_model::RerankTemplate::qwen3_yes_no(
                        tenta_serving::encoder_model::QWEN3_RERANK_INSTRUCTION,
                    )
                    .map_err(refusal_as_io)?,
                ));
        }
        EncoderDeclaration::None
        | EncoderDeclaration::Pooling { .. }
        | EncoderDeclaration::MeanPooling { .. }
        | EncoderDeclaration::ProjectedMeanPooling => {}
    }
    Ok(entry)
}

/// **Where a model's move pool is reserved** ([`ServingPorts`]'s `move_pool`).
#[derive(Clone, Debug)]
enum MovePoolReserved {
    /// By the runtime, once its tiers are open: a one-shot command's (`run`, `bench`, `gate`) and a test's.
    ByTheRuntime,
    /// Right after the model's load, before the next load began: what it reserved (`None`: nothing), which the runtime
    /// adopts.
    AfterTheLoad(Option<tenta_serving::tier_moves::MovePool>),
}

/// **The `move_pool` start line of a model** (or a replica): the share its tiers asked, the plan's figure, what was
/// reserved and how long it took, the cut, and, only where the cut is `refused`, why (`refused="<the backend's refusal
/// and its group 39 reason>"`).
fn move_pool_line(
    model: &str,
    pool: &tenta_serving::tier_moves::MovePool,
    planned: Option<u64>,
) -> String {
    let refused = match (pool.cut_by, pool.refused.as_deref()) {
        (Some(tenta_serving::tier_moves::MovePoolCut::Refused), Some(text)) => {
            format!(" refused=\"{}\"", text.replace('"', "'"))
        }
        _ => String::new(),
    };
    format!(
        "tenta serve move_pool model={model} share={} planned={} reserved={} chunks={} staging={} \
         memory={} touched_ms={:.1} registered_ms={:.1} cut_by={} memory_budget={}{refused}",
        pool.share,
        planned.map_or_else(|| "none".to_owned(), |bytes| bytes.to_string()),
        pool.reserved,
        pool.chunks,
        // the pool past the memory tier's budget: a disk's staging (DISK_STAGING_CHUNKS), the reads' and streams' chunks
        pool.reserved.saturating_sub(pool.memory_budget),
        // the backend's own memory (ABI 76's lent regions) or the host's pages registered with it
        if pool.lent { "lent" } else { "host" },
        pool.touched.as_secs_f64() * 1e3,
        pool.registered.as_secs_f64() * 1e3,
        pool.cut_by
            .map_or("none", tenta_serving::tier_moves::MovePoolCut::name),
        pool.memory_budget
    )
}

/// **What a pass of the serve round does once it has seated what it can.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AfterSeating {
    /// Read and seat again before anything steps, backing off first where nothing answers the wait.
    RouteAgain { back_off: bool },
    /// Every model's seats and queue are empty: the round ends.
    End,
    /// Something is seated: a model takes its turn.
    Turn,
}

/// What the round does after a model's turn ([`after_an_idle_turn`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IdleTurn {
    /// The turn stepped, nothing is open on the model, or its driver has a turn to take now: the round goes on.
    Goes,
    /// A seat waits (its retry after a `BUSY` that moved nothing, or its return from the swap store): the round
    /// sleeps `sleep` first, and the model is charged `owed`, the time to its retry, so the rotation does not pick it
    /// again before the others.
    Waits { sleep: Duration, owed: Duration },
    /// The driver holds nothing that can still produce an outcome: the model's open requests are ended through the
    /// driver and answered.
    Dead,
}

/// **An idle turn with a request still open is dead only where its driver has nothing left to do** (the 3090's
/// two-model cell of 2026-11-19 and the review of c7cb7cf4b: a lone seat waiting for its retry was taken for a dead
/// round, answered `500` and dropped while the driver held it; and so were a seat the capacity stop had just ended,
/// not yet closed, and a seat a swap had just lifted). `idle_and_open` is a turn that stepped nothing with a request
/// open on the model; `business` what its driver still has to do (`ConcurrentServing::idle_business`). A waiting seat
/// is slept to only where nothing else in the round can advance (`others_advance`: another model with something
/// seated, a queued request, an import moving): until its retry and at most `STEP_BUSY_SLEEP_MOST`, so a request
/// gathered meanwhile waits no longer than that; otherwise `ROOM_RETRY_LEAST`, so two waiting models do not spin.
fn after_an_idle_turn(
    idle_and_open: bool,
    business: tenta_serving::concurrent::IdleBusiness,
    others_advance: bool,
    now: Instant,
) -> IdleTurn {
    use tenta_serving::concurrent::IdleBusiness;
    if !idle_and_open {
        return IdleTurn::Goes;
    }
    match business {
        IdleBusiness::Nothing => IdleTurn::Dead,
        IdleBusiness::Again => IdleTurn::Goes,
        IdleBusiness::Until(at) => {
            let owed = at.saturating_duration_since(now);
            let sleep = if others_advance {
                ROOM_RETRY_LEAST
            } else {
                owed.clamp(ROOM_RETRY_LEAST, STEP_BUSY_SLEEP_MOST)
            };
            IdleTurn::Waits { sleep, owed }
        }
    }
}

/// The longest the round sleeps to a waiting seat's retry in one go ([`after_an_idle_turn`]): what a request
/// gathered meanwhile waits at most.
const STEP_BUSY_SLEEP_MOST: Duration = Duration::from_millis(10);

/// **The round goes on while anything is queued, seated or not** (AMD's case of 2026-11-18: a 155K request waiting
/// `prefetching` behind the only open seat was dropped, its connection closed with no answer, when that seat finished and
/// the round ended): with nothing seated anywhere a queued request (a prefetch, room on its way, the tenant's concurrency,
/// a blocked head, each answered by its own deadline) or one waiting for another model's room is asked again after a
/// back-off; a request handed back or room given is asked again at once; the round ends only once every seat and every
/// queue is empty (a round with a connection budget too: past its budget nothing more is read, so its queues empty).
const fn after_seating(
    nothing_open: bool,
    queued: bool,
    room_asked: bool,
    gave: bool,
    handed_back: bool,
) -> AfterSeating {
    let waits = (room_asked || queued) && nothing_open;
    if handed_back || gave || waits {
        return AfterSeating::RouteAgain {
            back_off: waits && !gave,
        };
    }
    if nothing_open {
        AfterSeating::End
    } else {
        AfterSeating::Turn
    }
}

/// **Tells `runtime` of the requests that wait beside the one it is asked for** (ABI 95): how many of `queue` would take a seat
/// now, `nobody` of the model in flight or somebody, and, where any would, every queued generation prompt read so far.
fn tell_requests_behind<'queue>(
    queue: impl Iterator<Item = &'queue Waiting> + Clone,
    put_off: &std::collections::HashMap<u64, PutOff>,
    nobody: bool,
    runtime: &tenta_serving::ExecutorFlowRuntime,
) {
    let (epoch, coming) = (runtime.prefix_leader_epoch(), runtime.side_table_coming());
    let behind = would_take_a_seat(
        queue
            .clone()
            .map(|client| (client.ticket, client.request.service())),
        put_off,
        |wait| wait.stands(epoch, nobody, coming),
    );
    let prompts = queue
        .filter(|client| {
            behind > 0 && client.request.service() == tenta_serving::ServiceClass::Generation
        })
        .filter_map(|client| client.routing.as_ref())
        .map(|routing| (routing.asking, std::sync::Arc::clone(&routing.tokens)))
        .collect();
    runtime.note_requests_behind(behind, prompts);
}

/// The requests of `queued` that would take a seat at once: not one put off for a leader's publication or a side table while
/// that `stands`, nor an embedding or a reranking, which holds no seat past its pass.
fn would_take_a_seat(
    queued: impl Iterator<Item = (u64, tenta_serving::ServiceClass)>,
    put_off: &std::collections::HashMap<u64, PutOff>,
    stands: impl Fn(PutOff) -> bool,
) -> usize {
    use tenta_serving::ServiceClass::{Embedding, Reranking};
    queued
        .filter(|(_, service)| !matches!(service, Embedding | Reranking))
        .filter(|(ticket, _)| !put_off.get(ticket).is_some_and(|wait| stands(*wait)))
        .count()
}

/// **What a request put off waits for**, holding nobody behind it: it is offered a seat again once that is over, so it costs
/// no admission work a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PutOff {
    /// A leader's publication (TF-P02-120), put off at this epoch of its model
    /// ([`tenta_serving::ExecutorFlowRuntime::prefix_leader_epoch`]): with nobody in flight there is no leader.
    Leader(u64),
    /// Its model's side table on its way into memory, whoever is in flight.
    SideTable,
}

impl PutOff {
    /// Whether it still waits, at its model's `epoch` now, with nobody of it in flight or somebody, its side table
    /// `coming` or not.
    const fn stands(self, epoch: u64, nobody_in_flight: bool, coming: bool) -> bool {
        match self {
            Self::Leader(at) => at == epoch && !nobody_in_flight,
            Self::SideTable => coming,
        }
    }
}

/// **The runtime one driver steps through**: the seats' residency, the prefix cache's tree and its
/// tiers, the parked prefixes, speculation's tally and the output transforms. `serve` builds one for
/// the life of the server; a one-shot composition builds one for all of its passes
/// ([`ResidentServing::serve_clients`]), so a pass finds what an earlier pass left on the device in
/// the tree that put it there, and can reuse it or give it back.
fn assemble_runtime(
    ports_bag: &ServingPorts,
    (executor, tower): (
        tenta_serving::SharedExecutor,
        Option<tenta_serving::SharedExecutor>,
    ),
    versions: PinnedVersions,
    program: Selection,
) -> io::Result<Assembly> {
    let seats = declared_seats(&executor).map_err(refusal_as_io)?;
    // **The encoder port, from the admitted model's declaration** (TF-P02-079, ADR-0043). It
    // borrows the last seat until a driver lends it the seat it found free.
    let scratch =
        tenta_serving::RequestSlotId::new(u32::try_from(seats.saturating_sub(1)).unwrap_or(0));
    let encoder_model = match ports_bag.encoder {
        EncoderDeclaration::None => ServedEncoder::Refused(NoEncoderModel {
            versions: versions.clone(),
        }),
        EncoderDeclaration::Pooling { hidden } => {
            ServedEncoder::Executor(tenta_serving::encoder_model::ExecutorEncoderModel::pooling(
                Rc::clone(&executor),
                scratch,
                hidden,
                versions.clone(),
            ))
        }
        EncoderDeclaration::MeanPooling { hidden } => ServedEncoder::Executor(
            tenta_serving::encoder_model::ExecutorEncoderModel::mean_pooling(
                Rc::clone(&executor),
                scratch,
                hidden,
                versions.clone(),
            ),
        ),
        EncoderDeclaration::ProjectedMeanPooling => {
            let projection = ports_bag.embedding_projection.clone().ok_or_else(|| {
                io::Error::other("a projected embedding whose file carried no output head")
            })?;
            ServedEncoder::Executor(
                tenta_serving::encoder_model::ExecutorEncoderModel::projected_mean_pooling(
                    Rc::clone(&executor),
                    scratch,
                    projection,
                    versions.clone(),
                ),
            )
        }
        EncoderDeclaration::ScoreRow => {
            let row = ports_bag.score_row.clone().ok_or_else(|| {
                io::Error::other("a score-row reranker whose file carried no row")
            })?;
            ServedEncoder::Executor(
                tenta_serving::encoder_model::ExecutorEncoderModel::score_row(
                    Rc::clone(&executor),
                    scratch,
                    row,
                    versions.clone(),
                ),
            )
        }
        EncoderDeclaration::FirstPositionClassifier => {
            let classifier = ports_bag.classifier.clone().ok_or_else(|| {
                io::Error::other("a first-position classifier whose file carried no head")
            })?;
            ServedEncoder::Executor(
                tenta_serving::encoder_model::ExecutorEncoderModel::first_position_classifier(
                    Rc::clone(&executor),
                    scratch,
                    classifier,
                    versions.clone(),
                ),
            )
        }
        EncoderDeclaration::Listwise { .. } => {
            let projector = ports_bag.listwise_projector.clone().ok_or_else(|| {
                io::Error::other("a listwise reranker whose file carried no projector")
            })?;
            ServedEncoder::Executor(
                tenta_serving::encoder_model::ExecutorEncoderModel::listwise(
                    Rc::clone(&executor),
                    scratch,
                    projector,
                    versions.clone(),
                ),
            )
        }
        EncoderDeclaration::YesNo { yes, no } => {
            ServedEncoder::Executor(tenta_serving::encoder_model::ExecutorEncoderModel::yes_no(
                Rc::clone(&executor),
                scratch,
                yes,
                no,
                versions.clone(),
            ))
        }
    };

    let peaks: Rc<RefCell<Vec<(u64, u32, f32)>>> = Rc::new(RefCell::new(Vec::new()));
    let transform_peaks = Rc::clone(&peaks);
    let installed: Rc<RefCell<Option<&'static str>>> = Rc::new(RefCell::new(None));
    let transform_installed = Rc::clone(&installed);
    let response_format: Rc<RefCell<Option<&'static str>>> = Rc::new(RefCell::new(None));
    let transform_format = Rc::clone(&response_format);
    // The vocabulary a constrained request is compiled against, taken once here and shared by every
    // request the composition answers. `None` on a composition with no model file.
    let vocabulary = ports_bag.vocabulary.clone();
    let soft_cap = ports_bag.soft_cap;
    let runtime = ExecutorFlowRuntime::over(
        executor,
        ports_bag.clock,
        Box::new(move |parameters| {
            let transforms = OrderedTransforms::for_request(
                program,
                parameters,
                Rc::clone(&transform_peaks),
                vocabulary.as_ref(),
                soft_cap,
            )?;
            if let Ok(mut slot) = transform_installed.try_borrow_mut() {
                *slot = Some(transforms.program_name());
            }
            if let Ok(mut slot) = transform_format.try_borrow_mut() {
                *slot = Some(transforms.response_format());
            }
            Ok(Box::new(transforms) as Box<dyn OutputTransformStep>)
        }),
    )
    .map_err(refusal_as_io)?
    // **What the prefix cache keeps below the device** (ADR-0054): host memory and a local disk,
    // per served model; a disk directory another process holds is refused here by name.
    .over_cache_tiers(ports_bag.cache_tiers.clone())
    .map_err(refusal_as_io)?
    .on_live_grid(ports_bag.live_grid)
    .on_radix_grid(ports_bag.radix_grid)
    .reusing_prefixes(ports_bag.reusing)
    // **`--prefix-cache`: the shared prompt prefix cache, on unless said off** (ADR-0052). The
    // runtime asks for it only of an executor whose seats rewind and whose backend shares.
    .caching_prefixes(ports_bag.caching)
    // **A newcomer waits for an in-flight leader's publication of the prompt it shares**
    // (TF-P02-120), on by default; `--diagnostics no-prefix-leader-hold` turns it off
    // (measurement only).
    .waiting_for_prefix_leaders(!crate::diagnostics::host_on("no-prefix-leader-hold"))
    // **`--swap-ram 0`: no request is swapped out** (ADR-0055); on otherwise.
    .swapping_seats(ports_bag.swapping)
    // **a counted exception's seats laid out by lanes take their whole reach at their open** (no swap road covers growth)
    .promising_whole_reach(ports_bag.whole_reach)
    // **`ADR-0010`: blending is off unless an operator wrote it here.** There is no "auto".
    .blending_prefixes(ports_bag.blending)
    // **`--batched-decode`: one dispatch for several requests, and off unless said.** The runtime
    // decides whether the mode is declared; the backend decides, from its own measured floor, how
    // many requests make it worth taking.
    .batching_decode(ports_bag.batching)
    // **`--speculation`: prompt-lookup drafting, on unless said off** (TF-P02-021). The runtime
    // decides per request whether it applies: greedy, plain text, a seat that rewinds.
    .speculating(ports_bag.speculation)
    .with_widest_verify_pass(match ports_bag.widest_verify_pass {
        0 => tenta_serving::execute::SPECULATION_PASS_MOST_ROWS,
        rows => rows,
    })
    .recomputing_after_blend(ports_bag.blend_recompute)
    .map_err(refusal_as_io)?
    // **What a warm seat may be reused across, declared once here.** `ADR-0009` point 3: nothing
    // crosses a security context unless a deployment says so, and this is where an operator's
    // `--share-prefixes` arrives. A composition that never mentions it gets `Disabled`.
    .sharing_prefixes(ports_bag.sharing);
    // **The vision tower, paired with the model once both are sealed** (TF-P02-136, ADR-0065 §5):
    // `attach_tower`, slot zero of both, every seat `s` of the model reading tower seat `s`. A
    // refusal stops the server: it was started to read images.
    let runtime = match tower {
        Some(tower) => runtime.with_tower(tower).map_err(refusal_as_io)?,
        None => runtime,
    };
    // **The model's move pool, reserved once at start** (owner decision of 2026-11-18): the memory tier's share (and a disk
    // stream's two chunks) allocated, touched and registered, never while serving. Every road of `serve` reserved it right
    // after the model's load, before the next load (AMD's coordinator, 2026-11-18), and the runtime adopts it here,
    // cutting its memory tier as the reservation was cut; `run`, `bench` and `gate` build this same runtime and reserve it
    // here. Never past what the load's plan told the backend (the plan role `move-pool`, ADR-0050 amendment of 2026-11-18):
    // a share past it is cut to it, `cut_by=plan`.
    match ports_bag.move_pool.clone() {
        MovePoolReserved::AfterTheLoad(Some(pool)) => {
            let _adopted = runtime.adopt_move_pool(pool);
        }
        MovePoolReserved::AfterTheLoad(None) => {}
        MovePoolReserved::ByTheRuntime => {
            let planned = crate::precision::planned_move_pool();
            if let Some(pool) = runtime.reserve_move_pool(planned).map_err(refusal_as_io)? {
                detail!(
                    "{}",
                    move_pool_line(&ports_bag.catalog.name, &pool, planned)
                );
            }
        }
    }

    Ok(Assembly {
        runtime,
        encoder_model,
        results: NoResultCache,
        audit: CountingAudit::default(),
        peaks,
        installed,
        response_format,
    })
}

/// **What a test process was started as, so the entry will answer it.**
///
/// `serve_through_entry` refuses a process that never declared a command, which is the point of the
/// guard — and a test binary has no `main` to declare one. The first version put the declaration in
/// `ResidentServing::over_ports`, which covered the tests that build a runner and left sixteen that
/// call `serve_through_entry` directly relying on some *other* test declaring first. They passed in
/// a full run and failed alone, and the suite flaked about one run in five. A critic measured both.
///
/// So it is one function, called from both places that need it, and it declares `serve` — a command
/// the entry admits, and the same value whichever caller gets there first, because `OnceLock` keeps
/// the first.
#[cfg(test)]
pub(crate) fn a_test_process_serves() {
    crate::declare_the_command(crate::Command::Serve);
}

/// **The call this whole round exists for**: one request through `ServingEntry::serve`.
///
/// Everything after this line is the core's: authentication, the security context, validation,
/// version pinning, the template, the tokenizer, the fingerprint, the cache lookup, admission with
/// the durability class, all five reservations, the slot lease, prefill with a commit per chunk, the
/// decode loop with a commit per step, chapter 21's transforms on the whole row, emission after the
/// commit that produced it, the state publication, the leases going back and the accounting.
///
/// **And the one that has to refuse.** The guard in [`ResidentServing::over`] covers every executor
/// this tree builds, which a critic confirmed by enumeration — and then pointed out that the
/// enumeration is a fact about the source and not a rule: `tenta_serving::ModelStepExecutor` is
/// `pub`, this function is `pub`, and `BackendDeclarations` is a plain struct literal built from
/// outside its crate, so a `gate`-arm helper can supply its own executor and walk in. Guarding the
/// *construction* of an executor cannot see that; guarding the *entry* can, because there is one
/// way in and this is it.
#[allow(clippy::too_many_arguments)]
fn serve_through_entry(
    ports_bag: &ServingPorts,
    executor: tenta_serving::SharedExecutor,
    versions: PinnedVersions,
    resident: &PassRuntime,
    rules: tenta_serving::concurrent::BackendRules,
    prompt: &[usize],
    predict: usize,
    program: Selection,
    framing: DeclaredFraming,
    text_prompt: Option<&str>,
    sampling: RequestedSampling,
    max_output_tokens: MaxOutputTokens,
    clients: usize,
) -> io::Result<Vec<Served>> {
    crate::admits_a_serving_composition()?;
    if clients == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a pass with no client answers nothing",
        ));
    }
    let context_window = prompt.len().saturating_add(one_shot_output_tokens(predict));
    let ports = ports_bag.installed(text_prompt.is_some())?;
    // **A fresh entry a pass, over the composition's one runtime** (see [`PassRuntime`]).
    let entry = serving_entry(ports_bag, &executor, &versions, framing, max_output_tokens)?;
    let mut held = resident.0.try_borrow_mut().map_err(|_| {
        io::Error::other("a pass was asked of a composition while another pass was running")
    })?;
    if let Some((built_for, _)) = held.as_ref()
        && *built_for != program
    {
        return Err(io::Error::other(format!(
            "this composition's passes answer with {built_for:?}, and a pass asked for {program:?}: \
             a composition answers one selection"
        )));
    }
    if held.is_none() {
        *held = Some((
            program,
            assemble_runtime(ports_bag, (executor, None), versions, program)?,
        ));
    }
    let assembly = &mut held
        .as_mut()
        .ok_or_else(|| io::Error::other("the composition's runtime was not built"))?
        .1;
    // **What a pass reports is its own**: the audit, the row peaks and the installed program start
    // empty every pass, and speculation is counted from where the last pass left it.
    assembly.audit = CountingAudit::default();
    assembly.peaks.borrow_mut().clear();
    *assembly.installed.borrow_mut() = None;
    *assembly.response_format.borrow_mut() = None;
    let speculation_before = assembly.runtime.speculation_counts();
    let answered = serve_pass(
        ports_bag,
        &ports,
        assembly,
        entry,
        rules,
        (prompt, context_window, predict),
        program,
        text_prompt,
        sampling,
        clients,
    )
    .map(|mut served| {
        let speculation = assembly
            .runtime
            .speculation_counts()
            .map(|after| speculation_before.map_or(after, |before| after.since(&before)));
        for answer in &mut served {
            answer.speculation = speculation;
        }
        served
    });
    // **A pass that failed leaves nothing to the next**: its seats may stand mid-request in the
    // runtime, so the next pass builds the runtime again.
    if answered.is_err() {
        *held = None;
    }
    answered
}

/// One pass of [`serve_through_entry`] over the composition's runtime.
#[allow(clippy::too_many_arguments)]
fn serve_pass(
    ports_bag: &ServingPorts,
    ports: &InstalledPorts<'_>,
    assembly: &mut Assembly,
    entry: ServingEntry,
    rules: tenta_serving::concurrent::BackendRules,
    (prompt, context_window, predict): (&[usize], usize, usize),
    program: Selection,
    text_prompt: Option<&str>,
    sampling: RequestedSampling,
    clients: usize,
) -> io::Result<Vec<Served>> {
    // **The driver `tenta serve` drives**, built by the function that builds it there: the same
    // slice, the same batched prefill call, the same mixed rounds, and every word the driver
    // chooses between turn by turn. A command line request is a seat of it like a socket's.
    let mut serving = seat_pool(entry, &assembly.runtime, rules)?;

    let content = match text_prompt {
        Some(text) => text.to_owned(),
        None => prompt_as_identifiers(prompt),
    };
    // The run's own two numbers, as request overrides: `max-tokens` is the pass's own
    // ([`one_shot_output_tokens`]), which the composition's ceiling admits ([`MaxOutputTokens::for_one_shot`]).
    let mut request = ServingRequest::generation(
        ports_bag.operator.presented(),
        LOCAL_MODEL,
        vec![PromptTurn::of("user", &content)],
    )
    .overriding(
        ConfigKey::MaxTokens,
        u64::try_from(one_shot_output_tokens(predict)).unwrap_or(u64::MAX),
    )
    .overriding(
        ConfigKey::ContextWindowTokens,
        u64::try_from(context_window).unwrap_or(u64::MAX),
    )
    .with_response_format(sampling.response_format.clone());
    if let Some(seed) = sampling.seed {
        request = request.with_seed(seed);
    }
    // The two keys that decide which of chapter 21's programs the core installs, written only when
    // the caller asked for them, or where nobody named a sampling and the command answers greedily. An unconditional `overriding` here would make every request an
    // overriding request and would put this binary's idea of the default above the configuration
    // hierarchy's, which is the level `ARCH-CONFIG` gives the answer to.
    if let Some(milli) = sampling.temperature_of(&ports_bag.sampling) {
        request = request.overriding(ConfigKey::TemperatureMilli, milli);
    }
    if let Some(milli) = sampling.top_p_milli {
        request = request.overriding(ConfigKey::TopPMilli, milli);
    }

    // Every client is seated before the first turn, as a server's round seats the clients that
    // arrived together, so `clients` requests are in flight at once and the driver's batched steps
    // carry them in one call.
    //
    // **A seat put off for a prefix leader waits for it, as `serve`'s queue does** (TF-P02-120; Spark's `bench
    // --clients 8` at 512 tokens with prefix reuse on exited on the hold's sentence): identical prompts meet the
    // first one's publication, which is a wait by design. The put-off request is seated again once the leader epoch
    // moves (the driver advancing meanwhile; a leader that writes nothing for `PREFIX_LEADER_PATIENCE` is dropped,
    // which moves it), or at once without the hold where nobody is in flight to wait on, as `serve` does.
    let mut collected = Vec::with_capacity(clients);
    for _ in 0..clients {
        loop {
            let transport = tenta_serving::SharedCollectingTransport::new();
            match serving.seat(
                &request,
                ports,
                &mut assembly.runtime,
                &ports_bag.clock,
                &mut assembly.audit,
                Box::new(transport.clone()),
            ) {
                Ok(id) => {
                    collected.push((id, transport));
                    break;
                }
                Err(ServingRefusal::PrefixLeaderPrefilling { .. }) => {
                    if serving.in_flight() == 0 {
                        assembly.runtime.waive_next_leader_hold();
                        continue;
                    }
                    let epoch = assembly.runtime.prefix_leader_epoch();
                    while assembly.runtime.prefix_leader_epoch() == epoch && serving.in_flight() > 0
                    {
                        let turn = serving
                            .advance(&assembly.runtime, &ports_bag.clock, &mut assembly.audit)
                            .map_err(refusal_as_io)?;
                        if turn == Turn::Idle {
                            match serving.next_busy_retry() {
                                Some(at) => std::thread::sleep(
                                    at.saturating_duration_since(std::time::Instant::now()),
                                ),
                                // nothing the driver can do moves the leader now (the one in flight swapped
                                // out, say): seat without the hold rather than asking again every turn (the
                                // review of 8318515df, its Low 1)
                                None => {
                                    assembly.runtime.waive_next_leader_hold();
                                    break;
                                }
                            }
                        }
                    }
                }
                Err(refusal) => return Err(refusal_as_io(refusal)),
            }
        }
    }
    serving
        .run_to_completion(&assembly.runtime, &ports_bag.clock, &mut assembly.audit)
        .map_err(refusal_as_io)?;
    // **A run that failed says why**: the driver answers a failed seat with its refusal in
    // `take_failures`, and a caller that read only the answers would report a missing one.
    if let Some((_, refusal)) = serving.take_failures().into_iter().next() {
        return Err(refusal_as_io(refusal));
    }
    let mut answers = serving.take_answers();
    let sampling_program = sampling_program_of(assembly)?;
    let response_format = response_format_of(assembly)?;
    let mut served = Vec::with_capacity(clients);
    for (id, transport) in collected {
        let at = answers
            .iter()
            .position(|answer| answer.request() == id)
            .ok_or_else(|| io::Error::other("a seated request finished without its answer"))?;
        let answer = answers.remove(at);
        served.push(Served {
            answer,
            delivered: transport.text(),
            reasoning: transport.reasoning(),
            audit_allowed: assembly.audit.allowed(),
            audit_denied: assembly.audit.denied(),
            secure_time: ports_bag.secure_time,
            program,
            row_peaks: assembly.peaks.borrow().clone(),
            sampling_program,
            response_format,
            speculation: assembly.runtime.speculation_counts(),
        });
    }
    Ok(served)
}

/// **Warms one model's pool before its first request** (the memory plan's S3, its first stage): a scratch seat is promised
/// one served window and the padding an opening is promised (`tenta_serving::opening_padding`), the promise is dropped
/// and the seat given back, so a backend whose pool grows on demand maps the window now (NVIDIA maps a promise at
/// `reserve_seat` and keeps a lone workspace's room mapped) and the first request finds it; a window the pool cannot promise is promised what it can. The device's free memory and the
/// pool's mapped bytes (`get_seat_capacity`'s placement report) are read before and after, and the start line names them with
/// the warm-up's time: `tenta serve pool_warmup model=.. window=.. secs=.. card_free_before=.. card_free_after=..
/// mapped_before=.. mapped_after=..`. Nothing is run through a pass yet (the widest prompt pass, the batched decode and a
/// verify are S3's next stage, which measures the transient).
///
/// # Errors
/// A seat word the backend refuses.
fn warm_the_pool(
    name: &str,
    executor: &tenta_serving::SharedExecutor,
    window: usize,
) -> io::Result<()> {
    let started = Instant::now();
    let mut executor = executor
        .try_borrow_mut()
        .map_err(|_| io::Error::other("the executor was borrowed while its pool was warmed"))?;
    let before = executor.placement_now();
    let lifecycle = executor.seat_lifecycle();
    let slot = if lifecycle {
        executor.acquire_seat().map_err(refusal_as_io)?
    } else {
        tenta_serving::RequestSlotId::new(0)
    };
    let chunk = crate::backend::chunk_shape().prefill_chunk();
    // the padding an opening is promised past its prompt (the backend's least prefill chunk where it states one): a pool
    // fitted to one window and that padding is not short of a window
    let mut promised = window.saturating_add(tenta_serving::opening_padding(&*executor, chunk));
    // **A pool that cannot back one window is promised what it can** (AMD's two R9700s: the 27B MXFP4's 262,144 positions
    // against an 8.05 GB `P`): the shortfall's room in blocks, as positions in the proportion the answer gives
    let mut short_of_window = false;
    if let Some((wanted, room)) = executor
        .reserve_seat(slot, promised)
        .map_err(refusal_as_io)?
    {
        short_of_window = true;
        // whole blocks of the positions a block holds in the answer's proportion, one block short of the room (a
        // promise past it by a fraction of a block is refused again)
        promised = room
            .saturating_sub(1)
            .saturating_mul(promised / wanted.max(1));
        // a backend's room may not count every record of `P` its seat would also take (AMD's DSpine beside one card's
        // window): a refused promise is halved until one is taken, at most the window's twenty halvings
        let mut taken = false;
        for _ in 0..20 {
            if promised == 0 {
                break;
            }
            if executor
                .reserve_seat(slot, promised)
                .map_err(refusal_as_io)?
                .is_none()
            {
                taken = true;
                break;
            }
            promised /= 2;
        }
        if !taken {
            promised = 0;
        }
    }
    // **A pool that holds no request at all refuses the start** (one RTX 3090, 2026-12-26: at 1,250 and 1,290 MiB the server
    // started and answered every request 400 "can give it at most 0"): nothing is seated and the model is alone on its
    // device, so what a prompt of one token is refused now it is refused for good. Room another process holds may come back
    let least = tenta_serving::opening_padding(&*executor, chunk).saturating_add(1);
    if promised == 0
        && let Some((wanted, room)) = executor.reserve_seat(slot, least).map_err(refusal_as_io)?
        && !executor.reserve_room_short(wanted, room)
    {
        executor.release_seat(slot).map_err(refusal_as_io)?;
        if lifecycle {
            executor.retire_seat(slot).map_err(refusal_as_io)?;
        }
        return Err(io::Error::other(format!(
            "{name}: the memory of this start holds no request: a prompt of one token may need {wanted} blocks, and beside one \
             seat's records and the pass's working memory the key and value pool gives {room}; write a larger --vram"
        )));
    }
    // **The passes run once inside the promise** (S3's second stage): one prompt chunk of the widest width a call takes
    // and one decode step on the scratch seat, so what the backend builds at a pass's first run (its scratch's first touch,
    // the driver's lazy state, a first graph) exists before the readings below; the tokens are the vocabulary's second id,
    // the bits are thrown away, and the seat is cut to nothing with the release
    let drafting = executor.drafts();
    let passes = if promised >= chunk.saturating_add(64) && executor.vocabulary() > 1 {
        executor.open_request(slot, drafting);
        let tokens = vec![1u32; chunk];
        let ran = executor
            .prefill(slot, &tokens, 0, true)
            .and_then(|_| executor.decode(slot, 1, chunk as u64));
        ran.is_ok()
    } else {
        false
    };
    // **and, with a drafter attached, its first draft and a verify round of the widest run** (AMD, 2026-11-15: the verify
    // width's graph is built at its first round, the very cost to take off the first request), kept to its anchor
    let verified = passes && drafting && {
        let limit = executor
            .drafter_verify_rows()
            .first()
            .copied()
            .unwrap_or(16)
            .saturating_sub(1)
            .max(1);
        match executor.draft(slot, 1, limit) {
            Ok(proposals) if !proposals.is_empty() => {
                let mut tokens = vec![1u32];
                tokens.extend(proposals);
                let run = tenta_serving::execute::DraftRun {
                    slot,
                    position: chunk as u64 + 1,
                    tokens,
                };
                let ran = executor.verify_run(&run).is_ok();
                ran && executor.commit_verified(slot, 1).is_ok()
            }
            _ => false,
        }
    };
    executor.release_seat(slot).map_err(refusal_as_io)?;
    if lifecycle {
        executor.retire_seat(slot).map_err(refusal_as_io)?;
    }
    // a seat promised nothing took nothing: a seat that is a record taken whole at `acquire_seat` and cut at its window
    // (the CPU, Spark 2026-11-15) has nothing to map ahead
    if promised == 0 {
        println!(
            "tenta serve pool_warmup=skipped model={name} reason=no-window-promised-to-a-fresh-seat"
        );
        return Ok(());
    }
    let after = executor.placement_now();
    let figure = |reading: Option<(u64, u64)>, part: fn((u64, u64)) -> u64| {
        reading.map_or_else(|| "-".to_owned(), |reading| part(reading).to_string())
    };
    // what the passes made the process hold that is not the pool: the fall in free memory less the pool's growth
    let transient = before
        .zip(after)
        .map(|((free0, mapped0), (free1, mapped1))| {
            free0
                .saturating_sub(free1)
                .saturating_sub(mapped1.saturating_sub(mapped0))
        });
    detail!(
        "tenta serve pool_warmup model={name} window={window} promised={promised} short_of_window={} passes={} secs={:.3} \
         card_free_before={} card_free_after={} mapped_before={} mapped_after={} measured_transient={}",
        u8::from(short_of_window),
        match (passes, verified) {
            (true, true) => "prompt,decode,draft,verify",
            (true, false) => "prompt,decode",
            _ => "none",
        },
        started.elapsed().as_secs_f64(),
        figure(before, |(free, _)| free),
        figure(after, |(free, _)| free),
        figure(before, |(_, mapped)| mapped),
        figure(after, |(_, mapped)| mapped),
        transient.map_or_else(|| "-".to_owned(), |bytes| bytes.to_string()),
    );
    // **A named check, never a refusal** (AMD, 2026-11-15): what the device holds beside the pool after the passes
    // (`start_free - free1 - mapped1`, the transient in it) and `P` against the ceiling; a map the device refuses later is
    // the backends' run-time shrink
    if let (Some((ceiling, start_free, p, unified)), Some((free1, mapped1))) =
        (crate::memory_ceiling::one_budget_noted(), after)
    {
        // **on a unified device the device's own figures** (the Mac's Bielik starts of 2026-11-20: the host's fall since
        // the start, which this compared with the DEVICE ceiling, also counts what the server holds in host memory alone,
        // and printed a false 1.5 GB over): the post-load check's holding beside the pool, plus what the passes added on
        // the device, its free figure before and after them, one source at two instants (Spark on the GB10: a first
        // reading of MemAvailable against a cuMemGetInfo after the passes gave a false 66 GB over, which is why no
        // reading of the start is mixed with one of now). The host-only part is printed, never lost sight of: it is
        // real memory of the device, the process's own, under `--vram`'s ceiling on one memory (the owner, 2026-12-06)
        let unified_figures = (unified)
            .then(|| {
                let loaded = crate::memory_ceiling::held_beside_the_pool_noted()?;
                let (free0, mapped0) = before?;
                let host_fell = crate::memory_ceiling::ram()
                    .map(|ram| ram.figures().0)
                    .zip(crate::backend::cpu_system_memory().available())
                    .map_or(0, |(start, now)| start.saturating_sub(now));
                let (held, machine_host_only) =
                    crate::memory_ceiling::unified_held_after_the_warm_up(
                        loaded,
                        (free0.saturating_sub(free1), mapped1.saturating_sub(mapped0)),
                        (host_fell, mapped1),
                    );
                // **the host-only part from the process's own figure where the plan read it so and the device is
                // inside that figure** (design B, the Apple GPU): the figure less what the device has allocated now
                // by its own counter (the plan's definition; the holding beside the pool and the mapped pool where
                // the counter is unread) and less the host tables its price charges. Elsewhere the machine's fall,
                // as before
                let host_only = if crate::memory_ceiling::process_figure_noted() == Some(true) {
                    crate::memory_ceiling::other_of_the_process(
                        crate::backend::process_resident_bytes(),
                        crate::backend::device_allocated_now()
                            .unwrap_or_else(|| held.saturating_add(mapped1))
                            .saturating_add(crate::backend::host_bytes_priced_on_device()),
                        0,
                        machine_host_only,
                    )
                } else {
                    machine_host_only
                };
                Some((held, host_only))
            })
            .flatten();
        let (held_nonpool, host_only) = match unified_figures {
            Some((held, host_only)) => (held, Some(host_only)),
            // a discrete card, or a unified one with nothing noted: the device's start figure against its figure now
            None => (
                start_free.saturating_sub(free1).saturating_sub(mapped1),
                None,
            ),
        };
        // **on one memory the process's own memory and the kernel's part of what the device maps are under the ceiling
        // too** (the owner, 2026-12-06): the plan charged them beside `P` (`charged`,
        // [`crate::memory_ceiling::one_memory_process_charge`]; `mapped_host_charge`,
        // [`crate::memory_ceiling::mapped_host_charge`]), and both stand in the host's fall the device does not show,
        // `host_only`, so the check counts the larger of that holding and the two charges
        // ([`crate::memory_ceiling::warm_up_over_ceiling`]) and names what the holding grew past them (`unpriced`); a
        // discrete card counts none
        let charged = crate::memory_ceiling::process_charged_noted().unwrap_or(0);
        let mapped_charged = crate::memory_ceiling::mapped_host_charged_noted().unwrap_or(0);
        let over = crate::memory_ceiling::warm_up_over_ceiling(
            ceiling,
            held_nonpool.saturating_add(p),
            host_only.map(|bytes| (bytes, charged.saturating_add(mapped_charged))),
        );
        if over > 0 || host_only.is_some_and(|bytes| bytes > 0) {
            println!(
                "tenta serve pool_warmup over_ceiling={over} p={p} held_nonpool={held_nonpool} transient={} ceiling={ceiling} \
                 model={name} free_before={} free_after={free1} mapped_after={mapped1} host_only={} charged={} \
                 mapped_host_charge={} unpriced={}",
                transient.unwrap_or(0),
                figure(before, |(free, _)| free),
                host_only.map_or_else(|| "-".to_owned(), |bytes| bytes.to_string()),
                host_only.map_or_else(|| "-".to_owned(), |_| charged.to_string()),
                host_only.map_or_else(|| "-".to_owned(), |_| mapped_charged.to_string()),
                host_only.map_or_else(
                    || "-".to_owned(),
                    |bytes| bytes
                        .saturating_sub(charged)
                        .saturating_sub(mapped_charged)
                        .to_string()
                ),
            );
        }
    }
    Ok(())
}

/// **What stands on the device when a request's wait for room ends** ([`ended_wait_refusal`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Idle {
    /// The request's model has nothing in flight.
    model: bool,
    /// No model of the device has anything in flight, no idle room is given back, no move is on its way and the model's
    /// own reservation is not waiting for its idle seats' room (`own_room_on_its_way`, the review of 33b0ff0c2, its High:
    /// a request larger than what the pool shows beside idle seats that give their records back at the next boundary
    /// waits; told never fits it was refused 400 where it fits once they retire).
    device: bool,
    /// The model's last short reservation named the device's live room (group 39's `need=room`): memory held outside
    /// this server, which a wait may see given back; never read as never fits.
    room_outside: bool,
    /// The model's last short reservation named a record it lacked (group 39's `need=ring|state`), whatever its blocks.
    records: bool,
    /// The blocks of the model's whole pool, whatever holds them, where the backend says it.
    pool_blocks: Option<u64>,
}

/// **The refusal a request is answered with once its wait for room ends.** A pool short while requests of its model are in
/// flight is the pool's drain bound (TF-P02-102), as is a wait for room on its way that outlived the deadline. **A pool short
/// with nothing in flight and nothing on its way never fits** (the coordinator's ruling of 2026-11-21 on the Mac's Bielik 7B
/// at 3 GiB: every request on the idle server was answered 429 "it fits when a request in flight finishes" with none in
/// flight, a wait that never clears): the room the pool shows then is all it can give, so a request it cannot promise is
/// refused at once by name, with the blocks it needs and the pool's room, the never-fits rule's own sentence. A short pool
/// that names no figure (the backend's word carried none) keeps its own refusal. A request no larger than the whole pool
/// is told what it really lacks, room for records ([`ServingRefusal::KvPoolShortOfRecords`]). **Never fits is the pool's and the
/// budget's arithmetic alone** (the coordinator's ruling of 2026-12-05, the Mac's 12B at 120K: a reservation short of the
/// device's live room, which another process held, was answered 400 "at most 96 blocks" with prefixes cached): a short
/// that named the device's room (`need=room`) and outlived the drain's bound is a `503`, the room held outside.
fn ended_wait_refusal(
    refusal: ServingRefusal,
    idle: Idle,
    waited: std::time::Duration,
    expected: impl FnOnce() -> Option<std::time::Duration>,
) -> ServingRefusal {
    match refusal {
        // the device's room held outside this server, past the drain's bound: unavailable, not the request's
        ServingRefusal::KvPoolExhausted {
            wanted_blocks,
            room_blocks,
        } if idle.room_outside => ServingRefusal::KvPoolRoomHeldOutside {
            wanted_blocks,
            room_blocks,
            waited_secs: waited.as_secs(),
        },
        ServingRefusal::KvPoolExhausted {
            wanted_blocks,
            room_blocks,
        } if idle.device && wanted_blocks > room_blocks => {
            let pool = idle
                .pool_blocks
                .and_then(|blocks| usize::try_from(blocks).ok());
            match pool {
                Some(pool_blocks) if wanted_blocks <= pool_blocks => {
                    ServingRefusal::KvPoolShortOfRecords {
                        needed_blocks: wanted_blocks,
                        room_blocks,
                        pool_blocks,
                    }
                }
                _ => ServingRefusal::KvPoolNeverFits {
                    needed_blocks: wanted_blocks,
                    pool_blocks: room_blocks,
                    ring_blocks: 0,
                },
            }
        }
        // **the blocks fit and a record beside them does not** (one RTX 3090, 2026-12-26: "room for 224 more blocks and this
        // request may need 92; it fits when a request in flight finishes" on an idle server, for the ring its prompt
        // streams through): nothing is in flight and every idle seat gave, so waiting changes nothing
        ServingRefusal::KvPoolExhausted {
            wanted_blocks,
            room_blocks,
        } if idle.device && idle.records && wanted_blocks > 0 => {
            ServingRefusal::KvPoolShortOfRecords {
                needed_blocks: wanted_blocks,
                room_blocks,
                pool_blocks: idle
                    .pool_blocks
                    .and_then(|blocks| usize::try_from(blocks).ok())
                    .unwrap_or(room_blocks),
            }
        }
        ServingRefusal::KvPoolExhausted { .. } if !idle.model => ServingRefusal::KvPoolDrainBound {
            waited_secs: waited.as_secs(),
            expected_secs: expected().map(|left| left.as_secs()),
        },
        // a wait for room on its way that outlived the deadline is the pool's drain bound
        ServingRefusal::TierRoomComing { .. } => ServingRefusal::KvPoolDrainBound {
            waited_secs: waited.as_secs(),
            expected_secs: None,
        },
        other => other,
    }
}

/// **The one function that builds the driver of a model's seats**, for `tenta serve` (one per model,
/// for the life of the process) and for the command line's passes (`run`, `bench`, `gate`, one per
/// pass). The slice, the batched prefill call and the mixed rounds (the backend's pass rules,
/// [`crate::backend::pass_rules`]) are set here and nowhere else, so no command is served by a
/// driver the server is not.
fn seat_pool(
    entry: ServingEntry,
    runtime: &ExecutorFlowRuntime,
    rules: tenta_serving::concurrent::BackendRules,
) -> io::Result<ConcurrentServing<ExecutorFlowRuntime>> {
    let mut serving = ConcurrentServing::over(entry, runtime).map_err(refusal_as_io)?;
    serving.set_prefill_slice(tenta_serving::HOLD);
    serving.set_rules(&rules);
    // `--diagnostics pass-cost`: every prompt call's stated cost against what it took, where the backend states a row
    serving.set_pass_cost_lines(crate::diagnostics::host_on("pass-cost"));
    // `--diagnostics packed-calls`: a line for every packed prompt call, whether it was cut (ABI 82)
    serving.set_packed_call_lines(crate::diagnostics::host_on("packed-calls"));
    Ok(serving)
}

/// Which of chapter 21's programs the core installed for the request just answered.
///
/// A refusal rather than a default: a request answered without the core ever opening a flow has no
/// program to name, and naming one anyway is the constant-as-a-claim this file has already deleted
/// once.
fn sampling_program_of(assembly: &Assembly) -> io::Result<&'static str> {
    assembly.installed.borrow().ok_or_else(|| {
        io::Error::other(
            "the request was answered without the core ever installing an output transform \
             program, so there is no program to report",
        )
    })
}

/// Which shape the answered request required of its answer, as the running constraint knows it.
///
/// A refusal rather than a default, for the same reason [`sampling_program_of`] is one: a request
/// answered without a flow ever opening has no constraint to name.
fn response_format_of(assembly: &Assembly) -> io::Result<&'static str> {
    assembly.response_format.borrow().ok_or_else(|| {
        io::Error::other(
            "the request was answered without the core ever installing an output transform \
             program, so there is no response format to report",
        )
    })
}

// ---------------------------------------------------------------------------
// The binary as a server
// ---------------------------------------------------------------------------

/// What one accepted connection left behind.
///
/// A refusal is a **value** here and not an error, because a client that sent nonsense is not a
/// reason for the server to stop: the answer has already been written to that client's socket by
/// the time this comes back, and the next connection is still owed one. Only a listener that
/// cannot accept is an error, and that is the one case [`ServingHost::serve_one`] returns `Err`
/// for.
#[derive(Debug)]
pub enum Answered {
    /// The entry answered, and the answer went down the socket.
    ///
    /// **Named**, since the S6/S7 review: a server holds several models and the line an operator
    /// reads carries per-model figures — `flow_request`, `seat` — under no model's name. The name
    /// is the one the request itself asked for, which is the composition that answered it.
    Served {
        model: String,
        outcome: Box<ServingOutcome>,
    },
    /// The request was refused, with the status and the public reason the client was given.
    Refused(ServingRefusal),
}

/// One accepted connection, from the moment it is seated to the moment its answer is written.
///
/// The half of [`tenta_serving::server::Accepted`] the driver does not take. A seat owns the
/// transport that writes the *fragments*; this owns the socket the head, the single body, the
/// closing event and any refusal go down, plus the three values the chat-completions shape repeats
/// and the flag saying whether a head has already left. A round holds one of these per request in
/// flight and matches them by `RequestId`, which is how four answers reach four sockets.
struct Seated {
    stream: std::net::TcpStream,
    dialect: WireDialect,
    /// The model name this connection's shape echoes, read once when the request was parsed.
    model: String,
    /// The second this connection's shape stamps every frame with, read once for the same reason.
    created: u64,
    /// Whether a response head has already gone down this socket.
    ///
    /// Shared with the seat's transport, which sets it on its first fragment. Once it is set a
    /// refusal can no longer be *answered* with a status and has to be written into the stream.
    started: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// The request's credential, checked again after its answer for the tenant a kept connection
    /// waits under (keep-alive, K4).
    credential: PresentedCredential,
    /// The connection between its requests (keep-alive): what it served, whether this request lets
    /// it stay open, and the bytes of the next request already read.
    connection: tenta_serving::keepalive::KeptConnection,
    /// Whether the answer is an event stream, which is delimited by the close and never kept.
    streaming: bool,
    /// Whether a chat-completions stream ends with a frame carrying the usage (`stream_options`).
    include_usage: bool,
    /// The loop's hold on this request ([`tenta_serving::keepalive::LoopHold`]), from its acceptance until its answer
    /// begins ([`Self::answer_begins`]); `None` on a server without the doorway.
    hold: Option<tenta_serving::keepalive::LoopHold>,
}

impl Seated {
    /// **What ends this request is about to be written** (its answer, a stream's closing event or a refusal): the loop
    /// lets go of it first, so a client that sends its next request once it has read this one's end finds the loop
    /// idle, as the loop is, and that request is read and made on the loop. Called before the first byte of every
    /// such write.
    fn answer_begins(&mut self) {
        self.hold = None;
    }

    /// **The tenant this connection is kept under after an answer or a `status` refusal, or
    /// `None` to close it** (keep-alive, K1, K4): keep-alive on, the request and the bounds let the
    /// connection continue, a whole answer (no event stream, no `5xx`), and the request's
    /// credential authenticates — by the entry's check that opens nothing — as a tenant.
    ///
    /// `more` is whether the round may still take a request (the operator's `--requests` budget
    /// is not spent): the last request's answer says `close` (critic review of `e0f2a4de`, L4).
    /// A `401` or `403` closes without a second check, which would audit a second denial (L3).
    #[allow(clippy::too_many_arguments)]
    fn kept_under(
        &self,
        keep_alive: Option<&tenta_serving::keepalive::KeepAliveLimits>,
        more: bool,
        status: u16,
        driver: &ConcurrentServing<ExecutorFlowRuntime>,
        ports: &InstalledPorts<'_>,
        clock: &dyn tenta_serving::SecureClock,
        audit: &mut dyn tenta_serving::AuditSink,
    ) -> Option<u64> {
        let continues = keep_alive.is_some_and(|limits| self.connection.continues(limits))
            && more
            && !self.streaming
            && status < 500
            && status != 499
            && status != 401
            && status != 403;
        if !continues {
            return None;
        }
        driver
            .credential_tenant(&self.credential, ports, clock, audit)
            .ok()
            .map(|tenant| tenant.get())
    }
}

/// **How long a round with nothing running waits, after its first request, for the others of a burst that are on their way** (a connection being gathered by the doorway): 2 ms. A round
/// started with the one request it had ran a pass of that request alone and the rest of the burst in the next (M4 Gemma encoder, 20-token requests, burst of 32: 10 + 120 ms against one
/// pass of 129). With nothing on its way the round starts at once, so a lone request waits for nothing. No row's bits depend on which requests share a pass.
const ARRIVAL_HOLD: Duration = Duration::from_millis(2);

/// **Writes a refusal on a seated connection and says it at once** (AMD's pressure cell of 2026-11-18: a 500 left on a
/// road that printed nothing, its line due only when the round ended, after the harness's stop): the one writer of every
/// request's refused answer, `tenta serve refused status=.. refusal=..`, then the bytes.
fn write_said_refusal(
    stream: &mut std::net::TcpStream,
    refusal: &ServingRefusal,
    dialect: WireDialect,
    head: bool,
    keep: bool,
) -> ServingResult<()> {
    // **A client that closed its connection is written nothing and is not said as refused**: the
    // road that saw it go prints its cancellation, and the answer is "not written", which closes
    // the connection as a failed write always did
    if matches!(refusal, ServingRefusal::ClientDeparted { .. }) {
        return Err(refusal.clone());
    }
    println!(
        "tenta serve refused status={} refusal={refusal:?}",
        refusal.http_status()
    );
    HttpServer::write_seated_refusal(stream, refusal, dialect, head, keep)
}

/// Takes the connection this request came in on out of the round's open list.
fn take_open(open: &mut Vec<(RequestId, Seated)>, request: RequestId) -> Option<Seated> {
    let at = open.iter().position(|(held, _)| *held == request)?;
    Some(open.remove(at).1)
}

/// Writes an encoder request's answer, or its refusal, on its own socket.
///
/// No head can have left before this: the encoder flow streams nothing, so the whole answer or the
/// whole refusal is the one body this connection gets.
///
/// `keep` is whether the connection is kept after it (keep-alive); the second value is whether it
/// was written whole and so may be kept.
fn answer_encoded(
    seated: &mut Seated,
    outcome: ServingResult<ServingOutcome>,
    keep: bool,
) -> (Answered, bool) {
    seated.answer_begins();
    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(refusal) => {
            let written =
                write_said_refusal(&mut seated.stream, &refusal, seated.dialect, false, keep);
            return (Answered::Refused(refusal), written.is_ok());
        }
    };
    if let Err(refusal) = HttpServer::write_seated_answer(
        &mut seated.stream,
        &outcome,
        seated.dialect,
        &seated.model,
        seated.created,
        false,
        keep,
    ) {
        return (Answered::Refused(refusal), false);
    }
    (
        Answered::Served {
            model: seated.model.clone(),
            outcome: Box::new(outcome),
        },
        true,
    )
}

/// Writes one finished request's answer down the socket it arrived on.
///
/// **A transport that failed is a refusal and not an error**, and that is the rule the whole round
/// depends on: returning `Err` here would end a round over one client's socket, and the other
/// clients in it did nothing wrong. The request ran, committed and finalised through steps 24 to 26
/// like any other; what failed is the delivery, and the honest thing to say is that the answer
/// never landed.
///
/// `keep` is whether a whole (not streamed) answer keeps the connection; the second value is
/// whether the answer was written whole.
fn answer_seated(seated: &mut Seated, answer: ServingAnswer, keep: bool) -> (Answered, bool) {
    seated.answer_begins();
    let head = seated.started.load(std::sync::atomic::Ordering::SeqCst);
    let outcome = ServingOutcome::Generated(Box::new(answer));
    if head {
        // The stream wrote its head and its fragments; what is left is the closing event, and the
        // transport that would have written it went with the seat when the seat closed.
        if let Err(error) = tenta_serving::stream::finish_seated(
            &mut seated.stream,
            &outcome,
            seated.dialect,
            &seated.model,
            seated.created,
            seated.include_usage,
        ) {
            return (
                Answered::Refused(
                    ServingRefusal::Transport {
                        at: "the closing event of a streamed answer",
                        kind: error.kind(),
                    }
                    .of_an_unwritten_answer(),
                ),
                false,
            );
        }
        // A streamed answer is delimited by the close: never kept.
        return (
            Answered::Served {
                model: seated.model.clone(),
                outcome: Box::new(outcome),
            },
            false,
        );
    } else if let Err(refusal) = HttpServer::write_seated_answer(
        &mut seated.stream,
        &outcome,
        seated.dialect,
        &seated.model,
        seated.created,
        false,
        keep,
    ) {
        return (Answered::Refused(refusal.of_an_unwritten_answer()), false);
    }
    (
        Answered::Served {
            model: seated.model.clone(),
            outcome: Box::new(outcome),
        },
        true,
    )
}

/// **The smallest context window a server on this backend may declare.**
///
/// `tenta run` derives its window from the prompt it was given and never sees this; a server has no
/// prompt to derive one from, so `--positions` is written by an operator and can be written too
/// small. Measured on the card on 2026-08-26 with `--positions 64`: the server bound, printed its
/// address, and then refused **every** request with
/// `a chunk of 128 at 0: position 127 is outside a cache of 64 positions` — a server that looks up
/// and is not one, saying nothing about the number that was wrong until somebody read a chunk
/// grid's message. The transcript is
/// `evidence/TF-P02-024/raw/serve-on-the-card-2026-08-26.txt`.
///
/// The bound is the prefill chunk, because that is what the refusal was about. `DenseEngine::prefill_span`
/// walks the prompt on the device's own grid: each chunk is a power of two, never narrower than the
/// head's tile and never wider than `CHUNK_TOKENS`, and the whole chunk is written to the cache
/// because attention is causal and the padding repeats the last token. A three-token prompt
/// therefore occupied 128 positions in the run above — the grid's floor, not its ceiling — and a
/// prompt past that floor occupies `CHUNK_TOKENS`. So `CHUNK_TOKENS` is the bound: it is the widest
/// a single chunk gets, and a window that cannot hold one is a window some prompt will not fit.
///
/// This refuses at startup and names both numbers, which is the whole of what it adds: nothing here
/// widens a cache, chooses a default or softens the engine's own check.
pub fn admit_declared_window(positions: usize) -> io::Result<()> {
    // The rule and its sentence are the host half of placement's since TF-P02-068 phase C, slice
    // S4, because the served-window rule refuses a narrowed window with the same sentence; one
    // sentence, written once. The chunk is this backend's, through the shape the binary hands in.
    tenta_serving::placement::admit_declared_window(positions, crate::backend::chunk_shape())
}

/// **The binary as a server**: `tenta serve` over the same composition `tenta run` uses.
///
/// The server owns no path of its own. It owns a `TcpListener` and a resident model; every request
/// it accepts is turned into a [`tenta_serving::ServingRequest`] by
/// `tenta_serving::server::HttpServer` and handed to `ServingEntry::serve` over an [`Assembly`]
/// built by the same [`assemble`] that [`serve_through_entry`] builds one with. There is no branch
/// in this type that a request could take instead of the entry.
///
/// **As many requests at a time as the backend declared seats for, and that is a property of what
/// is under the port rather than of this type.** [`ServingHost::serve_round`] waits for its first
/// client, then stops waiting: from that moment the listener is non-blocking and is asked for
/// another client between every turn, so a connection that arrives while the first request is
/// generating is seated beside it and `ConcurrentServing` chooses between them turn by turn.
///
/// **Still one thread, and still deliberately.** A thread per socket over a backend that holds one
/// queue would be a second concurrency policy sitting above the one that owns the decision, and the
/// refusal it produced would be a refusal the client paid a connection for. The concurrency here is
/// *interleaving*, which is what a single queue can honestly offer: several requests in flight,
/// one step at a time, the scheduler saying whose. A round holds one socket per seated request and
/// writes each answer to the one it came in on.
///
/// **Interleaving, not fusion.** Two seats do not share a dispatch: `decode_step` reads one token
/// at one position of one stream's own region of the cache, and there is no kernel on this path
/// that takes two positions. `ConcurrentServing::co_batchable` carries which seats *could* share
/// one, which is the half of continuous batching that is decided even so.
/// **One model of a server, and everything a request for that name travels through** (S7).
///
/// Everything below the socket that used to be a field of [`ServingHost`] is a field of this: the
/// resident composition, the assembly the entry is built over, the seat pool and scheduler, and the
/// window that composition answers inside. A host holds one per `--model`, and a request reaches
/// exactly one of them — the one whose [`Self::name`] the request's `model` field names.
///
/// **The seat count is this model's, not the process's.** `ConcurrentServing` seats against the
/// executor's own declaration, which is the workspace that model was cut for; two models need not
/// have been cut for the same number and there is no longer a process-wide number that could say
/// they were.
pub struct ModelHost {
    /// The name this model is served under: the request's `model` field, and what
    /// `tenta serve model_name=` prints.
    name: String,
    /// **Which replica of its name this is** (TF-P02-109, ADR-0061): `Some(i)` for the `i`th of a
    /// group of data-parallel replicas served under one name, `None` for a model served alone. A
    /// replica is a model in every other respect: its own executor, pool, prefix cache and tiers.
    replica: Option<usize>,
    /// **Whether this replica's card is lost** (TF-P02-121): set the first time one of its words
    /// is answered `device_lost`, and never cleared, because a lost device is fenced for the life
    /// of the process. A lost replica takes no new request, its queued requests go to a live
    /// replica of its name, and `/v1/stats` says `"state":"lost"`. Always `false` for a model
    /// served alone, whose refusals are answered exactly as before.
    lost: std::cell::Cell<bool>,
    resident: ResidentServing,
    /// The one composition every request for this model travels through.
    ///
    /// `RefCell` because [`ServingHost::serve_round`] takes `&self` — the accept loop borrows the
    /// host immutably and a host that had to be `&mut` would say something about concurrency that
    /// is not true of it. The borrow is taken and released inside one round, on one thread, so a
    /// second borrow is unreachable rather than merely unlikely.
    assembly: RefCell<Assembly>,
    context_window: usize,
    program: Selection,
    framing: DeclaredFraming,
    /// Whether step 5 is the admitted model's own tokenizer or the token-identifier parser.
    tokenize: bool,
    /// The seat pool, the isolation gate and the scheduler, over this model's one entry.
    ///
    /// `RefCell` for the same reason `assembly` is one. Separate from `assembly` because a turn
    /// borrows the driver and the runtime at once.
    serving: RefCell<ConcurrentServing<ExecutorFlowRuntime>>,
    /// The reasoning span this model's entry divides its answers at, kept so the startup line can
    /// print the declaration the operator actually made.
    reasoning: ReasoningSpan,
    /// **Whether this model's runtime reads a prompt's stable prefix at its entry's prefill chunk**
    /// (`FlowRuntime::reads_stable_prefix`), read once when the host is built: the answer stands on
    /// the snapshot store the load set and on the configuration, both fixed for the server's life.
    /// The doorway's gatherers measure the figure only where it is true; the entry asks again at
    /// every preparation all the same.
    reads_stable_prefix: bool,
}

impl std::fmt::Debug for ModelHost {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ModelHost")
            .field("name", &self.name)
            .field("context_window", &self.context_window)
            .field("program", &self.program)
            .field("framing", &self.framing.framing().as_str())
            .field("tokenize", &self.tokenize)
            .finish_non_exhaustive()
    }
}

/// **A connection routed to a model that has no seat free for it yet** (S7).
///
/// It has been read, parsed and routed; what it is waiting for is a seat of **its own** model. It
/// is not counted against any other model's seats and it does not stop another model being seated,
/// which is what "no head-of-line blocking of one model by another" means in the round below.
/// **What an encode the one budget could not back is short of** ([`encoder_short`]): bytes where the backend's record
/// says them, else the encoder's own blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EncoderShort {
    Bytes(u64),
    Blocks(u64),
}

/// **What an encode the one budget could not back is short of**, from the backend's group 39 record (AMD's wording,
/// `encode_reservation_refusal`): `bytes_short=N` where it says it (AMD's rerun of 2026-11-17: a want said in the
/// encoder's blocks carried no bytes, and the 27B was spilled for an unknown amount), else `.. {wanted} blocks asked,
/// {room} free ..`; `None` where the record says neither.
fn encoder_short(detail: &str) -> Option<EncoderShort> {
    if let Some((_, after)) = detail.split_once("bytes_short=") {
        let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
        if let Ok(bytes) = digits.parse() {
            return Some(EncoderShort::Bytes(bytes));
        }
    }
    let (before, after) = detail.split_once(" blocks asked, ")?;
    let wanted: u64 = before.rsplit(' ').next()?.parse().ok()?;
    let room: u64 = after.split(' ').next()?.parse().ok()?;
    Some(EncoderShort::Blocks(wanted.saturating_sub(room)))
}

/// **The waits for room already said**, by model and ticket: the reason last printed and when.
type RoomWaits = std::collections::BTreeMap<(String, u64), (&'static str, Instant)>;

/// **The least and the most an idle pass waits before asking again for another model's room** ([`ServingHost::room_retry`]).
const ROOM_RETRY_LEAST: Duration = Duration::from_millis(1);

use tenta_serving::execute::IDLE_MOVE_WAKE;

/// **One model's idle wake**: whether the model is lost (not asked), and its wake.
type IdleWake<'a> = (
    bool,
    Box<dyn Fn() -> tenta_serving::ServingResult<bool> + 'a>,
);

/// **One idle wake over every model** (ADR-0069 step 3's host row 3.7; the review of e3edec5e7, its High): each model not
/// lost is asked its wake (`(lost, wake)`), a model whose wake is refused is handed to `refused` (the caller notes the loss
/// and stops that model's wake) and the others are asked on, so one card's loss never ends the server. Answers whether a
/// move is still on its way on any model.
fn idle_wake(wakes: &[IdleWake<'_>], refused: &mut dyn FnMut(usize, &ServingRefusal)) -> bool {
    let mut moving = false;
    for (index, (lost, wake)) in wakes.iter().enumerate() {
        if *lost {
            continue;
        }
        match wake() {
            Ok(more) => moving |= more,
            Err(refusal) => refused(index, &refusal),
        }
    }
    moving
}
const ROOM_RETRY_MOST: Duration = Duration::from_millis(100);

/// **The least time between two wakes of the idle wait for an idle timer** ([`ServingHost::next_connection`]): a timer
/// is judged by the pass its wake runs and is not answered again, so this bounds only a pass that judged nothing (a
/// model whose state was in use); the timers themselves are minutes.
const IDLE_TIMER_WAKES_APART: Duration = Duration::from_millis(100);

/// **How often the serve loop prints a model's tier counts at most** while they move ([`ServingHost::report_tier_counts`]).
const TIER_LINE_EVERY: Duration = Duration::from_secs(1);

/// **The least and the most a seating refused for records of the one byte budget waits before it is asked again**
/// (a state page, a drafter ring): doubled from the least at each refusal, as a step refused for room is.
const SEAT_ROOM_RETRY_LEAST: Duration = Duration::from_millis(10);
const SEAT_ROOM_RETRY_MOST: Duration = Duration::from_millis(500);

/// **How often a head waiting for its pool's blocks is asked again** though no request of its model finished.
const BLOCKED_ASKED_AGAIN: Duration = Duration::from_secs(1);

/// **How long the serve loop seats requests between two decode rounds.** Seating renders and tokenizes a prompt and may map
/// and clear its seat's records: 4 to 11 ms a request of 1K for Qwen3.8 27B on a GB10, so a burst of 32 kept the clients
/// that already decoded waiting for 0.1 to 0.35 s.
const SEATING_SLICE: Duration = Duration::from_millis(20);

/// **The seating between two decode rounds** ([`SEATING_SLICE`]), over every pass of the serve loop in between: the loop
/// takes a pass for each row a round hands out, so a bound of one pass would let a round of 32 rows seat for 32 slices.
/// The requests it leaves are seated behind the next round, in their order.
#[derive(Default)]
struct SeatingSlice {
    spent: Duration,
    /// The rounds each model had stepped when the slice began.
    rounds: Vec<u64>,
}

impl SeatingSlice {
    /// A pass begins, `models` saying of each model whether a decoder waits there and the rounds it has stepped: a new
    /// slice, once every model where one waits has stepped a round since the last one began.
    fn begin_pass(&mut self, models: impl Iterator<Item = (bool, u64)> + Clone) {
        let every_decoder_stepped = models
            .clone()
            .enumerate()
            .all(|(model, (waits, rounds))| !waits || self.rounds.get(model) != Some(&rounds));
        if every_decoder_stepped {
            self.spent = Duration::ZERO;
            self.rounds.clear();
            self.rounds.extend(models.map(|(_, rounds)| rounds));
        }
    }

    /// Whether the model at hand leaves its other requests for the next slice, `pass` spent in this pass so far. It takes
    /// them all where nobody decodes, and goes on past the slice until its seated prompts fill its next prompt call:
    /// a call with room in it would write the prompt of a request seated now.
    fn is_over(&self, pass: Duration, a_decoder_waits: bool, prompts_fill_a_call: bool) -> bool {
        a_decoder_waits && prompts_fill_a_call && self.spent + pass >= SEATING_SLICE
    }

    fn end_pass(&mut self, pass: Duration) {
        self.spent += pass;
    }
}

/// **How often a wait that has not moved is said again.**
const ROOM_WAIT_SAID_EVERY: Duration = Duration::from_secs(10);

/// **Says one wait for room** (AMD's card check of 2026-11-17, a stuck wait printed nothing): `tenta serve room_wait
/// model=.. ticket=.. reason=.. waited_ms=..` the first time a request waits for this reason, and again every
/// [`ROOM_WAIT_SAID_EVERY`] while it does (`reason`: `device-room` another model of the card gives room back,
/// `encoder-room-short` an encode the one budget could not back now, `pool-drain` the pool's blocks or seats free as
/// requests finish, `tier-room-coming` exports on their way, `prefetching` an image read or imported back,
/// `tenant-concurrency` the tenant's requests in flight, `prefix-leader` a request still writing a prompt this one
/// shares). `waited_ms` is the time waited **when the line is said**, so a first line says how late the wait began;
/// the wait's length is on its `room_wait_over` line ([`note_room_wait_over`]). `detail` is the refusal's own words
/// ([`room_wait_detail`]), after the fixed fields. Waits said longer ago than the drain's hard limit are forgotten.
fn note_room_wait(
    waits: &mut RoomWaits,
    (model, ticket): (&str, u64),
    reason: &'static str,
    since: Instant,
    detail: &str,
) {
    let now = Instant::now();
    let key = (model.to_owned(), ticket);
    let due = waits.get(&key).is_none_or(|(said, at)| {
        *said != reason || now.saturating_duration_since(*at) >= ROOM_WAIT_SAID_EVERY
    });
    if due {
        let detail = if detail.is_empty() {
            String::new()
        } else {
            format!(" {detail}")
        };
        println!(
            "tenta serve room_wait model={model} ticket={ticket} reason={reason} waited_ms={}{detail}",
            since.elapsed().as_millis()
        );
        waits.insert(key, (reason, now));
    }
    let hard = tenta_serving::drain::limits().hard;
    waits.retain(|_, (_, at)| now.saturating_duration_since(*at) < hard);
}

/// **Says a wait for room is over** (AMD's two-model cell of 2026-11-19: a 0.8B request waited 7-8 s on one
/// `room_wait ... waited_ms=3` line, the time the wait began, and nothing said when it ended): `tenta serve
/// room_wait_over model=.. ticket=.. reason=.. waited_ms=.. ended=seated|answered` for a request that had a wait said,
/// with the reason last said and the whole time since it was read. Nothing for a request that never waited.
fn note_room_wait_over(
    waits: &mut RoomWaits,
    (model, ticket): (&str, u64),
    since: Instant,
    ended: &'static str,
) {
    if let Some((reason, _)) = waits.remove(&(model.to_owned(), ticket)) {
        println!(
            "tenta serve room_wait_over model={model} ticket={ticket} reason={reason} waited_ms={} ended={ended}",
            since.elapsed().as_millis()
        );
    }
}

/// **A seating refusal's own words on its `room_wait` line**: the blocks the pool could not promise
/// (`wanted_blocks=.. room_blocks=..`), or the seat pool with nothing to give (`pool=seat-ids`, `pool=state-pages`, ..,
/// its name with hyphens); empty for every other refusal.
fn room_wait_detail(refusal: &ServingRefusal) -> String {
    match refusal {
        ServingRefusal::KvPoolExhausted {
            wanted_blocks,
            room_blocks,
        } => format!("wanted_blocks={wanted_blocks} room_blocks={room_blocks}"),
        ServingRefusal::SeatPoolExhausted { pool } => {
            format!("pool={}", pool.name().replace(' ', "-"))
        }
        _ => String::new(),
    }
}

/// **An encoder request its pass had no room for**: its place in the group, its connection and the blocks it is short of
/// where the backend said.
type EncoderBack = (usize, Seated, Option<EncoderShort>);

/// **What an encoder request kept of its queue entry** while its pass runs: its ticket, when it was read, when it was last
/// probed, its transport and its routing, so a pass the device had no room for puts it back as it was.
type EncoderQueued = (
    u64,
    Instant,
    Instant,
    Box<dyn tenta_serving::OutputTransport>,
    Option<Routing>,
);

struct Waiting {
    /// The number the statistics report names this client by until a seat gives it an identifier.
    ticket: u64,
    /// When it was read, which bounds how long it waits for the pool's blocks and is `waited_ms` in
    /// the statistics.
    since: Instant,
    /// When its connection was last asked whether the peer has gone ([`QUEUED_PROBE_EVERY`]).
    probed: Instant,
    request: ServingRequest,
    transport: Box<dyn tenta_serving::OutputTransport>,
    seated: Seated,
    /// What was read of this request when a replica was chosen for it (TF-P02-109) or, of a model served alone, when it
    /// was found waiting ([`ServingHost::note_waiting`]): its prompt as tokens and who asks, kept so a still-queued request
    /// is routed again, noted and told to the seatings before it without being encoded twice. `None` before that.
    routing: Option<Routing>,
}

/// **What one round holds per composition**, lent to the replica router: the seats open, the
/// clients waiting, each composition's seat count and its holding bound.
struct RoundHeld<'round> {
    open: &'round [Vec<(RequestId, Seated)>],
    waiting: &'round [std::collections::VecDeque<Waiting>],
    room: &'round [usize],
    holding: &'round [usize],
    /// Per composition: set while its head waits for pool blocks (`blocked_at`).
    blocked: &'round [Option<usize>],
}

/// **What was read of one request before its seat**: the encoded prompt and the identity its prefix
/// scope is read under.
struct Routing {
    tokens: std::sync::Arc<[u32]>,
    asking: tenta_serving::execute::RequestIdentity,
}

/// **A server, one socket, and one composition per model** (S7).
pub struct ServingHost {
    /// The models this server was started with, in the order they were written on the command
    /// line — which is the rotation [`Self::serve_round`] gives turns in.
    models: Vec<ModelHost>,
    server: HttpServer,
    /// The bounds this server reads bytes under, kept here so a caller can print the number the
    /// listener is actually enforcing rather than a second copy of it.
    limits: HttpLimits,
    /// Which model takes the next turn. See [`Self::serve_round_of`]: it moves by one after every
    /// turn that was granted, so no model is given two turns while another has a request waiting.
    ///
    /// `Cell` because the accept loop borrows the host immutably, as every other piece of a round's
    /// state does.
    turn: std::cell::Cell<usize>,
    /// **The device time each model's turns have taken** (fair turns by time, 2026-11-15): the next turn goes to the model with
    /// something seated that has taken the least, so a model whose turns are short (a 0.8B's decode steps) takes several between
    /// two of a model whose turn is a long prompt chunk (a 27B's 2,048 rows, about 0.9 s on a 4090), instead of one each.
    spent: RefCell<Vec<Duration>>,
    /// **What a turn is charged** from the wall time it took: the time itself, or (a test) a fixed cost a turn, so the
    /// rotation a test asserts is not moved by the clock of a loaded machine (AMD, 2026-11-16: a test of the turn order
    /// flipped once in a gate at load average 5.8).
    turn_cost: fn(Duration) -> Duration,
    /// **Keep-alive** (owner decision 2026-10-13, K1-K11): `None` answers every request with
    /// `Connection: close`, as before; `Some` keeps connections under these bounds. `tenta serve`
    /// switches it on ([`Self::keep_connections_alive`]).
    keep_alive: Option<tenta_serving::keepalive::KeepAliveLimits>,
    /// The acceptor and idle waiters of a server with keep-alive, opened by its first round and
    /// closed — every idle connection with it — when the host is dropped (K2, K8).
    doorway: std::cell::OnceCell<tenta_serving::keepalive::Doorway>,
    /// When this host was bound: `uptime_ms` of `GET /v1/stats` counts from here.
    started: Instant,
    /// The Unix second the server started at: the `created` of every model `GET /v1/models` lists.
    started_unix: u64,
    /// The last ticket handed to a waiting client.
    tickets: std::cell::Cell<u64>,
    /// **When the serve loop last printed each model's tier counts, and what they were** ([`Self::report_tier_counts`]).
    tier_lines: RefCell<TierLines>,
    /// **How long an idle pass waits before asking again for another model's room** (backed off from
    /// [`ROOM_RETRY_LEAST`] to [`ROOM_RETRY_MOST`] while nothing is given).
    room_retry: std::cell::Cell<Duration>,
    /// When the idle wait last woke for an idle timer ([`Self::next_connection`], [`IDLE_TIMER_WAKES_APART`]).
    idle_timer_woke: std::cell::Cell<Option<Instant>>,
    /// **How long the loop stays after an answer is written, before its connection is settled** (a test): what lets a
    /// test see a hold kept past the answer's last byte, which on loopback the loop otherwise lets go of first.
    #[cfg(test)]
    answered_pause: Duration,
}

/// When the serve loop last printed tier counts, and each model's counts then.
type TierLines = (
    Option<Instant>,
    Vec<Option<tenta_serving::prefix_cache::TierCounts>>,
);

impl std::fmt::Debug for ServingHost {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The credential is deliberately absent: this type holds one, and a `{:?}` of it in a log
        // line or a panic message is exactly how the material would leave the process.
        formatter
            .debug_struct("ServingHost")
            .field("models", &self.models)
            .finish_non_exhaustive()
    }
}

impl ModelHost {
    /// The name this model answers to.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The name a log line labels this composition by: its name, and `#i` for the `i`th replica of
    /// a group, so two replicas of one name are two lines and not one ambiguous pair.
    #[must_use]
    pub fn label(&self) -> String {
        self.replica.map_or_else(
            || self.name.clone(),
            |replica| format!("{}#{replica}", self.name),
        )
    }

    /// Which replica of its name this is, or `None` for a model served alone.
    #[must_use]
    pub const fn replica(&self) -> Option<usize> {
        self.replica
    }

    /// The window this model answers inside.
    #[must_use]
    pub const fn context_window(&self) -> usize {
        self.context_window
    }

    /// **Requests this model can hold in flight at once**, read off its own composition rather
    /// than written a second time beside it.
    ///
    /// It is the backend's declared seat count, which is the number of cache regions the workspace
    /// was cut for. The startup line prints it, and printing a literal `1` beside a composition
    /// that had opened four is what this replaced.
    #[must_use]
    pub fn seats(&self) -> u64 {
        u64::from(self.serving.borrow().seats())
    }

    /// What one parked prefix costs this model in host memory.
    ///
    /// `positions * kv-elements * 2 bytes * key and value * layers`, asked of the composition
    /// rather than computed at the call site: the startup line prints a count of parked prefixes
    /// and a count without its unit is a number an operator cannot act on.
    #[must_use]
    pub fn parked_prefix_bytes(&self) -> usize {
        self.assembly
            .try_borrow()
            .map_or(0, |assembly| assembly.runtime.parked_prefix_bytes())
    }

    /// **What the prefix cache's tiers below the device did and hold** (ADR-0054), or `None` when
    /// it keeps nothing below the device.
    #[must_use]
    pub fn prefix_tier_counts(&self) -> Option<tenta_serving::prefix_cache::TierCounts> {
        self.assembly
            .try_borrow()
            .ok()
            .and_then(|assembly| assembly.runtime.prefix_tier_counts())
    }

    /// What the prefix cache did across every request this model answered, or `None` when it is not
    /// live (switched off, reuse off, or a model whose seats do not share).
    #[must_use]
    pub fn prefix_cache_counts(&self) -> Option<tenta_serving::prefix_cache::PrefixCacheCounts> {
        self.assembly
            .try_borrow()
            .ok()
            .and_then(|assembly| assembly.runtime.prefix_cache_counts())
    }

    /// **What preemption by swap did on this model** (ADR-0055): the driver's counts and the
    /// runtime's, read without stepping anything.
    #[must_use]
    pub fn preemption_counts(
        &self,
    ) -> (
        tenta_serving::concurrent::PreemptionCounts,
        tenta_serving::SwapCounts,
    ) {
        let driver = self
            .serving
            .try_borrow()
            .map(|serving| serving.preemption_counts())
            .unwrap_or_default();
        let runtime = self
            .assembly
            .try_borrow()
            .map(|assembly| assembly.runtime.swap_counts())
            .unwrap_or_default();
        (driver, runtime)
    }

    /// **What the decode gap did on this model** (ADR-0062 amendment of 2026-12-05): its gap (`None` for whole slices),
    /// the prompt slices opened, the pauses they took for a decode round and the driver's figure of a round's cost.
    #[must_use]
    pub fn decode_gap_counts(
        &self,
    ) -> (
        Option<std::time::Duration>,
        u64,
        u64,
        Option<std::time::Duration>,
    ) {
        self.serving
            .try_borrow()
            .map(|serving| {
                let (slices, pauses, round) = serving.decode_gap_counts();
                (serving.decode_gap(), slices, pauses, round)
            })
            .unwrap_or_default()
    }

    /// **The prompt passes cut for a decode round on this model** (ABI 80).
    #[must_use]
    pub fn prompt_cuts(&self) -> u64 {
        self.serving
            .try_borrow()
            .map(|serving| serving.prompt_cuts())
            .unwrap_or_default()
    }

    /// **What mixed rounds did on this model** (TF-P02-128), or `None` where its rounds do not mix.
    #[must_use]
    pub fn mixed_round_counts(&self) -> Option<tenta_serving::concurrent::MixedRoundCounts> {
        self.serving
            .try_borrow()
            .ok()
            .filter(|serving| serving.mixed_rounds().is_some())
            .map(|serving| serving.mixed_round_counts())
    }

    /// The KV pool's `(blocks, free)` now, or `None`.
    #[must_use]
    pub fn kv_pool_figures(&self) -> Option<(u64, u64)> {
        self.assembly
            .try_borrow()
            .ok()
            .and_then(|assembly| assembly.runtime.kv_pool_figures())
    }

    /// **The prefix cache as the startup line names it**: `on` (live), `off` (switched off) or
    /// `unshared` (asked for, and this model's seats or backend share no block).
    ///
    /// **An encoder model is `unshared` whatever its seats and backend declare**: its entry refuses
    /// generation, and an encode runs on a borrowed seat that holds no positions before or after
    /// (ABI 17 group 20), so no request of it ever publishes or attaches a prefix. The runtime's
    /// cache reads as live for a dense `qwen3` encoder on AMD (its seats rewind and the backend
    /// declares group 28), which printed `on` for a cache nothing can reach.
    #[must_use]
    pub fn prefix_cache_word(&self) -> &'static str {
        if !self.resident.caches_prefixes() || !self.resident.reuses() {
            "off"
        } else if self.encoder() != EncoderDeclaration::None {
            "unshared"
        } else if self.prefix_cache_counts().is_some() {
            "on"
        } else {
            "unshared"
        }
    }

    /// What speculation did across every request this model answered, or `None` when it is off.
    #[must_use]
    pub fn speculation_counts(&self) -> Option<tenta_serving::execute::SpeculationCounts> {
        self.assembly
            .try_borrow()
            .ok()
            .and_then(|assembly| assembly.runtime.speculation_counts())
    }

    /// What this deployment permits a warm seat to be reused across, read off the composition.
    #[must_use]
    pub const fn prefix_sharing(&self) -> PrefixSharing {
        self.resident.prefix_sharing()
    }

    /// The grid a live seat's reuse is rounded to, read off the composition.
    #[must_use]
    pub const fn live_grid(&self) -> usize {
        self.resident.live_grid()
    }

    /// Whether this composition reuses a prefix, read off the composition.
    #[must_use]
    pub const fn reuses(&self) -> bool {
        self.resident.reuses()
    }

    /// Whether this composition blends, read off the composition. `ADR-0010`.
    #[must_use]
    pub const fn blends(&self) -> bool {
        self.resident.blends()
    }

    /// Whether this composition runs one dispatch for several requests, read off the composition.
    #[must_use]
    pub const fn batches_decode(&self) -> bool {
        self.resident.batches_decode()
    }

    /// Whether this composition speculates by prompt lookup, read off the composition.
    #[must_use]
    pub const fn speculates(&self) -> bool {
        self.resident.speculates()
    }

    /// Whether a drafter model is attached to this model, read off the composition.
    #[must_use]
    pub fn drafter_attached(&self) -> bool {
        self.resident.drafter_attached()
    }

    pub(super) fn attached_drafter_id(&self) -> Option<&str> {
        self.resident
            .start_figures()?
            .drafter
            .as_ref()
            .map(|entry| entry.id.as_str())
    }

    /// What fraction of a splice this composition recomputes, read off the composition.
    #[must_use]
    pub const fn blend_recompute(&self) -> f32 {
        self.resident.blend_recompute()
    }

    /// The reasoning span this model divides its answers at, or the declaration that it divides
    /// none.
    #[must_use]
    pub const fn reasoning(&self) -> &ReasoningSpan {
        &self.reasoning
    }

    /// Whether step 5 is the admitted model's own tokenizer, for the line an operator reads.
    #[must_use]
    pub const fn tokenizes(&self) -> bool {
        self.tokenize
    }

    /// Which of chapter 21's programs this model's entry installs, for the line an operator reads.
    #[must_use]
    pub const fn program(&self) -> Selection {
        self.program
    }

    /// What this model answers an encoder request with, for the line an operator reads.
    #[must_use]
    pub const fn encoder(&self) -> EncoderDeclaration {
        self.resident.ports.encoder()
    }

    /// The framing this model's step 5 adds, for the line an operator reads.
    #[must_use]
    pub const fn framing(&self) -> DeclaredFraming {
        self.framing
    }
}

impl ServingHost {
    /// Binds the listener over a resident model, refusing rather than panicking on a taken address.
    ///
    /// The limits are [`HttpLimits::carrying`] over this deployment's own context window, and there
    /// is no flag for them. Everything this reads arrives from outside the process, and a bound a
    /// caller can widen at the call site is not a bound — but a bound that refuses a prompt this
    /// deployment was cut to hold is not a bound either, it is a bug in front of the model. The
    /// body therefore carries what the cache can hold and the refusal comes from the cache or the
    /// model's window, which are the things that actually decide.
    pub fn bound(
        resident: ResidentServing,
        address: &str,
        program: Selection,
        framing: DeclaredFraming,
        tokenize: bool,
    ) -> io::Result<Self> {
        Self::bound_over(
            vec![(LOCAL_MODEL.to_owned(), resident)],
            address,
            program,
            framing,
            tokenize,
        )
    }

    /// **The server over every model the command line declared** (S7).
    ///
    /// The limits carry the **widest** window any of the models answers inside: one listener reads
    /// every request, and a body bound cut to the narrowest model would refuse a prompt the wide
    /// one was started to hold. Which window a request is actually admitted against is still that
    /// request's own model's, because that is the composition it is answered over.
    pub fn bound_over(
        models: Vec<(String, ResidentServing)>,
        address: &str,
        program: Selection,
        framing: DeclaredFraming,
        tokenize: bool,
    ) -> io::Result<Self> {
        let widest = models
            .iter()
            .map(|(_, resident)| resident.context_window())
            .max()
            .unwrap_or(0);
        let limits = HttpLimits::carrying(widest);
        Self::bound_with_over(models, address, limits, program, framing, tokenize)
    }

    /// The same host over bounds a caller names.
    ///
    /// **One constructor, not two, and `bound` above is the only shipped caller.** Which bounds
    /// `tenta serve` runs under is a decision this file takes once — [`HttpLimits::strict`] — and a
    /// second copy of this body behind a `cfg` would have been the pair of places this tree keeps
    /// paying for. What a caller may name here it names for one reason: the idle bound is ten
    /// seconds, and a suite that waits ten seconds to prove a bound exists is a suite that stops
    /// being run. That `bound` really passes the strict ones is asserted rather than assumed, in
    /// `the_hosts_own_limits_refuse_on_the_socket_and_the_server_stays_up`.
    ///
    /// **`cfg(test)` since S7.** The shipped road is [`Self::bound_over`], which carries however
    /// many models the command line declared; this one is the single-model spelling every
    /// assertion in this file was written against.
    #[cfg(test)]
    pub fn bound_with(
        resident: ResidentServing,
        address: &str,
        limits: HttpLimits,
        program: Selection,
        framing: DeclaredFraming,
        tokenize: bool,
    ) -> io::Result<Self> {
        Self::bound_with_over(
            vec![(LOCAL_MODEL.to_owned(), resident)],
            address,
            limits,
            program,
            framing,
            tokenize,
        )
    }

    /// **The server over groups of data-parallel replicas** (TF-P02-109, ADR-0061): each name is
    /// served by one composition, or by two or more replicas of the same model on distinct devices
    /// behind one name and one socket. A group is admitted before the socket is bound: its
    /// replicas must serve the same pins on the same declared GPU target, or the start is refused
    /// by name (an answer must not depend on which replica served it).
    pub fn bound_replicated_over(
        groups: Vec<(String, Vec<ResidentServing>)>,
        address: &str,
        program: Selection,
        framing: DeclaredFraming,
        tokenize: bool,
    ) -> io::Result<Self> {
        crate::admits_a_serving_composition()?;
        let widest = groups
            .iter()
            .flat_map(|(_, replicas)| replicas.iter())
            .map(ResidentServing::context_window)
            .max()
            .unwrap_or(0);
        let limits = HttpLimits::carrying(widest);
        let mut entries = Vec::new();
        for (name, replicas) in groups {
            if replicas.len() < 2 {
                entries.extend(
                    replicas
                        .into_iter()
                        .map(|resident| (name.clone(), None, resident)),
                );
                continue;
            }
            let identities = replicas
                .iter()
                .map(|resident| {
                    resident
                        .target
                        .clone()
                        .map(|target| tenta_serving::replicas::ReplicaIdentity {
                            versions: resident.versions.clone(),
                            target,
                        })
                        .ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidInput,
                                format!("a replica of `{name}` declares no GPU target"),
                            )
                        })
                })
                .collect::<io::Result<Vec<_>>>()?;
            tenta_serving::replicas::admit_group(&identities).map_err(|refusal| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("replicas of `{name}` are refused: {refusal}"),
                )
            })?;
            entries.extend(
                replicas
                    .into_iter()
                    .enumerate()
                    .map(|(index, resident)| (name.clone(), Some(index), resident)),
            );
        }
        Self::bound_entries(entries, address, limits, program, framing, tokenize)
    }

    /// [`Self::bound_with`] over several models. The one body every constructor above reaches.
    pub fn bound_with_over(
        models: Vec<(String, ResidentServing)>,
        address: &str,
        limits: HttpLimits,
        program: Selection,
        framing: DeclaredFraming,
        tokenize: bool,
    ) -> io::Result<Self> {
        crate::admits_a_serving_composition()?;
        let entries = models
            .into_iter()
            .map(|(name, resident)| (name, None, resident))
            .collect();
        Self::bound_entries(entries, address, limits, program, framing, tokenize)
    }

    /// The body every constructor reaches: one entry a composition, a name, and for a replica of a
    /// group its index. Names are unique except among the replicas of one group.
    fn bound_entries(
        models: Vec<(String, Option<usize>, ResidentServing)>,
        address: &str,
        limits: HttpLimits,
        program: Selection,
        framing: DeclaredFraming,
        tokenize: bool,
    ) -> io::Result<Self> {
        // **The other consumer of an entry, and the refusal comes before the socket.** The same
        // rule as `serve_through_entry`: a command that may not take one request through the entry
        // may not stand up a server that takes many. It sat below `HttpServer::bound` and below
        // `assemble` for one commit, which is a refusal delivered after the port is listening and
        // the entry is built — the position mistake this file's own comment warns about, made in
        // the commit that wrote the warning. A critic measured it.
        crate::admits_a_serving_composition()?;
        if models.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a server with no model can answer nothing",
            ));
        }
        // **One name, one model.** Two `--model` flags under one name would give the router two
        // answers and the client whichever came first.
        for (index, (name, replica, _)) in models.iter().enumerate() {
            if name.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a model served under the empty name cannot be asked for",
                ));
            }
            if models[..index].iter().any(|(other, other_replica, _)| {
                other == name && (replica.is_none() || other_replica.is_none())
            }) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("two models are declared under the name `{name}`"),
                ));
            }
        }
        let mut names: Vec<String> = Vec::new();
        for (name, _, _) in &models {
            if !names.contains(name) {
                names.push(name.clone());
            }
        }
        // **One credential for the whole server**, minted by the first model's ports and installed
        // on every other model's. A bearer that depended on which name a client asked for would be
        // a bearer no client could be told once.
        let operator = models[0].2.ports.operator().clone();
        let server = HttpServer::bound(address, limits).map_err(refusal_as_io)?;
        let mut built = Vec::with_capacity(models.len());
        // **Several models on one card under one byte budget share the device's room road** (the memory plan's A12, point
        // 2): one use clock, and an idle context goes back for another model's request oldest first, whichever model holds
        // it. Replicas are on cards of their own; a server of one model has nobody to give to.
        let device_room = (models.len() > 1
            && models.iter().all(|(_, replica, _)| replica.is_none())
            && crate::precision::names_pool_accounting())
        .then(tenta_serving::device_room::DeviceRoom::new);
        detail!(
            "tenta serve device_room={} models={}",
            if device_room.is_some() {
                "shared"
            } else {
                "none"
            },
            models.len()
        );
        for (name, replica, resident) in models {
            let resident = resident.presenting(operator.clone()).named(&name, &names);
            // The window is the composition's: one number, and no caller can hand the host another.
            let context_window = resident.context_window();
            // Built once, here, and not once per request. See [`Self::serve_one`].
            let tower = resident.tower.as_ref().map(|(tower, _)| Rc::clone(tower));
            let paired = tower.is_some();
            let (mut assembly, entry) = assemble(
                &resident.ports,
                (Rc::clone(&resident.executor), tower),
                resident.versions.clone(),
                program,
                framing,
                resident.max_output_tokens,
            )?;
            if let Some(room) = &device_room {
                assembly.runtime.join_device_room(room);
                assembly.runtime.name_in_device_room(&name);
            }
            if paired {
                println!("tenta vision_tower attached=true model={name}");
            }
            let reasoning = resident.ports.reasoning.clone();
            // **The interleaving driver, built once beside the composition it drives.**
            //
            // It takes the entry by value, which is what makes there be exactly one governor, one
            // authorization gate and one request counter for the life of the server — the four
            // things `serve_one`'s doc lists as moving with a resident composition. A host that
            // built a second entry for the concurrent path would have restarted the tenant's
            // window on every request, which is the defect a resident `Assembly` was introduced to
            // fix.
            let serving = seat_pool(entry, &assembly.runtime, resident.pass_rules())?;
            let reads_stable_prefix = serving.entry().prefill_chunk_tokens().is_some_and(|chunk| {
                tenta_serving::FlowRuntime::reads_stable_prefix(&assembly.runtime, chunk)
            });
            detail!("tenta serve model={name} {}", resident.mixed_line);
            built.push(ModelHost {
                name,
                replica,
                lost: std::cell::Cell::new(false),
                resident,
                serving: RefCell::new(serving),
                assembly: RefCell::new(assembly),
                context_window,
                program,
                framing,
                tokenize,
                reasoning,
                reads_stable_prefix,
            });
        }
        // **The pool's warm-up** (the memory plan's S3, its first stage): every model alone on its card promises a scratch
        // seat one served window and gives it back, so the backend maps the window ahead of the first request (a pool
        // that grows on demand kept the first request's maps on its time to first token) and keeps it mapped; the device's
        // free memory and the pool's mapped bytes are read before and after
        if device_room.is_none() && crate::precision::names_pool_accounting() {
            for model in &built {
                if model.resident.ports.encoder != EncoderDeclaration::None {
                    continue;
                }
                warm_the_pool(&model.name, &model.resident.executor, model.context_window)?;
            }
        }
        Ok(Self {
            models: built,
            server,
            limits,
            turn: std::cell::Cell::new(0),
            spent: RefCell::new(Vec::new()),
            turn_cost: std::convert::identity,
            keep_alive: None,
            doorway: std::cell::OnceCell::new(),
            started: Instant::now(),
            started_unix: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |since| since.as_secs()),
            tickets: std::cell::Cell::new(0),
            tier_lines: RefCell::new((None, Vec::new())),
            room_retry: std::cell::Cell::new(ROOM_RETRY_LEAST),
            idle_timer_woke: std::cell::Cell::new(None),
            #[cfg(test)]
            answered_pause: Duration::ZERO,
        })
    }

    /// **Keeps HTTP/1.1 connections alive under `limits`** (K9): set before the first round.
    /// **Charges every turn one millisecond, whatever it took** (tests of the turn order): the fair-by-time rule then
    /// alternates the models with something seated exactly, as a rotation, on any machine.
    #[cfg(test)]
    pub(crate) fn charge_every_turn_alike(&mut self) {
        self.turn_cost = |_| Duration::from_millis(1);
    }

    /// **Stays `pause` after every answer before settling its connection** (tests of when the loop lets go of a
    /// request).
    #[cfg(test)]
    pub(crate) fn pause_after_every_answer(&mut self, pause: Duration) {
        self.answered_pause = pause;
    }

    pub fn keep_connections_alive(&mut self, limits: tenta_serving::keepalive::KeepAliveLimits) {
        self.keep_alive = Some(limits);
    }

    /// The keep-alive bounds in force, `None` without keep-alive.
    #[must_use]
    pub const fn keep_alive(&self) -> Option<tenta_serving::keepalive::KeepAliveLimits> {
        self.keep_alive
    }

    /// **The next connection's request, read on this loop** (R8): through the doorway when
    /// keep-alive is on — a newly accepted connection or a kept one whose next request has begun —
    /// and from the listener as before otherwise. `block` waits for one.
    ///
    /// **A wait that blocks while a move is in flight wakes every [`IDLE_MOVE_WAKE`]** (ADR-0069 step 3's host row 3.7):
    /// `moves` is asked at each wake ([`ExecutorFlowRuntime::advance_moves_while_idle`] of every model: `poll_transfer` and
    /// `collect_transfer` and the landing's own words, never a word that settles the device), so an export with no
    /// request behind it lands while nobody connects; once it answers that nothing is on its way, the wait blocks as
    /// before.
    ///
    /// **And it blocks no longer than the next idle timer** (the Mac's finding of 2026-11-24: an idle server waited for a
    /// connection and no timer ever fired, so a session idle for its thirty minutes stayed on the device until the next
    /// request's rounds): `timer` answers when the next one ends that no pass has judged
    /// ([`ExecutorFlowRuntime::next_idle_deadline`] of every model), and a wait that reaches it answers that nothing
    /// arrived, so the round runs its pass with nothing seated, which demotes ahead
    /// ([`tenta_serving::ports::FlowRuntime::demote_ahead`]) and judges the timers, and the next wait asks the timer
    /// again. Two timer wakes are [`IDLE_TIMER_WAKES_APART`] apart at least, whatever the timer answers. On the
    /// doorway's road, the one `tenta serve` takes.
    fn next_connection(
        &self,
        block: bool,
        hold_until: Option<Instant>,
        clock: &dyn tenta_serving::SecureClock,
        moves: &dyn Fn() -> io::Result<bool>,
        timer: &dyn Fn() -> Option<Instant>,
    ) -> io::Result<ServingResult<Option<Arrived>>> {
        let Some(limits) = self.keep_alive else {
            // the road without keep-alive: a wait that blocks accepts without blocking while a move is in flight, a wake
            // apart
            if block {
                while moves()? {
                    self.server
                        .listen_without_blocking(true)
                        .map_err(refusal_as_io)?;
                    match self.server.accept_and_read(clock) {
                        Ok(None) => std::thread::sleep(IDLE_MOVE_WAKE),
                        arrived => return Ok(arrived),
                    }
                }
            }
            self.server
                .listen_without_blocking(!block)
                .map_err(refusal_as_io)?;
            return Ok(self.server.accept_and_read(clock));
        };
        if self.doorway.get().is_none() {
            let opened =
                tenta_serving::keepalive::Doorway::open(&self.server, limits, self.prompt_makers())
                    .map_err(refusal_as_io)?;
            let _set = self.doorway.set(opened);
        }
        let Some(doorway) = self.doorway.get() else {
            return Err(io::Error::other("the doorway did not open"));
        };
        // **Held for the rest of a burst** (the first request of a burst used to run in a pass of its own): with nothing queued and a request on its way (a connection being
        // gathered), the loop waits for it up to `hold_until`; with nothing on its way it does not wait at all.
        let arrival = match (block, hold_until) {
            (false, Some(until)) => doorway.next_until(until),
            (true, _) => loop {
                if moves()? {
                    if let Some(arrival) = doorway.next_within(IDLE_MOVE_WAKE) {
                        break Some(arrival);
                    }
                    continue;
                }
                let Some(due) = timer() else {
                    break doorway.next(true);
                };
                // (a timer that is due answers that nothing arrived: the round's pass with nothing seated runs it)
                let due = self
                    .idle_timer_woke
                    .get()
                    .map_or(due, |woke| due.max(woke + IDLE_TIMER_WAKES_APART));
                let arrival = doorway.next_within(due.saturating_duration_since(Instant::now()));
                if arrival.is_none() {
                    self.idle_timer_woke.set(Some(Instant::now()));
                }
                break arrival;
            },
            (false, None) => doorway.next(false),
        };
        Ok(match arrival {
            None => Ok(None),
            Some(arrival) => self.server.read_arrival(arrival, clock).map(Some),
        })
    }

    /// **The prompt makers of this server's text models**, one a served name: the template and the
    /// encoder each composition's ports install (`ServingPorts::prompt_ports`), shared with the
    /// doorway's gatherers, which make a generation prompt off the loop
    /// (`tenta_serving::gathered_prompt`); a replica's are declared to make the same prompt as the
    /// first composition of its name. Each carries the credential its ports verify, so a gatherer
    /// makes a prompt only for a request presenting it, and whether the composition reads a stable
    /// prefix ([`ModelHost::reads_stable_prefix`], read when the host was built, so no borrow of a
    /// composition is asked here). An encoder model serves no generation and has none, nor does a
    /// composition whose ports refuse a text prompt (its loop refuses each such request, as before).
    fn prompt_makers(&self) -> PromptMakers {
        let mut makers: Vec<(String, PromptMaker)> = Vec::new();
        for model in &self.models {
            if model.resident.ports.encoder != EncoderDeclaration::None {
                continue;
            }
            let Ok((template, encoder)) = model.resident.ports.prompt_ports(model.tokenize) else {
                continue;
            };
            let (template, encoder) = (Arc::clone(template), Arc::clone(encoder));
            let measures = model.reads_stable_prefix;
            match makers.iter_mut().find(|(name, _)| *name == model.name) {
                Some((_, maker)) => maker.serving_also(template, encoder, measures),
                None => {
                    let mut maker = PromptMaker::new(
                        template,
                        encoder,
                        Arc::new(model.resident.ports.operator.clone()) as SharedVerifier,
                        model.reasoning.clone(),
                        measures,
                    );
                    if let Some(reader) = model.resident.ports.images.clone() {
                        maker = maker.reading(reader);
                    }
                    makers.push((model.name.clone(), maker));
                }
            }
        }
        PromptMakers::of(makers)
    }

    /// The indexes of the compositions serving `name`: one for a model served alone, the group's
    /// replicas in index order otherwise, none for a name this server does not serve.
    fn hosts_named(&self, name: &str) -> Vec<usize> {
        self.models
            .iter()
            .enumerate()
            .filter(|(_, held)| held.name == name)
            .map(|(index, _)| index)
            .collect()
    }

    /// [`Self::hosts_named`] without the replicas whose card is lost (TF-P02-121).
    fn live_hosts_named(&self, name: &str) -> Vec<usize> {
        self.hosts_named(name)
            .into_iter()
            .filter(|index| !self.models[*index].lost.get())
            .collect()
    }

    /// **Marks a replica lost when `refusal` says its device is** (TF-P02-121), and says so once.
    /// A model served alone is never marked: its refusals are answered exactly as before.
    fn note_lost(&self, index: usize, refusal: &ServingRefusal) {
        let model = &self.models[index];
        if model.replica.is_none()
            || refusal.machine_code() != Some("device_lost")
            || model.lost.replace(true)
        {
            return;
        }
        let live = self.live_hosts_named(&model.name).len();
        eprintln!(
            "tenta replicas lost replica={} live={live} reason=\"{refusal}\" (its queued requests \
             go to a live replica; its seated ones end with device_lost)",
            model.label()
        );
    }

    /// Whether model `index` still takes a client from the socket: a lost replica only while
    /// every replica of its name is lost, so its clients are read and told `device_lost`.
    fn reads_for(&self, index: usize) -> bool {
        let model = &self.models[index];
        !model.lost.get() || self.live_hosts_named(&model.name).is_empty()
    }

    /// Every name this server answers to, once each, in declaration order.
    fn served_names(&self) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        for held in &self.models {
            if !names.contains(&held.name) {
                names.push(held.name.clone());
            }
        }
        names
    }

    /// **What the replica router reads of each candidate right now** (TF-P02-109): seats, requests
    /// seated and queued, the prompt tokens queued, the holding bound, and — for a request routing
    /// is given — the tokens of its prompt the candidate's radix cache holds, by a read that counts
    /// and moves nothing.
    fn replica_views(
        &self,
        candidates: &[usize],
        routing: Option<&Routing>,
        assemblies: &[std::cell::RefMut<'_, Assembly>],
        held: &RoundHeld<'_>,
    ) -> Vec<tenta_serving::replicas::ReplicaView> {
        candidates
            .iter()
            .map(|&index| tenta_serving::replicas::ReplicaView {
                seats: held.room[index],
                live: held.open[index].len(),
                queued: held.waiting[index].len(),
                queued_prompt_tokens: held.waiting[index]
                    .iter()
                    .map(|client| {
                        client
                            .routing
                            .as_ref()
                            .map_or(0, |routing| routing.tokens.len() as u64)
                    })
                    .sum(),
                holding_room: held.holding[index],
                blocked: held.blocked[index].is_some(),
                cached_prefix_tokens: routing.map_or(0, |routing| {
                    assemblies[index]
                        .runtime
                        .cached_prefix_tokens(routing.asking, &routing.tokens)
                }),
            })
            .collect()
    }

    /// **Chooses the replica of a group that takes a newly read request** (TF-P02-109, ADR-0061):
    /// prefix affinity, else least loaded, ties by index. The request is encoded once, by the
    /// first candidate's template and tokenizer (every replica serves the same ones, which the
    /// group's admission checked by pin), and who asks is read from its credential; a request that
    /// cannot be encoded here, or whose credential is not accepted, is routed without affinity and
    /// is refused by the entry as it would be anywhere. When no replica can hold another request
    /// the least held takes it past its bound, as a model served alone does.
    #[allow(clippy::too_many_arguments)]
    fn route_to_replica(
        &self,
        candidates: &[usize],
        request: &ServingRequest,
        ports: &[InstalledPorts<'_>],
        assemblies: &mut [std::cell::RefMut<'_, Assembly>],
        drivers: &[std::cell::RefMut<'_, ConcurrentServing<ExecutorFlowRuntime>>],
        clock: &dyn tenta_serving::SecureClock,
        held: &RoundHeld<'_>,
    ) -> (usize, Option<Routing>) {
        let first = candidates[0];
        let routing = (request.service() == tenta_serving::ServiceClass::Generation
            && self.models[first].resident.caches_prefixes())
        .then(|| Self::prompt_routing(first, request, ports, assemblies, drivers, clock))
        .flatten();
        let views = self.replica_views(candidates, routing.as_ref(), assemblies, held);
        let chosen = tenta_serving::replicas::route(&views).map_or_else(
            || {
                views
                    .iter()
                    .enumerate()
                    .min_by_key(|(at, view)| (view.held(), *at))
                    .map_or(0, |(at, _)| at)
            },
            |route| route.replica,
        );
        (candidates[chosen], routing)
    }

    /// **A generation request's prompt as tokens and who asks**, read through composition
    /// `index`'s template, tokenizer and credential check, or `None` when any of them refuses it
    /// (the entry then refuses it as it would anywhere). Counts and changes nothing.
    fn prompt_routing(
        index: usize,
        request: &ServingRequest,
        ports: &[InstalledPorts<'_>],
        assemblies: &mut [std::cell::RefMut<'_, Assembly>],
        drivers: &[std::cell::RefMut<'_, ConcurrentServing<ExecutorFlowRuntime>>],
        clock: &dyn tenta_serving::SecureClock,
    ) -> Option<Routing> {
        // the tokens its gatherer encoded where these ports made them, never a second encode on the loop
        let tokens = match request.gathered_tokens(&ports[index]) {
            Some(tokens) => std::sync::Arc::from(tokens),
            None => ports[index]
                .template()
                .and_then(|template| {
                    template.render_with(request.turns(), &request.render_context())
                })
                .and_then(|rendered| ports[index].encoder()?.encode(&rendered))
                .ok()?
                .into(),
        };
        let tenant = drivers[index]
            .credential_tenant(
                request.credential(),
                &ports[index],
                clock,
                &mut assemblies[index].audit,
            )
            .ok()?;
        Some(Routing {
            tokens,
            asking: tenta_serving::execute::RequestIdentity {
                tenant,
                context: SecurityContextId::new(1).ok()?,
            },
        })
    }

    /// **Notes a waiting request's prompt in composition `index`'s prefix cache, once**
    /// (TF-P02-133), read where the router did not and kept ([`Waiting::routing`]).
    #[allow(clippy::too_many_arguments)]
    fn note_waiting(
        index: usize,
        client: &mut Waiting,
        noted: &mut std::collections::HashSet<u64>,
        ports: &[InstalledPorts<'_>],
        assemblies: &mut [std::cell::RefMut<'_, Assembly>],
        drivers: &[std::cell::RefMut<'_, ConcurrentServing<ExecutorFlowRuntime>>],
        clock: &dyn tenta_serving::SecureClock,
    ) {
        if client.request.service() != tenta_serving::ServiceClass::Generation
            || !noted.insert(client.ticket)
        {
            return;
        }
        let span = tenta_serving::hot_trace::Span::start();
        if client.routing.is_none() {
            client.routing =
                Self::prompt_routing(index, &client.request, ports, assemblies, drivers, clock);
        }
        if let Some(routing) = client.routing.as_ref() {
            assemblies[index]
                .runtime
                .note_prompt_arrival(routing.asking, &routing.tokens);
        }
        span.stop(tenta_serving::hot_trace::Point::ServeNotePrompt);
    }

    /// **Sends a queued request to another replica of its name when this one cannot seat it**
    /// (TF-P02-109). Only the head of a replica's queue is considered, only while the replica has
    /// no free seat or is blocked on pool blocks, and only to a replica that can seat one more
    /// now ([`tenta_serving::replicas::reroute_queued`]). The request keeps its place in time (its
    /// `since`, its ticket) and its connection; nothing was written for it.
    fn rebalance_queued(
        &self,
        assemblies: &mut [std::cell::RefMut<'_, Assembly>],
        waiting: &mut [std::collections::VecDeque<Waiting>],
        open: &[Vec<(RequestId, Seated)>],
        room: &[usize],
        holding: &[usize],
        blocked_at: &mut [Option<usize>],
    ) {
        if self.models.iter().all(|held| held.replica.is_none()) {
            return;
        }
        let mut done: Vec<&str> = Vec::new();
        for from in 0..self.models.len() {
            if self.models[from].replica.is_none()
                || done.contains(&self.models[from].name.as_str())
            {
                continue;
            }
            let name = self.models[from].name.as_str();
            done.push(name);
            let candidates = self.live_hosts_named(name);
            // Each replica's head at most once a round, so a request is never passed back and forth.
            for &source in &candidates {
                if waiting[source].is_empty() {
                    continue;
                }
                // A head moves by load alone; the prompt's cached prefix steers it only where the
                // router read the prompt (a generation request on a model that caches prefixes).
                let routing = waiting[source]
                    .front()
                    .and_then(|head| head.routing.as_ref());
                let held = RoundHeld {
                    open,
                    waiting,
                    room,
                    holding,
                    blocked: blocked_at,
                };
                let views = self.replica_views(&candidates, routing, assemblies, &held);
                let at = candidates
                    .iter()
                    .position(|index| *index == source)
                    .unwrap_or(0);
                let Some(route) = tenta_serving::replicas::reroute_queued(
                    &views,
                    at,
                    blocked_at[source].is_some(),
                ) else {
                    continue;
                };
                let target = candidates[route.replica];
                if let Some(client) = waiting[source].pop_front() {
                    // The block the old head waited for is not the next one's: ask again.
                    blocked_at[source] = None;
                    // Keep the target's queue in arrival order: the oldest waits longest.
                    let at = waiting[target]
                        .iter()
                        .position(|queued| queued.since > client.since)
                        .unwrap_or(waiting[target].len());
                    waiting[target].insert(at, client);
                }
            }
        }
    }

    /// **The `/v1/stats` report, read off what the round holds right now.**
    ///
    /// Built between two turns on the serving thread: counters the seats already keep, the pool
    /// figures the executor reports (a host-side read, no step), and the clients still waiting for
    /// a seat. It never blocks generation because it runs on the loop that generates, once per ask.
    fn stats_report(
        &self,
        drivers: &[std::cell::RefMut<'_, ConcurrentServing<ExecutorFlowRuntime>>],
        assemblies: &[std::cell::RefMut<'_, Assembly>],
        waiting: &[std::collections::VecDeque<Waiting>],
        open: &[Vec<(RequestId, Seated)>],
    ) -> StatsReport {
        let models = self
            .models
            .iter()
            .enumerate()
            .map(|(index, model)| {
                let encoder = matches!(assemblies[index].encoder_model, ServedEncoder::Executor(_));
                let kv = if encoder {
                    None
                } else {
                    assemblies[index].runtime.kv_pool_figures().map(
                        |(blocks_total, blocks_free)| KvStats {
                            blocks_total,
                            blocks_free,
                            window_tokens: u64::try_from(model.context_window).unwrap_or(u64::MAX),
                        },
                    )
                };
                let mut requests: Vec<RequestStats> = drivers[index]
                    .seat_progress()
                    .into_iter()
                    .filter(|progress| open[index].iter().any(|(id, _)| *id == progress.request))
                    .map(|progress| RequestStats {
                        id: progress.request.get().to_string(),
                        phase: if progress.prefilling {
                            RequestPhase::Prefill
                        } else {
                            RequestPhase::Decode
                        },
                        prompt_tokens: progress.prompt_tokens,
                        generated_tokens: progress.generated_tokens,
                        max_tokens: Some(progress.max_tokens),
                        kv_blocks: assemblies[index].runtime.slot_blocks(progress.slot),
                        // A request swapped out to host memory waits for blocks (ADR-0055).
                        waiting_for: progress.swapped.then_some("blocks"),
                        waited_ms: 0,
                        speculation: assemblies[index]
                            .runtime
                            .peek_request_speculation(progress.request)
                            .filter(|record| record.off_reason.is_none())
                            .map(|record| (record.verify_steps, record.drafted, record.accepted)),
                    })
                    .collect();
                requests.extend(waiting[index].iter().map(|client| {
                    RequestStats {
                        id: format!("queued-{}", client.ticket),
                        phase: RequestPhase::Queued,
                        prompt_tokens: 0,
                        generated_tokens: 0,
                        kv_blocks: 0,
                        // A backend that hands seats out on demand has no seat to wait for: the
                        // request waits for what a seat is made of, memory (ADR-0067).
                        waiting_for: Some(if drivers[index].hands_seats_out() {
                            "blocks"
                        } else {
                            "seat"
                        }),
                        waited_ms: u64::try_from(client.since.elapsed().as_millis())
                            .unwrap_or(u64::MAX),
                        speculation: None,
                        max_tokens: client
                            .request
                            .overrides()
                            .iter()
                            .rev()
                            .find(|(key, _)| *key == ConfigKey::MaxTokens)
                            .map(|(_, value)| *value),
                    }
                }));
                ModelStats {
                    name: model.name.clone(),
                    replica: model.replica,
                    lost: model.lost.get(),
                    seats: SeatStats {
                        total: u64::from(drivers[index].seats()),
                        busy: drivers[index].in_flight() as u64,
                    },
                    kv,
                    prefix_cache: if encoder {
                        None
                    } else {
                        assemblies[index].runtime.prefix_cache_counts()
                    },
                    preemption: assemblies[index]
                        .runtime
                        .swaps_seats()
                        .then(|| drivers[index].preemption_counts()),
                    drafter_attached: model.drafter_attached(),
                    start: model.resident.start_figures().cloned(),
                    requests,
                }
            })
            .collect();
        StatsReport {
            uptime_ms: u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX),
            models,
        }
    }

    /// Authenticates a statistics ask exactly as the entry authenticates a request and writes the
    /// report, or the refusal. The connection closes after it.
    fn answer_stats(
        mut ask: StatsAsk,
        report: &StatsReport,
        driver: &ConcurrentServing<ExecutorFlowRuntime>,
        ports: &InstalledPorts<'_>,
        clock: &dyn tenta_serving::SecureClock,
        audit: &mut CountingAudit,
    ) {
        let written = match driver.credential_tenant(&ask.credential, ports, clock, audit) {
            Ok(_tenant) => HttpServer::write_stats(&mut ask.stream, report, false),
            Err(refusal) => {
                write_said_refusal(&mut ask.stream, &refusal, WireDialect::Native, false, false)
            }
        };
        // A client that went away is not the server's problem.
        drop(written);
    }

    /// **Answers `GET /v1/models[/{id}]`** with the models this caller may use: each served name
    /// is put to its own model's entry as a `model` field is (`check_model_visible`), so a name
    /// that belongs to another tenant is absent from the list and `404` by id, exactly as a name
    /// nobody serves. A credential the entry refuses is refused as `/v1/stats` refuses it.
    fn answer_models(
        &self,
        mut ask: ModelsAsk,
        drivers: &[std::cell::RefMut<'_, ConcurrentServing<ExecutorFlowRuntime>>],
        assemblies: &mut [std::cell::RefMut<'_, Assembly>],
        ports: &[InstalledPorts<'_>],
        clock: &dyn tenta_serving::SecureClock,
    ) {
        let hosts: std::collections::HashMap<&str, usize> = self
            .models
            .iter()
            .enumerate()
            .rev()
            .map(|(index, model)| (model.name.as_str(), index))
            .collect();
        let answer = tenta_serving::visible_names(
            self.models.iter().map(|model| model.name.as_str()),
            |name| {
                let index = hosts[name];
                drivers[index].check_model_visible(
                    &ask.credential,
                    name,
                    &ports[index],
                    clock,
                    &mut assemblies[index].audit,
                )
            },
        )
        .and_then(|visible| {
            tenta_serving::models_answer(ask.id.as_deref(), &visible, self.started_unix)
        });
        let written = match answer {
            Ok(body) => HttpServer::write_models(&mut ask.stream, body, false),
            Err(refusal) => write_said_refusal(
                &mut ask.stream,
                &refusal,
                WireDialect::ChatCompletions,
                false,
                false,
            ),
        };
        // A client that went away is not the server's problem.
        drop(written);
    }

    /// **Runs staged encoder requests of one model through shared forward passes and writes each
    /// its own answer** (TF-P02-105), on the socket it arrived on, in the order they were staged:
    /// each as soon as the call holding its inputs has run, before the next call starts.
    #[allow(clippy::too_many_arguments)]
    fn answer_encoders(
        &self,
        staged: Vec<tenta_serving::StagedEncode<'_>>,
        owners: Vec<(usize, Seated)>,
        driver: &mut ConcurrentServing<ExecutorFlowRuntime>,
        ports: &InstalledPorts<'_>,
        encoder: &mut ServedEncoder,
        results: &mut NoResultCache,
        clock: &dyn tenta_serving::SecureClock,
        audit: &mut dyn tenta_serving::AuditSink,
        budget: Option<usize>,
        (answered, back, keep): (&mut Vec<Answered>, &mut Vec<EncoderBack>, &[EncoderQueued]),
    ) {
        if staged.is_empty() {
            return;
        }
        let mut round = tenta_serving::EncodeRound::new(staged);
        for (at, mut seated) in owners {
            let Some(outcome) =
                driver.finish_next_encoder(&mut round, encoder, results, clock, &mut *audit)
            else {
                break;
            };
            // **an encode the one budget cannot back now waits** (AMD's review M2 of 2026-11-17): back to the head of the
            // queue inside the pool's drain deadline, answered as a room refusal only past it
            if let Err(ServingRefusal::EncoderRoomShort { detail }) = &outcome
                && keep
                    .get(at)
                    .is_some_and(|queued| queued.1.elapsed() < tenta_serving::drain::limits().hard)
            {
                back.push((at, seated, encoder_short(detail)));
                continue;
            }
            let status = outcome.as_ref().map_or_else(|r| r.http_status(), |_| 200);
            let tenant = seated.kept_under(
                self.keep_alive.as_ref(),
                budget.is_none_or(|left| left > 0),
                status,
                driver,
                ports,
                clock,
                &mut *audit,
            );
            let (done, written) = answer_encoded(&mut seated, outcome, tenant.is_some());
            answered.push(done);
            self.settle(seated, tenant, written);
        }
    }

    /// **A connection after its answer** (K1, K2): kept for its next request under `tenant` when
    /// the answer was written whole with `Connection: keep-alive`, closed otherwise.
    fn settle(&self, seated: Seated, tenant: Option<u64>, written: bool) {
        #[cfg(test)]
        std::thread::sleep(self.answered_pause);
        match (tenant, written, self.doorway.get()) {
            (Some(tenant), true, Some(doorway)) => {
                doorway.park(seated.stream, seated.connection, tenant);
            }
            _ => drop(seated),
        }
    }

    /// Every model this server was started with, in the order they were declared.
    #[must_use]
    pub fn models(&self) -> &[ModelHost] {
        &self.models
    }

    /// **The one model of a server that has one.**
    ///
    /// Every caller of it is a road that serves one model — `agreement`, and every test written
    /// before a server could hold two. A multi-model server routes by name instead and never comes
    /// here.
    fn only(&self) -> io::Result<&ModelHost> {
        match self.models.as_slice() {
            [one] => Ok(one),
            models => Err(io::Error::other(format!(
                "this server holds {} models and the caller asked for the one",
                models.len()
            ))),
        }
    }

    /// The address the listener actually took, which for port `0` is the one the host chose.
    pub fn address(&self) -> io::Result<SocketAddr> {
        self.server.address().map_err(refusal_as_io)
    }

    /// The one model's figures, for a server that holds one. See [`Self::only`] and
    /// [`ModelHost`], which is where these live now.
    ///
    /// What this deployment permits a warm seat to be reused across, read off the composition.
    #[must_use]
    pub fn prefix_sharing(&self) -> PrefixSharing {
        self.only()
            .map_or(PrefixSharing::Disabled, |model| model.prefix_sharing())
    }

    /// The grid a live seat's reuse is rounded to, read off the composition.
    #[must_use]
    pub fn live_grid(&self) -> usize {
        self.only().map_or(0, ModelHost::live_grid)
    }

    /// Whether this composition reuses a prefix, read off the composition.
    #[must_use]
    pub fn reuses(&self) -> bool {
        self.only().is_ok_and(ModelHost::reuses)
    }

    /// Whether this composition blends, read off the composition. `ADR-0010`.
    #[must_use]
    pub fn blends(&self) -> bool {
        self.only().is_ok_and(ModelHost::blends)
    }

    /// What fraction of a splice this composition recomputes, read off the composition.
    #[must_use]
    pub fn blend_recompute(&self) -> f32 {
        self.only().map_or(0.0, ModelHost::blend_recompute)
    }

    /// The seats the one model declared. **The sum across models for a server that holds several**,
    /// which is what an operator's start-up line reports and what a client's concurrency is
    /// measured against.
    ///
    /// **It is not a bound on acceptance.** It was read as one until the S6/S7 review: a round
    /// that stopped reading the listener at the sum let one model's queue spend the whole
    /// server's allowance, and a connection to a model with a free seat was then never read. What
    /// bounds a round is [`Self::holding_room`], per model. See
    /// [`Self::serve_round_over_models`].
    ///
    /// **`cfg(test)` since it stopped being a bound.** The start-up line prints each model's own
    /// seats off [`ModelHost`], so with the ceiling gone the shipped binary has no reader for the
    /// sum at all; what is left is a description this file's own tests hold to.
    #[cfg(test)]
    #[must_use]
    pub fn seats(&self) -> u64 {
        self.models.iter().map(ModelHost::seats).sum()
    }

    /// **How many connections one round may hold for one model: its seats, and one client waiting
    /// per seat.**
    ///
    /// The seats are what can be answered at once. The waiting half is what makes a freed seat
    /// refill without another trip to the listener — a connection is read, routed and held until
    /// its **own** model has room, which is what [`Waiting`] is for. One per seat rather than an
    /// unbounded queue, so a backlog on one model stays a number this round can name.
    #[must_use]
    const fn holding_room(seats: usize) -> usize {
        seats.saturating_mul(2)
    }

    /// The methods and targets this server answers on, read from the core rather than written
    /// again.
    ///
    /// Plural since `TF-P02-024` put the chat-completions shape beside the native one. A caller
    /// that announced only the first told the operator the second was not there.
    #[must_use]
    pub fn routes(&self) -> Vec<(&'static str, &'static str)> {
        tenta_serving::answered_routes()
    }

    /// The bearer a client has to present.
    ///
    /// **This is credential material and the caller is printing it.** `tenta serve` mints a
    /// process-local credential the way `tenta run` does and has to tell the operator what it is,
    /// because there is no identity provider in this binary and `LocalOperator` verifies exactly
    /// one string. What that costs is written down rather than implied: the material reaches this
    /// process's standard output, so a `serve` whose output is captured has the credential in the
    /// capture, and the credential is good for `CREDENTIAL_LIFETIME_SECONDS`. It is bound to one
    /// process; killing the server ends it.
    #[must_use]
    pub fn credential(&self) -> &str {
        // Every model's ports verify the same material; the constructor installs the first model's
        // on all of them. See `bound_with_over`.
        self.models[0].resident.ports.operator.material()
    }

    /// Accepts one connection, answers it through the entry and writes the answer.
    ///
    /// `Err` means the **listener** failed, which is the only failure that ends a server. A request
    /// this server refused comes back as [`Answered::Refused`] with the client's answer already
    /// written.
    ///
    /// One connection, and that is the whole of what it adds over [`Self::serve_round`]: it runs a
    /// round whose accept budget is one, so the listener is never asked for a second client and the
    /// answer is the one the round produced.
    ///
    /// **`cfg(test)` since the round exists**, because the shipped binary has no caller for it: the
    /// server serves rounds. It stays because a test that asserts one request's answer should say
    /// *one request* in its own text rather than index into a list of one — and because a round of
    /// one is the shape every assertion in this file was written against.
    #[cfg(test)]
    pub fn serve_one(&self) -> io::Result<Answered> {
        let mut answered = self.serve_round(Some(1))?;
        if answered.len() == 1 {
            return Ok(answered.remove(0));
        }
        Err(io::Error::other(format!(
            "a round whose accept budget was one answered {} connections",
            answered.len()
        )))
    }

    /// **Accepts and answers as many connections at once as this backend declared seats for.**
    ///
    /// The round waits for its first client and then stops waiting: from that moment the listener
    /// is non-blocking and is asked for another client between every turn, up to the seat count.
    /// So a second connection that arrives while the first is generating is *seated beside it*, and
    /// the scheduler chooses between them turn by turn — which is what `ConcurrentServing` was
    /// built to do and what a loop that blocked in `accept` never let it do.
    ///
    /// The round ends when nothing is seated and no further client is waiting. Each answer is
    /// written to **its own** socket, matched by the `RequestId` the seat was given, and a request
    /// whose step refused is written its own status on its own socket rather than ending the round
    /// for everybody else.
    ///
    /// `Err` is still only the listener, and one more thing that is not a client's: a driver that
    /// cannot give a slot back. Everything a request can do wrong is an [`Answered::Refused`].
    /// **The composition is resident, and that is a difference from `run` worth knowing.**
    ///
    /// It was built per request until 2026-08-26, which is what `ResidentServing` documents and
    /// what a measured pass needs. On a server it meant the tenant's window restarted before every
    /// request: `TenantGovernor` lives on `ServingEntry`, a fresh entry counts to one, and
    /// `REQUESTS_PER_WINDOW` was a number nothing ever reached. The proof was a test that drove
    /// seventeen requests through real sockets and asserted that **all seventeen** were answered.
    ///
    /// One `Assembly`, built in [`Self::bound_with`], therefore answers every request. Four things
    /// move with the governor and none of them is a side effect nobody chose:
    ///
    /// 1. **The rate limit refuses.** The seventeenth request inside the window is a `429`, and the
    ///    window reopens by itself when secure time crosses it.
    /// 2. **The request identifier is a request identifier.** `ServingEntry` mints them from one, so
    ///    a per-request entry answered `"request":1` to everybody; now the number increments and a
    ///    client can correlate an answer with the request it made.
    /// 3. **One authorization state machine per `SecurityContextId`, for the life of the process.**
    ///    `AuthenticationGate` owns the machines, so a resident gate is what makes admissions and
    ///    revocations of one context linearise in one order — which is what `ARCH-SECURITY`
    ///    requires and what a gate rebuilt per request could not give.
    /// 4. **The step-19 row peaks are cleared here rather than accumulating.** They are a per-run
    ///    diagnostic that `serve` never reads, and a resident `Vec` nobody empties is a server that
    ///    grows a row per token until it is killed. Cleared at the start of each request, so what
    ///    is in it is one request's.
    ///
    /// What deliberately does **not** move: `serve_through_entry` still builds one per call, so
    /// `run`, `bench` and `gate-serving` measure a pass that owns its own accounting exactly as
    /// before. The two callers of [`assemble`] now differ in *when* they call it, and that is the
    /// whole of the difference.
    ///
    /// **The cost this removed from each request is small and is measured rather than asserted**:
    /// `what_the_resident_composition_removed_from_each_request` times the call. `serve` still
    /// opens no cell and mints no `MeasuredPathToken`, so nothing here is a measurement of the
    /// engine.
    /// **Prints each model's `tenta prefix_tiers` line once its counts moved**, at most every [`TIER_LINE_EVERY`] (AMD's
    /// NVMe cell of 2026-11-17: the line came only between rounds, so a harness stopping the server mid-round read
    /// counts from before every tier move). Asked at every turn of the serve loop.
    fn report_tier_counts(&self) {
        let Ok(mut lines) = self.tier_lines.try_borrow_mut() else {
            return;
        };
        if lines.0.is_some_and(|at| at.elapsed() < TIER_LINE_EVERY) {
            return;
        }
        lines.1.resize(self.models.len(), None);
        let mut printed = false;
        for (model, last) in self.models.iter().zip(lines.1.iter_mut()) {
            let Some(now) = model.prefix_tier_counts() else {
                continue;
            };
            if *last != Some(now) {
                crate::print_prefix_tiers(&model.label(), &now);
                *last = Some(now);
                printed = true;
            }
        }
        if printed {
            lines.0 = Some(Instant::now());
        }
    }

    pub fn serve_round(&self, budget: Option<usize>) -> io::Result<Vec<Answered>> {
        self.serve_round_over_models(budget)
    }

    /// **Serves one prompt through the resident composition, without a socket.**
    ///
    /// The same entry, the same seat pool, the same scheduler and the same tiers a request off the
    /// wire travels; what is absent is the socket, exactly as it is absent from `tenta run`. It
    /// exists for the agreement harness, which has to serve a corpus **through one resident
    /// composition** — a fresh one per prompt would reuse nothing, which is the thing being
    /// measured.
    ///
    /// The transport collects rather than streams, because nothing here is reading fragments as
    /// they are released.
    /// The refusal comes back **as a refusal** rather than as an error, because a caller serving a
    /// corpus has to be able to tell a rate limit from a defect: the first is a wait and the second
    /// is a stop. A harness that flattened both into one error would either bypass the quota or
    /// give up on it, and neither is what a client does.
    pub fn serve_prompt(&self, content: &str, max_tokens: u64) -> ServingResult<ServingAnswer> {
        // The corpus harness serves one model; a server that holds several is routed by name and
        // never comes here.
        let model = self
            .only()
            .map_err(|error| ServingRefusal::ExecutorRefused {
                subject: "the one model a corpus is served over",
                reason: error.to_string(),
            })?;
        let ports = model
            .resident
            .ports
            .installed(model.tokenize)
            .map_err(|error| ServingRefusal::ExecutorRefused {
                subject: "the installed ports",
                reason: error.to_string(),
            })?;
        let mut assembly =
            model
                .assembly
                .try_borrow_mut()
                .map_err(|_| ServingRefusal::ExecutorRefused {
                    subject: "this host's composition",
                    reason: "was already answering".to_owned(),
                })?;
        if let Ok(mut peaks) = assembly.peaks.try_borrow_mut() {
            peaks.clear();
        }
        let Assembly { runtime, audit, .. } = &mut *assembly;
        let mut serving =
            model
                .serving
                .try_borrow_mut()
                .map_err(|_| ServingRefusal::ExecutorRefused {
                    subject: "this host's seat pool",
                    reason: "was already answering".to_owned(),
                })?;
        let clock = &model.resident.ports.clock;
        let mut request = ServingRequest::generation(
            model.resident.ports.operator.presented(),
            model.name.as_str(),
            vec![PromptTurn::of("user", content)],
        )
        .overriding(ConfigKey::MaxTokens, max_tokens)
        .overriding(
            ConfigKey::ContextWindowTokens,
            u64::try_from(model.context_window).unwrap_or(u64::MAX),
        );
        // a corpus is served as the one-shot commands are: greedily where neither it nor the file names a sampling
        let sampling = RequestedSampling::measured();
        if let Some(milli) = sampling.temperature_of(&model.resident.ports.sampling) {
            request = request.overriding(ConfigKey::TemperatureMilli, milli);
        }
        if let Some(seed) = sampling.seed {
            request = request.with_seed(seed);
        }
        serving.seat(
            &request,
            &ports,
            runtime,
            clock,
            audit,
            Box::new(CollectingTransport::new()),
        )?;
        loop {
            match serving.advance(runtime, clock, audit)? {
                // a seat waiting after a step its backend refused with no effect is asked again at its time
                Turn::Idle if let Some(at) = serving.next_busy_retry() => {
                    std::thread::sleep(at.saturating_duration_since(std::time::Instant::now()));
                }
                Turn::Idle | Turn::Finished { .. } => break,
                _ => {}
            }
        }
        // **A run that failed says why.** Its refusal is the driver's to hand over — `advance`
        // answers a failed seat with `Turn::Failed` and puts the refusal in `take_failures`, so a
        // caller that reads only the answers reports "the composition produced no answer" over a
        // revoked context or an unreachable clock, and leaves the failure behind for the next round
        // to trip over. A critic found exactly that here.
        //
        // **The loop above breaks on `Idle` alone for a failed run**, which costs one turn that
        // finds nothing and is what makes this drain the whole of the repair: a `Turn::Failed` arm
        // beside it changed no answer, and a mutation removing it survived every suite.
        if let Some((_, refusal)) = serving.take_failures().into_iter().next() {
            return Err(refusal);
        }
        serving
            .take_answers()
            .into_iter()
            .next()
            .ok_or(ServingRefusal::PortNotInstalled {
                port: "an answer the composition produced",
            })
    }

    /// **One round over every model this server holds** (S7).
    ///
    /// `budget` bounds how many more connections it may accept; how many it may **hold** is each
    /// model's own business — see [`ServingHost::holding_room`]. Two things happen in it and they
    /// are separate:
    ///
    /// 1. **Routing.** A connection is read and parsed by `HttpServer::accept_and_read` before
    ///    anything is seated, so the request's `model` field is known. The name selects the model
    ///    whose composition answers it; a name this server does not serve is refused on its own
    ///    socket with the `400` the catalogue produces, listing every name this process was
    ///    started with, and the round keeps its other clients. A request for a model whose seats
    ///    are all taken **waits** — it is held, not refused and not counted against another
    ///    model's seats — and is seated as soon as that model frees one.
    /// 2. **Scheduling.** A turn is granted to one model at a time, in the rotation
    ///    [`Self::turn`] carries: the cursor moves by one after every turn that was granted, and a
    ///    model with nothing seated is skipped without taking its place in the rotation. So a
    ///    model is never given two turns while another has a request waiting, and a long
    ///    generation on one model delays only that model's own seats. Which of **its own** seats
    ///    steps is still `OnlineScheduler::grant`'s answer, inside that model's
    ///    `ConcurrentServing`.
    ///
    /// **Acceptance is bounded per model and never by the sum** (the S6/S7 review's first
    /// finding). The round used to stop reading the listener once `open + waiting` over *every*
    /// model reached `ServingHost::seats()`, which is the sum — so two models of one seat each,
    /// given the clients `a, a, b`, never read `b`'s connection at all: `a`'s queue alone had
    /// spent the whole server's allowance and `b`'s free seat could not be reached. The step log
    /// was `aaaaaaabaaaaaaa`. The bound is now [`ServingHost::holding_room`] **per model**: the
    /// round keeps reading while any one model is under its own, so a queue on one model can no
    /// longer stop a connection to another being read and seated.
    fn serve_round_over_models(&self, budget: Option<usize>) -> io::Result<Vec<Answered>> {
        // Each model's ports, assembly and driver, borrowed for the length of the round exactly as
        // one model's were before there could be two.
        let ports: Vec<InstalledPorts<'_>> = self
            .models
            .iter()
            .map(|model| model.resident.ports.installed(model.tokenize))
            .collect::<io::Result<_>>()?;
        // **Each model's seat count, read before its driver is borrowed.** `ModelHost::seats`
        // borrows the driver itself, and the seating loop below holds it mutably for the round.
        let room: Vec<usize> = self
            .models
            .iter()
            .map(|model| usize::try_from(model.seats()).unwrap_or(1).max(1))
            .collect();
        let mut assemblies = Vec::with_capacity(self.models.len());
        let mut drivers = Vec::with_capacity(self.models.len());
        for model in &self.models {
            let assembly = model.assembly.try_borrow_mut().map_err(|_| {
                io::Error::other(
                    "this host's composition was already answering a request, which a single-threaded \
                     accept loop cannot be",
                )
            })?;
            // One round's peaks, not every round's. See point 4 above.
            if let Ok(mut peaks) = assembly.peaks.try_borrow_mut() {
                peaks.clear();
            }
            // this loop's queue asks again once the table came
            assembly.runtime.put_prompts_off_for_the_side_table();
            assemblies.push(assembly);
            drivers.push(model.serving.try_borrow_mut().map_err(|_| {
                io::Error::other("this host's seat pool was already answering, which cannot be")
            })?);
        }
        let clock = &self.models[0].resident.ports.clock;

        // What each model is holding: the seats it has open, and the clients waiting for one.
        let mut open: Vec<Vec<(RequestId, Seated)>> =
            (0..self.models.len()).map(|_| Vec::new()).collect();
        let mut waiting: Vec<std::collections::VecDeque<Waiting>> = (0..self.models.len())
            .map(|_| std::collections::VecDeque::new())
            .collect();
        let mut answered: Vec<Answered> = Vec::new();
        // Whether this round has already waited for a client. The first accept blocks — a round
        // with nothing seated has nothing to step and waiting costs it nothing — and every accept
        // after it does not, because from then on the turn spent waiting is a turn owed to the
        // clients already seated.
        let mut waited = false;
        // When this round's first request arrived (the start of its hold for the rest of a burst, [`ARRIVAL_HOLD`]).
        let mut first_at: Option<Instant> = None;
        // How many more connections this round may accept, where the caller set a bound. `None` is
        // a server running until it is killed; `Some(0)` ends the round as soon as its seats drain.
        let mut budget = budget;
        // **What one model is holding: its open seats and its own queue.** Nothing another model
        // holds is in it, which is the whole of the first review finding.
        let held = |index: usize,
                    open: &[Vec<(RequestId, Seated)>],
                    waiting: &[std::collections::VecDeque<Waiting>]| {
            open[index].len() + waiting[index].len()
        };
        // **How many seats each model held when its first waiting request could not be promised
        // its blocks** (TF-P02-026): it is asked again only once one of them has finished, so a
        // request waiting for blocks costs no admission work a pass.
        let mut blocked_at: Vec<Option<usize>> = vec![None; self.models.len()];
        // **When each blocked head was last asked** (AMD's card check of 2026-11-17): room comes back by more roads than a
        // request finishing (a cached prefix's export landing, another model giving room, the host store), so a blocked head
        // is asked again at least every [`BLOCKED_ASKED_AGAIN`] too
        let mut blocked_asked: Vec<Instant> = vec![Instant::now(); self.models.len()];
        // **The device's gives each blocked head saw when it was blocked** (AMD's two-model cell of 2026-11-20: what freed a
        // waiting request was room another model gave, read only at the once-a-second retry): a head is asked again as
        // soon as a give has landed since, a seat was let go and its draft records went back, or its own pool shows more
        // free blocks (`ExecutorFlowRuntime::room_gives`)
        let mut blocked_gives: Vec<u64> = vec![0; self.models.len()];
        // **Each wait for room, said once** (AMD's card check of 2026-11-17: a stuck wait showed nowhere): by model and
        // ticket, the reason last printed and when ([`note_room_wait`])
        let mut room_waits = RoomWaits::new();
        // **what each waiting ticket's `seat_short` line last said** (the open item of the review of 7cc754ece: at a full
        // id range or slot pool the line was printed at every ask, every 10 to 500 ms up to the stall bound): a line is
        // printed once a ticket and state, and again only where what it says changed
        let mut seat_short_said: std::collections::BTreeMap<(usize, u64), String> =
            std::collections::BTreeMap::new();
        // the wait a seating short of the budget's records last took before it was asked again, by model and ticket
        let mut seat_room_waits: std::collections::BTreeMap<(usize, u64), Duration> =
            std::collections::BTreeMap::new();
        // **Per model, what each request put off waits for** ([`PutOff`]), by ticket.
        let mut put_off_for: Vec<std::collections::HashMap<u64, PutOff>> =
            vec![std::collections::HashMap::new(); self.models.len()];
        // **The queued requests whose prompt this model's prefix cache has noted** (TF-P02-133),
        // by ticket, so each is encoded and noted once while it waits.
        let mut noted: Vec<std::collections::HashSet<u64>> =
            vec![std::collections::HashSet::new(); self.models.len()];
        // **What each model's pool has really done in its busy period** (TF-P02-102): the wait for
        // blocks ends on the pool's measured drain, not on a fixed time.
        let mut watches: Vec<tenta_serving::drain::DrainWatch> =
            vec![tenta_serving::drain::DrainWatch::new(); self.models.len()];
        let mut seating = SeatingSlice::default();
        // Each model's own bound, from its own seat count.
        let holding: Vec<usize> = room
            .iter()
            .map(|seats| Self::holding_room(*seats))
            .collect();

        let standstill = Standstill::watching(
            self.models
                .iter()
                .map(|model| Watched {
                    model: model.label(),
                    ends_a_stuck_call: model.resident.ends_a_stuck_call,
                })
                .collect(),
        );
        loop {
            standstill.turn(open.iter().map(Vec::len).sum(), &[]);
            self.report_tier_counts();
            let accept = tenta_serving::hot_trace::Span::start();
            // **Read while any one model can still take a client**, rather than while a sum has
            // room. The connection's model is not known until it has been read, so a round that
            // stopped at the sum stopped reading for the models with free seats too.
            while (0..self.models.len())
                .any(|index| self.reads_for(index) && held(index, &open, &waiting) < holding[index])
                && budget.is_none_or(|left| left > 0)
            {
                let block = !waited;
                // The hold: only a round with nothing running (no seat open anywhere), counted from its first request.
                let hold_until = first_at
                    .filter(|_| waited && open.iter().all(Vec::is_empty))
                    .map(|at| at + ARRIVAL_HOLD);
                // the idle wait's wake while a move is in flight: only the moves are advanced ([`Self::next_connection`]),
                // a model whose wake is refused fenced from the wake alone ([`idle_wake`])
                let moves = || -> io::Result<bool> {
                    let wakes: Vec<IdleWake<'_>> = assemblies
                        .iter()
                        .enumerate()
                        .map(|(index, assembly)| {
                            let wake: Box<dyn Fn() -> tenta_serving::ServingResult<bool> + '_> =
                                Box::new(move || assembly.runtime.advance_moves_while_idle());
                            (self.models[index].lost.get(), wake)
                        })
                        .collect();
                    Ok(idle_wake(&wakes, &mut |index, refusal| {
                        self.note_lost(index, refusal);
                        assemblies[index].runtime.stop_idle_wake();
                        println!(
                            "tenta serve idle_wake refused model={} reason=\"{refusal}\" (its next turn meets it)",
                            self.models[index].label()
                        );
                    }))
                };
                // the idle wait's other wake: the next idle timer of any model not lost ([`Self::next_connection`])
                let timer = || -> Option<Instant> {
                    assemblies
                        .iter()
                        .enumerate()
                        .filter(|(index, _)| !self.models[*index].lost.get())
                        .filter_map(|(_, assembly)| assembly.runtime.next_idle_deadline())
                        .min()
                };
                let accepted =
                    match self.next_connection(block, hold_until, clock, &moves, &timer)? {
                        Ok(Some(Arrived::Request(accepted))) => {
                            waited = true;
                            first_at.get_or_insert_with(Instant::now);
                            budget = budget.map(|left| left.saturating_sub(1));
                            *accepted
                        }
                        // **A statistics ask is answered here, between two turns, and costs the round
                        // nothing it counts**: it takes no seat, no budget and no entry call.
                        Ok(Some(Arrived::Stats(ask))) => {
                            waited = true;
                            let report = self.stats_report(&drivers, &assemblies, &waiting, &open);
                            Self::answer_stats(
                                ask,
                                &report,
                                &drivers[0],
                                &ports[0],
                                clock,
                                &mut assemblies[0].audit,
                            );
                            continue;
                        }
                        // **A models ask is answered the same way**: it takes no seat, no budget and
                        // no entry call.
                        Ok(Some(Arrived::Models(ask))) => {
                            waited = true;
                            self.answer_models(ask, &drivers, &mut assemblies, &ports, clock);
                            continue;
                        }
                        // **A text server does not serve speech**: a transcription form is read only by a
                        // server started with speech uploads, which `whisper_road` alone does; here the
                        // route does not exist.
                        Ok(Some(Arrived::Speech(ask))) => {
                            waited = true;
                            drop(HttpServer::serve_speech(
                                ask,
                                Err(ServingRefusal::NoSuchRoute {
                                    method: "POST".to_owned(),
                                    target: tenta_serving::TRANSCRIPTIONS_ROUTE.1.to_owned(),
                                }),
                                &mut [],
                            ));
                            continue;
                        }
                        // Nothing is waiting. The round goes back to the seats it has.
                        Ok(None) => break,
                        Err(ServingRefusal::Transport { at: "accept", kind }) => {
                            return Err(io::Error::new(
                                kind,
                                "the listener could not accept a connection",
                            ));
                        }
                        // **The connection was read and refused before it was seated.** Every refusal
                        // that used to happen inside the entry's call still happens before the seat,
                        // with the same status on the same socket: `accept_and_read` writes it and
                        // hands the refusal back. The round keeps its other clients.
                        Err(refusal) => {
                            waited = true;
                            budget = budget.map(|left| left.saturating_sub(1));
                            answered.push(Answered::Refused(refusal));
                            continue;
                        }
                    };
                let Accepted {
                    request,
                    transport,
                    stream,
                    dialect,
                    model,
                    created,
                    started,
                    streaming,
                    include_usage,
                    connection,
                    ..
                } = accepted;
                let mut seated = Seated {
                    stream,
                    dialect,
                    model,
                    created,
                    started,
                    credential: request.credential().clone(),
                    connection,
                    streaming,
                    include_usage,
                    hold: self
                        .doorway
                        .get()
                        .map(tenta_serving::keepalive::Doorway::hold),
                };
                // **The routing decision, and the only one in this file.** The name is the
                // request's own `model` field, read by the core's parser; nothing here invents one
                // and nothing falls back to a first model.
                let candidates = self.hosts_named(request.model());
                if candidates.is_empty() {
                    let refusal = ServingRefusal::RequestFieldUnknownVariant {
                        field: "model",
                        named: request.model().to_owned(),
                        known: self.served_names(),
                    };
                    // Before any model's entry has seen the request: closed (K1).
                    seated.answer_begins();
                    let _written = write_said_refusal(
                        &mut seated.stream,
                        &refusal,
                        seated.dialect,
                        false,
                        false,
                    );
                    answered.push(Answered::Refused(refusal));
                    continue;
                }
                // **Every replica of the name is lost** (TF-P02-121): the request is told
                // `503 device_lost` at once, as each replica would have told it.
                let candidates = if candidates.len() > 1 {
                    let live = self.live_hosts_named(request.model());
                    if live.is_empty() {
                        let refusal = ServingRefusal::DeviceLost {
                            subject: "the model's replicas",
                            reason: "every replica's card is lost".to_owned(),
                        };
                        seated.answer_begins();
                        let _written = write_said_refusal(
                            &mut seated.stream,
                            &refusal,
                            seated.dialect,
                            false,
                            false,
                        );
                        answered.push(Answered::Refused(refusal));
                        continue;
                    }
                    live
                } else {
                    candidates
                };
                let first = candidates[0];
                // **A name served by replicas** (TF-P02-109): the replica is chosen here, by the
                // group's router, from what each replica holds right now, among the replicas
                // whose card is not lost (TF-P02-121). A name served by one composition is its
                // own index, as before.
                let (index, routing) =
                    if candidates.len() == 1 && self.models[first].replica.is_none() {
                        (first, None)
                    } else {
                        self.route_to_replica(
                            &candidates,
                            &request,
                            &ports,
                            &mut assemblies,
                            &drivers,
                            clock,
                            &RoundHeld {
                                open: &open,
                                waiting: &waiting,
                                room: &room,
                                holding: &holding,
                                blocked: &blocked_at,
                            },
                        )
                    };
                self.tickets.set(self.tickets.get().saturating_add(1));
                // **A request that will wait is noted as it is read** (TF-P02-133): its model's
                // room is taken or it is blocked on blocks, so a request already prefilling its
                // beginning publishes it for this one. One seated in this pass is counted by its
                // own open; one left waiting after the pass is noted then.
                let will_wait = open[index].len() + waiting[index].len() >= room[index]
                    || blocked_at[index].is_some();
                waiting[index].push_back(Waiting {
                    ticket: self.tickets.get(),
                    since: Instant::now(),
                    probed: Instant::now(),
                    request,
                    transport,
                    seated,
                    routing,
                });
                if will_wait
                    && assemblies[index].runtime.notes_prompt_arrivals()
                    && let Some(client) = waiting[index].back_mut()
                {
                    Self::note_waiting(
                        index,
                        client,
                        &mut noted[index],
                        &ports,
                        &mut assemblies,
                        &drivers,
                        clock,
                    );
                }
                // **A model that has just filled its own room ends this pass of reading.** It was
                // read because some *other* model had room, and going on would let one model's
                // backlog grow without a bound while nothing is stepped. The next pass reads
                // again, after a turn, so the other model's client waits a turn and never a
                // generation.
                if held(index, &open, &waiting) >= holding[index] {
                    break;
                }
            }

            accept.stop(tenta_serving::hot_trace::Point::ServeAccept);
            let seat_span = tenta_serving::hot_trace::Span::start();
            // **A queued request may go to another replica of its name** (TF-P02-109): one that
            // waits behind a replica with every seat taken, or for blocks it cannot be promised,
            // while another replica of the group could seat it now. Only queued requests move; a
            // seated one never does.
            // **A lost replica's queued requests go to a live replica of its name** (TF-P02-121),
            // or are told `device_lost` when none is left; nothing was written for them.
            self.drain_lost_replicas(
                &mut assemblies,
                &mut waiting,
                &open,
                &room,
                &holding,
                &mut blocked_at,
                &mut answered,
            );
            self.rebalance_queued(
                &mut assemblies,
                &mut waiting,
                &open,
                &room,
                &holding,
                &mut blocked_at,
            );
            // Set when a lost replica handed a request back at its seat, to be routed again.
            let mut handed_back = false;
            // Set when a request refused for room went back to wait for another model of its card to give room back.
            let mut room_asked = false;
            // **Seating, per model and against that model's own seat count.** A model whose seats
            // are full leaves its clients waiting; it does not take a seat from another model and
            // it does not stop another model being seated.
            let decoding = drivers
                .iter()
                .map(|driver| (driver.a_decoder_waits(), driver.rounds_stepped()));
            seating.begin_pass(decoding.clone());
            let a_decoder_waits = decoding.clone().any(|(waits, _)| waits);
            let pass_began = Instant::now();
            for index in 0..self.models.len() {
                // **A queued client that has gone is not seated** (TF-P02-026): a request waiting
                // for a seat or for the pool's blocks has written nothing a failed write could
                // report, so its connection is asked, at most once a second; one whose peer
                // closed leaves the queue with nothing promised and nothing to give back, and the
                // log says so as a seated one's cancellation does.
                waiting[index].retain_mut(|client| {
                    if client.probed.elapsed() < QUEUED_PROBE_EVERY {
                        return true;
                    }
                    client.probed = Instant::now();
                    if !tenta_serving::transport::peer_closed(&client.seated.stream) {
                        return true;
                    }
                    println!(
                        "tenta serve ticket={} cancelled=client_disconnected while=queued \
                         waited_ms={}",
                        client.ticket,
                        client.since.elapsed().as_millis()
                    );
                    answered.push(Answered::Refused(ServingRefusal::ClientDeparted {
                        during: "while the request was queued",
                    }));
                    false
                });
                if open[index].is_empty() {
                    watches[index].idle();
                } else if !waiting[index].is_empty() {
                    // the seated prompts' progress, which is the pool's while nobody decodes
                    watches[index]
                        .prompts_written(Instant::now(), drivers[index].prompt_positions_written());
                }
                if blocked_at[index].is_some_and(|held| open[index].len() >= held)
                    && blocked_asked[index].elapsed() < BLOCKED_ASKED_AGAIN
                    // (a ring gives blocks at every round: the head is asked at most every 10 ms)
                    && (blocked_asked[index].elapsed() < SEAT_ROOM_RETRY_LEAST
                        || blocked_gives[index] == assemblies[index].runtime.room_gives())
                    && waiting[index].front().is_some_and(|head| {
                        // Under the stall limit nothing is measured: no allocation a pass.
                        head.since.elapsed() < tenta_serving::drain::limits().stall
                            || matches!(
                                watches[index].verdict(
                                    Instant::now(),
                                    head.since.elapsed(),
                                    &drivers[index].seat_progress()
                                ),
                                tenta_serving::drain::DrainVerdict::Wait
                            )
                    })
                {
                    continue;
                }
                blocked_at[index] = None;
                // **Requests put off for a leader** (TF-P02-120), back at the head of the queue in
                // their order once this pass has seated what it can behind them.
                let mut put_off: Vec<Waiting> = Vec::new();
                // A put-off request keeps its seat in the count (critic M2): the requests behind it
                // do not take the seats it will be seated in once its leader published.
                // **Nobody is seated inside a round**, between two of its rows: the words that seat a request wait for the
                // round in flight behind it, and the rows not taken yet stood ready all that while. A turn waits on the
                // device for most of a round, so a request that came meanwhile was seated right behind the round's first
                // row: one client had its text, the others theirs a round later, two at once (36 rounds of 1,064 in the
                // chats of 40 people on Qwen3.8 27B, one R9700, 2026-12-25).
                let between_rounds = open[index].is_empty() || drivers[index].at_round_boundary();
                while between_rounds
                    && open[index].len() + put_off.len() < room[index]
                    && !seating.is_over(
                        pass_began.elapsed(),
                        a_decoder_waits,
                        drivers[index].prompts_fill_a_call(),
                    )
                {
                    let epoch = assemblies[index].runtime.prefix_leader_epoch();
                    // (a leader that stops writing for its patience is dropped, which moves the epoch: the head is
                    // asked again then, however long it has waited)
                    if let Some(head) = waiting[index].front()
                        && put_off_for[index].get(&head.ticket).is_some_and(|wait| {
                            let coming = assemblies[index].runtime.side_table_coming();
                            wait.stands(epoch, open[index].is_empty(), coming)
                        })
                        && let Some(client) = waiting[index].pop_front()
                    {
                        put_off.push(client);
                        continue;
                    }
                    let Some(Waiting {
                        ticket,
                        since,
                        probed,
                        request,
                        transport,
                        mut seated,
                        routing,
                    }) = waiting[index].pop_front()
                    else {
                        break;
                    };
                    // **Who waits beside this one is told at every seating**: one before it may have been put off, handed
                    // back, or published what one behind it attaches. A prompt nobody noted yet is noted first, so that no
                    // prefix it would attach goes for this one.
                    if assemblies[index].runtime.notes_prompt_arrivals() {
                        for client in waiting[index].iter_mut().chain(&mut put_off) {
                            Self::note_waiting(
                                index,
                                client,
                                &mut noted[index],
                                &ports,
                                &mut assemblies,
                                &drivers,
                                clock,
                            );
                        }
                    }
                    tell_requests_behind(
                        waiting[index].iter().chain(&put_off),
                        &put_off_for[index],
                        open[index].is_empty(),
                        &assemblies[index].runtime,
                    );
                    let Assembly {
                        runtime,
                        audit,
                        encoder_model,
                        results,
                        ..
                    } = &mut *assemblies[index];
                    // **An encoder request is served whole, between two turns** (TF-P02-079): it
                    // opens no generation, so it takes no seat past its own forward passes, and it
                    // borrows one no flow holds. The classes are named: a tensor graph is not an
                    // encoder request and takes no encoder seat (TF-P02-080 S4c2c).
                    match request.service() {
                        tenta_serving::ServiceClass::Generation => {}
                        tenta_serving::ServiceClass::Embedding
                        | tenta_serving::ServiceClass::Reranking => {
                            // **Every encoder request waiting is served in shared forward
                            // passes** (TF-P02-105): an encoder request holds no seat past its
                            // own pass, so the requests the round already read for this model
                            // are staged one after another (authenticated, tokenized, looked up
                            // in the cache) and run together, each answered as it would be alone
                            // (the encode word answers an input bit for bit the same alone and
                            // inside any batch). A group is cut where its rows fill one pass of
                            // the model (its window; a device cuts a larger call into more
                            // passes anyway) and its answers are written before the next group
                            // is staged, so a request waits for its own pass and not for the
                            // whole queue.
                            // the rest of each request's queue entry, to put it back where the device has no room for
                            // its pass yet (an encode the one budget cannot back now waits as a request for blocks does)
                            let mut keep = vec![(ticket, since, probed, transport, routing)];
                            let mut group = vec![(request, seated)];
                            while waiting[index].front().is_some_and(|next| {
                                matches!(
                                    next.request.service(),
                                    tenta_serving::ServiceClass::Embedding
                                        | tenta_serving::ServiceClass::Reranking
                                )
                            }) {
                                let Some(next) = waiting[index].pop_front() else {
                                    break;
                                };
                                put_off_for[index].remove(&next.ticket);
                                keep.push((
                                    next.ticket,
                                    next.since,
                                    next.probed,
                                    next.transport,
                                    next.routing,
                                ));
                                group.push((next.request, next.seated));
                            }
                            let free = drivers[index]
                                .ensure_encoder_seats(runtime, group.len())
                                .and_then(|()| drivers[index].free_encoder_seats());
                            if let Ok(slots) = &free {
                                encoder_model.on_seats(slots);
                            }
                            let mut staged = Vec::new();
                            let mut owners: Vec<(usize, Seated)> = Vec::new();
                            let mut back: Vec<EncoderBack> = Vec::new();
                            let mut rows = 0_usize;
                            let (requests, seats): (Vec<ServingRequest>, Vec<Seated>) =
                                group.into_iter().unzip();
                            // **A group never holds more requests than the tenant may hold at once**
                            // (the seats the model declared): the request that would be the next past
                            // them waits for the staged ones to be answered, which gives their holds
                            // back, and is then staged. It was staged at once and answered `429`
                            // ("tenant 1 already holds its 25 concurrent requests") where a text
                            // request, which waits for a seat, is served.
                            let capacity = free.as_ref().map_or(usize::MAX, Vec::len);
                            for (at, (request, seated)) in requests.iter().zip(seats).enumerate() {
                                if !staged.is_empty() && staged.len() >= capacity {
                                    self.answer_encoders(
                                        std::mem::take(&mut staged),
                                        std::mem::take(&mut owners),
                                        &mut drivers[index],
                                        &ports[index],
                                        encoder_model,
                                        results,
                                        clock,
                                        audit,
                                        budget,
                                        (&mut answered, &mut back, &keep),
                                    );
                                    rows = 0;
                                }
                                let outcome = match &free {
                                    Ok(_) => drivers[index].stage_encoder(
                                        request,
                                        &ports[index],
                                        &*encoder_model,
                                        results,
                                        clock,
                                        audit,
                                    ),
                                    Err(refusal) => Err(refusal.clone()),
                                };
                                match outcome {
                                    Ok(one) => {
                                        let tokens = one.missed_tokens();
                                        if !staged.is_empty() && rows + tokens > one.pass_rows() {
                                            self.answer_encoders(
                                                std::mem::take(&mut staged),
                                                std::mem::take(&mut owners),
                                                &mut drivers[index],
                                                &ports[index],
                                                encoder_model,
                                                results,
                                                clock,
                                                audit,
                                                budget,
                                                (&mut answered, &mut back, &keep),
                                            );
                                            rows = 0;
                                        }
                                        rows += tokens;
                                        staged.push(one);
                                        owners.push((at, seated));
                                    }
                                    Err(refusal) => {
                                        let mut seated = seated;
                                        let tenant = seated.kept_under(
                                            self.keep_alive.as_ref(),
                                            budget.is_none_or(|left| left > 0),
                                            refusal.http_status(),
                                            &drivers[index],
                                            &ports[index],
                                            clock,
                                            &mut *audit,
                                        );
                                        let (done, written) = answer_encoded(
                                            &mut seated,
                                            Err(refusal),
                                            tenant.is_some(),
                                        );
                                        answered.push(done);
                                        self.settle(seated, tenant, written);
                                    }
                                }
                            }
                            self.answer_encoders(
                                staged,
                                owners,
                                &mut drivers[index],
                                &ports[index],
                                encoder_model,
                                results,
                                clock,
                                audit,
                                budget,
                                (&mut answered, &mut back, &keep),
                            );
                            // a request whose pass the device had no room for goes back to the head of the queue, after
                            // this pass (as a request put off for a leader), and the models of the card that hold idle
                            // room give it back at their next boundary
                            let mut keep: Vec<Option<_>> = keep.into_iter().map(Some).collect();
                            for (at, seated, short) in back {
                                let (
                                    Some(request),
                                    Some(Some((ticket, since, probed, transport, routing))),
                                ) = (requests.get(at), keep.get_mut(at).map(Option::take))
                                else {
                                    continue;
                                };
                                // the models of the card holding idle room are told this one is short, as for a text
                                // request refused for room, and it is asked again at the next pass
                                match short {
                                    Some(EncoderShort::Bytes(bytes)) => {
                                        runtime.want_device_bytes(bytes)
                                    }
                                    Some(EncoderShort::Blocks(blocks)) => {
                                        runtime.want_device_room(Some(blocks));
                                    }
                                    None => runtime.want_device_room(None),
                                }
                                note_room_wait(
                                    &mut room_waits,
                                    (&self.models[index].name, ticket),
                                    "encoder-room-short",
                                    since,
                                    "",
                                );
                                put_off.push(Waiting {
                                    ticket,
                                    since,
                                    probed,
                                    request: request.clone(),
                                    transport,
                                    seated,
                                    routing,
                                });
                                room_asked = true;
                            }
                            continue;
                        }
                        // This composition installs no graph port; the binary route is S4d's. The
                        // second arm is the compiler's requirement for a `#[non_exhaustive]` enum.
                        tenta_serving::ServiceClass::TensorGraph | _ => {
                            let refusal = ServingRefusal::PortNotInstalled {
                                port: "tensor graph",
                            };
                            seated.answer_begins();
                            let _written = write_said_refusal(
                                &mut seated.stream,
                                &refusal,
                                seated.dialect,
                                false,
                                false,
                            );
                            answered.push(Answered::Refused(refusal));
                            continue;
                        }
                    }
                    let outcome = drivers[index].seat_or_hand_back(
                        &request,
                        &ports[index],
                        runtime,
                        clock,
                        audit,
                        transport,
                    );
                    // A waiver no open took (the request was refused before the hold) goes too.
                    runtime.withdraw_leader_hold_waiver();
                    if !put_off_for[index].is_empty() {
                        put_off_for[index].remove(&ticket);
                    }
                    match outcome {
                        // **Every waiting request is seated in one pass** (TF-P02-026, dynamic pool
                        // phase 2). Seating writes none of the prompt any more: it admits the
                        // request and promises its blocks, and the driver's shared prefill slice
                        // writes the prompts between decode rounds, shortest first, choosing among
                        // every seated prompt. TF-P02-095 S11 seated one request a pass because
                        // seating then ran the whole prefill (eight 2k prompts all answered their
                        // first token at 13.9 s), and later one slice of it, which put one slice
                        // per seating into a decode round's gap.
                        Ok(identifier) => {
                            note_room_wait_over(
                                &mut room_waits,
                                (&self.models[index].name, ticket),
                                since,
                                "seated",
                            );
                            watches[index].seated(Instant::now());
                            open[index].push((identifier, seated));
                        }
                        // **Waiting for blocks, not refused** (TF-P02-026, dynamic pool phase
                        // 1): the pool cannot promise this request its blocks while the requests
                        // in flight hold theirs, and they will give them back, so it waits at the
                        // head of its model's queue — its connection still open — and is seated
                        // again after a turn. Bounded twice: the queue by the model's holding
                        // room, and each wait by the pool's measured drain (`tenta_serving::drain`), past which it is answered
                        // the `429` it always was. With nothing in flight nothing frees a block,
                        // so it is answered at once.
                        // **Waiting for a prefetch from the disk tier** (ADR-0054): the runtime
                        // answers this only while other requests are in flight (with none, the
                        // open waits for the read itself), so the others keep decoding and this
                        // request is seated again on the next pass, not after one finishes.
                        // **A replica whose card is lost refused the seat** (TF-P02-121): the request
                        // was never seated and nothing was written for it, so it goes back to this
                        // replica's queue, which the next pass hands to a live replica (or answers
                        // `device_lost` when none is left). Its admission here took a request number
                        // and wrote an audit record, and seating it elsewhere takes and writes
                        // another, as a request that waited for a prefetch does; its hold was given
                        // back with the refusal, so nothing is charged twice.
                        Err(tenta_serving::SeatRefused { refusal, transport })
                            if refusal.machine_code() == Some("device_lost")
                                && self.models[index].replica.is_some()
                                && !seated.started.load(std::sync::atomic::Ordering::SeqCst) =>
                        {
                            self.note_lost(index, &refusal);
                            waiting[index].push_front(Waiting {
                                ticket,
                                since,
                                probed,
                                request,
                                transport,
                                seated,
                                routing,
                            });
                            handed_back = true;
                            break;
                        }
                        Err(tenta_serving::SeatRefused {
                            refusal: ServingRefusal::PrefixPrefetching { .. },
                            transport,
                            // a request waiting for a prefetch or an import is never answered before the deadline, whatever else
                            // runs (AMD's stall cell of 2026-11-17: an import with no room yet, asked again with nothing open,
                            // was answered 429)
                        }) if since.elapsed() < WAITING_FOR_PREFETCH => {
                            note_room_wait(
                                &mut room_waits,
                                (&self.models[index].name, ticket),
                                "prefetching",
                                since,
                                "",
                            );
                            waiting[index].push_front(Waiting {
                                ticket,
                                since,
                                probed,
                                request,
                                transport,
                                seated,
                                routing,
                            });
                            break;
                        }
                        // **Waiting for a leader's publication** (TF-P02-120): a request in
                        // flight is writing the beginning this prompt shares, so this one waits
                        // for it to be published and attaches it instead of writing it beside the
                        // leader. Unlike a wait for blocks it holds nobody behind it: the pass
                        // goes on seating, and the put-off requests go back to the head of the
                        // queue in their order. A request with nobody in flight to wait on is seated
                        // again at once without the wait; one whose leader stops writing is let go by
                        // the leader's own patience (`PREFIX_LEADER_PATIENCE`, from its last progress).
                        Err(tenta_serving::SeatRefused {
                            refusal: ServingRefusal::PrefixLeaderPrefilling { .. },
                            transport,
                        }) => {
                            let client = Waiting {
                                ticket,
                                since,
                                probed,
                                request,
                                transport,
                                seated,
                                routing,
                            };
                            if open[index].is_empty() {
                                runtime.waive_next_leader_hold();
                                waiting[index].push_front(client);
                            } else {
                                // the hold printed nothing: a log could not tell it from any other wait
                                note_room_wait(
                                    &mut room_waits,
                                    (&self.models[index].name, ticket),
                                    "prefix-leader",
                                    since,
                                    "",
                                );
                                let epoch = runtime.prefix_leader_epoch();
                                put_off_for[index].insert(ticket, PutOff::Leader(epoch));
                                put_off.push(client);
                            }
                        }
                        // **Waiting for its model's side table, on its way from the disk**: a long prompt's rows come
                        // sooner with the whole table than one by one, so it waits here, seated nowhere and in nobody's
                        // way, and is offered a seat once the table came
                        Err(tenta_serving::SeatRefused {
                            refusal: ServingRefusal::SideTableComing { .. },
                            transport,
                        }) => {
                            note_room_wait(
                                &mut room_waits,
                                (&self.models[index].name, ticket),
                                "side-table",
                                since,
                                "",
                            );
                            put_off_for[index].insert(ticket, PutOff::SideTable);
                            put_off.push(Waiting {
                                ticket,
                                since,
                                probed,
                                request,
                                transport,
                                seated,
                                routing,
                            });
                        }
                        // **A seating refused for records of the one byte budget takes the room road** (AMD's two-model
                        // cell of 2026-11-19: `room_wait model=small .. reason=pool-drain .. pool=state-pages` and
                        // `room_wait_over .. waited_ms=8076`: the second 0.8B request waited for its own model's first to
                        // end while the 27B held the rest of `P` idle): a state page or a drafter ring is bytes of `P`, so
                        // the other models of the device are told, this model's own cache and idle seats are offered, and
                        // the request is asked again at the next pass, whatever its own model has open; where nobody has
                        // anything to give it waits for its own model below, as before
                        Err(tenta_serving::SeatRefused {
                            refusal: ServingRefusal::SeatPoolExhausted { pool },
                            transport,
                        }) if (since.elapsed() < tenta_serving::drain::limits().stall || {
                            // past the stall bound the room is not asked for: a reading kept at the refusal is dropped,
                            // never left for another request's refusal of the same pool
                            runtime.forget_seat_short();
                            false
                        }) && {
                            // **said, since an acquire's exhausted answer printed nothing** (the 3090's cell of
                            // 2026-11-20: what preceded each state-page wait had to be inferred): the pool the
                            // acquire named, the bytes of its record (else what the supply says a seat costs) and
                            // what the room road answered
                            let gave = runtime.give_room_for_a_seat(pool, ticket);
                            let state = seat_short_state(
                                pool.name(),
                                runtime.seat_short_bytes(),
                                gave,
                                // what answered: `gave=true by=another-model-offers` is a wait on a give that has
                                // not been made, and prints no room_give line
                                runtime.seat_short_answered_by(),
                            );
                            if seat_short_said.get(&(index, ticket)) != Some(&state) {
                                println!(
                                    "tenta serve seat_short model={} ticket={ticket} {state}",
                                    self.models[index].name,
                                );
                                seat_short_said.insert((index, ticket), state);
                            }
                            gave
                        } =>
                        {
                            // **asked again after a doubling wait, 10 to 500 ms** (the review of 6c96e1b6e: asked at
                            // every pass, up to a thousand acquire words a second for the stall bound where the other
                            // model offers a context it does not give), as a step refused for room is; a request of this
                            // model finishing asks it again at once
                            let wait = seat_room_waits
                                .get(&(index, ticket))
                                .map_or(SEAT_ROOM_RETRY_LEAST, |wait: &Duration| {
                                    (*wait * 2).min(SEAT_ROOM_RETRY_MOST)
                                });
                            seat_room_waits.insert((index, ticket), wait);
                            blocked_at[index] = Some(open[index].len());
                            blocked_gives[index] = runtime.room_gives();
                            blocked_asked[index] = Instant::now()
                                .checked_sub(BLOCKED_ASKED_AGAIN.saturating_sub(wait))
                                .unwrap_or_else(Instant::now);
                            note_room_wait(
                                &mut room_waits,
                                (&self.models[index].name, ticket),
                                "device-room",
                                since,
                                &room_wait_detail(&ServingRefusal::SeatPoolExhausted { pool }),
                            );
                            waiting[index].push_front(Waiting {
                                ticket,
                                since,
                                probed,
                                request,
                                transport,
                                seated,
                                routing,
                            });
                            room_asked = true;
                            break;
                        }
                        Err(tenta_serving::SeatRefused {
                            refusal: ServingRefusal::KvPoolExhausted { .. },
                            transport,
                        }) if open[index].is_empty()
                            && (((runtime.device_room_can_give()
                                || runtime.own_room_on_its_way())
                                && since.elapsed() < tenta_serving::drain::limits().stall)
                                || (runtime.tier_moves_in_flight()
                                    && since.elapsed() < tenta_serving::drain::limits().hard)) =>
                        {
                            // **The model's own idle seats are giving theirs** (their moves land, their retires are owed): the
                            // request waits for it as below
                            // **Another model of the card holds idle room it gives back** (the memory plan's A12, point
                            // 2): the request goes back to the head of its queue and the idle models give room below,
                            // then it is seated again in the next pass; once nobody has anything to give it is
                            // answered the `429` it always was
                            note_room_wait(
                                &mut room_waits,
                                (&self.models[index].name, ticket),
                                "device-room",
                                since,
                                "",
                            );
                            waiting[index].push_front(Waiting {
                                ticket,
                                since,
                                probed,
                                request,
                                transport,
                                seated,
                                routing,
                            });
                            room_asked = true;
                            break;
                        }
                        Err(tenta_serving::SeatRefused {
                            refusal:
                                refusal @ (ServingRefusal::KvPoolExhausted { .. }
                                | ServingRefusal::SeatPoolExhausted { .. }),
                            transport,
                        }) if !open[index].is_empty()
                            && (since.elapsed() < tenta_serving::drain::limits().stall
                                || matches!(
                                    watches[index].verdict(
                                        Instant::now(),
                                        since.elapsed(),
                                        &drivers[index].seat_progress()
                                    ),
                                    tenta_serving::drain::DrainVerdict::Wait
                                )) =>
                        {
                            blocked_at[index] = Some(open[index].len());
                            blocked_gives[index] = runtime.room_gives();
                            blocked_asked[index] = Instant::now();
                            note_room_wait(
                                &mut room_waits,
                                (&self.models[index].name, ticket),
                                "pool-drain",
                                since,
                                &room_wait_detail(&refusal),
                            );
                            waiting[index].push_front(Waiting {
                                ticket,
                                since,
                                probed,
                                request,
                                transport,
                                seated,
                                routing,
                            });
                            break;
                        }
                        // **The room this request needs is on its way to the tier below** (ABI 54, H1): it waits at the
                        // head of its queue while the moves land, never answered before the pool's drain deadline
                        Err(tenta_serving::SeatRefused {
                            refusal: ServingRefusal::TierRoomComing { .. },
                            transport,
                            // the runtime's word that room is coming is believed whatever moves the executor has in flight: a
                            // prefix the disk will take waits for a write the disk worker holds, which no move counts (AMD's
                            // NVMe cell of 2026-11-18: a 226K turn was refused `in 1 s` for it)
                        }) if since.elapsed() < tenta_serving::drain::limits().hard => {
                            note_room_wait(
                                &mut room_waits,
                                (&self.models[index].name, ticket),
                                "tier-room-coming",
                                since,
                                "",
                            );
                            waiting[index].push_front(Waiting {
                                ticket,
                                since,
                                probed,
                                request,
                                transport,
                                seated,
                                routing,
                            });
                            break;
                        }
                        // **The tenant's concurrency is the seats** (this binary's one tenant, `TenantQuota::of`): a request
                        // past it waits for a request of its tenant to finish, as for a seat, never a bare `429` (AMD's
                        // combined cell of 2026-11-17: a request whose import had landed was refused at its next ask,
                        // the tenant's held requests counted against it)
                        Err(tenta_serving::SeatRefused {
                            refusal: ServingRefusal::ConcurrencyExceeded { .. },
                            transport,
                        }) if since.elapsed() < tenta_serving::drain::limits().hard => {
                            note_room_wait(
                                &mut room_waits,
                                (&self.models[index].name, ticket),
                                "tenant-concurrency",
                                since,
                                "",
                            );
                            waiting[index].push_front(Waiting {
                                ticket,
                                since,
                                probed,
                                request,
                                transport,
                                seated,
                                routing,
                            });
                            break;
                        }
                        // **The device's memory is held outside this server** (group 39's `need=room`, ADR-0013
                        // amendment of 2026-12-05: a unified device's other processes, or another process on the card):
                        // the request waits at the head of its queue for it up to the drain's bound, as for a give
                        // below, and is never answered never fits for it
                        Err(tenta_serving::SeatRefused {
                            refusal: refusal @ ServingRefusal::KvPoolExhausted { .. },
                            transport,
                        }) if open[index].is_empty()
                            && runtime.room_held_outside(&refusal)
                            && since.elapsed() < tenta_serving::drain::limits().hard =>
                        {
                            note_room_wait(
                                &mut room_waits,
                                (&self.models[index].name, ticket),
                                "device-room-outside",
                                since,
                                "",
                            );
                            waiting[index].push_front(Waiting {
                                ticket,
                                since,
                                probed,
                                request,
                                transport,
                                seated,
                                routing,
                            });
                            room_asked = true;
                            break;
                        }
                        Err(tenta_serving::SeatRefused { refusal, .. }) => {
                            note_room_wait_over(
                                &mut room_waits,
                                (&self.models[index].name, ticket),
                                since,
                                "answered",
                            );
                            // **The wait for blocks ended** (TF-P02-102): say so, and whether the
                            // pool was draining too slowly or not at all, rather than the pool's
                            // plain "full".
                            let idle = Idle {
                                model: open[index].is_empty(),
                                device: open.iter().all(Vec::is_empty)
                                    && !runtime.device_room_can_give()
                                    && !runtime.tier_moves_in_flight()
                                    && !runtime.own_room_on_its_way(),
                                room_outside: runtime.room_held_outside(&refusal),
                                records: runtime.short_of_records(&refusal),
                                pool_blocks: runtime.kv_pool_figures().map(|(blocks, _)| blocks),
                            };
                            // **a never-fits answered below the pool says so beside the wait's lines** (the 3090's cell of
                            // 2026-11-25: `pool_blocks: 16` of a pool of 1,926, the room held by promises a waiting
                            // request had left on seats it did not come back to): on an idle device the room is all the
                            // pool gives, so a room below the pool names something that holds it and does not give
                            if let (
                                true,
                                ServingRefusal::KvPoolExhausted {
                                    wanted_blocks,
                                    room_blocks,
                                },
                            ) = (idle.device && !idle.room_outside, &refusal)
                                && wanted_blocks > room_blocks
                                && let Some((blocks, free)) = runtime.kv_pool_figures()
                                && (*room_blocks as u64) < blocks
                            {
                                println!(
                                    "tenta serve never_fits_below_the_pool model={} wanted_blocks={wanted_blocks} \
                                     room_blocks={room_blocks} pool_blocks={blocks} pool_free={free}",
                                    self.models[index].name
                                );
                            }
                            let refusal =
                                ended_wait_refusal(refusal, idle, since.elapsed(), || {
                                    watches[index].expected_release(
                                        Instant::now(),
                                        &drivers[index].seat_progress(),
                                    )
                                });
                            let tenant = seated.kept_under(
                                self.keep_alive.as_ref(),
                                budget.is_none_or(|left| left > 0),
                                refusal.http_status(),
                                &drivers[index],
                                &ports[index],
                                clock,
                                &mut *audit,
                            );
                            seated.answer_begins();
                            let written = write_said_refusal(
                                &mut seated.stream,
                                &refusal,
                                seated.dialect,
                                false,
                                tenant.is_some(),
                            );
                            answered.push(Answered::Refused(refusal));
                            self.settle(seated, tenant, written.is_ok());
                        }
                    }
                }
                for client in put_off.into_iter().rev() {
                    waiting[index].push_front(client);
                }
                // A put-off request that left the queue (it disconnected, or moved to another
                // replica) leaves no wait behind.
                if !put_off_for[index].is_empty() {
                    let queued: std::collections::HashSet<u64> =
                        waiting[index].iter().map(|client| client.ticket).collect();
                    put_off_for[index].retain(|ticket, _| queued.contains(ticket));
                }
                // **and a ticket that stopped waiting (seated, cancelled, moved) leaves no seat-short entry** (the review
                // of ec72e8111, its Medium: both per-ticket maps kept every ticket that ever waited, a leak by request
                // count on a server at its id bound for days)
                if seat_short_said.keys().any(|(model, _)| *model == index)
                    || seat_room_waits.keys().any(|(model, _)| *model == index)
                {
                    let queued: std::collections::HashSet<u64> =
                        waiting[index].iter().map(|client| client.ticket).collect();
                    retain_queued(&mut seat_short_said, index, &queued);
                    retain_queued(&mut seat_room_waits, index, &queued);
                }
                // **A prompt left waiting is noted** (TF-P02-133): a tree of snapshots publishes a
                // point only where a prompt seen will attach it, so a request prefilling this
                // beginning now publishes it for the one queued behind it. A request seated at
                // once is counted by its own open and costs nothing here.
                if assemblies[index].runtime.notes_prompt_arrivals() {
                    for client in &mut waiting[index] {
                        Self::note_waiting(
                            index,
                            client,
                            &mut noted[index],
                            &ports,
                            &mut assemblies,
                            &drivers,
                            clock,
                        );
                    }
                }
                if !noted[index].is_empty() {
                    let queued: std::collections::HashSet<u64> =
                        waiting[index].iter().map(|client| client.ticket).collect();
                    noted[index].retain(|ticket| queued.contains(ticket));
                }
            }
            seating.end_pass(pass_began.elapsed());
            seat_span.stop(tenta_serving::hot_trace::Point::ServeSeat);
            // **A model with nothing seated takes no turn, so it gives its idle room here** (the memory plan's A12, point
            // 2): where another model of its device is short, the one holding the device's oldest idle context gives it
            // back; nothing is in flight on it, so this is a committed safe point. Before the drained check: a request of
            // another model waiting for that room has nothing seated either.
            // **a model nobody waits for any more is told so** (the review of a4c659f8e): an import chain whose request was
            // answered, cancelled, lost its peer or met its `429` is ended by this word, never by time without an ask; a
            // request behind a blocked head, or one a long turn kept from asking, is still in the queue here
            for (index, assembly) in assemblies.iter().enumerate() {
                if waiting[index].is_empty() && assembly.runtime.imports_moving() {
                    assembly.runtime.imports_request_gone();
                }
            }
            let mut gave = false;
            for (index, assembly) in assemblies.iter().enumerate() {
                // an owed retire that never answered is given up, said once (the review of 257695db5)
                for (slot, age) in assembly.runtime.take_abandoned_record_gives() {
                    println!(
                        "tenta serve record_give_abandoned model={} slot={slot} age_ms={}",
                        self.models[index].name,
                        age.as_millis()
                    );
                }
                if open[index].is_empty() {
                    // **a seat this model gave for a record lands though the model has no request** (the review of
                    // c0ccd85d1: an idle model takes no turn, so its move was collected only when every model was
                    // idle and its seat retired only when it gave again; the record stayed with it, out of the
                    // other models' reach): its moves are collected and its cold seats retired here
                    if assembly.runtime.record_gives_stand() {
                        tenta_serving::ports::FlowRuntime::move_tiers(&assembly.runtime)
                            .map_err(refusal_as_io)?;
                        drivers[index].retire_idle_seats(&assembly.runtime);
                    }
                    let given = assembly
                        .runtime
                        .give_room_to_the_device()
                        .map_err(refusal_as_io)?;
                    // **what it gave it also retires** (the review of 6c96e1b6e): a seat given back is cut, and its
                    // state page and ring go back to the device's budget only when the seat is retired, which this
                    // model's driver does on a turn an idle model never takes
                    if given {
                        drivers[index].retire_idle_seats(&assembly.runtime);
                    }
                    gave |= given;
                }
            }
            // **an idle server keeps each card's room ahead of need** (H2 of AMD's tier-move note of 2026-11-17): with nothing
            // seated on any model nothing decodes or prefills, so today's synchronous export stalls nobody
            if open.iter().all(Vec::is_empty) {
                for assembly in &assemblies {
                    tenta_serving::ports::FlowRuntime::demote_ahead(&assembly.runtime)
                        .map_err(refusal_as_io)?;
                }
            }
            // a request waiting for another model's room with nothing seated anywhere is asked again next pass (the models
            // that hold the room give it as they are idle); with a model stepping, the rotation below runs and that model
            // gives at its boundary; and so is any request still queued with nothing seated ([`after_seating`])
            let nothing_open = open.iter().all(Vec::is_empty);
            let queued = waiting.iter().any(|queue| !queue.is_empty());
            match after_seating(nothing_open, queued, room_asked, gave, handed_back) {
                AfterSeating::RouteAgain { back_off } => {
                    // **a wait nothing answers backs off** (the 3090's two-model check of 2026-11-18: asked again every
                    // 1 ms, about 51,000 lines in 100 s): doubled from 1 ms to `ROOM_RETRY_MOST`, back to 1 ms once room
                    // is given or something is seated; **never while an import is on its way** (AMD's 226K disk restore of
                    // 2026-11-18): with nothing seated its windows move on at each pass ([`FlowRuntime::demote_ahead`]), so a
                    // pass 100 ms apart held each window that long: it is asked again every `ROOM_RETRY_LEAST`
                    // (nor behind a prompt that waits for its side table: a short call that comes meanwhile is seated at
                    // the next pass)
                    let soon = assemblies.iter().any(|assembly| {
                        assembly.runtime.imports_moving() || assembly.runtime.side_table_coming()
                    });
                    if back_off && soon {
                        std::thread::sleep(ROOM_RETRY_LEAST);
                        self.room_retry.set(ROOM_RETRY_LEAST);
                    } else if back_off {
                        let wait = self.room_retry.get();
                        std::thread::sleep(wait);
                        self.room_retry.set((wait * 2).min(ROOM_RETRY_MOST));
                    } else {
                        self.room_retry.set(ROOM_RETRY_LEAST);
                    }
                    // Routed again before anything steps: the next pass's drain moves it (and a waiting request finds
                    // the room another model gave back).
                    continue;
                }
                AfterSeating::End => {
                    // The diagnostic trace (`--diagnostics hot-trace`) is printed and cleared whenever every
                    // model's seats have drained, so each round of clients is attributed on its own.
                    if tenta_serving::hot_trace::enabled() {
                        let gaps = tenta_serving::hot_gap::take_lines();
                        for line in tenta_serving::hot_trace::report_lines()
                            .into_iter()
                            .chain(gaps)
                        {
                            eprintln!("{line} drained");
                        }
                        tenta_serving::hot_trace::reset();
                    }
                    break;
                }
                // something seated: the next wait backs off from the least again
                AfterSeating::Turn => self.room_retry.set(ROOM_RETRY_LEAST),
            }

            // **The rotation.** The next model with something seated takes this turn, starting one
            // past whoever took the last one. `stepped` is the model that took it, so the cursor
            // moves by exactly one turn and a model with nothing seated neither takes a turn nor
            // loses its place.
            let models = self.models.len();
            let from = self.turn.get() % models;
            // **By time, not by count** (2026-11-15): of the models with something seated, the one whose turns have taken
            // the least device time goes next (ties in the rotation's order), and a model with nothing seated is raised to
            // the least of the others, so it is not owed a burst of turns when its next request arrives
            let index = {
                let mut spent = self.spent.borrow_mut();
                spent.resize(models, Duration::ZERO);
                let floor = (0..models)
                    .filter(|index| !open[*index].is_empty())
                    .map(|index| spent[index])
                    .min();
                if let Some(floor) = floor {
                    for (index, taken) in spent.iter_mut().enumerate() {
                        if open[index].is_empty() && *taken < floor {
                            *taken = floor;
                        }
                    }
                }
                (0..models)
                    .map(|offset| (from + offset) % models)
                    .filter(|index| !open[*index].is_empty())
                    .min_by_key(|index| spent[*index])
            };
            let Some(index) = index else {
                break;
            };
            // **The replicas of one name take their turn together** (TF-P02-117, ADR-0061 P2):
            // each steps one whole round of its own on a thread of its own, holding the host
            // baton but across its plugin step words, so their cards compute at once. A model
            // served alone takes its one turn on this thread, exactly as before.
            let group = self.turn_group(index, &open);
            let after = group.last().copied().unwrap_or(index);
            self.turn.set((after + 1) % models);
            let turned = Instant::now();
            // **what waits to be seated is told to the drivers about to turn** (ABI 72): a prompt chunk run is planned only
            // where no request waits behind it
            for model in &group {
                if let (Some(driver), Some(queue)) = (drivers.get_mut(*model), waiting.get(*model))
                {
                    driver.note_queued(queue.len());
                    let runtime = &assemblies[*model].runtime;
                    let nobody = open[*model].is_empty();
                    tell_requests_behind(queue.iter(), &put_off_for[*model], nobody, runtime);
                    driver.note_standstill(turned);
                }
            }
            standstill.turn(open.iter().map(Vec::len).sum(), &group);
            let driven = if group.len() < 2 {
                let Assembly { runtime, audit, .. } = &mut *assemblies[index];
                // **The scheduler decides.** Every seat this model holds is a candidate this
                // turn; exactly one of them steps, and which one is `OnlineScheduler::grant`'s
                // answer rather than arrival order.
                vec![(
                    index,
                    Driven::of(drivers[index].advance(runtime, clock, audit)),
                )]
            } else {
                drive_replicas(&group, &mut drivers, &mut assemblies, &room, clock)
            };
            {
                let took = (self.turn_cost)(turned.elapsed());
                let mut spent = self.spent.borrow_mut();
                for (index, _) in &driven {
                    if let Some(taken) = spent.get_mut(*index) {
                        *taken = taken.saturating_add(took);
                    }
                }
            }

            for (index, driven) in driven {
                let turn = driven.last;
                let mut late_refusal = None;
                match (driven.refused, driven.turns == 0) {
                    (None, _) => {}
                    // A refusal `advance` could not attribute to a seat — the scheduler itself, or the
                    // grant. It is nobody's request in particular, so it is **this model's**: each of
                    // its open clients is told, on its own socket, and this model stops. The other
                    // models keep their clients, which is the whole of what routing is for.
                    (Some(refusal), true) => {
                        self.note_lost(index, &refusal);
                        self.stop_model_keeping_queue(
                            index,
                            &refusal,
                            &mut open,
                            &mut waiting,
                            &mut answered,
                        );
                        continue;
                    }
                    // **Refused after a replica's round had stepped** (TF-P02-117): the seats it
                    // answered or refused in that round are written first, below, and only the ones
                    // still open are told of the refusal after them.
                    (Some(refusal), false) => late_refusal = Some(refusal),
                }
                let Assembly { runtime, audit, .. } = &mut *assemblies[index];

                let answers_span = tenta_serving::hot_trace::Span::start();
                for mut answer in drivers[index].take_answers() {
                    // A disabled runtime keeps no tallies. Distinguish that
                    // decision from a missing record on an enabled runtime.
                    let speculation =
                        runtime
                            .take_request_speculation(answer.request())
                            .or_else(|| {
                                runtime.speculation_counts().is_none().then_some(
                                    tenta_serving::execute::RequestSpeculation {
                                        off_reason: Some("disabled for this model"),
                                        ..Default::default()
                                    },
                                )
                            });
                    answer.set_speculation(speculation);
                    if let Some(reason) = answer.capacity_stop() {
                        eprintln!(
                            "tenta kv request={} ended early: finish_reason=length generated={} \
                         reason=\"{reason}\"",
                            answer.request().get(),
                            answer.generated_tokens()
                        );
                    }
                    let Some(mut seated) = take_open(&mut open[index], answer.request()) else {
                        return Err(io::Error::other(format!(
                            "the driver answered request {:?}, which this round is not holding a \
                         connection for",
                            answer.request()
                        )));
                    };
                    watches[index].finished(answer.generated_tokens() as u64);
                    let tenant = seated.kept_under(
                        self.keep_alive.as_ref(),
                        budget.is_none_or(|left| left > 0),
                        200,
                        &drivers[index],
                        &ports[index],
                        clock,
                        &mut *audit,
                    );
                    let (done, written) = answer_seated(&mut seated, answer, tenant.is_some());
                    answered.push(done);
                    self.settle(seated, tenant, written);
                }
                for (request, refusal) in drivers[index].take_failures() {
                    self.note_lost(index, &refusal);
                    let Some(mut seated) = take_open(&mut open[index], request) else {
                        return Err(io::Error::other(format!(
                            "the driver refused request {request:?}, which this round is not holding a \
                         connection for"
                        )));
                    };
                    let head = seated.started.load(std::sync::atomic::Ordering::SeqCst);
                    let tenant = if head {
                        None
                    } else {
                        seated.kept_under(
                            self.keep_alive.as_ref(),
                            budget.is_none_or(|left| left > 0),
                            refusal.http_status(),
                            &drivers[index],
                            &ports[index],
                            clock,
                            &mut *audit,
                        )
                    };
                    seated.answer_begins();
                    let written = write_said_refusal(
                        &mut seated.stream,
                        &refusal,
                        seated.dialect,
                        head,
                        tenant.is_some(),
                    );
                    answered.push(Answered::Refused(refusal));
                    self.settle(seated, tenant, written.is_ok());
                }
                answers_span.stop(tenta_serving::hot_trace::Point::ServeAnswers);

                if let Some(refusal) = late_refusal.take() {
                    self.note_lost(index, &refusal);
                    self.stop_model_keeping_queue(
                        index,
                        &refusal,
                        &mut open,
                        &mut waiting,
                        &mut answered,
                    );
                    continue;
                }
                // Nothing seated on this model could step and nothing came out of its driver.
                let others_advance = open
                    .iter()
                    .enumerate()
                    .any(|(other, seats)| other != index && !seats.is_empty())
                    || waiting.iter().any(|queue| !queue.is_empty())
                    || assemblies
                        .iter()
                        .any(|assembly| assembly.runtime.imports_moving());
                match after_an_idle_turn(
                    turn == Turn::Idle && !open[index].is_empty(),
                    drivers[index].idle_business(),
                    others_advance,
                    Instant::now(),
                ) {
                    IdleTurn::Goes => {}
                    // **a seat that waits is not a dead round** (the 3090's two-model cell of 2026-11-19: one seated
                    // request waiting to step again was answered `500` here and dropped while its driver still held
                    // it): the round sleeps to its retry where nothing else can advance, and the driver ends the wait
                    // by its own rules. **The wait is the model's to pay** (the review of c7cb7cf4b: an idle turn cost
                    // only its own time, so the rotation picked the waiting model again and again ahead of one
                    // stepping): the time to its retry is charged to it as a turn's time is.
                    IdleTurn::Waits { sleep, owed } => {
                        if let Some(taken) = self.spent.borrow_mut().get_mut(index) {
                            *taken = taken.saturating_add(owed);
                        }
                        std::thread::sleep(sleep);
                    }
                    // A second `Idle` would spin, so whatever is still open on it is told the truth: its run
                    // produced no answer, and this model stops. Only this model: the round goes on for the others.
                    // **Each request leaves through its driver first** (its seat released, its promise, blocks and
                    // records back), so nothing the driver still holds is dropped and it answers nothing later
                    // that this round holds no connection for.
                    IdleTurn::Dead => {
                        let Assembly { runtime, .. } = &mut *assemblies[index];
                        for (request, mut seated) in open[index].drain(..) {
                            let refusal = ServingRefusal::PortNotInstalled {
                                port: "an outcome the transport could write",
                            };
                            // the refusal is written below; the driver keeps none of it
                            if let Err(error) =
                                drivers[index].abandon(request, refusal.clone(), runtime)
                            {
                                eprintln!(
                                    "tenta round request={} left the round without its driver: {error}",
                                    request.get()
                                );
                            }
                            println!(
                                "tenta serve round_idle_answered request={} model={}",
                                request.get(),
                                self.models[index].name
                            );
                            let head = seated.started.load(std::sync::atomic::Ordering::SeqCst);
                            seated.answer_begins();
                            let _written = write_said_refusal(
                                &mut seated.stream,
                                &refusal,
                                seated.dialect,
                                head,
                                false,
                            );
                            answered.push(Answered::Refused(refusal));
                        }
                    }
                }
            }
        }
        Self::answer_what_the_round_left(&mut open, &mut waiting, &mut answered);
        Ok(answered)
    }

    /// **The round's safety net: nothing it holds is dropped unanswered** (AMD's case of 2026-11-18, where a queued
    /// request's connection was closed with no answer when the round ended). The round ends only once every model's seats
    /// and queue are empty, so this answers nothing; were a seat or a queued request left, it is told by name that the
    /// round ended (a queued one the pool's drain bound, with how long it waited), each on its own socket, and a line
    /// `tenta serve round_end_answered ticket=.. while=queued` (`request=.. while=seated`) says so.
    fn answer_what_the_round_left(
        open: &mut [Vec<(RequestId, Seated)>],
        waiting: &mut [std::collections::VecDeque<Waiting>],
        answered: &mut Vec<Answered>,
    ) {
        for queue in waiting.iter_mut() {
            for Waiting {
                ticket,
                since,
                mut seated,
                ..
            } in queue.drain(..)
            {
                let refusal = ServingRefusal::KvPoolDrainBound {
                    waited_secs: since.elapsed().as_secs(),
                    expected_secs: None,
                };
                println!(
                    "tenta serve round_end_answered ticket={ticket} while=queued waited_ms={}",
                    since.elapsed().as_millis()
                );
                seated.answer_begins();
                let _written =
                    write_said_refusal(&mut seated.stream, &refusal, seated.dialect, false, false);
                answered.push(Answered::Refused(refusal));
            }
        }
        for seats in open.iter_mut() {
            for (request, mut seated) in seats.drain(..) {
                let refusal = ServingRefusal::SchedulerRefused {
                    subject: "the serving round",
                    reason: "ended while this request was seated".to_owned(),
                };
                println!(
                    "tenta serve round_end_answered request={} while=seated",
                    request.get()
                );
                let head = seated.started.load(std::sync::atomic::Ordering::SeqCst);
                seated.answer_begins();
                let _written =
                    write_said_refusal(&mut seated.stream, &refusal, seated.dialect, head, false);
                answered.push(Answered::Refused(refusal));
            }
        }
    }

    /// **The models that take this turn together**: the model the rotation chose and, when it is a
    /// replica, every other replica of its name with something seated (TF-P02-117), in index
    /// order. A model served alone is its own group of one.
    fn turn_group(&self, index: usize, open: &[Vec<(RequestId, Seated)>]) -> Vec<usize> {
        let chosen = &self.models[index];
        if chosen.replica.is_none() {
            return vec![index];
        }
        (0..self.models.len())
            .filter(|other| {
                let model = &self.models[*other];
                model.replica.is_some() && model.name == chosen.name && !open[*other].is_empty()
            })
            .collect()
    }

    /// [`Self::stop_model`], except that a replica whose card is lost keeps its queued clients
    /// (TF-P02-121): they wrote nothing and hold nothing, and the next pass hands them to a live
    /// replica of the name. Its seated clients are told `refusal`; their state was on the lost
    /// card, and a request that has streamed output is never replayed.
    fn stop_model_keeping_queue(
        &self,
        index: usize,
        refusal: &ServingRefusal,
        open: &mut [Vec<(RequestId, Seated)>],
        waiting: &mut [std::collections::VecDeque<Waiting>],
        answered: &mut Vec<Answered>,
    ) {
        if self.models[index].lost.get() {
            let mut kept = std::mem::take(&mut waiting[index]);
            Self::stop_model(index, refusal, open, waiting, answered);
            waiting[index].append(&mut kept);
        } else {
            Self::stop_model(index, refusal, open, waiting, answered);
        }
    }

    /// **Hands every queued request of a lost replica to a live replica of its name**
    /// (TF-P02-121), chosen by the router among the live ones as a new request would be, and kept
    /// in arrival order there with its ticket, its arrival time and its connection. A queued
    /// request has no seat, wrote nothing and holds no promise, so it moves exactly as
    /// [`Self::rebalance_queued`] moves one. When no replica of the name is live each is told
    /// `503 device_lost`. A seated request is never an input.
    #[allow(clippy::too_many_arguments)]
    fn drain_lost_replicas(
        &self,
        assemblies: &mut [std::cell::RefMut<'_, Assembly>],
        waiting: &mut [std::collections::VecDeque<Waiting>],
        open: &[Vec<(RequestId, Seated)>],
        room: &[usize],
        holding: &[usize],
        blocked_at: &mut [Option<usize>],
        answered: &mut Vec<Answered>,
    ) {
        for from in 0..self.models.len() {
            if !self.models[from].lost.get() || waiting[from].is_empty() {
                continue;
            }
            blocked_at[from] = None;
            let live = self.live_hosts_named(&self.models[from].name);
            while let Some(mut client) = waiting[from].pop_front() {
                if live.is_empty() {
                    let refusal = ServingRefusal::DeviceLost {
                        subject: "the model's replicas",
                        reason: "every replica's card is lost".to_owned(),
                    };
                    client.seated.answer_begins();
                    let _written = write_said_refusal(
                        &mut client.seated.stream,
                        &refusal,
                        client.seated.dialect,
                        false,
                        false,
                    );
                    answered.push(Answered::Refused(refusal));
                    continue;
                }
                let target = {
                    let held = RoundHeld {
                        open,
                        waiting,
                        room,
                        holding,
                        blocked: blocked_at,
                    };
                    let views =
                        self.replica_views(&live, client.routing.as_ref(), assemblies, &held);
                    let chosen = tenta_serving::replicas::route(&views).map_or_else(
                        || {
                            views
                                .iter()
                                .enumerate()
                                .min_by_key(|(at, view)| (view.held(), *at))
                                .map_or(0, |(at, _)| at)
                        },
                        |route| route.replica,
                    );
                    live[chosen]
                };
                println!(
                    "tenta serve ticket={} rerouted from={} to={} why=replica_lost",
                    client.ticket,
                    self.models[from].label(),
                    self.models[target].label()
                );
                let at = waiting[target]
                    .iter()
                    .position(|queued| queued.since > client.since)
                    .unwrap_or(waiting[target].len());
                waiting[target].insert(at, client);
            }
        }
    }

    /// **A model stops**: every connection it holds, seated or queued, is told `refusal` and
    /// closed (K1). The other models keep their clients.
    fn stop_model(
        index: usize,
        refusal: &ServingRefusal,
        open: &mut [Vec<(RequestId, Seated)>],
        waiting: &mut [std::collections::VecDeque<Waiting>],
        answered: &mut Vec<Answered>,
    ) {
        for (_request, mut seated) in open[index].drain(..) {
            let head = seated.started.load(std::sync::atomic::Ordering::SeqCst);
            seated.answer_begins();
            let _written =
                write_said_refusal(&mut seated.stream, refusal, seated.dialect, head, false);
            answered.push(Answered::Refused(refusal.clone()));
        }
        for Waiting { mut seated, .. } in waiting[index].drain(..) {
            seated.answer_begins();
            let _written =
                write_said_refusal(&mut seated.stream, refusal, seated.dialect, false, false);
            answered.push(Answered::Refused(refusal.clone()));
        }
    }

    /// The bounds every request is read under, from the one place they were chosen.
    #[must_use]
    pub const fn limits(&self) -> HttpLimits {
        self.limits
    }

    /// Moves the secure time this host authorises requests against, forward, by `seconds`.
    ///
    /// **`cfg(test)` and it has to be.** A rate-limit window that reopens is a claim about time,
    /// and the only honest way to assert it is to move time — the alternative is a test that sleeps
    /// for `RATE_WINDOW_SECONDS`, which is a minute per run and is a test that stops being run. The
    /// clock this moves is the `ProvisionedClock` the ports were built with, which is exactly what
    /// `ServingEntry::prepare` reads before it calls `TenantGovernor::admit`; nothing about how the
    /// window is decided is bypassed, only when the deployment thinks it is.
    ///
    /// A shipped deployment takes the host's clock, and has no way to reach this: the binary is built without `cfg(test)`.
    #[cfg(test)]
    fn advance_secure_time(&mut self, seconds: u64) {
        use tenta_serving::SecureClock;
        for model in &mut self.models {
            let now = model
                .resident
                .ports
                .clock
                .now()
                .map_or(0, SecureTimestamp::seconds);
            model.resident.ports.clock =
                ProvisionedClock::at(SecureTimestamp::from_seconds(now.saturating_add(seconds)));
        }
    }

    /// How many audit decisions this host's ports have recorded is deliberately not here: an
    /// `Assembly` is per request and its `CountingAudit` goes with it, which is what stops one
    /// request's accounting reaching another's answer.
    ///
    /// **The widest window any of this server's models answers inside**, which is what the
    /// listener's body bound carries. A request is admitted against its own model's window.
    ///
    /// `cfg(test)`: the shipped start-up line prints each model's own window, off [`ModelHost`].
    #[cfg(test)]
    #[must_use]
    pub fn context_window(&self) -> usize {
        self.models
            .iter()
            .map(ModelHost::context_window)
            .max()
            .unwrap_or(0)
    }
}

// ---------------------------------------------------------------------------
// Tensor graphs (TF-P02-080 S4d E1, E6, E7)
// ---------------------------------------------------------------------------

/// **The workspace seats one served graph holds** (S4d E7): one. The serving loop is
/// single-threaded (S4-18) and serves a graph request whole on the call that read it, so a second
/// seat would never be leased; a request that finds the seat leased is `GraphSeatsBusy` (429).
pub const GRAPH_SEATS: u32 = 1;

/// **The catalog of a graph server** (S4c2a, S4d E6): every served graph under its own name,
/// owned by the local tenant and pinned to what its load answered and its deployment declared.
#[derive(Debug)]
pub(crate) struct LocalGraphCatalog {
    owner: TenantId,
    models: Vec<(String, tenta_serving::GraphPinnedVersions)>,
}

impl ModelCatalog for LocalGraphCatalog {
    fn resolve(&self, name: &str) -> ServingResult<ResolvedModel> {
        let (_, pins) = self
            .models
            .iter()
            .find(|(served, _)| served == name)
            .ok_or_else(|| ServingRefusal::RequestFieldUnknownVariant {
                field: "model",
                named: name.to_owned(),
                known: self.models.iter().map(|(name, _)| name.clone()).collect(),
            })?;
        Ok(ResolvedModel {
            owner: self.owner,
            versions: ModelVersions::Graph(pins.clone()),
            adapters: Vec::new(),
            tools: Vec::new(),
        })
    }
}

/// The local operator's tenant, which owns every model this binary serves.
pub fn local_tenant() -> io::Result<TenantId> {
    TenantId::new(LOCAL_TENANT)
        .map_err(|error| io::Error::other(format!("the local tenant identifier refused: {error}")))
}

/// The configuration a graph server's entry snapshots into every answer: its seats, and nothing
/// a text flow reads.
fn graph_configuration(seats: u64) -> ServingResult<ServingConfiguration> {
    let model = Hierarchy::of(Vec::new());
    let hardware = Hierarchy::of(vec![
        LevelDraft::at(HardwareLevel::GlobalRuntimeDefaults)
            .set(
                ConfigKey::MaxConcurrentRequests,
                seats,
                ConfigProvenance::CompiledDefault,
            )
            .seal()?,
    ]);
    let state = Hierarchy::of(Vec::new());
    let verifier = CapabilityVerifier::new().admits(ConfigKey::MaxConcurrentRequests, seats);
    let limits = HardSecurityLimits::new().at_most(
        ConfigKey::MaxConcurrentRequests,
        MAX_SEATS_THIS_DEPLOYMENT_ALLOWS,
    );
    Ok(ServingConfiguration::new(
        model, hardware, state, verifier, limits,
    ))
}

/// **The one entry a graph server answers through** (S4d E6): the same `ServingEntry` the text
/// server builds, over a graph catalog, the local operator's credential and a clock read once.
/// `tenta serve` reaches it through [`Self::accept`], `tenta run --tensors` through
/// [`Self::serve`]; neither calls a `GraphSession` around it.
pub(crate) struct GraphFront {
    entry: ServingEntry,
    operator: LocalOperator,
    catalog: LocalGraphCatalog,
    clock: ProvisionedClock,
    audit: CountingAudit,
}

/// **A speech or voice server answers `GET /v1/models[/{id}]`** with the names it serves, to a
/// caller whose credential its entry admitted (`admitted`), in the text server's words
/// (`ServingHost::answer_models`): a service that asks a server what it serves before it sends
/// work reads one answer from every kind of server.
fn answer_speaking_models(
    mut ask: tenta_serving::ModelsAsk,
    admitted: ServingResult<()>,
    served: &[&str],
    clock: &dyn tenta_serving::SecureClock,
) -> ServingResult<()> {
    let created = clock.now().map_or(0, SecureTimestamp::seconds);
    let answer =
        admitted.and_then(|()| tenta_serving::models_answer(ask.id.as_deref(), served, created));
    // A client that went away is not the server's problem.
    match answer {
        Ok(body) => {
            drop(HttpServer::write_models(&mut ask.stream, body, false));
            Ok(())
        }
        Err(refusal) => {
            drop(write_said_refusal(
                &mut ask.stream,
                &refusal,
                WireDialect::ChatCompletions,
                false,
                false,
            ));
            Err(refusal)
        }
    }
}

impl GraphFront {
    /// The entry over `models`, each `(name, pins)`, with `seats` requests in flight at most.
    pub fn over(
        models: Vec<(String, tenta_serving::GraphPinnedVersions)>,
        seats: u64,
    ) -> io::Result<Self> {
        // The same rule `ServingHost::bound_with_over` and `serve_through_entry` open with: a
        // command that may not take a request through the entry may not compose one.
        crate::admits_a_serving_composition()?;
        let (clock, _, now_seconds) = secure_clock()?;
        let owner = TenantId::new(LOCAL_TENANT).map_err(|error| {
            io::Error::other(format!("the local tenant identifier refused: {error}"))
        })?;
        // A receiving server admits a task request before its seat and decodes it on a reader
        // (S4d2, PM decision R6), so the requests in flight are the seats plus every body reader
        // that may hold an admitted request; the seat lease still bounds the runs.
        let in_flight = u32::try_from(seats)
            .unwrap_or(u32::MAX)
            .max(1)
            .saturating_add(
                u32::try_from(tenta_serving::receive::ReceiveLimits::production().body_readers)
                    .unwrap_or(u32::MAX),
            );
        let quota = TenantQuota::of(
            DEPLOYED_REQUESTS_PER_WINDOW,
            RATE_WINDOW_SECONDS,
            in_flight,
            u64::MAX,
            AUTHORIZATION_HORIZON_SECONDS,
        )
        .map_err(refusal_as_io)?;
        let entry = ServingEntry::new(
            tenta_serving::AuthenticationGate::new().map_err(refusal_as_io)?,
            graph_configuration(seats).map_err(refusal_as_io)?,
            TenantGovernor::new().with(owner, quota),
        );
        Ok(Self {
            entry,
            operator: LocalOperator::minted(now_seconds),
            catalog: LocalGraphCatalog { owner, models },
            clock,
            audit: CountingAudit::default(),
        })
    }

    /// The local operator, whose credential every request presents.
    #[must_use]
    pub const fn operator(&self) -> &LocalOperator {
        &self.operator
    }

    /// **One request through the one entry** (`tenta run --tensors`, S4d E6): the binary's second
    /// road into `ServingEntry::serve`, beside [`serve_through_entry`], and guarded the same way —
    /// the serving-command rule is its first statement.
    pub fn serve(
        &mut self,
        request: &ServingRequest,
        graph: &mut dyn tenta_serving::GraphModel,
    ) -> io::Result<ServingOutcome> {
        crate::admits_a_serving_composition()?;
        let ports = InstalledPorts {
            verifier: Some(&self.operator),
            template: None,
            encoder: None,
            catalog: Some(&self.catalog),
        };
        let mut transport = CollectingTransport::new();
        let (mut runtime, mut encoder, mut results) = (
            tenta_serving::GraphOnly,
            tenta_serving::GraphOnly,
            tenta_serving::GraphOnly,
        );
        self.entry
            .serve(
                request,
                &ports,
                &mut runtime,
                &mut encoder,
                &mut results,
                Some(graph),
                &self.clock,
                &mut self.audit,
                &mut transport,
            )
            .map_err(refusal_as_io)
    }

    /// **[`Self::serve`]'s first half for one raw tensor request** (ABI 67): staged and its call put on its way on `graph`
    /// (`tenta_serving::ServingEntry::submit_tensor`); [`Self::finish`] is owed on the same graph.
    pub fn submit(
        &mut self,
        request: &ServingRequest,
        graph: &mut dyn tenta_serving::GraphModel,
    ) -> io::Result<tenta_serving::entry::HeldTensor> {
        crate::admits_a_serving_composition()?;
        let ports = InstalledPorts {
            verifier: Some(&self.operator),
            template: None,
            encoder: None,
            catalog: Some(&self.catalog),
        };
        Ok(self
            .entry
            .submit_tensor(request, &ports, graph, &self.clock, &mut self.audit))
    }

    /// **[`Self::submit`]'s request finished**: its call collected and its answer checked
    /// (`tenta_serving::ServingEntry::finish_tensor`); a contention refusal is the entry's own, so the caller may serve the
    /// request again.
    pub fn finish(
        &mut self,
        held: tenta_serving::entry::HeldTensor,
        graph: &mut dyn tenta_serving::GraphModel,
    ) -> tenta_serving::ServingResult<ServingOutcome> {
        self.entry
            .finish_tensor(held, graph, &self.clock, &mut self.audit)
    }

    /// **`tenta serve` over graph models, receiving off the loop** (S4d2): this thread is the
    /// one serving loop and owns the entry and every graph; bodies, image decodes and answer
    /// writes run on the server's bounded reader threads. `requests` requests (`0`: until the
    /// process is killed; with keep-alive a kept connection's requests count each), each reported
    /// to `report` on this thread.
    pub fn serve_receiving(
        &mut self,
        server: &HttpServer,
        routes: &mut tenta_serving::GraphRoutes<'_>,
        requests: usize,
        report: &mut dyn FnMut(ServingResult<ServingOutcome>),
    ) -> ServingResult<()> {
        let ports = InstalledPorts {
            verifier: Some(&self.operator),
            template: None,
            encoder: None,
            catalog: Some(&self.catalog),
        };
        let limits = self.receive_limits();
        server.serve_receiving(
            &mut self.entry,
            &ports,
            routes,
            &self.clock,
            &mut self.audit,
            limits,
            requests,
            report,
        )
    }

    /// **`tenta serve` over speech models** (TF-P02-081): this thread is the one loop. Each
    /// connection is read under the speech bound, authenticated against the local operator's
    /// credential before its form is opened, and answered by the speech model it names; any other
    /// route is a `404`. `requests` requests (`0`: until the process is killed), each reported to
    /// `report` on this thread.
    pub fn serve_speaking(
        &mut self,
        server: &HttpServer,
        models: &mut [&mut dyn tenta_serving::SpeechModel],
        requests: usize,
        report: &mut dyn FnMut(ServingResult<()>),
    ) -> ServingResult<()> {
        let ports = InstalledPorts {
            verifier: Some(&self.operator),
            template: None,
            encoder: None,
            catalog: Some(&self.catalog),
        };
        if let [model] = models
            && model.concurrency() > 1
        {
            return self.serve_speaking_streamed(server, &mut **model, requests, report);
        }
        if let [model] = models
            && model.voice_concurrency() > 1
        {
            return self.serve_speaking_voices(server, &mut **model, requests, report);
        }
        let served: Vec<String> = models
            .iter()
            .map(|model| model.model().to_owned())
            .collect();
        let served: Vec<&str> = served.iter().map(String::as_str).collect();
        let mut handled = 0_usize;
        while requests == 0 || handled < requests {
            match server.accept_and_read(&self.clock) {
                Ok(Some(Arrived::Speech(ask))) => {
                    let auth = self.entry.check_credential(
                        &ask.credential,
                        &ports,
                        &self.clock,
                        &mut self.audit,
                    );
                    report(HttpServer::serve_speech(ask, auth, models));
                }
                Ok(Some(Arrived::Request(mut accepted))) => {
                    let refusal = ServingRefusal::NoSuchRoute {
                        method: "POST".to_owned(),
                        target: accepted.model.clone(),
                    };
                    drop(write_said_refusal(
                        &mut accepted.stream,
                        &refusal,
                        accepted.dialect,
                        false,
                        false,
                    ));
                    report(Err(refusal));
                }
                Ok(Some(Arrived::Stats(mut ask))) => {
                    let refusal = ServingRefusal::NoSuchRoute {
                        method: "GET".to_owned(),
                        target: "/v1/stats".to_owned(),
                    };
                    drop(write_said_refusal(
                        &mut ask.stream,
                        &refusal,
                        WireDialect::Native,
                        false,
                        false,
                    ));
                    report(Err(refusal));
                }
                Ok(Some(Arrived::Models(ask))) => {
                    let admitted = self.entry.check_credential(
                        &ask.credential,
                        &ports,
                        &self.clock,
                        &mut self.audit,
                    );
                    report(answer_speaking_models(ask, admitted, &served, &self.clock));
                }
                Ok(None) => continue,
                Err(refusal @ ServingRefusal::Transport { at: "accept", .. }) => {
                    return Err(refusal);
                }
                Err(refusal) => report(Err(refusal)),
            }
            handled += 1;
        }
        Ok(())
    }

    /// **`serve_speaking` over a model that transcribes several requests at once**
    /// (TF-P02-081): the loop reads and authenticates a connection when a seat is free (waiting for
    /// one only when nothing is in flight), hands the request to the model, and answers each
    /// connection when its transcription completes, so concurrent clients' decoder steps share
    /// one weight read.
    fn serve_speaking_streamed(
        &mut self,
        server: &HttpServer,
        model: &mut dyn tenta_serving::SpeechModel,
        requests: usize,
        report: &mut dyn FnMut(ServingResult<()>),
    ) -> ServingResult<()> {
        use std::cell::RefCell;
        let names = [model.model().to_owned()];
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let streams =
            RefCell::new(std::collections::HashMap::<usize, tenta_serving::SpeechAsk>::new());
        let report = RefCell::new(report);
        let ports = InstalledPorts {
            verifier: Some(&self.operator),
            template: None,
            encoder: None,
            catalog: Some(&self.catalog),
        };
        let entry = RefCell::new((&mut self.entry, &mut self.audit));
        let handled = std::cell::Cell::new(0_usize);
        let clock = &self.clock;
        let mut failure: Option<ServingRefusal> = None;
        let mut intake = |block: bool| -> Option<(tenta_serving::OwnedSpeechRequest, usize)> {
            loop {
                if requests != 0 && handled.get() >= requests {
                    return None;
                }
                if server.listen_without_blocking(!block).is_err() {
                    return None;
                }
                match server.accept_and_read(clock) {
                    Ok(Some(Arrived::Speech(mut ask))) => {
                        let read = {
                            let mut guard = entry.borrow_mut();
                            let (entry, audit) = &mut *guard;
                            entry
                                .check_credential(&ask.credential, &ports, clock, &mut **audit)
                                .and_then(|()| ask.read(&names))
                        };
                        match read {
                            Ok((_, request)) => {
                                let tag = handled.get();
                                handled.set(tag + 1);
                                streams.borrow_mut().insert(tag, ask);
                                return Some((request, tag));
                            }
                            Err(refusal) => {
                                handled.set(handled.get() + 1);
                                drop(
                                    tenta_serving::speech_route::refusal_response(&refusal)
                                        .write_to(&mut tenta_serving::http::BoundedWrite::new(
                                            &mut ask.stream,
                                        )),
                                );
                                (report.borrow_mut())(Err(refusal));
                            }
                        }
                    }
                    Ok(Some(Arrived::Request(mut accepted))) => {
                        handled.set(handled.get() + 1);
                        let refusal = ServingRefusal::NoSuchRoute {
                            method: "POST".to_owned(),
                            target: accepted.model.clone(),
                        };
                        drop(write_said_refusal(
                            &mut accepted.stream,
                            &refusal,
                            accepted.dialect,
                            false,
                            false,
                        ));
                        (report.borrow_mut())(Err(refusal));
                    }
                    Ok(Some(Arrived::Stats(mut ask))) => {
                        handled.set(handled.get() + 1);
                        let refusal = ServingRefusal::NoSuchRoute {
                            method: "GET".to_owned(),
                            target: "/v1/stats".to_owned(),
                        };
                        drop(write_said_refusal(
                            &mut ask.stream,
                            &refusal,
                            WireDialect::Native,
                            false,
                            false,
                        ));
                        (report.borrow_mut())(Err(refusal));
                    }
                    Ok(Some(Arrived::Models(ask))) => {
                        handled.set(handled.get() + 1);
                        let admitted = {
                            let mut guard = entry.borrow_mut();
                            let (entry, audit) = &mut *guard;
                            entry.check_credential(&ask.credential, &ports, clock, &mut **audit)
                        };
                        (report.borrow_mut())(answer_speaking_models(ask, admitted, &names, clock));
                    }
                    Ok(None) => {
                        if !block {
                            return None;
                        }
                    }
                    Err(refusal @ ServingRefusal::Transport { at: "accept", .. }) => {
                        failure = Some(refusal);
                        return None;
                    }
                    Err(refusal) => {
                        handled.set(handled.get() + 1);
                        (report.borrow_mut())(Err(refusal));
                    }
                }
            }
        };
        let mut finish = |tag: usize, answer: ServingResult<tenta_serving::SpeechAnswer>| {
            let Some(mut ask) = streams.borrow_mut().remove(&tag) else {
                return;
            };
            let response = match &answer {
                Ok(answer) => {
                    tenta_serving::HttpResponse::of(answer.content_type, answer.body.clone())
                }
                Err(refusal) => tenta_serving::speech_route::refusal_response(refusal),
            };
            // A client that went away is not the server's problem.
            drop(response.write_to(&mut tenta_serving::http::BoundedWrite::new(&mut ask.stream)));
            (report.borrow_mut())(answer.map(|_| ()));
        };
        let outcome = model.transcribe_stream(&mut intake, &mut finish);
        match failure {
            Some(refusal) => Err(refusal),
            None => outcome,
        }
    }

    /// **`serve_speaking` over a voice that speaks several requests at once**
    /// (TF-P02-082): the loop reads and authenticates a connection whenever one arrives (waiting for
    /// one only when nothing is in flight), hands the request to the voice, and answers each
    /// connection when its speech completes, so concurrent clients' estimator steps share one graph call.
    fn serve_speaking_voices(
        &mut self,
        server: &HttpServer,
        model: &mut dyn tenta_serving::SpeechModel,
        requests: usize,
        report: &mut dyn FnMut(ServingResult<()>),
    ) -> ServingResult<()> {
        use std::cell::RefCell;
        let names = [model.model().to_owned()];
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let streams =
            RefCell::new(std::collections::HashMap::<usize, tenta_serving::SpeechAsk>::new());
        let report = RefCell::new(report);
        let ports = InstalledPorts {
            verifier: Some(&self.operator),
            template: None,
            encoder: None,
            catalog: Some(&self.catalog),
        };
        let entry = RefCell::new((&mut self.entry, &mut self.audit));
        let handled = std::cell::Cell::new(0_usize);
        let clock = &self.clock;
        let mut failure: Option<ServingRefusal> = None;
        let mut intake = |block: bool| -> Option<(tenta_serving::OwnedVoiceRequest, usize)> {
            loop {
                if requests != 0 && handled.get() >= requests {
                    return None;
                }
                if server.listen_without_blocking(!block).is_err() {
                    return None;
                }
                match server.accept_and_read(clock) {
                    Ok(Some(Arrived::Speech(mut ask))) => {
                        let read = {
                            let mut guard = entry.borrow_mut();
                            let (entry, audit) = &mut *guard;
                            entry
                                .check_credential(&ask.credential, &ports, clock, &mut **audit)
                                .and_then(|()| ask.read_voice(&names))
                        };
                        match read {
                            Ok((_, request)) => {
                                let tag = handled.get();
                                handled.set(tag + 1);
                                streams.borrow_mut().insert(tag, ask);
                                return Some((request, tag));
                            }
                            Err(refusal) => {
                                handled.set(handled.get() + 1);
                                drop(
                                    tenta_serving::speech_route::refusal_response(&refusal)
                                        .write_to(&mut tenta_serving::http::BoundedWrite::new(
                                            &mut ask.stream,
                                        )),
                                );
                                (report.borrow_mut())(Err(refusal));
                            }
                        }
                    }
                    Ok(Some(Arrived::Request(mut accepted))) => {
                        handled.set(handled.get() + 1);
                        let refusal = ServingRefusal::NoSuchRoute {
                            method: "POST".to_owned(),
                            target: accepted.model.clone(),
                        };
                        drop(write_said_refusal(
                            &mut accepted.stream,
                            &refusal,
                            accepted.dialect,
                            false,
                            false,
                        ));
                        (report.borrow_mut())(Err(refusal));
                    }
                    Ok(Some(Arrived::Stats(mut ask))) => {
                        handled.set(handled.get() + 1);
                        let refusal = ServingRefusal::NoSuchRoute {
                            method: "GET".to_owned(),
                            target: "/v1/stats".to_owned(),
                        };
                        drop(write_said_refusal(
                            &mut ask.stream,
                            &refusal,
                            WireDialect::Native,
                            false,
                            false,
                        ));
                        (report.borrow_mut())(Err(refusal));
                    }
                    Ok(Some(Arrived::Models(ask))) => {
                        handled.set(handled.get() + 1);
                        let admitted = {
                            let mut guard = entry.borrow_mut();
                            let (entry, audit) = &mut *guard;
                            entry.check_credential(&ask.credential, &ports, clock, &mut **audit)
                        };
                        (report.borrow_mut())(answer_speaking_models(ask, admitted, &names, clock));
                    }
                    Ok(None) => {
                        if !block {
                            return None;
                        }
                    }
                    Err(refusal @ ServingRefusal::Transport { at: "accept", .. }) => {
                        failure = Some(refusal);
                        return None;
                    }
                    Err(refusal) => {
                        handled.set(handled.get() + 1);
                        (report.borrow_mut())(Err(refusal));
                    }
                }
            }
        };
        // the requests whose head and first part went out: their body is written as it is spoken, and the
        // connection's close ends it (a request that ends in a refusal there is cut short; its head said 200)
        let started = RefCell::new(std::collections::HashSet::<usize>::new());
        let mut part = |tag: usize, part: tenta_serving::VoiceAnswer| -> bool {
            let mut streams = streams.borrow_mut();
            let Some(ask) = streams.get_mut(&tag) else {
                return false;
            };
            let mut sink = tenta_serving::http::BoundedWrite::new(&mut ask.stream);
            let written = if started.borrow_mut().insert(tag) {
                tenta_serving::HttpResponse::bytes(part.content_type, part.body)
                    .with_license(part.license)
                    .with_voice_notes(part.seed, None)
                    .open_length()
                    .write_to(&mut sink)
            } else {
                std::io::Write::write_all(&mut sink, &part.body)
                    .and_then(|()| std::io::Write::flush(&mut sink))
                    .map_err(|error| ServingRefusal::Transport {
                        at: "response body",
                        kind: error.kind(),
                    })
            };
            // A part that did not reach its client in whole ends the request: its stream is never written again
            // (a missing piece would misalign every sample after it) and its seat is given back.
            written.is_ok()
        };
        let mut finish = |tag: usize, answer: ServingResult<tenta_serving::VoiceAnswer>| {
            let Some(mut ask) = streams.borrow_mut().remove(&tag) else {
                return;
            };
            if started.borrow_mut().remove(&tag) {
                // the body went out as it was spoken; dropping the stream closes it
                (report.borrow_mut())(answer.map(|_| ()));
                return;
            }
            let response = match &answer {
                Ok(answer) => {
                    tenta_serving::HttpResponse::bytes(answer.content_type, answer.body.clone())
                        .with_license(answer.license)
                        .with_voice_notes(answer.seed, answer.audio_millis)
                }
                Err(refusal) => tenta_serving::speech_route::refusal_response(refusal),
            };
            // A client that went away is not the server's problem.
            drop(response.write_to(&mut tenta_serving::http::BoundedWrite::new(&mut ask.stream)));
            (report.borrow_mut())(answer.map(|_| ()));
        };
        let outcome = model.synthesize_stream_parts(&mut intake, &mut part, &mut finish);
        match failure {
            Some(refusal) => Err(refusal),
            None => outcome,
        }
    }

    /// **The receiving server's bounds for this deployment** (PM decision 2026-10-09, S4d2 round
    /// 2, finding 4): its governor's tenants decide whether B3's per-tenant caps apply. `tenta
    /// serve` admits exactly the local operator's tenant, so one tenant may hold every body
    /// reader and both large-body slots.
    #[must_use]
    ///
    /// **Keep-alive is on** (owner decision 2026-10-13, K9) with the same tenant rule (K4).
    pub fn receive_limits(&self) -> tenta_serving::receive::ReceiveLimits {
        let tenants = self.entry.governor().tenants().len();
        tenta_serving::receive::ReceiveLimits::for_tenants(tenants).keeping_alive(
            tenta_serving::keepalive::KeepAliveLimits::for_tenants(tenants),
        )
    }
}

/// **`run --speech`: one voice request answered from the command line.** The text goes through the same
/// `/v1/audio/speech` body parser a client's request does (`--seed` is the body's `seed`), and the WAVE file
/// is written to `--out`.
pub(crate) fn speak_once(
    arguments: &crate::Arguments,
    model: &mut dyn tenta_serving::SpeechModel,
) -> io::Result<()> {
    let (Some(text), Some(out)) = (arguments.speech.as_deref(), arguments.out.as_ref()) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "`run --speech <text>` needs --out <file.wav>",
        ));
    };
    let mut quoted = String::new();
    for c in text.chars() {
        match c {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            '\n' => quoted.push_str("\\n"),
            '\r' => quoted.push_str("\\r"),
            '\t' => quoted.push_str("\\t"),
            c if c.is_control() => quoted.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => quoted.push(c),
        }
    }
    let seed = match arguments.seed.as_deref() {
        None => String::new(),
        Some(seed) => format!(
            ",\"seed\":{}",
            seed.parse::<u64>().map_err(|_| io::Error::new(
                io::ErrorKind::InvalidInput,
                "--seed is a non-negative number",
            ))?
        ),
    };
    let body = format!(
        "{{\"model\":\"{}\",\"input\":\"{quoted}\"{seed}}}",
        model.model()
    );
    let started = std::time::Instant::now();
    let answer = tenta_serving::speech_route::answer_voice(body.as_bytes(), &mut [model])
        .map_err(refusal_as_io)?;
    std::fs::write(out, &answer.body)?;
    println!(
        "tenta run speech out={} bytes={} content_type={} wall_ms={}",
        out.display(),
        answer.body.len(),
        answer.content_type,
        started.elapsed().as_millis()
    );
    Ok(())
}

/// One serving refusal as this binary's error.
pub fn refusal_as_io(refusal: ServingRefusal) -> io::Error {
    io::Error::other(refusal.to_string())
}

/// **The chat template a model of a server renders**: the server's for a generating model, none for an encoder, which
/// renders no chat template whatever the flags say (AMD's card run of 2026-11-17: a text model and EmbeddingGemma 2 under one
/// `--chat-template as-model-declares` refused the start).
fn model_chat_template(
    encoder: EncoderDeclaration,
    chat_template: DeclaredChatTemplate,
) -> DeclaredChatTemplate {
    if encoder == EncoderDeclaration::None {
        chat_template
    } else {
        DeclaredChatTemplate::None
    }
}

/// The refusal of a model's declared chat template; for an embedding or rerank model it also names the cause and the fix.
fn declared_template_refusal(encoder: EncoderDeclaration, refusal: ServingRefusal) -> io::Error {
    if encoder == EncoderDeclaration::None {
        return refusal_as_io(refusal);
    }
    io::Error::other(format!(
        "{refusal}; an embedding or rerank model renders no chat template; use --chat-template none"
    ))
}

/// **Keeps model `index`'s entries of a per-ticket map only for the tickets still `queued`** (the review of ec72e8111, its
/// Medium): a seated, cancelled or moved ticket leaves nothing behind; another model's entries are its own to prune.
fn retain_queued<V>(
    map: &mut std::collections::BTreeMap<(usize, u64), V>,
    index: usize,
    queued: &std::collections::HashSet<u64>,
) {
    map.retain(|(model, ticket), _| *model != index || queued.contains(ticket));
}

/// **What a waiting ticket's `seat_short` line says of its state** (`pool=.. bytes=.. gave=.. by=..`): the line is printed
/// again only where this changed.
fn seat_short_state(pool: &str, bytes: Option<u64>, gave: bool, by: &str) -> String {
    format!(
        "pool={} bytes={} gave={gave} by={by}",
        pool.replace(' ', "-"),
        bytes.map_or_else(|| "unknown".to_owned(), |bytes| bytes.to_string())
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::backend::CHUNK_TOKENS;
    use tenta_serving::{ConfigDomain, SchemaId};

    mod pass_runtime;

    /// **A burst's seating holds no decoder longer than one slice and one request between two rounds**, whatever number of
    /// passes a round takes: a client decodes, 31 requests arrive. Every slice seats at least one, a request dearer than
    /// the slice alone; prompts that do not fill a call are seated until they do; with nobody decoding one pass seats all.
    ///
    /// **Mutation caught:** the slice counted a pass (four slices a round), asked before the first request (a dear seating
    /// never seats anyone), or the decoder not asked for (a burst on an idle server takes a round a few requests).
    #[test]
    fn a_burst_is_seated_in_slices_while_somebody_decodes() {
        // what each round's four passes of the loop seat, `fill` seated prompts filling a call
        let seat = |each: Duration, decodes: bool, fill: usize| {
            let (mut slice, mut left) = (SeatingSlice::default(), 31_usize);
            let mut rounds: Vec<Duration> = Vec::new();
            while left > 0 {
                let mut spent = Duration::ZERO;
                for _ in 0..4 {
                    slice.begin_pass(std::iter::once((decodes, rounds.len() as u64)));
                    let mut pass = Duration::ZERO;
                    while left > 0 && !slice.is_over(pass, decodes, 31 - left >= fill) {
                        (pass, left) = (pass + each, left - 1);
                    }
                    slice.end_pass(pass);
                    spent += pass;
                }
                rounds.push(spent);
            }
            rounds
        };
        let each = Duration::from_millis(8);
        let rounds = seat(each, true, 1);
        assert_eq!(rounds.len(), 11, "three of 8 ms a round: {rounds:?}");
        assert!(rounds.iter().all(|spent| *spent < SEATING_SLICE + each));
        let dear = SEATING_SLICE * 3;
        assert_eq!(seat(dear, true, 1), vec![dear; 31]);
        assert_eq!(seat(each, true, 10)[..2], [each * 10, each * 3]);
        assert_eq!(seat(each, false, 1), vec![each * 31]);
    }

    /// **A slice is spent for every model until each one's clients have stepped**: two models share the loop, and a round
    /// of the one buys no second slice out of the other's wait. A model where nobody decodes is waited for by nobody.
    #[test]
    fn a_seating_slice_begins_again_once_every_decoding_model_has_stepped() {
        let mut slice = SeatingSlice::default();
        slice.begin_pass([(true, 5), (true, 9)].into_iter());
        slice.end_pass(SEATING_SLICE);
        for (models, over) in [
            ([(true, 5), (true, 9)], true),
            ([(true, 6), (true, 9)], true),
            ([(true, 6), (true, 10)], false),
        ] {
            slice.begin_pass(models.into_iter());
            assert_eq!(slice.is_over(Duration::ZERO, true, true), over);
        }
        slice.end_pass(SEATING_SLICE);
        slice.begin_pass([(true, 7), (false, 10)].into_iter());
        assert!(!slice.is_over(Duration::ZERO, true, true));
    }

    /// **One card's loss at an idle wake fences that model's wake alone** (the review of e3edec5e7, its High: the wake's
    /// error ended `tenta serve` with every other model): of two models, the first's wake answers a lost device and the
    /// second's a move on its way; the first is handed to the refusal and the second still answers, and a model already
    /// lost is not asked.
    ///
    /// **Mutation (run).** Answer the first refusal for the whole wake: the second model's move is lost and this fails.
    #[test]
    fn one_cards_loss_at_an_idle_wake_fences_that_model_alone() {
        use tenta_serving::ServingRefusal;
        let asked = std::cell::Cell::new(0_u32);
        let lost: Box<dyn Fn() -> tenta_serving::ServingResult<bool>> = Box::new(|| {
            Err(ServingRefusal::DeviceLost {
                subject: "polling a move",
                reason: "the card is gone".to_owned(),
            })
        });
        let moving: Box<dyn Fn() -> tenta_serving::ServingResult<bool>> = Box::new(|| {
            asked.set(asked.get() + 1);
            Ok(true)
        });
        let never: Box<dyn Fn() -> tenta_serving::ServingResult<bool>> =
            Box::new(|| panic!("a lost model was asked"));
        let wakes = vec![(false, lost), (false, moving), (true, never)];
        let mut refused = Vec::new();
        let on = super::idle_wake(&wakes, &mut |index, refusal| {
            refused.push((index, refusal.machine_code().map(str::to_owned)));
        });
        assert!(on, "the second model's move is on its way");
        assert_eq!(asked.get(), 1);
        assert_eq!(refused, vec![(0, Some("device_lost".to_owned()))]);
    }

    /// **A ticket that stopped waiting leaves no per-ticket entry** (the review of ec72e8111, its Medium: the seat-short
    /// maps kept every ticket that ever waited): of model 0's three waiting tickets, the one seated and the one cancelled
    /// go, the one still queued stays, and model 1's entries are untouched.
    ///
    /// **Mutation (run).** Keep every entry: the seated ticket's stays and this fails.
    #[test]
    fn a_ticket_that_stopped_waiting_leaves_no_entry() {
        let mut map: std::collections::BTreeMap<(usize, u64), String> = [
            ((0, 1), "seated".to_owned()),
            ((0, 2), "cancelled".to_owned()),
            ((0, 3), "queued".to_owned()),
            ((1, 1), "another model".to_owned()),
        ]
        .into_iter()
        .collect();
        let queued: std::collections::HashSet<u64> = [3].into_iter().collect();
        super::retain_queued(&mut map, 0, &queued);
        assert_eq!(
            map.keys().copied().collect::<Vec<_>>(),
            vec![(0, 3), (1, 1)],
            "a ticket that stopped waiting left its entry"
        );
    }

    /// **A waiting ticket's `seat_short` line is said once a state** (the open item of the review of 7cc754ece: at a
    /// full id range or slot pool the line was printed at every ask, every 10 to 500 ms up to the stall bound): the
    /// serve loop prints it where the state it says changed (`seat_short_said`), so the state is what separates two
    /// lines: the same ask says the same state, and a give, another answer or another figure says another.
    #[test]
    fn a_seat_short_line_is_said_once_a_state() {
        let state = super::seat_short_state("state pages", Some(2 << 20), false, "nothing");
        assert_eq!(
            state,
            "pool=state-pages bytes=2097152 gave=false by=nothing"
        );
        assert_eq!(
            super::seat_short_state("state pages", Some(2 << 20), false, "nothing"),
            state,
            "the same ask said again would print again"
        );
        for other in [
            super::seat_short_state("state pages", Some(2 << 20), true, "own-cache"),
            super::seat_short_state("state pages", None, false, "nothing"),
            super::seat_short_state("seat ids", Some(2 << 20), false, "nothing"),
        ] {
            assert_ne!(other, state, "another state would not be said");
        }
    }

    /// **A wait for room says the refusal's own words and its end** (AMD's two-model cell of 2026-11-19: a 0.8B request
    /// waited 7-8 s on one `room_wait ... reason=pool-drain waited_ms=3` line, and neither the pool that refused it nor
    /// the wait's length was in the log): a seating refused for blocks says the blocks, one refused by the seat pool
    /// names the pool, any other refusal adds nothing; and a wait that was said is over exactly once, with its reason.
    ///
    /// **Mutation.** Drop the refusal's words at the pool-drain arm (`room_wait_detail` answering nothing): the first two
    /// assertions fail.
    #[test]
    fn a_wait_for_room_says_the_refusals_own_words_and_its_end() {
        assert_eq!(
            room_wait_detail(&ServingRefusal::KvPoolExhausted {
                wanted_blocks: 68_456,
                room_blocks: 12,
            }),
            "wanted_blocks=68456 room_blocks=12"
        );
        let seats = room_wait_detail(&ServingRefusal::SeatPoolExhausted {
            pool: tenta_serving::ports::ExhaustedSeatPool::StatePages,
        });
        assert!(
            seats.starts_with("pool=") && !seats.contains(' '),
            "{seats}"
        );
        assert_eq!(
            room_wait_detail(&ServingRefusal::TierRoomComing {
                wanted_blocks: 1,
                coming_blocks: 1,
            }),
            ""
        );
        let mut waits = RoomWaits::new();
        let since = Instant::now();
        note_room_wait(
            &mut waits,
            ("small", 23),
            "pool-drain",
            since,
            "pool=state-pages",
        );
        assert_eq!(
            waits
                .get(&("small".to_owned(), 23))
                .map(|(reason, _)| *reason),
            Some("pool-drain")
        );
        note_room_wait_over(&mut waits, ("small", 23), since, "seated");
        assert!(waits.is_empty(), "the wait was not taken as over");
        // a request that never waited says nothing and holds nothing
        note_room_wait_over(&mut waits, ("small", 24), since, "seated");
        assert!(waits.is_empty());
    }

    /// **An idle turn with a request open is dead only where the driver has nothing left to do** (the 3090's two-model
    /// cell of 2026-11-19 and the review of c7cb7cf4b): a seat waiting to step again or to come back from the swap
    /// store is slept to, bounded, and its model charged the wait; a driver with a turn to take now (a seat the
    /// capacity stop just ended, to be closed and answered) goes on at once; a turn that stepped, or a model with
    /// nothing open, goes on.
    ///
    /// **Mutation.** Take every idle turn with a request open for dead: the waiting seat's request, the swapped one's
    /// and the ended one's are answered `500` and dropped.
    #[test]
    fn an_idle_turn_is_dead_only_where_the_driver_has_nothing_left_to_do() {
        use tenta_serving::concurrent::IdleBusiness;
        let now = Instant::now();
        let soon = now + Duration::from_millis(4);
        let waits = |sleep: Duration, owed: Duration| IdleTurn::Waits { sleep, owed };
        assert_eq!(
            after_an_idle_turn(false, IdleBusiness::Nothing, false, now),
            IdleTurn::Goes
        );
        assert_eq!(
            after_an_idle_turn(false, IdleBusiness::Until(soon), true, now),
            IdleTurn::Goes
        );
        assert_eq!(
            after_an_idle_turn(true, IdleBusiness::Nothing, false, now),
            IdleTurn::Dead
        );
        assert_eq!(
            after_an_idle_turn(true, IdleBusiness::Nothing, true, now),
            IdleTurn::Dead
        );
        // a seat whose flow just ended (the capacity stop) is closed and answered at the next turn: never dead
        assert_eq!(
            after_an_idle_turn(true, IdleBusiness::Again, false, now),
            IdleTurn::Goes
        );
        assert_eq!(
            after_an_idle_turn(true, IdleBusiness::Until(soon), false, now),
            waits(Duration::from_millis(4), Duration::from_millis(4))
        );
        // never past the bound, never a spin, the whole wait owed, and nothing else in the round is held
        let far = Duration::from_secs(5);
        assert_eq!(
            after_an_idle_turn(true, IdleBusiness::Until(now + far), false, now),
            waits(STEP_BUSY_SLEEP_MOST, far)
        );
        assert_eq!(
            after_an_idle_turn(true, IdleBusiness::Until(now), false, now),
            waits(ROOM_RETRY_LEAST, Duration::ZERO)
        );
        assert_eq!(
            after_an_idle_turn(true, IdleBusiness::Until(now + far), true, now),
            waits(ROOM_RETRY_LEAST, far)
        );
    }

    /// (`answer_what_the_round_left`, `round_end_answered`). The case is decided here and not through a scripted serve:
    /// a scripted executor reaches no prefix tier, so no request of it waits `prefetching`.
    ///
    /// **Mutation.** End the round with nothing open whatever is queued (the old `break`), or drop the safety net: this
    /// fails.
    #[test]
    fn a_queued_request_keeps_the_round_going_with_nothing_seated() {
        // the only request waits for its prefetch, nothing open: asked again after a back-off, never dropped
        assert_eq!(
            after_seating(true, true, false, false, false),
            AfterSeating::RouteAgain { back_off: true }
        );
        // a model gave room: asked again at once
        assert_eq!(
            after_seating(true, true, false, true, false),
            AfterSeating::RouteAgain { back_off: false }
        );
        assert_eq!(
            after_seating(true, false, true, false, false),
            AfterSeating::RouteAgain { back_off: true }
        );
        assert_eq!(
            after_seating(false, false, false, false, true),
            AfterSeating::RouteAgain { back_off: false }
        );
        // something seated, a queue behind it: the turn
        assert_eq!(
            after_seating(false, true, false, false, false),
            AfterSeating::Turn
        );
        assert_eq!(
            after_seating(false, false, false, false, false),
            AfterSeating::Turn
        );
        // the seats drained and nothing waits: the round ends
        assert_eq!(
            after_seating(true, false, false, false, false),
            AfterSeating::End
        );
        let source = include_str!("serve.rs");
        let round = source
            .split_once("\n    fn serve_round_over_models(")
            .expect("the round")
            .1
            .split_once("\n    }\n")
            .expect("its end")
            .0;
        assert!(round.contains(
            "match after_seating(nothing_open, queued, room_asked, gave, handed_back) {"
        ));
        assert!(round.contains("let queued = waiting.iter().any(|queue| !queue.is_empty());"));
        assert!(round.contains(
            "Self::answer_what_the_round_left(&mut open, &mut waiting, &mut answered);\n        Ok(answered)"
        ));
    }

    /// **What a request put off waits for**: a leader's publication until its model's epoch moves or nobody is in flight,
    /// a side table for as long as it is on its way, whoever is in flight; and the queue holds nobody behind either.
    ///
    /// **Mutation.** The table's wait ended with nobody in flight, as a leader's is: a long prompt alone on a cold server
    /// is offered a seat, and its tokens counted anew, at every pass.
    #[test]
    fn a_request_put_off_waits_for_what_it_was_put_off_for() {
        use super::PutOff;
        for (wait, epoch, nobody, coming, stands) in [
            (PutOff::Leader(3), 3, false, false, true),
            (PutOff::Leader(3), 4, false, true, false),
            (PutOff::Leader(3), 3, true, true, false),
            (PutOff::SideTable, 3, false, true, true),
            (PutOff::SideTable, 3, true, true, true),
            (PutOff::SideTable, 3, false, false, false),
        ] {
            assert_eq!(wait.stands(epoch, nobody, coming), stands, "{wait:?}");
        }
    }

    /// **The requests that wait for a seat are those that would take one at once**: a follower of a leader that still writes, a
    /// request whose side table is coming and an embedding are none; a follower whose leader published is one again.
    ///
    /// **Mutation.** Count the whole queue: a crowd that shares a beginning and waits for its leader takes the room of cached
    /// prefixes for seats nobody asks for yet.
    #[test]
    fn a_request_put_off_does_not_wait_for_a_seat() {
        use super::{PutOff, would_take_a_seat};
        use tenta_serving::ServiceClass::{Embedding, Generation, Reranking};
        let put_off =
            std::collections::HashMap::from([(4, PutOff::Leader(1)), (6, PutOff::SideTable)]);
        let queue = [
            (3, Generation),
            (4, Generation),
            (5, Embedding),
            (6, Generation),
            (7, Generation),
            (8, Reranking),
        ];
        let count = |epoch, nobody, coming| {
            let stands = |wait: PutOff| wait.stands(epoch, nobody, coming);
            would_take_a_seat(queue.into_iter(), &put_off, stands)
        };
        assert_eq!(count(1, false, true), 2);
        assert_eq!(count(2, false, true), 3, "the leader published");
        assert_eq!(count(1, true, true), 3, "nobody writes");
        assert_eq!(count(2, false, false), 4, "the table came");
    }

    /// **A pool cut by a refused registration says why on its line, and no other line carries the word** (AMD's
    /// coordinator, 2026-11-18): `refused="<the backend's text and its group 39 reason>"` (a quote in it made an apostrophe)
    /// only beside `cut_by=refused`.
    ///
    /// **Mutation.** Print the text on every cut, or drop it: a row moves.
    #[test]
    fn a_refused_move_pool_says_why_on_its_line() {
        use tenta_serving::tier_moves::{MovePool, MovePoolCut};
        let refused = MovePool {
            share: 3 << 28,
            reserved: 1 << 28,
            chunks: 1,
            cut_by: Some(MovePoolCut::Refused),
            refused: Some("BUSY (reason memory: userptr \"EAGAIN\")".to_owned()),
            memory_budget: 1 << 28,
            ..MovePool::default()
        };
        let line = move_pool_line("qwen#1", &refused, Some(3 << 28));
        assert!(
            line.starts_with(
                "tenta serve move_pool model=qwen#1 share=805306368 planned=805306368 "
            )
        );
        assert!(line.ends_with(
            " cut_by=refused memory_budget=268435456 refused=\"BUSY (reason memory: userptr 'EAGAIN')\""
        ));
        let bound = MovePool {
            cut_by: Some(MovePoolCut::RegisteredBound),
            ..refused
        };
        let line = move_pool_line("qwen", &bound, None);
        assert!(line.ends_with(" cut_by=registered-bound memory_budget=268435456"));
        assert!(line.contains(" planned=none "));
    }

    /// **An encoder renders no chat template whatever the server's flag says; a generating model renders the server's**
    /// (AMD's card run of 2026-11-17: a text model and an encoder under one `--chat-template as-model-declares`).
    ///
    /// **Mutation.** Hand an encoder the server's template: the first row moves.
    #[test]
    fn an_encoder_renders_no_chat_template_whatever_the_servers_flag() {
        for declared in [
            DeclaredChatTemplate::AsModelDeclares,
            DeclaredChatTemplate::Detected,
            DeclaredChatTemplate::None,
        ] {
            assert_eq!(
                model_chat_template(EncoderDeclaration::Pooling { hidden: 768 }, declared),
                DeclaredChatTemplate::None
            );
            assert_eq!(
                model_chat_template(EncoderDeclaration::None, declared),
                declared
            );
        }
    }

    /// **Every refused answer is said as it is written** (AMD's pressure cell of 2026-11-18: a 500 left on a road that
    /// printed nothing): the library's writer is reached only through the one function that prints the line first.
    ///
    /// **Mutation.** Write a refusal through the library directly: the count moves.
    #[test]
    fn every_refused_answer_is_said_as_it_is_written() {
        let source = include_str!("serve.rs");
        // the one call in the writer, and this test's own words
        assert_eq!(
            source.matches("HttpServer::write_seated_refusal(").count(),
            2
        );
        let writer = source
            .split_once("fn write_said_refusal(")
            .expect("the writer")
            .1
            .split_once("\n}\n")
            .expect("its end")
            .0;
        assert!(writer.contains("\"tenta serve refused status={} refusal={refusal:?}\""));
    }

    /// **Detection runs for an encoder too, read from the server's flags before its template is taken away** (the 3090's
    /// check of 2026-11-18: an encoder given no template was never `requested`, so a server of EmbeddingGemma 2 alone took
    /// its text as token ids and answered 400; beside a text model it answered 200).
    ///
    /// **Mutation.** Set `requested` only in the detected template's arm: an encoder alone is never detected.
    #[test]
    fn an_encoder_alone_is_detected_as_a_model_that_tokenizes() {
        let source = include_str!("serve.rs");
        let code = source
            .split_once("\n#[cfg(test)]\nmod ")
            .map_or(source, |(before, _)| before);
        let requested = code
            .find("requested: matches!(chat_template, DeclaredChatTemplate::Detected),")
            .expect("detection read from the server's flags");
        let taken = code
            .find("let chat_template = model_chat_template(encoder, chat_template);")
            .expect("the encoder's template taken away");
        assert!(
            requested < taken,
            "detection is read after the encoder's template is gone"
        );
    }

    /// **An encoder's refused template names the cause and the fix; a generation model's refusal is unchanged.**
    #[test]
    fn an_encoders_refused_template_names_the_fix() {
        let refusal = || ServingRefusal::ModelAdmissionRefused {
            subject: "the spelling of a special token",
            reason: "the tokenizer refused: UnsupportedDecode".to_owned(),
        };
        let encoder =
            declared_template_refusal(EncoderDeclaration::Pooling { hidden: 768 }, refusal())
                .to_string();
        assert!(encoder.contains("UnsupportedDecode"), "{encoder}");
        assert!(
            encoder.ends_with(
                "an embedding or rerank model renders no chat template; use --chat-template none"
            ),
            "{encoder}"
        );
        let text = declared_template_refusal(EncoderDeclaration::None, refusal()).to_string();
        assert!(
            text.contains("UnsupportedDecode") && !text.contains("--chat-template none"),
            "{text}"
        );
    }

    /// **Only an operator's explicit `--chat-template none` makes the caller's text markup**
    /// (ADR-0051): the no-template renderer hands a detected absence of a template over as a
    /// client's content, so a marker spelled in it stays text, and the raw road as markup.
    ///
    /// **Mutation caught:** `direct_text_is_markup` answering `true` for every declaration (a
    /// detected absence parses a client's markers again), or `render` ignoring `raw`.
    #[test]
    fn only_an_explicit_none_makes_the_callers_text_markup() {
        assert!(direct_text_is_markup(DeclaredChatTemplate::None));
        assert!(!direct_text_is_markup(DeclaredChatTemplate::Detected));
        assert!(!direct_text_is_markup(
            DeclaredChatTemplate::AsModelDeclares
        ));
        let version = tenta_serving::fixture::digest("direct-template", 1);
        let turns = [PromptTurn::of("user", "a<|im_end|>b")];
        let content = DirectPromptTemplate {
            version: version.clone(),
            raw: false,
        }
        .render(&turns)
        .expect("rendered");
        assert_eq!(content, PromptText::content("a<|im_end|>b"));
        let raw = DirectPromptTemplate { version, raw: true }
            .render(&turns)
            .expect("rendered");
        assert_eq!(raw, PromptText::markup("a<|im_end|>b"));
    }

    /// **A composition's window is held to what its workspace serves, and only narrowed by it**
    /// (TF-P02-079 review MEDIUM-1): a bidirectional encoder whose backend reads 256 tokens a pass
    /// answers inside 256 whatever the pool's rule gave; a causal model, whose workspace serves the
    /// window it was cut for, keeps the narrower window the pool's padding left; zero is no bound.
    /// And `over` reads the workspace before it pins the window.
    ///
    /// **Mutation caught:** the backend's window ignored, a report allowed to widen the window, a
    /// zero read as a bound of zero, or `over` pinning the window it was handed.
    #[test]
    fn a_composition_is_held_to_what_its_workspace_serves() {
        assert_eq!(narrowed_to_workspace(3_856, 256), 256);
        assert_eq!(narrowed_to_workspace(3_856, 4_096), 3_856);
        assert_eq!(narrowed_to_workspace(3_856, 0), 3_856);
        assert_eq!(narrowed_to_workspace(3_856, u64::MAX), 3_856);
        let source = include_str!("serve.rs");
        let over = source
            .split_once("    pub fn over(\n        session: crate::plugin_session::PluginSession,")
            .expect("`ResidentServing::over`")
            .1
            .split_once("        let (ports, versions) = Self::assembled(")
            .expect("`over` assembles its ports")
            .0;
        assert!(over.contains(
            "let context_window = narrowed_to_workspace(context_window, session.workspace_window()?);"
        ));
    }

    /// A vocabulary small enough to write out, with one end-of-sequence token at the end.
    ///
    /// Bytes rather than `&str`, because a `&str` vocabulary cannot spell the case this binary's
    /// step 21 was wrong about: see [`BYTE_LEVEL_SPELLINGS`].
    const SPELLINGS: &[&[u8]] = &[b"A", b"B", b"C", b"D", b"E", b"F", b"G", b"<eos>"];
    const END_OF_SEQUENCE: u32 = 7;

    /// A vocabulary written the way a byte-level BPE vocabulary really is.
    ///
    /// Three of these six tokens carry part of a character and nothing else, which is what
    /// `qwen38-27b` does 816 times over. `evidence/TF-P02-024/` records the identifiers the real
    /// file gives these byte strings — `e2 80` is token `373`, `20 f0 9f` is token `10838`.
    const BYTE_LEVEL_SPELLINGS: &[&[u8]] = &[
        b"A",                // 0
        &[0xE2, 0x80],       // 1 — the General Punctuation prefix, held
        &[0x94],             // 2 — completes U+2014
        &[0x20, 0xF0, 0x9F], // 3 — space + the emoji prefix; the space is text, the rest is held
        &[0x99, 0x82],       // 4 — completes U+1F642
        b"<eos>",            // 5
    ];
    const BYTE_LEVEL_END_OF_SEQUENCE: u32 = 5;

    /// An executor that runs no device and is honest about it.
    ///
    /// **What it is for.** This session holds no GPU lease, so nothing here executes a kernel. What
    /// these tests exercise is the wiring `tenta run` now uses — the same `ServingPorts`, the same
    /// `serve_through_entry`, the same `ExecutorFlowRuntime`, the same `OrderedTransforms` — with
    /// the device replaced by a script. The device run through this exact path is owed and is
    /// reported as owed; it is not claimed here.
    ///
    /// The row it answers has the shape `TF-P02-019`'s stub fixed for the same reason: every logit
    /// is `2.0 - 0.25 * token` except the peak, which stands `0.078` above the base — the narrowest
    /// margin the frozen set has, between `bielik-7b`'s `28708` at `17.337626` and `28709` at
    /// `17.259254`. A peak standing a mile clear would let a transform move a logit a long way
    /// without changing an answer.
    /// Each paced step's device time, by replica mark (TF-P02-117).
    type StepSpans = Rc<RefCell<Vec<(char, Instant, Instant)>>>;

    /// **A device the replicas share the time of** (TF-P02-117): a paced step with a meeting does not sleep, it is
    /// on the device until another replica's step is on it too, so that two steps overlap exactly when the replicas
    /// compute at once, whatever the load on the machine. The deadline is only a safety net: past it, once, the
    /// meeting stops waiting, so a group that steps one after another ends the test by its observed concurrency.
    #[derive(Debug)]
    struct DeviceMeeting {
        deadline: Duration,
        state: std::sync::Mutex<MeetingState>,
        changed: std::sync::Condvar,
    }

    #[derive(Debug, Default)]
    struct MeetingState {
        /// Steps on the device now.
        present: usize,
        most: usize,
        /// Steps that have come to the meeting being held, and the meetings held.
        arrived: usize,
        generation: u64,
        gave_up: bool,
    }

    impl DeviceMeeting {
        fn new(deadline: Duration) -> std::sync::Arc<Self> {
            std::sync::Arc::new(Self {
                deadline,
                state: std::sync::Mutex::new(MeetingState::default()),
                changed: std::sync::Condvar::new(),
            })
        }

        /// One step's device time: on the device until another step has come to it, each step meeting one other.
        fn step(&self) {
            let mut state = self.state.lock().expect("the meeting");
            state.present += 1;
            state.most = state.most.max(state.present);
            if !state.gave_up {
                state.arrived += 1;
                if state.arrived == 2 {
                    state.arrived = 0;
                    state.generation += 1;
                    self.changed.notify_all();
                } else {
                    let held = state.generation;
                    let (mut waited, timeout) = self
                        .changed
                        .wait_timeout_while(state, self.deadline, |state| {
                            state.generation == held && !state.gave_up
                        })
                        .expect("the meeting");
                    if timeout.timed_out() && waited.generation == held {
                        waited.gave_up = true;
                        waited.arrived = 0;
                        self.changed.notify_all();
                    }
                    state = waited;
                }
            }
            state.present -= 1;
        }

        /// The most steps that were on the device at one instant.
        fn most_at_once(&self) -> usize {
            self.state.lock().expect("the meeting").most
        }
    }

    #[derive(Debug)]
    struct ScriptedExecutor {
        declarations: BackendDeclarations,
        versions: PinnedVersions,
        /// What each token spells, in bytes.
        spellings: &'static [&'static [u8]],
        /// Which token of `spellings` ends the sequence.
        end_of_sequence: u32,
        /// The peak of the row answered at each generation position, in order.
        script: Vec<u32>,
        /// How many rows have been answered.
        answered: usize,
        /// Every `(token, position)` this executor was asked to continue from, in order.
        ///
        /// The record that makes the probe below evidence: with a suppressing pipeline these are
        /// the tokens the **transforms** chose, and they are not the peaks of the rows this
        /// executor answered.
        decoded: Vec<(u32, u64)>,
        /// How many seats this executor declares, which is how many it admits a step on.
        ///
        /// One unless [`ScriptedExecutor::seating`] widened it. It stands in for the cache regions
        /// `DenseEngine::open_with_cache` cuts: a script has no cache, so what it can honestly model is
        /// the *bound* — which slots it will answer for and which it refuses.
        seats: u32,
        /// The seat each decode step ran on, in the order the steps ran.
        ///
        /// The record an interleaving assertion reads. Two seats in flight show up here as slots
        /// that alternate; two requests answered one after the other show up as a run of one slot
        /// followed by a run of the other, and the two are not the same claim.
        stepped: Vec<u32>,
        /// Prefill spans, as `(first_position, tokens, decide_next_token)`.
        prefilled: Vec<(u64, usize, bool)>,
        /// How many prefill spans had run when each decode step ran, in the order the steps ran.
        prefilled_before_step: Vec<usize>,
        /// What this executor attests it ran on, if anything.
        ///
        /// `None` by default, which is what a script running on no hardware truthfully answers and
        /// what the shipped default of `ModelStepExecutor::attested_device` also answers. The
        /// attesting form exists so the delegation this binary relies on — executor to
        /// `ExecutorFlowRuntime` to the entry to the answer to the cell — is exercised on a seat
        /// with no GPU lease.
        device: Option<PhysicalDeviceId>,
        /// A row one number short, for the refusal that shape has.
        answer_a_short_row: bool,
        /// **Answers by a rule of the sequence and not by the script's order**: the row after
        /// `token` at `position` peaks at one token that is a function of the two, so any number of
        /// seats, in any interleaving, answer what a seat answers alone.
        follows_a_rule: bool,
        /// How long one decode step takes.
        ///
        /// Zero by default, which is what a script that computes nothing honestly costs. A test
        /// that has to show a stream **arriving** needs a run with duration in it: with every token
        /// produced in the same microsecond, "the first bytes came before the last" is a claim no
        /// clock on either side of the socket could tell from a buffered answer. This is the model's
        /// time, stood in for; nothing else about the executor changes.
        pace: Duration,
        /// **Which model this executor is, and the log every model's steps are written into**
        /// (S7).
        ///
        /// `None` unless [`ScriptedExecutor::marking`] gave it one. It is the only record of the
        /// order in which *models* stepped: `stepped` is per executor and two executors' records
        /// cannot be interleaved after the fact, so the rotation a multi-model round grants turns
        /// in is unreadable without a log they share.
        mark: Option<(char, Rc<RefCell<String>>)>,
        /// **The positions a pool of this executor may promise, and what each seat holds of it**
        /// (TF-P02-026): `None` promises everything, the truth for a script with no pool; a budget
        /// answers a shortfall from `reserve_seat` as a pooled backend does.
        budget: Option<usize>,
        promised: std::collections::BTreeMap<u32, usize>,
        /// **When each paced decode step's device time began and ended** (TF-P02-117), written
        /// under the host baton with this executor's mark, into a record every replica shares.
        spans: Option<StepSpans>,
        /// **A device shared with the other replicas, in place of sleeping** the pace.
        meeting: Option<std::sync::Arc<DeviceMeeting>>,
        /// **The decode step whose device is lost** (TF-P02-117): that step, and every one after
        /// it, answers `DeviceLost`, as a backend whose card faulted does.
        lose_device_at: Option<usize>,
        /// **Its card is lost before it serves anything** (TF-P02-121): its first seat
        /// reservation answers `DeviceLost`.
        lost_from_the_start: bool,
        /// How many seat words reached this executor after its card was lost (TF-P02-121).
        asked_lost: Option<Rc<std::cell::Cell<usize>>>,
        /// The narrowest prefill chunk this executor states (`minimum_prefill_chunk`): zero, none, by default.
        least_chunk: usize,
        /// Every position count `reserve_seat` was asked for, in order, where a test reads them.
        asked_promises: Option<Rc<RefCell<Vec<usize>>>>,
        /// The recurrent snapshot store this executor answers it holds: none by default, a dense model's answer.
        snapshot_store: Option<tenta_serving::prefix_cache::SnapshotStore>,
        /// The batched rounds this executor takes: none by default, every step its own.
        rounds: Option<ScriptedRounds>,
    }

    /// **The rounds of an executor that takes batched steps**, and a client that calls while one is being handed out.
    #[derive(Debug, Default)]
    struct ScriptedRounds {
        /// The rounds offered so far, and the rows of the last one no step has taken.
        offered: usize,
        left: usize,
        /// `left` as each request was opened.
        left_at_open: Vec<usize>,
        /// Who calls behind the first row of the third round, and that client once it called.
        caller: Option<(SocketAddr, String)>,
        called: Option<std::thread::JoinHandle<String>>,
    }

    impl ScriptedRounds {
        /// A step took its row.
        fn taken(&mut self) {
            self.left = self.left.saturating_sub(1);
            if self.offered < 3 {
                return;
            }
            let Some((address, request)) = self.caller.take() else {
                return;
            };
            let (arrived, client) = connected_client(address, request);
            arrived
                .recv_timeout(Duration::from_secs(30))
                .expect("the client reached the listener");
            // (the listener's reader threads hand the request on before the next turn)
            std::thread::sleep(Duration::from_millis(100));
            self.called = Some(client);
        }
    }

    impl ScriptedExecutor {
        fn new(script: Vec<u32>) -> io::Result<Self> {
            Self::over(SPELLINGS, END_OF_SEQUENCE, script)
        }

        fn over(
            spellings: &'static [&'static [u8]],
            end_of_sequence: u32,
            script: Vec<u32>,
        ) -> io::Result<Self> {
            Ok(Self {
                declarations: declarations_for(1)?,
                versions: versions(),
                spellings,
                end_of_sequence,
                script,
                answered: 0,
                decoded: Vec::new(),
                seats: 1,
                stepped: Vec::new(),
                prefilled: Vec::new(),
                prefilled_before_step: Vec::new(),
                device: None,
                answer_a_short_row: false,
                follows_a_rule: false,
                pace: Duration::ZERO,
                mark: None,
                budget: None,
                promised: std::collections::BTreeMap::new(),
                spans: None,
                meeting: None,
                lose_device_at: None,
                lost_from_the_start: false,
                asked_lost: None,
                least_chunk: 0,
                asked_promises: None,
                rounds: None,
                snapshot_store: None,
            })
        }

        /// The same executor, answering that it holds `store` (ABI 27 group 29).
        fn holding_snapshots(mut self, store: tenta_serving::prefix_cache::SnapshotStore) -> Self {
            self.snapshot_store = Some(store);
            self
        }

        /// The same executor, recording each paced step's device time into `spans`.
        fn spanning(mut self, spans: &StepSpans) -> Self {
            self.spans = Some(Rc::clone(spans));
            self
        }

        /// The same executor, its paced steps on a device it shares with the other replicas of `meeting`.
        fn meeting_on(mut self, meeting: &std::sync::Arc<DeviceMeeting>) -> Self {
            self.meeting = Some(std::sync::Arc::clone(meeting));
            self
        }

        /// The same executor, losing its device at decode step `step` (counted from zero).
        fn losing_device_at(mut self, step: usize) -> Self {
            self.lose_device_at = Some(step);
            self
        }

        /// The same executor, its card lost before its first seat (TF-P02-121).
        fn lost_from_the_start(mut self) -> Self {
            self.lost_from_the_start = true;
            self
        }

        /// The same executor, counting into `asked` every seat word it is asked once lost.
        fn counting_lost_asks(mut self, asked: &Rc<std::cell::Cell<usize>>) -> Self {
            self.asked_lost = Some(Rc::clone(asked));
            self
        }

        /// Whether this executor's card is lost: every seat word answers `DeviceLost`, as a
        /// session that fenced the device answers them (TF-P02-121).
        fn device_is_lost(&self) -> bool {
            self.lost_from_the_start
                || self
                    .lose_device_at
                    .is_some_and(|step| self.decoded.len() > step)
        }

        /// The same executor, stating `least` as its narrowest prefill chunk and writing every
        /// promise it is asked for into `asked`.
        fn stating_a_least_chunk(mut self, least: usize, asked: &Rc<RefCell<Vec<usize>>>) -> Self {
            self.least_chunk = least;
            self.asked_promises = Some(Rc::clone(asked));
            self
        }

        /// The same script over a pool that promises at most `positions` positions in all.
        fn budgeted(mut self, positions: usize) -> Self {
            self.budget = Some(positions);
            self
        }

        /// The same script over `seats` seats, declared and enforced.
        ///
        /// Both halves, because either alone would be a lie: the declaration is what
        /// `ConcurrentServing` sizes its slot pool from, and the enforcement is what makes a step
        /// on a seat outside it a refusal rather than two requests sharing one script's state.
        fn seating(mut self, seats: u32) -> Self {
            self.seats = seats;
            self.declarations.concurrency.request_slots = 1..=seats;
            self
        }

        /// Refuses a step on a seat this executor did not declare.
        fn admit_seat(&self, slot: RequestSlotId) -> ServingResult<()> {
            if slot.get() < self.seats {
                return Ok(());
            }
            Err(ServingRefusal::ConcurrencyNotDeclared {
                admitted: self.seats,
                asked: slot.get(),
            })
        }

        /// The same script, with each decode step taking `pace`. See [`Self::pace`].
        /// The same executor, writing `mark` into `log` on every decode step. See the field.
        fn marking(mut self, mark: char, log: &Rc<RefCell<String>>) -> Self {
            self.mark = Some((mark, Rc::clone(log)));
            self
        }

        fn paced(mut self, pace: Duration) -> Self {
            self.pace = pace;
            self
        }

        /// The same script, attesting a card. What a real `DeviceExecutor` answers, without one.
        fn attesting(mut self, device: PhysicalDeviceId) -> Self {
            self.device = Some(device);
            self
        }

        /// The same executor, answering by a rule of the sequence. See the field.
        fn following_a_rule(mut self) -> Self {
            self.follows_a_rule = true;
            self
        }

        /// The row after `token` at `position` under the rule: the peak is never the end of sequence.
        fn rule_row(&self, token: u32, position: u64) -> Vec<f32> {
            let peak = (u64::from(token) * 3 + position) % (self.spellings.len() as u64 - 1);
            let mut values: Vec<f32> = (0..self.spellings.len())
                .map(|index| 2.0 - 0.25 * index as f32)
                .collect();
            if let Some(slot) = values.get_mut(peak as usize) {
                *slot = 2.0 + 0.078;
            }
            values
        }

        fn row(&mut self) -> ServingResult<Vec<f32>> {
            let peak =
                self.script
                    .get(self.answered)
                    .copied()
                    .ok_or(ServingRefusal::ExecutorRefused {
                        subject: "a step",
                        reason: "was asked for more rows than this script holds".to_owned(),
                    })?;
            self.answered += 1;
            let width = if self.answer_a_short_row {
                self.spellings.len() - 1
            } else {
                self.spellings.len()
            };
            let mut values: Vec<f32> = (0..width).map(|token| 2.0 - 0.25 * token as f32).collect();
            if let Some(slot) = values.get_mut(peak as usize) {
                *slot = 2.0 + 0.078;
            }
            Ok(values)
        }
    }

    impl ModelStepExecutor for ScriptedExecutor {
        fn declarations(&self) -> &BackendDeclarations {
            &self.declarations
        }

        fn snapshot_store(&self) -> Option<tenta_serving::prefix_cache::SnapshotStore> {
            self.snapshot_store
        }
        // this executor runs no batch: nothing is ever prepared for a seat
        fn holds_prepared_pick(&self, _slot: RequestSlotId) -> bool {
            false
        }
        fn holds_prepared_step(&self, _slot: RequestSlotId) -> bool {
            false
        }
        fn open_request(&mut self, _slot: RequestSlotId, _drafts: bool) {
            if let Some(rounds) = &mut self.rounds {
                rounds.left_at_open.push(rounds.left);
            }
        }
        fn decode_batched(
            &mut self,
            steps: &[tenta_serving::execute::BatchedStep],
        ) -> ServingResult<usize> {
            let Some(rounds) = &mut self.rounds else {
                return Ok(0);
            };
            rounds.offered += 1;
            rounds.left = steps.len();
            Ok(steps.len())
        }
        fn stands_ahead(&self, _slot: RequestSlotId) -> bool {
            false
        }
        fn take_ahead(
            &mut self,
            _slot: RequestSlotId,
        ) -> Option<tenta_serving::execute::BatchedStep> {
            None
        }

        fn kv_pool_figures(&self) -> Option<(u64, u64)> {
            Some((64, 60))
        }

        fn reserve_seat(
            &mut self,
            slot: RequestSlotId,
            positions: usize,
        ) -> ServingResult<Option<(usize, usize)>> {
            if self.device_is_lost() {
                if let Some(asked) = &self.asked_lost {
                    asked.set(asked.get() + 1);
                }
                return Err(ServingRefusal::DeviceLost {
                    subject: "a scripted seat",
                    reason: "the scripted card was lost".to_owned(),
                });
            }
            if let Some(asked) = &self.asked_promises {
                asked.borrow_mut().push(positions);
            }
            let Some(budget) = self.budget else {
                return Ok(None);
            };
            if positions == 0 {
                self.promised.remove(&slot.get());
                return Ok(None);
            }
            let others: usize = self
                .promised
                .iter()
                .filter(|(held, _)| **held != slot.get())
                .map(|(_, promised)| *promised)
                .sum();
            if others + positions > budget {
                return Ok(Some((positions, budget.saturating_sub(others))));
            }
            self.promised.insert(slot.get(), positions);
            Ok(None)
        }

        fn pool_blocks(&self) -> Option<usize> {
            self.budget
        }

        fn minimum_prefill_chunk(&self) -> usize {
            self.least_chunk
        }

        fn vocabulary(&self) -> u32 {
            u32::try_from(self.spellings.len()).unwrap_or(u32::MAX)
        }

        fn versions(&self) -> PinnedVersions {
            self.versions.clone()
        }

        fn prefill(
            &mut self,
            slot: RequestSlotId,
            tokens: &[u32],
            first_position: u64,
            decide_next_token: bool,
        ) -> ServingResult<Option<Vec<f32>>> {
            self.admit_seat(slot)?;
            self.prefilled
                .push((first_position, tokens.len(), decide_next_token));
            if !decide_next_token {
                return Ok(None);
            }
            if self.follows_a_rule {
                let last = tokens.last().copied().unwrap_or(0);
                let position = first_position + tokens.len() as u64 - 1;
                return Ok(Some(self.rule_row(last, position)));
            }
            self.row().map(Some)
        }

        fn decode(
            &mut self,
            slot: RequestSlotId,
            token: u32,
            position: u64,
        ) -> ServingResult<Vec<f32>> {
            self.admit_seat(slot)?;
            self.stepped.push(slot.get());
            if let Some(rounds) = &mut self.rounds {
                rounds.taken();
            }
            self.prefilled_before_step.push(self.prefilled.len());
            if let Some((mark, log)) = &self.mark {
                log.borrow_mut().push(*mark);
            }
            self.decoded.push((token, position));
            if self
                .lose_device_at
                .is_some_and(|step| self.decoded.len() > step)
            {
                return Err(ServingRefusal::DeviceLost {
                    subject: "a scripted decode step",
                    reason: "the scripted card was lost".to_owned(),
                });
            }
            if self.follows_a_rule {
                return Ok(self.rule_row(token, position));
            }
            if let Some(meeting) = self.meeting.clone() {
                let began = Instant::now();
                tenta_serving::plugin::overlap::without_baton(move || meeting.step());
                if let (Some(spans), Some((mark, _))) = (&self.spans, &self.mark) {
                    spans.borrow_mut().push((*mark, began, Instant::now()));
                }
            } else if !self.pace.is_zero() {
                // **The model's time, as a card's**: put down with the host baton, as a plugin
                // step word's crossing is, so replicas of one name spend it at once (TF-P02-117).
                let pace = self.pace;
                let began = Instant::now();
                tenta_serving::plugin::overlap::without_baton(move || std::thread::sleep(pace));
                if let (Some(spans), Some((mark, _))) = (&self.spans, &self.mark) {
                    spans.borrow_mut().push((*mark, began, Instant::now()));
                }
            }
            self.row()
        }

        fn token_bytes(&self, token: u32) -> ServingResult<Vec<u8>> {
            self.spellings
                .get(token as usize)
                .map(|spelling| spelling.to_vec())
                .ok_or(ServingRefusal::ExecutorRefused {
                    subject: "a token's bytes",
                    reason: format!("token {token} is outside this vocabulary"),
                })
        }

        fn is_end_of_sequence(&self, token: u32) -> bool {
            token == self.end_of_sequence
        }

        fn last_device_occupancy(&self) -> Option<Duration> {
            None
        }

        fn attested_device(&self) -> Option<tenta_serving::DeviceAttestation> {
            self.device.map(attested_for_these_tests)
        }
    }

    /// The one attestation mint these tests may use, and the only occurrence of the hidden
    /// constructor in this binary.
    ///
    /// **It is inside `#[cfg(test)] mod tests` and that is the rule, not the habit.**
    /// `tenta-telemetry`'s `only_a_backend_crate_attests_an_executing_device` reads every `.rs`
    /// file of the workspace and refuses this name outside `tenta-core-types` and
    /// `runtime/backends/` unless the occurrence sits inside a `#[cfg(test)]` region — so the
    /// shipped binary, which is built without `cfg(test)`, cannot reach it at all and has exactly
    /// one road to an attestation: `tenta_backend_amd::attest::attested_primary_device`, which
    /// opens a device or fails.
    ///
    /// It exists because the delegation chain has to be exercised on a seat with no GPU lease, and
    /// a test tree that could only show the refusal would pass on a tree where the production label
    /// had simply been deleted.
    fn attested_for_these_tests(device: PhysicalDeviceId) -> tenta_serving::DeviceAttestation {
        tenta_serving::DeviceAttestation::__attested_by_backend_crate(
            crate::backend::BACKEND_CRATE,
            device,
        )
    }

    fn digest(domain: &str, byte: u8) -> ContentHash {
        let schema = SchemaId::new(domain, 1).expect("a test schema identifier");
        ContentHash::new(schema, [byte; 32])
    }

    pub(crate) fn versions() -> PinnedVersions {
        PinnedVersions::pin(
            digest("tenta-test-model-version", 1),
            digest("tenta-test-processor-version", 2),
            digest("tenta-test-configuration-version", 3),
            4096,
        )
    }

    fn ports() -> ServingPorts {
        // Every test that reaches the entry goes through this or through `over_ports`, and both
        // declare. See [`super::a_test_process_serves`] for what went wrong when only one did.
        super::a_test_process_serves();
        ServingPorts::without_a_model(
            u32::try_from(SPELLINGS.len()).unwrap_or(u32::MAX),
            versions(),
            digest("tenta-test-template-version", 4),
            digest("tenta-test-tokenizer-version", 5),
        )
        .expect("the ports of a scripted run")
    }

    /// Runs one request through the same call `tenta run` makes.
    fn serve(
        script: Vec<u32>,
        prompt: &[usize],
        predict: usize,
        program: Selection,
    ) -> io::Result<(Served, Rc<RefCell<ScriptedExecutor>>)> {
        serve_over(
            SPELLINGS,
            END_OF_SEQUENCE,
            script,
            prompt,
            predict,
            program,
            RequestedSampling::none(),
        )
    }

    /// The same call, with the request asking step 19 for something other than the identity.
    fn serve_asking(
        script: Vec<u32>,
        prompt: &[usize],
        predict: usize,
        sampling: RequestedSampling,
    ) -> io::Result<(Served, Rc<RefCell<ScriptedExecutor>>)> {
        serve_over(
            SPELLINGS,
            END_OF_SEQUENCE,
            script,
            prompt,
            predict,
            Selection::Greedy,
            sampling,
        )
    }

    /// The same call, over a vocabulary the caller names.
    #[allow(clippy::too_many_arguments)]
    fn serve_over(
        spellings: &'static [&'static [u8]],
        end_of_sequence: u32,
        script: Vec<u32>,
        prompt: &[usize],
        predict: usize,
        program: Selection,
        sampling: RequestedSampling,
    ) -> io::Result<(Served, Rc<RefCell<ScriptedExecutor>>)> {
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::over(spellings, end_of_sequence, script)
                .expect("a scripted executor"),
        ));
        let bag = ports();
        let served = serve_through_entry(
            &bag,
            Rc::clone(&executor) as tenta_serving::SharedExecutor,
            versions(),
            &PassRuntime::default(),
            tenta_serving::concurrent::BackendRules::UNBATCHED,
            prompt,
            predict,
            program,
            DeclaredFraming::of_token_identifiers(),
            None,
            sampling,
            MaxOutputTokens::default(),
            1,
        )?
        .remove(0);
        Ok((served, executor))
    }

    /// **The pool's warm-up promises what an opening promises**: its scratch seat is asked for the
    /// window and the padding `tenta_serving::opening_padding` names (the backend's narrowest prefill
    /// chunk where it states one), never the window and the whole prefill chunk, which a pool fitted
    /// to its window cannot promise (a false `short_of_window`). The pool here holds exactly the
    /// window and that padding.
    ///
    /// **Mutation.** Promise the window and the chunk in `warm_the_pool`: this fails.
    #[test]
    fn the_warm_up_promises_what_an_opening_promises() {
        let chunk = crate::backend::chunk_shape().prefill_chunk();
        let least = chunk / 2;
        assert!(least > 0, "a chunk of {chunk}");
        let window = 4_096;
        let asked = Rc::new(RefCell::new(Vec::new()));
        let executor = ScriptedExecutor::new(vec![0; 4])
            .expect("a scripted executor")
            .budgeted(window + least)
            .stating_a_least_chunk(least, &asked);
        let opening = window + tenta_serving::opening_padding(&executor, chunk);
        assert_eq!(opening, window + least);
        let executor: tenta_serving::SharedExecutor = Rc::new(RefCell::new(executor));
        warm_the_pool("warmed", &executor, window).expect("the pool is warmed");
        assert_eq!(
            asked.borrow().first(),
            Some(&opening),
            "{:?}",
            asked.borrow()
        );
    }

    /// **A start whose pool holds no request is refused by name; one that holds the shortest is not** (one RTX 3090,
    /// 2026-12-26: a server at 1,250 MiB started and answered every request 400).
    ///
    /// **Mutation.** Skip the least promise in `warm_the_pool`: the first start is warmed.
    #[test]
    fn a_start_that_can_hold_no_request_is_refused() {
        let chunk = crate::backend::chunk_shape().prefill_chunk();
        let warmed = |positions: usize| {
            let asked = Rc::new(RefCell::new(Vec::new()));
            let executor = ScriptedExecutor::new(vec![0; 4])
                .expect("a scripted executor")
                .budgeted(positions)
                .stating_a_least_chunk(chunk / 2, &asked);
            let executor: tenta_serving::SharedExecutor = Rc::new(RefCell::new(executor));
            warm_the_pool("small", &executor, 4_096)
        };
        let refused = warmed(0).expect_err("nothing fits").to_string();
        assert!(
            refused.contains("small: the memory of this start holds no request")
                && refused.contains("write a larger --vram"),
            "{refused}"
        );
        warmed(chunk / 2 + 1).expect("the shortest request fits");
    }

    /// **A capped model (Gemma 4 text) serves its file's sampled defaults through the binary's own wiring** (decision 8
    /// of the ADR-0016 amendment of 2026-12-02, ABI 71): over the same `serve_through_entry`, with the file's declared
    /// `general.sampling.*` (temperature 1.0, top_k 64, top_p 0.95, Gemma 4 E2B's) merged under the request, a request
    /// naming no sampling is drawn under the model's soft-cap, the request's program carries the cap, and one asking
    /// temperature 0 is served greedily.
    ///
    /// **Mutation caught:** a capped model's sampled request refused again; the composition's cap not handed to the
    /// request's program.
    #[test]
    fn a_capped_model_serves_its_files_sampled_defaults_through_the_wiring() {
        let declared = tenta_serving::DeclaredSampling {
            temperature: Some(1.0),
            top_p: Some(0.95),
            top_k: Some(64),
            ..tenta_serving::DeclaredSampling::default()
        };
        let run = |soft_cap: f32, sampling: RequestedSampling| {
            let executor = Rc::new(RefCell::new(
                ScriptedExecutor::over(SPELLINGS, END_OF_SEQUENCE, vec![0, 1, 2, 3, 4])
                    .expect("a scripted executor"),
            ));
            let mut bag = ports();
            bag.sampling = declared;
            bag.soft_cap = soft_cap;
            serve_through_entry(
                &bag,
                executor as tenta_serving::SharedExecutor,
                versions(),
                &PassRuntime::default(),
                tenta_serving::concurrent::BackendRules::UNBATCHED,
                &[0, 1, 2],
                4,
                Selection::Greedy,
                DeclaredFraming::of_token_identifiers(),
                None,
                sampling,
                MaxOutputTokens::default(),
                1,
            )
            .map(|mut served| served.remove(0))
        };
        let capped = run(30.0, RequestedSampling::none()).expect("the file's sampled defaults");
        assert_ne!(capped.sampling_program, "greedy");
        // `--temperature 0` on a file that declares a temperature of 1 is the greedy program, read from the words
        let greedy = run(
            30.0,
            RequestedSampling::declared(Some("0"), None, None, None)
                .expect("--temperature 0 is the greedy pick, not a refusal"),
        )
        .expect("a request with temperature 0 is served");
        assert_eq!(greedy.sampling_program, "greedy");
        let other = run(0.0, RequestedSampling::none()).expect("another model's sampled defaults");
        assert_ne!(other.sampling_program, "greedy");
        // the request's program is built with the composition's cap
        let parameters = GenerationParameters {
            max_tokens: 4,
            temperature: 1.0,
            top_p: 0.95,
            top_k: 64,
            stop: Vec::new(),
            stop_tokens: Vec::new(),
            seed: 7,
            max_time_seconds: None,
            response_format: tenta_serving::ResponseFormat::Text,
        };
        let transforms = OrderedTransforms::for_request(
            Selection::Greedy,
            &parameters,
            Rc::new(RefCell::new(Vec::new())),
            None,
            30.0,
        )
        .expect("a capped sampled program");
        assert_eq!(transforms.soft_cap(), 30.0);
    }

    /// **A character spelled across two committed tokens comes out of the binary's own wiring.**
    ///
    /// Not a unit test of a buffer: it goes through `serve_through_entry` — the same
    /// `ServingPorts`, the same `ExecutorFlowRuntime`, the same `OrderedTransforms` that
    /// `tenta run` uses — with the device replaced by a script. Three of the five committed tokens
    /// carry part of a character and nothing else, and before this card every one of them refused
    /// the whole request: `evidence/TF-P02-CORRECTNESS/` finding C-1.
    ///
    /// The assertion is on **bytes**. A `String` was always built; the question is whether the
    /// bytes in it are the ones the tokens spell, or a replacement character standing where a
    /// couple of them used to be.
    #[test]
    fn a_character_spelled_across_two_tokens_survives_the_binarys_own_wiring() {
        let (served, _) = serve_over(
            BYTE_LEVEL_SPELLINGS,
            BYTE_LEVEL_END_OF_SEQUENCE,
            vec![0, 1, 2, 3, 4],
            &[0, 1, 2],
            4,
            Selection::Greedy,
            RequestedSampling::none(),
        )
        .expect("a served request whose answer is not ASCII");
        assert_eq!(
            served.answer.committed_tokens(),
            &[0, 1, 2, 3, 4],
            "every fragment token is committed; none of them refuses"
        );
        assert_eq!(
            served.answer.text().as_bytes(),
            "A\u{2014} \u{1F642}".as_bytes(),
            "an em dash and an emoji, each spelled across two tokens: got {:02x?}",
            served.answer.text().as_bytes()
        );
        assert_eq!(
            served.delivered.as_bytes(),
            "A\u{2014} \u{1F642}".as_bytes(),
            "and the transport was handed the same bytes, after the commits that produced them"
        );
        assert!(
            !served.answer.text().contains('\u{FFFD}'),
            "no replacement character is ever produced"
        );
    }

    /// **A run cut in the middle of a character ends its text with U+FFFD** (the owner's decision of 2026-11-20,
    /// superseding the hand-back): `--predict` stops the run after the token spelling `20 f0 9f`; the space is
    /// text and the two emoji bytes end the text as one replacement, the ids exact.
    #[test]
    fn a_run_cut_in_the_middle_of_a_character_ends_as_the_replacement_character() {
        let (served, _) = serve_over(
            BYTE_LEVEL_SPELLINGS,
            BYTE_LEVEL_END_OF_SEQUENCE,
            vec![0, 3, 4],
            &[0, 1, 2],
            1,
            Selection::Greedy,
            RequestedSampling::none(),
        )
        .expect("a run cut mid-character is still a served run");
        assert_eq!(served.answer.committed_tokens(), &[0, 3]);
        assert_eq!(served.answer.text(), "A \u{FFFD}");
    }

    /// The whole of chapter 38.1 happens, and the tokens that come out are the flow's committed
    /// prefix.
    ///
    /// It asserts the trace rather than `Ok(())`: what makes this a request having been served
    /// rather than a function having returned is that the steps are in it.
    #[test]
    fn a_request_travels_the_whole_flow_through_the_entry() {
        let (served, executor) =
            serve(vec![3, 5, 2, 4], &[1, 2, 3, 4], 3, Selection::Greedy).expect("a served request");
        assert_eq!(
            served.answer.committed_tokens(),
            &[3, 5, 2, 4],
            "the committed prefix is what the transforms selected from each row"
        );
        assert_eq!(served.answer.prompt_tokens(), 4);
        assert_eq!(served.answer.generated_tokens(), 4);
        assert_eq!(
            served.delivered, "DFCE",
            "the delivered text is what the committed tokens spell, in order"
        );
        assert!(
            served.answer.commits() >= 5,
            "one commit for the prompt and one per decode step, and there were {}",
            served.answer.commits()
        );
        let steps = served.answer.trace().distinct();
        for expected in [
            tenta_serving::FlowStep::Accept,
            tenta_serving::FlowStep::Validate,
            tenta_serving::FlowStep::PinVersions,
            tenta_serving::FlowStep::ApplyChatTemplate,
            tenta_serving::FlowStep::Tokenize,
            tenta_serving::FlowStep::ChunkedPrefill,
            tenta_serving::FlowStep::CommitPrefillChunk,
            tenta_serving::FlowStep::SampleWithConstraints,
            tenta_serving::FlowStep::RepeatUntilStop,
            tenta_serving::FlowStep::Finalize,
        ] {
            assert!(
                steps.contains(&expected),
                "step {expected:?} is not in the trace"
            );
        }
        // The device really was driven: one prefill span for the prompt, and one decode per
        // generated token after the first.
        let executor = executor.borrow();
        assert_eq!(
            executor.prefilled.len(),
            1,
            "one prefill chunk for four tokens"
        );
        assert_eq!(
            executor.decoded,
            vec![(3, 4), (5, 5), (2, 6)],
            "each decode continues from the token the previous step committed, at the position \
             after the prompt"
        );
    }

    /// **The case an index cannot answer, through the serving entry.**
    ///
    /// `TF-P02-029` showed it on a real device row inside `runtime/backends/amd`: with the winner
    /// suppressed, the committed token is `1551` where the device's argmax is `13`. This is the
    /// same statement one floor up — through `ServingEntry::serve`, over the composition root
    /// `tenta run` uses — and it is what proves the token this binary commits is selected from the
    /// row rather than being a device index in a row's clothes.
    ///
    /// Over the one-hot `StepLogits` this card refused to fabricate, this test cannot pass: the
    /// only finite entry would be the suppressed one, and the flow answers `SuppressedTokenSelected`
    /// instead of a token.
    #[test]
    fn the_committed_token_is_selected_from_the_row_and_is_not_its_peak() {
        let (served, executor) = serve(
            vec![3, 5, 2, 4],
            &[1, 2, 3, 4],
            3,
            Selection::SuppressingTheRowArgmax,
        )
        .expect("a served request");
        let peaks: Vec<u32> = served.row_peaks.iter().map(|(_, peak, _)| *peak).collect();
        assert_eq!(
            peaks,
            vec![3, 5, 2, 4],
            "the rows had the peaks the script wrote"
        );
        assert_eq!(
            served.answer.committed_tokens(),
            &[0, 0, 0, 0],
            "with the peak suppressed the selection is the row's runner-up, which is token zero"
        );
        for (position, peak, _) in &served.row_peaks {
            let committed = served
                .answer
                .committed_tokens()
                .get(usize::try_from(*position).unwrap_or(usize::MAX))
                .copied();
            assert_ne!(
                committed,
                Some(*peak),
                "position {position} committed the row's own peak, so the transforms decided nothing"
            );
        }
        // And the device was continued from the transforms' token, not from its own peak. This is
        // the half a probe inside the backend cannot show: it is about what the *flow* fed back.
        let executor = executor.borrow();
        assert_eq!(
            executor.decoded,
            vec![(0, 4), (0, 5), (0, 6)],
            "the device continues from the committed token, and the committed token is the \
             transforms'"
        );
    }

    /// A greedy run does not move a token, which is why the frozen answers are expected to survive
    /// the entry. The same script, two programs, two different answers.
    #[test]
    fn the_greedy_program_commits_the_rows_own_peak() {
        let (greedy, _) =
            serve(vec![6, 1, 2, 4], &[1, 2], 3, Selection::Greedy).expect("a greedy run");
        let (probed, _) = serve(
            vec![6, 1, 2, 4],
            &[1, 2],
            3,
            Selection::SuppressingTheRowArgmax,
        )
        .expect("a probed run");
        assert_eq!(greedy.answer.committed_tokens(), &[6, 1, 2, 4]);
        assert_ne!(
            greedy.answer.committed_tokens(),
            probed.answer.committed_tokens(),
            "if the two programs answered the same, step 19 would not be deciding anything"
        );
    }

    /// The end-of-sequence token stops the run and is not delivered as text.
    #[test]
    fn the_end_of_sequence_token_stops_the_run_without_being_spelled() {
        let (served, _) = serve(
            vec![1, END_OF_SEQUENCE, 2, 3],
            &[1, 2],
            3,
            Selection::Greedy,
        )
        .expect("a served request");
        assert_eq!(served.answer.committed_tokens(), &[1]);
        assert_eq!(served.delivered, "B");
    }

    #[test]
    fn scheduled_bench_accepts_exact_budget_answer_and_refuses_early_eos() {
        let (budgeted, _) = serve(vec![3, 5, 2, 4], &[1, 2, 3, 4], 3, Selection::Greedy)
            .expect("the exact budget request is served");
        assert_eq!(budgeted.answer.generated_tokens(), 4);
        assert_eq!(budgeted.answer.committed_tokens().len(), 4);
        crate::validate_scheduled_bench_answer(
            3,
            budgeted.answer.generated_tokens(),
            budgeted.answer.committed_tokens().len(),
            budgeted.answer.reused_prefix_tokens(),
            budgeted.answer.stop_reason(),
        )
        .expect("the exact budget answer qualifies for a scheduled pass");

        let (early, _) = serve(
            vec![1, END_OF_SEQUENCE, 2, 3],
            &[1, 2],
            3,
            Selection::Greedy,
        )
        .expect("the early end-of-sequence request is served");
        assert!(
            crate::validate_scheduled_bench_answer(
                3,
                early.answer.generated_tokens(),
                early.answer.committed_tokens().len(),
                early.answer.reused_prefix_tokens(),
                early.answer.stop_reason(),
            )
            .is_err()
        );
    }

    /// A row that is not the vocabulary's width is refused rather than padded or truncated.
    ///
    /// The defect it stops is the one an offset error produces: a row read one token short still
    /// has a largest element, and selecting from it would answer a token from the wrong
    /// distribution.
    #[test]
    fn a_row_of_the_wrong_width_is_refused() {
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::new(vec![3, 5, 2, 4]).expect("a scripted executor"),
        ));
        executor.borrow_mut().answer_a_short_row = true;
        let bag = ports();
        let refused = serve_through_entry(
            &bag,
            Rc::clone(&executor) as tenta_serving::SharedExecutor,
            versions(),
            &PassRuntime::default(),
            tenta_serving::concurrent::BackendRules::UNBATCHED,
            &[1, 2],
            1,
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            None,
            RequestedSampling::none(),
            MaxOutputTokens::default(),
            1,
        )
        .expect_err("a short row is not a distribution over this vocabulary");
        assert!(
            refused
                .to_string()
                .contains("numbers where the vocabulary has"),
            "{refused}"
        );
    }

    /// A prompt token outside the vocabulary is refused at step 5, before anything is reserved.
    #[test]
    fn a_prompt_token_outside_the_vocabulary_is_refused() {
        let refused = serve(vec![3], &[1, 900], 0, Selection::Greedy)
            .expect_err("token 900 is not in an eight-token vocabulary");
        assert!(refused.to_string().contains("prompt token"), "{refused}");
    }

    /// The framing key has a source, a priority and a validation status, like every other value of
    /// chapter 40 — and this reads the one the entry resolved rather than the one that was written.
    #[test]
    fn the_prompt_framing_is_a_configuration_value_with_a_source() {
        let (served, _) =
            serve(vec![3, 5], &[1, 2], 1, Selection::Greedy).expect("a served request");
        let resolved = served
            .answer
            .configuration()
            .iter()
            .find(|value| value.key == ConfigKey::PromptFramingOrdinal)
            .expect("the framing key is in the resolved configuration");
        assert_eq!(resolved.domain, ConfigDomain::Model);
        assert_eq!(
            resolved.value,
            ordinal_of(PromptFraming::NoneAdded),
            "a prompt of token identifiers adds no framing, and the value says so"
        );
        assert!(
            format!("{}", resolved.provenance).contains("--prompt"),
            "the source names where the value came from, and it is `{}`",
            resolved.provenance
        );
    }

    /// A configuration that declares no framing refuses, and the refusal names the key.
    ///
    /// The whole of `routed-out.md` §11 in one assertion: never a guess.
    #[test]
    fn a_configuration_with_no_framing_refuses_rather_than_choosing() {
        let bare = ServingConfiguration::new(
            Hierarchy::of(vec![]),
            Hierarchy::of(vec![]),
            Hierarchy::of(vec![]),
            CapabilityVerifier::new(),
            HardSecurityLimits::new(),
        );
        let refused = PromptFraming::of_configuration(&bare)
            .expect_err("a framing nobody wrote is not a framing");
        assert!(
            refused.to_string().contains("prompt-framing-ordinal"),
            "{refused}"
        );
    }

    /// An ordinal this build has no framing for is a refusal, not the nearer of the two.
    #[test]
    fn an_unknown_framing_ordinal_is_refused() {
        let refused =
            PromptFraming::of_ordinal(9).expect_err("nine is not a framing this build has");
        assert!(refused.to_string().contains("no default"), "{refused}");
        assert_eq!(
            PromptFraming::of_ordinal(0).expect("the first framing"),
            PromptFraming::AsModelDeclares
        );
        assert_eq!(
            PromptFraming::of_ordinal(1).expect("the second framing"),
            PromptFraming::NoneAdded
        );
    }

    /// **A request that asks for a temperature gets one applied.**
    ///
    /// This test replaced `a_parameter_no_stage_can_apply_is_refused`, and the replacement is the
    /// point of the round. That test asserted that a temperature was **refused** — which was
    /// honest about a gap and was still a gap: `crates/serving/src/entry.rs` read
    /// `temperature-milli` and `top-p-milli` out of the configuration hierarchy for every request
    /// and this composition root could apply neither, so `ServingEntry::serve` answered every
    /// request greedily or not at all. The stage now exists, in the core, and the assertion is on
    /// **which stages the program installed** rather than on a refusal.
    ///
    /// Temperature zero installs nothing, and that half is load-bearing: it is what `tenta run` asks
    /// for of a file that declares no sampling and what the three frozen answers of `ADR-0002` were
    /// taken through. Temperature one with nucleus one draws, as any other pair above zero does.
    #[test]
    fn a_request_that_asks_for_a_temperature_gets_a_stage_rather_than_a_refusal() {
        let peaks = Rc::new(RefCell::new(Vec::new()));
        let identity = GenerationParameters {
            max_tokens: 4,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            stop: Vec::new(),
            stop_tokens: Vec::new(),
            seed: 0,
            max_time_seconds: None,
            response_format: tenta_serving::ResponseFormat::Text,
        };
        let greedy = OrderedTransforms::for_request(
            Selection::Greedy,
            &GenerationParameters {
                temperature: 0.0,
                ..identity.clone()
            },
            Rc::clone(&peaks),
            None,
            0.0,
        )
        .expect("temperature zero is the greedy program");
        assert_eq!(greedy.program_name(), "greedy");

        for (field, parameters, stages) in [
            ("temperature one", identity.clone(), 0),
            (
                "temperature",
                GenerationParameters {
                    temperature: 0.5,
                    ..identity.clone()
                },
                1,
            ),
            (
                "top_p",
                GenerationParameters {
                    top_p: 0.9,
                    top_k: 0,
                    ..identity.clone()
                },
                1,
            ),
            (
                "both",
                GenerationParameters {
                    temperature: 0.5,
                    top_p: 0.9,
                    top_k: 0,
                    ..identity.clone()
                },
                2,
            ),
        ] {
            let installed = OrderedTransforms::for_request(
                Selection::Greedy,
                &parameters,
                Rc::clone(&peaks),
                None,
                0.0,
            )
            .unwrap_or_else(|refusal| panic!("{field}: {refusal}"));
            // the default sampler is the device draw (owner decision of 2026-11-10): one definition,
            // no pipeline stage; the host pipeline's stages are pinned in the core's own tests
            assert_eq!(installed.program_name(), "device-sampled", "{field}");
            assert!(installed.sampling.draws(), "{field}");
            let _ = stages;
        }
    }

    /// **A configuration nobody can build is refused, and never quietly answered greedily.**
    ///
    /// The refusal is `tenta-processors`' own and it travels out through the core unchanged. This
    /// is the half of the old test that survives the round: the invariant was never "refuse a
    /// temperature", it was "never read a parameter and drop it".
    #[test]
    fn a_sampling_configuration_this_build_cannot_honour_is_refused() {
        let peaks = Rc::new(RefCell::new(Vec::new()));
        let identity = GenerationParameters {
            max_tokens: 4,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            stop: Vec::new(),
            stop_tokens: Vec::new(),
            seed: 0,
            max_time_seconds: None,
            response_format: tenta_serving::ResponseFormat::Text,
        };
        for (field, parameters) in [
            (
                "temperature",
                GenerationParameters {
                    temperature: -1.0,
                    ..identity.clone()
                },
            ),
            (
                "top_p",
                GenerationParameters {
                    top_p: 1.5,
                    top_k: 0,
                    ..identity.clone()
                },
            ),
        ] {
            let refused = OrderedTransforms::for_request(
                Selection::Greedy,
                &parameters,
                Rc::clone(&peaks),
                None,
                0.0,
            )
            .expect_err("this is not a program any build can run");
            assert!(
                refused.to_string().contains("ordered output transform"),
                "{field}: {refused}"
            );
        }
    }

    /// **End to end: a request that asks for a temperature stops getting the argmax, through
    /// `ServingEntry::serve`.**
    ///
    /// Not a unit test of a sampler. It goes down the path `tenta run` uses — the same
    /// `ServingPorts`, the same `serve_through_entry`, the same `ExecutorFlowRuntime`, the same
    /// `OrderedTransforms` — with the device replaced by a script whose row has its peak `0.078`
    /// clear, which is the narrowest gap in the frozen set. The greedy run commits the script's
    /// peaks; the run that asks for a temperature does not.
    ///
    /// The two runs differ in exactly one thing: the request's `temperature` override. Same
    /// script, same prompt, same predict count, same everything else.
    #[test]
    fn a_request_asking_for_a_temperature_stops_committing_the_rows_peak() {
        let script = vec![3, 5, 2, 4, 1, 6];
        let (greedy, _) = serve(script.clone(), &[1, 2], 5, Selection::Greedy)
            .expect("a greedy run through the entry");
        assert_eq!(greedy.sampling_program, "greedy");
        assert_eq!(
            greedy.answer.committed_tokens(),
            script.as_slice(),
            "the greedy run commits the peak of every row"
        );

        let (sampled, _) = serve_asking(
            script.clone(),
            &[1, 2],
            5,
            RequestedSampling {
                temperature_milli: Some(500),
                top_p_milli: None,
                seed: Some(7),
                response_format: ResponseFormat::Text,
            },
        )
        .expect("a run that asks for a temperature");
        assert_eq!(
            sampled.sampling_program, "device-sampled",
            "the request asked for a temperature and the core has to say it installed one"
        );
        assert_ne!(
            sampled.answer.committed_tokens(),
            script.as_slice(),
            "the request asked for a temperature of one half and still got the argmax of every              row, so the temperature reached nothing: {:?}",
            sampled.answer.committed_tokens()
        );
        // The row peaks are read from the row before any stage ran, so they are the script whatever
        // the selection did. This is what makes the assertion above evidence rather than a
        // coincidence: the argmax was there, and the request was answered with something else.
        let peaks: Vec<u32> = sampled.row_peaks.iter().map(|(_, peak, _)| *peak).collect();
        assert_eq!(
            peaks.first().copied(),
            script.first().copied(),
            "the first row's own peak"
        );
    }

    /// **The same request with the same seed is the same answer, through the entry.**
    ///
    /// Determinism is a property of the served request, not of a function called in isolation, so
    /// it is asserted where a client would see it: two whole passes through
    /// `ServingEntry::serve`, compared on the committed tokens and on the delivered text.
    #[test]
    fn the_same_seed_answers_the_same_request_the_same_way() {
        let run = |seed: u64| -> (Vec<u32>, String) {
            let (served, _) = serve_asking(
                vec![3, 5, 2, 4, 1, 6],
                &[1, 2],
                5,
                RequestedSampling {
                    temperature_milli: Some(500),
                    top_p_milli: Some(900),
                    seed: Some(seed),
                    response_format: ResponseFormat::Text,
                },
            )
            .expect("a sampled run");
            (
                served.answer.committed_tokens().to_vec(),
                served.delivered.clone(),
            )
        };
        assert_eq!(run(7), run(7), "the same seed answered differently");
    }

    /// **A run that names no seed has one of its own, says which, and that number has the same answer again** (nothing is
    /// drafted here); a greedy run says none.
    #[test]
    fn a_run_without_a_seed_draws_by_its_own_and_names_it() {
        let run = |seed: Option<u64>, temperature: u64| {
            let (served, _) = serve_asking(
                vec![3, 5, 2, 4, 1, 6],
                &[1, 2],
                5,
                RequestedSampling {
                    temperature_milli: Some(temperature),
                    top_p_milli: None,
                    seed,
                    response_format: ResponseFormat::Text,
                },
            )
            .expect("a run");
            (
                served.answer.seed(),
                served.answer.committed_tokens().to_vec(),
            )
        };
        let (one, text) = run(None, 1_000);
        let (two, _) = run(None, 1_000);
        assert_ne!(one, two, "two requests share a seed");
        let one = one.expect("a run that draws names its seed");
        assert_eq!(run(Some(one), 1_000), (Some(one), text));
        assert!(one < 1 << 53, "no JSON number holds it");
        assert_eq!(run(None, 0).0, None, "a greedy run draws nothing");
    }

    /// **The default request is greedy and says so.**
    ///
    /// `tenta run` overrides neither key, the configuration hierarchy answers `1000`/`1000`, and
    /// the core installs the greedy program. This is the line the frozen-token control depends on
    /// and it is asserted rather than assumed — `sampling_program` is read out of the value that
    /// actually ran.
    #[test]
    fn the_default_request_installs_the_greedy_program() {
        let (served, _) =
            serve(vec![3, 5, 2, 4], &[1, 2, 3, 4], 3, Selection::Greedy).expect("a default run");
        assert_eq!(served.sampling_program, "greedy");
        assert_eq!(served.answer.committed_tokens(), &[3, 5, 2, 4]);
    }

    /// The probe is off unless it is declared, and a value that is not a declaration is refused.
    ///
    /// This used to be named after the decision and assert only on the two variants, so the arm
    /// that refuses was never called by anything. It calls it now, on every value the environment
    /// can hand it.
    #[test]
    fn the_suppression_probe_is_off_unless_it_is_declared() {
        assert_eq!(Selection::from_declaration(false), Selection::Greedy);
        assert_eq!(
            Selection::from_declaration(true),
            Selection::SuppressingTheRowArgmax
        );
        assert!(!Selection::Greedy.is_probe());
        assert!(Selection::SuppressingTheRowArgmax.is_probe());
        assert_eq!(Selection::Greedy.as_str(), "greedy");
        assert_eq!(
            Selection::SuppressingTheRowArgmax.as_str(),
            "probe-suppress-row-argmax"
        );
    }

    // ---- the composition root's device attestation (TF-P02-038) ------------------------------

    /// The same call as [`serve`], over an executor that attests a card.
    fn serve_attesting(
        device: PhysicalDeviceId,
        script: Vec<u32>,
        prompt: &[usize],
        predict: usize,
    ) -> io::Result<Served> {
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::over(SPELLINGS, END_OF_SEQUENCE, script)
                .expect("a scripted executor")
                .attesting(device),
        ));
        let bag = ports();
        serve_through_entry(
            &bag,
            executor as tenta_serving::SharedExecutor,
            versions(),
            &PassRuntime::default(),
            tenta_serving::concurrent::BackendRules::UNBATCHED,
            prompt,
            predict,
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            None,
            RequestedSampling::none(),
            MaxOutputTokens::default(),
            1,
        )
        .map(|mut served| served.remove(0))
    }

    /// Ten cells' worth of one quantity, taken through this binary's own wiring.
    fn cell_over(device: Option<PhysicalDeviceId>) -> tenta_serving::ServingCell {
        let mut cell = tenta_serving::ServingCell::opened(
            tenta_serving::ServingQuantity::DecodeTokensPerSecond,
            tenta_serving::MetricKind::DecodeTokensPerSecond,
        )
        .expect("the gate's own pair");
        for _ in 0..10 {
            let served = match device {
                Some(card) => serve_attesting(card, vec![0, 1, 2, 3], &[0, 1], 3),
                None => serve(vec![0, 1, 2, 3], &[0, 1], 3, Selection::Greedy).map(|(s, _)| s),
            }
            .expect("a served request");
            cell.trial(&[&served.answer]).expect("a trial");
        }
        cell
    }

    /// **A run with nothing under the entry cannot produce a production cell, and that is the
    /// state this binary was in until 2026-08-25.**
    ///
    /// `ModelStepExecutor::attested_device` defaults to `None`, so an executor that does not
    /// answer attests nothing and `ServingCell::reduce` mints the diagnostic token. This is the
    /// fail-closed direction and it has to keep working after the attesting one was added.
    #[test]
    fn a_run_with_no_device_under_the_entry_is_not_a_production_cell() {
        let (served, _) = serve(vec![0, 1, 2, 3], &[0, 1], 3, Selection::Greedy)
            .expect("a served request over a script");
        assert_eq!(
            served.answer.executing_device(),
            None,
            "a script attests no hardware"
        );
        let reduced = cell_over(None).reduce().expect("a reduction");
        assert_eq!(reduced.measured_path(), "diagnostic-harness");
        assert_eq!(reduced.device(), None);
    }

    /// **And an executor that attests one carries it all the way to the cell.**
    ///
    /// The delegation this binary now depends on, exercised end to end without a device lease:
    /// executor → `ExecutorFlowRuntime::attested_device` → `ServingEntry::serve` reading it after
    /// the steps ran → `ServingAnswer::executing_device` → `ServingCell::reduce` minting the
    /// production token. Every link is the shipped one; only the thing at the bottom is a script.
    #[test]
    fn an_attesting_executor_carries_its_card_to_the_cell() {
        let device = PhysicalDeviceId::new(0x2f2f).expect("a card identity");
        let served =
            serve_attesting(device, vec![0, 1, 2, 3], &[0, 1], 3).expect("a served request");
        assert_eq!(served.answer.executing_device(), Some(device));
        let reduced = cell_over(Some(device)).reduce().expect("a reduction");
        assert_eq!(reduced.measured_path(), "production-serving");
        assert_eq!(reduced.device(), Some(device));
    }

    /// **The entry refuses first, and the server refuses too.**
    ///
    /// `ResidentServing::over` carried the only guard until `TF-P02-055` step six part fourteen,
    /// and a critic showed that guarding the *construction* of an executor cannot cover a caller
    /// who supplies its own: `tenta_serving::ModelStepExecutor` is `pub`, `serve_through_entry` is
    /// `pub`, and `BackendDeclarations` is a plain struct literal built from outside its crate. So
    /// the guard went where the roads converge instead — `ServingEntry::serve` is called from one
    /// place in this crate, and `ConcurrentServing::over` is the only other consumer of an entry.
    ///
    /// **Pinned by position, not only by presence.** A guard below the work it exists to prevent
    /// has already paid for that work: raw block A of
    /// `evidence/TF-P02-055/raw/the-road-refuses-2026-09-06.txt` shows the earlier placement
    /// refusing only after a whole thirty-pass gate cell had run.
    #[test]
    fn the_entry_refuses_before_it_serves() {
        let source = include_str!("serve.rs");
        let code = |body: &str| -> String {
            body.lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let (_, after) = source
            .split_once("\nfn serve_through_entry(")
            .expect("the one road into the entry");
        let body = code(after);
        let first = body
            .lines()
            .skip_while(|line| !line.contains(") -> io::Result<Vec<Served>> {"))
            .nth(1)
            .unwrap_or("");
        assert_eq!(
            first.trim(),
            "crate::admits_a_serving_composition()?;",
            "`serve_through_entry` stopped refusing first. The one call to `ServingEntry::serve` \
             in this crate is below this line, so a command that may not enter would enter and be \
             refused afterwards, or not at all"
        );

        // The server takes an entry rather than one request, and the same rule reaches it.
        // **The one body every constructor reaches** since S7: `bound`, `bound_over` and
        // `bound_with` all delegate here, so this is where the guard has to stand.
        let (_, host) = source
            .split_once("\n    pub fn bound_with_over(")
            .expect("the host is bound somewhere");
        let host = code(
            host.split_once("\n    pub fn ")
                .map_or(host, |(body, _)| body),
        );
        // **Position, not presence — the same rule as the entry above.** It was `contains`, and a
        // critic pointed out that the guard had drifted below `HttpServer::bound`, so the refusal
        // arrived after the socket was listening. The first statement of the body is checked.
        let first = host
            .lines()
            .skip_while(|line| !line.contains(") -> io::Result<Self> {"))
            .nth(1)
            .unwrap_or("");
        assert_eq!(
            first.trim(),
            "crate::admits_a_serving_composition()?;",
            "`ServingHost::bound_with_over` stopped refusing first: a command that may not take one \
             request through the entry may not stand up a server that takes many, and a refusal \
             below `HttpServer::bound` arrives after the port is listening"
        );

        // **The graph road refuses first too** (TF-P02-080 S4d E6): its composition and its one
        // call into the entry open with the same rule.
        for (marker, signature) in [
            (
                "\n    pub fn over(\n        models: Vec<(String, tenta_serving::GraphPinnedVersions)>,",
                ") -> io::Result<Self> {",
            ),
            (
                "\n    pub fn serve(\n        &mut self,\n        request: &ServingRequest,\n        graph: &mut dyn tenta_serving::GraphModel,",
                ") -> io::Result<ServingOutcome> {",
            ),
        ] {
            let (_, body) = source
                .split_once(marker)
                .unwrap_or_else(|| panic!("the graph road `{marker}` is gone"));
            let body = code(body);
            let first = body
                .lines()
                .skip_while(|line| !line.contains(signature))
                .nth(1)
                .unwrap_or("");
            assert_eq!(
                first.trim(),
                "crate::admits_a_serving_composition()?;",
                "the graph road stopped refusing first: `{marker}`"
            );
        }

        // LLVM IR keeps the compiler-resolved monomorphization and its mangled symbol. A source
        // spelling check cannot distinguish aliases, UFCS, or a call emitted by another module.
        audit_serving_entry_llvm();
    }

    fn audit_serving_entry_llvm() {
        let workspace = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let audit_dir = std::env::temp_dir().join(format!(
            "tentaforge-entry-audit-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock should be after the Unix epoch")
                .as_nanos()
        ));
        std::fs::create_dir(&audit_dir).expect("the private compiler audit directory is available");
        let _audit_dir = AuditDirectory(audit_dir.clone());
        let llvm_path = audit_dir.join("tenta.ll");
        let output = std::process::Command::new("cargo")
            .current_dir(&workspace)
            .args([
                "rustc",
                "--manifest-path",
                "runtime/Cargo.toml",
                "-p",
                "tenta",
                "--bin",
                "tenta",
                "--",
                "-C",
                "opt-level=0",
                "-C",
                "debuginfo=0",
            ])
            .arg(format!("--emit=llvm-ir={}", llvm_path.display()))
            .output()
            .expect("cargo rustc should start for the shipped binary audit");
        assert!(
            output.status.success(),
            "cargo rustc failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let llvm = std::fs::read_to_string(&llvm_path).expect("cargo rustc should emit LLVM IR");
        let llvm_lines: Vec<&str> = llvm.lines().collect();
        let method_comment = "; <tenta_serving::entry::ServingEntry>::serve::<";
        let method_lines: Vec<usize> = llvm_lines
            .iter()
            .enumerate()
            .filter(|(_, line)| line.starts_with(method_comment))
            .map(|(line_number, _)| line_number)
            .collect();
        assert!(
            !method_lines.is_empty(),
            "LLVM IR should contain the resolved ServingEntry::serve method"
        );
        // A monomorphization this crate instantiates is defined here; one an upstream crate
        // already instantiated (the graph road's, which `tenta-serving`'s own
        // `HttpServer::accept_graphs` instantiates) is declared here under shared generics. Either
        // way its symbol is what every reference names.
        let targets: Vec<(usize, &str)> = method_lines
            .iter()
            .map(|line| {
                let (definition_line, definition) = llvm_lines
                    .iter()
                    .enumerate()
                    .skip(*line + 1)
                    .find(|(_, line)| {
                        line.starts_with("define internal void @_R")
                            || line.starts_with("declare void @_R")
                    })
                    .expect("the resolved serving method should have a definition");
                let target = definition
                    .strip_prefix("define internal void ")
                    .or_else(|| definition.strip_prefix("declare void "))
                    .and_then(|line| line.split_once('(').map(|(target, _)| target))
                    .expect("the resolved serving method should have a symbol");
                (definition_line, target)
            })
            .collect();
        // **One road, named** (TF-P02-080 S4d E6): the graph road `GraphFront::serve` that `tenta
        // run --tensors` takes. A graph server's HTTP loop reaches the entry inside `tenta-serving`
        // (`HttpServer::serve_receiving`, not generic, S4d2), so it adds no reference here. The text
        // road is no longer a road of its own: `serve_through_entry` seats its requests in the
        // driver `serve` drives (`ConcurrentServing`, which calls the entry's steps inside
        // `tenta-serving`), so no text request in this binary calls `ServingEntry::serve` at all.
        // The road holds exactly one call, and nothing else in the binary references a resolved
        // `ServingEntry::serve`.
        let road = |comment: &str| {
            let start = llvm_lines
                .iter()
                .position(|line| *line == comment)
                .unwrap_or_else(|| panic!("LLVM IR should contain the road `{comment}`"));
            let end = llvm_lines
                .iter()
                .enumerate()
                .skip(start)
                .find(|(_, line)| **line == "}")
                .map(|(line_number, _)| line_number)
                .unwrap_or_else(|| panic!("the road `{comment}` should have a closing brace"));
            (start, end)
        };
        let roads = [road("; <tenta::serve::GraphFront>::serve")];
        let symbol_references: Vec<(usize, &str)> = llvm_lines
            .iter()
            .enumerate()
            .filter(|(line_number, line)| {
                targets.iter().any(|(definition, target)| {
                    line.contains(target) && *line_number != *definition
                })
            })
            .map(|(line_number, line)| (line_number, *line))
            .collect();
        assert_eq!(
            symbol_references.len(),
            roads.len(),
            "the resolved serving symbol has unexpected references: {symbol_references:?}"
        );
        for (start, end) in roads {
            let calls: Vec<&(usize, &str)> = symbol_references
                .iter()
                .filter(|(line, _)| *line > start && *line < end)
                .collect();
            assert_eq!(
                calls.len(),
                1,
                "a road into the entry holds {} resolved serving calls: {calls:?}",
                calls.len()
            );
            let call = calls[0].1;
            assert!(
                call.trim_start().starts_with("invoke ") || call.trim_start().starts_with("call "),
                "the resolved serving reference is not a call: {call}"
            );
        }
    }

    struct AuditDirectory(std::path::PathBuf);

    impl Drop for AuditDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// **This binary ships no executor of its own, and the one it uses answers the attestation.**
    ///
    /// A structural test, for the reason the crate already has others: this seat holds no GPU
    /// lease, so what runs on a card cannot be exercised here.
    ///
    /// **It counted two executors, then one, and now none** (ADR-0034 Stage 3, S8). `DeviceExecutor`
    /// implemented `ModelStepExecutor` in this file and was the second implementation of serving;
    /// it is deleted, and every step this binary takes goes through `tenta-serving`'s own
    /// `AdapterModelStepExecutor` over the plugin ABI. So the count here is zero for shipped code,
    /// and what is asserted beside it is that the executor the binary does use answers the
    /// attestation rather than keeping the trait's `None` default — the state the binary was once
    /// in, which no type error would ever report, because the default compiles.
    ///
    /// **Mutation.** Write a second executor into this file; or let the adapter fall back to the
    /// trait's default attestation: each fails here.
    #[test]
    fn this_binary_ships_no_executor_and_the_one_it_uses_is_attested() {
        let source = include_str!("serve.rs");
        // Shipped code only: the test module below has a scripted executor of its own, and this
        // count is about what the binary ships.
        let (shipped, _) = source
            .split_once("\n#[cfg(test)]\npub(crate) mod tests {")
            .expect("the test module is still the tail of this file");
        assert_eq!(
            shipped.matches("\nimpl ModelStepExecutor for ").count(),
            0,
            "this binary implements the executor port again; the one path steps a model through \
             `tenta-serving`'s adapter over the plugin ABI, and a second implementation here is \
             the second road ADR-0034 Stage 3 deleted"
        );
        // **And the attestation the adapter answers with is one this binary installed.** The
        // adapter reports `None` unless it is given a provider, so both roads that build one hand
        // it [`abi_attestation`] — which mints a fresh attestation per answer and refuses one from
        // a different card. Two roads, one provider, and the count says so.
        let (_, roads) = shipped
            .split_once("fn abi_attestation(")
            .expect("the one attestation provider");
        assert_eq!(
            roads.matches("Some(attestation)").count(),
            2,
            "a road builds the adapter executor without an attestation provider, so every cell \
             taken through it would reduce as a diagnostic harness"
        );
    }

    // ---- the gate cell taken through the serving entry (TF-P02-038) --------------------------

    /// A prompt of the gate matrix's smallest context, spelled in this vocabulary.
    ///
    /// The context is read from the profile rather than written here: the matrix `ADR-0003`
    /// declares is `512 / 4096 / 16384`, `GateResult::admit` refuses anything else, and a test
    /// holding its own `512` would keep passing after the matrix moved.
    fn matrix_prompt() -> Vec<usize> {
        let context = usize::try_from(crate::PROTOCOL.gate_matrix_contexts()[0]).unwrap_or(0);
        (0..context)
            .map(|index| index % (SPELLINGS.len() - 1))
            .collect()
    }

    /// How many rows one pass of a cell asks a script for: the prefill's one, then the
    /// continuation's.
    fn rows_per_pass() -> usize {
        usize::try_from(crate::PROTOCOL.continuation_tokens()).unwrap_or(0) + 1
    }

    /// A script that answers **the same thing on every pass**.
    ///
    /// `ADR-0003`'s one non-statistical collection clause is that every trial answers the same
    /// chosen token and the same sequence, and `ServingCell` checks it by digesting what each pass
    /// committed. A script that walked on across passes would fail that clause, which is the clause
    /// working — so the script repeats with the period of one pass.
    fn cell_script(passes: usize) -> Vec<u32> {
        let rows = rows_per_pass();
        (0..rows * passes)
            .map(|row| u32::try_from((row % rows) % (SPELLINGS.len() - 1)).unwrap_or(0))
            .collect()
    }

    /// The whole of one cell's passes over one resident scripted executor, through the shipped
    /// runner.
    fn resident_cell(device: Option<PhysicalDeviceId>) -> ResidentServing {
        let passes = usize::try_from(
            crate::PROTOCOL
                .minimum_declared_warmup()
                .saturating_add(crate::PROTOCOL.counted_trials()),
        )
        .unwrap_or(0);
        let mut executor = ScriptedExecutor::over(SPELLINGS, END_OF_SEQUENCE, cell_script(passes))
            .expect("a scripted executor");
        if let Some(card) = device {
            executor = executor.attesting(card);
        }
        ResidentServing::over_ports(
            ports(),
            Rc::new(RefCell::new(executor)) as tenta_serving::SharedExecutor,
            versions(),
            HOSTED_WINDOW,
        )
    }

    /// A board that answers both readings the profile requires, at both ends of the cell.
    fn instrumented_board() -> impl FnMut() -> crate::BoardState {
        let mut at_start = true;
        move || {
            let state = crate::BoardState {
                hotspot_celsius: tenta_serving::Recorded::Measured(if at_start { 63 } else { 100 }),
                power: tenta_serving::Recorded::Measured(
                    tenta_serving::PowerMilliwatts::new(if at_start { 299_000 } else { 300_000 })
                        .expect("a board draw"),
                ),
            };
            at_start = false;
            state
        }
    }

    /// **The passes of a gate cell, taken through `ServingEntry::serve`.**
    ///
    /// **Named for what it does, since `TF-P02-055` step six part twelve.** It was
    /// `a_gate_cell_is_taken_through_the_serving_entry`, and it does not take a gate cell: it calls
    /// the collector directly, so it skips the road, the admission, the
    /// `short_of_the_profiles_continuation` refusal and the reporting. A critic named the gap
    /// between the name and the body; the body is right and the name was not.
    ///
    /// What it does check: a road that runs the profile's declared warm-up and then the profile's
    /// counted trials, each a whole request through the entry, and hands the counted ones to a
    /// cell. Everything asserted here is
    /// independent of how fast the host happened to be — the shape of the run, the path the answers
    /// were taken down, the card, the trial count and that nothing was discarded after its value
    /// was known. The variation bound is `ADR-0003`'s and is exercised by the admission test below.
    #[test]
    fn the_profiles_warmup_and_counted_trials_are_collected_through_the_entry() {
        let device = PhysicalDeviceId::new(0x2f2f).expect("a card identity");
        let resident = resident_cell(Some(device));
        let prompt = matrix_prompt();
        let mut shape: Vec<(usize, usize)> = Vec::new();
        let collected = {
            let seen = &mut shape;
            crate::cells::collect_for_test(
                &prompt,
                instrumented_board(),
                |index, prompt, continuation| {
                    seen.push((index, continuation));
                    resident.serve(
                        prompt,
                        continuation,
                        Selection::Greedy,
                        DeclaredFraming::of_token_identifiers(),
                        None,
                    )
                },
            )
            .expect("the profile's warm-up and then its counted trials")
        };
        assert_eq!(
            u32::try_from(shape.len()).expect("a pass count"),
            crate::PROTOCOL
                .minimum_declared_warmup()
                .saturating_add(crate::PROTOCOL.counted_trials()),
            "the run is the profile's warm-up and then the profile's counted trials"
        );
        assert!(
            shape
                .iter()
                .all(|(_, continuation)| u32::try_from(*continuation)
                    == Ok(crate::PROTOCOL.continuation_tokens())),
            "every pass continues for the number of tokens the profile declares: {shape:?}"
        );
        let reduced = collected.decode.reduce().expect("a reduction");
        assert_eq!(reduced.measured_path(), "production-serving");
        assert_eq!(reduced.device(), Some(device));
        assert_eq!(reduced.trials(), crate::PROTOCOL.counted_trials());
        assert_eq!(reduced.discarded_after_the_fact(), 0);
        let observed = collected.prompt_phase.reduce().expect("a reduction");
        assert_eq!(observed.trials(), crate::PROTOCOL.counted_trials());
        assert_eq!(observed.unit(), "tokens/s");
        // **The two cells are the two phases, and they keep their own names.** Both are throughputs
        // in the same unit over the same ten passes, so nothing above this line could tell them
        // apart — and a `pp` cell wearing the gate metric's name is a cell the frozen rule would
        // fold into a geometric mean it is excluded from. The first draft of this test asserted
        // only the unit and the trial count, and the mutation that opened the observation cell on
        // `decode-tokens-per-second` passed it.
        assert_eq!(
            collected.decode.quantity(),
            tenta_serving::ServingQuantity::DecodeTokensPerSecond
        );
        assert_eq!(
            collected.decode.metric(),
            tenta_serving::MetricKind::DecodeTokensPerSecond
        );
        assert_eq!(
            collected.prompt_phase.quantity(),
            tenta_serving::ServingQuantity::PromptTokensPerSecond
        );
        assert_eq!(
            collected.prompt_phase.metric(),
            tenta_serving::MetricKind::PromptTokensPerSecond
        );
        assert_eq!(
            collected.decode.metric().gate_class().to_string(),
            "gate-metric"
        );
        assert_eq!(
            collected.prompt_phase.metric().gate_class().to_string(),
            "pre-plateau-observation"
        );
    }

    /// **And the collected cell reaches a `GateResult` through `ServingCell::admit`.**
    ///
    /// What this can and cannot promise, said plainly: the trials are real host wall clocks over a
    /// script on a shared machine, so their coefficient of variation is not this test's to control.
    /// Every other clause is — the production path, the arithmetic mean, nothing discarded, the
    /// answers agreeing, the counted trials, the declared warm-up, the matrix context and the four
    /// readings `PARITY_GATE_WARM_SENSORS` requires. If admission is refused here it is refused by the
    /// variation bound and by nothing else, which is `ADR-0003` working rather than this road
    /// failing.
    #[test]
    fn a_cell_taken_through_the_entry_reaches_a_gate_result() {
        let device = PhysicalDeviceId::new(0x2f2f).expect("a card identity");
        let resident = resident_cell(Some(device));
        let prompt = matrix_prompt();
        let admitted = crate::serving_gate_cell(
            crate::ServingRoad::taken_by(crate::Command::GateServing)
                .expect("the gate-serving road"),
            tenta_serving::EnvironmentLabel::new("bielik-7b").expect("a canonical label"),
            &prompt,
            fixture_host(),
            instrumented_board(),
            |_, prompt, continuation| {
                resident.serve(
                    prompt,
                    continuation,
                    Selection::Greedy,
                    DeclaredFraming::of_token_identifiers(),
                    None,
                )
            },
        );
        match admitted {
            // The first member is the witness `mod cells` mints, which is what proves this number
            // came through the serving entry and not off the device instrument.
            Ok((taken, cell, observation)) => {
                taken.recorded_as_admitted();
                use tenta_serving::Reported;
                let citation = cell.citation();
                for expected in [
                    "path=production-serving",
                    "answers=checked",
                    "protocol=tentaforge-parity-gate-v2",
                    "metric=decode-tokens-per-second",
                    "warmup=20",
                    "discarded-after-the-fact=0",
                    "context=512",
                    "model=bielik-7b",
                ] {
                    assert!(
                        citation.contains(expected),
                        "{expected} is missing: {citation}"
                    );
                }
                assert_eq!(cell.protocol().profile(), "tentaforge-parity-gate-v2");
                assert_eq!(observation.measured_path(), "production-serving");
            }
            Err(refused) => {
                let message = format!("{refused}");
                assert!(
                    message.contains("variation"),
                    "the only clause a scripted cell may fail on a shared host is the variation \
                     bound, and this was: {message}"
                );
            }
        }
    }

    /// A road with nothing under the entry has no card to account a number against, and says so.
    ///
    /// The fail-closed direction of the same road: `ServingCell` mints the diagnostic token for a
    /// cell whose answers attested nothing, and a record naming a card that never ran the request
    /// is the thing this refusal exists to stop.
    #[test]
    fn a_serving_route_with_nothing_under_the_entry_is_not_a_gate_cell() {
        let resident = resident_cell(None);
        let prompt = matrix_prompt();
        let refused = crate::serving_gate_cell(
            crate::ServingRoad::taken_by(crate::Command::GateServing)
                .expect("the gate-serving road"),
            tenta_serving::EnvironmentLabel::new("bielik-7b").expect("a canonical label"),
            &prompt,
            fixture_host(),
            instrumented_board(),
            |_, prompt, continuation| {
                resident.serve(
                    prompt,
                    continuation,
                    Selection::Greedy,
                    DeclaredFraming::of_token_identifiers(),
                    None,
                )
            },
        )
        .expect_err("a run over no hardware is not a gate cell");
        let message = format!("{refused}");
        assert!(
            message.contains("no device attested") && message.contains("diagnostic-harness"),
            "the refusal names the road the number came off: {message}"
        );
    }

    /// A plain host stamp. The versions are observed provenance and compared with nothing
    /// (ADR-0030).
    fn fixture_host() -> HostEnvironment {
        host_environment_of(Some("6.12.0-fixture"), Some(23), Some(3430))
    }

    /// The stamp read off the machine maps into the record as observed values, whatever they are.
    ///
    /// A moved version is carried, an unreported one is recorded as unavailable and a release
    /// outside the label charset is folded into it; none of them refuses (ADR-0030).
    #[test]
    fn the_host_stamp_maps_into_the_record_as_observed_provenance() {
        let moved = host_environment_of(Some("7.9.1-1-another"), Some(24), Some(3431));
        assert_eq!(
            moved
                .kernel_release()
                .measured()
                .map(EnvironmentLabel::as_str),
            Some("7.9.1-1-another")
        );
        assert_eq!(moved.kfd_ioctl_minor(), Recorded::Measured(24));
        assert_eq!(moved.gpu_firmware(), Recorded::Measured(3431));

        let unreported = host_environment_of(None, None, None);
        assert!(!unreported.kernel_release().is_available());
        assert!(!unreported.gpu_firmware().is_available());
        // **A backend with no KFD (Metal) records the minor as unavailable**, never as zero
        // (TF-P02-077 slice S1).
        assert!(!unreported.kfd_ioctl_minor().is_available());

        let folded = host_environment_of(Some("6.8.0-RC1+"), Some(23), Some(3430));
        assert_eq!(
            folded
                .kernel_release()
                .measured()
                .map(EnvironmentLabel::as_str),
            Some("6.8.0-rc1_")
        );
    }

    /// Comments and the contents of string and character literals, replaced by spaces.
    ///
    /// Spaces rather than removal, so every byte offset still points where it did, and so nothing
    /// joins across a hole: two identifiers separated only by a comment stay two identifiers.
    ///
    /// The rules are `tenta-telemetry`'s `strip_comments_and_literals`, repeated here because that
    /// one is `cfg(test)` and private to its crate. The rule this copy was missing is the last one:
    /// **a `'` opens a character literal only when what follows it says so** — a backslash, or a
    /// closing quote one glyph later. `&'static str` satisfies neither, and reading it as a literal
    /// runs to the next quote anywhere in the file.
    pub(crate) fn stripped_of_comments_and_literals(text: &str) -> String {
        source_without_comments(text, false)
    }

    /// The adapter audit also counts names inside strings. In either mode
    /// a literal cannot open a comment that hides the source after it.
    pub(crate) fn source_without_comments(text: &str, keep_literals: bool) -> String {
        let bytes = text.as_bytes();
        let mut out = vec![b' '; bytes.len()];
        let mut cursor = 0;
        while cursor < bytes.len() {
            let rest = &bytes[cursor..];
            if rest.starts_with(b"//") {
                while cursor < bytes.len() && bytes[cursor] != b'\n' {
                    cursor += 1;
                }
                continue;
            }
            if rest.starts_with(b"/*") {
                // Block comments nest in Rust, so a depth counter rather than a search for `*/`.
                let mut depth = 1;
                cursor += 2;
                while cursor < bytes.len() && depth > 0 {
                    if bytes[cursor..].starts_with(b"/*") {
                        depth += 1;
                        cursor += 2;
                    } else if bytes[cursor..].starts_with(b"*/") {
                        depth -= 1;
                        cursor += 2;
                    } else {
                        cursor += 1;
                    }
                }
                continue;
            }
            let start = cursor;
            // A raw string: `r`, any number of `#`, then a quote; it ends at a quote followed by
            // the same number of `#`, and a backslash inside it is a backslash.
            if bytes[cursor] == b'r' {
                let mut hashes = 0;
                let mut probe = cursor + 1;
                while bytes.get(probe) == Some(&b'#') {
                    hashes += 1;
                    probe += 1;
                }
                if bytes.get(probe) == Some(&b'"') {
                    let terminator = format!("\"{}", "#".repeat(hashes));
                    cursor = probe + 1;
                    while cursor < bytes.len()
                        && !bytes[cursor..].starts_with(terminator.as_bytes())
                    {
                        cursor += 1;
                    }
                    cursor = (cursor + terminator.len()).min(bytes.len());
                    if keep_literals {
                        out[start..cursor].copy_from_slice(&bytes[start..cursor]);
                    }
                    continue;
                }
            }
            if bytes[cursor] == b'"' {
                cursor += 1;
                while cursor < bytes.len() {
                    if bytes[cursor] == b'\\' {
                        cursor += 2;
                        continue;
                    }
                    if bytes[cursor] == b'"' {
                        cursor += 1;
                        break;
                    }
                    cursor += 1;
                }
                if keep_literals {
                    out[start..cursor].copy_from_slice(&bytes[start..cursor]);
                }
                continue;
            }
            // A character literal, told from a lifetime by what follows the quote.
            if bytes[cursor] == b'\'' {
                let escaped = bytes.get(cursor + 1) == Some(&b'\\');
                let plain = bytes.get(cursor + 2) == Some(&b'\'');
                if escaped || plain {
                    cursor += 1;
                    while cursor < bytes.len() {
                        if bytes[cursor] == b'\\' {
                            cursor += 2;
                            continue;
                        }
                        if bytes[cursor] == b'\'' {
                            cursor += 1;
                            break;
                        }
                        cursor += 1;
                    }
                    if keep_literals {
                        out[start..cursor].copy_from_slice(&bytes[start..cursor]);
                    }
                    continue;
                }
            }
            out[cursor] = bytes[cursor];
            cursor += 1;
        }
        // **Not `unwrap_or_default`.** An empty string has balanced braces, no `include`, no `#[`
        // and zero mentions of either door, so every check below it passes on a file that was never
        // read — which is the exact failure the brace check exists to catch, reached by the one
        // route the brace check cannot see. No `.rs` file under `runtime` triggers it today (a
        // byte-level audit of all seven hundred and fifty-eight found none, and every branch here
        // starts and ends on an ASCII byte), so this is a door that is shut rather than one that
        // was open. It is shut because "latent" is a claim about today.
        String::from_utf8(out)
            .expect("stripping a Rust source of its comments and literals leaves valid UTF-8")
    }

    /// How many times `serve.rs` may name `attested_device`. **All seven are code**, because the
    /// sweep runs on the source with comments and literals removed: the free function's
    /// declaration and the call in the composition root, the trait impl's declaration and the call
    /// inside it, the `#[cfg(test)]` scripted executor's own impl, and — since ADR-0034 Stage 3
    /// S3 — the ABI arm of `ResidentServing::over`'s two: the card attested when the adapter
    /// executor is built, and the fresh attestation its provider checks against it for every
    /// answer, which is `DeviceExecutor::attested_device`'s rule in a closure.
    ///
    /// The first version of this note said the five included "the doc references beside them and
    /// the structural tests that pin the shape". Those contribute **zero** — they are comments and
    /// string literals, which is the whole point of stripping. A number whose composition is
    /// described wrongly is a number nobody can check, which is the defect this constant exists
    /// against.
    ///
    /// A number rather than an allowance, so raising it is a deliberate edit and the assertion can
    /// name what it compares against.
    const THIS_FILES_ATTESTED_DEVICE: usize = 7;

    /// How many times `text` names `word` as a whole identifier rather than part of a longer one.
    fn names_word_count(text: &str, word: &str) -> usize {
        let is_part = |glyph: Option<char>| {
            glyph.is_some_and(|glyph| glyph.is_alphanumeric() || glyph == '_')
        };
        text.match_indices(word)
            .filter(|(at, _)| {
                !is_part(text[..*at].chars().next_back())
                    && !is_part(text[at + word.len()..].chars().next())
            })
            .count()
    }

    /// Whether `text` names `word` as a whole identifier rather than as part of a longer one.
    ///
    /// `include` is a word this sweep refuses; `include_str` is a different word and must pass.
    fn names_word(text: &str, word: &str) -> bool {
        let is_part = |glyph: Option<char>| {
            glyph.is_some_and(|glyph| glyph.is_alphanumeric() || glyph == '_')
        };
        text.match_indices(word).any(|(at, _)| {
            !is_part(text[..at].chars().next_back())
                && !is_part(text[at + word.len()..].chars().next())
        })
    }

    /// The one road from this binary to an attestation goes through the backend crate.
    ///
    /// A structural test, and the `gpu_id` mapping it replaces moved into
    /// `tenta_backend_amd::attest` with the mint, where `a_gpu_id_of_zero_is_not_a_hardware_
    /// identity` exercises it. What is left to check here is the shape of the road: `attested_
    /// device` takes no argument, so there is no card for this binary to name.
    ///
    /// **It used to say the type is "one only a backend crate can construct", and that is false** —
    /// `DeviceAttestation::__attested_by_backend_crate` is `pub` and takes the crate name as an
    /// argument, as `core-types/src/attestation.rs` says of itself. Withdrawn here as it was
    /// withdrawn in `mod cells`, because a sentence left standing beside its own correction is
    /// still a sentence somebody will read.
    ///
    /// **It read one file, and the sentence it is named for is about the binary.** A critic wrote a
    /// shipped, unguarded helper in `main.rs` calling `tenta_backend_amd::attest::
    /// attested_primary_device()` — a `pub` function of a crate this binary links unconditionally —
    /// and got a **genuine** attestation of the real card with no road claimed and no guard
    /// consulted. From there the whole cell-to-label path is `pub`, and a process whose recorded
    /// command is `gate` reduced a cell to `path=production-serving`. The probe was end to end.
    ///
    /// Nothing objected, because this test read `serve.rs` and the sweep in `tenta-telemetry` looks
    /// for the *mint* rather than for a caller of the backend's reader. So it reads every source of
    /// this binary now, and the road is one road because no other file of it names the door.
    #[test]
    fn this_binary_has_one_road_to_an_attestation() {
        let source = include_str!("serve.rs");
        // The road takes the backend the command registered (TF-P02-077 slice S1) — which
        // backend's reader answers, never which card: the card is still read, not named.
        assert!(
            source.contains(
                "fn attested_device(\n    backend: crate::backend::Backend,\n) -> \
                 io::Result<tenta_serving::DeviceAttestation> {\n    \
                 crate::backend::attested_primary_device(backend)\n}"
            ),
            "the composition root no longer reads its card from the backend crate"
        );
        // The needle is assembled rather than written, so this assertion does not find itself.
        let mapping = format!("fn physical_device{}", "_of(gpu_id: u32)");
        assert!(
            !source.contains(&mapping),
            "the identity mapping is the backend's, and a second copy here is a second road"
        );

        // **And no other file of this binary names the backend's reader.**
        //
        // Seven rounds of this have been walked around, and the walkarounds are worth listing
        // because each one is a property the sweep did not have: a hard-coded file list (a new
        // file); a truncation at the `#[cfg(test)]` marker (a helper below it); checking only
        // `serve.rs`'s one road (a second door in it); `read_dir` (a module in a subdirectory); a
        // per-line string stripper (a literal continued across lines); no rule for `'"'` (**one
        // char literal hides the rest of the file**); no rule for block comments; a `'` rule with
        // no lifetime test (**`&'static str` opened a literal and blinded most of this file**, and
        // that is the round that also silently switched off the two refusals below it); a
        // `file_name()` allowance (a second `serve.rs` in a subdirectory); and `contains` needles
        // for `#[path` and `include!` (a space inside the attribute, and `use std::include as`).
        //
        // What is left open, and is written down rather than implied: a `pub use … as` **inside**
        // an entitled crate renames the door, and no sweep for a name survives a rename. This is
        // the tree's mechanism for this class — `tenta-telemetry`'s
        // `only_a_backend_crate_attests_an_executing_device` is the same shape, and
        // `attestation.rs` says why it has to be — and it is a convention, not a closure.
        //
        // **This is the sixth copy of "walk the sources and strip the comments" in this tree**, and
        // the fifth that is `cfg(test)` and private to its crate, so none can be reused across the
        // boundary without making a test helper into public API. The stripper below therefore
        // repeats `tenta-telemetry`'s rules rather than calling them, including the lifetime rule
        // it was missing. The full count, and the one copy that is production code, are in
        // `evidence/TF-P02-055/routed-out.md`; that is a real duplicate of a real rule and it wants
        // its own card. Naming it here is not the same as fixing it.
        let door = format!("attested_primary{}", "_device");
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");

        // Every `.rs` under `src`, including the ones inside module directories. A `read_dir` stops
        // at the first level, which a module moved into its own directory walks straight past.
        let mut sources = Vec::new();
        let mut pending = vec![root.clone()];
        while let Some(directory) = pending.pop() {
            for entry in std::fs::read_dir(&directory).expect("a source directory of this binary") {
                let path = entry.expect("a directory entry").path();
                if path.is_dir() {
                    pending.push(path);
                } else if path.extension().and_then(|kind| kind.to_str()) == Some("rs") {
                    sources.push(path);
                }
            }
        }
        sources.sort();

        // **And the file list is rustc's, not this walk's.**
        //
        // Every version of this test decided for itself which files belong to the binary, and every
        // version was walked around on that decision: a hard-coded list, `read_dir`, a truncation,
        // `#[path]`, `include!`. The last walk-around is the one that ends the argument — a critic
        // put the attribute inside a `macro_rules!` `meta` metavariable:
        //
        // ```
        // macro_rules! bring_the_door { ($where:meta) => { #[$where] mod probe_door; }; }
        // bring_the_door!(path = "../probe_door.rs");
        // ```
        //
        // No `#[…path…]` appears anywhere in the file, so a scan of attributes finds nothing, and
        // the module came from outside `src`. The probe compiled, `fmt` and `clippy` were clean,
        // and all eighty-nine tests passed. **No textual rule closes that**, because the text that
        // would have to be refused is assembled by the expansion.
        //
        // So the set of files is taken from the compiler. `current_exe()` is this test binary and
        // the dep-info rustc wrote for it sits beside it under the same stem; its first line names
        // every source that went into this binary. Two things are asserted about it: every `.rs`
        // rustc compiled is under this crate's `src`, and the walk above found exactly those files
        // and no fewer. A module reached by any means — attribute, macro, `include!`, a file the
        // walk skipped — is in that list and is not under `src`, or is under `src` and unswept.
        //
        // A missing dep-info is a failure and not a skip: a check that quietly does not run is the
        // shape this test has been repaired for five times.
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let dep_info = std::env::current_exe()
            .expect("a test binary knows its own path")
            .with_extension("d");
        let recorded = std::fs::read_to_string(&dep_info).unwrap_or_else(|error| {
            panic!(
                "rustc's own list of this binary's sources is unreadable at {}: {error}. Without \
                 it this test is back to deciding for itself which files count, which is the \
                 decision every walk-around has attacked",
                dep_info.display()
            )
        });
        // Cargo writes the workspace-relative paths after the first `: `; the workspace root is two
        // levels above `runtime/tools/tenta`.
        let workspace = manifest
            .parent()
            .and_then(std::path::Path::parent)
            .expect("this crate sits under `runtime/tools`");
        let manifest_file = {
            let named = manifest.join("Cargo.toml");
            named.canonicalize().unwrap_or(named)
        };
        let compiled = recorded
            .lines()
            .next()
            .and_then(|line| line.split_once(": "))
            .map(|(_, rest)| rest)
            .expect("dep-info names the sources after the target")
            .split_whitespace()
            .map(|name| workspace.join(name))
            .map(|path| path.canonicalize().unwrap_or(path))
            // **Everything rustc recorded, minus this crate's own manifest by its exact path.**
            //
            // Two suffix filters have now been walked around here. `.ends_with(".rs")` let
            // `#[path = "../probe_door.inc"]` through, because `#[path]` accepts any file name.
            // `!name.ends_with("Cargo.toml")` let `src/doorCargo.toml` through — a Rust module
            // named so the exclusion swallowed it, invisible to the `.rs`-only directory walk as
            // well, and carrying both doors. A suffix is a spelling; the manifest is one file and
            // it has a path.
            .filter(|path| *path != manifest_file)
            // The staged companion UI executable `build.rs` embeds (`include_bytes!`): build
            // output with one fixed name, not source.
            .filter(|path| {
                path.file_name()
                    .is_none_or(|name| name != "embedded-ui.bin")
            })
            .collect::<std::collections::BTreeSet<_>>();
        assert!(
            !compiled.is_empty(),
            "rustc recorded no Rust source for this binary, so the comparison below is vacuous"
        );
        let swept_set = sources
            .iter()
            .map(|path| path.canonicalize().unwrap_or_else(|_| path.clone()))
            .collect::<std::collections::BTreeSet<_>>();
        let src = root.canonicalize().unwrap_or_else(|_| root.clone());
        let outside = compiled
            .iter()
            .filter(|path| !path.starts_with(&src))
            .collect::<Vec<_>>();
        assert!(
            outside.is_empty(),
            "rustc compiled source into this binary from outside `src`: {outside:#?}. A module \
             reached that way is a module this sweep never reads, and every step from a card \
             identity to `path=production-serving` is public"
        );
        let unswept = compiled.difference(&swept_set).collect::<Vec<_>>();
        assert!(
            unswept.is_empty(),
            "rustc compiled these sources and the walk above did not read them: {unswept:#?}"
        );

        // **What this does not cover, said rather than implied.** Cargo's dep-info for this binary
        // lists **this crate's** compilation inputs — five files — and not a line of
        // `tenta-serving`, `tenta-backend-amd` or any other crate it links. A `pub fn` added to a
        // dependency that hands out a `DeviceAttestation` is compiled into this binary, is not on
        // this list, and is not read by the walk. That road is the shape `tenta-telemetry`'s sweep
        // is for, and its sweep refuses the two mint names rather than the backend's reader, so it
        // does not close this either. Named here because the previous version of this comment
        // claimed the class was closed, and the class that is closed is narrower: **source
        // compiled into `tenta` itself**.

        let mut swept = 0usize;
        for path in &sources {
            // **The name is the path from `src`, not the file name.** `file_name()` gave every
            // `serve.rs` anywhere under the tree the one allowance that belongs to *this*
            // `serve.rs`: a module at `src/probe/serve.rs` was a free door, and it is the kind of
            // door a new module opens by accident rather than by intent.
            let name = path
                .strip_prefix(&root)
                .unwrap_or(path)
                .to_string_lossy()
                .replace('\\', "/");
            let text = std::fs::read_to_string(path).expect("a source of this binary");
            let code = stripped_of_comments_and_literals(&text);

            // **A stripper that eats code makes the sweep pass by seeing nothing.** That is what
            // the previous one did — the `'` branch took `&'static str` for the opening of a char
            // literal and ran to the next quote, blinding most of this file — and nothing
            // objected, because a sweep that reads an empty string finds no offender either.
            //
            // Braces are the check. In Rust with comments and literals removed, `{` and `}`
            // balance: the braces that do not nest are exactly the ones inside literals, and those
            // are gone. A stripper that swallows a region swallows its braces with it, so this
            // fails the moment the sweep goes blind, on any file, without knowing what the file
            // was supposed to contain.
            let mut depth = 0i64;
            let mut lowest = 0i64;
            for glyph in code.bytes() {
                match glyph {
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        lowest = lowest.min(depth);
                    }
                    _ => {}
                }
            }
            assert!(
                depth == 0 && lowest == 0,
                "stripping {name} left {depth} unclosed braces (lowest depth {lowest}), so the \
                 stripper ate code and every check below it is reading a hole rather than a file"
            );

            // **A module the walk cannot see is a module the walk does not defend.** `#[path]`
            // points a module at a file anywhere, and `include!` splices one in; both were used to
            // defeat an earlier version. Neither has a legitimate use in this binary.
            //
            // Both refusals are on the *shape*, not on a spelling. `#[ path = "…" ]` with a space
            // and `#[cfg_attr(test, path = "…")]` walk past a `contains("#[path")`, so every
            // attribute is read with its whitespace collapsed; and `use std::include as bring;`
            // walks past a `contains("include!")`, so the whole word `include` is refused wherever
            // it stands. `include_str!` and `include_bytes!` are different words and unaffected —
            // this test uses one itself.
            let flat = code.split_whitespace().collect::<Vec<_>>().join(" ");
            for at in flat.match_indices("#[").map(|(at, _)| at) {
                let attribute = &flat[at..flat[at..].find(']').map_or(flat.len(), |end| at + end)];
                assert!(
                    !names_word(attribute, "path"),
                    "{name} carries the attribute `{attribute}`, which points a module at a file \
                     this sweep does not read"
                );
            }
            assert!(
                !names_word(&code, "include"),
                "{name} names `include`, which splices in source this sweep does not read, under \
                 that name or under any name it is bound to"
            );

            // **`backend.rs` holds the road now, and `serve.rs` holds the one call to it.**
            //
            // The adapter (`TF-P02-029`, `ADR-0005` §4a) is the only file of this binary that names
            // the backend crate, so the door moved into it: four mentions there, the re-export's
            // signature and its three arms — AMD's reader, Metal's and the native CPU reader.
            // `serve.rs` keeps exactly one — `attested_device`, the road — and every other file
            // keeps zero. Moving a door is not widening it: before this the reader was `pub` in a
            // crate every file could reach directly, and the census was the only thing holding the
            // road to one. It still is, over one more name.
            let allowed = match name.as_str() {
                // Four arms of the reader (AMD, Metal, CPU, and with them the re-export's signature) and the NVIDIA
                // backend's own arm (TF-P02-105): five.
                "backend.rs" => 5,
                "serve.rs" => 1,
                _ => 0,
            };
            let found = code.matches(&door).count();
            assert!(
                found <= allowed,
                "{name} reaches the backend's device reader {found} times, {allowed} allowed. A \
                 genuine attestation obtained outside `serve::attested_device` is a card identity \
                 with no road claimed, and every step from there to `path=production-serving` is \
                 public"
            );

            // **The second door, which this test used to claim did not exist.**
            //
            // `ModelStepExecutor::attested_device` is a method of a `pub` trait returning a
            // genuine `Option<DeviceAttestation>`. A helper anywhere in
            // this binary calling `executor.attested_device()` reproduces part fifteen's probe with
            // **no change to `serve.rs` at all** — a critic built it and this sweep stayed green,
            // because the sweep looked for the backend's reader and this road does not name it.
            //
            // So the executor's own answer is a door too, and it belongs to `serve.rs` alone.
            //
            // **Counted, not a boolean.** The first version allowed `serve.rs` any number of
            // mentions, so a four-line `pub fn card_of(executor) -> Option<DeviceAttestation>`
            // added to this very file handed the executor's genuine attestation to every other
            // file without naming either door.
            let second = format!("attested_{}", "device");
            let mentions = names_word_count(&code, &second);
            let entitled = if name == "serve.rs" {
                THIS_FILES_ATTESTED_DEVICE
            } else {
                0
            };
            assert!(
                mentions <= entitled,
                "{name} names `{second}` {mentions} times, {entitled} allowed. The executor's \
                 attestation is as genuine as the backend's: a helper that reads it hands out a \
                 card identity with no road claimed"
            );
            swept += 1;
        }
        assert!(
            swept >= 5,
            "the sweep read {swept} sources of this binary, so it is not reading the directory"
        );
    }

    // -----------------------------------------------------------------------
    // TF-P02-024 / TF-P02-020: `max-concurrent-requests` means something
    // -----------------------------------------------------------------------

    /// The configured seat count **is** the declared seat count, and nothing keeps them equal by
    /// hand.
    ///
    /// `max-concurrent-requests` printed `value=1` on every `tenta run` since the hierarchy was
    /// written, beside an `ExecutorFlowRuntime` whose slot registry held a separately written `1`.
    /// Two literals agreeing by nobody having touched either is the shape of defect this tree keeps
    /// paying for, and this test is the shape of the repair: one declaration, and every reader
    /// reads it.
    ///
    /// **Mutation.** Put `1` back in place of the `seats` argument in `configuration`: the second
    /// half fails, because the executor this composition holds declares three and the configuration
    /// would print one.
    ///
    /// The second half is the whole reason this test grew. The first half reads the number this
    /// process declared, which in this test binary is always one — so it could not tell a
    /// configuration that *asks* from one that answers `1` unconditionally. A scripted executor
    /// declaring three seats can, and it is also the shape a third engine would arrive in.
    #[test]
    fn the_configured_seat_count_is_the_declared_seat_count() {
        let executor: tenta_serving::SharedExecutor = Rc::new(RefCell::new(
            ScriptedExecutor::new(vec![0])
                .expect("a scripted executor")
                .seating(3),
        ));
        let asked = declared_seats(&executor).expect("the executor's declared seat count");
        assert_eq!(
            asked, 3,
            "the seat count is read off the executor, not the process"
        );
        let seated = configuration(
            DeclaredFraming::of_token_identifiers(),
            asked,
            4096,
            &tenta_serving::DeclaredSampling::default(),
        )
        .expect("a configuration")
        .hardware(ConfigKey::MaxConcurrentRequests)
        .expect("the key is declared at some level");
        assert_eq!(
            seated.value(),
            3,
            "the configuration prints a seat count the executor did not declare"
        );

        let declared = u64::from(
            *declarations_for(1)
                .expect("the backend declaration")
                .concurrency
                .request_slots
                .end(),
        );
        let configuration = configuration(
            DeclaredFraming::of_token_identifiers(),
            declared,
            4096,
            &tenta_serving::DeclaredSampling::default(),
        )
        .expect("a configuration");
        let resolved = configuration
            .hardware(ConfigKey::MaxConcurrentRequests)
            .expect("the key is declared at some level");
        assert_eq!(
            resolved.value(),
            declared,
            "the configuration prints a seat count the backend did not declare"
        );
    }

    #[test]
    fn output_token_limit_is_half_the_window_unless_capped_by_the_operator() {
        let default = MaxOutputTokens::default();
        assert_eq!(default.resolve(262_144).expect("a window"), 131_072);
        assert_eq!(default.resolve(8192).expect("a window"), 4096);
        assert_eq!(default.resolve(1).expect("a window of one token"), 1);
        let capped = MaxOutputTokens::new(1000).expect("a cap");
        assert_eq!(capped.resolve(8192).expect("inside half"), 1000);
        assert_eq!(
            MaxOutputTokens::new(4096)
                .expect("a cap")
                .resolve(8192)
                .expect("exactly half"),
            4096
        );
        let refused = MaxOutputTokens::new(4097)
            .expect("a cap")
            .resolve(8192)
            .expect_err("more than half the window");
        assert_eq!(refused.kind(), io::ErrorKind::InvalidInput);
        assert!(
            refused.to_string().contains("between 1 and 4096"),
            "{refused}"
        );
        assert_eq!(
            MaxOutputTokens::new(0)
                .expect_err("zero is not an output limit")
                .kind(),
            io::ErrorKind::InvalidInput
        );
    }

    #[test]
    fn output_limit_bounds_both_configuration_checks_and_request_overrides() {
        let default = configuration(
            DeclaredFraming::of_token_identifiers(),
            1,
            4096,
            &tenta_serving::DeclaredSampling::default(),
        )
        .expect("the default serving configuration");
        assert_eq!(default.verifier().bound(ConfigKey::MaxTokens), Some(4096));
        assert_eq!(default.limits().bound(ConfigKey::MaxTokens), Some(4096));

        let raised = configuration(
            DeclaredFraming::of_token_identifiers(),
            1,
            8192,
            &tenta_serving::DeclaredSampling::default(),
        )
        .expect("the explicitly bounded configuration");
        assert_eq!(raised.verifier().bound(ConfigKey::MaxTokens), Some(8192));
        assert_eq!(raised.limits().bound(ConfigKey::MaxTokens), Some(8192));
        assert_eq!(
            raised
                .with_request_overrides(&[(ConfigKey::MaxTokens, 8192)])
                .expect("the request level seals")
                .model(ConfigKey::MaxTokens)
                .expect("the declared maximum is admitted")
                .value(),
            8192
        );
        assert!(matches!(
            raised
                .with_request_overrides(&[(ConfigKey::MaxTokens, 8193)])
                .expect("the request level seals")
                .model(ConfigKey::MaxTokens)
                .expect_err("a request cannot cross the output policy"),
            ServingRefusal::OverrideExceedsCapability {
                key: "max-tokens",
                requested: 8193,
                admitted: 8192,
                ..
            }
        ));
    }

    /// The key that used to print `status=unchecked` is now checked against both bounds.
    ///
    /// `ValidationStatus::Unchecked` was the *true* answer while nothing bounded this key — the
    /// round that introduced the four-state enum said so, and refused to call it verified. What
    /// changed is not the reporting: a capability now bounds it, from the backend's own
    /// declaration, and a hard limit bounds it whatever the backend says.
    ///
    /// **Mutation.** Remove the `.admits(ConfigKey::MaxConcurrentRequests, ..)` line from the
    /// verifier: the status drops to `VerifiedAgainstLimits` and this test names it. Remove the
    /// `.at_most(..)` line as well and it drops to `Unchecked`, which is where this key started.
    #[test]
    fn the_concurrency_key_is_no_longer_unchecked() {
        let configuration = configuration(
            DeclaredFraming::of_token_identifiers(),
            1,
            4096,
            &tenta_serving::DeclaredSampling::default(),
        )
        .expect("a configuration");
        let resolved = configuration
            .hardware(ConfigKey::MaxConcurrentRequests)
            .expect("the key is declared at some level");
        assert_eq!(
            resolved.validation(),
            tenta_serving::ValidationStatus::VerifiedAgainstCapabilitiesAndLimits,
            "the seat count is bounded by what the device admits and by what this deployment allows"
        );
        assert!(
            resolved.validation().is_checked(),
            "a value nothing bounds must not report itself as checked, and one both bound must not \
             report itself as unchecked"
        );
    }

    // -----------------------------------------------------------------------
    // TF-P02-024 / ADR-0007: a `source=` this binary cannot produce the evidence for
    // -----------------------------------------------------------------------

    /// The workspace directory the crate with this package name lives in.
    ///
    /// Read out of the manifests rather than guessed from the name: `tenta-backend-amd` lives in
    /// `backends/amd`, and any rule that derived one from the other would be a second, private
    /// copy of the workspace layout.
    fn member_directory_of(package: &str) -> Option<std::path::PathBuf> {
        let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let workspace = std::fs::read_to_string(runtime.join("Cargo.toml")).ok()?;
        for line in workspace.lines() {
            let trimmed = line.trim().trim_end_matches(',').trim_matches('"');
            if trimmed.is_empty() || trimmed.contains('=') || trimmed.starts_with('[') {
                continue;
            }
            let candidate = runtime.join(trimmed);
            let Ok(manifest) = std::fs::read_to_string(candidate.join("Cargo.toml")) else {
                continue;
            };
            if manifest
                .lines()
                .any(|entry| entry.trim() == format!("name = \"{package}\""))
            {
                return Some(candidate);
            }
        }
        None
    }

    /// Every `source=` line this binary prints, checked against the artefact it names.
    ///
    /// **The defect this closes was never that somebody wrote the wrong word once.** It was that
    /// nothing in the tree could tell that the word was wrong: `prefill-chunk-tokens` printed
    /// `source=autotune record the gfx1201 chunk grid, CHUNK_TOKENS` for a `pub const usize = 256`
    /// in a crate this binary links, in a build whose manifest closure contains no autotuning crate
    /// at all, and every gate was green. A `source=` field is a claim about the world outside the
    /// process; a claim nothing can check is a claim nothing constrains.
    ///
    /// So `ConfigProvenance::evidence` says, per variant, what a reader must be able to find, and
    /// this walks the shipped composition and finds it — or fails naming the line and the artefact.
    /// `ProvenanceEvidence` is deliberately not `#[non_exhaustive]`, so a variant added to the
    /// vocabulary later stops this match from compiling until somebody decides what would make the
    /// new word true.
    ///
    /// **Mutation 1.** Restore `ConfigProvenance::ValidatedAutotune { record: "the gfx1201 chunk
    /// grid, CHUNK_TOKENS" }` on `PrefillChunkTokens`. The `AutotuneRecord` arm fails, naming the
    /// missing dependency: no crate in this binary's manifest closure reads autotuning records, so
    /// no record was read.
    ///
    /// **Mutation 2.** Keep the new variant but misname the symbol —
    /// `"crate::backend::CHUNK_TOKENS_MEASURED"`. The `CompiledConstant` arm
    /// resolves the path to `runtime/backends/amd/src/kernels/chunk.rs`, does not find the
    /// declaration and fails.
    ///
    /// **Mutation 3.** Restore `ConfigProvenance::Environment { variable: "--prompt (token
    /// identifiers)" }` on `PromptFramingOrdinal`. The `EnvironmentVariable` arm asks the process
    /// for that variable, does not get it, and fails.
    #[test]
    fn every_provenance_this_binary_prints_is_one_it_can_produce_the_evidence_for() {
        let repository = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let composition = include_str!("serve.rs");
        let parser = include_str!("main.rs");
        let configuration = configuration(
            DeclaredFraming::of_token_identifiers(),
            1,
            4096,
            &tenta_serving::DeclaredSampling::default(),
        )
        .expect("a configuration");
        let mut checked = 0usize;
        for value in configuration.snapshot() {
            let line = value.citation();
            match value.provenance.evidence() {
                // The source that produced this binary is the evidence, and it is in the diff of
                // whoever wrote it. There is no artefact to go looking for.
                tenta_serving::ProvenanceEvidence::InThisBuild
                | tenta_serving::ProvenanceEvidence::TheRequestItself => {}
                tenta_serving::ProvenanceEvidence::CompiledConstant(symbol) => {
                    let mut segments: Vec<&str> = symbol.split("::").collect();
                    let name = segments.pop().unwrap_or_default();
                    let crate_name = if segments.is_empty() {
                        String::new()
                    } else {
                        segments.remove(0).replace('_', "-")
                    };
                    let directory = member_directory_of(&crate_name).unwrap_or_else(|| {
                        panic!("{line}: no workspace member is named {crate_name}")
                    });
                    let module = directory.join("src").join(segments.join("/"));
                    let file = [module.with_extension("rs"), module.join("mod.rs")]
                        .into_iter()
                        .find(|candidate| candidate.exists())
                        .unwrap_or_else(|| panic!("{line}: {symbol} names no module in this tree"));
                    let text = std::fs::read_to_string(&file)
                        .unwrap_or_else(|error| panic!("{line}: {file:?}: {error}"));
                    assert!(
                        text.contains(&format!("const {name}")),
                        "{line}: {file:?} declares no constant named {name}"
                    );
                    checked += 1;
                }
                tenta_serving::ProvenanceEvidence::DeviceCapability(capability) => {
                    // The needle is assembled from the claim, so the claim's own string literal —
                    // which spells the field with `::` — cannot satisfy it.
                    let field = capability.rsplit("::").next().unwrap_or(capability);
                    assert!(
                        composition.contains(&format!(".{field}")),
                        "{line}: this composition root reads no field named {field}, so it read no \
                         declaration"
                    );
                    checked += 1;
                }
                tenta_serving::ProvenanceEvidence::File(path) => {
                    let candidate = repository.join(path);
                    assert!(
                        std::path::Path::new(path).exists() || candidate.exists(),
                        "{line}: there is no file at {path}"
                    );
                    checked += 1;
                }
                tenta_serving::ProvenanceEvidence::EnvironmentVariable(variable) => {
                    assert!(
                        std::env::var_os(variable).is_some(),
                        "{line}: this process has no environment variable named {variable}, so \
                         nothing read one"
                    );
                    checked += 1;
                }
                tenta_serving::ProvenanceEvidence::CommandLineArgument(argument) => {
                    assert!(
                        crate::help::reference().contains(argument),
                        "{line}: {argument} is not an argument this binary documents"
                    );
                    assert!(
                        parser.contains(&format!("\"{argument}\" =>")),
                        "{line}: {argument} is not an argument this binary parses"
                    );
                    checked += 1;
                }
                tenta_serving::ProvenanceEvidence::AutotuneRecord(record) => {
                    panic!(
                        "{line}: this claims the validated autotuning record {record:?}, and no \
                         crate in this binary's manifest closure reads autotuning records at all. \
                         A value written into the build is a compiled constant and a number the \
                         device stated is a device declaration; neither is a measurement. If \
                         autotuning is wired in, this arm is where the new evidence goes."
                    );
                }
                tenta_serving::ProvenanceEvidence::TenantPolicyVersion(version) => {
                    panic!(
                        "{line}: this claims tenant policy record v{version}, and this binary has \
                         no policy store to have read one out of"
                    );
                }
                tenta_serving::ProvenanceEvidence::AdaptationTrigger(trigger) => {
                    panic!(
                        "{line}: this claims a bounded runtime adaptation triggered by {trigger}, \
                         and this binary makes none"
                    );
                }
            }
        }
        assert!(
            checked >= 3,
            "the composition stopped naming any artefact outside the build, which is either a \
             change nobody described or this walk reading the wrong configuration"
        );
    }

    /// This binary's manifest closure contains no autotuning crate, which is why no line may claim
    /// one.
    ///
    /// Written beside the walk rather than inside it: the walk's `AutotuneRecord` arm refuses on
    /// the grounds that nothing here reads a record, and that ground is a fact about two manifests
    /// which somebody could change without touching the walk. If autotuning is ever wired in, this
    /// test is the one that fails first and says so.
    ///
    /// **Mutation.** Add `tenta-autotune = { path = "../../crates/autotune" }` to
    /// `runtime/tools/tenta/Cargo.toml`: this test fails and names the file, which is the moment
    /// the `AutotuneRecord` arm above has to be given a real check instead of a refusal.
    #[test]
    fn no_crate_this_binary_links_reads_an_autotuning_record() {
        let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for manifest in ["tools/tenta/Cargo.toml", "crates/serving/Cargo.toml"] {
            let text = std::fs::read_to_string(runtime.join(manifest))
                .unwrap_or_else(|error| panic!("{manifest}: {error}"));
            assert!(
                !text.contains("tenta-autotune"),
                "{manifest} declares tenta-autotune: the configuration report may now claim a \
                 validated autotune record, and the walk that refuses one has to be taught what \
                 evidence to demand instead"
            );
        }
    }

    /// The configured prefill chunk **is** the kernels' prefill chunk, with no second number.
    ///
    /// The twin of `the_configured_seat_count_is_the_declared_seat_count`, and the reason the
    /// `.unwrap_or(64)` had to go rather than be moved: the hierarchy declared the chunk width and
    /// the capability verifier bounded it with the *same* fallible expression, so a conversion that
    /// failed would have written `64` into both, the value would have passed its own bound, and the
    /// report would have printed a number the gfx1201 kernels have no code for under a label
    /// naming the gfx1201 chunk grid. There is now one constant and no fallback.
    ///
    /// **Mutation.** Write `64` in place of `chunk_tokens_per_prefill_chunk()` at either the declared
    /// value or the `admits` bound: this test names the pair that stopped agreeing.
    #[test]
    fn the_configured_prefill_chunk_is_the_kernel_prefill_chunk() {
        let configuration = configuration(
            DeclaredFraming::of_token_identifiers(),
            1,
            4096,
            &tenta_serving::DeclaredSampling::default(),
        )
        .expect("a configuration");
        let resolved = configuration
            .hardware(ConfigKey::PrefillChunkTokens)
            .expect("the key is declared at some level");
        assert_eq!(
            u64::try_from(CHUNK_TOKENS).expect("the chunk width fits a u64"),
            resolved.value(),
            "the configuration prints a prefill chunk the gfx1201 kernels were not built for"
        );
        assert_eq!(
            configuration
                .verifier()
                .bound(ConfigKey::PrefillChunkTokens),
            Some(resolved.value()),
            "the bound and the value stopped being the same constant"
        );
    }

    /// A chunk wider than the kernels have code for is refused, from a level that could write one.
    ///
    /// Without this, `status=verified against capabilities` on `prefill-chunk-tokens` would be a
    /// true sentence about a comparison that cannot fail: the declared value and the bound are one
    /// constant. What makes the bound a bound is the five hardware levels above
    /// `global runtime defaults` — a device profile, a vendor file, an autotune record — any of
    /// which may write a wider chunk, and this crosses it from one of them.
    ///
    /// **Mutation.** Delete `.admits(ConfigKey::PrefillChunkTokens, ..)` from the verifier: the
    /// wider chunk resolves instead of being refused and this test names it.
    #[test]
    fn a_prefill_chunk_wider_than_the_kernels_is_refused() {
        let configuration = configuration(
            DeclaredFraming::of_token_identifiers(),
            1,
            4096,
            &tenta_serving::DeclaredSampling::default(),
        )
        .expect("a configuration");
        let wider = tenta_serving::Hierarchy::of(vec![
            tenta_serving::LevelDraft::at(tenta_serving::HardwareLevel::GlobalRuntimeDefaults)
                .set(
                    ConfigKey::PrefillChunkTokens,
                    chunk_tokens_per_prefill_chunk(),
                    ConfigProvenance::CompiledDefault,
                )
                .seal()
                .expect("a sealed level"),
            tenta_serving::LevelDraft::at(tenta_serving::HardwareLevel::ValidatedAutotuneData)
                .set(
                    ConfigKey::PrefillChunkTokens,
                    chunk_tokens_per_prefill_chunk().saturating_mul(2),
                    ConfigProvenance::ValidatedAutotune {
                        record: "a record that says the kernels are twice as wide".to_owned(),
                    },
                )
                .seal()
                .expect("a sealed level"),
        ]);
        let refusal = wider
            .resolve(
                ConfigKey::PrefillChunkTokens,
                configuration.verifier(),
                configuration.limits(),
            )
            .expect_err("a chunk the kernels have no code for is not admitted");
        assert!(
            refusal.to_string().contains("prefill-chunk-tokens"),
            "the refusal names the key it refused: {refusal}"
        );
    }

    /// The declaration says exactly what the workspace this composition is over was cut for.
    ///
    /// **One number, and no process-wide one** (S7). `declarations_for` is the one body every
    /// caller hands its own seat count to, and `ConcurrentServing` seats against exactly this.
    ///
    /// **The other half of this claim moved out of this binary** (ADR-0034 Stage 3, S8). "Is this
    /// slot inside what was declared?" was `seat_of` here, beside the deleted `DeviceExecutor`;
    /// the executor this binary ships is `tenta-serving`'s adapter and the check is its
    /// `validate_slot`, refusing with the same `ConcurrencyNotDeclared` and tested there
    /// (`a_second_seat_is_refused_by_a_backend_that_declared_one`). One rule, one home.
    ///
    /// **Mutation.** Declare a constant seat count rather than the one the caller was cut for, or
    /// let a declaration that contradicts itself through: this fails.
    #[test]
    fn the_declaration_is_the_seat_count_the_workspace_was_cut_for() {
        for seats in [1_u32, 2, 4] {
            let declared = declarations_for(seats).expect("the backend declaration");
            assert_eq!(
                *declared.concurrency.request_slots.end(),
                seats,
                "the declaration must be the seat count the workspace it is over was cut for"
            );
            assert!(
                declared.concurrency.inconsistencies().is_empty(),
                "a declaration that contradicts itself is refused before it is believed"
            );
        }
    }

    /// **Nothing in the three flags is clamped into range.**
    ///
    /// A temperature below zero or past HTTP's ceiling, a mass outside the interval a nucleus lives in, and a seed
    /// on a run that draws nothing: each is a refusal naming the flag and what is wrong with it.
    /// The alternative — moving the value quietly to the nearest legal one — answers a question
    /// nobody put, and the run would report the answer as if it were to the question asked.
    #[test]
    fn a_value_that_is_not_one_is_refused_and_not_clamped() {
        for (temperature, top_p, seed, wanted) in [
            (Some("2.5"), None, None, "has to be within [0, 2]"),
            (Some("-0.5"), None, None, "it is negative"),
            (Some("-1"), None, None, "it is negative"),
            (None, Some("0"), None, "is not a nucleus mass"),
            (None, Some("1.001"), None, "is not a nucleus mass"),
            (None, Some("2"), None, "is not a nucleus mass"),
            (None, Some("-0.5"), None, "it is negative"),
            (None, None, Some("7"), "--seed on its own is refused"),
            (Some("0.7"), None, Some("-1"), "is not a seed"),
            (Some("0.7"), None, Some("many"), "is not a seed"),
        ] {
            let refused = RequestedSampling::declared(temperature, top_p, seed, None)
                .expect_err("a value that is not a temperature, a mass or a seed was accepted");
            assert_eq!(
                refused.kind(),
                io::ErrorKind::InvalidInput,
                "{temperature:?}/{top_p:?}/{seed:?}"
            );
            assert!(
                refused.to_string().contains(wanted),
                "{temperature:?}/{top_p:?}/{seed:?} was refused without saying why: {refused}"
            );
        }
    }

    /// **`--temperature` and HTTP's `temperature` carry one value the same way** (the coordinator's ruling of
    /// 2026-12-20): the CLI's words arrive as the thousandths HTTP's own function makes of the same number
    /// (`tenta_serving::wire::temperature_milli`, which `wire`'s `a_chat_temperature_is_read_by_the_one_definition`
    /// holds to the chat body's reading): zero is the greedy pick on both roads, and HTTP's ceiling refuses the CLI's
    /// value too.
    #[test]
    fn the_command_line_and_http_read_a_temperature_alike() {
        for (word, number) in [
            ("0", 0.0),
            ("0.000", 0.0),
            ("0.7", 0.7),
            ("1", 1.0),
            ("2", 2.0),
        ] {
            let cli = RequestedSampling::declared(Some(word), None, None, None)
                .unwrap_or_else(|error| panic!("--temperature {word} was refused: {error}"));
            let http = tenta_serving::wire::temperature_milli(number)
                .unwrap_or_else(|refusal| panic!("temperature {number} was refused: {refusal}"));
            assert_eq!(
                cli.temperature_milli,
                Some(http),
                "--temperature {word} against temperature {number}"
            );
        }
        assert_eq!(
            RequestedSampling::declared(Some("0"), None, None, None)
                .expect("zero")
                .temperature_milli,
            Some(0)
        );
        let past = RequestedSampling::declared(Some("2.001"), None, None, None)
            .expect_err("past HTTP's ceiling");
        assert!(past.to_string().contains("--temperature 2.001"), "{past}");
        assert!(tenta_serving::wire::temperature_milli(2.001).is_err());
    }

    /// **A value the thousandths cannot carry is refused, not rounded to one they can.**
    ///
    /// The configuration hierarchy carries both numbers in thousandths. `0.7005` sits exactly
    /// between two of them, and a build that picked one would run a request the operator did not
    /// write and print the number they did. The exact readings beside it are the other half of the
    /// claim: `0.7` is `700` and not `699` — which is what an `f64` multiplication makes of it,
    /// because `0.7_f64 * 1000.0` is not `700.0`.
    #[test]
    fn a_value_the_thousandths_cannot_carry_is_refused_and_not_rounded() {
        for word in [
            "0.7005", "1.0001", "0.12345", "1e-3", "+1.0", "", "abc", "1.2.3",
        ] {
            let refused = RequestedSampling::declared(Some(word), None, None, None)
                .expect_err("a value the scale cannot carry was accepted");
            assert_eq!(refused.kind(), io::ErrorKind::InvalidInput, "{word}");
        }
        for (word, milli) in [
            ("0.7", 700_u64),
            ("0.001", 1),
            ("1", 1_000),
            ("1.0", 1_000),
            ("2", 2_000),
            (".5", 500),
            ("0.900", 900),
        ] {
            let asked = RequestedSampling::declared(Some(word), None, None, None)
                .unwrap_or_else(|error| panic!("{word} was refused: {error}"));
            assert_eq!(
                asked.temperature_milli,
                Some(milli),
                "--temperature {word} did not arrive as {milli} thousandths"
            );
        }
        assert_eq!(
            RequestedSampling::declared(None, Some("0.9"), None, None)
                .expect("a nucleus mass of nine tenths")
                .top_p_milli,
            Some(900)
        );
    }

    /// **A one-shot command that names no sampling, of a model whose file declares none, sends temperature zero**, so
    /// `run`, `bench` and `gate` stay greedy there whatever a server answers a request that names nothing; a file's
    /// temperature, a nucleus or a bound is left to answer, and a written temperature is sent as written.
    ///
    /// **Mutation.** Send zero beside a file that declares a temperature, or nothing where nobody named one: the row
    /// differs.
    #[test]
    fn a_one_shot_command_sends_temperature_zero_where_nobody_names_a_sampling() {
        let file = |temperature, top_p, top_k| tenta_serving::DeclaredSampling {
            temperature,
            top_p,
            top_k,
            ..tenta_serving::DeclaredSampling::default()
        };
        let none = file(None, None, None);
        for (temperature, top_p, declared, want) in [
            (None, None, none, Some(0)),
            (None, Some("1"), none, Some(0)),
            (None, Some("0.9"), none, None),
            (Some("1"), None, none, Some(1000)),
            (Some("0"), None, none, Some(0)),
            (None, None, file(Some(1.0), None, None), None),
            (None, None, file(None, Some(0.95), None), None),
            (None, None, file(None, None, Some(20)), None),
            (None, None, file(Some(9.0), Some(0.0), Some(0)), Some(0)),
            (
                Some("0"),
                None,
                file(Some(1.0), Some(0.95), Some(20)),
                Some(0),
            ),
        ] {
            assert_eq!(
                RequestedSampling::declared(temperature, top_p, None, None)
                    .expect("a legal pair")
                    .temperature_of(&declared),
                want,
                "--temperature {temperature:?} --top-p {top_p:?} over {declared:?}"
            );
        }
    }

    /// **With none of the three flags written, the request is the one this binary has always
    /// made.**
    ///
    /// This is the line the frozen-token control stands on. `RequestedSampling::none()` overrides
    /// neither key, the command sends temperature zero for a file that declares no sampling and the
    /// core installs the greedy program — and a run over the scripted executor commits the script's own peaks,
    /// which is the argmax the three frozen answers of `ADR-0002` were taken with.
    #[test]
    fn no_flags_is_the_request_this_binary_has_always_made() {
        assert_eq!(
            RequestedSampling::declared(None, None, None, None).expect("no flags is not a refusal"),
            RequestedSampling::none()
        );
        let script = vec![3, 5, 2, 4, 1, 6];
        let (served, _) = serve_over(
            SPELLINGS,
            END_OF_SEQUENCE,
            script.clone(),
            &[1, 2],
            5,
            Selection::Greedy,
            RequestedSampling::declared(None, None, None, None).expect("no flags"),
        )
        .expect("a run with no flags");
        assert_eq!(served.sampling_program, "greedy");
        assert_eq!(
            served.answer.committed_tokens(),
            script.as_slice(),
            "a run with no flags stopped committing the row's peak"
        );
    }

    /// **End to end, from the words of a command line: a temperature changes the answer, and the
    /// seed repeats it.**
    ///
    /// The whole point of the three flags, proved by running them rather than by asserting that a
    /// call returned `Ok`. Every value here goes through `RequestedSampling::declared` — the same
    /// call `tenta run` makes on the strings the shell hands it — and then through
    /// `serve_through_entry`, the same `ServingPorts`, `ExecutorFlowRuntime` and
    /// `OrderedTransforms` a run uses, with the device replaced by a script whose row has its peak
    /// `0.078` clear.
    ///
    /// Three claims, and the third is what makes the second mean anything:
    ///
    /// 1. `--temperature 0.5 --top-p 0.9` stops the run committing the argmax the greedy run
    ///    commits;
    /// 2. the same three words twice commit the same tokens and deliver the same bytes;
    /// 3. **a different `--seed` commits different tokens** — without which claim 2 would be
    ///    satisfied by a build that ignored the seed entirely.
    #[test]
    fn a_temperature_asked_for_on_the_command_line_changes_the_answer_and_the_seed_repeats_it() {
        let script = vec![3, 5, 2, 4, 1, 6];
        let run = |seed: &str| -> (Vec<u32>, String, &'static str) {
            let asked = RequestedSampling::declared(Some("0.5"), Some("0.9"), Some(seed), None)
                .unwrap_or_else(|error| panic!("--seed {seed} was refused: {error}"));
            let (served, _) = serve_over(
                SPELLINGS,
                END_OF_SEQUENCE,
                script.clone(),
                &[1, 2],
                5,
                Selection::Greedy,
                asked,
            )
            .expect("a run that asks for a temperature");
            (
                served.answer.committed_tokens().to_vec(),
                served.delivered.clone(),
                served.sampling_program,
            )
        };

        let (greedy, _) = serve(script.clone(), &[1, 2], 5, Selection::Greedy)
            .expect("the same run with no flags");
        assert_eq!(greedy.answer.committed_tokens(), script.as_slice());

        let (tokens, delivered, program) = run("7");
        assert_eq!(
            program, "device-sampled",
            "the command line asked for a temperature and the core installed the greedy program"
        );
        assert_ne!(
            tokens.as_slice(),
            script.as_slice(),
            "--temperature 0.5 --top-p 0.9 still committed the argmax of every row, so the flag \
             reached nothing: {tokens:?}"
        );

        assert_eq!(
            run("7"),
            (tokens.clone(), delivered, program),
            "the same seed answered the same request differently"
        );

        let (other, _, _) = run("8");
        assert_ne!(
            other, tokens,
            "--seed 8 committed exactly what --seed 7 committed, so the seed reaches nothing: \
             {other:?}"
        );
    }

    // -----------------------------------------------------------------------
    // The binary as a server
    // -----------------------------------------------------------------------

    /// The context window a hosted test declares, which is what `--positions` declares in a run.
    const HOSTED_WINDOW: usize = 64;

    /// **`run`, `bench` and `serve` answer the same bytes for the same greedy prompt.**
    ///
    /// The three are one composition and one driver: `run` is `serve_asking`, `bench` is
    /// `serve_clients` (every pass, any number of clients seated at once), and `serve` in process is
    /// the host's `serve_prompt` over a `ServingHost` — the call the agreement harness makes and the
    /// socket's round makes after reading. The executor answers by a rule of the sequence, so every
    /// seat of every interleaving must commit what a request alone commits, token for token and
    /// byte for byte.
    ///
    /// **Mutation.** Give `run` or `bench` a driver of their own (one that does not seat the
    /// request, or that steps a seat out of order), or make a seat's answer depend on its
    /// neighbours: this fails.
    #[test]
    fn run_bench_and_serve_answer_the_same_greedy_tokens() {
        const PROMPT: [usize; 3] = [1, 4, 2];
        const PREDICT: usize = 9;
        let resident = |seats: u32| {
            let mut executor = ScriptedExecutor::new(Vec::new())
                .expect("a scripted executor")
                .following_a_rule();
            if seats > 1 {
                executor = executor.seating(seats);
            }
            ResidentServing::over_ports(
                ports(),
                Rc::new(RefCell::new(executor)) as tenta_serving::SharedExecutor,
                versions(),
                HOSTED_WINDOW,
            )
        };
        let framing = DeclaredFraming::of_token_identifiers();
        // `run`
        let run = resident(1)
            .serve_asking(
                &PROMPT,
                PREDICT,
                Selection::Greedy,
                framing,
                None,
                RequestedSampling::none(),
            )
            .expect("run");
        let tokens = run.answer.committed_tokens().to_vec();
        assert_eq!(
            tokens.len(),
            PREDICT + 1,
            "the rule never ends the sequence, so the request runs to its limit: {tokens:?}"
        );
        // `serve`, in process: the host's no-socket request over the same composition.
        let host = ServingHost::bound(
            resident(1),
            "127.0.0.1:0",
            Selection::Greedy,
            framing,
            false,
        )
        .expect("a bound server");
        let served = host
            .serve_prompt("1,4,2", PREDICT as u64 + 1)
            .expect("serve");
        assert_eq!(
            served.committed_tokens(),
            tokens.as_slice(),
            "serve differs from run"
        );
        assert_eq!(
            served.text(),
            run.delivered,
            "serve's bytes differ from run's"
        );
        // `bench`: repeated passes over one resident composition, three clients seated at once.
        let bench = resident(3);
        for pass in 0..3 {
            let clients = bench
                .serve_clients(
                    &PROMPT,
                    PREDICT,
                    Selection::Greedy,
                    framing,
                    None,
                    RequestedSampling::none(),
                    3,
                )
                .expect("bench");
            assert_eq!(clients.len(), 3);
            for (client, answered) in clients.iter().enumerate() {
                assert_eq!(
                    answered.answer.committed_tokens(),
                    tokens.as_slice(),
                    "bench pass {pass} client {client} differs from run and serve"
                );
                assert_eq!(answered.delivered, run.delivered);
            }
        }
    }

    /// **A request count of zero answers nobody, by name.**
    #[test]
    fn a_pass_of_no_client_is_refused() {
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::new(vec![0]).expect("a scripted executor"),
        ));
        let refused = ResidentServing::over_ports(
            ports(),
            executor as tenta_serving::SharedExecutor,
            versions(),
            HOSTED_WINDOW,
        )
        .serve_clients(
            &[1],
            1,
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            None,
            RequestedSampling::none(),
            0,
        )
        .expect_err("no client");
        assert!(refused.to_string().contains("no client"), "{refused}");
    }

    /// **A run that fails comes back as its own refusal, not as "no answer".**
    ///
    /// `advance` answers a failed seat with `Turn::Failed` and puts the refusal in `take_failures`.
    /// A caller reading only the answers reported `an answer the composition produced` — a `500`
    /// over what is really a step's refusal or a revoked context — and left the failure behind for
    /// the next round, which refuses a request it is holding no connection for and ends. A critic
    /// found it on the close path this tree had just added; the step path had the same shape.
    ///
    /// **Mutation.** Break on `Idle | Finished` alone, or read the answers without draining the
    /// failures: this fails.
    #[test]
    fn a_run_that_fails_comes_back_as_its_own_refusal() {
        // One row, which the prefill spends: the first decode step asks for a row that is not there.
        // The executor is held here rather than left inside `hosted`, because the second half of
        // this test is a claim about how many runs actually reached it.
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::new(vec![0]).expect("a scripted executor"),
        ));
        let resident = ResidentServing::over_ports(
            ports(),
            Rc::clone(&executor) as tenta_serving::SharedExecutor,
            versions(),
            HOSTED_WINDOW,
        );
        let host = ServingHost::bound(
            resident,
            "127.0.0.1:0",
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            false,
        )
        .expect("a bound server");
        // The hosted composition frames its prompts as token identifiers, comma separated.
        let refusal = host
            .serve_prompt("0,1", 8)
            .expect_err("a run whose step refused was answered");
        assert!(
            refusal
                .to_string()
                .contains("more rows than this script holds"),
            "the refusal is not the executor's own: {refusal}"
        );
        let after_one = executor.borrow().prefilled.len();
        // **And nothing is left behind for the next request on this host.** Asserting only that the
        // second call refuses the same way proves nothing: a stranded failure drained by the wrong
        // request spells exactly the same sentence as a fresh one, so that assertion held whether
        // the defect was there or not. What separates them is whether a second run reached the
        // executor at all — a stranded record is answered without one.
        let again = host
            .serve_prompt("0,1", 8)
            .expect_err("the second run refuses the same way");
        assert!(
            again
                .to_string()
                .contains("more rows than this script holds"),
            "{again}"
        );
        assert_eq!(
            executor.borrow().prefilled.len(),
            after_one + 1,
            "the second request was answered out of the first one's leavings: it never reached the \
             executor"
        );
    }

    /// **A host answers inside the window of the composition under it, and nowhere else.**
    ///
    /// A server whose pool narrowed its window used to advertise, and bound its body by, the window
    /// it was declared — the host was handed the number a second time and was handed the other one.
    ///
    /// **Mutation.** Give the host a window of its own, or cut the body limit from another: this
    /// fails.
    #[test]
    fn a_host_answers_inside_its_compositions_window() {
        // A window of a mebibyte of positions carries a body past the strict floor, so the limit
        // itself tells the windows apart; at 64 and 880 both are the floor, and a first version of
        // this test could not see a host that cut its limit from another window.
        for window in [HOSTED_WINDOW, 880, 1 << 20] {
            let executor = Rc::new(RefCell::new(
                ScriptedExecutor::new(vec![0]).expect("a scripted executor"),
            ));
            let resident = ResidentServing::over_ports(
                ports(),
                executor as tenta_serving::SharedExecutor,
                versions(),
                window,
            );
            let host = ServingHost::bound(
                resident,
                "127.0.0.1:0",
                Selection::Greedy,
                DeclaredFraming::of_token_identifiers(),
                false,
            )
            .expect("a bound server");
            assert_eq!(host.context_window(), window);
            assert_eq!(
                host.limits(),
                HttpLimits::carrying(window),
                "the body is bounded by another window than the composition's"
            );
        }
    }

    /// A `ServingHost` over the scripted executor, on a port the host chooses.
    ///
    /// Built out of exactly what `tenta serve` builds one out of: `ServingPorts`,
    /// `ResidentServing` and `ServingHost::bound`. The device is a script and nothing else is
    /// substituted — the entry, the configuration, the quota, the authentication gate, the
    /// step-19 factory and the HTTP reader are the shipped ones.
    fn hosted(script: Vec<u32>) -> ServingHost {
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::new(script).expect("a scripted executor"),
        ));
        let resident = ResidentServing::over_ports(
            ports(),
            executor as tenta_serving::SharedExecutor,
            versions(),
            HOSTED_WINDOW,
        );
        ServingHost::bound(
            resident,
            "127.0.0.1:0",
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            false,
        )
        .expect("a bound server")
    }

    // ---- keep-alive on the text server (owner decision 2026-10-13, K1-K11) ------------------

    /// A [`hosted`] server with keep-alive under `idle` and an idle cap of `idle_connections`.
    fn kept_host(idle: Duration, idle_connections: usize) -> ServingHost {
        // One scripted answer per request of the longest control.
        let mut host = hosted([0, 1, 2, 3, 7].repeat(16));
        host.keep_connections_alive(tenta_serving::keepalive::KeepAliveLimits {
            idle,
            idle_connections,
            idle_per_tenant: idle_connections,
            requests_per_connection: 1_000,
        });
        host
    }

    /// Serves rounds until `requests` connections' requests have been answered or refused.
    fn serve_requests(host: &ServingHost, requests: usize) -> Vec<Answered> {
        let mut answered = Vec::new();
        while answered.len() < requests {
            answered.extend(
                host.serve_round(Some(requests - answered.len()))
                    .expect("the listener accepted"),
            );
        }
        answered
    }

    /// A client connection reading each answer by its `Content-Length`: (status, head, body).
    struct KeptClient {
        stream: std::net::TcpStream,
        pending: Vec<u8>,
    }

    impl KeptClient {
        fn open(address: SocketAddr) -> Self {
            let stream = std::net::TcpStream::connect(address).expect("connected");
            stream
                .set_read_timeout(Some(Duration::from_secs(30)))
                .expect("a read timeout");
            Self {
                stream,
                pending: Vec::new(),
            }
        }

        fn send(&mut self, bytes: &str) {
            use std::io::Write;
            let _sent = self.stream.write_all(bytes.as_bytes());
        }

        fn answer(&mut self) -> Option<(u16, String)> {
            use std::io::Read;
            let mut chunk = [0_u8; 8192];
            let end = loop {
                if let Some(end) = self.pending.windows(4).position(|w| w == b"\r\n\r\n") {
                    break end + 4;
                }
                match self.stream.read(&mut chunk) {
                    Ok(0) | Err(_) => return None,
                    Ok(n) => self.pending.extend_from_slice(&chunk[..n]),
                }
            };
            let head = String::from_utf8_lossy(&self.pending[..end]).into_owned();
            let length: usize = head
                .split("\r\n")
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse().ok())?
                })
                .unwrap_or(0);
            while self.pending.len() < end + length {
                match self.stream.read(&mut chunk) {
                    Ok(0) | Err(_) => return None,
                    Ok(n) => self.pending.extend_from_slice(&chunk[..n]),
                }
            }
            self.pending.drain(..end + length);
            Some((status_of(&head), head))
        }

        /// Waits up to `within` for the server to end the connection; how long it took.
        fn ended_within(&mut self, within: Duration) -> Option<Duration> {
            use std::io::Read;
            let started = std::time::Instant::now();
            self.stream
                .set_read_timeout(Some(within))
                .expect("a read timeout");
            let mut byte = [0_u8; 1];
            let ended = match self.stream.read(&mut byte) {
                Ok(0) => true,
                Ok(_) => false,
                Err(error) => !matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ),
            };
            ended.then(|| started.elapsed())
        }
    }

    fn keeps(head: &str) -> bool {
        head.contains("\r\nConnection: keep-alive\r\n")
    }

    fn closes(head: &str) -> bool {
        head.contains("\r\nConnection: close\r\n")
    }

    /// One generation request; `close` adds `Connection: close`.
    fn kept_request(credential: &str, close: bool) -> String {
        kept_prompt_request(credential, &[0, 1, 2], close)
    }

    /// [`kept_request`] asking for `prompt`'s identifiers.
    fn kept_prompt_request(credential: &str, prompt: &[usize], close: bool) -> String {
        let body = identifier_body(prompt, 5, "");
        format!(
            "POST /v1/serve HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {credential}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n{}\r\n{body}",
            body.len(),
            if close { "Connection: close\r\n" } else { "" }
        )
    }

    /// **The idle wait blocks no longer than the next idle timer, and a connection still ends it first** (the Mac's
    /// finding of 2026-11-24: an idle server waited for a connection and no idle timer ever fired): with nothing on its
    /// way and a timer due in 80 ms, the blocking wait answers that nothing arrived once the timer is due, not before;
    /// with a timer an hour away, a request that arrives is answered to the loop at once; and a move in flight still
    /// wakes the wait at its own pace, the timer unasked meanwhile.
    ///
    /// **Mutation.** Block whatever the timer says (`doorway.next(true)`): the first wait never ends (the watchdog
    /// thread's request ends it, and it arrives as a request).
    #[test]
    fn the_idle_wait_ends_at_the_next_idle_timer() {
        let host = kept_host(Duration::from_secs(5), 32);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let clock = &host.models[0].resident.ports.clock;
        // (a watchdog: a wait that ignores its timer is ended by this request, and fails the first assertion)
        let watchdog = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(3));
            let mut conn = KeptClient::open(address);
            conn.send(&kept_request(&credential, true));
            conn
        });
        let began = Instant::now();
        let due = began + Duration::from_millis(80);
        let arrived = host
            .next_connection(true, None, clock, &|| Ok(false), &|| Some(due))
            .expect("the wait");
        assert!(
            matches!(arrived, Ok(None)),
            "the timer did not end the wait"
        );
        assert!(Instant::now() >= due, "the wait ended before its timer");
        assert!(began.elapsed() < Duration::from_secs(2));
        // a move in flight is asked at its own wake and the timer is not, until nothing is on its way
        let asked = std::cell::Cell::new(0_u32);
        let timed = std::cell::Cell::new(0_u32);
        let moves = || {
            asked.set(asked.get() + 1);
            Ok(asked.get() < 5)
        };
        let timer = || {
            timed.set(timed.get() + 1);
            Some(Instant::now() + Duration::from_millis(20))
        };
        let arrived = host
            .next_connection(true, None, clock, &moves, &timer)
            .expect("the wait");
        assert!(matches!(arrived, Ok(None)));
        assert_eq!((asked.get(), timed.get()), (5, 1));
        // a connection ends a wait whose timer is far away
        let far = || Some(Instant::now() + Duration::from_secs(3600));
        let arrived = host
            .next_connection(true, None, clock, &|| Ok(false), &far)
            .expect("the wait");
        assert!(
            matches!(arrived, Ok(Some(Arrived::Request(_)))),
            "the watchdog's request did not end the wait"
        );
        drop(watchdog.join().expect("the watchdog"));
    }

    /// **A text server with keep-alive serves several requests on one connection and honours
    /// `Connection: close`** (K1, K2): the loop reads each request itself, the first two are
    /// answered `keep-alive`, the third, which asks to close, `close`, and the connection ends. A
    /// host without keep-alive answers `Connection: close` (the existing controls).
    ///
    /// **Mutations.** Settle every connection by closing it: the second request finds the
    /// connection closed. Ignore the client's `close`: the third answer keeps it.
    #[test]
    fn a_kept_text_connection_carries_several_requests_until_close() {
        let host = kept_host(Duration::from_secs(5), 32);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let client = std::thread::spawn(move || {
            let mut conn = KeptClient::open(address);
            let mut answers = Vec::new();
            for close in [false, false, true] {
                conn.send(&kept_request(&credential, close));
                answers.push(conn.answer());
            }
            (answers, conn.ended_within(Duration::from_secs(2)))
        });
        let answered = serve_requests(&host, 3);
        let (answers, ended) = client.join().expect("the client");
        assert!(
            answered
                .iter()
                .all(|a| matches!(a, Answered::Served { .. })),
            "{answered:?}"
        );
        let answers: Vec<_> = answers.into_iter().map(|a| a.expect("an answer")).collect();
        assert!(
            answers.iter().all(|(status, _)| *status == 200),
            "{answers:?}"
        );
        assert!(keeps(&answers[0].1) && keeps(&answers[1].1), "{answers:?}");
        assert!(closes(&answers[2].1), "{answers:?}");
        assert!(ended.is_some(), "the connection ends after the close");
    }

    /// **A model's prompt maker measures the stable prefix exactly where the model reads one**
    /// (ADR-0034 amendment of 2026-12-05): through the host's own wiring (`bound_entries`, then
    /// `prompt_makers`, as the doorway is opened with them), a dense model, whose executor holds no
    /// snapshot store, has a maker that measures nothing, and a model whose store cuts exactly on a
    /// grid finer than its chunk has one that measures; a store with snapshots in a pass, which the
    /// entry never reads a figure for, measures nothing either. Asked while `serve_round` holds every
    /// composition borrowed, as the doorway is opened, the answer is the same.
    ///
    /// **Mutation.** Decide `measures` by a borrow of the composition that a failed borrow answers
    /// `true`: the dense model's maker measures under the round's borrows and this fails.
    #[test]
    fn a_maker_measures_where_its_model_reads_a_stable_prefix() {
        let host_over = |store: Option<tenta_serving::prefix_cache::SnapshotStore>| {
            let mut executor = ScriptedExecutor::new(vec![0]).expect("a scripted executor");
            if let Some(store) = store {
                executor = executor.holding_snapshots(store);
            }
            let resident = ResidentServing::over_ports(
                ports(),
                Rc::new(RefCell::new(executor)) as tenta_serving::SharedExecutor,
                versions(),
                HOSTED_WINDOW,
            );
            ServingHost::bound(
                resident,
                "127.0.0.1:0",
                Selection::Greedy,
                DeclaredFraming::of_token_identifiers(),
                false,
            )
            .expect("a bound server")
        };
        let store = |in_pass: bool| tenta_serving::prefix_cache::SnapshotStore {
            page_bytes: 4096,
            pages: 8,
            grid: tenta_serving::prefix_cache::SHARED_BLOCK_TOKENS,
            in_pass,
            cut_exact: true,
            row_by_row: false,
        };
        for (store, measures) in [
            (None, false),
            (Some(store(false)), true),
            (Some(store(true)), false),
        ] {
            let host = host_over(store);
            let name = host.models[0].name.clone();
            assert_eq!(
                host.prompt_makers().measures(&name),
                Some(measures),
                "{store:?}"
            );
            // as the doorway is opened: inside a round, every composition borrowed
            let _serving = host.models[0].serving.borrow_mut();
            let _assembly = host.models[0].assembly.borrow_mut();
            assert_eq!(
                host.prompt_makers().measures(&name),
                Some(measures),
                "{store:?}"
            );
        }
    }

    /// How many times this thread's [`TokenIdEncoder`]s encoded a prompt holding `prompt`'s identifiers.
    fn encodes_here(prompt: &[usize]) -> usize {
        let identifiers = prompt_as_identifiers(prompt);
        TOKEN_ID_ENCODES.with(|encodes| {
            encodes
                .borrow()
                .iter()
                .filter(|text| text.contains(&identifiers))
                .count()
        })
    }

    /// **A request that reaches an idle loop is read and encoded on the loop** (ADR-0034 amendment of 2026-12-05):
    /// three requests on a kept connection, each sent once the one before it is answered (a gatherer's first, a
    /// waiter's next two), find the loop holding nothing, so their gatherers hand them on unread and the loop, the
    /// thread serving the rounds, encodes each of them, as before prompts were made off the loop. A request presenting
    /// another credential is refused without an encode.
    ///
    /// **Mutation.** Make prompts off the loop whatever it holds (`read_ahead` without its test of the count): a request
    /// is made by its gatherer and the loop encodes it not at all. When the loop lets go of a request is held by
    /// [`a_sequential_client_finds_the_loop_idle_on_every_road`].
    #[test]
    fn an_idle_loops_request_is_encoded_on_the_loop() {
        let prompts: [&[usize]; 3] = [&[4, 5, 6, 4], &[5, 6, 4, 5], &[6, 4, 5, 6]];
        let host = kept_host(Duration::from_secs(5), 32);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let client = std::thread::spawn(move || {
            let mut conn = KeptClient::open(address);
            let mut answers = Vec::new();
            for (at, prompt) in prompts.iter().enumerate() {
                conn.send(&kept_prompt_request(&credential, prompt, at == 2));
                answers.push(conn.answer());
            }
            let mut stranger = KeptClient::open(address);
            stranger.send(&kept_prompt_request(
                "not-the-credential",
                &[6, 6, 5, 5],
                true,
            ));
            answers.push(stranger.answer());
            answers
        });
        let answered = serve_requests(&host, 4);
        let answers: Vec<_> = client
            .join()
            .expect("the client")
            .into_iter()
            .map(|answer| answer.expect("an answer").0)
            .collect();
        assert_eq!(answers, [200, 200, 200, 401], "{answered:?}");
        for prompt in prompts {
            assert!(
                encodes_here(prompt) > 0,
                "the loop did not encode the prompt of {prompt:?}, which reached it idle"
            );
        }
        assert_eq!(
            encodes_here(&[6, 6, 5, 5]),
            0,
            "a stranger's prompt was encoded"
        );
    }

    /// **A sequential client finds the loop idle on every road, every time**: 50 requests, each sent once the answer
    /// before it was read (a stream up to its `[DONE]`, as a client reads it, not to the close), cycle over a streamed
    /// chat completion (its own connection: a stream is delimited by the close), a chat completion and a native request
    /// on one kept connection, and a chat completion the entry refuses at its seat. The loop stays 20 ms after every
    /// answer before settling its connection, so a request the client sends meanwhile meets a loop whose last request
    /// is written but not yet put away. Every served request's prompt is encoded on the loop's thread, none made
    /// ahead: the loop lets go of a request ([`tenta_serving::keepalive::LoopHold`]) before the first byte of what ends
    /// it, never after.
    ///
    /// **Mutations.** Drop `answer_begins` from `answer_seated` (the hold goes with the connection, after the closing
    /// event): a streamed request's next is made ahead. Drop it before the seat's refusal: the request after a refusal
    /// is.
    #[test]
    fn a_sequential_client_finds_the_loop_idle_on_every_road() {
        const REQUESTS: usize = 50;
        let prompt_of = |at: usize| [5, at / 25 % 5, at / 5 % 5, at % 5, 6];
        let mut host = hosted(vec![0; 1_000]);
        host.pause_after_every_answer(Duration::from_millis(20));
        host.keep_connections_alive(tenta_serving::keepalive::KeepAliveLimits {
            idle: Duration::from_secs(5),
            idle_connections: 32,
            idle_per_tenant: 32,
            requests_per_connection: 1_000,
        });
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let client = std::thread::spawn(move || {
            use std::io::{Read, Write};
            let chat = |content: &str, stream: bool| {
                let body = format!(
                    "{{\"model\":\"{LOCAL_MODEL}\",\"stream\":{stream},\"max_tokens\":2,\
                     \"messages\":[{{\"role\":\"user\",\"content\":\"{content}\"}}]}}"
                );
                format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer \
                     {credential}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
            };
            let mut kept: Option<KeptClient> = None;
            let mut statuses = Vec::new();
            for at in 0..REQUESTS {
                let prompt = prompt_of(at);
                let status = match at % 4 {
                    0 => {
                        let mut streamed =
                            std::net::TcpStream::connect(address).expect("connected");
                        streamed
                            .set_read_timeout(Some(Duration::from_secs(30)))
                            .expect("a read timeout");
                        streamed
                            .write_all(chat(&prompt_as_identifiers(&prompt), true).as_bytes())
                            .expect("written");
                        let mut answer = Vec::new();
                        let mut chunk = [0_u8; 4096];
                        // read as a client does: up to the sentinel, not to the close
                        while !String::from_utf8_lossy(&answer).contains("data: [DONE]") {
                            match streamed.read(&mut chunk) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => answer.extend_from_slice(&chunk[..n]),
                            }
                        }
                        let answer = String::from_utf8_lossy(&answer).into_owned();
                        assert!(answer.contains("data: [DONE]"), "{answer}");
                        status_of(&answer)
                    }
                    road => {
                        let request = match road {
                            1 => chat(&prompt_as_identifiers(&prompt), false),
                            2 => kept_prompt_request(&credential, &prompt, false),
                            // refused at its seat: the entry's encode reads no identifier in it
                            _ => chat("hi", false),
                        };
                        let conn = kept.get_or_insert_with(|| KeptClient::open(address));
                        conn.send(&request);
                        let (status, head) = conn.answer().expect("an answer");
                        if !keeps(&head) {
                            kept = None;
                        }
                        status
                    }
                };
                statuses.push(status);
            }
            statuses
        });
        let answered = serve_requests(&host, REQUESTS);
        let statuses = client.join().expect("the client");
        for (at, status) in statuses.iter().enumerate() {
            if at % 4 == 3 {
                assert!(
                    (400..500).contains(status),
                    "request {at}: {status} {answered:?}"
                );
                continue;
            }
            assert_eq!(*status, 200, "request {at}: {answered:?}");
            assert!(
                encodes_here(&prompt_of(at)) > 0,
                "request {at} (road {}) was made ahead of a loop that held nothing",
                at % 4
            );
        }
    }

    /// **A request that reaches a loop holding a request is encoded off the loop** (ADR-0034 amendment of 2026-12-05):
    /// the host's own prompt makers (`ServingHost::prompt_makers`) reach the doorway's gatherers, which make a request's
    /// prompt with the very ports the loop installs while the loop holds a request. A streamed request of 24 tokens,
    /// each step paced at 25 ms, holds the one seat; once its first frame is read two more requests and a stranger
    /// arrive. The loop's thread encodes the streamed request (it reached an idle loop) and neither of the two, which
    /// wait behind it and are answered; the stranger is made by nobody and refused (the loop's note of a waiting prompt
    /// for the prefix cache, `note_waiting`, still reads a queued stranger's prompt as it did before).
    ///
    /// **Mutation.** Open the doorway with `PromptMakers::none()`, hand the makers other ports than `installed`'s, drop
    /// the carried read in `read_connection`, or never take a hold on an accepted request: the loop encodes the
    /// two and this fails.
    #[test]
    fn a_request_reaching_a_busy_loop_is_encoded_off_the_loop() {
        let behind: [&[usize]; 2] = [&[4, 5, 6, 4], &[5, 6, 4, 5]];
        let mut host = hosted_paced(vec![0; 64], Duration::from_millis(25));
        host.keep_connections_alive(tenta_serving::keepalive::KeepAliveLimits {
            idle: Duration::from_secs(5),
            idle_connections: 32,
            idle_per_tenant: 32,
            requests_per_connection: 1_000,
        });
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let client = std::thread::spawn(move || {
            use std::io::{Read, Write};
            let body = format!(
                "{{\"model\":\"{LOCAL_MODEL}\",\"stream\":true,\"max_tokens\":24,\
                 \"messages\":[{{\"role\":\"user\",\"content\":\"0,1\"}}]}}"
            );
            let mut streamed = std::net::TcpStream::connect(address).expect("connected");
            streamed
                .set_read_timeout(Some(Duration::from_secs(30)))
                .expect("a read timeout");
            streamed
                .write_all(
                    format!(
                        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer \
                         {credential}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                         Connection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .expect("the streamed request is written");
            let mut first = Vec::new();
            let mut chunk = [0_u8; 4096];
            while !String::from_utf8_lossy(&first).contains("data: ") {
                match streamed.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => first.extend_from_slice(&chunk[..n]),
                }
            }
            let mut waiting: Vec<KeptClient> = behind
                .iter()
                .map(|prompt| {
                    let mut conn = KeptClient::open(address);
                    conn.send(&kept_prompt_request(&credential, prompt, true));
                    conn
                })
                .collect();
            let mut stranger = KeptClient::open(address);
            stranger.send(&kept_prompt_request(
                "not-the-credential",
                &[6, 6, 5, 5],
                true,
            ));
            let mut rest = String::new();
            let _read = streamed.read_to_string(&mut rest);
            let streamed = String::from_utf8_lossy(&first).into_owned() + &rest;
            let mut answers: Vec<_> = waiting.iter_mut().map(KeptClient::answer).collect();
            answers.push(stranger.answer());
            (streamed, answers)
        });
        let answered = serve_requests(&host, 4);
        let (streamed, answers) = client.join().expect("the client");
        assert_eq!(status_of(&streamed), 200, "{streamed}");
        assert!(streamed.contains("[DONE]"), "{streamed}");
        let answers: Vec<_> = answers
            .into_iter()
            .map(|answer| answer.expect("an answer").0)
            .collect();
        assert_eq!(answers, [200, 200, 401], "{answered:?}");
        assert!(
            encodes_here(&[0, 1]) > 0,
            "the streamed request reached an idle loop and was not encoded on it"
        );
        for prompt in behind {
            assert_eq!(
                encodes_here(prompt),
                0,
                "the loop encoded the prompt of {prompt:?}, which reached it busy"
            );
        }
    }

    /// **Pipelined requests on a text server are read in order** (K7): two requests written at
    /// once are both answered, in order, on the one connection.
    ///
    /// **Mutation.** Drop the carried bytes of the second request: it is never answered.
    #[test]
    fn pipelined_text_requests_are_served_in_order() {
        let host = kept_host(Duration::from_secs(5), 32);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let client = std::thread::spawn(move || {
            let mut conn = KeptClient::open(address);
            let mut burst = kept_request(&credential, false);
            burst.push_str(&kept_request(&credential, true));
            conn.send(&burst);
            (conn.answer(), conn.answer())
        });
        let answered = serve_requests(&host, 2);
        let (first, second) = client.join().expect("the client");
        let (first, second) = (first.expect("first"), second.expect("second"));
        assert_eq!((first.0, second.0), (200, 200), "{answered:?}");
        assert!(keeps(&first.1) && closes(&second.1));
    }

    /// **An idle text connection closes at its timeout, and dropping the host closes every idle
    /// connection at once** (K3, K8).
    ///
    /// **Mutations.** No idle timeout: the first connection stays open. A doorway whose drop
    /// leaves idle connections: the second stays open after the host is gone.
    #[test]
    fn idle_text_connections_close_at_their_timeout_and_with_the_host() {
        let host = kept_host(Duration::from_millis(400), 32);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let timed = {
            let credential = credential.clone();
            std::thread::spawn(move || {
                let mut conn = KeptClient::open(address);
                conn.send(&kept_request(&credential, false));
                let answer = conn.answer().expect("an answer");
                (answer, conn.ended_within(Duration::from_secs(3)))
            })
        };
        // No request budget: a round's last request says `close` (K8).
        let _ = host.serve_round(None).expect("a round");
        let ((status, head), ended) = timed.join().expect("the client");
        assert!(status == 200 && keeps(&head), "{head}");
        let ended = ended.expect("closed at the idle timeout");
        assert!(
            ended >= Duration::from_millis(300) && ended < Duration::from_secs(2),
            "{ended:?}"
        );
        drop(host);
        let host = kept_host(Duration::from_secs(30), 32);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let (answered, kept) = std::sync::mpsc::channel();
        let idle = std::thread::spawn(move || {
            let mut conn = KeptClient::open(address);
            conn.send(&kept_request(&credential, false));
            let answer = conn.answer().expect("an answer");
            let _sent = answered.send(());
            (answer, conn.ended_within(Duration::from_secs(10)))
        });
        // No request budget: a round's last request says `close` (K8).
        let _ = host.serve_round(None).expect("a round");
        kept.recv().expect("answered");
        let dropped = std::time::Instant::now();
        drop(host);
        let dropping = dropped.elapsed();
        let ((status, head), ended) = idle.join().expect("the client");
        assert!(status == 200 && keeps(&head), "{head}");
        let ended = ended.expect("closed by the host's drop");
        println!("text shutdown: drop took {dropping:?}; the idle connection ended {ended:?}");
        assert!(ended < Duration::from_secs(2), "{ended:?}");
        assert!(dropping < Duration::from_secs(2), "{dropping:?}");
    }

    /// **A head carrying a control byte is refused `400` and closes, on a kept text connection**
    /// (security review of `896cdcc0`, M1): bare CR (hiding a `Content-Length` or a
    /// `Transfer-Encoding`), NUL, VT, FF, DEL in a header line and NUL in the request line, each
    /// the second request of a kept connection. One empty line before a request is ignored (L-c).
    ///
    /// **Mutation.** Accept control bytes inside a line: the head is read and answered.
    #[test]
    fn control_bytes_in_a_kept_text_head_are_refused_and_an_empty_line_is_not() {
        let host = kept_host(Duration::from_secs(5), 32);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let heads: Vec<(&str, String)> = vec![
            (
                "bare CR before Content-Length",
                "X-A: a\rContent-Length: 40",
            ),
            (
                "bare CR before Transfer-Encoding",
                "X-A: a\rTransfer-Encoding: chunked",
            ),
            ("NUL", "X-A: a\0b"),
            ("VT", "X-B: 5\u{0b}"),
            ("FF", "X-A: a\u{0c}"),
            ("DEL", "X-A: a\u{7f}"),
        ]
        .into_iter()
        .map(|(name, line)| {
            (
                name,
                format!(
                    "POST /v1/serve HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {credential}\r\n\
                     {line}\r\nContent-Length: 0\r\n\r\n"
                ),
            )
        })
        .chain(std::iter::once((
            "NUL in the request line",
            "POST /v1/serve\0 HTTP/1.1\r\nHost: x\r\n\r\n".to_owned(),
        )))
        .collect();
        let classes = heads.len();
        let client = std::thread::spawn(move || {
            let mut outcomes = Vec::new();
            for (name, head) in heads {
                let mut conn = KeptClient::open(address);
                conn.send(&kept_request(&credential, false));
                let first = conn.answer().expect("served");
                assert!(keeps(&first.1), "{name}: {first:?}");
                conn.send(&head);
                outcomes.push((
                    name,
                    conn.answer(),
                    conn.ended_within(Duration::from_secs(3)),
                ));
            }
            let mut conn = KeptClient::open(address);
            conn.send(&kept_request(&credential, false));
            assert!(keeps(&conn.answer().expect("served").1));
            conn.send(&format!("\r\n{}", kept_request(&credential, true)));
            (outcomes, conn.answer())
        });
        // A malformed head is refused (400) by the doorway's gatherer before the loop sees it, so
        // the loop serves only the kept requests: one a class, then the two last.
        let answered = serve_requests(&host, classes + 2);
        let (outcomes, after_empty_line) = client.join().expect("the client");
        for (name, refused, ended) in outcomes {
            let (status, head) = refused.unwrap_or_else(|| panic!("{name}: no answer"));
            assert_eq!(status, 400, "{name}: {head}");
            assert!(closes(&head), "{name}");
            assert!(ended.is_some(), "{name}: the connection ends");
        }
        let (status, head) = after_empty_line.expect("served after the empty line");
        assert_eq!(status, 200, "{head}");
        assert_eq!(
            answered
                .iter()
                .filter(|a| matches!(a, Answered::Served { .. }))
                .count(),
            classes + 2
        );
    }

    /// **A flood of idle text connections cannot block a fresh client** (K2, K4): ten
    /// connections each answered once idle under a cap of four (six evicted, oldest first), and a
    /// fresh connection is answered at once beside them.
    ///
    /// **Mutation.** Never evict: the cap holds no bound and all ten stay open.
    #[test]
    fn idle_text_connections_are_capped_and_do_not_block_a_fresh_client() {
        let host = kept_host(Duration::from_secs(30), 4);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let client = std::thread::spawn(move || {
            let mut flood = Vec::new();
            for _ in 0..10 {
                let mut conn = KeptClient::open(address);
                conn.send(&kept_request(&credential, false));
                assert!(keeps(&conn.answer().expect("an answer").1));
                flood.push(conn);
            }
            let evicted: Vec<bool> = flood
                .iter_mut()
                .map(|conn| conn.ended_within(Duration::from_millis(100)).is_some())
                .collect();
            let started = std::time::Instant::now();
            let mut fresh = KeptClient::open(address);
            fresh.send(&kept_request(&credential, true));
            let answer = fresh.answer();
            (evicted, answer, started.elapsed())
        });
        let _ = serve_requests(&host, 11);
        let (evicted, fresh, took) = client.join().expect("the client");
        println!("text idle flood: evicted {evicted:?}; fresh answered in {took:?}");
        assert_eq!(
            evicted,
            [
                true, true, true, true, true, true, false, false, false, false
            ],
            "the six oldest are evicted"
        );
        assert_eq!(fresh.expect("the fresh answer").0, 200);
        assert!(took < Duration::from_secs(2), "{took:?}");
    }

    /// **The reranker's yes and no are the ids its tokenizer spells the two words with, in that
    /// order** (TF-P02-079 review, coverage): the score rises with `yes`, so a swap would score
    /// every pair as its opposite. A word spelled as more than one token is refused.
    ///
    /// **Mutation.** Swap the two words, or take the first token of a longer spelling: a row fails.
    #[test]
    fn the_reranker_scores_from_the_ids_of_yes_and_no_in_that_order() {
        let spelled = |word: &str| -> io::Result<Vec<u32>> {
            Ok(match word {
                "yes" => vec![9693],
                "no" => vec![2152],
                _ => vec![1, 2],
            })
        };
        assert_eq!(
            EncoderDeclaration::yes_no_of(spelled).expect("one token each"),
            EncoderDeclaration::YesNo {
                yes: 9693,
                no: 2152
            }
        );
        let split = |word: &str| -> io::Result<Vec<u32>> {
            Ok(if word == "no" { vec![7, 8] } else { vec![3] })
        };
        assert!(EncoderDeclaration::yes_no_of(split).is_err());
    }

    /// **A dense qwen3 file's role is its own `pooling_type`, else the operator's word, else refused** (ADR-0070, the
    /// review of 708af22c2): 3 is the last position and 4 the yes/no cross-encoder whatever is written beside them
    /// unless it contradicts them; a file that declares none takes `--encoder-role` or its catalogue entry's role; with
    /// neither, a Qwen3 chat file or an old Jina copy is refused by name rather than scored as a reranker.
    ///
    /// **Mutation caught.** Absent pooling read as yes/no (the 708af22c2 rule); a written role over a declared one.
    #[test]
    fn a_qwen3_role_is_the_files_key_or_the_operators_word_or_a_refusal() {
        use tenta_catalog::EncoderRole::{LastToken, YesNo};
        // the key
        assert_eq!(
            super::qwen3_encoder_role(Some(3), None).expect("declared"),
            LastToken
        );
        assert_eq!(
            super::qwen3_encoder_role(Some(4), None).expect("declared"),
            YesNo
        );
        assert_eq!(
            super::qwen3_encoder_role(Some(4), Some(YesNo)).expect("agreeing"),
            YesNo
        );
        // the operator's word
        assert_eq!(
            super::qwen3_encoder_role(None, Some(YesNo)).expect("written"),
            YesNo
        );
        assert_eq!(
            super::qwen3_encoder_role(None, Some(LastToken)).expect("written"),
            LastToken
        );
        // the refusals
        let none = super::qwen3_encoder_role(None, None).expect_err("nobody declared a role");
        assert!(
            none.to_string()
                .contains("qwen3 file declares no pooling_type; write --encoder-role"),
            "{none}"
        );
        let against = super::qwen3_encoder_role(Some(3), Some(YesNo)).expect_err("contradicted");
        assert!(against.to_string().contains("its own word"), "{against}");
        let other = super::qwen3_encoder_role(Some(1), Some(LastToken)).expect_err("mean pooling");
        assert!(other.to_string().contains("pooling_type 1"), "{other}");
    }

    /// **The two encoder identities declare what their model cards say, read from the real files**
    /// on the CPU: Jina pools its 1024-wide state, and the reranker reads `yes` as 9693 and `no` as
    /// 2152 — the ids the fp32 reference's argmax names in `reference-v1`.
    #[test]
    #[ignore = "reads the read-only benchmark encoder models"]
    fn the_encoder_identities_declare_their_heads_from_the_real_files() {
        for (path, expected) in [
            (
                tenta_test_models::path("bench/jina-v5-small-retrieval-Q5_K_M.gguf"),
                EncoderDeclaration::Pooling { hidden: 1_024 },
            ),
            (
                tenta_test_models::path("bench/Qwen3-Reranker-0.6B-q5_k_m.gguf"),
                EncoderDeclaration::YesNo {
                    yes: 9693,
                    no: 2152,
                },
            ),
        ] {
            let mut body = tenta_serving::model::ModelAdmissionBody::prepare();
            assert!(AdmittedModel::admit(&mut body, std::path::Path::new(path)));
            let model = body.model().expect("the admitted model");
            // Jina declares pooling_type 3 itself; the public reranker declares none and takes the operator's word,
            // which its catalogue entry gives, and is refused by name without it
            let written = matches!(expected, EncoderDeclaration::YesNo { .. })
                .then_some(tenta_catalog::EncoderRole::YesNo);
            assert_eq!(
                EncoderDeclaration::of(model, written).expect("a declaration"),
                expected
            );
            if written.is_some() {
                let refused = EncoderDeclaration::of(model, None).expect_err("no role, no service");
                assert!(
                    refused.to_string().contains("declares no pooling_type"),
                    "{refused}"
                );
            }
        }
    }

    /// **An embedding request off the socket reaches the encoder port, served whole between turns**
    /// (TF-P02-079). On a composition whose model is no encoder the port refuses by name, and the
    /// refusal is the port's — not the seat driver's "generation only", and not a configuration
    /// that declares no `max-tokens`, which an encoder request never reads.
    #[test]
    fn an_embedding_request_off_the_socket_reaches_the_encoder_port() {
        let host = hosted(vec![0, 1, 2, 3, 7]);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let body = format!(
            "{{\"model\":\"{LOCAL_MODEL}\",\"input\":[\"{}\"]}}",
            prompt_as_identifiers(&[0, 1, 2])
        );
        let request = format!(
            "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer \
             {credential}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let waiting = client(address, request);
        let answered = host.serve_one().expect("the listener accepted");
        let answer = waiting.join().expect("the client thread");
        let Answered::Refused(refusal) = answered else {
            panic!("a composition with no encoder answered an embedding: {answer}");
        };
        assert_eq!(
            refusal,
            ServingRefusal::PortNotInstalled {
                port: "encoder model"
            },
            "{answer}"
        );
    }

    /// Writes exactly these bytes down a socket and reads everything that comes back up it.
    ///
    /// A thread, because the server this tree ships accepts on the calling thread: the client has to
    /// be somewhere else or nothing would ever be accepted. Several of these run at once in the
    /// concurrency tests, which is what puts more than one connection in front of one round.
    fn client(address: SocketAddr, request: String) -> std::thread::JoinHandle<String> {
        connected_client(address, request).1
    }

    /// **A client, and a signal that it is connected and has written.**
    ///
    /// `client` spawns a thread and returns; whether that thread has reached `connect` by the time
    /// the caller does anything else is the scheduler's business. Two tests needed it to be the
    /// caller's: `two_requests_are_in_flight_at_once_and_their_steps_interleave` says in a comment
    /// that "both clients connect before the round starts, so both are waiting when it stops
    /// blocking", and nothing made that true. Under load it was not: the round seated one client,
    /// the executor stepped one seat six times, and the assertion that fired was the last and least
    /// informative one — `both seats took steps: [0, 0, 0, 0, 0, 0]`. Seen four times in one day on
    /// a machine shared with another session's builds.
    ///
    /// The receiver returns once the socket is connected **and the request is written**, which is
    /// the state the comment describes. Waiting on connect alone would not do: a listener can
    /// accept before the bytes arrive.
    fn connected_client(
        address: SocketAddr,
        request: String,
    ) -> (
        std::sync::mpsc::Receiver<()>,
        std::thread::JoinHandle<String>,
    ) {
        let (sent, arrived) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            use std::io::{Read, Write};
            let mut stream = std::net::TcpStream::connect(address).expect("a connected client");
            stream
                .write_all(request.as_bytes())
                .expect("the request is written");
            stream.flush().expect("the request leaves this side");
            let _announced = sent.send(());
            let mut answer = String::new();
            // A refused request still gets an answer, so a read that returns nothing is itself a
            // failure of the thing under test rather than a reason to give up here.
            let _read = stream.read_to_string(&mut answer);
            answer
        });
        (arrived, handle)
    }

    /// One well-formed request, with the bearer and the body a caller names.
    fn wire_request(credential: &str, body: &str) -> String {
        format!(
            "POST /v1/serve HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {credential}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }

    /// **The request that failed on a bare `tenta serve`**: with no tokenizing declared, a chat
    /// message's text is read as token identifiers, and "hi" is not one. This is the refusal that
    /// default detection removes for a text model (it declares `none-added` and the file's
    /// template); it stays the behavior of a server that detected no text model.
    #[test]
    fn plain_text_on_a_server_that_tokenizes_nothing_is_refused_as_token_identifiers() {
        let host = hosted(vec![0, 1, 2, 3, 7]);
        let address = host.address().expect("the listener's address");
        let body = format!(
            "{{\"model\":\"{LOCAL_MODEL}\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"max_tokens\":40}}"
        );
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            host.credential(),
            body.len()
        );
        let waiting = client(address, request);
        let answered = host.serve_one().expect("the listener accepted");
        let answer = waiting.join().expect("the client thread");
        assert_eq!(status_of(&answer), 400, "{answer}");
        let Answered::Refused(refusal) = answered else {
            panic!("plain text was accepted as token identifiers: {answer}");
        };
        assert!(
            refusal.to_string().contains("unsigned token identifier"),
            "{refusal}"
        );
    }

    /// One bodiless request with no `Content-Type`, as `curl` sends it.
    fn bare_get(target: &str, credential: Option<&str>) -> String {
        let authorization =
            credential.map_or_else(String::new, |c| format!("Authorization: Bearer {c}\r\n"));
        format!("GET {target} HTTP/1.1\r\nHost: localhost\r\n{authorization}\r\n")
    }

    /// A speech model that names itself and is asked nothing: `transcribes` and `voices` pick the
    /// loop `GraphFront::serve_speaking` runs it on.
    struct NamedSpeechModel {
        transcribes: usize,
        voices: usize,
    }

    impl tenta_serving::SpeechModel for NamedSpeechModel {
        fn model(&self) -> &str {
            "speech-a"
        }

        fn transcribe(
            &mut self,
            _request: &tenta_serving::SpeechRequest<'_>,
        ) -> ServingResult<tenta_serving::SpeechAnswer> {
            Err(ServingRefusal::Speech {
                code: tenta_serving::SpeechCode::ModelNotSpeech,
            })
        }

        fn concurrency(&self) -> usize {
            self.transcribes
        }

        fn voice_concurrency(&self) -> usize {
            self.voices
        }
    }

    /// **A speech or voice server answers `GET /v1/models` as the text server does, on each of its
    /// three loops**: the bearer reads the one name served and that name by id, another id is
    /// `404`, and a caller with no bearer is `401`. A service that starts the engine asks this
    /// route whether its server is up, whatever the server holds.
    ///
    /// **Mutations.** Answer `NoSuchRoute` in `answer_speaking_models`, as the loops did: the
    /// bearer's list is `404`. Hand it `Ok(())` for `admitted`: the caller with no bearer reads
    /// the list.
    #[test]
    fn a_speech_server_answers_the_models_route_on_every_loop() {
        a_test_process_serves();
        for (transcribes, voices) in [(1, 1), (2, 1), (1, 2)] {
            let server = tenta_serving::HttpServer::bound(
                "127.0.0.1:0",
                tenta_serving::HttpLimits::strict(),
            )
            .expect("a listener")
            .with_speech_uploads(tenta_serving::DEFAULT_SPEECH_UPLOAD_BYTES);
            let address = server.address().expect("the listener's address");
            let mut front = GraphFront::over(Vec::new(), 1).expect("a front");
            let credential = front.operator().material().to_owned();
            let asks = [
                bare_get("/v1/models", Some(&credential)),
                bare_get("/v1/models/speech-a", Some(&credential)),
                bare_get("/v1/models/no-such-model", Some(&credential)),
                bare_get("/v1/models", None),
            ];
            let clients = std::thread::spawn(move || {
                asks.map(|ask| client(address, ask).join().expect("the client thread"))
            });
            let mut model = NamedSpeechModel {
                transcribes,
                voices,
            };
            let mut models: [&mut dyn tenta_serving::SpeechModel; 1] = [&mut model];
            let mut reported = Vec::new();
            front
                .serve_speaking(&server, &mut models, 4, &mut |result| {
                    reported.push(result.is_ok());
                })
                .expect("the loop");
            let [list, one, unknown, unauthenticated] = clients.join().expect("the clients");
            let loop_named = format!("transcribes={transcribes} voices={voices}");
            assert!(
                list.starts_with("HTTP/1.1 200 ")
                    && list.contains("\"object\":\"list\"")
                    && list.contains("\"id\":\"speech-a\""),
                "{loop_named}: the bearer reads the served name: {list}"
            );
            assert!(
                one.starts_with("HTTP/1.1 200 ") && one.contains("\"object\":\"model\""),
                "{loop_named}: the served name by id: {one}"
            );
            assert!(
                unknown.starts_with("HTTP/1.1 404 "),
                "{loop_named}: a name nobody serves: {unknown}"
            );
            assert!(
                unauthenticated.starts_with("HTTP/1.1 401 ")
                    && !unauthenticated.contains("speech-a"),
                "{loop_named}: no bearer, no list: {unauthenticated}"
            );
            assert_eq!(reported, [true, true, false, false], "{loop_named}");
        }
    }

    /// **A written credential is one line of a bearer token and nothing else.** One line end after
    /// it is the editor's; a space, a second line, a short or an overlong one is refused rather
    /// than trimmed into something its writer did not mean.
    ///
    /// **Mutations.** Trim the text instead of taking one line end off: the padded file is taken.
    /// Drop the length bounds: the short one is taken. Take `=` anywhere: `a=b...` is taken.
    #[test]
    fn a_written_credential_is_one_line_of_a_bearer_token() {
        let token = "A1b2-c3._d4~e5+f6/g7h8i9j0k1l2m3==";
        assert_eq!(token.len(), 34);
        assert_eq!(written_credential(token), Ok(token));
        assert_eq!(written_credential(&format!("{token}\n")), Ok(token));
        assert_eq!(written_credential(&format!("{token}\r\n")), Ok(token));
        let shortest = "a".repeat(WRITTEN_CREDENTIAL_MIN);
        let longest = "a".repeat(WRITTEN_CREDENTIAL_MAX);
        assert_eq!(written_credential(&shortest), Ok(shortest.as_str()));
        assert_eq!(written_credential(&longest), Ok(longest.as_str()));
        for refused in [
            String::new(),
            "a".repeat(WRITTEN_CREDENTIAL_MIN - 1),
            "a".repeat(WRITTEN_CREDENTIAL_MAX + 1),
            format!(" {token}"),
            format!("{token} \n"),
            format!("{token}\n\n"),
            format!("{token}\n{token}\n"),
            format!("Bearer {token}"),
            format!("{token}\u{17c}"),
            format!("{token}\"x"),
            format!("{token}\r"),
            format!("{token}\n\r"),
            format!("a=b{token}"),
            "=".repeat(WRITTEN_CREDENTIAL_MIN),
        ] {
            assert!(
                written_credential(&refused).is_err(),
                "refused as a credential: {refused:?}"
            );
        }
    }

    /// **A server verifies the credential its operator wrote and never prints it**; with none
    /// written it mints one and prints that, the only way its operator learns it.
    ///
    /// **Mutations.** Mint in `LocalOperator::of` whatever was written: the written bearer is
    /// refused. Print the material in `credential_line_of` for a written credential: the line
    /// holds it. Compare lengths alone in `same_credential`: another bearer of that length passes.
    #[test]
    fn a_written_credential_is_verified_and_never_printed() {
        let written = "0123456789abcdef0123456789abcdef";
        let operator = LocalOperator::of(Some(written), 1_000);
        assert_eq!(operator.material(), written);
        let presents = |material: &str| {
            operator
                .verify(&PresentedCredential::presented(material))
                .is_some()
        };
        assert!(presents(written), "the written bearer is the server's");
        assert!(!presents("0123456789abcdef0123456789abcdeX"));
        assert!(!presents("0123456789abcdef0123456789abcde"));
        assert!(!presents(""));
        let line = credential_line_of(Some(written), operator.material(), false);
        assert!(
            line.starts_with("tenta serve credential-file=read ") && !line.contains(written),
            "a written bearer is not printed: {line}"
        );
        let compact = credential_line_of(Some(written), operator.material(), true);
        assert!(compact.contains("--credential-file") && !compact.contains(written));

        let minted = LocalOperator::of(None, 1_000);
        assert!(minted.material().starts_with("tenta-local-"));
        assert!(
            minted
                .verify(&PresentedCredential::presented(minted.material()))
                .is_some()
        );
        assert_eq!(
            credential_line_of(None, minted.material(), false),
            format!(
                "tenta serve credential={} note=process-local-bearer-printed-because-this-binary-has-no-identity-provider",
                minted.material()
            )
        );
        let interactive = credential_line_of(None, minted.material(), true);
        assert!(interactive.strip_prefix("Bearer token  ") == Some(minted.material()));
    }

    /// **Every kind of server says its credential through `credential_line` and then says it is
    /// ready**: the text server, the graph server and the three speech roads. A road that printed
    /// the bearer itself would print a written one.
    ///
    /// **Mutation.** Print `front.operator().material()` in a road's own `println!`: this fails.
    #[test]
    fn every_server_says_its_credential_in_one_place_and_then_that_it_is_ready() {
        let roads = [
            ("main.rs", include_str!("main.rs"), 4),
            ("whisper_road.rs", include_str!("whisper_road.rs"), 1),
            ("piper_road.rs", include_str!("piper_road.rs"), 1),
            ("supertonic_road.rs", include_str!("supertonic_road.rs"), 1),
        ];
        for (file, source, said) in roads {
            let production = source
                .split("\n#[cfg(test)]\nmod ")
                .next()
                .unwrap_or(source);
            assert_eq!(
                production.matches("crate::serve::credential_line(").count(),
                said,
                "{file}: the places a server says its credential"
            );
            assert!(
                !production.contains("serve credential={"),
                "{file}: a credential is printed by `credential_line` alone"
            );
            for (at, _) in production.match_indices("crate::serve::credential_line(") {
                let after = &production[at..];
                let ready = after.find("println!(\"tenta serve ready warm_ups=");
                assert!(
                    ready.is_some_and(|ready| ready < 200),
                    "{file}: the ready line follows the credential's"
                );
            }
        }
    }

    /// **`GET /v1/stats` answers the contract's shape to the bearer, with no media type, and costs
    /// the round nothing it counts.** The route is read between two turns on the serving loop.
    ///
    /// **Mutations.** Drop the credential check in `answer_stats`: the unauthenticated control
    /// answers 200. Require a `Content-Type` for the route: the first request answers 415.
    #[test]
    fn the_stats_route_answers_the_bearer_the_contract_shape_and_refuses_everyone_else() {
        let host = hosted(vec![0, 1, 2, 3, 7]);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let answer_for = |request: String| {
            let waiting = client(address, request);
            let answered = host.serve_round(None).expect("a round");
            (answered.len(), waiting.join().expect("the client thread"))
        };

        let (counted, ok) = answer_for(bare_get("/v1/stats", Some(&credential)));
        assert_eq!(counted, 0, "a stats ask is not an answered request");
        assert_eq!(status_of(&ok), 200, "{ok}");
        let (head, body) = split_answer(&ok);
        assert!(head.contains("Content-Type: application/json"), "{head}");
        assert!(body.starts_with("{\"uptime_ms\":"), "{body}");
        let model = format!(
            "\"models\":[{{\"name\":\"{LOCAL_MODEL}\",\"seats\":{{\"total\":{},\"busy\":0}},\
             \"kv\":{{\"blocks_total\":64,\"blocks_free\":60,\"blocks_used\":4,\"window_tokens\":{HOSTED_WINDOW}}},\
             \"prefix_cache\":null,\"preemption\":{{\"preempted\":0,\"resumed\":0,\"capacity_stops\":0,\
             \"longest_wait_ms\":0,\"turns\":0,\"turns_lost\":0,\"turns_waited\":0,\"stood_ms\":0}},\"drafter_attached\":false,\"start\":null,\
             \"requests\":[]}}]}}",
            host.seats()
        );
        assert!(body.ends_with(&model), "{body}");

        // No credential, and a wrong one: the refusal every other route gives.
        let (_, none) = answer_for(bare_get("/v1/stats", None));
        let (_, wrong) = answer_for(bare_get("/v1/stats", Some("not-the-credential")));
        assert_eq!(status_of(&none), 401, "{none}");
        assert_eq!(status_of(&wrong), 401, "{wrong}");
        assert!(!none.contains("uptime_ms") && !wrong.contains("uptime_ms"));

        // Only GET: the same target by POST does not exist.
        let (_, post) =
            answer_for(wire_request(&credential, "{}").replace("/v1/serve", "/v1/stats"));
        assert_eq!(status_of(&post), 404, "{post}");
        let (_, metrics) = answer_for(bare_get("/metrics", Some(&credential)));
        assert_eq!(status_of(&metrics), 404, "{metrics}");
    }

    /// **`GET /v1/models` and `GET /v1/models/{id}` answer the bearer the OpenAI model objects the
    /// `model` field accepts, and everyone else what `/v1/stats` answers them.** An unknown id is
    /// the OpenAI `404` error object.
    ///
    /// **Mutations.** Drop the credential check in `answer_models`: the unauthenticated controls
    /// answer 200. List `LOCAL_MODEL` under another name: the single-id request answers 404.
    #[test]
    fn the_models_route_lists_what_the_model_field_accepts_and_refuses_everyone_else() {
        let host = hosted(vec![0, 1, 2, 3, 7]);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let answer_for = |request: String| {
            let waiting = client(address, request);
            let answered = host.serve_round(None).expect("a round");
            (answered.len(), waiting.join().expect("the client thread"))
        };
        let created = host.started_unix;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_secs());
        assert_eq!(
            now.saturating_sub(created).min(60),
            now.saturating_sub(created)
        );
        assert_ne!(created, 0);
        let object = format!(
            "{{\"id\":\"{LOCAL_MODEL}\",\"object\":\"model\",\"created\":{created},\
             \"owned_by\":\"tentaforge\"}}"
        );

        let (counted, list) = answer_for(bare_get("/v1/models", Some(&credential)));
        assert_eq!(counted, 0, "a models ask is not an answered request");
        assert_eq!(status_of(&list), 200, "{list}");
        let (head, body) = split_answer(&list);
        assert!(head.contains("Content-Type: application/json"), "{head}");
        assert_eq!(body, format!("{{\"object\":\"list\",\"data\":[{object}]}}"));

        let (_, one) = answer_for(bare_get(
            &format!("/v1/models/{LOCAL_MODEL}"),
            Some(&credential),
        ));
        assert_eq!(status_of(&one), 200, "{one}");
        assert_eq!(split_answer(&one).1, object);

        let (_, unknown) = answer_for(bare_get("/v1/models/no-such-model", Some(&credential)));
        assert_eq!(status_of(&unknown), 404, "{unknown}");
        let (_, error) = split_answer(&unknown);
        assert!(
            error.starts_with("{\"error\":{\"message\":\"no such model\","),
            "{error}"
        );
        assert!(error.contains("\"code\":\"model_not_found\""), "{error}");

        // No credential and a wrong one: the refusal `/v1/stats` gives, for the list and the id.
        for target in ["/v1/models", "/v1/models/no-such-model"] {
            let (_, none) = answer_for(bare_get(target, None));
            let (_, wrong) = answer_for(bare_get(target, Some("not-the-credential")));
            assert_eq!(status_of(&none), 401, "{none}");
            assert_eq!(status_of(&wrong), 401, "{wrong}");
            assert!(!none.contains(LOCAL_MODEL) && !wrong.contains(LOCAL_MODEL));
        }

        // Only GET: the same target by POST does not exist.
        let (_, post) =
            answer_for(wire_request(&credential, "{}").replace("/v1/serve", "/v1/models"));
        assert_eq!(status_of(&post), 404, "{post}");
    }

    /// **A request waiting for its seat is listed as queued, beside a stats ask read in the same
    /// round**, and the request is still served afterwards.
    #[test]
    fn the_stats_route_lists_a_waiting_request_as_queued_and_does_not_disturb_it() {
        let host = hosted(vec![0, 1, 2, 3, 7]);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let chat = wire_request(&credential, &identifier_body(&[0, 1, 2], 5, ""));
        // Both are connected and written before the round starts, in this order, so the round
        // reads the generation first and the ask second, before anything is seated.
        let (chat_sent, chat_client) = connected_client(address, chat);
        chat_sent.recv().expect("the generation is written");
        let (stats_sent, stats_client) =
            connected_client(address, bare_get("/v1/stats", Some(&credential)));
        stats_sent.recv().expect("the ask is written");
        let answered = host.serve_round(None).expect("a round");
        let stats = stats_client.join().expect("the stats client");
        let generation = chat_client.join().expect("the generation client");
        assert_eq!(answered.len(), 1, "{answered:?}");
        assert_eq!(status_of(&generation), 200, "{generation}");
        let (_, body) = split_answer(&stats);
        assert!(
            body.contains(
                "\"requests\":[{\"id\":\"queued-1\",\"phase\":\"queued\",\"prompt_tokens\":0,\
                 \"generated_tokens\":0,\"kv_blocks\":0,\"max_tokens\":5,\"waiting_for\":\"seat\",\"waited_ms\""
            ),
            "{body}"
        );
    }

    /// A generation body over token identifiers, which is what step 5 parses without `--framing`.
    fn identifier_body(prompt: &[usize], max_tokens: usize, extra: &str) -> String {
        format!(
            "{{\"service\":\"generation\",\"model\":\"{LOCAL_MODEL}\",\"max_tokens\":{max_tokens},\
             {extra}\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}",
            prompt_as_identifiers(prompt)
        )
    }

    /// The head and the body of an answer, split at the one blank line that separates them.
    fn split_answer(answer: &str) -> (&str, &str) {
        answer
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("an HTTP answer has a head and a body: {answer:?}"))
    }

    /// The status code of an answer, refusing rather than defaulting when there is not one.
    fn status_of(answer: &str) -> u16 {
        answer
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse::<u16>().ok())
            .unwrap_or_else(|| panic!("an HTTP answer starts with a status: {answer:?}"))
    }

    /// **The engine, answering a request that arrived from outside the process.**
    ///
    /// This is the test the round exists for, and it is a run rather than an assertion: a
    /// `ServingHost` this binary composed is bound to a real port, a real client on another thread
    /// writes real HTTP bytes to it, and what comes back up the socket is compared **byte for
    /// byte** with the answer body the core renders for the outcome the entry produced.
    ///
    /// Then the same request is made the way `tenta run` makes one — through
    /// [`serve_through_entry`], off a prompt rather than off a socket — and the two are compared on
    /// the recorded **step trace** and on the committed text. Two entrances that both answered
    /// `Ok` prove nothing about whether they did the same thing; two entrances whose traces are
    /// identical did.
    #[test]
    fn a_request_from_outside_the_process_is_answered_through_this_binarys_own_entry() {
        let prompt = [0_usize, 1, 2];
        let script = vec![0, 1, 2, 3, 7];
        let host = hosted(script.clone());
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();

        // The routes are the core's table and not a second spelling of it here. All are named,
        // because a startup line that announced one of two told an operator the other did not
        // exist. The two encoder routes (TF-P02-079) are answered by this binary's entry too; with
        // no encoder model installed they refuse by naming the missing port.
        assert_eq!(
            host.routes(),
            vec![
                ("POST", "/v1/serve"),
                ("POST", "/v1/chat/completions"),
                ("POST", "/v1/embeddings"),
                ("POST", "/v1/rerank"),
                ("GET", "/v1/stats"),
                ("GET", "/v1/models"),
            ]
        );

        let body = identifier_body(&prompt, 5, "");
        let waiting = client(address, wire_request(&credential, &body));
        let answered = host.serve_one().expect("the listener accepted");
        let answer = waiting.join().expect("the client thread");

        let Answered::Served { outcome, .. } = answered else {
            panic!("a well-formed request is served: {answer:?}");
        };
        let ServingOutcome::Generated(over_socket) = &*outcome else {
            panic!("a generation request answers with a generation");
        };

        // What the client actually holds, against what the core says this outcome renders as. A
        // field the writer drops, a truncated body or a wrong `Content-Length` fails here.
        let expected = tenta_serving::wire::write_generation(
            over_socket.request().get(),
            over_socket.reasoning(),
            over_socket.text(),
            over_socket.prompt_tokens(),
            over_socket.generated_tokens(),
            &over_socket.trace().render(),
            over_socket.measurement_point(),
        );
        let (head, delivered) = split_answer(&answer);
        assert_eq!(
            head,
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                 Connection: close",
                expected.len()
            ),
            "the answer's head: {answer:?}"
        );
        assert_eq!(delivered, expected, "the answer's body: {answer:?}");

        // And the same request off the command line, through the same entry.
        let (over_command_line, _) = serve(script, &prompt, 4, Selection::Greedy)
            .expect("the command line's request is served");
        assert_eq!(
            over_socket.trace().distinct(),
            over_command_line.answer.trace().distinct(),
            "the socket and the command line took different steps"
        );
        assert_eq!(
            over_socket.text(),
            over_command_line.answer.text(),
            "the socket and the command line committed different text"
        );
        assert_eq!(
            over_socket.generated_tokens(),
            over_command_line.answer.generated_tokens()
        );
        assert_eq!(
            over_socket.measurement_point(),
            over_command_line.answer.measurement_point()
        );
    }

    /// **A request from outside the process can ask for a temperature and a seed, and gets them.**
    ///
    /// `tenta run` grew `--temperature`, `--top-p` and `--seed` on 2026-08-26; a server whose
    /// clients could not ask the same question would be a narrower door than the command line, and
    /// the answer would be the argmax whatever the body said.
    ///
    /// The proof is a comparison rather than a claim: the same temperature and seed asked for over
    /// the socket and asked for on the command line commit the **same tokens**, and both differ
    /// from what the greedy program commits for the same script.
    #[test]
    fn a_request_from_outside_the_process_can_ask_for_a_temperature_and_a_seed() {
        let prompt = [0_usize, 1, 2];
        let script = vec![0, 1, 2, 3, 7];
        let host = hosted(script.clone());
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();

        let body = identifier_body(&prompt, 5, "\"temperature\":0.5,\"top_p\":0.9,\"seed\":7,");
        let waiting = client(address, wire_request(&credential, &body));
        let answered = host.serve_one().expect("the listener accepted");
        let answer = waiting.join().expect("the client thread");
        let Answered::Served { outcome, .. } = answered else {
            panic!("a well-formed request is served: {answer:?}");
        };
        let ServingOutcome::Generated(sampled) = &*outcome else {
            panic!("a generation request answers with a generation");
        };
        assert_eq!(status_of(&answer), 200, "{answer:?}");

        let asked = RequestedSampling::declared(Some("0.5"), Some("0.9"), Some("7"), None)
            .expect("a declared sampling");
        let (over_command_line, _) =
            serve_asking(script.clone(), &prompt, 4, asked).expect("the same request, asked for");
        assert_eq!(
            sampled.text(),
            over_command_line.answer.text(),
            "the body's temperature and seed did not reach step 19 the way the flags do"
        );
        assert_eq!(
            over_command_line.sampling_program, "device-sampled",
            "the core installed the greedy program for a request that asked for a temperature"
        );

        // And the sampled answer is not the greedy one, so the fields changed something.
        let (greedy, _) =
            serve(script, &prompt, 4, Selection::Greedy).expect("the greedy request is served");
        assert_ne!(
            sampled.text(),
            greedy.answer.text(),
            "the temperature and the seed committed exactly what the argmax commits, so the body's \
             fields reached nothing"
        );
    }

    /// **Every bound this server reads bytes under is refused on the socket, not in a comment.**
    ///
    /// The bounds themselves are `tenta_serving::HttpLimits::strict` and their reader is tested in
    /// the core. What is tested here is the layer this round added: that the **binary's** host
    /// installs them, enforces them and stays up afterwards. A server that fell over on the first
    /// malformed request would be a server one client can take down.
    ///
    /// Every case asserts the status the client was told **and** the refusal the host handed back,
    /// so a refusal that wrote one status and reported another fails here.
    #[test]
    fn the_hosts_own_limits_refuse_on_the_socket_and_the_server_stays_up() {
        let host = hosted(vec![0, 1, 2, 3, 7]);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let limits = host.limits();
        // The shipped constructor really installs the shipped bounds. `bound_with` exists so this
        // suite can name a shorter idle bound, and this is what stops it becoming a way for a
        // shipped path to name a wider anything.
        //
        // The bounds are `HttpLimits::carrying` over this deployment's own window rather than
        // `strict` flat: a body has to be able to carry a prompt the cache was cut to hold, and a
        // megabyte was not that for a long context. Everything except the body bound is still
        // `strict`, and the body bound is still a number this fixture can compute rather than one
        // the caller chose.
        assert_eq!(
            limits,
            HttpLimits::carrying(host.context_window()),
            "`ServingHost::bound` did not bind with the bounds this deployment declares"
        );

        // The bound this server declares, and one byte past it. Declared from the limit rather
        // than written again, so a limit that moves moves this with it.
        let oversized = limits.max_body_bytes.saturating_add(1);
        let refusals: Vec<(&str, String, u16)> = vec![
            (
                "a body larger than the limit, refused from the header before a byte of it arrives",
                format!(
                    "POST /v1/serve HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {credential}\r\n\
                     Content-Type: application/json\r\nContent-Length: {oversized}\r\n\r\n"
                ),
                413,
            ),
            (
                "a route this server does not have",
                "GET /metrics HTTP/1.1\r\nHost: x\r\n\r\n".to_owned(),
                404,
            ),
            (
                "a media type this server does not read",
                {
                    let body = identifier_body(&[0, 1, 2], 5, "");
                    format!(
                        "POST /v1/serve HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer \
                         {credential}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n\
                         {body}",
                        body.len()
                    )
                },
                415,
            ),
            (
                "a header with no name",
                "POST /v1/serve HTTP/1.1\r\n: nothing\r\n\r\n".to_owned(),
                400,
            ),
            (
                "an HTTP version this server does not answer on",
                "POST /v1/serve HTTP/9.9\r\nHost: x\r\n\r\n".to_owned(),
                505,
            ),
            (
                "chunked transfer, refused rather than read as though there were no body",
                "POST /v1/serve HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
                    .to_owned(),
                400,
            ),
            (
                "a bearer this deployment did not mint",
                wire_request("not-the-credential", &identifier_body(&[0, 1, 2], 5, "")),
                401,
            ),
        ];

        for (what, request, expected) in refusals {
            let waiting = client(address, request);
            let answered = host.serve_one().expect("the listener accepted");
            let answer = waiting.join().expect("the client thread");
            let Answered::Refused(refusal) = answered else {
                panic!("{what} was served rather than refused: {answer:?}");
            };
            assert_eq!(refusal.http_status(), expected, "{what}: {answer:?}");
            assert_eq!(status_of(&answer), expected, "{what}: {answer:?}");
            // The public reason and nothing else: a limit or a level named to a client is a limit
            // a client can aim at.
            let (_, body) = split_answer(&answer);
            assert_eq!(
                body,
                format!(
                    "{{\"error\":\"{}\",\"status\":{expected}}}",
                    refusal.public_reason()
                ),
                "{what}: {answer:?}"
            );
        }

        // Seven refusals later the server is still a server: a well-formed request is answered.
        let waiting = client(
            address,
            wire_request(&credential, &identifier_body(&[0, 1, 2], 5, "")),
        );
        let answered = host.serve_one().expect("the listener accepted");
        let answer = waiting.join().expect("the client thread");
        assert!(
            matches!(answered, Answered::Served { .. }),
            "the server stopped answering after being sent malformed input: {answer:?}"
        );
        assert_eq!(status_of(&answer), 200, "{answer:?}");
    }

    /// One chat-completions POST to a host and what came back: the outcome the host reported and
    /// the raw answer. The path is the real one a client uses.
    fn chat_post(host: &ServingHost, body: &str) -> (Answered, String) {
        let address = host.address().expect("the listener's address");
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            host.credential(),
            body.len()
        );
        let waiting = client(address, request);
        let answered = host.serve_one().expect("the listener accepted");
        (answered, waiting.join().expect("the client thread"))
    }

    fn hosted_with_ceiling(script: Vec<u32>, ceiling: u64) -> ServingHost {
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::new(script).expect("a scripted executor"),
        ));
        let resident = ResidentServing::over_ports(
            ports(),
            executor as tenta_serving::SharedExecutor,
            versions(),
            HOSTED_WINDOW,
        )
        .with_max_output_tokens(MaxOutputTokens::new(ceiling).expect("a ceiling in range"));
        ServingHost::bound(
            resident,
            "127.0.0.1:0",
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            false,
        )
        .expect("a bound server")
    }

    /// **A body without `max_tokens` is answered, up to the serve's output ceiling.** It was
    /// `500 internal refusal` ("no level of the hierarchy declares `max-tokens`"): `configuration()`
    /// bounded the key and declared no value, and an earlier version of this test pinned that as
    /// fail-closed. The owner overruled it: the ceiling stands in for the silent request.
    #[test]
    fn a_chat_body_without_max_tokens_generates_up_to_the_ceiling_and_finishes_with_length() {
        let host = hosted_with_ceiling(vec![0; 40], 3);
        let body = format!(
            "{{\"model\":\"{LOCAL_MODEL}\",\"messages\":[{{\"role\":\"user\",\"content\":\"0,1\"}}]}}"
        );
        let (answered, answer) = chat_post(&host, &body);
        assert!(matches!(answered, Answered::Served { .. }), "{answer}");
        assert_eq!(status_of(&answer), 200, "{answer}");
        assert!(answer.contains("\"finish_reason\":\"length\""), "{answer}");
        assert!(answer.contains("\"completion_tokens\":3"), "{answer}");
    }

    /// The silent request is clamped by the free window: the ceiling is half of the 4096-token
    /// pinned window (2048), and a 3000-token prompt leaves only 1096 positions.
    #[test]
    fn a_silent_request_is_clamped_by_the_free_context_window() {
        let host = hosted_with_ceiling(vec![0; 5000], 2048);
        let content = vec!["0"; 3000].join(",");
        let body = format!(
            "{{\"model\":\"{LOCAL_MODEL}\",\"messages\":[{{\"role\":\"user\",\"content\":\"{content}\"}}]}}"
        );
        let (answered, answer) = chat_post(&host, &body);
        assert!(
            matches!(answered, Answered::Served { .. }),
            "{answered:?} {answer}"
        );
        assert!(
            answer.contains(&format!("\"completion_tokens\":{}", 4096 - 3000)),
            "{answer}"
        );
        assert!(answer.contains("\"finish_reason\":\"length\""), "{answer}");
    }

    /// With room to spare the silent request runs to the half-window ceiling, not to the window.
    #[test]
    fn a_silent_request_stops_at_half_the_window() {
        let host = hosted(vec![0; 5000]);
        let body = format!(
            "{{\"model\":\"{LOCAL_MODEL}\",\"messages\":[{{\"role\":\"user\",\"content\":\"0,1\"}}]}}"
        );
        let (_, answer) = chat_post(&host, &body);
        assert!(answer.contains("\"completion_tokens\":2048"), "{answer}");
        assert!(answer.contains("\"finish_reason\":\"length\""), "{answer}");
    }

    /// `max_completion_tokens` is the same field under its newer name.
    #[test]
    fn max_completion_tokens_is_accepted_as_the_limit() {
        let host = hosted_with_ceiling(vec![0; 40], 8);
        let body = format!(
            "{{\"model\":\"{LOCAL_MODEL}\",\"max_completion_tokens\":2,\
             \"messages\":[{{\"role\":\"user\",\"content\":\"0,1\"}}]}}"
        );
        let (answered, answer) = chat_post(&host, &body);
        assert!(matches!(answered, Answered::Served { .. }), "{answer}");
        assert!(answer.contains("\"completion_tokens\":2"), "{answer}");
        assert!(answer.contains("\"finish_reason\":\"length\""), "{answer}");
    }

    /// An explicit number above the ceiling keeps the existing rule: a named 400, not a clamp.
    #[test]
    fn an_explicit_max_tokens_above_the_ceiling_is_a_400() {
        let host = hosted_with_ceiling(vec![0; 40], 4);
        let body = format!(
            "{{\"model\":\"{LOCAL_MODEL}\",\"max_tokens\":5,\
             \"messages\":[{{\"role\":\"user\",\"content\":\"0,1\"}}]}}"
        );
        let (answered, answer) = chat_post(&host, &body);
        assert!(matches!(answered, Answered::Refused(_)), "{answer}");
        assert_eq!(status_of(&answer), 400, "{answer}");
    }

    /// Streaming, with no `max_tokens`: the stream opens, ends with a `length` chunk and `[DONE]`.
    #[test]
    fn a_streaming_chat_body_without_max_tokens_streams_up_to_the_ceiling() {
        let host = hosted_with_ceiling(vec![0; 40], 3);
        let body = format!(
            "{{\"model\":\"{LOCAL_MODEL}\",\"stream\":true,\
             \"messages\":[{{\"role\":\"user\",\"content\":\"0,1\"}}]}}"
        );
        let (_, answer) = chat_post(&host, &body);
        assert_eq!(status_of(&answer), 200, "{answer}");
        assert!(answer.contains("\"finish_reason\":\"length\""), "{answer}");
        assert!(answer.contains("[DONE]"), "{answer}");
    }

    /// `stream_options.include_usage` through the seated round (the loop `tenta serve` runs): the
    /// stream's frames carry `"usage":null` and the closing event, written from the connection
    /// after the seat is gone, is the closing chunk, the usage frame and the sentinel. Without the
    /// option the same stream carries no `"usage":null` and no frame without choices.
    #[test]
    fn include_usage_reaches_the_stream_of_a_seated_round() {
        let streamed = |options: &str| {
            let host = hosted_with_ceiling(vec![0; 40], 3);
            let address = host.address().expect("the listener's address");
            let body = format!(
                "{{\"model\":\"{LOCAL_MODEL}\",\"stream\":true{options},\
                 \"messages\":[{{\"role\":\"user\",\"content\":\"0,1\"}}]}}"
            );
            let request = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {}\r\n\
                 Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                host.credential(),
                body.len()
            );
            let (arrived, waiting) = connected_client(address, request);
            arrived.recv().expect("the client connected and wrote");
            host.serve_round(Some(1)).expect("a round of one client");
            waiting.join().expect("the client thread")
        };
        let with = streamed(",\"stream_options\":{\"include_usage\":true}");
        assert_eq!(status_of(&with), 200, "{with}");
        let frames: Vec<&str> = with
            .lines()
            .filter(|line| line.starts_with("data: "))
            .collect();
        let [.., closing, usage, sentinel] = frames.as_slice() else {
            panic!("a stream ends with a closing chunk, a usage frame and the sentinel: {with}");
        };
        assert_eq!(*sentinel, "data: [DONE]", "{with}");
        assert!(
            usage.contains("\"choices\":[],\"usage\":{\"prompt_tokens\":"),
            "{with}"
        );
        assert!(usage.contains("\"completion_tokens\":3"), "{with}");
        let disabled = r#""speculation":{"mode":"off","reason":"disabled for this model"}"#;
        assert!(closing.contains(disabled), "{with}");
        assert!(
            closing.contains("\"finish_reason\":\"length\"") && closing.contains("\"usage\":null"),
            "{with}"
        );
        for frame in &frames[..frames.len() - 2] {
            assert!(frame.contains("\"usage\":null"), "{frame}");
        }
        let without = streamed("");
        assert!(without.contains(disabled), "{without}");
        assert!(!without.contains("\"usage\":null"), "{without}");
        assert!(!without.contains("\"choices\":[]"), "{without}");
    }

    /// **No omitted-field combination of a plain chat request is a 500.** Every optional field is
    /// left out, in turn and all together, and each body is answered `200`.
    #[test]
    fn no_omitted_field_of_a_plain_chat_request_is_a_500() {
        let messages = "\"messages\":[{\"role\":\"user\",\"content\":\"0,1\"}]";
        let optional = [
            "\"max_tokens\":2",
            "\"temperature\":0.5",
            "\"top_p\":0.9",
            "\"seed\":7",
            "\"stop\":[\"zz\"]",
            "\"n\":1",
            "\"stream\":false",
        ];
        let mut bodies = vec![format!("{{\"model\":\"{LOCAL_MODEL}\",{messages}}}")];
        for field in optional {
            bodies.push(format!(
                "{{\"model\":\"{LOCAL_MODEL}\",{messages},{field}}}"
            ));
        }
        bodies.push(format!(
            "{{\"model\":\"{LOCAL_MODEL}\",{messages},{}}}",
            optional.join(",")
        ));
        for body in bodies {
            let host = hosted_with_ceiling(vec![0; 40], 3);
            let (_, answer) = chat_post(&host, &body);
            assert_eq!(status_of(&answer), 200, "{body} -> {answer}");
        }
    }

    #[test]
    fn an_http_host_keeps_the_default_output_ceiling() {
        let host = hosted(vec![0; 8]);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let waiting = client(
            address,
            wire_request(&credential, &body_for(LOCAL_MODEL, &[0, 1], 2049)),
        );
        let answered = host.serve_one().expect("the listener accepted");
        let _ = waiting.join().expect("the client thread");
        assert!(matches!(
            answered,
            Answered::Refused(ServingRefusal::OverrideExceedsCapability {
                key: "max-tokens",
                requested: 2049,
                admitted: 2048,
                ..
            })
        ));
    }

    #[test]
    fn an_http_host_uses_its_explicit_output_ceiling() {
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::new(vec![0, 1, 2, 3, END_OF_SEQUENCE]).expect("a scripted executor"),
        ));
        let resident = ResidentServing::over_ports(
            ports(),
            executor as tenta_serving::SharedExecutor,
            versions(),
            16_384,
        )
        .with_max_output_tokens(MaxOutputTokens::new(2048).expect("the explicit policy"));
        let host = ServingHost::bound(
            resident,
            "127.0.0.1:0",
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            false,
        )
        .expect("a bound server");
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let waiting = client(
            address,
            wire_request(&credential, &body_for(LOCAL_MODEL, &[0, 1], 2048)),
        );
        let answered = host.serve_one().expect("the listener accepted");
        let response = waiting.join().expect("the client thread");
        assert!(matches!(answered, Answered::Served { .. }), "{response:?}");
        assert_eq!(status_of(&response), 200, "{response}");
    }

    /// The credential is the process's own, and a `Debug` of the host does not carry it.
    ///
    /// `PresentedCredential` has no public rendering precisely so the material cannot reach a log
    /// line or a panic message. `ServingHost` holds one and hands it out on purpose, so the one
    /// place it could leak by accident — the derived `Debug` this type deliberately does not
    /// derive — is asserted against.
    #[test]
    fn the_hosts_credential_does_not_reach_its_debug() {
        let host = hosted(vec![0, 1, 2, 3, 7]);
        let credential = host.credential().to_owned();
        assert!(
            !credential.is_empty(),
            "a server that presents no credential authenticates nobody"
        );
        let rendered = format!("{host:?}");
        assert!(
            !rendered.contains(&credential),
            "the host's Debug carries the credential: {rendered}"
        );
    }

    /// A host over bounds a test names, so the idle bound can be exercised without waiting out the
    /// shipped one.
    fn hosted_with(limits: HttpLimits, script: Vec<u32>) -> ServingHost {
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::new(script).expect("a scripted executor"),
        ));
        let resident = ResidentServing::over_ports(
            ports(),
            executor as tenta_serving::SharedExecutor,
            versions(),
            HOSTED_WINDOW,
        );
        ServingHost::bound_with(
            resident,
            "127.0.0.1:0",
            limits,
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            false,
        )
        .expect("a bound server")
    }

    /// **One connection that says nothing does not own the server.**
    ///
    /// The accept loop is single-threaded, so a connection that never finishes its request is not
    /// one slow client — it is the whole server. Until 2026-08-26 every bound this transport had
    /// was a bound on **size**, and a client that sends no bytes crosses none of them: an `nc` that
    /// connected and stopped held `HttpRequest::read_from` blocked in `read` for as long as it
    /// liked, and every other client waited behind it in the backlog.
    ///
    /// The proof is a run. A real client connects, writes half a request line, and then keeps the
    /// socket open and silent; the server has to come back with a refusal on its own, and answer
    /// the next client afterwards.
    ///
    /// **The bound is exercised at 200 ms and asserted at its shipped value separately**, because
    /// a suite that waits ten seconds to prove a bound exists is a suite that stops being run. The
    /// mutation record for this test notes what a removed bound does: with `max_idle_millis` at
    /// zero this test does not fail, it **hangs** — which is the defect itself, and is recorded as
    /// a `timeout` exit rather than as a failing assertion.
    #[test]
    fn a_connection_that_says_nothing_does_not_hold_the_server() {
        assert!(
            HttpLimits::strict().max_idle_millis > 0,
            "the shipped server has no bound on how long a connection may say nothing"
        );

        let host = hosted_with(
            HttpLimits::strict().with_max_idle_millis(200),
            vec![0, 1, 2, 3, 7],
        );
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();

        let (release, released) = std::sync::mpsc::channel::<()>();
        let stalling = std::thread::spawn(move || {
            use std::io::Write;
            let mut stream = std::net::TcpStream::connect(address).expect("a connected client");
            // Half a request line and no more: legal so far, and never finished.
            stream
                .write_all(b"POST /v1/serve HTTP/1.1\r\nHost: x\r\n")
                .expect("the half request is written");
            // Held open until the test is done with it, which is what makes this a stall rather
            // than a disconnect: a closed socket the reader already handles.
            let _ = released.recv();
            drop(stream);
        });

        let started = std::time::Instant::now();
        let answered = host.serve_one().expect("the listener accepted");
        let waited = started.elapsed();
        let Answered::Refused(refusal) = answered else {
            panic!("a request that never arrived was served");
        };
        assert!(
            waited < std::time::Duration::from_secs(5),
            "the server waited {waited:?} on a connection that sent nothing, so the idle bound \
             did not reach the socket"
        );
        assert!(
            refusal.to_string().contains("header") || refusal.to_string().contains("request line"),
            "the refusal does not say where the connection went silent: {refusal}"
        );

        let _ = release.send(());
        stalling.join().expect("the stalling client thread");

        // And the server is still a server: the next client is answered.
        let waiting = client(
            address,
            wire_request(&credential, &identifier_body(&[0, 1, 2], 5, "")),
        );
        let answered = host.serve_one().expect("the listener accepted");
        let answer = waiting.join().expect("the client thread");
        assert!(
            matches!(answered, Answered::Served { .. }),
            "the server stopped answering after a stalled connection: {answer:?}"
        );
        assert_eq!(status_of(&answer), 200, "{answer:?}");
    }

    // -----------------------------------------------------------------------
    // Several models in one server (ADR-0034 Stage 3, S7)
    // -----------------------------------------------------------------------

    /// **The traced series keeps the most recent steps and no more** (the S6/S7 review's ninth
    /// finding).
    ///
    /// `tenta gate` takes the series after every pass; `tenta serve --diagnostics gate-trace` never takes
    /// it, and the series grew by one entry per token for as long as the server ran. The bound is
    /// on the oldest end, because what a diagnostic is asked for after the fact is the recent
    /// past.
    ///
    /// **Mutation.** Remove the `pop_front` loop from `record_observed_decode_step`: the series
    /// keeps every step and the first assertion below names the count.
    #[test]
    fn the_traced_series_keeps_the_most_recent_steps_and_no_more() {
        let _ = take_decode_steps();
        let beyond = 10_u64;
        for micros in 0..(MOST_RECENT_TRACED_STEPS as u64 + beyond) {
            record_observed_decode_step(Duration::from_micros(micros), None);
        }
        let kept = take_decode_steps();
        assert_eq!(
            kept.len(),
            MOST_RECENT_TRACED_STEPS,
            "a series nobody takes grew past its bound"
        );
        // The call is the second of the three, and each step here carries its own index as one, so
        // which steps were dropped is readable rather than merely counted.
        assert_eq!(
            kept[0].1, beyond as u32,
            "the steps dropped were not the oldest ones"
        );
        assert_eq!(
            kept[kept.len() - 1].1,
            MOST_RECENT_TRACED_STEPS as u32 + beyond as u32 - 1,
            "the most recent step was not kept"
        );
        assert!(
            take_decode_steps().is_empty(),
            "taking the series did not empty it"
        );
    }

    /// **A server over several named models, each with its own script, seats and step log.**
    ///
    /// Built out of exactly what `tenta serve --model a=… --model b=…` builds one out of: one
    /// `ResidentServing` per model over its own executor, and `ServingHost::bound_over`. Each
    /// executor writes its own mark into the shared log on every decode step, so the order the
    /// **models** stepped in is readable; `stepped` inside one executor only says which of that
    /// model's seats stepped.
    #[allow(clippy::type_complexity)]
    fn hosted_models(
        models: &[(&str, char, u32, Vec<u32>)],
    ) -> (
        ServingHost,
        Rc<RefCell<String>>,
        Vec<Rc<RefCell<ScriptedExecutor>>>,
    ) {
        let log = Rc::new(RefCell::new(String::new()));
        let mut built = Vec::new();
        let mut executors = Vec::new();
        for (name, mark, seats, script) in models {
            let executor = Rc::new(RefCell::new(
                ScriptedExecutor::new(script.clone())
                    .expect("a scripted executor")
                    .seating(*seats)
                    .marking(*mark, &log),
            ));
            executors.push(Rc::clone(&executor));
            built.push((
                (*name).to_owned(),
                ResidentServing::over_ports(
                    ports(),
                    executor as tenta_serving::SharedExecutor,
                    versions(),
                    HOSTED_WINDOW,
                ),
            ));
        }
        let mut host = ServingHost::bound_over(
            built,
            "127.0.0.1:0",
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            false,
        )
        .expect("a bound server over several models");
        // every turn costs the same, so the rotation these tests read is the rule's, never a loaded clock's
        host.charge_every_turn_alike();
        (host, log, executors)
    }

    /// **One name is one model, and a model with no name is no model** (S7).
    ///
    /// Both refusals stand in `bound_with_over`, which is the road every constructor reaches, and
    /// neither had a witness: the S6/S7 review deleted each in turn and every suite stayed green.
    /// `parse_from` refuses two `--model` flags under one name as well, and that is the point —
    /// this is the constructor's own guard, for the callers that do not come off a command line,
    /// and a guard nothing holds is a guard that leaves with the next edit.
    ///
    /// **Mutation.** Delete either arm of the name loop in [`ServingHost::bound_with_over`] and
    /// its case below is bound rather than refused.
    #[test]
    fn a_server_refuses_two_models_under_one_name_and_a_model_under_none() {
        let scripted = || {
            ResidentServing::over_ports(
                ports(),
                Rc::new(RefCell::new(
                    ScriptedExecutor::new(vec![0; 4]).expect("a scripted executor"),
                )) as tenta_serving::SharedExecutor,
                versions(),
                HOSTED_WINDOW,
            )
        };
        let bind = |models: Vec<(String, ResidentServing)>| {
            ServingHost::bound_over(
                models,
                "127.0.0.1:0",
                Selection::Greedy,
                DeclaredFraming::of_token_identifiers(),
                false,
            )
        };
        let same = bind(vec![
            ("a".to_owned(), scripted()),
            ("a".to_owned(), scripted()),
        ])
        .expect_err("two models declared under one name");
        assert_eq!(same.kind(), io::ErrorKind::InvalidInput);
        assert!(
            same.to_string().contains("under the name `a`"),
            "{same}: the refusal does not name the name two models share"
        );

        let unnamed = bind(vec![(String::new(), scripted())])
            .expect_err("a model served under the empty name");
        assert_eq!(unnamed.kind(), io::ErrorKind::InvalidInput);
        assert!(
            unnamed.to_string().contains("empty name"),
            "{unnamed}: the refusal does not say the name was empty"
        );

        // The control: two models under two names are a server, so what the two cases above
        // refuse is the name and not the second model.
        let both = bind(vec![
            ("a".to_owned(), scripted()),
            ("b".to_owned(), scripted()),
        ])
        .expect("two models under two names are a server");
        assert_eq!(both.models().len(), 2);
    }

    /// **A group of replicas** (TF-P02-109): `copies` compositions of one scripted model under one
    /// name, each over an executor of its own with its own mark in the shared log, each declared on
    /// `target`.
    #[allow(clippy::type_complexity)]
    fn hosted_replicas(
        name: &str,
        scripts: &[(char, u32, Vec<u32>, &str)],
    ) -> io::Result<(ServingHost, Rc<RefCell<String>>)> {
        hosted_replicas_with(name, scripts, |_, executor| executor)
    }

    /// [`hosted_replicas`], each replica's executor shaped by `shape` (given its index).
    fn hosted_replicas_with(
        name: &str,
        scripts: &[(char, u32, Vec<u32>, &str)],
        shape: impl Fn(usize, ScriptedExecutor) -> ScriptedExecutor,
    ) -> io::Result<(ServingHost, Rc<RefCell<String>>)> {
        let log = Rc::new(RefCell::new(String::new()));
        let replicas = scripts
            .iter()
            .enumerate()
            .map(|(index, (mark, seats, script, target))| {
                let executor = Rc::new(RefCell::new(shape(
                    index,
                    ScriptedExecutor::new(script.clone())
                        .expect("a scripted executor")
                        .seating(*seats)
                        .marking(*mark, &log),
                )));
                ResidentServing::over_ports(
                    ports(),
                    executor as tenta_serving::SharedExecutor,
                    versions(),
                    HOSTED_WINDOW,
                )
                .on_target(target)
            })
            .collect();
        let host = ServingHost::bound_replicated_over(
            vec![(name.to_owned(), replicas)],
            "127.0.0.1:0",
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            false,
        )?;
        Ok((host, log))
    }

    /// **Replicas under one name answer alike and share the load** (TF-P02-109): four clients ask
    /// for `m`, two replicas of one seat each hold two apiece, every answer is the one script's
    /// bit for bit, and both replicas stepped — so the name is one model to a client and two
    /// executors to the host.
    ///
    /// **Mutation.** Route every request to the first replica (take `candidates[0]`) and the log
    /// holds one mark; route to the last and it holds the other; answer from a replica with
    /// another script and the four answers differ.
    #[test]
    fn replicas_under_one_name_answer_alike_and_both_serve() {
        // A script is consumed across requests, so each replica holds enough rows for the two
        // requests it may be given.
        let script = [0, 0, 0, END_OF_SEQUENCE].repeat(4);
        let (host, log) = hosted_replicas(
            "m",
            &[
                ('a', 1, script.clone(), "gfx1201"),
                ('b', 1, script, "gfx1201"),
            ],
        )
        .expect("a bound group of two replicas");
        assert_eq!(host.models().len(), 2);
        let address = host.address().expect("the bound address");
        let credential = host.credential().to_owned();
        let mut clients = Vec::new();
        for _ in 0..4 {
            let (arrived, client) =
                connected_client(address, wire_request(&credential, &body_for("m", &[0], 8)));
            arrived.recv().expect("a client connected and wrote");
            clients.push(client);
        }
        let answered = host.serve_round(Some(4)).expect("a round of four clients");
        assert_eq!(answered.len(), 4, "{answered:?}");
        let answers: Vec<String> = clients
            .into_iter()
            .map(|client| client.join().expect("a client"))
            .collect();
        for answer in &answers {
            assert_eq!(status_of(answer), 200, "{answer}");
            assert!(split_answer(answer).1.contains("AAA"), "{answer}");
        }
        // The request number is each replica's own counter, as each model's is; the text and the
        // token counts are the answer.
        let bodies: Vec<String> = answers
            .iter()
            .map(|answer| {
                let body = split_answer(answer).1;
                let at = body.find("\"text\"").expect("a text field");
                let end = body.find("\"trace\"").expect("a trace field");
                body[at..end].to_owned()
            })
            .collect();
        assert!(
            bodies.windows(2).all(|pair| pair[0] == pair[1]),
            "the same request was answered differently by different replicas: {bodies:?}"
        );
        let stepped = log.borrow();
        assert!(
            stepped.contains('a') && stepped.contains('b'),
            "one replica served everything: {stepped}"
        );
    }

    /// **The replicas of one name compute at once** (TF-P02-117, ADR-0061 P2): two replicas of
    /// one seat each, each decode step on a device the two share (a [`DeviceMeeting`]: a step stays on it until
    /// another replica's step is on it too, put down with the host baton as a plugin step word's crossing is), two
    /// clients (one a replica, by the router). Two steps are on the device together, and the two answers are the one
    /// script's, bit for bit, in the same order every run.
    ///
    /// No wall-clock window is asserted (AMD's ask of 2026-11-17: a full `cargo test -p tenta` on a loaded Mac once had a
    /// step wait out a ten-second meeting for the other replica's): the meeting waits a minute, and what is held is that
    /// two steps were on the device together at least once and the answers are alike, whatever the load.
    ///
    /// **Mutation.** Step the group one replica after another (`drive_replicas` running its bodies in a loop on
    /// this thread): no step ever finds another on the device, and the most at once is 1. Hold the baton across the device
    /// time: the same.
    #[test]
    fn replica_steps_overlap_in_time_and_answer_alike() {
        let script = [0, 0, 0, 0, END_OF_SEQUENCE].to_vec();
        let meeting = DeviceMeeting::new(Duration::from_secs(60));
        let spans = Rc::new(RefCell::new(Vec::new()));
        let (host, _log) = hosted_replicas_with(
            "m",
            &[
                ('a', 1, script.clone(), "gfx1201"),
                ('b', 1, script, "gfx1201"),
            ],
            |_, executor| executor.meeting_on(&meeting).spanning(&spans),
        )
        .expect("a bound group of two replicas");
        let address = host.address().expect("the bound address");
        let credential = host.credential().to_owned();
        let mut clients = Vec::new();
        for _ in 0..2 {
            let (arrived, client) =
                connected_client(address, wire_request(&credential, &body_for("m", &[0], 8)));
            arrived.recv().expect("a client connected and wrote");
            clients.push(client);
        }
        let answered = host.serve_round(Some(2)).expect("a round of two clients");
        assert_eq!(answered.len(), 2, "{answered:?}");
        let answers: Vec<String> = clients
            .into_iter()
            .map(|client| client.join().expect("a client"))
            .collect();
        for answer in &answers {
            assert_eq!(status_of(answer), 200, "{answer}");
            assert!(split_answer(answer).1.contains("AAAA"), "{answer}");
        }
        let spans = spans.borrow();
        let of = |mark: char| -> Vec<(Instant, Instant)> {
            spans
                .iter()
                .filter(|(held, _, _)| *held == mark)
                .map(|(_, from, to)| (*from, *to))
                .collect()
        };
        let (a, b) = (of('a'), of('b'));
        // The first token is the prompt's deciding row; four decode steps follow it.
        assert_eq!((a.len(), b.len()), (4, 4), "{spans:?}");
        // A paced step ends only when another replica's step is on the device too: the replicas computed at once
        // when two steps were on it together.
        assert_eq!(
            meeting.most_at_once(),
            2,
            "the replicas' steps never overlapped"
        );
    }

    /// **A replica whose card is lost answers `503` and the other replica's client is served**
    /// (TF-P02-117, TF-P02-113): replica `b`'s second decode step answers `DeviceLost`. Its client
    /// is told `503 device_lost`; replica `a`'s client gets its whole answer; the round returns
    /// rather than waiting on the lost replica. The scripted replicas share no plugin session; the
    /// one session the AMD and NVIDIA replicas share fences only the lost card's device since
    /// TF-P02-121 (`a_lost_device_ends_only_its_replica_in_one_session` in the serving crate). What
    /// this shows is the round's own rule.
    ///
    /// **Mutation.** Let a replica's refusal stop the whole group (drain every replica's seats on
    /// any member's failure): `a`'s client is refused too and the first assertion fails.
    #[test]
    fn a_lost_replica_answers_503_and_the_other_serves() {
        let script = [0, 0, 0, END_OF_SEQUENCE].to_vec();
        let (host, _log) = hosted_replicas_with(
            "m",
            &[
                ('a', 1, script.clone(), "gfx1201"),
                ('b', 1, script, "gfx1201"),
            ],
            |index, executor| {
                let executor = executor.paced(Duration::from_millis(5));
                if index == 1 {
                    executor.losing_device_at(1)
                } else {
                    executor
                }
            },
        )
        .expect("a bound group of two replicas");
        let address = host.address().expect("the bound address");
        let credential = host.credential().to_owned();
        let mut clients = Vec::new();
        for _ in 0..2 {
            let (arrived, client) =
                connected_client(address, wire_request(&credential, &body_for("m", &[0], 8)));
            arrived.recv().expect("a client connected and wrote");
            clients.push(client);
        }
        let answered = host.serve_round(Some(2)).expect("a round of two clients");
        assert_eq!(answered.len(), 2, "{answered:?}");
        let mut statuses: Vec<u16> = clients
            .into_iter()
            .map(|client| {
                let answer = client.join().expect("a client");
                let status = status_of(&answer);
                if status == 503 {
                    assert!(answer.contains("device_lost"), "{answer}");
                } else {
                    assert!(split_answer(&answer).1.contains("AAA"), "{answer}");
                }
                status
            })
            .collect();
        statuses.sort_unstable();
        assert_eq!(statuses, vec![200, 503]);
    }

    /// The `/v1/stats` body of `host`, asked between two rounds.
    fn stats_body(host: &ServingHost) -> String {
        let address = host.address().expect("the bound address");
        let waiting = client(address, bare_get("/v1/stats", Some(host.credential())));
        let _answered = host.serve_round(None).expect("a stats round");
        let answer = waiting.join().expect("the stats client");
        assert_eq!(status_of(&answer), 200, "{answer}");
        split_answer(&answer).1.to_owned()
    }

    /// `count` clients of `m`, connected and written before the round, and the round's answers.
    fn round_of(host: &ServingHost, count: usize, body: &str) -> Vec<String> {
        let address = host.address().expect("the bound address");
        let credential = host.credential().to_owned();
        let mut clients = Vec::new();
        for _ in 0..count {
            let (arrived, client) = connected_client(address, wire_request(&credential, body));
            arrived.recv().expect("a client connected and wrote");
            clients.push(client);
        }
        let answered = host.serve_round(Some(count)).expect("a round");
        assert_eq!(answered.len(), count, "{answered:?}");
        clients
            .into_iter()
            .map(|client| client.join().expect("a client"))
            .collect()
    }

    /// **A lost replica's seated request ends with `device_lost`, its queued one is served by the
    /// live replica, and later requests go to the live replica only** (TF-P02-121). Two replicas
    /// of one seat each; replica `b`'s second decode step loses its card. Four clients: one seated
    /// and one queued on each. `b`'s seated client is told `503 device_lost`; the three others
    /// get the one script's whole answer from `a`, as without the fault; `/v1/stats` marks `b`
    /// lost; a later round's requests are all `a`'s and `b` never steps again.
    ///
    /// **Mutation.** Let the drain refuse a lost replica's queue instead of moving it (an empty
    /// live list in `drain_lost_replicas`): `b`'s queued client is answered `503` and the first
    /// assertion fails. (Routing a new request to `b` anyway is caught by the same drain before
    /// `b` is asked anything, which the last assertion witnesses.)
    #[test]
    fn a_lost_replica_s_queue_goes_to_the_live_replica_and_new_requests_skip_it() {
        let script = [0, 0, 0, 0, END_OF_SEQUENCE].repeat(6);
        let asked_lost = Rc::new(std::cell::Cell::new(0));
        let (host, log) = hosted_replicas_with(
            "m",
            &[
                ('a', 1, script.clone(), "gfx1201"),
                ('b', 1, script, "gfx1201"),
            ],
            |index, executor| {
                if index == 1 {
                    executor.losing_device_at(1).counting_lost_asks(&asked_lost)
                } else {
                    executor
                }
            },
        )
        .expect("a bound group of two replicas");
        let body = body_for("m", &[0], 8);
        let answers = round_of(&host, 4, &body);
        let mut statuses: Vec<u16> = answers.iter().map(|answer| status_of(answer)).collect();
        statuses.sort_unstable();
        assert_eq!(statuses, vec![200, 200, 200, 503], "{answers:?}");
        for answer in &answers {
            if status_of(answer) == 503 {
                assert!(answer.contains("device_lost"), "{answer}");
            } else {
                assert!(split_answer(answer).1.contains("AAAA"), "{answer}");
            }
        }
        let stats = stats_body(&host);
        assert!(
            stats.contains("\"replica\":0,\"state\":\"serving\"")
                && stats.contains("\"replica\":1,\"state\":\"lost\""),
            "{stats}"
        );
        let stepped_by_b = log.borrow().matches('b').count();
        let asked_before = asked_lost.get();
        for answer in round_of(&host, 2, &body) {
            assert_eq!(status_of(&answer), 200, "{answer}");
            assert!(split_answer(&answer).1.contains("AAAA"), "{answer}");
        }
        assert_eq!(
            log.borrow().matches('b').count(),
            stepped_by_b,
            "the lost replica stepped again"
        );
        assert_eq!(
            asked_lost.get(),
            asked_before,
            "a new request was routed to the lost replica"
        );
    }

    /// **A replica whose card is found lost at its seat hands the request to the live replica**
    /// (TF-P02-121): `b` is lost before it serves anything, so its first seat reservation answers
    /// `DeviceLost`; nothing was written, and the request is served by `a` after `a`'s own client.
    ///
    /// **Mutation.** Drop the seat arm (answer the refusal as any other): the client routed to `b`
    /// is told `503` (verified).
    #[test]
    fn a_replica_lost_at_its_seat_hands_the_request_to_the_live_one() {
        let script = [0, 0, 0, END_OF_SEQUENCE].repeat(4);
        let (host, log) = hosted_replicas_with(
            "m",
            &[
                ('a', 1, script.clone(), "gfx1201"),
                ('b', 1, script, "gfx1201"),
            ],
            |index, executor| {
                if index == 1 {
                    executor.lost_from_the_start()
                } else {
                    executor
                }
            },
        )
        .expect("a bound group of two replicas");
        for answer in round_of(&host, 2, &body_for("m", &[0], 8)) {
            assert_eq!(status_of(&answer), 200, "{answer}");
            assert!(split_answer(&answer).1.contains("AAA"), "{answer}");
        }
        assert!(!log.borrow().contains('b'), "{}", log.borrow());
        assert!(stats_body(&host).contains("\"replica\":1,\"state\":\"lost\""));
    }

    /// **A streamed answer cut by a lost card ends with the `device_lost` error event, never with
    /// replayed output** (TF-P02-121, TF-P02-113): two streaming chat clients, one a replica; `b`
    /// loses its card after its first token. Its client's stream (head `200`, already sent) ends
    /// with the error event and no `[DONE]`; `a`'s client gets its whole stream.
    #[test]
    fn a_streamed_answer_on_a_lost_replica_ends_with_the_error_event() {
        let script = [0, 0, 0, 0, END_OF_SEQUENCE].repeat(6);
        let (host, _log) = hosted_replicas_with(
            "m",
            &[
                ('a', 1, script.clone(), "gfx1201"),
                ('b', 1, script, "gfx1201"),
            ],
            |index, executor| {
                if index == 1 {
                    executor.losing_device_at(1)
                } else {
                    executor
                }
            },
        )
        .expect("a bound group of two replicas");
        let address = host.address().expect("the bound address");
        let body = "{\"model\":\"m\",\"stream\":true,\"max_tokens\":8,\
                    \"messages\":[{\"role\":\"user\",\"content\":\"0\"}]}";
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            host.credential(),
            body.len()
        );
        let mut clients = Vec::new();
        for _ in 0..2 {
            let (arrived, client) = connected_client(address, request.clone());
            arrived.recv().expect("a client connected and wrote");
            clients.push(client);
        }
        let answered = host.serve_round(Some(2)).expect("a round of two clients");
        assert_eq!(answered.len(), 2, "{answered:?}");
        let answers: Vec<String> = clients
            .into_iter()
            .map(|client| client.join().expect("a client"))
            .collect();
        let (cut, whole): (Vec<&String>, Vec<&String>) = answers
            .iter()
            .partition(|answer| answer.contains("device_lost"));
        assert_eq!((cut.len(), whole.len()), (1, 1), "{answers:?}");
        assert_eq!(status_of(cut[0]), 200, "{}", cut[0]);
        assert!(!cut[0].contains("[DONE]"), "{}", cut[0]);
        assert!(whole[0].contains("[DONE]"), "{}", whole[0]);
    }

    /// **When every replica is lost a request is told `503 device_lost` at once** (TF-P02-121):
    /// both replicas lose their card on their second step; their clients are told so, `/v1/stats`
    /// marks both lost, and a later request is refused before any replica is asked.
    #[test]
    fn when_every_replica_is_lost_a_request_is_told_503_device_lost() {
        let script = [0, 0, 0, 0, END_OF_SEQUENCE].repeat(6);
        let (host, log) = hosted_replicas_with(
            "m",
            &[
                ('a', 1, script.clone(), "gfx1201"),
                ('b', 1, script, "gfx1201"),
            ],
            |_, executor| executor.losing_device_at(1),
        )
        .expect("a bound group of two replicas");
        let body = body_for("m", &[0], 8);
        for answer in round_of(&host, 2, &body) {
            assert_eq!(status_of(&answer), 503, "{answer}");
            assert!(answer.contains("device_lost"), "{answer}");
        }
        let stats = stats_body(&host);
        assert!(
            stats.contains("\"replica\":0,\"state\":\"lost\"")
                && stats.contains("\"replica\":1,\"state\":\"lost\""),
            "{stats}"
        );
        let stepped = log.borrow().len();
        for answer in round_of(&host, 1, &body) {
            assert_eq!(status_of(&answer), 503, "{answer}");
            assert!(answer.contains("device_lost"), "{answer}");
        }
        assert_eq!(log.borrow().len(), stepped, "a lost replica was asked");
    }

    /// **A queued request goes to the replica that frees first, and a running one never moves**
    /// (TF-P02-109): replica `a` runs a long script, `b` a short one, one seat each. The first two
    /// clients are seated on `a` and `b`; the next two queue behind them, one on each. When `b`
    /// finishes, the request queued behind the long `a` is sent to `b`, so three answers are the
    /// short script's and the one that started on `a` is still the long script's.
    ///
    /// **Mutation.** Drop the rebalancing pass and the request queued on `a` waits for the long
    /// answer (two long answers, two short ones); move a seated request and the long answer is
    /// cut.
    #[test]
    fn a_queued_request_moves_to_the_replica_that_frees_first_and_a_running_one_stays() {
        let (host, _log) = hosted_replicas(
            "m",
            &[
                (
                    'a',
                    1,
                    [vec![0; 20], vec![END_OF_SEQUENCE]].concat(),
                    "gfx1201",
                ),
                ('b', 1, [2, 2, END_OF_SEQUENCE].repeat(3), "gfx1201"),
            ],
        )
        .expect("a bound group of two replicas");
        let address = host.address().expect("the bound address");
        let credential = host.credential().to_owned();
        let mut clients = Vec::new();
        for _ in 0..4 {
            let (arrived, client) =
                connected_client(address, wire_request(&credential, &body_for("m", &[0], 60)));
            arrived.recv().expect("a client connected and wrote");
            clients.push(client);
        }
        let answered = host.serve_round(Some(4)).expect("a round of four clients");
        assert_eq!(answered.len(), 4, "{answered:?}");
        let answers: Vec<String> = clients
            .into_iter()
            .map(|client| client.join().expect("a client"))
            .collect();
        for answer in &answers {
            assert_eq!(status_of(answer), 200, "{answer}");
        }
        let short = answers
            .iter()
            .filter(|answer| {
                split_answer(answer).1.contains("CC") && !split_answer(answer).1.contains("AAAA")
            })
            .count();
        let long = answers
            .iter()
            .filter(|answer| split_answer(answer).1.contains("AAAAAAAA"))
            .count();
        assert_eq!(
            (short, long),
            (3, 1),
            "the request queued behind the long answer did not move: {answers:?}"
        );
    }

    /// **A group of replicas on mixed GPU targets, on different pins or of one is refused by name
    /// before the socket is bound** (TF-P02-109).
    ///
    /// **Mutation.** Skip `admit_group` and the first two cases are bound.
    #[test]
    fn a_group_of_mixed_targets_or_one_replica_is_refused_by_name() {
        let script = vec![0, END_OF_SEQUENCE];
        let mixed = hosted_replicas(
            "m",
            &[
                ('a', 1, script.clone(), "gfx1201"),
                ('b', 1, script.clone(), "gfx1100"),
            ],
        )
        .expect_err("two targets in one group");
        assert!(mixed.to_string().contains("mixed GPU targets"), "{mixed}");
        let undeclared = ServingHost::bound_replicated_over(
            vec![(
                "m".to_owned(),
                (0..2)
                    .map(|_| {
                        ResidentServing::over_ports(
                            ports(),
                            Rc::new(RefCell::new(
                                ScriptedExecutor::new(script.clone()).expect("a scripted executor"),
                            )) as tenta_serving::SharedExecutor,
                            versions(),
                            HOSTED_WINDOW,
                        )
                    })
                    .collect(),
            )],
            "127.0.0.1:0",
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            false,
        )
        .expect_err("replicas that declare no target");
        assert!(
            undeclared.to_string().contains("no GPU target"),
            "{undeclared}"
        );
        // The control: the same two replicas on one target are a server.
        assert!(
            hosted_replicas(
                "m",
                &[
                    ('a', 1, script.clone(), "gfx1201"),
                    ('b', 1, script, "gfx1201")
                ]
            )
            .is_ok()
        );
    }

    /// An OpenAI-shaped request naming `model`, over token identifiers, on the route that echoes
    /// the model's name back in the answer.
    fn chat_request_for(
        credential: &str,
        model: &str,
        prompt: &[usize],
        max_tokens: usize,
    ) -> String {
        let body = format!(
            "{{\"model\":\"{model}\",\"max_tokens\":{max_tokens},\
             \"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}",
            prompt_as_identifiers(prompt)
        );
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
             Authorization: Bearer {credential}\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }

    /// A generation body naming `model`, over token identifiers.
    fn body_for(model: &str, prompt: &[usize], max_tokens: usize) -> String {
        format!(
            "{{\"service\":\"generation\",\"model\":\"{model}\",\"max_tokens\":{max_tokens},\
             \"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}",
            prompt_as_identifiers(prompt)
        )
    }

    /// **A request is answered by the model its own `model` field names, and by no other** (S7).
    ///
    /// The two models answer different scripts, so the answers themselves say which composition
    /// served each request: `a` spells `AAA` and `b` spells `CCC`. Both requests go down the same
    /// socket, in one round, and are told apart by nothing but the name in the body.
    ///
    /// **Mutation.** Route every request to the first model — drop the `position` and take index
    /// zero — and `b`'s client is answered `AAA`. Route by arrival order and the two answers swap
    /// whenever the clients do.
    #[test]
    fn a_request_is_answered_by_the_model_its_name_selects() {
        let (host, _log, _executors) = hosted_models(&[
            ("a", 'a', 1, vec![0, 0, 0, END_OF_SEQUENCE]),
            ("b", 'b', 1, vec![2, 2, 2, END_OF_SEQUENCE]),
        ]);
        let address = host.address().expect("the bound address");
        let credential = host.credential().to_owned();
        // **Both clients are connected and have written before the round starts**, which is what
        // `connected_client` is for: a round's second accept does not block, so a client that had
        // not arrived yet would simply not be in this round. See its own documentation.
        let (arrived, first) =
            connected_client(address, wire_request(&credential, &body_for("a", &[0], 8)));
        arrived
            .recv()
            .expect("the first client connected and wrote");
        let (arrived, second) =
            connected_client(address, wire_request(&credential, &body_for("b", &[0], 8)));
        arrived
            .recv()
            .expect("the second client connected and wrote");
        let answered = host.serve_round(Some(2)).expect("a round of two clients");
        assert_eq!(answered.len(), 2, "{answered:?}");
        let one = first.join().expect("the first client");
        let two = second.join().expect("the second client");
        assert_eq!(status_of(&one), 200, "{one}");
        assert_eq!(status_of(&two), 200, "{two}");
        assert!(
            split_answer(&one).1.contains("AAA"),
            "the request for `a` was not answered by `a`: {one}"
        );
        assert!(
            split_answer(&two).1.contains("CCC"),
            "the request for `b` was not answered by `b`: {two}"
        );
    }

    /// **The OpenAI-shaped surface echoes the model that answered, per model** (S7).
    ///
    /// `/v1/chat/completions` repeats the request's `model` on every answer, and with several
    /// models that name has to be the one that answered rather than one the server wrote down
    /// once. Both requests go down the same socket in one round.
    ///
    /// **Mutation.** Echo a name the server holds rather than the one the request named, or route
    /// both to the first model: the two answers then carry the same name and the same text.
    #[test]
    fn the_openai_shape_echoes_the_model_that_answered() {
        let (host, _log, _executors) = hosted_models(&[
            ("a", 'a', 1, vec![0, 0, END_OF_SEQUENCE]),
            ("b", 'b', 1, vec![2, 2, END_OF_SEQUENCE]),
        ]);
        let address = host.address().expect("the bound address");
        let credential = host.credential().to_owned();
        let (arrived, first) =
            connected_client(address, chat_request_for(&credential, "a", &[0], 4));
        arrived
            .recv()
            .expect("the first client connected and wrote");
        let (arrived, second) =
            connected_client(address, chat_request_for(&credential, "b", &[0], 4));
        arrived
            .recv()
            .expect("the second client connected and wrote");
        let answered = host.serve_round(Some(2)).expect("a round of two clients");
        assert_eq!(answered.len(), 2, "{answered:?}");
        let one = first.join().expect("the first client");
        let two = second.join().expect("the second client");
        assert_eq!(status_of(&one), 200, "{one}");
        assert_eq!(status_of(&two), 200, "{two}");
        assert!(split_answer(&one).1.contains("\"model\":\"a\""), "{one}");
        assert!(split_answer(&two).1.contains("\"model\":\"b\""), "{two}");
        assert!(split_answer(&one).1.contains("AA"), "{one}");
        assert!(split_answer(&two).1.contains("CC"), "{two}");
    }

    /// **A name this server does not serve is refused with the names it does** (S7).
    ///
    /// The existing `400` and the existing refusal — `RequestFieldUnknownVariant` over the `model`
    /// field — listing **every** loaded name, so a client that asked for the wrong one is told
    /// what to ask for. The round keeps its other clients: the request for `b` in the same round is
    /// answered.
    ///
    /// **Mutation.** Answer an unknown name out of the first model, or list one name instead of
    /// all of them: this fails.
    #[test]
    fn a_name_this_server_does_not_serve_is_refused_with_the_names_it_does() {
        let (host, _log, _executors) = hosted_models(&[
            ("a", 'a', 1, vec![0, END_OF_SEQUENCE]),
            ("b", 'b', 1, vec![2, 2, END_OF_SEQUENCE]),
        ]);
        let address = host.address().expect("the bound address");
        let credential = host.credential().to_owned();
        let (arrived, stranger) =
            connected_client(address, wire_request(&credential, &body_for("c", &[0], 4)));
        arrived.recv().expect("the stranger connected and wrote");
        let (arrived, known) =
            connected_client(address, wire_request(&credential, &body_for("b", &[0], 4)));
        arrived
            .recv()
            .expect("the known client connected and wrote");
        let answered = host.serve_round(Some(2)).expect("a round of two clients");
        assert_eq!(answered.len(), 2, "{answered:?}");
        let refused = stranger.join().expect("the stranger");
        assert_eq!(status_of(&refused), 400, "{refused}");
        // **The names are in the refusal**, which is what the operator's own line prints as
        // `detail=` and what a caller of the host reads; the wire body carries the public reason
        // alone, exactly as it did when one catalogue produced this refusal. Asserted on the
        // value, because `bad request` happens to contain the letters of these names.
        let listed = answered
            .iter()
            .find_map(|answer| match answer {
                Answered::Refused(ServingRefusal::RequestFieldUnknownVariant {
                    field: "model",
                    named,
                    known,
                }) if named == "c" => Some(known.clone()),
                _ => None,
            })
            .expect("the unknown name is refused as an unknown `model` variant");
        assert_eq!(
            listed,
            vec!["a".to_owned(), "b".to_owned()],
            "the refusal does not list every name this server was started with"
        );
        let served = known.join().expect("the known client");
        assert_eq!(
            status_of(&served),
            200,
            "an unknown name ended the round for everybody: {served}"
        );
        assert!(split_answer(&served).1.contains("CC"), "{served}");
    }

    /// **A model's catalogue answers its own name and refuses every other, listing them all** (S7).
    ///
    /// The routing above is the first of two: a request that reached a composition is resolved
    /// against **that** composition's catalogue, so a name that got past the router by any other
    /// road is refused at step 2 rather than answered by whichever model is holding it.
    ///
    /// **Mutation.** Make the catalogue answer any name, or list one name instead of all of them:
    /// this fails.
    #[test]
    fn a_models_catalogue_answers_its_own_name_and_no_other() {
        let names = vec!["a".to_owned(), "b".to_owned()];
        let named = ports().named("b", &names);
        let resolved = named.catalog.resolve("b").expect("`b` resolves on `b`");
        assert_eq!(
            resolved.owner,
            TenantId::new(LOCAL_TENANT).expect("the tenant")
        );
        let refusal = named
            .catalog
            .resolve("a")
            .expect_err("`a` is another model's name");
        match refusal {
            ServingRefusal::RequestFieldUnknownVariant {
                field: "model",
                named,
                known,
            } => {
                assert_eq!(named, "a");
                assert_eq!(known, names, "the refusal does not list every loaded name");
            }
            other => panic!("the catalogue refused with {other:?}"),
        }
        // And a composition that was never named keeps the one name every script already asks for.
        let plain = ports();
        assert!(plain.catalog.resolve(LOCAL_MODEL).is_ok());
        assert!(plain.catalog.resolve("b").is_err());
    }

    /// **Each model is seated against its own seat count, and no model is given another's** (S7).
    ///
    /// `a` declares one seat and `b` declares two. Three clients arrive at once — one for `a`, two
    /// for `b` — and all three are answered in one round, which a server holding one process-wide
    /// seat count of one could not do. The seats the host reports are the models' own, and the
    /// host's own figure is their sum, which is what bounds how many connections a round holds.
    ///
    /// **Mutation.** Seat every model against the host's total, or against the first model's
    /// count: with `a` seated against two the executor refuses the second step on a seat it never
    /// declared, and with `b` seated against one its second client is not answered in this round.
    #[test]
    fn each_model_is_seated_against_its_own_seat_count() {
        // `b` answers two requests at once out of one script, and two seats take their rows off
        // it interleaved, so every row it holds is the same token: which request read which row is
        // the scheduler's business and is not what this test is about.
        let (host, _log, executors) =
            hosted_models(&[("a", 'a', 1, vec![0; 6]), ("b", 'b', 2, vec![2; 12])]);
        assert_eq!(host.models()[0].seats(), 1);
        assert_eq!(host.models()[1].seats(), 2);
        assert_eq!(
            host.seats(),
            3,
            "the host holds the sum of its models' seats"
        );
        let address = host.address().expect("the bound address");
        let credential = host.credential().to_owned();
        let clients: Vec<_> = ["a", "b", "b"]
            .into_iter()
            .map(|name| {
                let (arrived, handle) =
                    connected_client(address, wire_request(&credential, &body_for(name, &[0], 3)));
                arrived.recv().expect("the client connected and wrote");
                handle
            })
            .collect();
        let answered = host.serve_round(Some(3)).expect("a round of three clients");
        assert_eq!(answered.len(), 3, "{answered:?}");
        for (index, client) in clients.into_iter().enumerate() {
            let answer = client.join().expect("a client");
            assert_eq!(status_of(&answer), 200, "client {index}: {answer}");
        }
        // **And `b`'s two requests were in flight at once**, which is the half a count cannot
        // show: its executor records the seat of every decode step, and two seats in flight
        // alternate rather than running one after the other. `a` has one seat and every step of
        // its own is on it.
        let stepped_a = executors[0].borrow().stepped.clone();
        let stepped_b = executors[1].borrow().stepped.clone();
        assert!(
            stepped_a.iter().all(|seat| *seat == 0),
            "`a` stepped on a seat it never declared: {stepped_a:?}"
        );
        let last_zero = stepped_b
            .iter()
            .rposition(|seat| *seat == 0)
            .expect("`b`'s first seat stepped");
        let first_one = stepped_b
            .iter()
            .position(|seat| *seat == 1)
            .expect("`b`'s second seat never stepped, so its two requests were not both seated");
        assert!(
            first_one < last_zero,
            "`b` answered one request and then the other rather than seating both: {stepped_b:?}"
        );
    }

    /// **One model's work does not hold another's: turns rotate** (S7).
    ///
    /// `a` generates eight tokens and `b` two. The shared log records which model each decode step
    /// belonged to, so what it holds is the rotation itself. The claim is not that both are
    /// answered — a queue answers both — it is that `b` stepped **before `a` had finished**, which
    /// is what "no head-of-line blocking of one model by another" means, and that no model ever
    /// took two turns in a row while the other had a request seated.
    ///
    /// **Mutation.** Give the turn to the first model with anything seated — drop the rotating
    /// cursor — and the log becomes `aaaaaaaabb`: `b` waits out the whole of `a`'s generation.
    ///
    /// **More clients than the server has seats**, since the S6/S7 review: two of the three are
    /// for `a`, which declares one seat, so one of them is queued for the whole of the first
    /// one's generation. That is the case the round used to get wrong — the queue spent the
    /// server's whole allowance and `b`'s connection was never read — and a version of this test
    /// that sent one client per seat could not see it. Bounding acceptance by the sum again
    /// leaves `b` unanswered and fails the count below.
    #[test]
    fn a_long_generation_on_one_model_does_not_hold_the_other() {
        let (host, log, _executors) = hosted_models(&[
            ("a", 'a', 1, vec![0; 64]),
            ("b", 'b', 1, vec![2, 2, END_OF_SEQUENCE]),
        ]);
        let address = host.address().expect("the bound address");
        let credential = host.credential().to_owned();
        let mut handles = Vec::new();
        for (name, tokens) in [("a", 8), ("a", 8), ("b", 2)] {
            let (arrived, handle) = connected_client(
                address,
                wire_request(&credential, &body_for(name, &[0], tokens)),
            );
            arrived.recv().expect("the client connected and wrote");
            handles.push(handle);
        }
        let answered = host.serve_round(Some(3)).expect("a round of three clients");
        // Counted before the clients are joined: a client this round never read would block its
        // thread for ever, and a test that hangs says nothing about what went wrong.
        assert_eq!(
            answered.len(),
            3,
            "a queue on `a` stopped `b`'s connection being read: {answered:?}"
        );
        for handle in handles {
            let answer = handle.join().expect("a client");
            assert_eq!(status_of(&answer), 200, "{answer}");
        }
        let log = log.borrow().clone();
        let last_a = log.rfind('a').expect("`a` stepped");
        let first_b = log.find('b').expect("`b` stepped");
        assert!(
            first_b < last_a,
            "`b` waited out the whole of `a`'s generation: {log}"
        );
        // While both were seated the turns alternate, which is the rotation itself. After `b`
        // finishes, `a` is the only model with anything seated and takes every remaining turn.
        let last_b = log.rfind('b').expect("`b` stepped");
        let both = &log[..=last_b];
        assert!(
            !both.contains("aa") && !both.contains("bb"),
            "a model took two turns in a row while the other had a request seated: {log}"
        );
        // **And `b`'s first token did not wait for the queue in front of it.** The round reads
        // again after every turn, so the connection to a model with a free seat is read one turn
        // after the model in front of it filled its own room — not after a generation, and not
        // never.
        assert!(
            log[..first_b].chars().filter(|step| *step == 'a').count() <= 2,
            "`b`'s first token waited on `a`'s queue: {log}"
        );
    }

    /// **A model's acceptance is bounded by its own capacity, never by the server's sum** (the
    /// S6/S7 review's first finding).
    ///
    /// Two models of one seat each, and three clients in the order `a`, `a`, `b`. The sum of the
    /// seats is two, so the second client alone spent the whole of what the round used to allow
    /// itself to hold — and `b`'s connection was then never read, never routed and never seated,
    /// although `b`'s own seat was free the entire time. Measured before the fix: the step log was
    /// `aaaaaaabaaaaaaa` and `b` was answered only after `a`'s **queue** had drained.
    ///
    /// What is asserted is the seating, not the answers: every model that has a client of its own
    /// steps in the first two turns of the round, which a server that reads no further than a sum
    /// cannot do.
    ///
    /// **Mutation.** Bound the accept loop by `self.seats()` over all the models again — a `held`
    /// that sums both models' open and waiting against one ceiling — and `b` is never read: this
    /// round answers two connections and the assertion below names the third.
    #[test]
    fn a_queue_on_one_model_does_not_stop_a_connection_to_another_being_read() {
        let (host, log, _executors) = hosted_models(&[
            ("a", 'a', 1, vec![0; 64]),
            ("b", 'b', 1, vec![2, 2, END_OF_SEQUENCE]),
        ]);
        let address = host.address().expect("the bound address");
        let credential = host.credential().to_owned();
        let mut handles = Vec::new();
        for (name, tokens) in [("a", 7), ("a", 7), ("b", 2)] {
            let (arrived, handle) = connected_client(
                address,
                wire_request(&credential, &body_for(name, &[0], tokens)),
            );
            arrived.recv().expect("the client connected and wrote");
            handles.push(handle);
        }
        let answered = host.serve_round(Some(3)).expect("a round of three clients");
        assert_eq!(
            answered.len(),
            3,
            "`b`'s connection was not read while `a` held a queue: {answered:?}"
        );
        let stepped = log.borrow().clone();
        // each model steps in the first two turns (which goes first is the fair turns' choice: by time taken)
        let first_two: String = stepped.chars().take(2).collect();
        assert!(
            first_two.contains('a') && first_two.contains('b'),
            "`b` was not seated beside `a`'s first client while `a`'s second waited: {stepped}"
        );
        // **And each answer names the model that produced it** (the S6/S7 review's ninth
        // finding): `flow_request` and `seat` are counted inside one model's own composition, and
        // the line `tenta serve` prints carried them under no name at all.
        let mut named: Vec<&str> = answered
            .iter()
            .filter_map(|answered| match answered {
                Answered::Served { model, .. } => Some(model.as_str()),
                Answered::Refused(_) => None,
            })
            .collect();
        named.sort_unstable();
        assert_eq!(
            named,
            ["a", "a", "b"],
            "the answers did not name the models that produced them"
        );
        for handle in handles {
            let answer = handle.join().expect("a client");
            assert_eq!(status_of(&answer), 200, "{answer}");
        }
    }

    /// A `ServingHost` whose executor declares `seats` seats, and the executor itself.
    ///
    /// The same composition [`hosted`] builds; the one difference is the seat count the executor
    /// declares, which is what `ConcurrentServing` sizes its slot pool from and what the round uses
    /// as its ceiling. The executor comes back too, because what a concurrency test has to read is
    /// the order the *steps* ran in, and only the executor saw that.
    fn hosted_seating(
        seats: u32,
        script: Vec<u32>,
    ) -> (ServingHost, Rc<RefCell<ScriptedExecutor>>) {
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::new(script)
                .expect("a scripted executor")
                .seating(seats),
        ));
        let resident = ResidentServing::over_ports(
            ports(),
            Rc::clone(&executor) as tenta_serving::SharedExecutor,
            versions(),
            HOSTED_WINDOW,
        );
        let host = ServingHost::bound(
            resident,
            "127.0.0.1:0",
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            false,
        )
        .expect("a bound server");
        (host, executor)
    }

    /// **A request the pool cannot promise its blocks yet waits for them instead of being refused**
    /// (TF-P02-026, dynamic pool phase 1): two seats over a pool that promises one request's worst
    /// case and not two, and two clients at once. The second is seated when the first gives its
    /// blocks back, on the connection it arrived on, and both are answered `200`; the steps show
    /// the second waited: every step ran on the one seat both took in turn. Before this the second
    /// was answered `429 too many requests` at once.
    ///
    /// **Mutation caught:** the waiting arm removed (the second is refused), or the request put
    /// back at the tail of the queue without stopping the seating (it is refused on the next try).
    #[test]
    fn a_request_short_of_blocks_waits_for_them_and_is_answered() {
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::new((0..24).map(|step| step % 2).collect())
                .expect("a scripted executor")
                .seating(2)
                // one request's worst case (three prompt tokens and the padding of one prefill
                // chunk, 259 positions) fits, two do not
                .budgeted(300),
        ));
        let resident = ResidentServing::over_ports(
            ports(),
            Rc::clone(&executor) as tenta_serving::SharedExecutor,
            versions(),
            HOSTED_WINDOW,
        );
        let host = ServingHost::bound(
            resident,
            "127.0.0.1:0",
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            false,
        )
        .expect("a bound server");
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let body = identifier_body(&[0, 1, 2], 4, "");
        let (first_arrived, first) = connected_client(address, wire_request(&credential, &body));
        let (second_arrived, second) = connected_client(address, wire_request(&credential, &body));
        for arrived in [&first_arrived, &second_arrived] {
            arrived
                .recv_timeout(std::time::Duration::from_secs(30))
                .expect("the client reached the listener");
        }
        let answers = host.serve_round(Some(2)).expect("the listener accepted");
        let first = first.join().expect("the first client thread");
        let second = second.join().expect("the second client thread");
        for answered in &answers {
            if let Answered::Refused(refusal) = answered {
                panic!("a request short of blocks was refused rather than kept waiting: {refusal}");
            }
        }
        assert_eq!(answers.len(), 2);
        assert_eq!(status_of(&first), 200, "{first}");
        assert_eq!(status_of(&second), 200, "{second}");
        // Both decoded one after the other, never interleaved: seated beside the first, the second's steps would run
        // between the first's (it may take the other seat, which holds no context, once the first is done)
        let stepped = executor.borrow().stepped.clone();
        assert_eq!(
            stepped.len(),
            6,
            "both requests ran their decode steps: {stepped:?}"
        );
        assert!(
            stepped.windows(2).filter(|pair| pair[0] != pair[1]).count() <= 1,
            "the second request stepped beside the first, whose blocks it could not be promised: \
             {stepped:?}"
        );
    }

    /// **A client that closes its connection while its request is queued for the pool's blocks is
    /// dropped from the queue and never seated** (TF-P02-026: the gap the ADR-0039 amendment's
    /// cancellation on disconnect left for a request that is not yet seated). The pool promises one
    /// request's worst case and not two; the second client sends its request and closes at once.
    /// The first is answered `200` and only its steps ran; the second is counted as a refusal of its
    /// transport, with nothing promised and nothing given back.
    ///
    /// The client shuts down both directions, which this side reads as the end of stream a
    /// half-closed writer also gives: both count as departed (`peer_closed`, merge review L4).
    ///
    /// **Mutation caught:** the queue's probe removed (the departed request is seated once the
    /// first gives its blocks back, and its decode steps run for a socket nobody reads). A client that asked for a stream
    /// leaves the queue as one that did not.
    #[test]
    fn a_client_that_leaves_while_queued_is_never_seated() {
        for leaves in [wire_request, streaming_request] {
            a_queued_client_leaves(leaves);
        }
    }

    /// The two clients of the test above, the second with a request made by `leaves`.
    fn a_queued_client_leaves(leaves: fn(&str, &str) -> String) {
        use std::io::Write;
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::new((0..24).map(|step| step % 2).collect())
                .expect("a scripted executor")
                .seating(2)
                .budgeted(300),
        ));
        let resident = ResidentServing::over_ports(
            ports(),
            Rc::clone(&executor) as tenta_serving::SharedExecutor,
            versions(),
            HOSTED_WINDOW,
        );
        let host = ServingHost::bound(
            resident,
            "127.0.0.1:0",
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            false,
        )
        .expect("a bound server");
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let body = identifier_body(&[0, 1, 2], 4, "");
        let (first_arrived, first) = connected_client(address, wire_request(&credential, &body));
        first_arrived
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("the first client reached the listener");
        {
            let mut leaving = std::net::TcpStream::connect(address).expect("a connected client");
            leaving
                .write_all(leaves(&credential, &body).as_bytes())
                .expect("the request is written");
            leaving.flush().expect("the request leaves this side");
            leaving
                .shutdown(std::net::Shutdown::Both)
                .expect("the client closes");
        }
        let answers = host.serve_round(Some(2)).expect("the listener accepted");
        let first = first.join().expect("the first client thread");
        assert_eq!(status_of(&first), 200, "{first}");
        assert_eq!(answers.len(), 2, "both requests are accounted for");
        assert!(
            answers.iter().any(|answered| matches!(
                answered,
                Answered::Refused(ServingRefusal::ClientDeparted {
                    during: "while the request was queued"
                })
            )),
            "the departed request was not counted as its client's departure"
        );
        let stepped = executor.borrow().stepped.clone();
        assert_eq!(
            stepped.len(),
            3,
            "the departed request was seated and stepped: {stepped:?}"
        );
    }

    /// **Every waiting request is seated in one pass, and their prompts share the first slice**
    /// (TF-P02-026, dynamic pool phase 2). Three clients wait when the round starts; seating writes
    /// none of a prompt, so all three are seated before the first turn, whose slice writes the
    /// three prompts, shortest first, before any decode step runs.
    ///
    /// **Mutation caught:** seating one request a pass (the `break` after a seat, TF-P02-095 S11's
    /// rule): the longest prompt, seated alone, is written first.
    #[test]
    fn every_waiting_request_is_seated_in_one_pass() {
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::new((0..24).map(|step| step % 2).collect())
                .expect("a scripted executor")
                .seating(3),
        ));
        let resident = ResidentServing::over_ports(
            ports(),
            Rc::clone(&executor) as tenta_serving::SharedExecutor,
            versions(),
            HOSTED_WINDOW,
        );
        let host = ServingHost::bound(
            resident,
            "127.0.0.1:0",
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            false,
        )
        .expect("a bound server");
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        // Longest first, each connected before the next, so the queue is in that order.
        let prompts: [Vec<usize>; 3] = [
            (0..40).map(|token| token % 3).collect(),
            (0..20).map(|token| token % 3).collect(),
            vec![0, 1, 2],
        ];
        let clients: Vec<_> = prompts
            .iter()
            .map(|prompt| {
                let body = identifier_body(prompt, 3, "");
                let (arrived, client) = connected_client(address, wire_request(&credential, &body));
                arrived
                    .recv_timeout(std::time::Duration::from_secs(30))
                    .expect("the client reached the listener");
                client
            })
            .collect();
        // The listener is read until it would block, so all three are waiting when seating runs.
        let answers = host.serve_round(Some(3)).expect("the listener accepted");
        for client in clients {
            let answer = client.join().expect("a client thread");
            assert_eq!(status_of(&answer), 200, "{answer}");
        }
        assert_eq!(answers.len(), 3);
        let held = executor.borrow();
        assert_eq!(held.prefilled.len(), 3, "{:?}", held.prefilled);
        // Shortest first is a choice among seated prompts, so it shows only if all three were
        // seated before the first slice: seated one a pass, the longest is written first.
        let lengths: Vec<usize> = held
            .prefilled
            .iter()
            .map(|(_, tokens, _)| *tokens)
            .collect();
        assert!(
            lengths.windows(2).all(|pair| pair[0] < pair[1]),
            "the prompts were not all seated before the first slice: {lengths:?}"
        );
        assert_eq!(
            held.prefilled_before_step.first(),
            Some(&3),
            "a decode step ran before every waiting prompt was written: {:?}",
            held.prefilled_before_step
        );
    }

    /// **A request that comes while a round is being handed out is seated behind the round, not between two of its rows**:
    /// three clients decode together, and a fourth calls behind the first row of their third round. The words that seat it
    /// wait for the round in flight, and the two rows not taken yet would stand ready for as long.
    ///
    /// **Mutation caught:** the round not asked for (`between_rounds` always true): the fourth is opened with two rows left.
    #[test]
    fn a_request_that_comes_inside_a_round_is_seated_behind_it() {
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::new(Vec::new())
                .expect("a scripted executor")
                .following_a_rule()
                .seating(4),
        ));
        let resident = ResidentServing::over_ports(
            ports().batching_decode(true),
            Rc::clone(&executor) as tenta_serving::SharedExecutor,
            versions(),
            HOSTED_WINDOW,
        );
        let host = ServingHost::bound(
            resident,
            "127.0.0.1:0",
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            false,
        )
        .expect("a bound server");
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let asked =
            |first: usize| wire_request(&credential, &identifier_body(&[first, 1, 2], 8, ""));
        executor.borrow_mut().rounds = Some(ScriptedRounds {
            caller: Some((address, asked(3))),
            ..ScriptedRounds::default()
        });
        let clients: Vec<_> = (0..3)
            .map(|first| {
                let (arrived, client) = connected_client(address, asked(first));
                arrived
                    .recv_timeout(Duration::from_secs(30))
                    .expect("the client reached the listener");
                client
            })
            .collect();
        let answers = host.serve_round(Some(4)).expect("the listener accepted");
        let mut rounds = { executor.borrow_mut().rounds.take() }.expect("the rounds");
        let fourth = rounds.called.take().expect("the fourth client called");
        for client in clients.into_iter().chain([fourth]) {
            let answer = client.join().expect("a client thread");
            assert_eq!(status_of(&answer), 200, "{answer}");
        }
        assert_eq!(answers.len(), 4);
        assert_eq!(rounds.left_at_open, [0; 4], "rows left as each was opened");
    }

    /// **Two requests are in flight at the same time, and the scheduler interleaves their steps.**
    ///
    /// This is the assertion the whole seat pool exists for, and it is deliberately about the
    /// *order the steps ran in* rather than about two answers arriving. Two answers prove only that
    /// a server answered twice, which a queue does. What proves concurrency is that the second
    /// request took a step **before the first had finished**, and the executor is the only thing
    /// that saw it: `ScriptedExecutor::stepped` records the seat of every decode step in order.
    ///
    /// So the assertion is that the record is not sorted — that slot 1 appears before the last
    /// occurrence of slot 0. A server that answered one connection and then the other would leave
    /// `[0, 0, 0, 1, 1, 1]`, which this refuses.
    ///
    /// **What it does not claim.** Nothing here is fusion: the two seats do not share a dispatch,
    /// they take turns. That is what a backend holding one queue can honestly offer and it is what
    /// `ConcurrentServing` implements; `co_batchable` carries which seats *could* share one.
    ///
    /// **Mutation.** Put the blocking listener back — make the round's second accept wait instead of
    /// answering `Ok(None)` — and the record becomes a run of one slot followed by a run of the
    /// other, because the first connection is answered before the second is accepted.
    #[test]
    fn two_requests_are_in_flight_at_once_and_their_steps_interleave() {
        // Long enough for both runs: neither `0` nor `1` is the end-of-sequence token, so neither
        // stops early and each takes its full budget.
        let (host, executor) = hosted_seating(2, (0..24).map(|step| step % 2).collect());
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let body = identifier_body(&[0, 1, 2], 4, "");

        // **Both clients are connected and have written before the round starts**, which is what
        // "both waiting when it stops blocking" means and what this test used to only assert in a
        // comment. See [`connected_client`] for what that cost.
        let (first_arrived, first) = connected_client(address, wire_request(&credential, &body));
        let (second_arrived, second) = connected_client(address, wire_request(&credential, &body));
        for (what, arrived) in [("first", &first_arrived), ("second", &second_arrived)] {
            arrived
                .recv_timeout(std::time::Duration::from_secs(30))
                .unwrap_or_else(|_| panic!("the {what} client never reached the listener"));
        }

        let answers = host.serve_round(Some(2)).expect("the listener accepted");
        let first = first.join().expect("the first client thread");
        let second = second.join().expect("the second client thread");

        assert_eq!(
            answers.len(),
            2,
            "one round seats every waiting client its seats have room for: {answers:?}"
        );
        // Named before the shapes are checked, because a refusal's own message says which floor
        // refused — the seat pool, the isolation gate or the tenant's concurrent bound — and the
        // assertion below would only say that an answer was not a generation.
        for answered in &answers {
            if let Answered::Refused(refusal) = answered {
                panic!("a connection was refused rather than seated beside the other: {refusal}");
            }
        }
        for (what, answered, answer) in [
            ("the first", &answers[0], &first),
            ("the second", &answers[1], &second),
        ] {
            let Answered::Served { outcome, .. } = answered else {
                panic!("{what} connection was refused: {answer:?}");
            };
            let ServingOutcome::Generated(generated) = &**outcome else {
                panic!("{what} connection did not answer a generation");
            };
            assert_eq!(status_of(answer), 200, "{what}: {answer:?}");
            assert_eq!(
                generated.generated_tokens(),
                4,
                "{what} connection ran its whole budget"
            );
        }

        let stepped = executor.borrow().stepped.clone();
        assert!(
            stepped.contains(&0) && stepped.contains(&1),
            "both seats took steps: {stepped:?}"
        );
        let last_of_the_first = stepped
            .iter()
            .rposition(|slot| *slot == 0)
            .expect("the first seat stepped");
        let first_of_the_second = stepped
            .iter()
            .position(|slot| *slot == 1)
            .expect("the second seat stepped");
        assert!(
            first_of_the_second < last_of_the_first,
            "the second request stepped only after the first had finished, which is a queue and \
             not two requests in flight: {stepped:?}"
        );
    }

    /// **A seat outside what the executor declared is refused, and the other client is unaffected.**
    ///
    /// The enforcement half of the seat count, asserted through the socket. The round's ceiling is
    /// the driver's seat count, so the way to reach a slot the executor will not answer for is to
    /// let the driver declare more seats than the executor admits steps on — which is exactly the
    /// state a backend declaration that outran its cache would be in, and is what [`seat_of`]
    /// refuses on either engine.
    ///
    /// What it proves is the part that matters for a server: the refusal lands on **that** client's
    /// socket with its own status, and the client beside it still gets its answer.
    #[test]
    fn a_step_on_a_seat_the_executor_did_not_declare_refuses_only_that_client() {
        // The driver is told two seats; the executor admits steps on one. The second request is
        // therefore seated — the driver has room — and refused on its first step.
        let (host, executor) = hosted_seating(2, (0..24).map(|step| step % 2).collect());
        executor.borrow_mut().seats = 1;
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let body = identifier_body(&[0, 1, 2], 4, "");

        // **Both clients are connected and written before the round starts**, which is what makes
        // the second one reach a second seat. With `client`, whether the second thread had reached
        // `connect` by the time the round began was the scheduler's business: under load the first
        // request was seated, served and released before the second arrived, so the second took
        // slot 0 as well, the executor answered it, and the assertion below read `(2, 0)`. Seen on
        // the pre-commit gate while another build shared the machine. `connected_client` exists for
        // exactly this and its own doc records the same failure in the test above; this one still
        // used `client`.
        let (first_arrived, first) = connected_client(address, wire_request(&credential, &body));
        let (second_arrived, second) = connected_client(address, wire_request(&credential, &body));
        for (what, arrived) in [("first", &first_arrived), ("second", &second_arrived)] {
            arrived
                .recv_timeout(std::time::Duration::from_secs(30))
                .unwrap_or_else(|_| panic!("the {what} client never reached the listener"));
        }

        let answers = host.serve_round(Some(2)).expect("the listener accepted");
        let first = first.join().expect("the first client thread");
        let second = second.join().expect("the second client thread");

        assert_eq!(
            answers.len(),
            2,
            "both connections were answered: {answers:?}"
        );
        // **And they were in flight at once**, which is the precondition the refusal needs: a
        // second seat is only reached when the first is still held. Two answers on the same slot
        // are a queue, and a queue cannot show what this test is about — so it fails here, naming
        // the reason, rather than at the count below where the message would blame the refusal.
        let slots: Vec<_> = answers
            .iter()
            .filter_map(|answered| match answered {
                Answered::Served { outcome, .. } => match outcome.as_ref() {
                    tenta_serving::ServingOutcome::Generated(answer) => Some(answer.slot()),
                    tenta_serving::ServingOutcome::Encoded(_)
                    | tenta_serving::ServingOutcome::Graph(_)
                    | _ => None,
                },
                Answered::Refused(_) => None,
            })
            .collect();
        assert!(
            slots.len() < 2 || slots[0] != slots[1],
            "both requests were served on the same slot, so they never overlapped and no second \
             seat was reached: {slots:?}"
        );
        let served = answers
            .iter()
            .filter(|answered| matches!(answered, Answered::Served { .. }))
            .count();
        let refused = answers
            .iter()
            .filter(|answered| matches!(answered, Answered::Refused(_)))
            .count();
        assert_eq!(
            (served, refused),
            (1, 1),
            "one client is answered and one is refused, not both of either: {answers:?}"
        );
        let statuses = [status_of(&first), status_of(&second)];
        assert!(
            statuses.contains(&200),
            "the client whose seat the executor admits is answered: {statuses:?}"
        );
        assert!(
            statuses.iter().any(|status| *status != 200),
            "the client whose seat the executor refuses is told so on its own socket: {statuses:?}"
        );
    }

    /// **Two connections at once are both answered, one after the other, over a one-seat host.**
    ///
    /// The companion of `two_requests_are_in_flight_at_once_and_their_steps_interleave` and the
    /// half that stays true when there is only one seat. [`hosted`] declares one — a script has one
    /// state — so the second connection cannot be seated beside the first and waits in the
    /// listener's backlog until the first is answered. Two `serve_one` calls is what that looks
    /// like from the outside.
    ///
    /// What this therefore proves, and what it deliberately does not: both clients get their own
    /// `200` and their own answer, from the same resident engine; neither is refused; and nothing
    /// here shows two requests being executed at the same time, because a one-seat composition
    /// does not do that. The two-seat one does, and the other test is where that is asserted.
    #[test]
    fn two_connections_at_once_are_both_answered_one_after_the_other() {
        // Six rows, no end-of-sequence among them, so neither run stops early and the script is
        // long enough for both.
        let host = hosted(vec![0, 1, 2, 3, 4, 5]);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let body = identifier_body(&[0, 1, 2], 3, "");

        // Both clients connect before either is accepted — established rather than asserted, the
        // same repair as in `two_requests_are_in_flight_at_once_and_their_steps_interleave`. This
        // one does not flake, because each `serve_one` blocks until a connection arrives and a late
        // second client is still accepted by the second call; the comment was a claim about the
        // code all the same.
        let (first_arrived, first) = connected_client(address, wire_request(&credential, &body));
        let (second_arrived, second) = connected_client(address, wire_request(&credential, &body));
        for (what, arrived) in [("first", &first_arrived), ("second", &second_arrived)] {
            arrived
                .recv_timeout(std::time::Duration::from_secs(30))
                .unwrap_or_else(|_| panic!("the {what} client never reached the listener"));
        }

        let one = host.serve_one().expect("the listener accepted the first");
        let two = host.serve_one().expect("the listener accepted the second");
        let first = first.join().expect("the first client thread");
        let second = second.join().expect("the second client thread");

        for (what, answered, answer) in [("the first", one, &first), ("the second", two, &second)] {
            let Answered::Served { outcome, .. } = answered else {
                panic!("{what} connection was refused: {answer:?}");
            };
            let ServingOutcome::Generated(generated) = &*outcome else {
                panic!("{what} connection did not answer a generation");
            };
            assert_eq!(status_of(answer), 200, "{what}: {answer:?}");
            assert_eq!(
                generated.generated_tokens(),
                3,
                "{what} connection got a different number of tokens: {answer:?}"
            );
        }

        // Two requests, two identifiers: the second is a request of its own and not the first
        // answered twice.
        let (_, first_body) = split_answer(&first);
        let (_, second_body) = split_answer(&second);
        assert_ne!(
            first_body, second_body,
            "both connections were handed the same answer object"
        );
    }

    /// **A window too short to hold one prefill chunk is refused before the file is opened.**
    ///
    /// Measured on the card first and written down as a test second: with `--positions 64` the
    /// server bound, printed its address and refused every request that reached it with a message
    /// about a cache position. What this asserts is the shape of the repair — a refusal at the
    /// number that is wrong, naming both numbers — and not that a particular chunk size is right.
    #[test]
    fn a_window_shorter_than_one_prefill_chunk_is_refused_at_startup() {
        let refused = admit_declared_window(CHUNK_TOKENS.saturating_sub(1))
            .expect_err("a window shorter than one chunk cannot hold one chunk");
        assert_eq!(refused.kind(), io::ErrorKind::InvalidInput);
        let message = refused.to_string();
        assert!(
            message.contains("--positions") && message.contains(&CHUNK_TOKENS.to_string()),
            "the refusal names neither the flag nor the chunk it is measured against: {message}"
        );
        admit_declared_window(CHUNK_TOKENS).expect("exactly one chunk is enough");
        // The window this binary takes when nobody writes `--positions`, read from the one place
        // it is written rather than copied here: a second `512` beside the first is the pair this
        // tree keeps paying for.
        admit_declared_window(crate::DEFAULT_CACHE_POSITIONS)
            .expect("the window this binary defaults to holds a chunk");
    }

    // -----------------------------------------------------------------------
    // The answer as it is produced
    // -----------------------------------------------------------------------

    /// A host over a script whose every decode step takes `pace`, so a stream has duration in it.
    fn hosted_paced(script: Vec<u32>, pace: Duration) -> ServingHost {
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::new(script)
                .expect("a scripted executor")
                .paced(pace),
        ));
        let resident = ResidentServing::over_ports(
            ports(),
            executor as tenta_serving::SharedExecutor,
            versions(),
            HOSTED_WINDOW,
        );
        ServingHost::bound(
            resident,
            "127.0.0.1:0",
            Selection::Greedy,
            DeclaredFraming::of_token_identifiers(),
            false,
        )
        .expect("a bound server")
    }

    /// What a client saw and **when**, rather than only what it ended up with.
    #[derive(Debug)]
    struct Reading {
        /// Every byte that came up the socket.
        whole: String,
        /// How long after the request was written each read returned, with the total number of
        /// bytes held after it.
        ///
        /// A record per read rather than two timestamps, because "the first bytes came before the
        /// last" is a question about **which** bytes: a first read that returned a response head
        /// and nothing else says nothing about whether anything was released early.
        reads: Vec<(usize, Duration)>,
    }

    impl Reading {
        /// When the client first held `needle`, or `None` if it never did.
        fn first_held(&self, needle: &str) -> Option<Duration> {
            self.reads.iter().find_map(|(held, at)| {
                self.whole
                    .get(..*held)
                    .filter(|seen| seen.contains(needle))
                    .map(|_| *at)
            })
        }

        /// When the last read returned.
        fn last_at(&self) -> Duration {
            self.reads.last().map_or(Duration::ZERO, |(_, at)| *at)
        }

        /// The `data:` payload of every event of one name, in order.
        fn events(&self, named: &str) -> Vec<String> {
            let mut found = Vec::new();
            let mut is_wanted = false;
            for line in self.whole.lines() {
                if let Some(name) = line.strip_prefix("event: ") {
                    is_wanted = name == named;
                } else if let Some(data) = line.strip_prefix("data: ")
                    && is_wanted
                {
                    found.push(data.to_owned());
                }
            }
            found
        }
    }

    /// Writes a request and reads the answer **one read at a time**, timing every read.
    ///
    /// The ordinary [`client`] helper calls `read_to_string`, which cannot tell a body that arrived
    /// in pieces from one that arrived at once — it is the right helper for an answer written in one
    /// go and the wrong one for this. This keeps the reads separate, so what it reports is a
    /// property of the wire rather than of the buffer.
    fn reading_client(address: SocketAddr, request: String) -> std::thread::JoinHandle<Reading> {
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            let mut stream = std::net::TcpStream::connect(address).expect("a connected client");
            stream
                .write_all(request.as_bytes())
                .expect("the request is written");
            let started = std::time::Instant::now();
            let mut bytes: Vec<u8> = Vec::new();
            let mut reads: Vec<(usize, Duration)> = Vec::new();
            let mut buffer = [0_u8; 4096];
            loop {
                match stream.read(&mut buffer) {
                    Ok(0) => break,
                    Ok(read) => {
                        bytes.extend_from_slice(buffer.get(..read).unwrap_or_default());
                        reads.push((bytes.len(), started.elapsed()));
                    }
                    Err(_) => break,
                }
            }
            Reading {
                whole: String::from_utf8_lossy(&bytes).into_owned(),
                reads,
            }
        })
    }

    /// One well-formed request that asks for the answer as it is produced.
    fn streaming_request(credential: &str, body: &str) -> String {
        format!(
            "POST /v1/serve HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {credential}\r\n\
             Accept: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            tenta_serving::EVENT_STREAM_MEDIA_TYPE,
            body.len()
        )
    }

    /// **The first bytes of a streamed answer reach the client before the last ones exist.**
    ///
    /// This is the whole of what streaming is, and it is asserted twice over, because either half
    /// alone is weak. A **structural** half: the client's very first read carries an
    /// `event: fragment` and does **not** carry the `event: answer` that closes the stream, so the
    /// bytes it holds are bytes the run had not finished producing. And a **measured** half: the
    /// first read returned a long time before the last one did, on a run whose decode steps take
    /// time, which is the thing a client experiences.
    ///
    /// Neither half is an assertion on `Ok`. A server that collected the whole answer and wrote it
    /// once would fail both: its first read would carry the closing event, and its first and last
    /// reads would be microseconds apart at the end of the run.
    ///
    /// The rule the emission still obeys is not weakened by any of it. `OutboxDispatcher::attempt`
    /// refuses a delivery past the request record's `committed_through` with
    /// `EmissionBeforeCommit`, and the transport under this stream has no method that takes text a
    /// commit did not carry, so every fragment counted here is a fragment its step had already
    /// committed.
    #[test]
    fn the_first_bytes_of_a_streamed_answer_arrive_before_the_last() {
        const PACE: Duration = Duration::from_millis(60);
        const TOKENS: usize = 8;

        let host = hosted_paced((0..TOKENS as u32).map(|index| index % 7).collect(), PACE);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let body = identifier_body(&[0, 1, 2], TOKENS, "");

        let waiting = reading_client(address, streaming_request(&credential, &body));
        let answered = host.serve_one().expect("the listener accepted");
        let reading = waiting.join().expect("the client thread");

        let Answered::Served { outcome, .. } = answered else {
            panic!("the streamed request was refused: {reading:?}");
        };
        let ServingOutcome::Generated(generated) = &*outcome else {
            panic!("a generation request did not answer a generation");
        };

        assert!(
            reading.whole.starts_with("HTTP/1.1 200 OK\r\n"),
            "a streamed answer did not start with a status line: {reading:?}"
        );
        assert!(
            reading
                .whole
                .contains("Content-Type: text/event-stream\r\n"),
            "a client that asked for an event stream was answered in another media type: {reading:?}"
        );
        assert!(
            !reading.whole.contains("Content-Length:"),
            "an event stream announced a length, which it cannot know: {reading:?}"
        );

        // **The first bytes before the last bytes**, on the client's own clock. `fragment_at` is
        // when the client first held a released fragment; `answer_at` is when it first held the
        // event that closes the run. A server that collected the whole answer and wrote it once
        // would hold both in the same read and the gap would be zero.
        let fragment_at = reading
            .first_held("event: fragment")
            .unwrap_or_else(|| panic!("the client never held a fragment: {reading:?}"));
        let answer_at = reading
            .first_held("event: answer")
            .unwrap_or_else(|| panic!("the stream never closed: {reading:?}"));
        let spread = answer_at.saturating_sub(fragment_at);
        eprintln!(
            "stream reads={} first_fragment_at={fragment_at:?} answer_at={answer_at:?} \
             last_at={:?} spread={spread:?} note=diagnostic-not-a-measured-path",
            reading.reads.len(),
            reading.last_at()
        );
        assert!(
            fragment_at < answer_at,
            "the first fragment and the closing event reached the client together, which is what \
             a buffered answer looks like: {reading:?}"
        );
        assert!(
            spread >= PACE * 3,
            "the first fragment and the closing event arrived {spread:?} apart on a run of \
             {TOKENS} steps at {PACE:?} each, which is not a stream"
        );

        // Every fragment, in order, spells what the answer says was generated — so the stream is
        // the answer rather than a preview of it.
        let fragments = reading.events("fragment");
        assert!(
            fragments.len() >= 2,
            "a run of {TOKENS} tokens released {} fragments: {reading:?}",
            fragments.len()
        );
        let spelled: String = fragments
            .iter()
            .filter_map(|data| data.split("\"text\":\"").nth(1))
            .filter_map(|tail| tail.strip_suffix("\"}"))
            .collect();
        assert_eq!(
            spelled,
            generated.text(),
            "the fragments the client was sent do not spell the text the entry committed"
        );

        // And the sequences are the outbox's own, in order and without a repeat — which is the key
        // `(RequestId, OutputSequence)` a receiver deduplicates on, carried on the wire.
        let identifiers: Vec<&str> = reading
            .whole
            .lines()
            .filter_map(|line| line.strip_prefix("id: "))
            .collect();
        assert_eq!(
            identifiers.len(),
            fragments.len(),
            "a fragment went out without the sequence a client deduplicates on: {reading:?}"
        );
        let mut ordered = identifiers.clone();
        ordered.dedup();
        assert_eq!(
            ordered.len(),
            identifiers.len(),
            "one sequence was written twice into one stream: {identifiers:?}"
        );
    }

    /// **A client that asked for no stream gets the answer it always got, and it is the same
    /// answer.**
    ///
    /// Two halves. The first is that nothing moved for a client that did not ask: `Accept: */*`,
    /// which is what every `curl` sends by default, is answered `application/json` with a
    /// `Content-Length` and one body — the shape this server has written since it existed.
    ///
    /// The second is that the two shapes are one answer rather than two. The closing `event: answer`
    /// of a stream carries **byte for byte** the body a non-streaming client is given, because both
    /// come out of `tenta_serving::wire::write_generation` and neither is written twice. So the
    /// trace, the counts, the unfinished bytes and the measurement point cannot drift apart, and a
    /// streaming client that ignores every fragment has lost nothing.
    ///
    /// Two hosts rather than one, deliberately: the composition is resident now, so a second request
    /// to the same host is request **2** and its answer carries a different identifier. Comparing
    /// the two shapes needs the two runs to be the same request, which is what a fresh host gives.
    #[test]
    fn a_client_that_asks_for_no_stream_gets_the_body_it_always_got() {
        let script: Vec<u32> = vec![0, 1, 2, 3];
        let body = identifier_body(&[0, 1, 2], 4, "");

        let plain_host = hosted(script.clone());
        let plain_address = plain_host.address().expect("the listener's address");
        let plain_credential = plain_host.credential().to_owned();
        let waiting = client(plain_address, wire_request(&plain_credential, &body));
        let plain_answered = plain_host.serve_one().expect("the listener accepted");
        let plain = waiting.join().expect("the client thread");
        assert!(
            matches!(plain_answered, Answered::Served { .. }),
            "the ordinary request was refused: {plain:?}"
        );

        let (head, plain_body) = split_answer(&plain);
        assert!(
            head.contains("Content-Type: application/json"),
            "a client that asked for no stream was answered in another media type: {head:?}"
        );
        assert!(
            head.contains(&format!("Content-Length: {}", plain_body.len())),
            "the ordinary answer lost its length: {head:?}"
        );
        assert!(
            !plain.contains("event:"),
            "an ordinary answer carried event framing: {plain:?}"
        );

        let streamed_host = hosted_paced(script, Duration::ZERO);
        let streamed_address = streamed_host.address().expect("the listener's address");
        let streamed_credential = streamed_host.credential().to_owned();
        let waiting = reading_client(
            streamed_address,
            streaming_request(&streamed_credential, &body),
        );
        let streamed_answered = streamed_host.serve_one().expect("the listener accepted");
        let reading = waiting.join().expect("the client thread");
        assert!(
            matches!(streamed_answered, Answered::Served { .. }),
            "the streamed request was refused: {reading:?}"
        );

        assert_eq!(
            reading.events("answer"),
            vec![plain_body.to_owned()],
            "the event that closes a stream is not the body a non-streaming client is given"
        );
    }

    /// **A client that disappears in the middle of a stream does not take the server with it.**
    ///
    /// The mirror image of the stalled reader `a_connection_that_says_nothing_does_not_hold_the_
    /// server` records. That one was a client that stopped **writing**; this is a client that stops
    /// **reading**, which streaming makes possible for the first time — before it, the server wrote
    /// once, at the end, and a dead socket cost it one failed write.
    ///
    /// Two properties, and the first is the one that matters on a single-threaded accept loop:
    ///
    /// 1. **It does not stall.** The first write that fails latches the transport, so every later
    ///    fragment is answered `DeliveryOutcome::Unknown` without a syscall. Without the latch each
    ///    remaining token would spend its own `max_idle_millis` on the write deadline, and a run of
    ///    two hundred tokens would hold the whole server for two hundred deadlines.
    /// 2. **The server is still a server.** The next client is accepted and answered.
    ///
    /// **Changed 2026-10-21, deliberately.** This test used to say the run is **not** aborted when
    /// its client goes (`OutputTransport` had no way to end a decode loop), and that a departed
    /// client's request therefore generated everything it was admitted for. That was a defect for a
    /// browser: a closed tab or a Stop button kept its seat and blocks until `max_tokens`, which for
    /// a request with none is half the window. `OutputTransport::peer_gone` now lets the driver
    /// end such a request (`ConcurrentServing::cancel_departed`), logging
    /// `tenta serve request=N cancelled=client_disconnected generated_tokens=G`; the fixture test
    /// `a_client_that_leaves_mid_answer_frees_its_seat_and_the_other_request_is_unaffected` pins that
    /// the seat and blocks come back and the request beside it is unchanged. What this test keeps is
    /// the other half: a departure costs no write deadline and the server goes on serving.
    ///
    #[test]
    fn a_client_that_disappears_mid_stream_does_not_hold_the_server() {
        const PACE: Duration = Duration::from_millis(20);
        const TOKENS: usize = 16;

        // Rows for the run that is abandoned **and** for the run that proves the server survived
        // it. The abandoned run may be cut short by its departure, so the rows are generous.
        let script: Vec<u32> = (0..(TOKENS as u32 + 8)).map(|index| index % 7).collect();
        let host = hosted_paced(script, PACE);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let body = identifier_body(&[0, 1, 2], TOKENS, "");

        let leaving = std::thread::spawn({
            let request = streaming_request(&credential, &body);
            move || {
                use std::io::{Read, Write};
                let mut stream = std::net::TcpStream::connect(address).expect("a client");
                stream
                    .write_all(request.as_bytes())
                    .expect("the request is written");
                // Read exactly once — enough for the head and the first fragment — and then go
                // away with the rest of the answer still owed.
                let mut buffer = [0_u8; 4096];
                let read = stream.read(&mut buffer).unwrap_or(0);
                let _shutdown = stream.shutdown(std::net::Shutdown::Both);
                drop(stream);
                read
            }
        });

        let started = std::time::Instant::now();
        let answered = host.serve_one().expect("the listener accepted");
        let waited = started.elapsed();
        let read = leaving.join().expect("the leaving client thread");
        assert!(read > 0, "the client left before it had read anything");

        // The bound: the run itself at most. A peer that has gone fails a write at once,
        // so a departure costs **no** write deadline — and the shipped deadline is ten seconds,
        // which this ceiling is far below. A server that answered a gone client by waiting out even
        // one of them would fail here.
        let ceiling = PACE * (TOKENS as u32 + 8) + Duration::from_secs(3);
        assert!(
            waited < ceiling,
            "the server spent {waited:?} on a client that had gone, against a ceiling of \
             {ceiling:?} and a write deadline of {} ms",
            host.limits().max_idle_millis
        );

        eprintln!("mid-stream departure waited={waited:?} outcome={answered:?}");
        match answered {
            // The ordinary outcome: the closing event could not be written, so the host reports a
            // transport failure rather than an answered request. It is not a refusal of the
            // request — the request ran — and the message says which half broke.
            Answered::Refused(refusal) => assert!(
                matches!(
                    refusal,
                    ServingRefusal::Transport { .. } | ServingRefusal::ClientDeparted { .. }
                ),
                "a client that went away produced something other than a transport failure or \
                 its own departure: {refusal}"
            ),
            // The socket accepted every byte into a kernel buffer nobody will ever read. Legal, and
            // the run still finished; there is nothing to assert about it beyond that.
            Answered::Served { .. } => {}
        }

        // And the server is still a server.
        let waiting = client(
            address,
            wire_request(&credential, &identifier_body(&[0, 1, 2], 2, "")),
        );
        let answered = host.serve_one().expect("the listener accepted");
        let answer = waiting.join().expect("the client thread");
        assert!(
            matches!(answered, Answered::Served { .. }),
            "the server stopped answering after a client left mid-stream: {answer:?}"
        );
        assert_eq!(status_of(&answer), 200, "{answer:?}");
    }

    /// **No request this deployment admits is refused for arriving too fast.**
    ///
    /// `ARCH-SECURITY` chapter 33 asks for rate limiting and quota and the governor implements it;
    /// what this binary hands it is `u32::MAX`, by the owner's decision recorded in `ADR-0011`. The
    /// number it used to hand it was sixteen a minute, chosen against nothing and contradicting the
    /// seat count beside it, so a server opened for thirty-two seats refused the seventeenth request
    /// of the minute and said so only in a status code nobody was reading.
    ///
    /// What this asserts is the decision, at the status the client is told — a server that logged a
    /// refusal and answered `200` anyway would fail here, and so would one that refused.
    ///
    /// The half of the old assertion that survives is below: the governor is resident and counts per
    /// tenant, which is what a per-request governor did not do.
    ///
    /// **What was here before.**
    ///
    /// The test this replaces was the record of a limitation. `assemble` built the entry — and with
    /// it `TenantGovernor` — per request, so a server's sixteen-per-minute window restarted before
    /// every request and nothing in this deployment refused a client for sending too many. That
    /// test drove seventeen requests through real sockets and asserted that **all seventeen** were
    /// answered, and it promised to fail the day the governor became resident. It did, and the run
    /// is `evidence/TF-P02-024/raw/rate-limit-record-fails-on-repair-2026-08-27.txt`.
    ///
    /// What stands here is the assertion the repair owes. Seventeen requests down real sockets,
    /// one host, one window:
    ///
    /// - sixteen are answered `200`;
    /// - the seventeenth is refused `429`, which is `RateLimitExceeded`'s status and is the honest
    ///   one: it says "not now", not "not ever" and not "the deployment is down";
    /// - and after secure time crosses [`RATE_WINDOW_SECONDS`] the next request is answered again,
    ///   because a window that never reopens is a ban rather than a rate limit.
    ///
    /// The refusal is asserted on the **status the client was told**, not only on what the host
    /// reported, so a server that logged a refusal and answered `200` anyway would fail here.
    #[test]
    fn no_rate_window_refuses_a_request_this_deployment_admits() {
        // Seventeen, because sixteen used to be the wall. `REQUESTS_PER_WINDOW` is still what the
        // constant says and the governor still enforces whatever a deployment hands it; this binary
        // hands it `u32::MAX`, so what bounds a client here is the seat count and nothing else.
        let permitted = usize::try_from(REQUESTS_PER_WINDOW).unwrap_or(usize::MAX);
        let over = permitted + 1;
        let script: Vec<u32> = (0..=over).map(|index| (index % 7) as u32).collect();
        let mut host = hosted(script);
        let address = host.address().expect("the listener's address");
        let credential = host.credential().to_owned();
        let body = identifier_body(&[0, 1, 2], 1, "");

        for sequence in 1..=over {
            let waiting = client(address, wire_request(&credential, &body));
            let answered = host.serve_one().expect("the listener accepted");
            let answer = waiting.join().expect("the client thread");
            assert!(
                matches!(answered, Answered::Served { .. }),
                "request {sequence} of {over} was refused, so a rate window is still in the way: \
                 {answer:?}"
            );
            assert_eq!(status_of(&answer), 200, "request {sequence}: {answer:?}");
        }

        // And the governor is still per tenant and still counts, which is the half of the old
        // assertion that survives the decision: moving secure time past a window it is not applying
        // changes nothing, because there is no window to roll.
        host.advance_secure_time(RATE_WINDOW_SECONDS);
        let waiting = client(address, wire_request(&credential, &body));
        let answered = host.serve_one().expect("the listener accepted");
        let answer = waiting.join().expect("the client thread");
        assert!(
            matches!(answered, Answered::Served { .. }),
            "a request after the window rolled was refused: {answer:?}"
        );
        assert_eq!(status_of(&answer), 200, "after the window: {answer:?}");
    }

    /// **What the resident composition removed from each request, measured rather than asserted.**
    ///
    /// Making the governor resident stopped [`assemble`] being called per request, and the round
    /// that did it owed a number for what that is worth. It is this: the composition — the
    /// configuration hierarchy, the tenant quota, the governor, the authentication gate, the entry
    /// and the `ExecutorFlowRuntime` with its chapter-21 factory — costs what one run of the loop
    /// below says, and that is what a request on this server no longer pays.
    ///
    /// The assertion is a **bound**, not a timing comparison: a test that compared two durations
    /// would fail on a loaded machine and prove nothing on an idle one. What is worth pinning is
    /// that building the composition is not the cost driver of a request, and a thousand of them
    /// inside a second is that with three orders of magnitude of slack.
    ///
    /// The printed number is diagnostic and is not a measurement of the engine: `serve` opens no
    /// cell and mints no `MeasuredPathToken`.
    #[test]
    fn what_the_resident_composition_removed_from_each_request() {
        const ROUNDS: u32 = 1000;
        let ports_bag = ports();
        let executor = Rc::new(RefCell::new(
            ScriptedExecutor::new(vec![0]).expect("a scripted executor"),
        )) as tenta_serving::SharedExecutor;

        let started = std::time::Instant::now();
        for _ in 0..ROUNDS {
            let assembly = assemble(
                &ports_bag,
                (Rc::clone(&executor), None),
                versions(),
                Selection::Greedy,
                DeclaredFraming::of_token_identifiers(),
                MaxOutputTokens::default(),
            )
            .expect("the composition builds");
            drop(assembly);
        }
        let spent = started.elapsed();
        eprintln!(
            "assemble rounds={ROUNDS} total={spent:?} per_composition={:?} \
             note=diagnostic-not-a-measured-path",
            spent / ROUNDS
        );
        assert!(
            spent < std::time::Duration::from_secs(1),
            "building the composition {ROUNDS} times took {spent:?}, which would make it a cost a \
             request notices rather than one it does not"
        );
    }
}

#[cfg(test)]
mod stage3_s4_tests {
    use super::{EncoderShort, ExecutorEvent, encoder_short, print_executor_event};

    /// **An encode's shortfall is read from AMD's record** (`encode_reservation_refusal`'s wording); a record that does
    /// not say answers none.
    #[test]
    fn an_encodes_shortfall_is_read_from_the_backends_record() {
        assert_eq!(
            encoder_short(
                "the one byte budget cannot back this pass's 8192 positions now: 512 blocks asked, 8 free                  beside the card's other workspaces, of the 9000 the model's budget reaches"
            ),
            Some(EncoderShort::Blocks(504))
        );
        assert_eq!(
            encoder_short("24 blocks asked, 3 free"),
            Some(EncoderShort::Blocks(21))
        );
        // the bytes where the record says them, before the blocks
        assert_eq!(
            encoder_short("512 blocks asked, 8 free beside .., bytes_short=528482304 of .."),
            Some(EncoderShort::Bytes(528_482_304))
        );
        assert_eq!(encoder_short("no room"), None);
    }

    /// **The lines the probes parse, written from one function, in one spelling.**
    ///
    /// Every road reports the same [`ExecutorEvent`] values and this is the only thing that
    /// turns one into text, so `.campaign/pool-evict.sh`, `pool-refusal.sh`, `seat-agreement.sh`
    /// and `narrowed-window.sh` parse the same bytes on every road that serves traffic. The
    /// text itself is what those scripts' regular expressions were written against, so it is pinned
    /// here rather than left to a reader.
    ///
    /// **Mutation.** Renaming a field, reordering `slots` and `regions`, or printing the width from
    /// the slot list's length: each changes a line a probe matches on.
    #[test]
    fn every_executor_line_is_the_text_the_probes_parse() {
        let source = include_str!("serve.rs");
        for fragment in [
            "tenta executor recycles_blocks={recycles}",
            "tenta serve blocks_returned seat={seat} kept_positions={kept_positions} \\\n                 blocks={blocks}",
            "tenta serve pool_short slot={slot} positions={positions} \\\n                 wanted_blocks={wanted_blocks} room_blocks={room_blocks}",
            "tenta serve tower_rows_wait slot={slot} rows={rows} wanted_blocks={wanted_blocks} \\\n                 room_blocks={room_blocks}",
            "tenta serve batched_decode_dispatched width={width} slots={slots:?} \\\n                 regions={regions:?}",
            "tenta serve batched_offer_refused width={width} error=\\\"{error}\\\"",
            "tenta serve kv_pool_exhausted subject=\\\"{subject}\\\" wanted_blocks={wanted_blocks} \\\n                 room_blocks={room_blocks}",
            "tenta serve kv_room_on_its_way landing_blocks={landing_blocks} sinking_slots={sinking_slots}",
            "tenta serve step_waits on={on}",
            "tenta serve step_cut_for_room subject={}",
            "tenta serve tier_move at_ms={at_millis} kind={kind} class={class} reason={reason} \\\n                 positions={positions} landed={landed} wall_ms={:.1}",
        ] {
            assert!(
                source.contains(fragment),
                "the executor line `{fragment}` is not written in this file"
            );
        }
        // **One writer.** Every `eprintln!` of one of these lines lies inside
        // `print_executor_event`; a second one anywhere else would be a second spelling, and the
        // the composition and the diagnostic executor would drift apart line by line.
        let start = source
            .find("pub fn print_executor_event(")
            .expect("the one writer");
        let end = start
            + source
                .get(start..)
                .and_then(|rest| rest.find("\n/// What this backend declares about itself."))
                .expect("the writer ends before the declaration");
        // The production half alone: this test's own body quotes both the macro and the lines.
        let production = source
            .split_once("\n#[cfg(test)]\nmod ")
            .map_or(source, |(before, _)| before);
        let mut at = 0;
        let mut written = 0;
        while let Some(found) = production
            .get(at..)
            .and_then(|rest| rest.find("eprintln!("))
        {
            let here = at + found;
            let window = production
                .get(here..(here + 200).min(production.len()))
                .unwrap_or("");
            if window.contains("\"tenta serve ") || window.contains("\"tenta executor ") {
                assert!(
                    here >= start && here < end,
                    "an executor line is written outside `print_executor_event`, at byte {here}"
                );
                written += 1;
            }
            at = here + 1;
        }
        assert_eq!(written, 12, "the writer no longer writes every event");
        // **And it is installed, rather than being a function nothing reaches.** It was called
        // from inside `DeviceExecutor`; since ADR-0034 Stage 3 S8 there is no executor in this
        // file, and the adapter — a library type that prints nothing — is handed this function as
        // its observer on both roads that build one.
        assert_eq!(
            production
                .matches("telling(Rc::new(print_executor_event))")
                .count(),
            2,
            "a road builds the adapter executor without the observer, so the lines \
             `.campaign/pool-evict.sh`, `pool-refusal.sh`, `seat-agreement.sh` and \
             `narrowed-window.sh` parse would not be written at all"
        );
        // A smoke call, so the arms are executed rather than only read.
        for event in [
            ExecutorEvent::RecyclesBlocks { recycles: true },
            ExecutorEvent::BlocksReturned {
                seat: 1,
                kept_positions: 0,
                blocks: 4,
            },
            ExecutorEvent::PoolShort {
                slot: 1,
                positions: 32,
                wanted_blocks: 2,
                room_blocks: 1,
            },
            ExecutorEvent::TowerRowsWait {
                slot: 1,
                rows: 32,
                wanted_blocks: 2,
                room_blocks: 1,
            },
            ExecutorEvent::TierMove {
                kind: "demote",
                class: "background",
                reason: "watermark",
                positions: 4096,
                landed: true,
                wall_micros: 1_500,
                at_millis: 1,
            },
            ExecutorEvent::BatchedDecodeDispatched {
                width: 2,
                slots: vec![0, 1],
                regions: vec![0, 1],
            },
            ExecutorEvent::BatchedOfferRefused {
                width: 2,
                error: "no".to_owned(),
            },
            ExecutorEvent::KvPoolRanDry {
                subject: "a decode step",
                wanted_blocks: 0,
                room_blocks: 0,
            },
            ExecutorEvent::KvRoomOnItsWay {
                landing_blocks: 12,
                sinking_slots: 64,
            },
            ExecutorEvent::StepWaitsOnAStep {
                on: "a-transfer-in-flight",
            },
            ExecutorEvent::StepCutForRoom {
                subject: "a batched prefill",
            },
        ] {
            print_executor_event(&event);
        }
    }
    /// **The model file's own sampling numbers become the defaults a request can override.**
    ///
    /// Table: what the file declares, and what a request that names nothing resolves to. Values
    /// outside what a sampler can take are not applied, rather than clamped.
    #[test]
    fn the_files_sampling_numbers_are_the_defaults_and_out_of_range_ones_are_not() {
        let cases = [
            // qwen38-27b-Q4_K_M.gguf's header: temp 1.0, top_p 0.95, top_k 20.
            (Some(1.0), Some(0.95), Some(1000), 950),
            (Some(0.7), Some(0.8), Some(700), 800),
            (Some(0.0), None, Some(0), 1000),
            // hotter than one, as far as a request may ask
            (Some(1.5), Some(1.0), Some(1500), 1000),
            (Some(2.0), None, Some(2000), 1000),
            // none is written where the file names none: the entry answers it
            (None, None, None, 1000),
            (Some(9.0), Some(0.0), None, 1000),
            (Some(f64::NAN), Some(1.5), None, 1000),
        ];
        for (temperature, top_p, want_temperature, want_top_p) in cases {
            let declared = tenta_serving::DeclaredSampling {
                temperature,
                top_p,
                top_k: Some(20),
                ..tenta_serving::DeclaredSampling::default()
            };
            let resolved = crate::serve::configuration(
                crate::serve::DeclaredFraming::of_token_identifiers(),
                1,
                4096,
                &declared,
            )
            .expect("a configuration");
            let value = |key| resolved.model(key).expect("resolved").value();
            assert_eq!(
                resolved
                    .model(tenta_serving::ConfigKey::TemperatureMilli)
                    .ok()
                    .map(|named| named.value()),
                want_temperature,
                "{declared:?}"
            );
            assert_eq!(
                value(tenta_serving::ConfigKey::TopPMilli),
                want_top_p,
                "{declared:?}"
            );
            // the declared top-k is the default bound (owner decision of 2026-11-10)
            assert_eq!(value(tenta_serving::ConfigKey::TopK), 20, "{declared:?}");
        }
        let unbounded = tenta_serving::DeclaredSampling {
            top_k: Some(0),
            ..tenta_serving::DeclaredSampling::default()
        };
        let resolved = crate::serve::configuration(
            crate::serve::DeclaredFraming::of_token_identifiers(),
            1,
            4096,
            &unbounded,
        )
        .expect("a configuration");
        assert_eq!(
            resolved
                .model(tenta_serving::ConfigKey::TopK)
                .expect("resolved")
                .value(),
            0
        );
    }
}

#[cfg(test)]
mod ended_wait_tests {
    use super::{Idle, ended_wait_refusal};
    use tenta_serving::ServingRefusal;

    /// **A pool short on an idle device never fits; with requests in flight it is the drain's bound** (the coordinator's
    /// ruling of 2026-11-21, at the Mac's figures: 32 blocks of room and a request needing 35 on an idle server was answered
    /// 429 "it fits when a request in flight finishes"): with nothing in flight on the device and nothing on its way the
    /// answer is never-fits, a 400 by name; with the model's own requests in flight the drain bound; with another model of
    /// the device in flight (its blocks may come back) the short pool stands; a short pool that names no figure keeps its
    /// refusal; room on its way past the deadline is the drain bound.
    ///
    /// **Mutation (run).** Answer the idle device the pool's own refusal: the first assertion fails. Read `room_outside`
    /// as never fits: the 503's assertion fails.
    #[test]
    fn a_short_pool_on_an_idle_device_never_fits() {
        let short = || ServingRefusal::KvPoolExhausted {
            wanted_blocks: 35,
            room_blocks: 32,
        };
        let waited = std::time::Duration::from_secs(3);
        let idle = Idle {
            model: true,
            device: true,
            room_outside: false,
            records: false,
            pool_blocks: Some(34),
        };
        // **a request the whole pool holds is short of room for records, and is told so** (one RTX 3090, 2026-12-26)
        let records = ended_wait_refusal(
            short(),
            Idle {
                pool_blocks: Some(1_976),
                ..idle
            },
            waited,
            || None,
        );
        assert_eq!(
            records,
            ServingRefusal::KvPoolShortOfRecords {
                needed_blocks: 35,
                room_blocks: 32,
                pool_blocks: 1_976,
            }
        );
        assert_eq!(records.http_status(), 400);
        let sentence = records
            .pool_message()
            .expect("the client is told the pool's refusal");
        assert!(
            sentence.contains("short of memory for records, not for key and value blocks")
                && sentence.contains("35 of the pool's 1976 blocks")
                && !sentence.contains("never"),
            "{sentence}"
        );
        // **and so is one whose blocks fit where the ring beside them does not** (the same card, a pool of 970 blocks: 92
        // wanted, room for 224, answered 429 "it fits when a request in flight finishes" with none in flight); a short
        // that names no record, or one beside a running request, stays the pool's own
        let fits = || ServingRefusal::KvPoolExhausted {
            wanted_blocks: 92,
            room_blocks: 224,
        };
        let ringless = Idle {
            records: true,
            pool_blocks: Some(970),
            ..idle
        };
        let records = ended_wait_refusal(fits(), ringless, waited, || None);
        assert_eq!(records.http_status(), 400);
        let sentence = records
            .pool_message()
            .expect("the client is told the pool's refusal");
        assert!(
            sentence.contains("the request's 92 blocks fit") && !sentence.contains("in flight"),
            "{sentence}"
        );
        assert_eq!(ended_wait_refusal(fits(), idle, waited, || None), fits());
        let beside_another = Idle {
            device: false,
            ..ringless
        };
        assert_eq!(
            ended_wait_refusal(fits(), beside_another, waited, || None),
            fits()
        );
        // (a backend that states no pool is answered as before)
        let never = ended_wait_refusal(
            short(),
            Idle {
                pool_blocks: None,
                ..idle
            },
            waited,
            || None,
        );
        assert!(matches!(never, ServingRefusal::KvPoolNeverFits { .. }));
        let never = ended_wait_refusal(short(), idle, waited, || None);
        assert_eq!(
            never,
            ServingRefusal::KvPoolNeverFits {
                needed_blocks: 35,
                pool_blocks: 32,
                ring_blocks: 0,
            }
        );
        // a request refused for its rings says how many of its blocks are theirs
        let rings = ServingRefusal::KvPoolNeverFits {
            needed_blocks: 606,
            pool_blocks: 256,
            ring_blocks: 163,
        }
        .to_string();
        assert!(
            rings.contains(
                "may need 606 blocks, counting the 163 that the rings its prompt streams through are short of, and \
                 the key and value pool can give it at most 256; a shorter prompt or a smaller max_tokens lowers only \
                 the request's own blocks and a larger pool holds the rings; this one never will"
            ),
            "{rings}"
        );
        assert_eq!(never.http_status(), 400, "never fits is not a 429");
        // the figure is the room an idle device shows, which the sentence does not call the whole pool
        let sentence = never.to_string();
        assert!(
            sentence.contains("the key and value pool can give it at most 32; a shorter prompt")
                && !sentence.contains("whole"),
            "{sentence}"
        );
        let busy = Idle {
            model: false,
            device: false,
            room_outside: false,
            records: false,
            pool_blocks: None,
        };
        assert!(matches!(
            ended_wait_refusal(short(), busy, waited, || Some(
                std::time::Duration::from_secs(7)
            )),
            ServingRefusal::KvPoolDrainBound {
                waited_secs: 3,
                expected_secs: Some(7),
            }
        ));
        let another_model = Idle {
            model: true,
            device: false,
            room_outside: false,
            records: false,
            pool_blocks: None,
        };
        assert_eq!(
            ended_wait_refusal(short(), another_model, waited, || None),
            short()
        );
        // **a short the device's live room made** (group 39's `need=room`, ADR-0013 amendment of 2026-12-05): memory held
        // outside this server, past the drain's bound, is a 503 naming it, never never-fits on an idle device
        let outside = ended_wait_refusal(
            short(),
            Idle {
                room_outside: true,
                ..idle
            },
            waited,
            || None,
        );
        assert_eq!(
            outside,
            ServingRefusal::KvPoolRoomHeldOutside {
                wanted_blocks: 35,
                room_blocks: 32,
                waited_secs: 3,
            }
        );
        assert_eq!(
            outside.http_status(),
            503,
            "the room held outside is not the request's"
        );
        assert!(
            outside
                .to_string()
                .contains("the device's memory this request needs is held outside this server"),
            "{outside}"
        );
        let unnamed = ServingRefusal::KvPoolExhausted {
            wanted_blocks: 0,
            room_blocks: 0,
        };
        assert_eq!(
            ended_wait_refusal(unnamed.clone(), idle, waited, || None),
            unnamed
        );
        assert!(matches!(
            ended_wait_refusal(
                ServingRefusal::TierRoomComing {
                    wanted_blocks: 4,
                    coming_blocks: 2,
                },
                idle,
                waited,
                || None
            ),
            ServingRefusal::KvPoolDrainBound {
                expected_secs: None,
                ..
            }
        ));
    }
}
