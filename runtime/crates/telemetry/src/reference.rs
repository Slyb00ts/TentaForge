// =============================================================================
// File: reference.rs
// Description: The reference side of a gate cell: which frozen external build produced it, proved
//              by the binary's own digest, and the clauses such a cell has to meet.
// Example: let binary = FrozenReferenceBinary::of_file(Path::new("build-clean/bin/llama-bench"))?;
// =============================================================================

//! # What a reference cell is allowed to be
//!
//! `ADR-0003` decides the gate on a **ratio**, and a ratio has two sides. The candidate side is
//! ours and `ADR-0005` §1 fixes what it must be: one public entry of `tenta-serving`. The
//! reference side cannot be that and was never meant to be — the same decision names it as "the
//! faster of the two frozen references (`build-clean`, `build-tuned`) measured with the same
//! protocol", on the same physical card, in the same session, and it names the flag the reference
//! side is selected with, `-dev Vulkan1`. An external binary has no `ARCH-REQUEST-FLOW` entry to
//! go through.
//!
//! So the two decisions divide, and the division is theirs rather than this file's:
//!
//! - `ADR-0003` governs **how** the reference is measured — the protocol, which is collection and
//!   reduction: one trial is a full prefill at the context length followed by a continuation of
//!   [`crate::protocol::MeasurementProtocol::continuation_tokens`] tokens, both phases measured
//!   and reported separately; the profile's declared warm-up before the clock; the profile's
//!   counted trials; the arithmetic mean; the sample deviation with `n - 1`; the Student interval;
//!   `CV` within bound; nothing discarded after its value is known. The amendment of 2026-08-25
//!   adds the tie-break between the two builds and reasons directly about two such reference
//!   cells' means and intervals, which is what a reference cell has to be able to carry.
//! - `ADR-0005` §1 and §6 govern **whose** number may be a gate number. Their subject is our
//!   measured path and their mechanism is [`crate::record::MeasuredPathToken`], which only
//!   `tenta-serving` mints. Reading §1 onto a binary that is not ours would make `ADR-0003`'s
//!   reference unsatisfiable and the gate unreachable, which is not a reading under which both
//!   decisions stand.
//!
//! # The door, and why it is not the door §6 closes
//!
//! §6 forbids a diagnostic result **of ours** from being entered into a cell of the gate matrix,
//! and forbids a conversion that would let one in. Nothing here is such a conversion:
//!
//! - the candidate side of [`crate::record::CellRatio`] is still a
//!   [`crate::record::GateResult`], which still requires
//!   [`crate::record::MeasuredPath::ProductionServing`], which only the serving entry mints;
//! - the reference side is a [`ReferenceCell`], which requires
//!   [`crate::record::MeasuredPath::ExternalFrozenReference`], which can only be minted from a
//!   [`FrozenReferenceBinary`], which exists only for a file whose SHA-256 is one of the two
//!   `ADR-0003` froze.
//!
//! A number of ours can therefore occupy neither side by mistake: it holds no frozen digest, and
//! a reference number holds no production token. The two doors are disjoint by type and neither
//! accepts [`crate::record::MeasuredPath::DiagnosticHarness`].
//!
//! # The one clause a reference cell does not carry, said out loud
//!
//! `ADR-0003`'s single non-statistical collection clause — every trial answering the same chosen
//! token and the same sequence — is a fact the reference instrument does not report and, on a
//! synthetic prompt, does not have: `llama-bench` runs the decode graph and selects nothing. A
//! reference cell therefore records [`crate::trials::AnswerAgreement::NotRecorded`] and
//! **prints it in its citation**, rather than being built through
//! [`crate::trials::TrialSet::counted_agreeing`], which would claim a comparison that never
//! happened. That this is what a reference cell is, is not read into the decisions: the amendment
//! of 2026-08-25 applies its tie-break to exactly such cells, citing
//! `evidence/TF-P01-023/raw/ref-{clean,tuned}-bielik-11b-Q4_K_M-4096.txt`, which are
//! `llama-bench` cells with no answer check.

use crate::environment::{EnvironmentLabel, EnvironmentRecord};
use crate::error::{ClauseFailure, TelemetryError, TelemetryResult};
use crate::metrics::MetricKind;
use crate::protocol::MeasurementProtocol;
use crate::record::{
    FrozenReference, MeasuredPath, MeasuredPathToken, Measurement, Reported, ResultClass,
};
use crate::trials::{AnswerAgreement, TrialSet};
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// The SHA-256 of `build-clean`'s `llama-bench`, as `evidence/TF-P01-023/raw/environment.txt`
/// recorded it under the heading "reference binaries, the frozen pair ADR-0003 admits".
const BUILD_CLEAN_SHA256: [u8; 32] =
    hex_digest(b"2399693cb73e0b90e3bd0173c3aee873c75ba8bb30cf84d1c0f4569360e5396f");
/// The SHA-256 of `build-tuned`'s `llama-bench`, from the same record.
const BUILD_TUNED_SHA256: [u8; 32] =
    hex_digest(b"13282ac2d002b46a93ed1b78b38242a2c4e4f9f9516d4affa00b191d2a6817ff");

/// One of the two frozen reference builds, identified by what it is.
///
/// The build is **derived from the digest**, never taken as a parameter beside it. A parameter is
/// a place a caller can be wrong about which binary it ran, and the whole value of the reference
/// side is that it is the binary `ADR-0003` froze and not another one.
///
/// # The three doors that are shut, each held by a `compile_fail`
///
/// `ADR-0005` §1a consequence 2: the reference label inherits the production label's requirement,
/// so it may not be a name a caller can write. All three of these compiled for the first hour of
/// this module's life and each one would have moved the hole to the other side of the ratio.
///
/// A digest typed by hand — the two frozen digests are published, so this was the widest of them:
///
/// ```compile_fail
/// use tenta_telemetry::reference::FrozenReferenceBinary;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mine = FrozenReferenceBinary::identify([0u8; 32])?;
/// # Ok(())
/// # }
/// ```
///
/// The token minted straight off a binary and carried to numbers of the caller's own:
///
/// ```compile_fail
/// use tenta_telemetry::record::MeasuredPathToken;
/// use tenta_telemetry::reference::FrozenReferenceBinary;
///
/// fn key(binary: &FrozenReferenceBinary) -> MeasuredPathToken {
///     MeasuredPathToken::external_frozen_reference(binary)
/// }
/// ```
///
/// And a finished cell handing the key back out, which is how `TrialSet::counted` used to leak
/// the production path before its parameter became a token:
///
/// ```compile_fail
/// use tenta_telemetry::reference::{FrozenReferenceBinary, ReferenceCell};
///
/// fn key(cell: &ReferenceCell) -> &FrozenReferenceBinary {
///     cell.binary()
/// }
/// ```
///
/// What is left is [`Self::of_file`]: the executable has to be on this disk and has to hash to one
/// of the two digests, and what comes back out is a [`TrialSet`] that already carries the label.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FrozenReferenceBinary {
    build: FrozenReference,
    digest: [u8; 32],
}

impl FrozenReferenceBinary {
    /// Identifies a digest as one of the two frozen builds, or refuses it.
    ///
    /// **`pub(crate)` since the lead's ruling of 2026-08-25, and this is the correction of a real
    /// hole rather than a tidy-up.** It was `pub` for the first hour of its life, and the two
    /// frozen digests are published — they are in `ADR-0003`'s evidence, in this file, and in
    /// every raw run this card recorded. So any crate could type sixty-four characters, receive a
    /// [`FrozenReferenceBinary`], and mint the reference label for numbers that came from nowhere:
    /// exactly the shape `ADR-0005` §1a consequence 2 forbids, moved to the other side of the
    /// ratio. The public door is [`Self::of_file`], which requires the executable itself to be on
    /// disk and to hash to one of the two digests.
    ///
    /// The third build on this machine — the unfrozen `llama-vulkan-latest`, whose SHA-256 is
    /// `72d2b351…` and which answers `nan` on this device — is refused here by not being on the
    /// list, which is the same refusal any other binary gets. There is no entry for it to be
    /// excluded by name from, and that is deliberate: a list of what is admitted cannot rot the
    /// way a list of what is excluded can.
    pub(crate) fn identify(digest: [u8; 32]) -> TelemetryResult<Self> {
        let build = if digest == BUILD_CLEAN_SHA256 {
            FrozenReference::BuildClean
        } else if digest == BUILD_TUNED_SHA256 {
            FrozenReference::BuildTuned
        } else {
            return Err(TelemetryError::UnknownReferenceBinary { digest });
        };
        Ok(Self { build, digest })
    }

    /// Identifies the file at `path` by hashing it.
    ///
    /// This crate types the shape of a measurement and reads no clock and opens no device; it does
    /// read this one file, because the identity of the reference side **is** the digest of the
    /// executable that produced the trials, and computing it anywhere else would put the decision
    /// back into a caller's hands.
    pub fn of_file(path: &Path) -> io::Result<TelemetryResult<Self>> {
        let mut file = File::open(path)?;
        let mut hasher = Sha256::new();
        let mut buffer = [0u8; 65536];
        loop {
            let read = file.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            match buffer.get(..read) {
                Some(chunk) => hasher.update(chunk),
                None => break,
            }
        }
        let digest: [u8; 32] = hasher.finalize().into();
        Ok(Self::identify(digest))
    }

    /// The two frozen binaries, for this crate's own tests only.
    ///
    /// `pub(crate)`, so it is not a door: no other crate can name it, and the public road is
    /// [`Self::of_file`], which hashes a real executable.
    #[cfg(test)]
    pub(crate) const fn frozen_for_tests(build: FrozenReference) -> Self {
        match build {
            FrozenReference::BuildClean => Self {
                build,
                digest: BUILD_CLEAN_SHA256,
            },
            FrozenReference::BuildTuned => Self {
                build,
                digest: BUILD_TUNED_SHA256,
            },
        }
    }

    #[must_use]
    pub const fn build(&self) -> FrozenReference {
        self.build
    }

    #[must_use]
    pub const fn digest(&self) -> &[u8; 32] {
        &self.digest
    }

    /// The counted trials of one phase of this frozen build.
    ///
    /// **The only road from a frozen binary to a measurement, and no token value travels down
    /// it.** `ADR-0005` §1a consequence 2 requires the reference label to be bound to the identity
    /// of the frozen build rather than to a caller's intent, and a token handed out as a value is
    /// a key a caller can carry to numbers of its own. So
    /// [`MeasuredPathToken::external_frozen_reference`] is crate-private and this is what the
    /// outside world gets: trials that already carry the label, built from a binary that already
    /// had to be hashed off disk.
    pub fn counted_trials(
        &self,
        metric: MetricKind,
        attempted: u32,
        values: Vec<f64>,
    ) -> TelemetryResult<TrialSet> {
        TrialSet::counted(
            MeasuredPathToken::external_frozen_reference(self),
            metric,
            attempted,
            values,
        )
    }

    /// The digest as the sixty-four characters `sha256sum` prints, for a raw file to be checked
    /// against by hand.
    #[must_use]
    pub fn digest_hex(&self) -> String {
        let mut hex = String::with_capacity(64);
        for byte in &self.digest {
            hex.push(nibble_char(byte >> 4));
            hex.push(nibble_char(byte & 0x0f));
        }
        hex
    }
}

impl fmt::Display for FrozenReferenceBinary {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} sha256={}", self.build, self.digest_hex())
    }
}

/// The answer controls `ADR-0003` froze on 2026-08-27: build, model, and the continuation both the
/// reference and this runtime produced.
///
/// Taken with the prompt `The capital of Poland is`, the model's own chat template on both sides,
/// greedily (`--temp 0 --top-k 1`, seed-independence checked on three seeds), on `0000:07:00.0`.
/// **Six of six agreed** — three models against both frozen builds. The raw transcripts are
/// `evidence/TF-P02-GATE/raw/reference-controls-2026-08-27.txt`.
///
/// The continuation is here rather than only in the evidence so that a reader of this file can see
/// *what* agreed, and so a row cannot be added without stating it.
const FROZEN_ANSWER_CONTROLS: &[(FrozenReference, &str, &str)] = &[
    (
        FrozenReference::BuildClean,
        "bielik-7b",
        "Warsaw. It is located in the central-eastern part",
    ),
    (
        FrozenReference::BuildTuned,
        "bielik-7b",
        "Warsaw. It is located in the central-eastern part",
    ),
    (
        FrozenReference::BuildClean,
        "bielik-11b",
        "The capital of Poland is Warsaw.",
    ),
    (
        FrozenReference::BuildTuned,
        "bielik-11b",
        "The capital of Poland is Warsaw.",
    ),
    (
        FrozenReference::BuildClean,
        "qwen38-27b",
        "We need answer simple question: \"The capital of Poland is\". Need",
    ),
    (
        FrozenReference::BuildTuned,
        "qwen38-27b",
        "We need answer simple question: \"The capital of Poland is\". Need",
    ),
];

/// **That a frozen reference build answers the same question this runtime answers.**
///
/// `TF-P02-GATE`'s `Definition of Ready` asks for a reference that is *"frozen, correct and the
/// faster of the two available builds"*. Two of those three were enforced by types — the digest has
/// to be one of the frozen pair, and [`crate::record::ReferenceChoice`] records why the faster was
/// picked. **"Correct" had no carrier at all**, and the gap was measured rather than suspected:
/// [`ReferenceCell`] had three fields and none of them was about answers, so the reference half of
/// every ratio was a number from a build nobody had shown to compute the right thing.
///
/// This is that carrier. It cannot be forged into existence: the only way to obtain one that covers
/// a model is [`Self::agreeing`], which takes both token sequences and compares them, and a
/// disagreement is a refusal rather than a recorded difference. The comparison is the same one the
/// frozen-token control makes on this side — a greedy continuation of a frozen prompt, token for
/// token — because that is the one question both instruments can be asked and the one answer that
/// means they are measuring the same computation.
///
/// **Why once, not per cell.** Per cell there is nothing to build it from: `llama-bench` runs the
/// decode graph and selects no token, so a cell of it has no answer to compare. The build's
/// correctness is a property of the build, established once when the pair is frozen, and carried
/// into every cell taken with it. That is `ADR-0003`'s to freeze; this type is what refuses a cell
/// until it has been.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceAnswerControl {
    build: FrozenReference,
    digest: [u8; 32],
    models: Vec<EnvironmentLabel>,
}

impl ReferenceAnswerControl {
    /// The control `ADR-0003`'s amendment of 2026-08-27 froze beside the reference pair.
    ///
    /// **The same trust model as the two digests above, and the same reason.** The comparison itself
    /// is a live act — `llama-cli` and this runtime, greedy, the same prompt, the same chat template,
    /// on one card — and it was taken on 2026-08-27 for three models against both frozen builds, six
    /// of six agreeing. Re-taking it at every measurement would mean every operator needing the
    /// reference build on disk and a device free to run it; freezing it means the control travels
    /// with the pair, exactly as the digest does.
    ///
    /// What is written down here is *that the comparison was taken and agreed*, per build and per
    /// model. What it is **not** is a way to mint a control for a model nobody compared: a model
    /// absent from [`FROZEN_ANSWER_CONTROLS`] is not covered, and `ReferenceCell::admit` refuses its
    /// cell with the model named. Adding a row is an amendment to `ADR-0003`, not an edit.
    ///
    /// [`Self::agreeing`] and [`Self::agreeing_on_text`] remain the only ways to obtain a control
    /// from a live comparison, and that is what took the rows below.
    #[must_use]
    pub fn frozen(binary: &FrozenReferenceBinary) -> Self {
        let build = binary.build();
        let mut control = Self::against(binary);
        for (frozen_build, model, _) in FROZEN_ANSWER_CONTROLS {
            if *frozen_build != build {
                continue;
            }
            // The labels below are this crate's own constants and are known to be canonical; a
            // label that failed to build would mean the frozen table itself is malformed, so the
            // row is skipped rather than panicking inside a constructor a gate calls.
            if let Ok(label) = EnvironmentLabel::new(model)
                && !control.models.contains(&label)
            {
                control.models.push(label);
            }
        }
        control
    }

    /// Opens a control against a build this crate has already identified.
    ///
    /// Empty: it covers no model until [`Self::agreeing`] has been given one, and a cell whose model
    /// it does not cover is refused. An operator who takes no control gets a refusal naming the
    /// model, not a cell with an unchecked reference in it.
    #[must_use]
    pub fn against(binary: &FrozenReferenceBinary) -> Self {
        Self {
            build: binary.build(),
            digest: *binary.digest(),
            models: Vec::new(),
        }
    }

    /// Records that this build's own greedy continuation matched this runtime's, token for token.
    ///
    /// Refuses an empty comparison — nothing compared is not agreement — and refuses any difference,
    /// naming the position and both tokens. A caller cannot record a partial agreement, because a
    /// reference that answers differently at token nine is a reference measuring another
    /// computation, and the ratio taken against it means nothing.
    pub fn agreeing(
        mut self,
        model: EnvironmentLabel,
        ours: &[u32],
        reference: &[u32],
    ) -> TelemetryResult<Self> {
        if ours.is_empty() || reference.is_empty() {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReferenceAnswersNotCompared {
                    model: model.clone(),
                },
            ));
        }
        if ours.len() != reference.len() {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReferenceAnswersDiffer {
                    model: model.clone(),
                    position: ours.len().min(reference.len()),
                    ours: 0,
                    reference: 0,
                },
            ));
        }
        for (position, (mine, theirs)) in ours.iter().zip(reference.iter()).enumerate() {
            if mine != theirs {
                return Err(TelemetryError::NotGateGrade(
                    ClauseFailure::ReferenceAnswersDiffer {
                        model: model.clone(),
                        position,
                        ours: *mine,
                        reference: *theirs,
                    },
                ));
            }
        }
        if !self.models.contains(&model) {
            self.models.push(model);
        }
        Ok(self)
    }

    /// The same agreement, over the **text** both sides produced.
    ///
    /// **This is the form the comparison actually takes, and the reason is the instrument.**
    /// `llama-cli` emits text and does not print token identifiers, so a caller comparing
    /// identifiers has to reconstruct the reference's by re-tokenizing its output — and that is not
    /// identifier-exact at the first word boundary. Measured on 2026-08-27: the two runtimes produced
    /// the identical string, while re-tokenizing the reference's output turned `28780, 1168, 1067`
    /// into `12096, 1067`, because a word at the start of a generation and the same word at the
    /// start of a string are not spelled by the same tokens. The identifiers disagreed; the answers
    /// did not.
    ///
    /// So this compares what both instruments really emit. It is the same clause — `ADR-0003`'s
    /// "every trial must answer the same" — over the representation both sides have. A caller that
    /// *does* have both identifier sequences should use [`Self::agreeing`], which is strictly
    /// stronger.
    ///
    /// Refuses an empty comparison and refuses any difference, naming the byte offset where the two
    /// part company.
    pub fn agreeing_on_text(
        mut self,
        model: EnvironmentLabel,
        ours: &str,
        reference: &str,
    ) -> TelemetryResult<Self> {
        if ours.is_empty() || reference.is_empty() {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReferenceAnswersNotCompared { model },
            ));
        }
        // The shorter of the two decides the span: an instrument stopped at its own token budget
        // has produced a prefix, and a prefix that agrees is agreement over what it produced. A
        // length difference alone is therefore not a disagreement; a character difference is.
        let span = ours.len().min(reference.len());
        let (Some(mine), Some(theirs)) = (ours.get(..span), reference.get(..span)) else {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReferenceAnswersNotCompared { model },
            ));
        };
        if mine != theirs {
            let position = mine
                .bytes()
                .zip(theirs.bytes())
                .position(|(left, right)| left != right)
                .unwrap_or(span);
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReferenceAnswersDiffer {
                    model,
                    position,
                    ours: 0,
                    reference: 0,
                },
            ));
        }
        if !self.models.contains(&model) {
            self.models.push(model);
        }
        Ok(self)
    }

    /// Whether this control covers a model.
    #[must_use]
    pub fn covers(&self, model: &EnvironmentLabel) -> bool {
        self.models.contains(model)
    }

    /// The models whose answers were compared and agreed, in the order they were recorded.
    #[must_use]
    pub fn models(&self) -> &[EnvironmentLabel] {
        &self.models
    }

    /// Which of the two frozen builds this control is about.
    #[must_use]
    pub const fn build(&self) -> FrozenReference {
        self.build
    }

    /// The digest of the build this control is about, as `sha256sum` prints it.
    #[must_use]
    pub fn digest_hex(&self) -> String {
        let mut hex = String::with_capacity(64);
        for byte in &self.digest {
            hex.push(nibble_char(byte >> 4));
            hex.push(nibble_char(byte & 0x0f));
        }
        hex
    }
}

/// One side of a ratio taken with one of the two frozen external builds.
///
/// The mirror of [`crate::record::GateResult`], and built by the same clauses read out of
/// `ADR-0003` in the same order, with the one exception this module's note names. There is no
/// conversion between the two types in either direction: a reference cell is not a gate cell of
/// ours, and a gate cell of ours is not a reference.
#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceCell {
    measurement: Measurement,
    protocol: MeasurementProtocol,
    binary: FrozenReferenceBinary,
}

impl ReferenceCell {
    /// Admits a measurement of a frozen reference build, or refuses with the clause it failed.
    ///
    /// Every clause of [`crate::record::GateResult::admit`] applies, in the same order, except
    /// two, and both exceptions are visible rather than silent:
    ///
    /// 1. the measured-path clause is the reference one — the trials must have been taken with a
    ///    frozen build, which is what [`MeasuredPathToken::external_frozen_reference`] records;
    /// 2. the answer-agreement clause is not applied, because the instrument reports no answer;
    ///    what it did report travels in the citation as `answers=not-recorded`.
    pub fn admit(
        measurement: Measurement,
        protocol: &MeasurementProtocol,
        binary: FrozenReferenceBinary,
        control: &ReferenceAnswerControl,
    ) -> TelemetryResult<Self> {
        // **The clause that had no carrier until `TF-P02-031`'s round.** The control has to be about
        // *this* build and has to cover *this* model; a control taken against the other build, or
        // against another model, is not this cell's evidence and saying so is the whole point of
        // carrying it rather than asserting it.
        if control.digest != *binary.digest() {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReferenceControlIsForAnotherBuild {
                    control: control.build(),
                    cell: binary.build(),
                },
            ));
        }
        if !control.covers(measurement.conditions().model()) {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReferenceAnswersNotCompared {
                    model: measurement.conditions().model().clone(),
                },
            ));
        }
        let path = measurement.path();
        if path != MeasuredPath::ExternalFrozenReference {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::MeasuredPathIsNotAFrozenReference { path },
            ));
        }
        let Some(statistics) = measurement.reduction().mean_statistics() else {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReductionIsNotTheMean {
                    reduction: measurement.reduction().kind(),
                },
            ));
        };
        let provenance = statistics.provenance();
        if provenance.discarded_after_the_fact() > 0 {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::TrialsDiscardedAfterTheFact {
                    attempted: provenance.attempted(),
                    counted: provenance.counted(),
                },
            ));
        }
        if statistics.trials() < protocol.counted_trials() {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::TooFewCountedTrials {
                    required: protocol.counted_trials(),
                    counted: statistics.trials(),
                },
            ));
        }
        let declared = measurement.declared_warmup().get();
        if declared < protocol.minimum_declared_warmup() {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::WarmupNotDeclared {
                    required: protocol.minimum_declared_warmup(),
                    declared,
                },
            ));
        }
        let context = measurement.conditions().context();
        if !protocol.is_gate_matrix_context(context.get()) {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::ContextOutsideGateMatrix {
                    context,
                    matrix: protocol.gate_matrix_contexts(),
                },
            ));
        }
        if let Some(field) = measurement
            .environment()
            .first_missing(protocol.required_environment_fields())
        {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::EnvironmentFieldMissingForGate { field },
            ));
        }
        let observed = statistics.coefficient_of_variation();
        let within_bound = observed <= protocol.maximum_variation();
        if !within_bound {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::VariationAboveThreshold {
                    observed,
                    threshold: protocol.maximum_variation(),
                },
            ));
        }
        Ok(Self {
            measurement,
            protocol: *protocol,
            binary,
        })
    }

    /// The profile this cell was admitted under, compared against the candidate's when a ratio is
    /// built.
    #[must_use]
    pub const fn protocol(&self) -> &MeasurementProtocol {
        &self.protocol
    }

    /// Which of the two frozen builds this is — read off the digest, not off a parameter.
    #[must_use]
    pub const fn build(&self) -> FrozenReference {
        self.binary.build()
    }

    /// The digest of the binary that produced this cell's trials, as `sha256sum` prints it.
    ///
    /// The identity is readable; the **key is not**. A `binary()` accessor used to stand here and
    /// handed the [`FrozenReferenceBinary`] back out, which made a finished reference cell a key
    /// to a new one — the same defect `TrialSet::counted` had when its parameter was a
    /// [`crate::record::MeasuredPath`] value instead of a token.
    #[must_use]
    pub fn digest_hex(&self) -> String {
        self.binary.digest_hex()
    }

    /// What the instrument said about the agreement of the trials' answers. Always
    /// [`AnswerAgreement::NotRecorded`] for the tools that exist, and carried rather than assumed.
    #[must_use]
    pub const fn answers(&self) -> AnswerAgreement {
        self.measurement.answers()
    }

    /// The environment the cell was taken in, for a report that has to print the board's ends.
    #[must_use]
    pub const fn environment(&self) -> &EnvironmentRecord {
        self.measurement.environment()
    }
}

impl Reported for ReferenceCell {
    const CLASS: ResultClass = ResultClass::FrozenReferenceOracle;

    fn measurement(&self) -> &Measurement {
        &self.measurement
    }

    fn protocol_profile(&self) -> Option<&'static str> {
        Some(self.protocol.profile())
    }
}

/// A hexadecimal character for one nibble.
const fn nibble_char(nibble: u8) -> char {
    match nibble {
        0..=9 => (b'0' + nibble) as char,
        _ => (b'a' + nibble - 10) as char,
    }
}

/// Decodes a sixty-four character digest at compile time.
///
/// A local copy of a decoder, not of a number: the two digests above are written once, here, and
/// `tenta-core-types` keeps its own decoder private to the frozen model profiles.
///
/// The indexing is bounded by the loop's own condition and both arrays have a length in the type,
/// so there is nothing to check; `<[u8]>::get` is not `const` on this toolchain in any case.
#[allow(clippy::indexing_slicing)]
const fn hex_digest(input: &[u8; 64]) -> [u8; 32] {
    let mut output = [0; 32];
    let mut index = 0;
    while index < 32 {
        output[index] = (hex_nibble(input[index * 2]) << 4) | hex_nibble(input[index * 2 + 1]);
        index += 1;
    }
    output
}

/// A wrong character in a frozen digest is a compile-time failure, which is why the crate-wide
/// denial of `panic` is lifted for this one function.
#[allow(clippy::panic)]
const fn hex_nibble(byte: u8) -> u8 {
    match byte {
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        _ => panic!("invalid frozen hexadecimal digest"),
    }
}
