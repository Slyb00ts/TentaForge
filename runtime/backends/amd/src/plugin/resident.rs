// =============================================================================
// File: resident.rs
// Description: The model this plugin holds on the card: the ABI 9 load protocol, the engine it cuts, and the step payload it answers.
// Example: let model = pending.seal(context)?;
// =============================================================================

//! **What this module is.**
//!
//! ADR-0034 Stage 1: the AMD backend implements the ratified ABI 9 model group and holds a resident
//! engine built from the same public kernel entry points the direct path uses. Nothing here is a
//! second loader, a second transcode or a second plan builder — the manifest codec is
//! `tenta-execution-artifact`'s, the plan builder is `kernels::plan`'s, and the engines are
//! `kernels::chunk`'s and `kernels::schedule`'s.
//!
//! **What it is not.** It is not model authority. `ModelLoadContextRepr` carries a security
//! envelope and a device incarnation — an identity that must survive a crossing — and not a linear
//! admission; `tenta-security` has no model-load operation kind for it to consume. Every load below
//! happens under a **descriptive** envelope, which ADR-0034 records as a sequencing decision.

use super::error::{
    AmdPluginRefusal, AmdPluginResult, device_refusal, load_refusal, prefix_bytes_refusal,
    verify_refusal,
};
use super::seat_cards::{
    ImageRunCard, SeatCard, drop_parked_across, holds_image_runs, park_across,
    set_image_runs_across, unpark_across,
};
use super::snapshot_cards::{Across, SnapshotCard, attach_across, drop_across, publish_across};
use crate::kernels::chunk::{CacheExtent, KvPoolSize, NativePrefillEngine, WeightsOnCard};
use crate::kernels::plan::{self, ArenaSource, DensePlan, MixedPlan};
use crate::kernels::schedule::{RowAnswer, ScheduleCut, ScheduleEngine, StatePageTake};
use crate::kernels::tiers::StreamSetup;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io;
use tenta_core_types::ModelShape;
use tenta_device::plugin::repr::{
    ContentHashRepr, ModelSnapshotRepr, PlacementLedgerRepr, PlacementReportRepr, SeatCapacityRepr,
    SecurityEnvelope, WeightTiersRepr, WorkspaceCapacityRepr, WorkspacePolicyRepr,
};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ExecutionManifest, ResidentMetadata,
    ResidentMetadataContext, TREE_CHUNK_BYTES, chunk_leaves, chunk_leaves_parallel,
    lookup_resident_profile, write_tree_hash,
};
use tenta_spill::StagedTensor;

// ---- the step payload --------------------------------------------------------------------------

/// The step payload's framing: written by `tenta_serving::execute::step_payload` /
/// `seat_step_payload` and read by [`decode_step_payload`] below.
///
/// The magics and header widths are declared once, in `tenta_device::plugin::repr`, which this
/// crate depends on directly; they are re-exported here under their historical names so existing
/// call sites in this module and its tests are unaffected.
pub use tenta_device::plugin::repr::{
    STEP_PAYLOAD_HEADER_BYTES, STEP_PAYLOAD_MAGIC, STEP_PAYLOAD_SEAT_HEADER_BYTES,
    STEP_PAYLOAD_SEAT_MAGIC, STEP_PAYLOAD_SEAT_OFFSET, STEP_PAYLOAD_SEAT_RESERVED_OFFSET,
};

/// One step, as the header describes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepRequest {
    /// The chunk's tokens, in order.
    pub tokens: Vec<u32>,
    /// The position the **first** token occupies.
    pub first_position: u64,
    /// The seat the seat framing named, or `None` for the plain framing, whose seat is zero by
    /// Stage 1's rule and which only an executable that names no model may send.
    pub seat: Option<u32>,
    /// **A prompt's chunk** (group 31), whatever its length: a chunk of one token runs the prompt road, so its bits
    /// are that token's inside a longer chunk (a token is a prompt token or a decode token, never both). A step
    /// word's or a decode batch's lone token is a decode token.
    pub prompt: bool,
}

impl StepRequest {
    /// The token of a decode step: one token that is not a prompt's chunk.
    #[must_use]
    pub fn decode_token(&self) -> Option<u32> {
        match self.tokens.as_slice() {
            [token] if !self.prompt => Some(*token),
            _ => None,
        }
    }
}

/// **One chunk of a `prefill_rows` call** (ABI 30 group 31, ADR-0058), as the tables read it: the
/// seat's slot, whether the chunk ends its prompt and answers a row, the position its first token
/// occupies, its tokens and where its prompt ends (ABI 48).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SeatPrefillChunk {
    pub slot: u32,
    pub decides: bool,
    pub first: u64,
    pub tokens: Vec<u32>,
    pub prompt_end: u64,
    /// The call's cut budget in milliseconds (ABI 80), zero for a pass run whole.
    pub cut_ms: u16,
}

/// **The rows up to which a packed pass may be padded** (TF-P02-100): the width from which a
/// prompt pass's rows cost about what they compute on the measured engines (ADR-0058, evidence §1),
/// so padding a wider pass to its power of two costs more than the passes it saves.
pub(crate) const PADDED_PASS_ROWS: usize = 256;

/// **The packed groups of chunks of `lengths` tokens** (TF-P02-100): the chunks of at least two
/// and fewer than `chunk` tokens, in order, first fit into passes of `pass` rows by the width each
/// chunk's own pass is cut at (the power of two from `floor` that covers it), a group past
/// [`PADDED_PASS_ROWS`] only while its rows are a whole power of two; only groups of two or more.
#[must_use]
pub(crate) fn packed_groups_of(
    lengths: impl IntoIterator<Item = usize>,
    chunk: usize,
    pass: usize,
    // the narrowest pass the engine cuts a prompt at: sixteen rows on the mixed engine, the head
    // tile (128) on the dense one
    floor: usize,
    // the width that splits the engine's products in two arithmetics (`packing_split`): a run
    // narrower than it packs only into passes narrower than it
    split: Option<usize>,
) -> Vec<Vec<usize>> {
    let lengths: Vec<usize> = lengths.into_iter().collect();
    // **Whole chunks pack where the pass holds more than one** (a routed-stream model's packed pass,
    // `schedule::PACKED_PROMPT_ROWS`): in powers of two of them, so a pass is never padded past its runs
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let whole_width = chunk.max(floor).next_power_of_two();
    let whole_fits = match split {
        Some(split) if whole_width < split => split / 2,
        _ => pass,
    } / whole_width.max(1);
    if chunk > 0 && whole_fits >= 2 {
        let whole: Vec<usize> = lengths
            .iter()
            .enumerate()
            .filter(|(_, length)| **length == chunk)
            .map(|(index, _)| index)
            .collect();
        let mut rest = whole.as_slice();
        while rest.len() >= 2 {
            let take = 1_usize << rest.len().min(whole_fits).ilog2();
            groups.push(rest[..take].to_vec());
            rest = &rest[take..];
        }
    }
    // (rows used, the pass's capacity, members)
    let mut open: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    for (index, length) in lengths.into_iter().enumerate() {
        if length < 2 || length >= chunk || chunk == 0 || length > pass {
            continue;
        }
        let width = length.max(floor).next_power_of_two();
        let capacity = match split {
            Some(split) if width < split => split / 2,
            _ => pass,
        };
        if width > capacity {
            continue;
        }
        if width > pass {
            continue;
        }
        // A packed pass is cut at the power of two that covers its runs: below
        // `PADDED_PASS_ROWS` a pass's rows cost little beside its fixed part, from there on every
        // padded row costs what a real one does (evidence §1), so a wider group takes a run only
        // where its rows stay a whole power of two.
        let takes = |used: usize| {
            let rows = used + width;
            rows <= capacity && (rows <= PADDED_PASS_ROWS || rows.is_power_of_two())
        };
        match open
            .iter_mut()
            .find(|(used, room, _)| *room == capacity && takes(*used))
        {
            Some((used, _, members)) => {
                *used += width;
                members.push(index);
            }
            None => open.push((width, capacity, vec![index])),
        }
    }
    groups.extend(
        open.into_iter()
            .map(|(_, _, members)| members)
            .filter(|members| members.len() > 1),
    );
    groups
}

/// A little-endian `u32` at `at`, or the refusal that names what was being read.
fn word_at(bytes: &[u8], at: usize, subject: &'static str) -> AmdPluginResult<u32> {
    bytes
        .get(at..at.saturating_add(4))
        .and_then(|word| <[u8; 4]>::try_from(word).ok())
        .map(u32::from_le_bytes)
        .ok_or(AmdPluginRefusal::MalformedStepPayload(subject))
}

/// Reads one step payload, refusing anything that is not exactly `16 + 4n` bytes of framing.
///
/// The length rule is exact equality and not `<=`: the binding is the words now, so a longer window
/// is a caller defect and not padding to be ignored. Nothing here scans for trailing zeros and
/// nothing derives the count from a shadow of the seat's position — both were considered and both
/// are refused by ADR-0034, the first because a prompt ending in token id zero would be silently
/// truncated, the second because it is a second place for the host and the device to disagree about
/// where a sequence stands.
///
/// Both framings are read here: `TFS1`, sixteen bytes, and `TFS2`, twenty-four with the seat and a
/// reserved word that must be zero. Which one an executable may send is `execute`'s rule, not this
/// reader's.
pub fn decode_step_payload(bytes: &[u8]) -> AmdPluginResult<StepRequest> {
    let magic = word_at(bytes, 0, "input header")?;
    let (header_bytes, seat) = match magic {
        STEP_PAYLOAD_MAGIC => (STEP_PAYLOAD_HEADER_BYTES, None),
        STEP_PAYLOAD_SEAT_MAGIC => {
            if word_at(bytes, STEP_PAYLOAD_SEAT_RESERVED_OFFSET, "input header")? != 0 {
                return Err(AmdPluginRefusal::MalformedStepPayload("input header"));
            }
            (
                STEP_PAYLOAD_SEAT_HEADER_BYTES,
                Some(word_at(bytes, STEP_PAYLOAD_SEAT_OFFSET, "input header")?),
            )
        }
        _ => return Err(AmdPluginRefusal::MalformedStepPayload("input header")),
    };
    let header = bytes
        .get(..header_bytes)
        .ok_or(AmdPluginRefusal::MalformedStepPayload("input header"))?;
    let count = word_at(header, 4, "input header")?;
    let mut position = [0_u8; 8];
    position.copy_from_slice(
        header
            .get(8..16)
            .ok_or(AmdPluginRefusal::MalformedStepPayload("input header"))?,
    );
    let first_position = u64::from_le_bytes(position);
    let count = usize::try_from(count)
        .map_err(|_| AmdPluginRefusal::MalformedStepPayload("input token count"))?;
    let expected = count
        .checked_mul(4)
        .and_then(|words| words.checked_add(header_bytes))
        .ok_or(AmdPluginRefusal::MalformedStepPayload("input token count"))?;
    if count == 0 || expected != bytes.len() {
        return Err(AmdPluginRefusal::MalformedStepPayload("input token count"));
    }
    let mut tokens = Vec::with_capacity(count);
    for index in 0..count {
        tokens.push(word_at(bytes, header_bytes + index * 4, "input tokens")?);
    }
    Ok(StepRequest {
        tokens,
        first_position,
        seat,
        prompt: false,
    })
}

/// The byte this backend writes past the end of what a conformance execute's inputs produced.
///
/// **A third literal of one rule, and the reason is the same one that duplicates the header.** The
/// rule is `tenta_device::plugin::fixture::execute_tail`'s; this crate may not depend on that
/// crate's `fixture` feature at run time, and the probe in `examples/plugin-serving-step.rs`
/// carries its own copy so that it compares against its own arithmetic rather than against the
/// backend's. `the_execute_tail_is_the_rule_the_fixture_writes` holds this copy against the
/// fixture's through the dev-dependency edge.
///
/// Not `transform(0)`, which is `7`: the tail of a narrowed input binding is zeros, so a caller
/// that bound the whole input allocation instead of the declared window would otherwise produce
/// exactly the row a `transform(0)` tail predicts. Not `0x77` either, which is what a plugin that
/// writes past its window is made to write, so the two misbehaviours stay distinguishable.
pub const EXECUTE_TAIL_SEED: u8 = 0xA5;

/// The poison byte at output-relative index `index`. See [`EXECUTE_TAIL_SEED`].
#[must_use]
pub const fn execute_tail(index: usize) -> u8 {
    EXECUTE_TAIL_SEED ^ (index as u8)
}

/// The resident profile of a Piper voice (ADR-0016 amendment of 2026-11-01): F32 constants only,
/// run by the voice schedule (class 3) through group 34 (`kernels::piper`, `plugin::voice`).
pub(crate) const AMD_VOICE_PROFILE: &str = "piper-vits";

/// **Whether `name` is a voice's profile**, which a load seals as a voice rather than an engine.
#[must_use]
pub(crate) fn is_voice_profile(name: &str) -> bool {
    name == AMD_VOICE_PROFILE
}

// ---- the Whisper engine's roads (TF-P02-129) ----------------------------------------------------

/// **A road a Whisper model does not take**, as the engine-level error a stage word answers: it
/// carries [`crate::kernels::whisper::SpeechRefusal`], so it crosses as `INVALID`, never as a lost
/// device.
pub(super) fn whisper_road(what: &str) -> io::Error {
    crate::kernels::whisper::AmdWhisperRefusal::Unsupported(format!(
        "a Whisper model has no {what}"
    ))
    .into_io()
}

/// **Whether a Whisper decoder step may start at `first`**, as a value decision: at most where the
/// seat stands (`held`, zero when this layer does not know), so every position the step's rows
/// attend to was written for this window.
pub(super) fn admit_speech_step(first: u64, held: Option<u64>) -> AmdPluginResult<()> {
    let held = held.unwrap_or(0);
    if first > held {
        return Err(AmdPluginRefusal::SpeechRefused(format!(
            "a step at position {first} on a seat that holds {held}"
        )));
    }
    Ok(())
}

/// **One decoder step over several Whisper seats** (a row each): every step starts at most where
/// its seat stands ([`admit_speech_step`]), then the engine runs all rows in one pass, each row
/// the single seat's own (`AmdWhisperEngine::step` takes any number of segments). The logits of
/// row `i` stay for `logits_into(i)`. Answers the pass's wall time.
fn whisper_batch(
    engine: &mut crate::kernels::whisper::AmdWhisperEngine,
    written: &[Option<u64>],
    steps: &[(u32, u32, u64)],
    seats: &[usize],
) -> AmdPluginResult<std::time::Duration> {
    let mut segments = Vec::with_capacity(steps.len());
    for ((_, token, position), seat) in steps.iter().zip(seats) {
        admit_speech_step(*position, written.get(*seat).copied().flatten())?;
        segments.push(crate::kernels::whisper::WhisperSegment {
            slot: *seat,
            first: usize::try_from(*position).map_err(|_| {
                AmdPluginRefusal::MalformedStepPayload("a position this host cannot name")
            })?,
            tokens: vec![*token],
        });
    }
    let began = std::time::Instant::now();
    engine.step(&segments).map_err(|error| {
        device_refusal(&crate::kernels::whisper::AmdWhisperRefusal::into_io(error))
    })?;
    Ok(began.elapsed())
}

/// **A word a Whisper model does not answer**, refused by name.
pub(super) fn whisper_refused(what: &str) -> AmdPluginRefusal {
    AmdPluginRefusal::SpeechRefused(format!("a Whisper model has no {what}"))
}

/// **A Whisper seat's promise**: a seat holds the decoder's whole context, cut at the seal, so any
/// promise within it is kept and one past it is refused by name.
fn whisper_reserve(
    engine: &crate::kernels::whisper::AmdWhisperEngine,
    positions: usize,
) -> io::Result<Option<(usize, usize)>> {
    if positions > engine.shape().text_context {
        return Err(crate::kernels::whisper::AmdWhisperRefusal::Invalid(
            "a promise past the decoder's context",
        )
        .into_io());
    }
    Ok(None)
}

/// **A road a vision tower does not take**, as the engine-level error a stage word answers: it
/// crosses as `INVALID`, never as a lost device (ADR-0065 S3).
pub(super) fn vision_road(what: &str) -> io::Error {
    crate::kernels::whisper::AmdWhisperRefusal::Unsupported(format!("a vision tower has no {what}"))
        .into_io()
}

/// **A word a vision tower does not answer**, refused by name.
pub(super) fn vision_refused(what: &str) -> AmdPluginRefusal {
    AmdPluginRefusal::SpeechRefused(format!("a vision tower has no {what}"))
}

/// **A road a post-norm encoder does not take**, as the engine-level error a stage word answers: it
/// crosses as `INVALID`, never as a lost device.
pub(super) fn post_norm_road(what: &str) -> io::Error {
    crate::kernels::whisper::AmdWhisperRefusal::Unsupported(format!(
        "a post-norm encoder has no {what}"
    ))
    .into_io()
}

/// **A word a post-norm encoder does not answer**, refused by name.
pub(super) fn post_norm_refused(what: &str) -> AmdPluginRefusal {
    AmdPluginRefusal::SpeechRefused(format!("a post-norm encoder has no {what}"))
}

/// **A vision tower word's refusal as the plugin's**: the seat's state or a grown region the host
/// refused (`tower-region-exhausted`) `BUSY`; the call `INVALID`, an image's rows past the region
/// with the fixed code `OTHER` ([`AmdPluginRefusal::SpeechInputRefused`]: its sentence says
/// "exceed", which the word rules read as memory) and every other refusal of the call (a window
/// the tower does not take, rows not carried, a writer's shape or window refusal) with the code
/// its words name ([`AmdPluginRefusal::SpeechRefused`]); a pass stopped at a block's end the ordinary `BUSY` recorded by
/// the whole sentence [`tenta_device::plugin::repr::TOWER_PASS_CUT`]; the card's failure as the card's.
pub(crate) fn vision_word_refusal(
    refusal: crate::kernels::vision_model::VisionWordRefusal,
) -> AmdPluginRefusal {
    use crate::kernels::vision_model::VisionWordRefusal;
    match refusal {
        VisionWordRefusal::Busy(why) => AmdPluginRefusal::SpeechSeatHeld(why),
        VisionWordRefusal::Invalid(why) => AmdPluginRefusal::SpeechRefused(why),
        VisionWordRefusal::RowsPastRegion(why) => AmdPluginRefusal::SpeechInputRefused(why),
        VisionWordRefusal::Stopped => {
            const WHY: &str = tenta_device::plugin::repr::TOWER_PASS_CUT
                .split_at("a step is in flight: ".len())
                .1;
            AmdPluginRefusal::StepInFlight(WHY)
        }
        VisionWordRefusal::Device(error) => device_refusal(&error),
    }
}

/// **Why an acquire took nothing**: the `SeatAcquireRepr` exhausted code it answers, and the bytes
/// of the state record the one byte budget could not back where that was why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SeatShort {
    /// The `SeatAcquireRepr` exhausted code.
    pub(crate) exhausted: u32,
    /// The record's bytes the budget could not back; `None` for a pool with no free slot.
    pub(crate) record_dry: Option<u64>,
}

impl SeatShort {
    /// The short a state pool's answer is: `EXHAUSTED_STATE_PAGES` whether the pool had no free
    /// slot or the budget no record for one (the exhausted code does not tell them apart; the
    /// record does).
    pub(crate) const fn of_state_pages(take: StatePageTake) -> Self {
        Self {
            exhausted: tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_STATE_PAGES,
            record_dry: match take {
                StatePageTake::RecordDry { bytes } => Some(bytes),
                StatePageTake::Taken | StatePageTake::NoSlot => None,
            },
        }
    }

    /// **The group 39 record the acquire leaves on its device**: `records-short bytes=<N>
    /// need=state` (code `MEMORY`) for a record the one byte budget could not back, so the host's
    /// room road reads the bytes it is short; nothing for a pool with no free slot (the slot count
    /// is the bound, no memory frees one).
    pub(crate) fn record(&self) -> Option<AmdPluginRefusal> {
        self.record_dry.map(|bytes| AmdPluginRefusal::RecordsShort {
            bytes,
            need: "state",
        })
    }

    /// **The group 39 record of an acquire that came up short, explicit or implicit** (one record for
    /// every exhausted state pool, never none): a state record the one byte budget could not back is
    /// [`Self::record`]'s (`records-short bytes=<N> need=state`, code `MEMORY`, the room road's bytes);
    /// a pool whose every slot an acquired seat holds is
    /// [`AmdPluginRefusal::StateSlotsHeld`] (code `OTHER`: no room buys a slot, the host waits).
    pub(crate) fn acquire_record(&self) -> AmdPluginRefusal {
        self.record().unwrap_or(AmdPluginRefusal::StateSlotsHeld)
    }
}

// ---- the resident model ------------------------------------------------------------------------

/// The two engines this backend can make resident, behind one name.
pub enum ResidentEngine {
    Dense(Box<NativePrefillEngine>),
    Mixed(Box<ScheduleEngine>),
    /// **The Whisper encoder-decoder** (TF-P02-129, schedule class 2): one card, never spanned,
    /// no pool, no prefix sharing, no drafter; its words are group 32's and the ordinary steps.
    Whisper(Box<crate::kernels::whisper::AmdWhisperEngine>),
    /// **The Qwen3-VL vision tower** (ADR-0065 S3, schedule class 2 under its own profile): one
    /// card, never spanned, no pool, no prefix sharing, no step word; its words are group 32's,
    /// each seat holding the image rows of the windows it was given.
    Vision(Box<crate::kernels::vision_model::AmdVisionModel>),
    /// **The post-norm cross-encoder** (profile kind 15, ADR-0043 amendment of 2026-12-01): one card,
    /// never spanned, no pool, no prefix sharing, no step word; its one word is the encode word.
    PostNorm(Box<crate::kernels::post_norm::AmdPostNormEngine>),
    /// **NemoChonk Nano on two cards** (schedule class 7, ADR-0016 amendment of 2026-12-22): one opaque owner over both,
    /// so the model has no stages and no ranks; one seat, prompts and one-token steps.
    Nano(Box<super::nano::NanoResidentPair>),
}

// SAFETY: restated for the engine exactly as `unsafe impl Send for SharedAllocation` argues it for
// a mapped KFD allocation — the mapping, the KFD handle and the file descriptors behind it belong
// to the process, not to the thread that made them. Every value of this type lives inside
// `AmdBackend`, which is reachable only through the mutex in `executor::backend`, so no two threads
// ever hold one at the same time. **The shared record table** (ADR-0069 step 4): from
// `attach_drafter` to its detach the engine and its attached drafter share one
// `Rc<RefCell<PoolRecords>>` (`state_pages::SharedRecords`), and the drafter lives inside the
// engine meanwhile (`attach_drafter` takes the `Box<Drafter>`; `attach_drafter_walking` lends only
// to the same engine's `state_pages`), so both clones move together with the engine when `run_group`
// hands a rank engine to a follower thread; every detach road (and `take_dspine_apart`) takes the
// rings back into a table of the drafter's own first, so no `Rc` is shared past the attachment
// (`RingPool::take_back` debug-asserts `strong_count == 1`). **The Nano pair** holds two cards' runners and buffers of
// the same kind and shares nothing outside its box: the worker lease of a prompt lives inside the call that took it, so
// no lease crosses a thread with the engine.
unsafe impl Send for ResidentEngine {}

impl ResidentEngine {
    /// **This card's pool as the plugin's store words ask it** ([`super::store_cards::StoreCard`]):
    /// the mixed engine's and the dense engine's; an encoder's and a vision tower's keep no store.
    pub(crate) fn store_card(&self) -> Option<&dyn super::store_cards::StoreCard> {
        match self {
            Self::Mixed(engine) => Some(engine.as_ref()),
            Self::Dense(engine) => Some(engine.as_ref()),
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => None,
        }
    }

    /// [`Self::store_card`], to move it.
    pub(crate) fn store_card_mut(&mut self) -> Option<&mut dyn super::store_cards::StoreCard> {
        match self {
            Self::Mixed(engine) => Some(engine.as_mut()),
            Self::Dense(engine) => Some(engine.as_mut()),
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => None,
        }
    }

    /// **What this engine reports it computes** of the prompt products and the decode head (ABI
    /// 22); the dense engine has neither MXFP4 products nor a lossy head, and reports neither.
    pub(super) fn precision_outcomes(
        &self,
    ) -> (
        Option<crate::kernels::precision::Outcome>,
        Option<crate::kernels::precision::Outcome>,
    ) {
        match self {
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => (None, None),
            // a Gemma 4 program reports its prompt part (ADR-0016 amendment of 2026-12-07); the Bielik plan none
            Self::Dense(engine) => (engine.gemma4_prompt_outcome(), None),
            Self::Mixed(engine) => engine.precision_outcomes(),
        }
    }

    /// **Whether this engine's tensor group sends its partials as BF16** (TF-P02-104): the mixed
    /// engine's groups and a Gemma 4 rank's by default; the Bielik plan's groups exchange `f32` rows.
    pub(super) fn tensor_exchange_bf16(&self) -> bool {
        match self {
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => false,
            Self::Dense(engine) => engine.tensor_exchange_bf16(),
            Self::Mixed(engine) => engine.tensor_exchange_bf16(),
        }
    }

    /// **The key and value cache this engine cut** (ABI 22 `get_precision_plan`'s cache roles,
    /// 2026-11-19): read off what each engine holds, never the plan it was cut under. Whisper's
    /// self-attention cache and the vision tower's rows are half precision; the dense engine's
    /// streams are its cut's (half precision: it cuts no other pair); the mixed engine's are its
    /// cut's `RecurrentCache`.
    pub(super) fn cache_streams(&self) -> crate::kernels::catalogue::CacheStreams {
        match self {
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) => {
                crate::kernels::catalogue::CacheStreams::HALF
            }
            Self::Nano(_) => crate::kernels::catalogue::CacheStreams::FP8,
            Self::Dense(engine) => engine.cache_streams(),
            Self::Mixed(engine) => engine.cache_streams(),
        }
    }

    /// The pipeline stage this engine is, when its model spans cards (ABI 21 group 23).
    pub(super) fn stage_port(&mut self) -> Option<&mut crate::kernels::stage::StagePort> {
        match self {
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => None,
            Self::Dense(engine) => engine.stage_port_mut(),
            Self::Mixed(engine) => engine.stage_port_mut(),
        }
    }

    /// Selects the seat the next single-seat word runs on.
    pub(super) fn select(&mut self, seat: crate::kernels::chunk::Seat) -> io::Result<()> {
        match self {
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => Ok(()),
            Self::Dense(engine) => engine.set_sequence(seat),
            Self::Mixed(engine) => engine.select_seat(seat),
        }
    }

    fn placement_ledger(&self) -> io::Result<PlacementLedgerRepr> {
        let (placement, retention) = match self {
            // both cards' figures, each card counted once
            Self::Nano(pair) => {
                let cards = pair.placements()?;
                let ledgers = cards
                    .into_iter()
                    .map(|(card, plan, retention)| (card, placement_ledger_of(&plan, retention)));
                return fold_stage_ledgers(&ledgers.collect::<Vec<_>>())
                    .ok_or_else(|| io::Error::other("a model of no cards"));
            }
            Self::Whisper(engine) => engine.placement(),
            Self::Vision(engine) => engine.placement(),
            Self::PostNorm(engine) => engine.placement(),
            Self::Dense(engine) => engine.placement(),
            Self::Mixed(engine) => engine.placement(),
        }?;
        Ok(placement_ledger_of(&placement, retention))
    }
}

/// **The rows one verify call of Muse Glimmer takes on one AMD card** (ABI 84): 128, the pass's ceiling, so the R9700
/// table's eight live seats at sixteen rows each are one call (the coordinator's ruling of 2026-12-20; eight clients
/// 293.92 t/s over the wall, median 85.16, against 286.13 and 66.84 at 8 rows in one 64-row call,
/// `evidence/TF-P02-141/amd-muse-glimmer-width-sweep-20261220.md`).
pub const MUSE_GLIMMER_VERIFY_CALL_ROWS: u64 = 128;
/// **The rows one verify call of NemoChonk Nano takes** (ABI 84): 96, one pass over 32 seats of two drafts each, which
/// reads the experts once. They have room to wait for their commit whatever the seats hold
/// (`kernels::nemochonk::UNSURE_ROWS`), so the host never offers a round that the pool has to refuse.
pub const NANO_VERIFY_CALL_ROWS: u64 = crate::kernels::nemochonk::UNSURE_ROWS as u64;

/// A model this backend holds on the card.
///
/// **Named `LoadedModel` and not `ResidentModel`**, for the reason `chunk::ResidentLayout`'s own
/// doc already gives: `tenta-model-runtime` has a `ResidentModel`, and two crates sharing that word
/// for two different things is the duplicate the validator's type allowlist exists to refuse.
pub struct LoadedModel {
    /// The raw device handle this model belongs to.
    pub device: u64,
    /// The card's `gpu_id`, copied from the device record at load.
    pub physical: u64,
    /// `ModelSnapshotRepr::snapshot_hash`, echoed back on refusal.
    pub snapshot: ContentHashRepr,
    pub vocabulary: usize,
    pub seats: usize,
    /// **Which seat ids are acquired** (ABI 41 group 38): a few bytes a id, no memory. A seat that a
    /// word names before `acquire_seat` is acquired implicitly by that word.
    pub seat_ids: Vec<bool>,
    /// **The per-card cost of a seat last named on stderr** (`seat_supply`'s `state`, `shadow` and
    /// `ring` of each card), named again only when it changes.
    pub(crate) seat_cost_named: Option<Vec<(u64, u64, u64)>>,
    /// The records given back still waiting and the queues blocking them, a card, as
    /// `get_seat_supply` last named them (`tenta-backend-amd seat_supply`).
    pub(crate) seat_credit_named: Option<Vec<(usize, u64)>>,
    /// The last `tenta-backend-amd card_queues` census a seat supply of this model printed
    /// (`--diagnostics seat-trace`), printed again only when it changes.
    pub(crate) card_queues_named: Option<String>,
    /// **The seat image in flight** (ABI 49 group 43): the last export query and one import.
    pub(crate) seat_image: super::seat_images::SeatImageState,
    /// Whether the state pool of every card was emptied for on-demand seats (first use).
    pub pages_started: bool,
    pub minimum_prefill_chunk: usize,
    /// The positions this model's cache was cut for.
    pub window: u64,
    /// The engine, or **the first stage** of a model spanned across cards (ABI 21 group 23).
    pub engine: ResidentEngine,
    /// **The stages after the first**, in order, each on its own card. Empty for a model that is
    /// not spanned. Every word runs on `engine` and then on each of these, the seam handed over
    /// between them; the last answers the rows.
    pub stages: Vec<ResidentEngine>,
    /// **Why this spanned model is fenced**, once a stage failed part way through a word: the
    /// stages no longer hold one state, so every later word is refused with this.
    pub fenced: Option<String>,
    /// The shape this model's metadata declared, and the one source of whether its seats rewind:
    /// [`tenta_core_types::ModelShape::rewinds`].
    pub shape: ModelShape,
    /// **The device time of each seat's last step, in nanoseconds** (ADR-0037), or
    /// [`OCCUPANCY_UNKNOWN`]. The interval is the engine's own — the same `Duration` its step
    /// entry points answer and the direct path records as `device-occupancy-submit-to-completion-v1`
    /// — so the two paths report one figure for one step. One entry per seat.
    pub occupancy: Vec<u64>,
    /// **Each seat's verify waiting for its commit** (ABI 20 group 22): the run's first position
    /// and length. While one stands, every word naming the seat but `commit_verified` and
    /// `release_seat` is refused `BUSY`.
    pub pending: Vec<Option<(u64, u64)>>,
    /// **How many positions each seat holds, where this layer knows it** (ABI 20 group 22). The
    /// dense engine counts blocks, not positions, and a verify must start exactly where its seat
    /// stands; `None` after a word whose position count this layer does not follow (the prefix
    /// words), which leaves that check to the host until the next step names the position again.
    pub written: Vec<Option<u64>>,
    /// **The peer links of a spanned model on E2's road** (multi-GPU slice E2), or `None` for a
    /// model that is not spanned or keeps E1's host seam. Last, so it drops after the engines.
    pub(crate) road: Option<super::pipeline::PeerRoad>,
    /// **Whether the stages are a tensor-parallel group** (ADR-0048): two cards each holding the whole
    /// model, every word run on both at once.
    pub(crate) tensor: bool,
    /// The rows the second card of a tensor-parallel group answers into and nobody reads: both
    /// cards run the same word, and only the first card's rows go back to the host.
    pub(crate) tensor_rows: Vec<Vec<f32>>,
    /// **The links between a tensor group's ranks, as its startup measurement timed them**
    /// (ADR-0049 decision 9, slice S24-9): one a pair in `(0, 1), (0, 2), ..` order, answered to
    /// the host by group 25's `get_tensor_links` (ABI 23). Empty for a model that is no group.
    pub(crate) tensor_links: Vec<tenta_device::plugin::repr::TensorLinkRepr>,
    /// **What a tensor group is composed as** (ABI 24 group 26, ADR-0049 decision 10): its size,
    /// layout, sums, canonical depth, exchange algorithms and exchange precision, as its connection
    /// and startup measurement settled them. `None` for a model that is no group, which answers one
    /// rank.
    pub(crate) tensor_composition: Option<tenta_device::plugin::repr::TensorCompositionRepr>,
    /// **The group across plugin instances this model is one member of** (ABI 25 group 27), as its
    /// load joined it; `None` for every other model.
    pub(crate) member: Option<tenta_device::plugin::repr::TensorMemberRepr>,
    /// **The member's link to its host's relay** (ABI 25), connected at the seal; dropped after the
    /// engines, so its threads leave once nothing queues a cut.
    pub(crate) member_link: Option<std::sync::Arc<crate::kernels::remote::MemberLink>>,
    /// **The least pool every member's ranks stated at the seal** (agreement round 3,
    /// [`crate::kernels::remote::AGREE_POOL`]): `(card blocks, store blocks)`, the least of each over
    /// every rank of the group, which the seat capacity answers so the leader never admits a request
    /// a follower's cards cannot hold. `None` for a load that is no member.
    pub(crate) member_pool_least: Option<(u64, u64)>,
    /// **The meeting every card of this tensor group crosses** (ADR-0049 slice S24-13b review H1),
    /// which each group word stamps with its own arguments before its cards run.
    pub(crate) tensor_meeting: Option<std::sync::Arc<crate::kernels::group::TensorMeeting>>,
    /// Where a tensor-parallel model's attached drafter computes its feed-forwards, and why
    /// (TF-P02-095 S12, review M1).
    pub(crate) drafter_feed_forwards: Option<super::tensor::DrafterFeedForwards>,
    /// **What this model computes in** (ABI 22 group 24): its plan with the developer variables
    /// applied, the value every engine of it was cut with.
    pub(crate) precision: crate::kernels::precision::ModelPrecision,
    /// The plan the host requested on its load (ABI 22), empty for none: the requirement each role
    /// of its effective plan echoes.
    pub(crate) plan: Vec<tenta_device::plugin::repr::PrecisionRoleRepr>,
    /// **The host move pool this model promised KFD's bound** (ADR-0050 role 20): taken off as its
    /// regions register (`register_region`), the rest given back when the model goes.
    pub(crate) move_pool_promise: Option<crate::memory::system_bound::MovePoolPromise>,
    /// **The prefix handles this model's seats published** (ABI 26 group 28, ADR-0052), by the
    /// host's number: each holds one reference on its blocks until the host drops it.
    pub(crate) shares: std::collections::BTreeMap<u64, SharedPrefix>,
    /// **The host bytes this model's recurrent snapshot store may hold** (ABI 27 group 29,
    /// ADR-0053): zero, the default, is the store off and every publication of a seat that cannot
    /// rewind a miss.
    pub(crate) snapshot_budget: u64,
    /// **The transfer image staged for an export and the image an import is receiving** (ABI 28
    /// group 30, ADR-0054): one of each per workspace at a time.
    pub(crate) transfer: TransferState,
    /// **The registered regions and the moves in flight** (ABI 54 group 44): see
    /// [`super::transfer_async`].
    pub(crate) transfers: super::transfer_async::AsyncTransfers,
    /// **This model's image placeholder** (ADR-0065 §4, `image_embedding_token`): the profile-level
    /// constant of its architecture ([`super::image_rows::image_embedding_token`]), `None` for a
    /// model that takes no image rows.
    pub(crate) image_token: Option<u32>,
    /// **The vision tower this text model reads image rows from** (ABI 38 `attach_tower`), and
    /// what each seat has consumed of its tower seat's rows; `None` while none is attached.
    pub(crate) images: Option<TextImages>,
    /// **The step this model holds in flight** (ABI 36 group 35, ADR-0064): its ticket, its steps
    /// and the pass on the card or its answer, until `collect_step`. See [`super::async_step`].
    pub(crate) in_flight: tenta_pool_runtime::FlightSlot<
        crate::kernels::schedule::StepFlight,
        super::async_step::AmdTickets,
    >,
    /// **The chained greedy rounds this model holds** (ABI 44 group 41): their tickets and steps;
    /// the passes themselves are the engine's (`ScheduleEngine::chained`), in the same order. See
    /// [`tenta_pool_runtime::ChainedRounds`].
    pub(crate) chained: tenta_pool_runtime::ChainedRounds<(), super::async_step::AmdTickets>,
}

/// **A text model's attached tower** (ABI 38 `attach_tower`): the tower model's raw handle and, for
/// each seat `s`, what it has consumed of tower seat `s`'s rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TextImages {
    pub tower: u64,
    pub seats: Vec<super::image_rows::SeatRows>,
}

/// **What group 30's windowed words hold between two windows** (ABI 28, ADR-0054).
#[derive(Debug, Default)]
pub(crate) struct TransferState {
    /// The image the last export query began: the handle, the image's length, its header, each
    /// card's part's bytes and the blocks its copies read.
    staged: Option<StagedExport>,
    /// The image an import is receiving: the seat, the positions, the image's length and the
    /// bytes so far.
    receiving: Option<PendingImport>,
}

#[derive(Debug)]
struct StagedExport {
    handle: u64,
    image_bytes: u64,
    header: Vec<u8>,
    /// Each card's part's bytes, streamed through that card's banks (`read_export`), in rank
    /// order.
    cards: Vec<usize>,
    /// The handle's blocks the cards' copies read: a spill that renamed one since ends the export.
    blocks: Vec<u32>,
}

#[derive(Debug)]
struct PendingImport {
    /// **The import's windows in order** (the shared cursor, `tenta_pool_runtime::transfer`): its key
    /// the seat's slot and the image's positions, the image's bytes and those received so far.
    windows: tenta_pool_runtime::transfer::ImportWindows<(u32, u64)>,
    /// The image's layout, once its header was found to be this model's for `positions` and every
    /// card mapped the seat and began its import; `None` is an image that will answer a miss
    /// whatever arrives (not this model's, no room, a bank or a copy that failed), its windows still
    /// taken in order so the host's loop ends where it expects (critic M1).
    layout: Option<super::transfer_image::ImageLayout>,
    /// Whether the seat maps blocks of this import on some card, which every road that ends the
    /// import without settling it gives back.
    mapped: bool,
    /// **Why the image will answer a miss** (its group 39 record, ABI 42): decided at the first
    /// window or at a window the banks could not take, recorded at the completing window, where the
    /// miss is answered.
    miss: Option<AmdPluginRefusal>,
}

impl super::transfer_image::ImportCards for crate::kernels::schedule::ScheduleEngine {
    type Seat = crate::kernels::chunk::Seat;
    type Error = std::io::Error;

    fn admit_import(
        &self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
        layout: &super::transfer_image::CardLayout,
    ) -> std::io::Result<()> {
        Self::admit_import(self, seat, positions, card_part(layout)?)
    }
    fn prepare_import(
        &mut self,
        _: &super::transfer_image::CardLayout,
        road: super::transfer_image::ImportRoad,
    ) -> std::io::Result<()> {
        match road {
            super::transfer_image::ImportRoad::Banks => Self::prepare_import(self),
            super::transfer_image::ImportRoad::Chain => self.prepare_transfer_queue(),
        }
    }
    fn map_import(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
        layout: &super::transfer_image::CardLayout,
        road: super::transfer_image::ImportRoad,
    ) -> std::io::Result<Vec<u32>> {
        let part = card_part(layout)?;
        match road {
            super::transfer_image::ImportRoad::Banks => {
                Self::map_import(self, seat, positions, part)
            }
            super::transfer_image::ImportRoad::Chain => {
                Self::open_prefix_import_chain(self, seat, positions, part)
            }
        }
    }
    fn release_seat(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        road: super::transfer_image::ImportRoad,
    ) -> std::io::Result<()> {
        // the copies in flight land before the blocks they write go back (a chain's map enqueued
        // none yet)
        match road {
            super::transfer_image::ImportRoad::Banks => self.end_transfer(),
            super::transfer_image::ImportRoad::Chain => {
                self.drop_import_chain(seat.index());
                self.pin_drafter_seat(seat.index(), false);
            }
        }
        self.truncate_sequence(seat, 0).map(|_| ())
    }
}

/// A card's part of an image as the engine's words take it: `(key/value bytes, state bytes, the
/// drafter positions carried)`.
fn card_part(layout: &super::transfer_image::CardLayout) -> std::io::Result<(usize, usize, usize)> {
    let word = |value: u64| usize::try_from(value).map_err(std::io::Error::other);
    Ok((
        word(layout.kv_bytes)?,
        word(layout.state_bytes)?,
        word(u64::from(layout.ring))?,
    ))
}

/// **One published prefix handle** (ABI 26 group 28): the physical blocks it holds a reference on,
/// in order, how many positions they cover, and who may attach it — and, for a seat that cannot
/// rewind, whether every card holds the seat's recurrent snapshot under it (ADR-0053).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedPrefix {
    pub(super) blocks: Vec<u32>,
    pub(super) positions: u64,
    pub(super) scope: u32,
    /// The publishing request's tenant and security context.
    pub(super) owner: (u64, u64),
    /// Whether the handle holds a snapshot page on every card of the model (ADR-0053).
    pub(super) snapshot: bool,
    /// **Whether it holds a ring seat's lanes from their heads** (ABI 73, ADR-0069 amendment of 2026-12-05 decision 7):
    /// its sliding lanes keep only the window behind its end, so it attaches only there.
    pub(super) at_own_end: bool,
}

/// **The block words of an engine whose seats share prefix blocks** (ABI 26 group 28): the dense
/// engine's and the mixed engine's, which keep one table each with the same rules.
trait PrefixBlocks {
    fn held_blocks(&self, seat: crate::kernels::chunk::Seat) -> usize;
    fn share_prefix(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
    ) -> io::Result<Vec<u32>>;
    /// `blocks` are a handle of `[0, positions)` (a ring seat's from each lane's head, ABI 73).
    fn adopt_prefix(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
        blocks: &[u32],
    ) -> io::Result<()>;
    fn unshare_prefix(&mut self, blocks: &[u32]) -> io::Result<usize>;
    fn prefix_holding(&self, blocks: &[u32], seat: crate::kernels::chunk::Seat) -> (usize, usize);
    /// Whether its seats hold ring lanes, so a handle attaches only at its own end (ABI 73).
    fn rings(&self) -> bool;
}

impl PrefixBlocks for NativePrefillEngine {
    fn held_blocks(&self, seat: crate::kernels::chunk::Seat) -> usize {
        Self::held_blocks(self, seat)
    }
    fn share_prefix(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
    ) -> io::Result<Vec<u32>> {
        Self::share_prefix(self, seat, positions)
    }
    fn adopt_prefix(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
        blocks: &[u32],
    ) -> io::Result<()> {
        Self::adopt_prefix(self, seat, positions, blocks)
    }
    fn unshare_prefix(&mut self, blocks: &[u32]) -> io::Result<usize> {
        Self::unshare_prefix(self, blocks)
    }
    fn prefix_holding(&self, blocks: &[u32], seat: crate::kernels::chunk::Seat) -> (usize, usize) {
        Self::prefix_holding(self, blocks, seat)
    }
    fn rings(&self) -> bool {
        self.ring_lanes()
    }
}

impl PrefixBlocks for ScheduleEngine {
    fn held_blocks(&self, seat: crate::kernels::chunk::Seat) -> usize {
        Self::held_blocks(self, seat)
    }
    fn share_prefix(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
    ) -> io::Result<Vec<u32>> {
        Self::share_prefix(self, seat, positions)
    }
    fn adopt_prefix(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        _positions: usize,
        blocks: &[u32],
    ) -> io::Result<()> {
        // one lane: the blocks are the handle's first `positions / block`
        Self::adopt_prefix(self, seat, blocks)
    }
    fn unshare_prefix(&mut self, blocks: &[u32]) -> io::Result<usize> {
        Self::unshare_prefix(self, blocks)
    }
    fn prefix_holding(&self, blocks: &[u32], seat: crate::kernels::chunk::Seat) -> (usize, usize) {
        Self::prefix_holding(self, blocks, seat)
    }
    fn rings(&self) -> bool {
        false
    }
}

/// **Shares `seat`'s first `positions` positions on every card** of a model whose seats share blocks alone, in rank
/// order (ADR-0052 amendment of 2026-12-07): a first card that fails holds nothing; a later card that fails, or that
/// shared other blocks than the first (a tensor group's ranks hold one map), fences.
fn share_blocks_across(
    cards: &mut [&mut dyn PrefixBlocks],
    seat: crate::kernels::chunk::Seat,
    positions: usize,
) -> Across<Vec<u32>> {
    let mut first: Option<Vec<u32>> = None;
    for (index, card) in cards.iter_mut().enumerate() {
        match (index, card.share_prefix(seat, positions)) {
            (0, Ok(blocks)) => first = Some(blocks),
            (0, Err(error)) => return Across::Refused(error),
            (_, Ok(blocks)) if first.as_ref() == Some(&blocks) => {}
            (_, Ok(_)) => {
                return Across::Fenced(format!("card {index} shared other blocks than card 0"));
            }
            (_, Err(error)) => return Across::Fenced(format!("card {index}: {error}")),
        }
    }
    first.map_or(Across::Miss, Across::Done)
}

/// **Maps a handle's `blocks` of `[0, positions)` into the empty `seat` on every card**, in rank order: a first card
/// that fails holds nothing; a later one fences.
fn adopt_blocks_across(
    cards: &mut [&mut dyn PrefixBlocks],
    seat: crate::kernels::chunk::Seat,
    positions: usize,
    blocks: &[u32],
) -> Across<()> {
    for (index, card) in cards.iter_mut().enumerate() {
        if let Err(error) = card.adopt_prefix(seat, positions, blocks) {
            return if index == 0 {
                Across::Refused(error)
            } else {
                Across::Fenced(format!("card {index}: {error}"))
            };
        }
    }
    Across::Done(())
}

/// **Gives a handle's `blocks` back on every card**: a first card that fails holds the handle still; a later one
/// fences.
fn unshare_blocks_across(cards: &mut [&mut dyn PrefixBlocks], blocks: &[u32]) -> Across<()> {
    for (index, card) in cards.iter_mut().enumerate() {
        match card.unshare_prefix(blocks) {
            Ok(_) => {}
            Err(error) if index == 0 => return Across::Refused(error),
            Err(error) => return Across::Fenced(format!("card {index}: {error}")),
        }
    }
    Across::Done(())
}

/// **What decides how a model's seats share prefixes**, named so the rule is reached by a test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SharingFacts {
    member: bool,
    rewinds: bool,
    dense: bool,
    spanned: bool,
    tensor: bool,
    snapshot_budget: u64,
    every_card_shares: bool,
}

/// **How a model's seats share prefixes**, or `None`: the dense engine of a model whose seats rewind
/// shares blocks (ADR-0052), unspanned or on every rank of an in-process tensor group, whose ranks
/// hold one map (ADR-0052 amendment of 2026-12-07); and so does the mixed engine of a model whose
/// seats rewind on one card or on every rank of an in-process tensor group whose tables share (the
/// routed-experts engine, ADR-0066 slice S9, its group since the ADR-0049 amendment of 2026-12-07; an
/// encoder's seats never publish); the mixed engine of a model whose seats fold a recurrence
/// shares blocks and a snapshot, on one card or on every rank of an in-process tensor group, once
/// the host gave the snapshot store a budget and every card's table shares (ADR-0053). A member of
/// a group across processes, a pipeline-spanned model and a grid card share nothing.
const fn sharing_of(facts: SharingFacts) -> Option<Sharing> {
    if facts.member {
        return None;
    }
    if facts.dense {
        return if facts.rewinds && (!facts.spanned || facts.tensor) {
            Some(Sharing::Blocks)
        } else {
            None
        };
    }
    if facts.rewinds {
        // the mixed engine's rewinding seats on every rank of an in-process tensor group too (ADR-0049
        // amendment of 2026-12-07: a routed group's ranks each hold the whole cache under one map)
        return if (!facts.spanned || facts.tensor) && facts.every_card_shares {
            Some(Sharing::Blocks)
        } else {
            None
        };
    }
    if !facts.rewinds
        && facts.snapshot_budget > 0
        && (!facts.spanned || facts.tensor)
        && facts.every_card_shares
    {
        Some(Sharing::Snapshots)
    } else {
        None
    }
}

/// **Whether a published handle admits an attach of `positions` by `asking`**: its scope admits
/// the request, the positions are whole blocks within the handle, and — for a handle with a
/// snapshot or of a ring's lanes — exactly the handle's own positions, where its state or its window stands
/// (ADR-0053 decision 3; ABI 73).
fn attach_admits(held: &SharedPrefix, positions: u64, asking: (u64, u64)) -> bool {
    let block = crate::kernels::chunk::KV_BLOCK_POSITIONS as u64;
    tenta_device::plugin::repr::PrefixShareRepr::scope_admits(held.scope, held.owner, asking)
        && positions <= held.positions
        && positions.is_multiple_of(block)
        && (!(held.snapshot || held.at_own_end) || positions == held.positions)
}

/// **`spill_prefix`'s admission of a held handle** (ABI 59): the asking scope may reach it, as an
/// attach's must; a spill names no positions, so a snapshot handle is spilled as any other.
fn spill_admits(held: &SharedPrefix, asking: (u64, u64)) -> bool {
    tenta_device::plugin::repr::PrefixShareRepr::scope_admits(held.scope, held.owner, asking)
}

/// **`set_snapshot_budget`'s admission**: refused `BUSY` while live handles hold pages, whose
/// records the host owns.
fn admit_snapshot_budget(held: usize) -> AmdPluginResult<()> {
    if held > 0 {
        return Err(AmdPluginRefusal::SnapshotsHeld { pages: held });
    }
    Ok(())
}

/// **How a model's seats share prefixes** (ADR-0052, ADR-0053): the shared transfer engine's
/// one name (`tenta_pool_runtime::transfer::Sharing`): `Blocks` the dense engine of an unspanned
/// model whose seats rewind, `Snapshots` the mixed engine of a model whose seats fold a recurrence,
/// on one card or on every rank of an in-process tensor group.
pub(super) use tenta_pool_runtime::transfer::Sharing;

/// **How many prefix handles one model holds at most.** The host's tree bounds its own below this;
/// a publish past it is a miss, never an eviction this layer would have to choose.
pub const MAX_SHARED_PREFIXES: usize = 4096;

/// What [`LoadedModel::occupancy`] holds for a seat no step has run on since it was last released,
/// or whose last step refused: the ABI's "unknown".
pub const OCCUPANCY_UNKNOWN: u64 = u64::MAX;

/// **Whether a trim the card refused fences the model** ([`LoadedModel::trim_shared_tails`]): a
/// copy queue lost without a certain retirement (`queue_lost`, ADR-0032), or an error a word would
/// answer `DEVICE_LOST` for by the plugin's one classification ([`device_refusal`]: what the card
/// itself answered a wait, a copy, a row write or an unmap). A refusal that moved nothing (the
/// table's, a pool short of room, the ordinary `BUSY`) is named on stderr and fences nothing.
pub(crate) fn trim_refusal_fences(error: &io::Error, queue_lost: bool) -> bool {
    use tenta_device::plugin::refusal::RefusalClass;
    queue_lost || device_refusal(error).refusal_class() == RefusalClass::DeviceLost
}

/// A queue's serial as a diagnostic line names it, `none` for a queue not made.
pub(crate) fn queue_serial_named(serial: Option<u64>) -> String {
    serial.map_or_else(|| "none".to_owned(), |serial| serial.to_string())
}

/// A step's device time as the word crosses: whole nanoseconds, saturating below the unknown.
pub(crate) fn occupancy_word(elapsed: std::time::Duration) -> u64 {
    u64::try_from(elapsed.as_nanos())
        .unwrap_or(OCCUPANCY_UNKNOWN - 1)
        .min(OCCUPANCY_UNKNOWN - 1)
}

/// **Applies one step's occupancy outcome to every seat it names, in place.**
///
/// `elapsed` is `None` before a step dispatches, and for a step that refused before or during
/// dispatch: every named seat gets [`OCCUPANCY_UNKNOWN`], the same word [`LoadedModel::release_seat`]
/// leaves a seat with no step has run on since. `Some` is one duration for the one dispatch that
/// answered it, so every seat in `seats` gets that same word — a batched step's device time is the
/// dispatch's, not divided among the seats it moved.
///
/// A free function over a plain `&mut [u64]` and not a `LoadedModel` method, for the reason
/// [`admit_truncation`] is one: nothing here needs an engine cut on a card, so a test reaches it
/// without one.
pub(super) fn apply_occupancy(
    occupancy: &mut [u64],
    seats: &[usize],
    elapsed: Option<std::time::Duration>,
) {
    let word = elapsed.map_or(OCCUPANCY_UNKNOWN, occupancy_word);
    for &seat in seats {
        if let Some(slot) = occupancy.get_mut(seat) {
            *slot = word;
        }
    }
}

impl LoadedModel {
    /// **Whether a step word of this model may run with the plugin's lock released** (TF-P02-117):
    /// a whole model on one card — no later stage, no tensor group, no member of one, no peer road, no Nano pair, whose
    /// one engine runs on two. Every other model's words keep the lock for their whole length, as before.
    pub(crate) fn steps_unlocked(&self) -> bool {
        !matches!(self.engine, ResidentEngine::Nano(_))
            && self.stages.is_empty()
            && !self.tensor
            && self.member.is_none()
            && self.member_link.is_none()
            && self.road.is_none()
    }
}

// ---- asynchronous steps (ABI 36 group 35, ADR-0064) --------------------------------------------

/// **Waits for a step left in flight on `engine` and reads its rows into `rows`**: the mixed
/// engine's `complete_step`; no other engine leaves a step in flight.
fn complete_on(
    engine: &mut ResidentEngine,
    flight: crate::kernels::schedule::StepFlight,
    rows: &mut [&mut [f32]],
) -> io::Result<std::time::Duration> {
    match engine {
        ResidentEngine::Mixed(engine) => engine.complete_step(flight, rows),
        _ => Err(io::Error::other(
            "a step in flight on an engine that leaves none in flight",
        )),
    }
}

impl LoadedModel {
    /// **Whether this model's step can be left in flight** (ADR-0064): a whole model on one card
    /// ([`Self::steps_unlocked`]) on the mixed engine, whose pass ends in one submission with one
    /// completion signal. Every other model answers its ticket at enqueue.
    pub(crate) fn defers_steps(&self) -> bool {
        self.steps_unlocked() && matches!(self.engine, ResidentEngine::Mixed(_))
    }

    /// **`enqueue_step_rows` on this model** (ADR-0064): `step_rows`' own admission of the batch
    /// (a refusal here has no effect), a second ticket refused `BUSY`, then the step's pass
    /// submitted and left in flight under `key`. A pass refused by the engine is the ticket's
    /// failure, answered at collect exactly as `step_rows` would have refused it. Nothing the
    /// seats report moves here: their positions and occupancy move at collect.
    pub(crate) fn submit_step_rows(
        &mut self,
        key: super::async_step::TicketKey,
        steps: &[(u32, u32, u64)],
    ) -> AmdPluginResult<()> {
        self.in_flight.admit()?;
        if self.chained.is_live() {
            return Err(AmdPluginRefusal::StepInFlight(
                tenta_pool_runtime::tickets::CHAINED_ROUND_IN_FLIGHT,
            ));
        }
        for (slot, _, _) in steps {
            self.ensure_seat(*slot)?;
        }
        let seats = self.admit_batch(steps)?;
        let submitted = self.submit_on_card(steps, &seats);
        self.in_flight
            .start(key, steps.to_vec(), seats, self.vocabulary, submitted);
        Ok(())
    }

    /// The pass of [`Self::submit_step_rows`]: a batch of one is the ordinary step's pass (as
    /// [`Self::step_into`] runs it), a batch of several the batched pass (as [`Self::step_rows`]).
    fn submit_on_card(
        &mut self,
        steps: &[(u32, u32, u64)],
        seats: &[usize],
    ) -> AmdPluginResult<crate::kernels::schedule::StepFlight> {
        if let ([(_, token, position)], [seat]) = (steps, seats) {
            if self.pending.get(*seat).is_some_and(Option::is_some) {
                return Err(device_refusal(&io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("seat {seat} has a verify waiting for its commit"),
                )));
            }
            self.stamp_word([1, *seat as u64, *position, u64::from(*token)]);
            let first = usize::try_from(*position).map_err(|_| {
                device_refusal(&io::Error::other(
                    "a position exceeds what this host can name",
                ))
            })?;
            let ResidentEngine::Mixed(engine) = &mut self.engine else {
                return Err(AmdPluginRefusal::NoResidentModel(
                    "this model's engine leaves no step in flight",
                ));
            };
            return engine
                .select_seat(crate::kernels::chunk::Seat::admitted(*seat))
                .and_then(|()| engine.decode_logits_submit(*token, first))
                .map_err(|error| device_refusal(&error));
        }
        let mut tokens = Vec::with_capacity(steps.len());
        let mut batch_streams = Vec::with_capacity(steps.len());
        for ((_, token, position), seat) in steps.iter().zip(seats) {
            tokens.push(*token);
            batch_streams.push(crate::kernels::chunk::BatchStream {
                position: u32::try_from(*position).map_err(|_| {
                    AmdPluginRefusal::PositionOutsideWindow {
                        first: *position,
                        count: 1,
                        window: self.window,
                    }
                })?,
                region: u32::try_from(*seat).map_err(|_| {
                    AmdPluginRefusal::MalformedStepPayload("a seat this device cannot name")
                })?,
            });
        }
        self.stamp_batch(2, &tokens, &batch_streams);
        let ResidentEngine::Mixed(engine) = &mut self.engine else {
            return Err(AmdPluginRefusal::NoResidentModel(
                "this model's engine leaves no step in flight",
            ));
        };
        engine
            .decode_batch_submit(&tokens, &batch_streams)
            .map_err(|error| device_refusal(&error))
    }

    /// **Completes a step left in flight before anything else uses the engine** (ADR-0064): its
    /// rows go into the model's own staging, and the ticket answers them at collect — and moves
    /// every transfer of the model on without waiting (ABI 54 group 44: completions read, what the
    /// rings take submitted). No word waits for a transfer's copies here: they name only frozen
    /// blocks, held pages and the blocks and state of seats every word naming them refuses, and a
    /// word that moves blocks lands every copy first (`order_before_block_moves`). Every word that
    /// reaches this model's engine calls this first; a no-op with nothing on the card.
    pub(crate) fn settle_in_flight(&mut self) {
        self.settle_steps_in_flight();
        self.advance_transfers();
        self.advance_spill_jobs();
    }

    /// **Commits the spills that landed before a placement report reads them** (ABI 62's `leaving`,
    /// `get_seat_capacity`): the host waits on that figure, at times with no other word of the model
    /// asked meanwhile (an import queued on an otherwise idle server), and a job's copies are fed and
    /// committed only by a word of the model, so the report word moves them on and commits what
    /// landed, as every other word's settling does ([`Self::advance_spill_jobs`]: no wait for a copy
    /// still running; a commit still waits for the compute queue and for a group 44 move touching the
    /// blocks it renames), but starts no spill or fill of its own (a read asks for no room). Nothing moves
    /// beside a step or a chained round in flight (ADR-0064, ABI 44): their collect settles it. Only a
    /// pool with a host store holds spill jobs.
    pub(crate) fn settle_spills_for_a_report(&mut self) {
        if !self.keeps_host_store() || self.in_flight.is_live() || self.chained.is_live() {
            return;
        }
        self.advance_spill_jobs_and(false);
    }

    /// **Commits every card's spills that landed** (their rows sent, their card blocks free), with
    /// no wait for one still copying, and starts the spills ahead of need where a card's free room
    /// fell below its low mark (`SeatPool::spill_ahead`); a card that refuses either is named
    /// and asked again by the next word.
    fn advance_spill_jobs(&mut self) {
        self.advance_spill_jobs_and(true);
    }

    /// [`Self::advance_spill_jobs`], starting the spills and fills ahead of need only with `ahead`.
    fn advance_spill_jobs_and(&mut self, ahead: bool) {
        let mut refused = None;
        let mut lost = None;
        for engine in self.store_cards_mut() {
            // the shared pool's settle (`SeatPool::settle`): the commits, then the spill and the
            // fill ahead of need with `ahead`
            let advanced = engine.settle_spill_jobs(ahead);
            if let Err(error) = advanced {
                // a copy queue lost without a certain retirement under a spill job fences the
                // model by name (ADR-0032), as a host ticket's does
                if engine.copy_queue_uncertain() {
                    lost = Some(error.to_string());
                }
                refused = Some(error.to_string());
            }
        }
        if let Some(why) = refused {
            eprintln!("tenta-backend-amd spill_job_commit_refused cause=\"{why}\"");
        }
        if let Some(cause) = lost
            && self.fenced.is_none()
        {
            self.fenced = Some(cause);
        }
        // **the moves the commits made are the handles' lists at once** (no rename outlives its
        // commit's settling, so a block id freed and handed out again is never renamed twice): a card
        // that moved other blocks fences the model by name inside
        let _ = self.rename_shared_blocks();
    }

    /// **Completes a step left in flight** and leaves group 30's copies running: what a group 30
    /// word does first, since its own copies are its stream's.
    pub(crate) fn settle_steps_in_flight(&mut self) {
        let engine = &mut self.engine;
        self.in_flight.settle(
            |flight, rows| complete_on(engine, flight, rows),
            device_refusal,
        );
        self.settle_chained();
    }

    /// **`poll_step` of `key` on this model**, without waiting; `None` when it is not this model's
    /// live ticket.
    pub(crate) fn poll_in_flight(
        &self,
        key: super::async_step::TicketKey,
    ) -> Option<super::async_step::StepPoll> {
        let engine = &self.engine;
        self.in_flight.poll(
            key,
            |_| match engine {
                ResidentEngine::Mixed(engine) => engine.deferred_done(),
                _ => Ok(true),
            },
            device_refusal,
        )
    }

    /// **`collect_step` of `key` on this model** (ADR-0064): the destinations admitted (a refusal
    /// leaves the ticket live), the step waited for with its rows read straight into them, and the
    /// seats moved as `step_rows` moves them on return: each written through its step's position
    /// and reporting the pass's device time — or, for a failed step, an unknown occupancy and the
    /// refusal `step_rows` would have answered. The count of rows written.
    pub(crate) fn collect_in_flight(
        &mut self,
        key: super::async_step::TicketKey,
        rows: &mut [&mut [f32]],
        presence: &mut [u8],
    ) -> AmdPluginResult<u64> {
        let seats = self.in_flight.seats_of(key);
        let engine = &mut self.engine;
        let collected = self.in_flight.collect(
            key,
            rows,
            presence,
            |flight, rows| complete_on(engine, flight, rows),
            device_refusal,
        );
        match collected {
            Ok(collected) => {
                for ((_, _, position), seat) in collected.steps.iter().zip(&collected.seats) {
                    self.mark_written(*seat, Some(position + 1));
                }
                apply_occupancy(
                    &mut self.occupancy,
                    &collected.seats,
                    Some(collected.elapsed),
                );
                Ok(collected.steps.len() as u64)
            }
            Err(refusal) => {
                if !self.in_flight.is_live()
                    && let Some(seats) = seats
                {
                    apply_occupancy(&mut self.occupancy, &seats, None);
                }
                Err(refusal)
            }
        }
    }

    /// **Forgets `key`'s step** when the plugin retired the ticket without reaching this model (a
    /// consumed fault refused the collect): its pass completed first, its answer dropped.
    pub(crate) fn abandon_in_flight(&mut self, key: super::async_step::TicketKey) {
        let engine = &mut self.engine;
        self.in_flight
            .abandon(key, |flight, rows| complete_on(engine, flight, rows));
        self.abandon_chained(key);
    }
}

// ---- chained greedy rounds (ABI 44 group 41) ---------------------------------------------------

/// **Waits for the oldest chained pass on `engine` and reads its records**, then waits for the same
/// round on every other card of a tensor pair (`stages`), one after the other: the mixed engine's
/// `complete_chained`; no other engine chains. A round that fails on any card releases every card
/// (its signals lowered, its meeting broken), and the model is fenced by its caller.
fn complete_chained_on(
    engine: &mut ResidentEngine,
    stages: &mut [ResidentEngine],
) -> io::Result<(Vec<tenta_pool_runtime::ChainedPick>, std::time::Duration)> {
    use tenta_pool_runtime::ChainedPick;
    let complete = |engine: &mut ResidentEngine| match engine {
        ResidentEngine::Mixed(engine) => engine
            .complete_chained()
            .map(|answer| (answer.records, answer.elapsed)),
        ResidentEngine::Dense(engine) if !engine.runs_gemma4() => engine
            .bielik_complete_chained()
            .map(|answer| (answer.records, answer.elapsed)),
        ResidentEngine::Dense(engine) => {
            engine.gemma4_complete_chained().map(|(records, elapsed)| {
                let picks = records
                    .into_iter()
                    .map(|record| match record {
                        crate::kernels::gemma4::Picked::Greedy(pick) => ChainedPick::Greedy(pick),
                        crate::kernels::gemma4::Picked::Sampled(pick) => ChainedPick::Sampled(pick),
                        crate::kernels::gemma4::Picked::Judged(_) => {
                            unreachable!("a chained pass judges no draft (`chained_submit`)")
                        }
                    })
                    .collect();
                (picks, elapsed)
            })
        }
        ResidentEngine::Nano(pair) => pair.complete_chained(),
        _ => Err(io::Error::other(
            "a chained round on an engine that chains none",
        )),
    };
    // **a group's pass whose side rows never landed is let go on every rank before any rank waits** (ABI 79): a rank
    // held at its turn would hold the others at their exchanges, so the first rank's wait could never end
    for card in std::iter::once(&mut *engine).chain(stages.iter_mut()) {
        if let ResidentEngine::Mixed(card) = card {
            card.let_go_unstaged()?;
        }
    }
    let answered = complete(engine);
    let mut failed = answered.as_ref().err().map(|error| error.to_string());
    // **a Gemma 4 group's ranks pick on their own cards** (ABI 44 group 41), each `ChainIds` reading its own card's
    // page: a rank whose picks are not the first rank's would feed its next pass another token, so the round fails
    let dense = matches!(engine, ResidentEngine::Dense(_));
    for (rank, stage) in stages.iter_mut().enumerate() {
        match complete(stage) {
            Err(error) => {
                failed.get_or_insert_with(|| error.to_string());
            }
            Ok((picks, _)) => {
                if dense
                    && let Ok((lead, _)) = &answered
                    && !same_picks(lead, &picks)
                {
                    failed.get_or_insert_with(|| {
                        format!("rank {} picked other tokens than rank 0", rank + 1)
                    });
                }
            }
        }
    }
    let Some(cause) = failed else {
        return answered;
    };
    if !stages.is_empty() {
        for card in std::iter::once(engine).chain(stages.iter_mut()) {
            match card {
                ResidentEngine::Mixed(card) => card.tensor_break_up(),
                ResidentEngine::Dense(card) => card.tensor_break_up(),
                _ => {}
            }
        }
    }
    Err(io::Error::other(format!("a chained round failed: {cause}")))
}

/// **Whether two ranks' chained picks name the same tokens, row by row** (a Gemma 4 group's ranks pick on their own
/// cards).
fn same_picks(
    lead: &[tenta_pool_runtime::ChainedPick],
    other: &[tenta_pool_runtime::ChainedPick],
) -> bool {
    use tenta_pool_runtime::ChainedPick;
    let token = |pick: &ChainedPick| match pick {
        ChainedPick::Greedy(pick) => pick.token,
        ChainedPick::Sampled(pick) => pick.token,
    };
    lead.len() == other.len() && lead.iter().zip(other).all(|(a, b)| token(a) == token(b))
}

/// **What a chained round the engine refused before anything reached the card answers**: `BUSY`,
/// whatever the reason (a dry pool, a state page, a seat the engine will not chain): the host runs
/// the round unchained, which answers the same steps by the unchained road's own rules.
fn chained_refusal(error: &io::Error) -> AmdPluginRefusal {
    AmdPluginRefusal::ChainedRoundBusy(format!("the engine refused the round: {error}"))
}

impl LoadedModel {
    /// **Whether this model's greedy steps can chain at all** (ABI 44 group 41): a whole model on
    /// one card on the mixed engine ([`Self::defers_steps`]) or Gemma 4's program
    /// ([`Self::chains_gemma4`]), with no tower attached. Whether a
    /// round can chain now is the engine's to answer at its enqueue (`chain_refusal`).
    pub(crate) fn chains_steps(&self) -> bool {
        (self.defers_steps()
            || self.chains_on_the_group()
            || self.chains_gemma4()
            || self.chains_dense_llama()
            || self.chains_nano())
            && self.images.is_none()
    }

    /// Whether this model is NemoChonk Nano's pair, whose one engine queues a step over both cards behind the ones under
    /// way and picks its rows on the first card.
    fn chains_nano(&self) -> bool {
        matches!(&self.engine, ResidentEngine::Nano(pair) if pair.chains())
    }

    /// **Whether this model is the dense engine's Llama-family program whole on one card** (ABI 44 group 41): its
    /// greedy pass (the layers, the head and each row's pick) is left on the card behind the one before it, as Gemma 4's
    /// is.
    fn chains_dense_llama(&self) -> bool {
        self.steps_unlocked()
            && matches!(&self.engine, ResidentEngine::Dense(engine) if !engine.runs_gemma4())
    }

    /// **Whether this model's chained steps may answer sampled picks** (ABI 70): every engine that chains a step
    /// ([`Self::chains_steps`]) draws a row on the card where the vocabulary is within the sampled pick program's reach.
    pub(crate) fn chains_sampled(&self) -> bool {
        self.chains_steps()
            && self.vocabulary <= crate::kernels::schedule::SAMPLED_PICK_MOST_ELEMENTS
    }

    /// Whether this model's engine draws a row under a soft cap on the card (ABI 71): Gemma 4's program and Nano's pair.
    fn caps_on_card(&self) -> bool {
        matches!(&self.engine, ResidentEngine::Dense(engine) if engine.runs_gemma4())
            || matches!(&self.engine, ResidentEngine::Nano(_))
    }

    /// **Whether this model is Gemma 4's program whole on one card** (ABI 44 group 41): the dense engine's Gemma 4
    /// program chains its greedy steps as the mixed engine does, its pass left on the card behind the one before it.
    fn chains_gemma4(&self) -> bool {
        self.steps_unlocked()
            && matches!(&self.engine, ResidentEngine::Dense(engine) if engine.runs_gemma4())
    }

    /// **Whether this model is a tensor group of the mixed engine, or of Gemma 4's program, in one
    /// process** (ABI 44 group 41; every group size, TF-P02-104): every card's engine chains, each
    /// its own pass behind the one it holds.
    fn chains_on_the_group(&self) -> bool {
        let gemma4 = |engine: &ResidentEngine| matches!(engine, ResidentEngine::Dense(engine) if engine.runs_gemma4());
        let mixed = |engine: &ResidentEngine| matches!(engine, ResidentEngine::Mixed(_));
        self.tensor
            && self.member.is_none()
            && self.member_link.is_none()
            && self.road.is_none()
            && !self.stages.is_empty()
            && ((mixed(&self.engine) && self.stages.iter().all(mixed))
                || (gemma4(&self.engine) && self.stages.iter().all(gemma4)))
    }

    /// **Fences a tensor pair whose chained round failed** after its cards may have moved (ABI 44
    /// group 41), as every word of a group does: every card was released when the round failed.
    fn fence_chained(&mut self, refusal: &AmdPluginRefusal) {
        if self.tensor && self.fenced.is_none() {
            let cause = format!("tensor-parallel chained round: {refusal}");
            eprintln!("tenta-backend-amd span road=tensor fenced: {cause}");
            self.fenced = Some(cause);
        }
    }

    /// **`enqueue_step_greedy` or `enqueue_step_picks` on this model** (ABI 44 group 41; ABI 70):
    /// the steps admitted against the live rounds (`PREVIOUS_PICK` behind the newest round of its
    /// seat and at the position that round leaves it at), every seat acquired, outside a verify and
    /// inside the window, then the round queued on the card behind the one in flight. `draws[i]` is
    /// step `i`'s sampling parameters where it answers its sampled pick (`None` its greedy pick):
    /// a model that chains no sampled pick ([`Self::chains_sampled`]) answers a round with one an
    /// ordinary `BUSY`, and the host runs it unchained. Every refusal before the card has no
    /// effect; a round that fails at its submission is the ticket's failure, answered at collect.
    /// The seats' written positions and occupancy move at collect.
    pub(crate) fn enqueue_chained(
        &mut self,
        key: super::async_step::TicketKey,
        word: tenta_pool_runtime::ChainedWord,
        steps: &[tenta_device::plugin::repr::ChainedStepRepr],
        draws: &[Option<tenta_device::plugin::repr::SamplingParamsRepr>],
    ) -> AmdPluginResult<()> {
        use crate::kernels::gemma4::RowDraw;
        use crate::kernels::schedule::{CHAIN_SOURCE_NONE, ChainRefused};
        if draws.len() != steps.len() {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a chained round of another count of draws than steps",
            ));
        }
        let vocabulary = u32::try_from(self.vocabulary).unwrap_or(u32::MAX);
        if draws
            .iter()
            .flatten()
            .any(|params| params.admit(vocabulary).is_err())
        {
            return Err(AmdPluginRefusal::MalformedStruct("SamplingParamsRepr"));
        }
        // **the model's answer for good** (ABI 70): an engine that draws no chained sampled pick says
        // so once the round is admitted, before any wait, and the host asks this model no more. A soft cap is the
        // model's own word, one for all its rows, so an engine that caps none on the card answers for good too
        let capped = draws
            .iter()
            .flatten()
            .any(|params| tenta_device::plugin::repr::any_soft_cap(std::slice::from_ref(params)));
        if draws.iter().any(Option::is_some)
            && (!self.chains_sampled() || capped && !self.caps_on_card())
        {
            return Err(AmdPluginRefusal::ChainedPicksAbsent);
        }
        if !self.chains_steps() {
            return Err(AmdPluginRefusal::StepInFlight(
                "this model's engine chains no greedy step",
            ));
        }
        if self.in_flight.is_live() {
            return Err(AmdPluginRefusal::StepInFlight(
                tenta_pool_runtime::tickets::STEP_IN_FLIGHT,
            ));
        }
        self.admit_vocabulary_head()?;
        let asks: Vec<super::async_step::ChainedAsk> = steps
            .iter()
            .zip(draws)
            .map(|(step, draw)| super::async_step::ChainedAsk {
                slot: step.slot,
                token: step.token,
                position: step.position,
                previous: step.token_source
                    == tenta_device::plugin::repr::CHAINED_TOKEN_PREVIOUS_PICK,
                sampled: draw.is_some(),
            })
            .collect();
        let planned = self
            .chained
            .plan(&asks, |slot| self.seat_of(slot).map(|seat| seat.index()))?;
        let mut tokens = Vec::with_capacity(planned.len());
        let mut streams = Vec::with_capacity(planned.len());
        let mut sources = Vec::with_capacity(planned.len());
        // **A word that uses a slot acquires it first if nobody did** (group 38), as `step_greedy`
        // does — but only with no round on the card: taking a seat's state page clears it, which
        // the host does not do behind a pass in flight.
        let live = self.chained.is_live();
        for step in &planned {
            if !self.seat_ids.get(step.seat).copied().unwrap_or(false) {
                if live {
                    return Err(AmdPluginRefusal::StepInFlight(
                        "a chained step on a seat nobody acquired, behind a round in flight",
                    ));
                }
                self.ensure_seat(step.slot)?;
            }
        }
        for (step, ask) in planned.iter().zip(&asks) {
            if self.pending.get(step.seat).is_some_and(Option::is_some) {
                return Err(AmdPluginRefusal::VerifyPending { slot: step.slot });
            }
            // a seat a transfer in flight holds takes no chained step (ABI 54, the backend's own rule)
            self.admit_not_moving(step.slot)?;
            let position = u32::try_from(step.position)
                .ok()
                .filter(|_| self.window == 0 || step.reach <= self.window);
            let Some(position) = position else {
                return Err(AmdPluginRefusal::StepInFlight(
                    "a chained step past the workspace's window",
                ));
            };
            let region = u32::try_from(step.seat).map_err(|_| {
                AmdPluginRefusal::MalformedStepPayload("a seat this device cannot name")
            })?;
            // **A round behind one another word completed into staging** reads its pick from the
            // staging as its given token (bit for bit the `GIVEN` step of that pick; a pick that is
            // no token feeds token zero, as `ChainIds` does, and its row is answered as no token);
            // behind a round on the card the card reads it
            let (token, source) = match step.source {
                Some(row) => match self.chained.staged_pick(row) {
                    Some(pick) if pick < self.vocabulary as u32 => (pick, CHAIN_SOURCE_NONE),
                    Some(_) => (0, CHAIN_SOURCE_NONE),
                    None => (0, row as u32),
                },
                None => (ask.token, CHAIN_SOURCE_NONE),
            };
            tokens.push(token);
            streams.push(crate::kernels::chunk::BatchStream { position, region });
            sources.push(source);
        }
        // **a side-reading model's round that reads a pick on the card takes its side rows behind it** (ABI 79): its
        // tokens are not the host's yet, so its rows are staged by `stage_side_rows_behind` once the round before is
        // collected; a tensor group's every rank waits at its own turn for them (the pair scaling series of 2026-12-12)
        let behind = matches!(&self.engine, ResidentEngine::Mixed(engine) if engine.reads_side_rows())
            && asks.iter().any(|ask| ask.previous);
        if self.chains_on_the_group() {
            self.tensor_enqueue_chained(&tokens, &streams, &sources, draws, behind)?;
            self.chained.start(key, word, planned, Ok(()));
            if behind {
                // every rank's pass waits at its turn until its rows are staged
                self.chained.await_side_rows(key);
            }
            return Ok(());
        }
        let submitted = match &mut self.engine {
            ResidentEngine::Mixed(engine) => {
                engine.decode_chained_submit(&tokens, &streams, &sources, draws, behind)
            }
            ResidentEngine::Dense(engine) if !engine.runs_gemma4() => {
                engine.bielik_chained_submit(&tokens, &streams, &sources, draws)
            }
            ResidentEngine::Dense(engine) => {
                let draws: Vec<RowDraw> = draws
                    .iter()
                    .map(|draw| draw.map_or(RowDraw::Greedy, RowDraw::Sampled))
                    .collect();
                engine.gemma4_chained_submit(&tokens, &streams, &sources, &draws)
            }
            ResidentEngine::Nano(pair) => pair.chain(&tokens, &streams, &sources, draws),
            _ => {
                return Err(AmdPluginRefusal::StepInFlight(
                    "this model's engine chains no greedy step",
                ));
            }
        };
        match submitted {
            Ok(()) => {
                self.chained.start(key, word, planned, Ok(()));
                if behind {
                    // a settle leaves it on the card until its rows are staged
                    self.chained.await_side_rows(key);
                }
            }
            Err(ChainRefused::Refused(error)) => return Err(chained_refusal(&error)),
            Err(ChainRefused::Failed(error)) => {
                self.chained
                    .start(key, word, planned, Err(device_refusal(&error)));
            }
        }
        Ok(())
    }

    /// **Completes the chained passes on the card into staging** before another word uses the
    /// engine (ABI 44 group 41); the seats do not move, that is the collect's.
    pub(crate) fn settle_chained(&mut self) {
        let (engine, stages) = (&mut self.engine, &mut self.stages);
        let mut failed = None;
        self.chained.settle(
            |()| {
                let answered = complete_chained_on(engine, stages);
                if let Err(error) = &answered {
                    failed.get_or_insert_with(|| device_refusal(error));
                }
                answered
            },
            device_refusal,
        );
        if let Some(refusal) = failed {
            self.fence_chained(&refusal);
        }
        self.drain_failed_chain();
    }

    /// **Waits for the passes a failed round left on the card** (ABI 44 group 41): once no round of
    /// the book is on the card, every pass the engine still holds belongs to a round answered as
    /// failed, and is waited for and dropped so the engine plans again.
    fn drain_failed_chain(&mut self) {
        if self.chained.on_device() != 0 {
            return;
        }
        for card in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            match card {
                ResidentEngine::Mixed(card) => {
                    while card.chained_in_flight() > 0 {
                        let _ = card.complete_chained();
                    }
                }
                ResidentEngine::Dense(card) => {
                    while card.gemma4_chained_in_flight() > 0 {
                        let _ = card.gemma4_complete_chained();
                    }
                    while card.bielik_chained_in_flight() > 0 {
                        let _ = card.bielik_complete_chained();
                    }
                }
                ResidentEngine::Nano(pair) => {
                    while pair.chained_in_flight() > 0 {
                        let _ = pair.complete_chained();
                    }
                }
                _ => {}
            }
        }
    }

    /// **`poll_step` of a chained `key`**, without waiting; `None` when it is not live here.
    pub(crate) fn poll_chained(
        &self,
        key: super::async_step::TicketKey,
    ) -> Option<super::async_step::StepPoll> {
        let cards = std::iter::once(&self.engine).chain(self.stages.iter());
        self.chained.poll(
            key,
            |at| {
                let mut done = true;
                for card in cards {
                    match card {
                        ResidentEngine::Mixed(card) => done &= card.chained_done(at)?,
                        ResidentEngine::Dense(card) => {
                            done &=
                                card.gemma4_chained_done(at)? && card.bielik_chained_done(at)?;
                        }
                        ResidentEngine::Nano(pair) => done &= pair.chained_done(at)?,
                        _ => {}
                    }
                }
                Ok(done)
            },
            device_refusal,
        )
    }

    /// **`collect_step_greedy` or `collect_step_picks` of `key`** (ABI 44 group 41; ABI 70): the
    /// oldest round and one record a step of its kind, `greedy` for its greedy steps and `sampled`
    /// for its sampled ones (a refusal of either leaves the ticket live), its pass waited for and
    /// its records answered, and its seats moved as `step_greedy` moves them on return: each
    /// written through its step's position, reporting the pass's device time. A failed round leaves
    /// its seats unknown.
    pub(crate) fn collect_chained(
        &mut self,
        key: super::async_step::TicketKey,
        word: tenta_pool_runtime::ChainedWord,
        greedy: &mut [tenta_device::plugin::repr::GreedyPickRepr],
        sampled: &mut [tenta_device::plugin::repr::SampledPickRepr],
    ) -> AmdPluginResult<u64> {
        let seats = self.chained.seats_of(key);
        self.land_no_side_rows_behind(key);
        let (engine, stages) = (&mut self.engine, &mut self.stages);
        let mut card_failed = false;
        let collected = self.chained.collect(
            key,
            word,
            greedy,
            sampled,
            |()| {
                let answered = complete_chained_on(engine, stages);
                card_failed = answered.is_err();
                answered
            },
            device_refusal,
        );
        if card_failed && let Err(refusal) = &collected {
            self.fence_chained(refusal);
        }
        self.drain_failed_chain();
        match collected {
            Ok(collected) => {
                let seats: Vec<usize> = collected.steps.iter().map(|step| step.seat).collect();
                for step in &collected.steps {
                    self.mark_written(step.seat, Some(step.reach));
                }
                apply_occupancy(&mut self.occupancy, &seats, Some(collected.elapsed));
                Ok(collected.steps.len() as u64)
            }
            Err(refusal) => {
                if !self.chained.holds(key)
                    && let Some(seats) = seats
                {
                    for seat in &seats {
                        self.mark_written(*seat, None);
                    }
                    apply_occupancy(&mut self.occupancy, &seats, None);
                }
                Err(refusal)
            }
        }
    }

    /// **Lets a chained pass that takes no side row go on before its collect** (ABI 79, the review of `9edf74d9b`): where
    /// every step of `key` read a pick that was no token (`ChainedRounds::behind_takes_no_row`), no stage crosses for it,
    /// and its collect failed it as one whose rows never landed, which broke a tensor group and fenced the model. Every
    /// rank admits the landing of no row before any lands, each lands its zeros (the first rank last, as a stage lands),
    /// and the call is marked staged, so it completes and answers no-token records. A landing a rank refuses leaves the
    /// call unstaged: its collect fails it, as a call whose rows never came.
    fn land_no_side_rows_behind(&mut self, key: super::async_step::TicketKey) {
        if !self.chained.behind_takes_no_row(key) {
            return;
        }
        let ranks = if self.tensor { self.stages.len() } else { 0 };
        let mut admitted = Vec::with_capacity(ranks + 1);
        for engine in std::iter::once(&self.engine).chain(self.stages.iter().take(ranks)) {
            let ResidentEngine::Mixed(engine) = engine else {
                return;
            };
            match engine.admit_no_side_rows_behind() {
                Ok(rows) => admitted.push(rows),
                Err(_) => return,
            }
        }
        let mut admitted = admitted.into_iter();
        let first = admitted.next();
        for (stage, rows) in self.stages.iter_mut().zip(admitted) {
            if let ResidentEngine::Mixed(engine) = stage
                && engine.land_side_rows_behind(rows).is_err()
            {
                return;
            }
        }
        if let (ResidentEngine::Mixed(engine), Some(rows)) = (&mut self.engine, first)
            && engine.land_side_rows_behind(rows).is_err()
        {
            return;
        }
        self.chained.mark_staged_behind(key.1);
    }

    /// **Forgets a chained `key`** (ABI 44 group 41): every pass on the card waited for first, its
    /// answer dropped, its seats left unknown.
    pub(crate) fn abandon_chained(&mut self, key: super::async_step::TicketKey) {
        let (engine, stages) = (&mut self.engine, &mut self.stages);
        let seats = self
            .chained
            .abandon(key, |()| complete_chained_on(engine, stages));
        self.drain_failed_chain();
        for seat in seats {
            self.mark_written(seat, None);
        }
    }
}

impl LoadedModel {
    /// **This model's effective compute-precision plan** (ABI 22 `get_precision_plan`): what each
    /// of its engines — its stages, or a pair's cards — reports it computes, with the plan the
    /// host requested on its load.
    pub(crate) fn effective_precision_plan(
        &self,
    ) -> Vec<tenta_device::plugin::repr::PrecisionRoleRepr> {
        let engines = std::iter::once(&self.engine).chain(self.stages.iter());
        let outcomes: Vec<_> = engines
            .clone()
            .map(ResidentEngine::precision_outcomes)
            .collect();
        // stage zero's cache: the seal held every stage and rank to it (`one_cache`)
        let cache = self.engine.cache_streams();
        let mut report = super::precision::ModelReport::of(
            self.precision,
            &outcomes,
            cache,
            self.precision.pass,
        );
        report.tensor_group = self.tensor;
        // Gemma 4's engine runs its own attention exact under either prompt part, but where its full layers walk the
        // FP8 cache on the eight-bit products (the 31B on one card, ADR-0016 amendment of 2026-12-10)
        report.attention_exact = matches!(
            &self.engine,
            ResidentEngine::Dense(engine)
                if engine.gemma4_prompt_outcome().is_some() && !engine.gemma4_eight_bit_attention(cache.fp8_keys)
        );
        report.bf16_exchange = self.tensor && self.engine.tensor_exchange_bf16();
        // Muse Glimmer's eight-bit activations as its engine admitted them (a group's ranks admit alike: one image)
        report.token_int8 = match &self.engine {
            ResidentEngine::Dense(engine) => engine
                .gemma4_program()
                .map_or(crate::kernels::precision::TokenInt8::NONE, |program| {
                    program.muse_int8_roads()
                }),
            _ => crate::kernels::precision::TokenInt8::NONE,
        };
        if let ResidentEngine::Nano(pair) = &self.engine {
            report.coded_prompt = Some(pair.codes_prompt());
            report.single_prompt = pair.single_prompt();
            report.coded_decode = Some(pair.codes_steps());
        }
        report.drafter_split = matches!(
            self.stages.last(),
            Some(ResidentEngine::Mixed(engine)) if engine.drafts_split_only()
        );
        // either engine's pool under the one byte budget (the dense engine's is its account of the
        // card's budget, cut whole)
        report.one_budget = match &self.engine {
            ResidentEngine::Mixed(engine) => engine.record_budget().is_some(),
            ResidentEngine::Dense(engine) => engine.one_budget_bytes().is_some(),
            ResidentEngine::Nano(pair) => pair.one_budget(),
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_) => false,
        };
        // the store holds what the plan granted: one spelling, the bytes asked (ABI 50); a grant the
        // pool cut no store from (less than an extent of every arena, a model whose seats rewind on
        // a pool whose spills are not jobs, `rewinding_store_bytes`) is not echoed
        report.kv_host_store = if report.one_budget && self.keeps_host_store() {
            super::precision::kv_host_store_of(&self.plan)
        } else {
            0
        };
        // the move pool the plan named (ADR-0050 role 20), echoed as asked
        report.move_pool = super::precision::move_pool_of(&self.plan).unwrap_or(0);
        // the disk tier below the store, echoed as asked where the pool opened one (ABI 66 role
        // 21): a tier the cut opened none of (no store, a group's rank, bytes of no slot) is not
        let holds_disk_tier = match &self.engine {
            ResidentEngine::Mixed(engine) => engine.holds_disk_tier(),
            ResidentEngine::Dense(engine) => engine.holds_disk_tier(),
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => false,
        };
        report.kv_disk_store = if holds_disk_tier {
            super::precision::kv_disk_store_of(&self.plan)
        } else {
            None
        };
        // the cap on the model's account of its card's budget (ABI 52), echoed where it holds one
        report.account_cap = match &self.engine {
            ResidentEngine::Mixed(engine) if report.one_budget => engine.account_cap().unwrap_or(0),
            ResidentEngine::Dense(engine) if report.one_budget => engine.account_cap().unwrap_or(0),
            ResidentEngine::Nano(_) if report.one_budget => {
                super::precision::account_cap_of(&self.plan).unwrap_or(0)
            }
            _ => 0,
        };
        // the verify lanes of a routed stream whole on one card or over an in-process tensor group (role 12): the
        // fewest verify shadows any of its cards holds (every rank takes a shadow for each verifying seat); none on a
        // span by layers or a member
        let lanes = if (!self.spanned() || self.tensor)
            && self.member.is_none()
            && self.member_link.is_none()
        {
            std::iter::once(&self.engine)
                .chain(self.stages.iter())
                .map(|card| match card {
                    ResidentEngine::Mixed(engine) => engine.stream_verify_lanes() as u64,
                    _ => 0,
                })
                .min()
                .unwrap_or(0)
        } else {
            0
        };
        // A missing row would let the host ask a pair without room for a verify for the device-wide operation.
        report.verify_lanes = match &self.engine {
            ResidentEngine::Nano(pair) => Some(pair.verify_lanes() as u64),
            _ => (lanes > 0).then_some(lanes),
        };
        super::precision::effective_plan(&report, &self.plan)
    }
}

impl LoadedModel {
    /// Refuses vocabulary-output operations before seats, occupancy or caller storage can move.
    pub(crate) fn admit_vocabulary_head(&self) -> AmdPluginResult<()> {
        let present = match &self.engine {
            // **A vision tower answers image rows, never a logits row** (ADR-0065 S3).
            ResidentEngine::Vision(_) => {
                return Err(vision_refused(
                    "vocabulary head: it answers image rows through group 32",
                ));
            }
            // **A post-norm encoder answers hidden rows**; its classifier is the host's.
            ResidentEngine::PostNorm(_) => {
                return Err(post_norm_refused(
                    "vocabulary head: its classifier is the host's, over the first hidden row",
                ));
            }
            ResidentEngine::Whisper(_) | ResidentEngine::Nano(_) => true,
            // **VoxCPM2 answers patches through group 51, never a logits row** (ADR-0071): a text word on its seat
            // is `INVALID` before any effect.
            ResidentEngine::Dense(engine) if engine.vox_info().is_some() => {
                return Err(AmdPluginRefusal::SpeechRefused(
                    "a speech model has no vocabulary head: VoxCPM2 speaks through group 51 alone"
                        .to_owned(),
                ));
            }
            ResidentEngine::Dense(_) => true,
            ResidentEngine::Mixed(engine) => engine.has_vocabulary_head(),
        };
        if !present {
            return Err(AmdPluginRefusal::NoResidentModel(
                "this embedding schedule has no vocabulary head",
            ));
        }
        Ok(())
    }

    /// Runs one step on `seat` and writes the logits row of the chunk's **last** position into
    /// `into`, which is exactly one vocabulary wide.
    ///
    /// A chunk of one token is a decode; anything longer is a prefill chunk. The same rule the
    /// serving adapter's own contract states, read off the header rather than guessed.
    ///
    /// **A decode reads its row straight into `into`** — the output allocation the executable was
    /// bound over, which is host memory — so the step makes one copy and allocates nothing. A
    /// prefill chunk still answers its row as a vector and it is copied once: it runs once a chunk
    /// of a prompt, not once a token.
    /// **Stamps the group word about to run** with its own arguments (ADR-0049 slice S24-13b review
    /// H1), for a tensor group: every pass its cards meet with carries the stamp, so members that
    /// would combine two different words of one width are refused at the meeting by name. Set at
    /// the word's entry, before the road it takes (one card of a member, or several), so every
    /// member stamps one word alike.
    fn stamp_word(&self, parts: impl IntoIterator<Item = u64>) {
        if let Some(meeting) = self.tensor_meeting.as_ref() {
            meeting.stamp_word(crate::kernels::group::word_stamp(parts));
        }
    }

    /// [`Self::stamp_word`] for a batched step: its tokens and streams.
    fn stamp_batch(
        &self,
        kind: u64,
        tokens: &[u32],
        streams: &[crate::kernels::chunk::BatchStream],
    ) {
        self.stamp_word(
            std::iter::once(kind)
                .chain(tokens.iter().map(|token| u64::from(*token)))
                .chain(
                    streams
                        .iter()
                        .flat_map(|stream| [u64::from(stream.region), u64::from(stream.position)]),
                ),
        );
    }

    pub fn step_into(
        &mut self,
        seat: usize,
        request: &StepRequest,
        into: &mut [f32],
    ) -> io::Result<()> {
        self.step_chunk(seat, request, Some(into))
    }

    /// **[`Self::step_into`] where `into` may be absent**: a prompt chunk that decides no token
    /// (`SeatPrefillChunk::decides` false) asks its engine for no head, on every road, so no pass
    /// runs the rows past the last key/value write or the vocabulary product for a row nothing
    /// reads. Its writes are the deciding chunk's, bit for bit. A decode token, and a Whisper
    /// window, answer their row whatever is asked (their words have no road without one): a
    /// scratch row nothing reads.
    fn step_chunk(
        &mut self,
        seat: usize,
        request: &StepRequest,
        into: Option<&mut [f32]>,
    ) -> io::Result<()> {
        let answers_a_row =
            request.decode_token().is_some() || matches!(self.engine, ResidentEngine::Whisper(_));
        match into {
            None if answers_a_row => {
                let mut scratch = vec![0.0_f32; self.vocabulary];
                self.step_answering(seat, request, Some(&mut scratch))
            }
            into => self.step_answering(seat, request, into),
        }
    }

    fn step_answering(
        &mut self,
        seat: usize,
        request: &StepRequest,
        mut into: Option<&mut [f32]>,
    ) -> io::Result<()> {
        self.admit_vocabulary_head().map_err(io::Error::other)?;
        if self.pending.get(seat).is_some_and(Option::is_some) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("seat {seat} has a verify waiting for its commit"),
            ));
        }
        // Unknown until this step answers: a step that refuses must not leave the seat reporting
        // the one before it.
        apply_occupancy(&mut self.occupancy, &[seat], None);
        self.stamp_word(
            [
                1,
                seat as u64,
                request.first_position,
                u64::from(request.prompt),
            ]
            .into_iter()
            .chain(request.tokens.iter().map(|token| u64::from(*token))),
        );
        if self.spanned() {
            let elapsed = self
                .spanned_step(seat, request, into)
                .map_err(io::Error::other)?;
            self.mark_written(
                seat,
                Some(request.first_position + request.tokens.len() as u64),
            );
            apply_occupancy(&mut self.occupancy, &[seat], Some(elapsed));
            return Ok(());
        }
        let first = usize::try_from(request.first_position)
            .map_err(|_| io::Error::other("a position exceeds what this host can name"))?;
        let index = seat;
        let seat = crate::kernels::chunk::Seat::admitted(seat);
        let (row, elapsed) = match &mut self.engine {
            ResidentEngine::Vision(_) => return Err(vision_road("step word")),
            ResidentEngine::PostNorm(_) => return Err(post_norm_road("step word")),
            ResidentEngine::Nano(pair) => {
                let lone = request.decode_token().is_some();
                let ran = pair.run(
                    (index, request.first_position),
                    &request.tokens,
                    into.as_deref_mut(),
                    lone,
                );
                let ran = super::nano::fencing(&mut self.fenced, ran);
                (None, ran.map_err(io::Error::other)?)
            }
            ResidentEngine::Whisper(engine) => {
                // **A step starts at most where the seat stands** (ADR-0060; the NVIDIA twin's
                // rule): past it the rows between were never written for this window, and the
                // attention would read another window's keys and values.
                admit_speech_step(first as u64, self.written.get(index).copied().flatten())
                    .map_err(|refusal| {
                        crate::kernels::whisper::AmdWhisperRefusal::Unsupported(refusal.to_string())
                            .into_io()
                    })?;
                let began = std::time::Instant::now();
                engine
                    .step(&[crate::kernels::whisper::WhisperSegment {
                        slot: index,
                        first,
                        tokens: request.tokens.clone(),
                    }])
                    .map_err(crate::kernels::whisper::AmdWhisperRefusal::into_io)?;
                engine.logits_into(0, answered(&mut into)?)?;
                (None, began.elapsed())
            }
            ResidentEngine::Dense(engine) => {
                engine.set_sequence(seat)?;
                if let Some(token) = request.decode_token() {
                    let at = u32::try_from(first).map_err(|_| {
                        io::Error::other("a position exceeds what the device can name")
                    })?;
                    let row = answered(&mut into)?;
                    (None, engine.decode_step_logits_into(token, at, row)?)
                } else {
                    let (row, elapsed) =
                        engine.prefill_span(&request.tokens, first, into.is_some())?;
                    (into.is_some().then_some(row), elapsed)
                }
            }
            ResidentEngine::Mixed(engine) => {
                engine.select_seat(seat)?;
                if let Some(token) = request.decode_token() {
                    let row = answered(&mut into)?;
                    (None, engine.decode_logits_into(token, first, row)?)
                } else {
                    let (row, elapsed) =
                        engine.prefill_span(&request.tokens, first, into.is_some())?;
                    (into.is_some().then_some(row), elapsed)
                }
            }
        };
        if let (Some(row), Some(into)) = (row, into) {
            let row = row.ok_or_else(|| {
                io::Error::other("a step that decides a token answers a logits row")
            })?;
            if row.len() != into.len() {
                return Err(io::Error::other(
                    "the engine answered a row that is not this model's vocabulary",
                ));
            }
            into.copy_from_slice(&row);
        }
        self.mark_written(
            index,
            Some(request.first_position + request.tokens.len() as u64),
        );
        apply_occupancy(&mut self.occupancy, &[index], Some(elapsed));
        Ok(())
    }

    /// **[`Self::step_into`] answering the greedy pick of the row** (ADR-0063): one token on one
    /// seat of a mixed engine that answers picks on the card, with the same admission, stamp and
    /// seat effects; only the record crosses.
    fn step_pick(
        &mut self,
        seat: usize,
        token: u32,
        position: u64,
        pick: &mut RowAnswer<'_>,
    ) -> io::Result<()> {
        self.admit_vocabulary_head().map_err(io::Error::other)?;
        if self.pending.get(seat).is_some_and(Option::is_some) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("seat {seat} has a verify waiting for its commit"),
            ));
        }
        if self.spanned() && !self.decode_picks_on_card(1) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "a spanned model answers rows only",
            ));
        }
        apply_occupancy(&mut self.occupancy, &[seat], None);
        self.stamp_word([1, seat as u64, position, u64::from(token)]);
        if self.spanned() {
            let elapsed = self
                .tensor_step_pick(seat, token, position, pick)
                .map_err(io::Error::other)?;
            self.mark_written(seat, Some(position + 1));
            apply_occupancy(&mut self.occupancy, &[seat], Some(elapsed));
            return Ok(());
        }
        let first = usize::try_from(position)
            .map_err(|_| io::Error::other("a position exceeds what this host can name"))?;
        let elapsed = match &mut self.engine {
            ResidentEngine::Mixed(engine) => {
                engine.select_seat(crate::kernels::chunk::Seat::admitted(seat))?;
                engine.decode_answer(token, first, pick)?
            }
            ResidentEngine::Dense(engine) if engine.runs_gemma4() => {
                let stream = crate::kernels::chunk::BatchStream {
                    position: u32::try_from(position)
                        .map_err(|_| io::Error::other("a position past what a stream names"))?,
                    region: u32::try_from(seat)
                        .map_err(|_| io::Error::other("a seat this device cannot name"))?,
                };
                let began = std::time::Instant::now();
                gemma4_answers(
                    engine,
                    &[token],
                    &[stream],
                    std::slice::from_mut(pick),
                    false,
                )?;
                began.elapsed()
            }
            ResidentEngine::Nano(pair) => {
                let step = super::nano::NanoStep {
                    seat,
                    position,
                    token,
                };
                let ran = pair.step(&[step], std::slice::from_mut(pick));
                super::nano::fencing(&mut self.fenced, ran).map_err(io::Error::other)?
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "only the mixed engine, Gemma 4's program and NemoChonk Nano's answer a pick on the card",
                ));
            }
        };
        self.mark_written(seat, Some(position + 1));
        apply_occupancy(&mut self.occupancy, &[seat], Some(elapsed));
        Ok(())
    }

    /// **Whether this model answers a prompt's greedy picks on the card** (ADR-0063): a mixed
    /// engine on one card, not spanned, whose engine answers its own rows. Every other model
    /// answers a prompt's pick by scanning its row on the host ([`with_rows_for_picks`]); decode
    /// steps and verify passes ask [`Self::decode_picks_on_card`].
    #[must_use]
    pub fn picks_on_card(&self, streams: usize) -> bool {
        !self.spanned()
            && !self.tensor
            && matches!(&self.engine, ResidentEngine::Mixed(engine) if engine.answers_picks_in(streams))
    }

    /// **Whether this model answers a decode step's and a verify pass's greedy picks on the card**
    /// (ADR-0063): the models of [`Self::picks_on_card`] and the in-process tensor group of a mixed
    /// engine, whose first card scans each picked row on the card ([`Self::tensor_step_pick`],
    /// `tensor_batch_answers` and `tensor_verify`: the split head's whole row, the one the row road
    /// copies out), and NemoChonk Nano's pair. Prompt passes of a group and of that pair still answer rows only.
    #[must_use]
    pub fn decode_picks_on_card(&self, streams: usize) -> bool {
        let whole = if self.spanned() {
            self.tensor && self.member.is_none() && self.member_link.is_none()
        } else {
            true
        };
        // **Gemma 4's program picks on its one card** (ADR-0063, ABI 45 group 42): a wave's rows read are at most a
        // selection page's records, so any count of streams; and on an in-process group's first rank, which holds the
        // whole head and the whole rows every rank holds (`tensor_batch_answers`, `tensor_verify`)
        let gemma4 =
            whole && matches!(&self.engine, ResidentEngine::Dense(engine) if engine.runs_gemma4());
        gemma4
            || matches!(self.engine, ResidentEngine::Nano(_))
            || whole
                && matches!(&self.engine, ResidentEngine::Mixed(engine) if engine.answers_picks_in(streams))
    }

    /// **Whether a sampled word's picks are drawn on the card** (ABI 45/46 group 42, ABI 71): where
    /// [`Self::decode_picks_on_card`] answers so, and a record under a soft-cap only on Gemma 4's program, which caps
    /// the row on the card (`Gemma4Kernel::SoftCap`); every other engine draws a capped row from the row on the host,
    /// by the one definition.
    #[must_use]
    pub fn sampled_picks_on_card(
        &self,
        streams: usize,
        params: &[tenta_device::plugin::repr::SamplingParamsRepr],
    ) -> bool {
        // (a Gemma 4 group's first rank caps its rows as one card does)
        let caps_on_card = (!self.spanned() || self.tensor)
            && matches!(&self.engine, ResidentEngine::Dense(engine) if engine.runs_gemma4());
        self.decode_picks_on_card(streams)
            && (caps_on_card || !tenta_device::plugin::repr::any_soft_cap(params))
    }

    /// **The blocks this model's one staged seat reaches below its host store** (decision 8 of
    /// ADR-0069's amendment of 2026-11-23): the pool's stage window on a model whole on one card
    /// (either engine's), zero for every other model (a spanned one, a member of a tensor group).
    fn stage_reach_blocks(&self) -> u64 {
        if self.spanned() || self.member_pool_least.is_some() {
            return 0;
        }
        match &self.engine {
            ResidentEngine::Mixed(engine) => engine.stage_reach_blocks() as u64,
            ResidentEngine::Dense(engine) => engine.stage_reach_blocks() as u64,
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => 0,
        }
    }

    /// The bounded capacity this model's workspace reports.
    ///
    /// **Its served window is the longest input this workspace answers** (TF-P02-079 review
    /// MEDIUM-1): the seat's window, held for a bidirectional encoder to what one pass reads
    /// ([`Self::encode_window`]). A host reads it to advertise the model's window and to refuse an
    /// input past it by name before the encode word is called, rather than learning of it from the
    /// word's bare `INVALID`.
    pub fn capacity(&self) -> WorkspaceCapacityRepr {
        // (with the deep slots its one staged seat reaches, decision 8: what `seat_capacity`
        // answers a seat, so the served window is cut by the same reach)
        let reach = usize::try_from(self.stage_reach_blocks()).unwrap_or(usize::MAX);
        let pool_blocks = match &self.engine {
            ResidentEngine::Nano(pair) => pair.kv_pool().blocks(),
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_) => 0,
            ResidentEngine::Dense(engine) => engine.kv_pool().blocks() + reach,
            ResidentEngine::Mixed(engine) => engine.kv_pool().blocks() + reach,
        };
        WorkspaceCapacityRepr {
            struct_size: std::mem::size_of::<WorkspaceCapacityRepr>(),
            served_window: self.encode_window(),
            seats: u32::try_from(self.seats).unwrap_or(u32::MAX),
            seats_reserved: 0,
            // Stage 1 reserves nothing beyond the window it was cut for. ADR-0034's Stage 2 group
            // is where a placement and fit report with its own provenance is added; this row
            // answers what this workspace has, and never authorizes it.
            admission_padding: 0,
            pool_blocks: u64::try_from(pool_blocks).unwrap_or(u64::MAX),
        }
    }
}

// ---- the speech window (ABI 31 group 32, ADR-0060, TF-P02-129) ---------------------------------

impl LoadedModel {
    /// **The Whisper engine**, or the refusal of a speech word on a model that has none.
    fn speech_engine(&mut self) -> AmdPluginResult<&mut crate::kernels::whisper::AmdWhisperEngine> {
        match &mut self.engine {
            ResidentEngine::Whisper(engine) => Ok(engine),
            _ => Err(AmdPluginRefusal::SpeechRefused(
                "this model declares no cross-attention: it has no feature encoder".to_owned(),
            )),
        }
    }

    /// **`encode_features`**: one window through the model's encoder into `slot`'s region, and the
    /// positions (rows) this call wrote. A Whisper model takes a mel window into an empty cross
    /// region (`BUSY` while it holds one); a vision tower takes an image window
    /// ([`tenta_device::plugin::repr::FEATURE_WINDOW_FLAG_IMAGE_PATCHES`]) and appends its rows to
    /// the seat's region while none is consumed (ADR-0065 §3). A window of the other kind, or of
    /// another shape, is `INVALID` before any work; a seat that holds positions `BUSY`.
    pub(crate) fn encode_features(
        &mut self,
        slot: u32,
        window: &crate::kernels::vision_model::ImageWindow,
        values: &[f32],
    ) -> AmdPluginResult<u64> {
        let seat = self.seat_of(slot)?.index();
        self.admit_not_pending(slot)?;
        if self
            .written
            .get(seat)
            .copied()
            .flatten()
            .is_some_and(|held| held > 0)
        {
            return Err(AmdPluginRefusal::SpeechSeatHeld(
                "a seat that holds positions: the host truncates it before a window".to_owned(),
            ));
        }
        let began = std::time::Instant::now();
        let written = match &mut self.engine {
            ResidentEngine::Vision(model) => model
                .encode(seat, window, values)
                .map_err(vision_word_refusal),
            // **The speech encoder takes mel windows only** (ABI 37): an image window is refused by
            // name, before any work.
            ResidentEngine::Whisper(_) if window.flags != 0 => {
                Err(AmdPluginRefusal::SpeechRefused(
                    "a Whisper model takes mel windows only: an image window is refused".to_owned(),
                ))
            }
            _ => self
                .speech_engine()?
                .encode_features(seat, window.bins as usize, window.frames as usize, values)
                .map_err(|refusal| device_refusal(&refusal.into_io())),
        };
        // A refusal before any work leaves the seat's occupancy as it was; a window that ran, or
        // failed on the card, answers its own.
        match &written {
            Ok(_) => apply_occupancy(&mut self.occupancy, &[seat], Some(began.elapsed())),
            Err(AmdPluginRefusal::Device(_)) => apply_occupancy(&mut self.occupancy, &[seat], None),
            Err(_) => {}
        }
        Ok(written? as u64)
    }

    /// **`get_cross_region`**: what a seat of this model holds for the encoder's product, or that
    /// it needs none.
    #[must_use]
    pub fn cross_region(&self) -> tenta_device::plugin::repr::CrossRegionRepr {
        let mut region = tenta_device::plugin::repr::CrossRegionRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::CrossRegionRepr>(),
            needs_cross: 0,
            bins: 0,
            frames: 0,
            cross_positions: 0,
            bytes: 0,
            flags: 0,
            row_width: 0,
        };
        match &self.engine {
            ResidentEngine::Whisper(engine) => {
                let shape = engine.shape();
                region.needs_cross = 1;
                region.bins = shape.mel_bins as u32;
                region.frames = shape.frames() as u32;
                region.cross_positions = shape.audio_context as u32;
                region.bytes = shape.cross_region_bytes();
            }
            ResidentEngine::Vision(model) => region = model.cross_region(),
            ResidentEngine::PostNorm(_) | ResidentEngine::Nano(_) => {}
            ResidentEngine::Dense(_) | ResidentEngine::Mixed(_) => {}
        }
        region
    }

    /// **`drop_cross`**: `slot`'s region released. A model with no region has none to drop, which
    /// is not a refusal.
    pub fn drop_cross(&mut self, slot: u32) -> AmdPluginResult<()> {
        let seat = self.seat_of(slot)?.index();
        match &mut self.engine {
            ResidentEngine::Whisper(engine) => engine
                .drop_cross(seat)
                .map_err(|refusal| device_refusal(&refusal.into_io())),
            ResidentEngine::Vision(model) => model.drop_region(seat).map_err(vision_word_refusal),
            ResidentEngine::PostNorm(_) | ResidentEngine::Nano(_) => Ok(()),
            ResidentEngine::Dense(_) | ResidentEngine::Mixed(_) => Ok(()),
        }
    }

    /// **Whether any seat of this model holds positions** (ABI 38 `attach-busy`): a seat this layer
    /// does not follow counts as holding.
    pub(crate) fn holds_positions(&self) -> bool {
        (0..self.seats).any(|seat| {
            self.written.get(seat).copied().flatten() != Some(0)
                || self.folded_positions(crate::kernels::chunk::Seat::admitted(seat)) > 0
        })
    }

    /// **Runs a prompt word with an admitted call's image rows in place** (ABI 38 `attach_tower`,
    /// ADR-0065 §4): the runs whose first pad is in the call are appended to their seats' runs and
    /// the rows staged on the engine before `word` builds a pass; the staging is cleared after it.
    /// On success each seat's consumed count becomes the plan's; on a failure a seat whose fold did
    /// not move gets its runs back as they were, so a refused call has no effect. A call that
    /// substitutes nothing runs `word` as it is.
    ///
    /// # Errors
    /// The refusal of a run or of the staging (before `word`), or `word`'s own.
    pub(crate) fn with_image_feed<T>(
        &mut self,
        feed: Option<&super::image_rows::ImageFeed>,
        word: impl FnOnce(&mut Self) -> AmdPluginResult<T>,
    ) -> AmdPluginResult<T> {
        let Some(feed) = feed else {
            return word(self);
        };
        let substitutes = feed.substitutes();
        let mut saved: Vec<super::seat_cards::SavedRope> = Vec::new();
        if substitutes {
            let staged = self.stage_image_feed(feed, &mut saved);
            if let Err(refusal) = staged {
                self.unstage_image_feed(&saved, true);
                return Err(refusal);
            }
        }
        let result = word(self);
        if substitutes {
            self.unstage_image_feed(&saved, result.is_err());
        }
        if result.is_ok() {
            self.consume_image_rows(&feed.seats);
        }
        result
    }

    /// Records the image rows that each of `written`, calls that ran, took from its tower seat.
    pub(crate) fn consume_image_rows<'a>(
        &mut self,
        written: impl IntoIterator<Item = &'a super::image_rows::SeatFeed>,
    ) {
        let Some(images) = self.images.as_mut() else {
            return;
        };
        for seat in written {
            if let Some(rows) = images.seats.get_mut(seat.slot as usize) {
                *rows = seat.plan.after;
            }
        }
    }

    /// The runs of `feed` appended and its rows staged on every card — one card's, or every rank of
    /// an in-process tensor group, each of which embeds the whole pass into its own replicated
    /// residual and so copies the same rows over its own lookup; every seat whose runs moved is
    /// recorded in `saved` with its runs and fold before, for [`Self::unstage_image_feed`].
    /// Refused by name on a member of a group across processes and on a pipeline-spanned model,
    /// which `attach_tower` already refuses.
    fn stage_image_feed(
        &mut self,
        feed: &super::image_rows::ImageFeed,
        saved: &mut Vec<super::seat_cards::SavedRope>,
    ) -> AmdPluginResult<()> {
        let hidden = self.shape.hidden;
        if let ResidentEngine::Nano(pair) = &mut self.engine {
            return pair.place_rows(feed, hidden);
        }
        if self.member.is_some() || self.member_link.is_some() {
            return Err(AmdPluginRefusal::SpeechRefused(
                "tower-on-a-group: image rows on a member of a tensor group across processes are \
                 not written"
                    .to_owned(),
            ));
        }
        if self.spanned() && !self.tensor {
            return Err(AmdPluginRefusal::SpeechRefused(
                "tower-on-a-group: image rows on a model spanned by layer range are not written"
                    .to_owned(),
            ));
        }
        for seat in &feed.seats {
            if seat.plan.runs.is_empty() {
                continue;
            }
            let index = self.seat_of(seat.slot)?;
            let ResidentEngine::Mixed(engine) = &self.engine else {
                return Err(AmdPluginRefusal::SpeechRefused(
                    "text-without-images: image rows are substituted by the mixed engine"
                        .to_owned(),
                ));
            };
            // the cards of one model hold one rope a seat (`set_image_runs_across`): the first
            // card's is every card's
            saved.push((
                index,
                engine.seat_rope(index),
                engine.folded_positions(index),
            ));
            self.set_image_runs(seat.slot, &seat.plan.runs)?;
        }
        let mut stretches: Vec<super::seat_cards::ImageStretch<'_>> = Vec::new();
        for seat in &feed.seats {
            let index = self.seat_of(seat.slot)?;
            let mut at = 0_usize;
            for segment in &seat.plan.segments {
                let rows = seat.rows.get(at..at + segment.count * hidden).ok_or(
                    AmdPluginRefusal::MalformedStepPayload(
                        "an image feed holds fewer rows than its plan",
                    ),
                )?;
                stretches.push((index, seat.first + segment.offset, rows));
                at += segment.count * hidden;
            }
        }
        let Some(mut cards) = image_row_cards(&mut self.engine, &mut self.stages) else {
            return Err(AmdPluginRefusal::SpeechRefused(
                "text-without-images: image rows are substituted by the mixed engine on every card"
                    .to_owned(),
            ));
        };
        super::seat_cards::stage_image_rows_across(&mut cards, &stretches)
            .map_err(|error| device_refusal(&error))
    }

    /// The staging cleared on every card; after a failure (`failed`) every card whose fold of a
    /// seat in `saved` did not move gets that seat's runs back.
    fn unstage_image_feed(&mut self, saved: &[super::seat_cards::SavedRope], failed: bool) {
        if let ResidentEngine::Nano(pair) = &mut self.engine {
            pair.clear_rows();
        }
        if let Some(mut cards) = image_row_cards(&mut self.engine, &mut self.stages) {
            super::seat_cards::unstage_image_rows_across(&mut cards, saved, failed);
        }
    }

    /// **The vision tower of this model**: what an attached text model's prefill reads rows from
    /// (ABI 38), and the checks that read a seat's rows.
    pub(crate) fn vision_model(&self) -> Option<&crate::kernels::vision_model::AmdVisionModel> {
        match &self.engine {
            ResidentEngine::Vision(model) => Some(model),
            _ => None,
        }
    }

    /// The vision tower of this model, to record what an attached text seat consumed.
    pub(crate) fn vision_model_mut(
        &mut self,
    ) -> Option<&mut crate::kernels::vision_model::AmdVisionModel> {
        match &mut self.engine {
            ResidentEngine::Vision(model) => Some(model),
            _ => None,
        }
    }
}

// ---- the live seat, pool and prefix state (ADR-0034 Stage 2, group 15) -------------------------

impl LoadedModel {
    /// The engine's seat for a slot the ABI named, or the refusal that says the slot is not one.
    pub(super) fn seat_of(&self, slot: u32) -> AmdPluginResult<crate::kernels::chunk::Seat> {
        let index = slot as usize;
        if index >= self.seats {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a slot outside this workspace's seats",
            ));
        }
        Ok(crate::kernels::chunk::Seat::admitted(index))
    }

    /// Refuses a word naming a seat whose verify waits for its commit (ABI 20 group 22).
    /// Records what `seat` holds now, or that this layer no longer knows.
    pub(super) fn mark_written(&mut self, seat: usize, held: Option<u64>) {
        if let Some(entry) = self.written.get_mut(seat) {
            *entry = held;
        }
    }

    /// **A seat an image was imported into stands at `positions`** as after its own steps. Gemma 4's drafter keeps the
    /// context an image's drafter part gave it (ADR-0054 amendment of 2026-12-11); any other holds none for it, and the
    /// seat drafts nothing until it starts from zero.
    pub(crate) fn note_imported(&mut self, seat: usize, positions: u64) {
        self.mark_written(seat, Some(positions));
        let mut drafters = self.gemma4_drafters_mut();
        let adopted = usize::try_from(positions).is_ok_and(|positions| {
            drafters
                .iter()
                .all(|drafter| drafter.holds_context_at(seat, positions))
        });
        if !adopted {
            for drafter in &mut drafters {
                drafter.release(seat);
            }
        }
        // the mixed engine's shared DFlash 2 drafter keeps the context an image's drafter part gave it, and holds none
        // otherwise
        // (on every rank of a pair that split it: a context every share holds, or none)
        let held = usize::try_from(positions).is_ok_and(|positions| {
            self.mixed_cards()
                .all(|engine| engine.shared_drafter_holds(seat, positions))
        });
        if !held {
            for engine in self.mixed_cards_mut() {
                engine.shared_drafter_release(seat);
            }
        }
    }

    /// **Gemma 4's DFlash drafter**, where one is attached to this model's program (ADR-0016 amendment of 2026-12-07):
    /// on its one card, or on a tensor group's last rank.
    /// **Every card's share of Gemma 4's drafter**: the drafter's card's alone where it drafts whole (one card, or a
    /// group's last rank), every rank's where the group split it by key heads (`split_gemma4_drafter`), so a seat word
    /// reaches each share alike.
    fn gemma4_drafters_mut(&mut self) -> Vec<&mut crate::kernels::gemma4::dflash::Gemma4Drafter> {
        std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .filter_map(|engine| match engine {
                ResidentEngine::Dense(engine) => engine
                    .gemma4_program_mut()
                    .and_then(crate::kernels::gemma4::Gemma4Engine::dflash_mut),
                _ => None,
            })
            .collect()
    }

    pub fn admit_not_pending(&self, slot: u32) -> AmdPluginResult<()> {
        // **A seat a transfer in flight holds takes no word that touches it** (ABI 54 group 44)
        self.admit_not_moving(slot)?;
        if self.pending.get(slot as usize).is_some_and(Option::is_some) {
            return Err(AmdPluginRefusal::VerifyPending { slot });
        }
        // **A seat a chained greedy round holds takes no other word** (ABI 44 group 41): its state
        // stands where the round leaves it, which this layer records only at the round's collect.
        if self.chained.holds_seat(slot as usize) {
            return Err(AmdPluginRefusal::StepInFlight(
                tenta_pool_runtime::tickets::CHAINED_ROUND_IN_FLIGHT,
            ));
        }
        Ok(())
    }

    /// The pool behind this model's cache, whichever engine holds it.
    fn pool(&self) -> crate::kernels::chunk::KvPool {
        match &self.engine {
            ResidentEngine::Whisper(engine) => engine.kv_pool(),
            ResidentEngine::Vision(engine) => engine.kv_pool(),
            ResidentEngine::PostNorm(engine) => engine.kv_pool(),
            ResidentEngine::Nano(pair) => pair.kv_pool(),
            ResidentEngine::Dense(engine) => engine.kv_pool(),
            ResidentEngine::Mixed(engine) => engine.kv_pool(),
        }
    }

    /// Promises `slot` room for `positions`, or answers the shortfall.
    pub fn reserve_seat(
        &mut self,
        slot: u32,
        positions: u64,
    ) -> AmdPluginResult<Option<(usize, usize)>> {
        self.reserve_seat_beside(slot, positions, 0)
    }

    /// **[`Self::reserve_seat`] beside `waiting` requests that hold no seat** (ABI 95): admitted as any promise is, then short with
    /// nothing taken where it would take the memory they need. NemoChonk Nano's idle records and its blocks share theirs; every
    /// other engine keeps none for anybody.
    pub fn reserve_seat_beside(
        &mut self,
        slot: u32,
        positions: u64,
        waiting: u32,
    ) -> AmdPluginResult<Option<(usize, usize)>> {
        let seat = self.seat_of(slot)?;
        // Giving the promise back is how a seat is released; anything else waits for the commit. An import's seat gives none
        // back: its copies write what the promise holds, and the word that ends its chain takes that back.
        if positions == 0 {
            self.admit_not_importing(slot)?;
        } else {
            self.admit_not_pending(slot)?;
        }
        let positions = usize::try_from(positions)
            .map_err(|_| AmdPluginRefusal::MalformedStepPayload("a position count"))?;
        // (a seat released: one the gate let go may draft in its next request, on every card of the model)
        if positions == 0 {
            for stage in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
                if let ResidentEngine::Dense(engine) = stage
                    && let Some(drafter) = engine
                        .gemma4_program_mut()
                        .and_then(|program| program.dflash_mut())
                {
                    drafter.take_in(seat.index());
                }
                if let ResidentEngine::Nano(pair) = stage {
                    pair.begin_drafting(seat.index());
                }
            }
        }
        if self.spanned() {
            return self.reserve_on_every_stage(seat, positions);
        }
        match &mut self.engine {
            ResidentEngine::Whisper(engine) => whisper_reserve(engine, positions),
            // **A vision tower seat is promised image rows** (the host's promise before its
            // windows): a range of the tower's row pool cut now; a shortfall in rows.
            ResidentEngine::Vision(model) => {
                return model
                    .reserve(seat.index(), positions)
                    .map_err(vision_word_refusal);
            }
            // **A post-norm seat holds nothing between words**: a promise within the window is kept,
            // one past it refused by name.
            ResidentEngine::PostNorm(engine) => {
                if positions > engine.window() {
                    return Err(post_norm_refused("promise past its window"));
                }
                Ok(None)
            }
            ResidentEngine::Nano(pair) => {
                let promised = pair.reserve(seat.index(), positions, waiting as usize);
                return super::nano::fencing(&mut self.fenced, promised);
            }
            ResidentEngine::Dense(engine) => engine.reserve_sequence(seat, positions),
            ResidentEngine::Mixed(engine) => engine.reserve_sequence(seat, positions),
        }
        .map_err(|error| device_refusal(&error))
    }

    /// **`stage_side_rows`** (ABI 78, group 50): the n-gram table rows of the next steps, on a routed-stream model's
    /// engine (its seats are the slots the keys name). Any other model's step reads none and is refused by name.
    pub fn stage_side_rows(
        &mut self,
        rows: tenta_device::plugin::repr::StepSideRows,
    ) -> AmdPluginResult<()> {
        // **every rank of a tensor group reads the same rows** (its n-gram layer is whole on every card): admitted on
        // every rank before any is staged, then each staged the same, the first card's last
        let ResidentEngine::Mixed(first) = &self.engine else {
            return Err(AmdPluginRefusal::StepRefused(
                "side rows staged on a model whose step reads none".to_owned(),
            ));
        };
        first
            .admit_side_rows(&rows)
            .map_err(|error| device_refusal(&error))?;
        if self.tensor {
            for stage in &self.stages {
                let ResidentEngine::Mixed(engine) = stage else {
                    return Err(AmdPluginRefusal::StepRefused(
                        "side rows staged on a group rank whose step reads none".to_owned(),
                    ));
                };
                engine
                    .admit_side_rows(&rows)
                    .map_err(|error| device_refusal(&error))?;
            }
            for stage in &mut self.stages {
                if let ResidentEngine::Mixed(engine) = stage {
                    engine
                        .stage_side_rows(rows.clone())
                        .map_err(|error| device_refusal(&error))?;
                }
            }
        }
        let ResidentEngine::Mixed(engine) = &mut self.engine else {
            return Err(AmdPluginRefusal::StepRefused(
                "side rows staged on a model whose step reads none".to_owned(),
            ));
        };
        engine
            .stage_side_rows(rows)
            .map_err(|error| device_refusal(&error))
    }

    /// **`stage_side_rows_behind`** (ABI 79, group 50): the side rows of the chained call of ticket `ticket`, the oldest
    /// live call of this model, keyed as the shared rule keys them (`ChainedRounds::side_rows_behind`: each step's seat
    /// pick collected by the host) and admitted whole (`rows_are_the_keys`) before the engine writes them and lets its
    /// pass on. Refused with no effect otherwise.
    pub fn stage_side_rows_behind(
        &mut self,
        ticket: u64,
        rows: &tenta_device::plugin::repr::StepSideRows,
    ) -> AmdPluginResult<()> {
        let keys = self.chained.side_rows_behind(ticket)?;
        if !tenta_pool_runtime::side_rows::rows_are_the_keys(&keys, rows) {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "side rows behind a chained call that are not its rows",
            ));
        }
        // **every rank of a tensor group waits at its own turn** for the same rows: each rank admits them before any
        // rank's are written or its turn let go, then each lands them, the first rank last (a rank that fails to land
        // leaves the others' turns to the round's collect)
        let ranks = if self.tensor { self.stages.len() } else { 0 };
        let mut admitted = Vec::with_capacity(ranks + 1);
        for engine in std::iter::once(&self.engine).chain(self.stages.iter().take(ranks)) {
            let ResidentEngine::Mixed(engine) = engine else {
                return Err(AmdPluginRefusal::StepRefused(
                    "side rows staged on a model or a group rank whose step reads none".to_owned(),
                ));
            };
            admitted.push(
                engine
                    .admit_side_rows_behind(&keys, rows)
                    .map_err(|error| device_refusal(&error))?,
            );
        }
        let mut admitted = admitted.into_iter();
        let first = admitted.next();
        for (stage, rows) in self.stages.iter_mut().zip(admitted) {
            if let ResidentEngine::Mixed(engine) = stage {
                engine
                    .land_side_rows_behind(rows)
                    .map_err(|error| device_refusal(&error))?;
            }
        }
        if let (ResidentEngine::Mixed(engine), Some(rows)) = (&mut self.engine, first) {
            engine
                .land_side_rows_behind(rows)
                .map_err(|error| device_refusal(&error))?;
        }
        self.chained.mark_staged_behind(ticket);
        Ok(())
    }

    /// Gives back what `slot` holds above `positions`, answering the blocks recovered.
    ///
    /// **A recurrent seat is truncated to zero or to what it holds, and to nothing between.** See
    /// [`admit_truncation`]; the refusal comes before the block table moves.
    pub fn truncate_seat(&mut self, slot: u32, positions: u64) -> AmdPluginResult<u64> {
        self.drop_prompt_cut(slot);
        // the pool ledger trace reads a truncation to nothing, the idle seat's cut
        let before = (positions == 0)
            .then(|| self.pool_ledger_reading(slot))
            .flatten();
        // between an export chain's windows a truncation ends the chain once it succeeds (ABI 55);
        // between an import chain's windows (ABI 60) its own refusals are asked of the seat as the
        // chain leaves it, empty, before the chain ends
        let admit = |model: &Self| {
            model.seat_of(slot)?;
            if positions == 0 {
                return Ok(());
            }
            admit_truncation(!model.shape.rewinds(), slot, positions, 0)
        };
        let recovered = self.ending_export_chain(slot, admit, |model| {
            model.admit_not_moving(slot)?;
            model.abandon_import_of(slot);
            model.truncate_untrimmed(slot, positions)
        });
        if recovered.is_ok() {
            self.trim_shared_tails();
        }
        self.note_pool_ledger("truncate_seat", slot, before, recovered.is_ok());
        recovered
    }

    /// **Gives the card's backed tail back where another workspace shares the card's budget** (the
    /// memory plan's A12: after a release, a truncation or a dropped prefix,
    /// `ScheduleEngine::trim_shared_tail`, which moves single-holder blocks below the extents the
    /// blocks in use need first). Only a model whole on one card trims
    /// (`ScheduleEngine::shares_one_card`): the ranks of a group and the stages of a span keep their
    /// backing alike. The word that asked has committed its effect already, so a trim the card
    /// refuses is not the word's outcome: it is named on stderr only, never as the device's group
    /// 39 record, which stays the last refused word's for the host to read (a successful release,
    /// truncation, retire or dropped prefix writes no record).
    ///
    /// The trim lands the pool's spills in flight first where nothing of the model is in flight
    /// (no step, no chained round: `kernels::schedule::trim_shared_tail`'s `land`). A copy queue
    /// lost without a certain retirement under a spill it landed fences the model by name
    /// (ADR-0032), as the settle's commit does ([`Self::advance_spill_jobs_and`]: the trim took
    /// the failed job off the list, so no later settle would meet it), and the moves a landed
    /// spill's commit made are the handles' lists at once ([`Self::rename_shared_blocks`]).
    ///
    /// **A trim the card itself refused fences the model too** ([`trim_refusal_fences`]): the trim
    /// moves blocks below the extents it gives back, rewrites the rows that name them and unmaps
    /// the tail, and AMD's error for a cut that failed after the table moved is the card's own
    /// (`kernels::schedule::amd_torn`). A word that met that error would answer `DEVICE_LOST`; the
    /// trim's word has answered already, so the model is fenced here by name and its next word
    /// says so. Until 2026-11-26 such a trim was logged and the model served on.
    fn trim_shared_tails(&mut self) {
        let land = !(self.in_flight.is_live() || self.chained.is_live());
        let mut failed = None;
        let mut lost = None;
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            let trimmed = match engine {
                ResidentEngine::Mixed(engine) => engine.trim_shared_tail(land),
                ResidentEngine::Dense(engine) => engine.trim_shared_tail(land),
                ResidentEngine::Nano(pair) => pair.trim().map(|()| 0).map_err(io::Error::other),
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_) => Ok(0),
            };
            if let Err(error) = trimmed {
                let queue_lost = engine
                    .store_card_mut()
                    .is_some_and(|card| card.copy_queue_uncertain());
                if trim_refusal_fences(&error, queue_lost) {
                    lost.get_or_insert(error.to_string());
                }
                failed.get_or_insert(error.to_string());
            }
        }
        if let Some(why) = failed {
            eprintln!("tenta-backend-amd one_budget trim_refused={why}");
        }
        if let Some(cause) = lost
            && self.fenced.is_none()
        {
            self.fenced = Some(cause);
        }
        let _ = self.rename_shared_blocks();
    }

    /// [`Self::truncate_seat`] with the tail left mapped (a release trims once, after its promise
    /// goes too).
    fn truncate_untrimmed(&mut self, slot: u32, positions: u64) -> AmdPluginResult<u64> {
        let seat = self.seat_of(slot)?;
        // A truncation to nothing releases a seat, a verify waiting for its commit included.
        if positions == 0 {
            if let Some(pending) = self.pending.get_mut(slot as usize) {
                *pending = None;
            }
        } else {
            self.admit_not_pending(slot)?;
        }
        admit_truncation(
            !self.shape.rewinds(),
            slot,
            positions,
            self.folded_positions(seat),
        )?;
        let kept = usize::try_from(positions)
            .map_err(|_| AmdPluginRefusal::MalformedStepPayload("a position count"))?;
        let recovered = if self.spanned() {
            self.on_every_stage(|engine| match engine {
                ResidentEngine::Whisper(_) => Err(whisper_road("a span")),
                ResidentEngine::Vision(_) => Err(vision_road("a span")),
                ResidentEngine::PostNorm(_) => Err(post_norm_road("a span")),
                ResidentEngine::Nano(_) => Err(super::nano::nano_road("span")),
                ResidentEngine::Dense(engine) => engine.truncate_sequence(seat, kept),
                ResidentEngine::Mixed(engine) => engine.truncate_sequence(seat, kept),
            })? as u64
        } else {
            match &mut self.engine {
                // (cut to nothing, or left where it stands: `admit_truncation` refused the rest)
                ResidentEngine::Nano(pair) if kept == 0 => {
                    let emptied = pair.empty(seat.index());
                    super::nano::fencing(&mut self.fenced, emptied).map_err(io::Error::other)
                }
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_) => Ok(0),
                ResidentEngine::Dense(engine) => engine.truncate_sequence(seat, kept),
                ResidentEngine::Mixed(engine) => engine.truncate_sequence(seat, kept),
            }
            .map(|blocks| blocks as u64)
            .map_err(|error| device_refusal(&error))?
        };
        let held = self
            .written
            .get(slot as usize)
            .copied()
            .flatten()
            .map(|written| written.min(positions));
        self.mark_written(slot as usize, if positions == 0 { Some(0) } else { held });
        // **A drafter's context is never longer than its seat**: the host cuts a seat back over a chained step it throws
        // away, and a context that kept the step's position would leave the seat's next draft empty
        if positions > 0 {
            for drafter in self.gemma4_drafters_mut() {
                drafter.keep(seat.index(), kept);
            }
        }
        // **A seat cut to nothing has consumed no image row** (ABI 38): the tower seat's region is
        // left alone, for the host to drop.
        if positions == 0
            && let Some(rows) = self
                .images
                .as_mut()
                .and_then(|images| images.seats.get_mut(slot as usize))
        {
            *rows = super::image_rows::SeatRows::default();
        }
        Ok(recovered)
    }

    // ---- seat lifecycle (ABI 41 group 38, ADR-0067 step 3) ------------------------------------

    /// **Every card of this model whose engine holds a pool that can keep a host store**, in rank
    /// order: the mixed engine's and the dense engine's ([`super::store_cards::StoreCard`]).
    fn store_cards_mut(&mut self) -> impl Iterator<Item = &mut dyn super::store_cards::StoreCard> {
        std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .filter_map(ResidentEngine::store_card_mut)
    }

    /// Whether the loading card's pool keeps a host store, whichever engine runs on it.
    fn keeps_host_store(&self) -> bool {
        self.engine
            .store_card()
            .is_some_and(|card| card.host_tier().is_some())
    }

    /// Every card's mixed engine of this model, in rank order.
    pub(super) fn mixed_cards_mut(&mut self) -> impl Iterator<Item = &mut ScheduleEngine> {
        std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .filter_map(|engine| match engine {
                ResidentEngine::Mixed(engine) => Some(engine.as_mut()),
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_)
                | ResidentEngine::Dense(_) => None,
            })
    }

    /// **Empties the state pool of every card**, once, when the model is made: its seats take their
    /// slots as they are acquired (a card built for direct use hands each seat its own at once).
    pub(crate) fn start_without_state_pages(&mut self) {
        for engine in self.mixed_cards_mut() {
            engine.release_all_state_pages();
        }
    }

    /// **Takes the state slot of `slot` on every card**, or none: a card that cannot give is
    /// answered as its [`StatePageTake`] (no free slot, or a record the one byte budget could not
    /// back) with the cards that did give put back.
    fn take_state_pages(&mut self, slot: u32) -> AmdPluginResult<StatePageTake> {
        let seat = self.seat_of(slot)?;
        if let ResidentEngine::Nano(pair) = &mut self.engine {
            let short = super::nano::fencing(&mut self.fenced, pair.acquire(seat.index()))?;
            return Ok(
                short.map_or(StatePageTake::Taken, |bytes| StatePageTake::RecordDry {
                    bytes,
                }),
            );
        }
        let mut taken: Vec<usize> = Vec::new();
        let mut short = None;
        for (card, engine) in self.mixed_cards_mut().enumerate() {
            let held = engine.holds_state_page(seat);
            match engine.take_state_page(seat) {
                Ok(StatePageTake::Taken) => {
                    if !held {
                        taken.push(card);
                    }
                }
                Ok(dry) => {
                    short = Some(dry);
                    break;
                }
                Err(error) => return Err(device_refusal(&error)),
            }
        }
        if let Some(short) = short {
            for (card, engine) in self.mixed_cards_mut().enumerate() {
                if taken.contains(&card) {
                    engine.release_state_page(seat);
                }
            }
            return Ok(short);
        }
        Ok(StatePageTake::Taken)
    }

    /// **Makes `slot` an acquired seat** (its id and, on a recurrent model, its state slot), or
    /// answers the pool that could not give with nothing taken ([`SeatShort`]).
    fn make_seat(&mut self, slot: u32) -> AmdPluginResult<Result<(), SeatShort>> {
        let index = self.seat_of(slot)?.index();
        if !self.pages_started {
            self.pages_started = true;
            self.start_without_state_pages();
        }
        if self.seat_ids.get(index).copied().unwrap_or(true) {
            return Ok(Ok(()));
        }
        let take = self.take_state_pages(slot)?;
        if !take.taken() {
            return Ok(Err(SeatShort::of_state_pages(take)));
        }
        self.seat_ids[index] = true;
        Ok(Ok(()))
    }

    /// Whether somebody acquired `slot`.
    pub(crate) fn seat_acquired(&self, slot: u32) -> bool {
        self.seat_ids.get(slot as usize).copied().unwrap_or(false)
    }

    /// **A word that uses `slot` acquires it first if nobody did** (a host that has not learned
    /// group 38 keeps serving): refused `BUSY` by name when the state pool is dry, nothing taken
    /// (`BUSY` with the explicit acquire's record, [`SeatShort::acquire_record`]).
    pub(crate) fn ensure_seat(&mut self, slot: u32) -> AmdPluginResult<()> {
        match self.make_seat(slot)? {
            Ok(()) => Ok(()),
            Err(short) => Err(short.acquire_record()),
        }
    }

    /// **`acquire_seat`**: the lowest id nobody holds, with its state slot, or the pool that is
    /// empty; beside it the group 39 record the answer leaves on the model's device, where it leaves
    /// one ([`SeatShort::record`]: a state record the one byte budget could not back).
    pub fn acquire_seat(
        &mut self,
    ) -> AmdPluginResult<(
        tenta_device::plugin::repr::SeatAcquireRepr,
        Option<AmdPluginRefusal>,
    )> {
        use tenta_device::plugin::repr::SeatAcquireRepr;
        let answer = |seat: u32, exhausted: u32| SeatAcquireRepr {
            struct_size: std::mem::size_of::<SeatAcquireRepr>(),
            seat,
            exhausted,
        };
        let Some(slot) = self.seat_ids.iter().position(|taken| !*taken) else {
            return Ok((
                answer(
                    SeatAcquireRepr::NO_SEAT,
                    SeatAcquireRepr::EXHAUSTED_SEAT_IDS,
                ),
                Some(AmdPluginRefusal::SeatIdsFull),
            ));
        };
        let slot = u32::try_from(slot)
            .map_err(|_| AmdPluginRefusal::MalformedStepPayload("a seat id past the id range"))?;
        let made = self.make_seat(slot)?;
        // **the state slot's clearing is waited before the word answers** (it is enqueued behind the
        // queue, `take_state_page`): an acquired seat nobody serves yet would otherwise leave its card's
        // queue committed with nothing to wait it, and every retirement on the card waits (the
        // ABI 56 spill's finding: a loaded, never-served model held back another's given-back extents)
        for engine in self.mixed_cards_mut() {
            engine
                .settle_behind()
                .map_err(|error| device_refusal(&error))?;
        }
        Ok(match made {
            Ok(()) => (answer(slot, SeatAcquireRepr::EXHAUSTED_NONE), None),
            Err(short) => (
                answer(SeatAcquireRepr::NO_SEAT, short.exhausted),
                Some(short.acquire_record()),
            ),
        })
    }

    /// **`retire_seat`**: gives an acquired seat back, its state slot too. `INVALID` for a seat nobody
    /// acquired or already retired; `BUSY` with no effect while it holds blocks, positions or a
    /// verify waiting for its commit. A retirement that succeeded trims the pool's shared tail as a
    /// release does ([`Self::trim_shared_tails`]): the record it left spare, and every other spare
    /// record and ring and the top extents no block needs, go back to the card's one budget at once
    /// rather than at the model's next release (the two-model cell of 2026-11-19, where the 27B's
    /// retired seats kept their records on its account).
    pub fn retire_seat(&mut self, slot: u32) -> AmdPluginResult<()> {
        self.drop_prompt_cut(slot);
        let before = self.pool_ledger_reading(slot);
        // between an export chain's windows a retirement ends the chain once it succeeds (ABI 55)
        // between an import chain's windows (ABI 60) its own refusals first, of the empty seat the
        // chain leaves
        let admit = |model: &Self| {
            model.seat_of(slot)?;
            if model.seat_ids.get(slot as usize).copied().unwrap_or(false) {
                Ok(())
            } else {
                Err(AmdPluginRefusal::MalformedStepPayload(
                    "a seat nobody acquired, or already retired",
                ))
            }
        };
        let retired = self.ending_export_chain(slot, admit, |model| model.retire_untrimmed(slot));
        if retired.is_ok() {
            // the seat's record is spare now: it is the card's other workspaces' (A12)
            self.trim_shared_tails();
        }
        self.note_pool_ledger("retire_seat", slot, before, retired.is_ok());
        retired
    }

    /// [`Self::retire_seat`]'s word: every refusal first, then the seat given back.
    fn retire_untrimmed(&mut self, slot: u32) -> AmdPluginResult<()> {
        let seat = self.seat_of(slot)?;
        self.admit_not_moving(slot)?;
        self.abandon_import_of(slot);
        if !self.seat_ids.get(seat.index()).copied().unwrap_or(false) {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a seat nobody acquired, or already retired",
            ));
        }
        self.admit_not_pending(slot)?;
        let blocks = match &self.engine {
            ResidentEngine::Nano(pair) => pair.held_blocks(seat.index()),
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_) => 0,
            ResidentEngine::Dense(engine) => engine.held_blocks(seat),
            ResidentEngine::Mixed(engine) => engine.held_blocks(seat),
        };
        if blocks != 0 || self.folded_positions(seat) != 0 {
            return Err(AmdPluginRefusal::SeatInUse(format!(
                "slot {slot} still holds {blocks} blocks or folded positions; the host ends them first"
            )));
        }
        if let ResidentEngine::Nano(pair) = &mut self.engine {
            super::nano::fencing(&mut self.fenced, pair.retire(seat.index()))?;
        }
        for engine in self.mixed_cards_mut() {
            engine.release_state_page(seat);
        }
        // a retired seat holds no pin (ABI 53)
        self.set_pin(seat, false);
        self.seat_ids[seat.index()] = false;
        Ok(())
    }

    /// **`pin_seat`** (ABI 53): pins an acquired seat, or lifts its pin, on every card of the model
    /// (each rank of a tensor group spills its own blocks). `INVALID` to pin a seat nobody acquired;
    /// lifting the pin of one is answered `OK` with nothing to lift (its release or retirement lifted
    /// it). Only the mixed engine spills seats to a host store; every other engine takes the word and
    /// moves nothing.
    pub fn pin_seat(&mut self, slot: u32, pinned: bool) -> AmdPluginResult<()> {
        let seat = self.seat_of(slot)?;
        let acquired = self.seat_ids.get(seat.index()).copied().unwrap_or(false);
        if !acquired {
            return if pinned {
                Err(AmdPluginRefusal::MalformedStepPayload(
                    "pin_seat names a seat nobody acquired",
                ))
            } else {
                Ok(())
            };
        }
        self.set_pin(seat, pinned);
        Ok(())
    }

    /// **ABI 56 `spill_seat`**: up to `blocks` of the seat's oldest unshared blocks below its keep
    /// tail moved to the model's host store on every mixed card (every rank of a group spills the
    /// same blocks, as its own spills do), the freed card room given back to the card's ledger where
    /// another workspace shares it; zero for a model without a store (the dense engine holds none).
    /// Where another workspace shares the card the answer is the room that left the account, in
    /// blocks, at most the blocks moved (`ScheduleEngine::spill_seat_on_word`): zero where the spill
    /// freed blocks inside extents the pool still needs. A seat nobody acquired is refused.
    ///
    /// # Errors
    /// A seat nobody acquired; a card that refuses the spill; ranks that moved different counts.
    pub fn spill_seat(&mut self, slot: u32, blocks: u64) -> AmdPluginResult<u64> {
        let before = self.pool_ledger_reading(slot);
        let spilled = self.spill_seat_untraced(slot, blocks);
        self.note_pool_ledger("spill_seat", slot, before, spilled.is_ok());
        spilled
    }

    /// [`Self::spill_seat`] without its pool ledger line.
    fn spill_seat_untraced(&mut self, slot: u32, blocks: u64) -> AmdPluginResult<u64> {
        self.drop_prompt_cut(slot);
        let seat = self.seat_of(slot)?;
        if !self.seat_ids.get(seat.index()).copied().unwrap_or(false) {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "spill_seat names a seat nobody acquired",
            ));
        }
        let blocks = usize::try_from(blocks).unwrap_or(usize::MAX);
        let mut moved: Option<usize> = None;
        for engine in self.store_cards_mut() {
            let here = engine
                .spill_seat_on_word(seat.index(), blocks)
                .map_err(|error| device_refusal(&error))?;
            if moved.is_some_and(|moved| moved != here) {
                return Err(AmdPluginRefusal::Device(format!(
                    "the cards of one model spilled different blocks of seat {}: {} and {here}",
                    seat.index(),
                    moved.unwrap_or(0)
                )));
            }
            moved = Some(here);
        }
        Ok(moved.unwrap_or(0) as u64)
    }

    /// The pin of `seat` on every card whose pool can keep a store.
    fn set_pin(&mut self, seat: crate::kernels::chunk::Seat, pinned: bool) {
        for engine in self.store_cards_mut() {
            engine.pin_seat(seat.index(), pinned);
        }
    }

    /// **Whether the last seat supply left given-back pieces waiting for a card** to retire them
    /// (`get_seat_supply`'s credit, `seat_credit_named`): this model's own records, or a neighbour's
    /// parked pieces on the card (`parked_beside=`, 2026-11-20). What lets a word of this model settle
    /// the work other models of the card left committed (`AmdBackend::settle_beside`), never on the
    /// ordinary seating road.
    pub(crate) fn records_waiting(&self) -> bool {
        self.seat_credit_named
            .as_ref()
            .is_some_and(|waits| waits.iter().any(|(waiting, _)| *waiting > 0))
    }

    /// **Waits the work this model already committed on its cards and reads its copies'
    /// completions, taking nothing and starting nothing of its own** (the committed queue of
    /// 2026-11-20): asked by a word of ANOTHER model of a card whose given-back pieces still wait
    /// for the card to retire them after that model's own credit (`AmdBackend::settle_beside`), and
    /// by this model's own placement read where a card holds a parked piece
    /// ([`Self::credit_card_parked`]); never on the ordinary seating road. What it touches of this
    /// model, exactly:
    ///
    /// - on every mixed card, the plans left running (each chained lane, then a draft ahead or an
    ///   asynchronous step) and then the replay behind them are waited without being taken
    ///   ([`crate::kernels::schedule::ScheduleEngine::wait_left_work`]): the runner's `pending`,
    ///   `chained` and `behind` stay as they were, so each plan's own waiter waits it again, finds it
    ///   complete at once and reads its own outcome. Only the card's retention record of the queue
    ///   moves (to idle, the latest commit proven complete; or, on a failed wait, to `WaitFailed`
    ///   for the queue's life, even if the owner's own later wait then succeeds);
    /// - only where every wait succeeded: on every card that transfers (a mixed or a dense engine),
    ///   the copy queue's completions are read and the copies of jobs already started fed
    ///   (`CardTransfer::advance`: each job's submissions seen complete counted, a spill job's
    ///   included), and the group 44 transfers moved on as every word of the model moves them
    ///   (`advance_transfers`). No spill or fill is committed or started (a spill job's commit waits
    ///   the compute queue's plans by taking them, so it is left to this model's own words), and no
    ///   seat, block, record or pick changes.
    ///
    /// The longest it waits is this model's own work already committed: on every mixed card, up to
    /// 120 s a wait (a card that never completes), each chained lane, then the plan left running,
    /// then the replay behind; at worst in the cells an active pass the model left running (a draft
    /// ahead, an asynchronous step) to its completion. A Whisper or vision tower's queue is not
    /// reached: neither engine transfers or leaves a plan running past its word. A fenced model is not
    /// asked (`settle_beside`).
    pub(crate) fn settle_left_work(&mut self) {
        let mut failed = None;
        for engine in self.mixed_cards_mut() {
            if let Err(error) = engine.wait_left_work() {
                failed = Some(error.to_string());
                break;
            }
        }
        if let Some(cause) = failed {
            eprintln!("tenta-backend-amd settle_left_work_refused cause=\"{cause}\"");
            return;
        }
        self.advance_left_work();
    }

    /// **Reads and feeds every copy this model left on its cards, without waiting** (ADR-0069 step
    /// 3, slice 3a-3b, the non-blocking half of [`Self::settle_left_work`]): each card's job table
    /// advanced (its completions read once, what the queue takes submitted, group 44 moves and
    /// spill jobs alike) and the model's transfers moved on. What any word of another model on the
    /// same card does for this one (`AmdBackend::advance_beside`), so a model that is idle keeps no
    /// queue committed until its own next word; nothing any word of this model sees changes.
    pub(crate) fn advance_left_work(&mut self) {
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            match engine {
                ResidentEngine::Mixed(engine) => engine.advance_card_jobs(),
                ResidentEngine::Dense(engine) => engine.advance_card_jobs(),
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_) => {}
            }
        }
        self.advance_transfers();
    }

    /// The given-back pieces not yet credited on this model's cards, of every account (what a
    /// short promise's credit remembers of a try that credited nothing).
    pub(crate) fn card_parked_pieces(&self) -> usize {
        self.cards()
            .map(|engine| match engine {
                ResidentEngine::Mixed(engine) => engine.card_parked_pieces(),
                ResidentEngine::Dense(engine) => engine.card_parked_pieces(),
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_) => 0,
            })
            .sum()
    }

    /// Whether a card of this model holds a given-back piece of any account not yet credited
    /// ([`crate::kernels::schedule::ScheduleEngine::card_parked`], either engine's).
    pub(crate) fn card_parked(&self) -> bool {
        self.cards().any(|engine| match engine {
            ResidentEngine::Mixed(engine) => engine.card_parked(),
            ResidentEngine::Dense(engine) => engine.card_parked(),
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => false,
        })
    }

    /// **Credits every card's retired pieces of every account at a placement read**: this model's
    /// own committed work waited once without being taken and its copies' completions read
    /// ([`Self::settle_left_work`], as a neighbour's word waits it), then each card's parked pieces
    /// retired and credited ([`crate::kernels::schedule::credit_parked_on`], a mixed and a dense
    /// card alike); the bytes credited.
    pub(crate) fn credit_card_parked(&mut self) -> u64 {
        self.settle_left_work();
        std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .map(|engine| match engine {
                ResidentEngine::Mixed(engine) => engine.credit_card_parked(),
                ResidentEngine::Dense(engine) => engine.credit_card_parked(),
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_) => 0,
            })
            .sum()
    }

    /// The `gpu_id` of every card this model's mixed or dense engines run on, in rank order: the
    /// cards whose queues another model's word may wait (`settle_beside`).
    pub(crate) fn card_ids(&self) -> Vec<u32> {
        self.cards()
            .filter_map(|engine| match engine {
                ResidentEngine::Mixed(engine) => Some(engine.gpu_id()),
                ResidentEngine::Dense(engine) => Some(engine.gpu_id()),
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_) => None,
            })
            .collect()
    }

    /// **This model's queues by serial and what it left on them, card by card** (a diagnostic,
    /// `--diagnostics seat-trace`): `gpu_id:compute=<serial>,sdma=<serial|none> pending=..
    /// behind=.. chained=.. spill_jobs=..` for every mixed card, `;` between cards.
    pub(crate) fn queues_named(&self) -> String {
        self.cards()
            .filter_map(|engine| match engine {
                ResidentEngine::Mixed(engine) => {
                    let (compute, copy) = engine.queue_serials();
                    Some(format!(
                        "{}:compute={},sdma={} {}",
                        engine.gpu_id(),
                        queue_serial_named(compute),
                        queue_serial_named(copy),
                        engine.left_work_named()
                    ))
                }
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_)
                | ResidentEngine::Dense(_) => None,
            })
            .collect::<Vec<_>>()
            .join(";")
    }

    /// **`get_seat_supply`** (advisory): the seats `acquire_seat` could take now, the id range's
    /// bound and the bytes one seat's acquire takes, summed over the model's cards: under the one
    /// byte budget its state record alone (what `take_state_page` maps), the free seats those the
    /// budget can give one on every card, after the records given back and retired since are
    /// credited ([`crate::kernels::schedule::ScheduleEngine::credit_given_back_records`], what the
    /// acquire's own map does before it maps); otherwise its state slot. The verify shadow and the
    /// drafter ring are not the acquire's (a verify short of a shadow steps plain, a ring is
    /// optional), so `seat_acquire_bytes` does not hold them; the whole seat's figures are named on
    /// stderr when they change (`tenta-backend-amd seat_cost card=.. state=.. shadow=.. ring=..
    /// total=.. acquire=..`), and a credit the reading made or records still waiting for the card
    /// (`tenta-backend-amd seat_supply card=.. credited=.. records_waiting=.. blocking_queues=..`).
    ///
    /// # Errors
    ///
    /// A card's queue wait before the credit refused or timed out.
    pub fn seat_supply(&mut self) -> AmdPluginResult<tenta_device::plugin::repr::SeatSupplyRepr> {
        if !self.pages_started {
            self.pages_started = true;
            self.start_without_state_pages();
        }
        let mut credits = Vec::new();
        for engine in self.mixed_cards_mut() {
            let credit = engine.credit_given_back_records();
            // diagnostic (`--diagnostics seat-trace`): the queues the waiting records wait for, and
            // this card's own, by serial (the retention owner's lock and a string, so only asked)
            let traced = crate::diagnostics::on(crate::diagnostics::Instrument::SeatTrace);
            let named = (traced && credit.waiting > 0).then(|| {
                let (compute, copy) = engine.queue_serials();
                (
                    engine.blocking_queues_named(),
                    queue_serial_named(compute),
                    queue_serial_named(copy),
                )
            });
            credits.push((credit, named));
        }
        // what waits is the card's: this model's records and its neighbours' parked pieces
        let waits: Vec<(usize, u64)> = credits
            .iter()
            .map(|(credit, _)| (credit.waiting + credit.beside, credit.blocking_queues))
            .collect();
        let waits_moved = self.seat_credit_named.as_ref() != Some(&waits);
        for (card, (credit, named)) in credits.iter().enumerate() {
            if credit.credited > 0 || (waits_moved && credit.waiting + credit.beside > 0) {
                let queues = named
                    .as_ref()
                    .map_or(String::new(), |(blocking, compute, copy)| {
                        format!(" blocking={blocking} own=compute:{compute},sdma:{copy}")
                    });
                eprintln!(
                    "tenta-backend-amd seat_supply card={card} credited={} records_waiting={} \
                     parked_beside={} blocking_queues={}{queues}",
                    credit.credited, credit.waiting, credit.beside, credit.blocking_queues
                );
            }
        }
        self.seat_credit_named = Some(waits);
        let free_ids = self.seat_ids.iter().filter(|taken| !**taken).count();
        let mut free = free_ids;
        let mut cost = 0_u64;
        let mut parts = Vec::new();
        for engine in self.cards() {
            if let ResidentEngine::Mixed(engine) = engine {
                let (spare, bytes) = engine.state_page_supply();
                free = free.min(spare);
                cost += bytes;
                parts.push(engine.seat_record_charges());
            }
        }
        if let ResidentEngine::Nano(pair) = &self.engine {
            let (spare, bytes) = pair.record_supply();
            (free, cost) = (free.min(spare), bytes);
        }
        if self.seat_cost_named.as_ref() != Some(&parts) {
            let named = parts
                .iter()
                .enumerate()
                .filter(|(_, (state, shadow, ring))| state + shadow + ring > 0);
            for (card, (state, shadow, ring)) in named {
                eprintln!(
                    "tenta-backend-amd seat_cost card={card} state={state} shadow={shadow} \
                     ring={ring} total={} acquire={state}",
                    state + shadow + ring
                );
            }
            self.seat_cost_named = Some(parts);
        }
        Ok(tenta_device::plugin::repr::SeatSupplyRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::SeatSupplyRepr>(),
            free_seats: free as u64,
            id_bound: (self.seats as u64).max(1),
            seat_acquire_bytes: cost,
            reserved: 0,
        })
    }

    /// **Gives `slot`'s seat back whole: every block it holds and every block it was promised.**
    ///
    /// A truncation to nothing returns the blocks and leaves the reservation, which the pool counts
    /// as promised to this seat until it is released: a released seat that kept it would stand
    /// between every other seat and the pool. So the release is both — and the promise goes even
    /// when the give-back refused, because nothing else releases it for an idle seat.
    pub fn release_seat(&mut self, slot: u32) -> AmdPluginResult<()> {
        self.drop_prompt_cut(slot);
        let before = self.pool_ledger_reading(slot);
        // between an export chain's windows a release ends the chain once it succeeds (ABI 55);
        // with a window of it in flight it waits for the collect
        let released = self.ending_export_chain(
            slot,
            |model| model.seat_of(slot).map(|_| ()),
            |model| model.release_untrimmed(slot),
        );
        if released.is_ok() {
            // the seat's blocks and promise gone, its tail is the card's other workspaces' (A12)
            self.trim_shared_tails();
        }
        self.note_pool_ledger("release_seat", slot, before, released.is_ok());
        released
    }

    /// **What the pool ledger lines (`--diagnostics seat-trace`) read of `slot`'s seat and its
    /// pool's ledger** ([`crate::diagnostics::LedgerReading`]): the seat's blocks and records on the
    /// model's first mixed card, the bytes summed over its mixed cards; `None` unless the seat trace
    /// was asked, or for a slot outside the workspace or a model with no mixed card under the one
    /// byte budget.
    fn pool_ledger_reading(&self, slot: u32) -> Option<crate::diagnostics::LedgerReading> {
        if !crate::diagnostics::pool_ledger_on() {
            return None;
        }
        let seat = self.seat_of(slot).ok()?;
        let mut reading = crate::diagnostics::LedgerReading::default();
        let mut any = false;
        for engine in self.cards() {
            let ResidentEngine::Mixed(engine) = engine else {
                continue;
            };
            let Some((backed, pending, card)) = engine.pool_ledger_figures() else {
                continue;
            };
            // every rank holds the same seats' blocks and records: the first card's are the seat's
            if !any {
                reading.blocks = engine.held_blocks(seat);
                reading.holds_state_record = engine.holds_state_page(seat);
                reading.records_backed =
                    engine.record_budget().map_or(0, |(records, _, _)| records);
            }
            any = true;
            reading.account_backed += backed;
            reading.account_pending += pending;
            reading.card_backed += card;
        }
        any.then_some(reading)
    }

    /// **Prints the pool ledger line of one word** ([`crate::diagnostics::pool_ledger_line`])
    /// from its reading `before` and one taken now.
    fn note_pool_ledger(
        &self,
        word: &str,
        slot: u32,
        before: Option<crate::diagnostics::LedgerReading>,
        ok: bool,
    ) {
        let Some(before) = before else {
            return;
        };
        let after = self.pool_ledger_reading(slot).unwrap_or_default();
        let answer = if ok { "ok" } else { "refused" };
        if let Some(line) =
            crate::diagnostics::pool_ledger_line(word, slot, answer, &before, &after)
        {
            eprintln!("{line}");
        }
    }

    /// [`Self::release_seat`] leaving the pool's backed tail where it stands: an encode gives its
    /// seat back after each pass and the tail back once, after its last.
    fn release_untrimmed(&mut self, slot: u32) -> AmdPluginResult<()> {
        // a seat a transfer in flight holds is given back only after its collect (ABI 54)
        self.admit_not_moving(slot)?;
        self.abandon_import_of(slot);
        // A released Whisper seat gives its cross region back too (ADR-0060), and a released
        // vision tower seat its image rows (ADR-0065).
        match &mut self.engine {
            ResidentEngine::Whisper(engine) => engine
                .drop_cross(slot as usize)
                .map_err(|refusal| device_refusal(&refusal.into_io()))?,
            ResidentEngine::Vision(model) => model
                .drop_region(slot as usize)
                .map_err(vision_word_refusal)?,
            ResidentEngine::PostNorm(_) | ResidentEngine::Mixed(_) | ResidentEngine::Nano(_) => {}
            // a released VoxCPM2 seat gives its request and its stream state record back (a dense engine running
            // another program holds neither)
            ResidentEngine::Dense(engine) => engine
                .vox_release(slot as usize)
                .map_err(|error| device_refusal(&error))?,
        }
        // the promise goes first, so the cut to nothing finds none to keep (a seat of ring lanes asks no promise again)
        let released = self.reserve_seat(slot, 0).map(|_| ());
        let gave_back = self.truncate_untrimmed(slot, 0).map(|_| ());
        // a released seat's request holds no pin (ABI 53)
        if let Ok(seat) = self.seat_of(slot) {
            self.set_pin(seat, false);
        }
        // A released seat has run no step for whoever takes it next, and Gemma 4's drafter holds no context for it.
        apply_occupancy(&mut self.occupancy, &[slot as usize], None);
        if let Ok(seat) = self.seat_of(slot) {
            for drafter in self.gemma4_drafters_mut() {
                drafter.release(seat.index());
            }
        }
        gave_back.and(released)
    }

    // ---- serving support (ADR-0037, group 16) -------------------------------------------------

    /// Refuses a slot outside this workspace's seats. The workspace-wide words name a seat the
    /// workspace holds, as group 15's store operations do, and ignore which.
    pub fn admit_slot(&self, slot: u32) -> AmdPluginResult<()> {
        self.seat_of(slot).map(|_| ())
    }

    /// **The device time of `slot`'s last step**, in nanoseconds, or [`OCCUPANCY_UNKNOWN`].
    pub fn last_step_occupancy(&self, slot: u32) -> AmdPluginResult<u64> {
        let seat = self.seat_of(slot)?;
        Ok(self
            .occupancy
            .get(seat.index())
            .copied()
            .unwrap_or(OCCUPANCY_UNKNOWN))
    }

    /// **Sets the host bytes this workspace's prefix store may hold.** Zero switches it off.
    ///
    /// The same call the direct path makes at composition (`open_prefix_store`). Refused while
    /// anything is parked, because opening the store again drops what it holds and the serving
    /// core still owns the records of those handles. The mixed engine holds no store, so the budget
    /// is accepted and changes nothing: every park on it stays a miss.
    pub fn set_prefix_store_budget(&mut self, bytes: u64) -> AmdPluginResult<()> {
        // **The mixed engine's store holds parked whole seats** (ADR-0055), each card its share of
        // a seat, so the budget is divided between the cards; refused while any seat is parked.
        if self.parks_whole_seats() {
            let cards = self.cards().count().max(1) as u64;
            let parked = self.cards().any(|engine| match engine {
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_) => false,
                ResidentEngine::Nano(pair) => pair.parked_seats().0 > 0,
                ResidentEngine::Mixed(engine) => engine.has_parked_seats(),
                ResidentEngine::Dense(_) => false,
            });
            let used = self
                .cards()
                .map(|engine| match engine {
                    ResidentEngine::Whisper(_)
                    | ResidentEngine::Vision(_)
                    | ResidentEngine::PostNorm(_) => 0,
                    ResidentEngine::Nano(pair) => pair.parked_seats().1,
                    ResidentEngine::Mixed(engine) => engine.parked_seats().0,
                    ResidentEngine::Dense(_) => 0,
                })
                .sum();
            admit_prefix_store_budget(parked, used)?;
            for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
                match engine {
                    ResidentEngine::Mixed(engine) => engine
                        .set_parked_seat_budget(bytes / cards)
                        .map_err(|error| device_refusal(&error))?,
                    // one engine over both cards
                    ResidentEngine::Nano(pair) => pair.set_parked_seat_budget(bytes),
                    _ => {}
                }
            }
            return Ok(());
        }
        let Some(engine) = self.prefix_store() else {
            return Ok(());
        };
        let (used, _) = engine.parked_prefixes();
        admit_prefix_store_budget(engine.has_parked_prefixes(), used)?;
        engine.open_prefix_store(bytes);
        Ok(())
    }

    /// **The figures of the operator's placement line**, off the engine's own placement report and
    /// the card's retention owner — the report `tenta placement` prints on the direct path.
    pub fn placement_ledger(&self) -> AmdPluginResult<PlacementLedgerRepr> {
        if self.spanned() {
            return self.spanned_ledger();
        }
        self.engine
            .placement_ledger()
            .map_err(|error| device_refusal(&error))
    }

    /// **The bytes of this model its spill file streams** (ADR-0040 §4, group 19): the placement
    /// ledger's missing part, off the same placement report the ledger is read from. Zero for a
    /// model whose load streamed nothing.
    pub fn weights_on_disk(
        &self,
    ) -> AmdPluginResult<tenta_device::plugin::repr::WeightsOnDiskRepr> {
        let on_disk = |weights_on_disk: u64| tenta_device::plugin::repr::WeightsOnDiskRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::WeightsOnDiskRepr>(),
            weights_on_disk,
        };
        let weights_on_disk = match &self.engine {
            ResidentEngine::Whisper(engine) => engine.placement(),
            ResidentEngine::Vision(engine) => engine.placement(),
            ResidentEngine::PostNorm(engine) => engine.placement(),
            ResidentEngine::Dense(engine) => engine.placement(),
            ResidentEngine::Mixed(engine) => engine.placement(),
            // both cards hold their weights whole
            ResidentEngine::Nano(_) => return Ok(on_disk(0)),
        }
        .map_err(|error| device_refusal(&error))?
        .0
        .weights_on_disk();
        Ok(on_disk(weights_on_disk))
    }

    /// **How many positions the seat's recurrent state has folded**, asked of the engine that
    /// holds it: the figure a truncation of a seat that cannot rewind is checked against.
    ///
    /// Zero for the dense engine, which holds no recurrent state and so has folded nothing; its
    /// truncations are exact whatever this answers, because its shape rewinds.
    fn folded_positions(&self, seat: crate::kernels::chunk::Seat) -> u64 {
        match &self.engine {
            ResidentEngine::Nano(pair) => pair.position(seat.index()),
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_) => 0,
            ResidentEngine::Dense(_) => 0,
            ResidentEngine::Mixed(engine) => engine.folded_positions(seat) as u64,
        }
    }

    /// **The seat's figures and the workspace's placement report, in one call.**
    ///
    /// One call and not two, so a caller cannot print a line whose halves never coexisted. The halves
    /// are several reads, not one: the first card's `KvPool`, then (a mixed engine with a host store)
    /// every card's `KvPool`, `host_tier` and free blocks for the group's report ([`card_figures`]), the
    /// first card's `host_tier` read twice. Every one is a read under `&self`, and nothing moves a
    /// block, a slot or the budget between them, so they answer the same figures as one read would.
    pub fn seat_capacity(
        &self,
        slot: u32,
    ) -> AmdPluginResult<(SeatCapacityRepr, PlacementReportRepr)> {
        let seat = self.seat_of(slot)?;
        let pool = self.pool();
        let (held, per_block, parked_used, parked_limit, widest) = match &self.engine {
            ResidentEngine::Nano(pair) => (pair.held_blocks(seat.index()) as u64, 0, 0, 0, 0),
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_) => (0, 0, 0, 0, 0),
            ResidentEngine::Dense(engine) if self.spanned() => {
                (engine.held_blocks(seat) as u64, 0, 0, 0, 0)
            }
            ResidentEngine::Dense(engine) => {
                let (used, limit) = engine.parked_prefixes();
                (
                    engine.held_blocks(seat) as u64,
                    // **One block's bytes, not one position's.** A prefix is a whole number of the
                    // cache's blocks — `prefix_bytes` refuses anything else — so asking it for one
                    // position was a refusal read as zero, and every host sized every prefix as
                    // empty. The bytes are linear in the blocks, which is what makes this one
                    // figure enough for any whole-block prefix.
                    engine
                        .prefix_bytes(crate::kernels::chunk::KV_BLOCK_POSITIONS)
                        .map(|bytes| bytes.to_allocate())
                        .unwrap_or(0),
                    used,
                    limit,
                    engine.widest_prefix_bytes() as u64,
                )
            }
            // The mixed engine holds no prefix store, so its prefix figures are zero — which is the
            // honest answer and the one that makes every prefix operation below a miss.
            ResidentEngine::Mixed(engine) => (engine.held_blocks(seat) as u64, 0, 0, 0, 0),
        };
        // a member answers the least pool any rank of its group stated (agreement round 3); a
        // model whole on one card counts the deep slots its one staged seat reaches (decision 8)
        let pool_blocks = self.member_pool_least.map_or(
            pool.blocks() as u64 + self.stage_reach_blocks(),
            |(card, store)| (pool.blocks() as u64).min(card + store),
        );
        let capacity = SeatCapacityRepr {
            struct_size: std::mem::size_of::<SeatCapacityRepr>(),
            held_blocks: held,
            pool_blocks,
            minimum_prefill_chunk: self.minimum_prefill_chunk as u64,
            prefix_bytes_per_block: per_block,
            prefix_block_positions: if per_block == 0 {
                0
            } else {
                crate::kernels::chunk::KV_BLOCK_POSITIONS as u64
            },
            // How many *more* prefixes the store could hold, as a count rather than as bytes: the
            // byte budget is the store's and the widest prefix is the field beside it.
            parked_prefix_capacity: if widest == 0 {
                0
            } else {
                parked_limit.saturating_sub(parked_used) / widest.max(1)
            },
            widest_parked_prefix_bytes: widest,
        };
        let mut report = placement_report_of(&pool);
        // **The placement report counts the card alone** (the host's card-first room road of 2026-11-17,
        // `ModelStepExecutor::card_gap`): under one byte budget with a host key/value store the capacity's
        // `pool_blocks` is the card's blocks and the store's, the report's `blocks` and `free` the card's, so the
        // host gives back idle cached prefixes and idle seats on the card before a live seat spills
        // and (ABI 61) the store's own figures beside them: its slots and the slots no block holds, zero
        // for a pool without a store. **A model over several cards answers the least of them** (the
        // group report rule, `tenta_pool_runtime::group_report`): every card runs its room road on its
        // own and a drafter's card holds a smaller `P`, so the cards' free blocks and free store slots
        // differ and the first card's would overstate a fuller one's; the store's slots are the same on
        // every card (cut to the least at load) or the report is refused by name. **The blocks leaving**
        // (ABI 62) are the card blocks of the spill jobs the host's words asked for room
        // (`spill_prefix`'s, `ScheduleEngine::leaving_blocks`), the most over the cards: zero on a
        // tensor group's ranks and a span's stages today, whose spills land inside the word
        if self.keeps_host_store() {
            let group = tenta_pool_runtime::group_report(self.cards().map(card_figures))
                .map_err(|refusal| AmdPluginRefusal::PlacementUnanswered(refusal.to_string()))?;
            report.blocks = group.blocks;
            report.free = group.free;
            report.store_blocks = group.store_blocks;
            report.store_free = group.store_free;
            report.leaving = group.leaving;
        }
        self.read_one_budget_now(&mut report)?;
        Ok((capacity, report))
    }

    /// **Under the one byte budget the report reads the cards and the pool now** (the memory plan's
    /// S3, `measured-pool-warmup-design-20261114.md`): `card_free` (and `kfd_available`) a fresh read of
    /// every card the model holds ([`super::placement::device_free`], the figure group 18's
    /// `device_free` answers), and `cache_bytes` the bytes the pool has mapped now on them (key/value
    /// extents, state records, verify shadows and drafter rings, a seat given back still counted
    /// while its memory stays mapped), summed over a span's stages or a tensor group's ranks as the
    /// model's ledger is (a card read once however many ranks it runs; each rank's own figures are
    /// its stage ledger's). A pool cut at its size keeps the figures it was fitted from. Read with
    /// one KFD call and two sysfs reads a card: the host reads it once a scan, not once a seat.
    ///
    /// # Errors
    ///
    /// What reading a card refuses.
    fn read_one_budget_now(&self, report: &mut PlacementReportRepr) -> AmdPluginResult<()> {
        let (mut mapped, mut free, mut kfd) = (0_u64, 0_u64, 0_u64);
        let (mut any, mut present) = (false, true);
        // a card is read once however many ranks it runs (an emulated group's)
        let mut read: Vec<u32> = Vec::new();
        let cards = self.cards().flat_map(|engine| {
            // either engine's mapped bytes (a dense stage's or rank's pool is mapped whole at its cut)
            match engine {
                ResidentEngine::Mixed(engine) => vec![(engine.one_budget_mapped(), engine.card())],
                ResidentEngine::Dense(engine) => vec![(engine.one_budget_bytes(), engine.card())],
                ResidentEngine::Nano(pair) => pair.budgets().collect(),
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_) => Vec::new(),
            }
        });
        for (bytes, card) in cards {
            let Some(bytes) = bytes else {
                continue;
            };
            any = true;
            mapped = mapped.saturating_add(bytes);
            if read.contains(&card.gpu_id()) {
                continue;
            }
            read.push(card.gpu_id());
            // **One reading a card**: KFD's counter and the card's own, the smaller, which is group
            // 18's `device_free` wherever the card's counter is read (it is never past the total)
            match card.device_memory() {
                Ok(reading) => {
                    free = free.saturating_add(reading.available());
                    kfd = kfd.saturating_add(reading.kfd_available);
                    present &= reading.card_free.is_some();
                }
                // a reading the card refuses is said, not invented, and refuses no word
                Err(_) => present = false,
            }
        }
        if any {
            report.cache_bytes = mapped;
            report.card_free = if present { free } else { 0 };
            report.kfd_available = kfd;
            report.card_free_present = u32::from(present);
        }
        Ok(())
    }

    // ---- prefix blocks shared between seats (ABI 26 group 28, ADR-0052; ADR-0053) -------------

    /// **How this model's seats share prefixes**, or `None`: the dense engine of an unspanned model
    /// whose seats rewind shares blocks (ADR-0052); the mixed engine of a model whose seats fold a
    /// recurrence shares blocks and a recurrent snapshot, on one card or on every rank of an
    /// in-process tensor group, once the host gave the snapshot store a budget (ADR-0053). A
    /// pipeline-spanned model, a member of a group across processes, a grid card and a mixed engine
    /// whose seats rewind (an encoder) share nothing, and every publish on them is a miss.
    pub(super) fn sharing(&self) -> Option<Sharing> {
        sharing_of(SharingFacts {
            member: self.member.is_some(),
            rewinds: self.shape.rewinds(),
            dense: matches!(self.engine, ResidentEngine::Dense(_)),
            spanned: self.spanned(),
            tensor: self.tensor,
            snapshot_budget: self.snapshot_budget,
            every_card_shares: self.cards().all(|engine| match engine {
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_) => false,
                ResidentEngine::Nano(_) => true,
                ResidentEngine::Mixed(engine) => engine.shares_blocks(),
                ResidentEngine::Dense(_) => false,
            }),
        })
    }

    /// **Every card's mixed engine as a [`SnapshotCard`]**, in rank order, or `None` when a card's
    /// engine is not one (a dense card in a recurrent model, which no load builds). NemoChonk Nano's pair is one: its
    /// two cards move together.
    fn snapshot_cards(&mut self) -> Option<Vec<&mut dyn SnapshotCard>> {
        std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .map(|engine| match engine {
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_) => None,
                ResidentEngine::Nano(pair) => Some(pair.as_mut() as &mut dyn SnapshotCard),
                ResidentEngine::Mixed(engine) => Some(engine.as_mut() as &mut dyn SnapshotCard),
                ResidentEngine::Dense(_) => None,
            })
            .collect()
    }

    /// **An import across the cards settled** ([`super::transfer_image::import_across`]): `Ok(Ok)`
    /// every card mapped, `Ok(Err(record))` nothing held (a miss, or the first card's room short,
    /// each with its group 39 record), and the model fenced by name where the cards no longer hold
    /// one state.
    pub(super) fn settle_import_across(
        &mut self,
        across: super::transfer_image::ImportAcross,
    ) -> AmdPluginResult<Result<(), AmdPluginRefusal>> {
        use super::transfer_image::ImportAcross;
        match across {
            ImportAcross::Done => Ok(Ok(())),
            ImportAcross::Missed(miss) | ImportAcross::RoomShort(miss) => Ok(Err(miss)),
            ImportAcross::Fenced(cause) => {
                self.fenced = Some(cause.clone());
                Err(AmdPluginRefusal::SpannedModelFenced(cause))
            }
        }
    }

    /// **What a word across every card leaves this model**: its answer, a miss, or — for a card
    /// after the first that failed — the fence.
    pub(super) fn settle_across<T>(&mut self, across: Across<T>) -> AmdPluginResult<Option<T>> {
        match across {
            Across::Done(answer) => Ok(Some(answer)),
            Across::Miss => Ok(None),
            Across::SeatHeld => Err(AmdPluginRefusal::MalformedStepPayload(
                "a prefix is attached to a seat that holds nothing",
            )),
            Across::Refused(error) => Err(device_refusal(&error)),
            Across::Fenced(cause) => {
                self.fenced = Some(cause.clone());
                Err(AmdPluginRefusal::SpannedModelFenced(cause))
            }
        }
    }

    /// **The spare pages each card keeps**: what the budget holds beyond the live handles' pages.
    fn trim_snapshot_spares(&mut self) {
        let keep = self.snapshot_page_bytes().map_or(0, |page| {
            usize::try_from(self.snapshot_budget / page)
                .unwrap_or(usize::MAX)
                .saturating_sub(self.snapshots_held())
        });
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            match engine {
                ResidentEngine::Mixed(engine) => engine.trim_spare_pages(keep),
                ResidentEngine::Nano(pair) => pair.trim_spare_pages(keep),
                _ => {}
            }
        }
    }

    /// **Renames the prefix handles' blocks a spill moved to the host store** (a frozen block one row alone maps
    /// spills with its every holder, `BlockTable::spill_frozen_blocks`, which one whole card alone turns on): every
    /// card's moves are taken and must be the loading card's, since a handle holds one list for every card; cards
    /// that moved other blocks no longer hold one state, and the model is fenced by name, as a word across the cards
    /// that answered differently is (`snapshot_cards::publish_across`). Asked before any prefix word reads a handle's
    /// list, so no word names a block's card id after it left.
    pub(super) fn rename_shared_blocks(&mut self) -> AmdPluginResult<()> {
        let mut first: Option<Vec<(u32, u32)>> = None;
        let mut differing = None;
        for (card, engine) in std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .enumerate()
        {
            if let Some(engine) = engine.store_card_mut() {
                let taken = engine.take_renamed_blocks();
                match &first {
                    None => first = Some(taken),
                    Some(moves) if *moves != taken && differing.is_none() => differing = Some(card),
                    Some(_) => {}
                }
            }
        }
        if let Some(card) = differing {
            let cause = format!(
                "card {card} spilled other frozen blocks to the host store than card 0: a prefix handle's one \
                 list no longer names every card's blocks"
            );
            self.fenced = Some(cause.clone());
            return Err(AmdPluginRefusal::SpannedModelFenced(cause));
        }
        let moves = first.unwrap_or_default();
        if moves.is_empty() {
            return Ok(());
        }
        let renamed: std::collections::BTreeMap<u32, u32> = moves.into_iter().collect();
        for held in self.shares.values_mut() {
            for block in &mut held.blocks {
                if let Some(&store) = renamed.get(block) {
                    *block = store;
                }
            }
        }
        Ok(())
    }

    /// Every card's engine of this model in rank order: the loading card's, then each other
    /// stage's or rank's.
    pub(super) fn cards(&self) -> impl Iterator<Item = &ResidentEngine> {
        std::iter::once(&self.engine).chain(self.stages.iter())
    }

    /// **Every card's mixed engine as an [`ImageRunCard`]**, in rank order, or `None` when a card's
    /// engine is not one.
    fn image_run_cards(&mut self) -> Option<Vec<&mut dyn ImageRunCard>> {
        std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .map(|engine| match engine {
                ResidentEngine::Mixed(engine) => Some(engine.as_mut() as &mut dyn ImageRunCard),
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_)
                | ResidentEngine::Dense(_) => None,
            })
            .collect()
    }
}

/// **Every card's mixed engine as an [`super::seat_cards::ImageRowCard`]** (ABI 38), in rank order —
/// the loading card's, then each other rank's — or `None` when a card's engine is not one.
fn image_row_cards<'a>(
    engine: &'a mut ResidentEngine,
    stages: &'a mut [ResidentEngine],
) -> Option<Vec<&'a mut dyn super::seat_cards::ImageRowCard>> {
    std::iter::once(engine)
        .chain(stages.iter_mut())
        .map(|engine| match engine {
            ResidentEngine::Mixed(engine) => {
                Some(engine.as_mut() as &mut dyn super::seat_cards::ImageRowCard)
            }
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_)
            | ResidentEngine::Dense(_) => None,
        })
        .collect()
}

impl LoadedModel {
    /// **Whether `seat` holds an image run or a shift on any card** (ADR-0065 slice S4a-1); a model
    /// whose engine keeps no image runs holds none.
    fn seat_holds_image_runs(&self, seat: crate::kernels::chunk::Seat) -> bool {
        let cards: Vec<&dyn ImageRunCard> = self
            .cards()
            .filter_map(|engine| match engine {
                ResidentEngine::Mixed(engine) => Some(engine.as_ref() as &dyn ImageRunCard),
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_)
                | ResidentEngine::Dense(_) => None,
            })
            .collect();
        holds_image_runs(&cards, seat)
    }

    /// **Appends image runs to `slot`'s seat on every card** (ADR-0065 slice S4a-1): a
    /// plugin-internal word, no ABI word, which the image prefill of a later slice calls before
    /// the chunk holding a run. Each run starts at or after the positions the seat has folded;
    /// every card admits the runs before any stores them, so a refusal has no effect.
    ///
    /// **Refused by name** on a member of a group across processes (the other members' hosts are
    /// not told) and on a pipeline-spanned model (a stage handoff carries no shift); on a model
    /// whose engine is not the mixed one; and while a verify waits.
    pub(crate) fn set_image_runs(
        &mut self,
        slot: u32,
        runs: &[tenta_schedule::imrope::ImageRun],
    ) -> AmdPluginResult<()> {
        let seat = self.seat_of(slot)?;
        self.admit_not_pending(slot)?;
        self.admit_unfenced()?;
        if self.member.is_some() {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "image runs on a member of a tensor group across processes are not written",
            ));
        }
        if self.spanned() && !self.tensor {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "image runs on a model spanned by layer range are not written",
            ));
        }
        let Some(mut cards) = self.image_run_cards() else {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "image runs need the mixed engine on every card",
            ));
        };
        set_image_runs_across(&mut cards, seat, runs).map_err(|error| device_refusal(&error))
    }

    /// **The engine of a model whose seats share prefix blocks alone**, dense or mixed, as the
    /// prefix words reach it, or `None`.
    fn block_engine(&mut self) -> Option<&mut dyn PrefixBlocks> {
        if self.sharing() != Some(Sharing::Blocks) {
            return None;
        }
        match &mut self.engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => None,
            ResidentEngine::Dense(engine) => Some(engine.as_mut()),
            ResidentEngine::Mixed(engine) => Some(engine.as_mut()),
        }
    }

    /// **Every card's engine of a model whose seats share prefix blocks alone**, in rank order (the
    /// loading card's, then each other rank's of an in-process tensor group), or `None`.
    fn block_engines(&mut self) -> Option<Vec<&mut dyn PrefixBlocks>> {
        if self.sharing() != Some(Sharing::Blocks) {
            return None;
        }
        std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .map(|engine| match engine {
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_) => None,
                ResidentEngine::Dense(engine) => Some(engine.as_mut() as &mut dyn PrefixBlocks),
                ResidentEngine::Mixed(engine) => Some(engine.as_mut() as &mut dyn PrefixBlocks),
            })
            .collect()
    }

    /// **Every rank's dense engine of a model whose seats share prefix blocks alone**, in rank order, or `None`: one card's,
    /// or an in-process tensor group's ranks, whose prefixes transfer as one image of every rank's part (ABI 28 and 54,
    /// ADR-0069 amendment of 2026-12-08); a rewinding mixed model's do not.
    pub(super) fn dense_ranks(&mut self) -> Option<Vec<&mut NativePrefillEngine>> {
        if self.sharing() != Some(Sharing::Blocks) {
            return None;
        }
        std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .map(|engine| match engine {
                ResidentEngine::Dense(engine) => Some(engine.as_mut()),
                _ => None,
            })
            .collect()
    }

    /// **The dense engine of a model whose seats share prefix blocks alone on one card**, or `None`: the one whose
    /// prefixes group 30's windowed import writes through its banks (a tensor group's image is imported by group 44
    /// alone, [`Self::dense_ranks`]).
    pub(super) fn sharing_engine(&mut self) -> Option<&mut NativePrefillEngine> {
        if self.sharing() != Some(Sharing::Blocks) || self.tensor {
            return None;
        }
        match &mut self.engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => None,
            ResidentEngine::Dense(engine) => Some(engine),
            ResidentEngine::Mixed(_) => None,
        }
    }

    /// How many prefix handles hold a snapshot page now.
    fn snapshots_held(&self) -> usize {
        self.shares.values().filter(|held| held.snapshot).count()
    }

    /// **The host bytes one snapshot of this model holds**, summed over its cards, or `None` for a
    /// model whose engine takes none.
    fn snapshot_page_bytes(&self) -> Option<u64> {
        let mut total = 0_u64;
        for engine in self.cards() {
            match engine {
                ResidentEngine::Mixed(engine) if !self.shape.rewinds() => {
                    total = total.checked_add(engine.snapshot_page_bytes().ok()?)?;
                }
                ResidentEngine::Nano(pair) => {
                    total = total.checked_add(pair.snapshot_page_bytes())?;
                }
                _ => return None,
            }
        }
        (total > 0).then_some(total)
    }

    /// **`publish_prefix`**: the seat's first `positions` positions become the host's handle. A
    /// miss (`false`, no effect) on a model that does not share, for a seat holding fewer, for a
    /// count that is not whole blocks, and for a full table; a handle already live is refused.
    ///
    /// **On a seat that cannot rewind** (ADR-0053 decision 3) the seat must stand exactly at
    /// `positions` on the snapshot grid, on every card, and the store must have a free page; every
    /// card is asked before the first moves, and then each shares its blocks and copies its
    /// snapshot in turn.
    pub fn publish_prefix(
        &mut self,
        share: &tenta_device::plugin::repr::PrefixShareRepr,
    ) -> AmdPluginResult<bool> {
        self.rename_shared_blocks()?;
        let seat = self.seat_of(share.slot)?;
        self.admit_not_pending(share.slot)?;
        // **A seat holding image rows is a miss, with no effect** (ADR-0065 slice S4a-1): its
        // prefix key is made of the prompt's tokens, where an image is one placeholder token
        // whatever the picture, and its text rows after a run turn by the run's shift. Asked
        // before either road (blocks or snapshots) is taken.
        if self.seat_holds_image_runs(seat) {
            return Ok(false);
        }
        if self.shares.contains_key(&share.handle) {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a prefix handle the host already published",
            ));
        }
        if self.shares.len() >= MAX_SHARED_PREFIXES {
            return Ok(false);
        }
        let Ok(positions) = usize::try_from(share.positions) else {
            return Ok(false);
        };
        let block = crate::kernels::chunk::KV_BLOCK_POSITIONS;
        if positions == 0 || !positions.is_multiple_of(block) {
            return Ok(false);
        }
        let snapshot = match self.sharing() {
            None => return Ok(false),
            Some(Sharing::Blocks) => false,
            Some(Sharing::Snapshots) => {
                let Some(page) = self.snapshot_page_bytes() else {
                    return Ok(false);
                };
                if self.snapshots_held() as u64 >= self.snapshot_budget / page {
                    return Ok(false);
                }
                true
            }
        };
        let mut at_own_end = false;
        let blocks = if snapshot {
            self.admit_unfenced()?;
            let handle = share.handle;
            let Some(mut cards) = self.snapshot_cards() else {
                return Ok(false);
            };
            let across = publish_across(&mut cards, seat, positions, handle);
            drop(cards);
            // **A publication that fails is a miss, never a refusal** (critic M1): every card was
            // asked and staged its page before any moved, and a first card whose copy failed gave
            // its blocks back. Only a later card's failure — the cards no longer one state — fences.
            let published = match across {
                Across::Refused(_) | Across::SeatHeld => None,
                across => self.settle_across(across)?,
            };
            let Some(blocks) = published else {
                self.trim_snapshot_spares();
                return Ok(false);
            };
            blocks
        } else {
            let Some(mut cards) = self.block_engines() else {
                return Ok(false);
            };
            if cards
                .iter()
                .any(|card| card.held_blocks(seat) < positions / block)
            {
                return Ok(false);
            }
            at_own_end = cards.first().is_some_and(|card| card.rings());
            let across = share_blocks_across(&mut cards, seat, positions);
            drop(cards);
            let Some(blocks) = self.settle_across(across)? else {
                return Ok(false);
            };
            blocks
        };
        self.shares.insert(
            share.handle,
            SharedPrefix {
                blocks,
                positions: share.positions,
                scope: share.scope,
                owner: (share.owner_tenant, share.owner_context),
                snapshot,
                at_own_end,
            },
        );
        // Gemma 4's drafter keeps its own blocks of the prefix, for the seats that attach it
        for drafter in self.gemma4_drafters_mut() {
            drafter.publish(seat.index(), share.handle, positions);
        }
        // and so does the mixed engine's shared DFlash 2 drafter (Qwen4-35B-A3B's), the window behind the end with it
        for engine in self.mixed_cards_mut() {
            engine.shared_drafter_publish(seat.index(), share.handle, positions);
        }
        Ok(true)
    }

    /// **`attach_prefix`**: the handle's first `positions` positions into the empty seat, for a
    /// request its scope admits. Zero, with no effect, for an unknown handle, a foreign request, a
    /// count past the handle or not whole blocks; a seat holding anything is refused.
    ///
    /// **A handle with a snapshot attaches at exactly its own positions** (ADR-0053 decision 3):
    /// every card maps the blocks and copies the page into the seat's state, which then stands
    /// there.
    ///
    /// **Beside the answer the group 39 record a miss leaves on the model's device**
    /// ([`super::import_miss`]: an absent and a foreign handle alike, a model whose engine shares no
    /// such handle, a card that refused the attach); a hit leaves none.
    pub fn attach_prefix(
        &mut self,
        share: &tenta_device::plugin::repr::PrefixShareRepr,
    ) -> AmdPluginResult<(u64, Option<AmdPluginRefusal>)> {
        use super::import_miss;
        self.drop_prompt_cut(share.slot);
        self.rename_shared_blocks()?;
        let seat = self.seat_of(share.slot)?;
        self.admit_not_pending(share.slot)?;
        self.ensure_seat(share.slot)?;
        let asking = (share.owner_tenant, share.owner_context);
        let block = crate::kernels::chunk::KV_BLOCK_POSITIONS as u64;
        let Some(held) = self
            .shares
            .get(&share.handle)
            .filter(|held| attach_admits(held, share.positions, asking))
        else {
            return Ok((0, Some(import_miss::handle(share.handle, share.positions))));
        };
        let count = usize::try_from(share.positions / block)
            .map_err(|_| AmdPluginRefusal::MalformedStepPayload("a position count"))?;
        // a ring's handle is attached at its end only (`attach_admits`), whole: its lanes from their heads
        let blocks: Vec<u32> = if held.at_own_end {
            held.blocks.clone()
        } else {
            held.blocks.iter().take(count).copied().collect()
        };
        let snapshot = held.snapshot;
        let positions = usize::try_from(share.positions)
            .map_err(|_| AmdPluginRefusal::MalformedStepPayload("a position count"))?;
        if snapshot {
            if self.sharing() != Some(Sharing::Snapshots) {
                return Ok((0, Some(import_miss::no_sharing())));
            }
            self.admit_unfenced()?;
            let handle = share.handle;
            let Some(mut cards) = self.snapshot_cards() else {
                return Ok((0, Some(import_miss::no_sharing())));
            };
            let across = attach_across(&mut cards, seat, handle, positions, &blocks);
            drop(cards);
            // a seat that is not empty is the caller's, recorded with no room
            if matches!(across, Across::SeatHeld) {
                return Err(import_miss::seat_held(
                    "a prefix is attached to a seat that holds nothing",
                ));
            }
            if self.settle_across(across)?.is_none() {
                return Ok((
                    0,
                    Some(import_miss::card_refused(
                        "the handle's snapshot",
                        &"a card does not hold it at the handle's positions",
                    )),
                ));
            }
        } else {
            let Some(mut cards) = self.block_engines() else {
                return Ok((0, Some(import_miss::no_sharing())));
            };
            if cards.iter().any(|card| card.held_blocks(seat) != 0) {
                return Err(import_miss::seat_held(
                    "a prefix is attached to a seat that holds nothing",
                ));
            }
            let across = adopt_blocks_across(&mut cards, seat, positions, &blocks);
            drop(cards);
            self.settle_across(across)?;
        }
        self.mark_written(share.slot as usize, Some(share.positions));
        // Gemma 4's drafter adopts its blocks of the prefix, so the seat drafts from its first new row
        for drafter in self.gemma4_drafters_mut() {
            drafter.attach(seat.index(), share.handle, positions);
        }
        // as does the mixed engine's shared drafter, or it lets the seat's context go (a handle that keeps no window)
        for engine in self.mixed_cards_mut() {
            engine.shared_drafter_attach(seat.index(), share.handle, positions);
        }
        Ok((share.positions, None))
    }

    /// **ABI 59 group 28 `spill_prefix`**: up to `blocks` of the handle's card blocks no seat maps,
    /// oldest first, planned into the host store as an SDMA job on the card's transfer queue
    /// (`ScheduleEngine::start_prefix_spill`), committed at rest by a later word's settling, the
    /// handle's list renamed then (`rename_shared_blocks`). Answers the blocks planned. **Its only
    /// wait** is the compute queue's drain before the copies are enqueued (the passes that wrote the
    /// blocks finished); the copies themselves run beside the steps. Zero for an absent handle and
    /// for one the asking scope may not reach (ABI 59: answered as an absent one), one a move holds
    /// (ABI 54/55), a model with no host store or whose spills are not jobs (a tensor group's ranks,
    /// a span's stages), and where every block is mapped by a seat, in the store already, or planned.
    pub fn spill_prefix(
        &mut self,
        share: &tenta_device::plugin::repr::PrefixShareRepr,
        blocks: u64,
    ) -> AmdPluginResult<u64> {
        self.rename_shared_blocks()?;
        self.seat_of(share.slot)?;
        if blocks == 0 || self.transfers.exports_handle(share.handle) || !self.stages.is_empty() {
            return Ok(0);
        }
        // a foreign handle is answered as an absent one (group 28's convention)
        let asking = (share.owner_tenant, share.owner_context);
        let Some(list) = self
            .shares
            .get(&share.handle)
            .filter(|held| spill_admits(held, asking))
            .map(|held| held.blocks.clone())
        else {
            return Ok(0);
        };
        self.admit_unfenced()?;
        let ResidentEngine::Mixed(engine) = &mut self.engine else {
            return Ok(0);
        };
        let count = usize::try_from(blocks).unwrap_or(usize::MAX);
        let planned = engine
            .start_prefix_spill(&list, count)
            .map_err(|error| device_refusal(&error))?;
        if planned > 0 {
            eprintln!(
                "tenta-backend-amd spill_prefix handle={} asked={blocks} planned={planned} of={}",
                share.handle,
                list.len()
            );
        }
        Ok(planned.min(count) as u64)
    }

    /// **`drop_prefix`**: the handle's references given back, and its snapshot pages on every card;
    /// `true` when it was held.
    pub fn drop_prefix(
        &mut self,
        share: &tenta_device::plugin::repr::PrefixShareRepr,
    ) -> AmdPluginResult<bool> {
        self.rename_shared_blocks()?;
        self.seat_of(share.slot)?;
        // a handle a transfer in flight exports stays held until its collect (ABI 54)
        if self.transfers.exports_handle(share.handle) {
            return Err(AmdPluginRefusal::TransferPending(format!(
                "prefix {} is exported by a transfer in flight; collect it first",
                share.handle
            )));
        }
        let Some((blocks, snapshot)) = self
            .shares
            .get(&share.handle)
            .map(|held| (held.blocks.clone(), held.snapshot))
        else {
            return Ok(false);
        };
        // The references go back first, and the handle only once they did: a handle forgotten
        // before a refused give-back would leave references nobody can ever return.
        if snapshot {
            self.admit_unfenced()?;
            let handle = share.handle;
            let Some(mut cards) = self.snapshot_cards() else {
                return Ok(false);
            };
            let across = drop_across(&mut cards, handle, &blocks);
            drop(cards);
            self.settle_across(across)?;
        } else if let Some(mut cards) = self.block_engines() {
            let across = unshare_blocks_across(&mut cards, &blocks);
            drop(cards);
            self.settle_across(across)?;
        }
        self.shares.remove(&share.handle);
        for drafter in self.gemma4_drafters_mut() {
            drafter.drop_prefix(share.handle);
        }
        for engine in self.mixed_cards_mut() {
            engine.shared_drafter_drop_prefix(share.handle);
        }
        if self
            .transfer
            .staged
            .as_ref()
            .is_some_and(|staged| staged.handle == share.handle)
        {
            self.release_export();
        }
        if snapshot {
            self.trim_snapshot_spares();
        }
        // the handle's blocks gone, the tail they held is the card's other workspaces' (A12)
        self.trim_shared_tails();
        Ok(true)
    }

    /// **`get_prefix_holding`**: how many blocks the handle and the seat are each the last holder of.
    /// The cards of a tensor group hold one table geometry, so the loading card answers for all.
    pub fn prefix_holding(
        &mut self,
        share: &tenta_device::plugin::repr::PrefixShareRepr,
    ) -> AmdPluginResult<(u64, u64)> {
        self.rename_shared_blocks()?;
        let seat = self.seat_of(share.slot)?;
        let blocks = self
            .shares
            .get(&share.handle)
            .map(|held| held.blocks.clone())
            .unwrap_or_default();
        if self.sharing() == Some(Sharing::Snapshots) {
            let held = match &self.engine {
                ResidentEngine::Mixed(engine) => Some(engine.prefix_holding(&blocks, seat)),
                ResidentEngine::Nano(pair) => Some(pair.prefix_holding(&blocks, seat)),
                _ => None,
            };
            if let Some((handle, seat)) = held {
                return Ok((handle as u64, seat as u64));
            }
        }
        if let Some(engine) = self.block_engine() {
            let (handle, seat) = engine.prefix_holding(&blocks, seat);
            return Ok((handle as u64, seat as u64));
        }
        // An engine that shares nothing: a seat is the last holder of every block it holds.
        let held = match &self.engine {
            ResidentEngine::Nano(pair) => pair.held_blocks(seat.index()),
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_) => 0,
            ResidentEngine::Dense(engine) => engine.held_blocks(seat),
            ResidentEngine::Mixed(engine) => engine.held_blocks(seat),
        };
        Ok((0, held as u64))
    }

    // ---- prefix transfer images (ABI 28 group 30, ADR-0054) -----------------------------------

    /// **The transfer image this model writes for a prefix of `positions` positions**, or `None` for
    /// a model whose prefixes do not transfer: the dense engine's key/value part on one card, or
    /// every card's key/value part and recurrent state for a model sharing with snapshots.
    pub(super) fn transfer_layout(
        &self,
        positions: usize,
    ) -> AmdPluginResult<Option<super::transfer_image::ImageLayout>> {
        use super::transfer_image::{CardLayout, ENGINE_DENSE, ENGINE_MIXED, ImageLayout};
        let block = crate::kernels::chunk::KV_BLOCK_POSITIONS;
        if positions == 0 || !positions.is_multiple_of(block) {
            return Ok(None);
        }
        let word = |value: usize| u32::try_from(value).ok();
        let card = |blocks: usize, (key, value, layers, state): (usize, usize, usize, usize)| {
            let kv = crate::kernels::transfer::kv_image_bytes(layers, blocks, (key, value)).ok()?;
            Some(CardLayout {
                kv_bytes: kv as u64,
                state_bytes: state as u64,
                key_block: word(key)?,
                value_block: word(value)?,
                layers: word(layers)?,
                ring: 0,
            })
        };
        let layout = match self.sharing() {
            None => None,
            Some(Sharing::Blocks) => match &self.engine {
                ResidentEngine::Whisper(_) => return Err(whisper_refused("prefix transfer image")),
                ResidentEngine::Vision(_) => return Err(vision_refused("prefix transfer image")),
                ResidentEngine::PostNorm(_) => {
                    return Err(post_norm_refused("prefix transfer image"));
                }
                ResidentEngine::Nano(_) => {
                    return Err(super::nano::nano_refused("prefix transfer image"));
                }
                // **one card's part, or every rank's of a tensor group** (ADR-0069 amendment of 2026-12-08, a group's
                // prefix image): a group's handle is every rank's blocks under one map, so its image is each rank's own
                // key/value bytes of those blocks, rank by rank, the lanes the map's (a pool of ring lanes: every lane's
                // blocks from its head, and the lanes named; ADR-0013 amendment of 2026-12-05)
                ResidentEngine::Dense(engine) => {
                    let mut cards = Vec::new();
                    for rank in self.cards() {
                        let ResidentEngine::Dense(rank) = rank else {
                            return Ok(None);
                        };
                        let (key, value, layers) = rank
                            .transfer_block_bytes()
                            .map_err(|error| device_refusal(&error))?;
                        let Some(card) =
                            card(rank.image_block_count(positions), (key, value, layers, 0))
                        else {
                            return Ok(None);
                        };
                        cards.push(card);
                    }
                    Some(ImageLayout {
                        engine: ENGINE_DENSE,
                        positions: positions as u64,
                        lanes: engine.image_lanes(positions),
                        cards,
                    })
                }
                ResidentEngine::Mixed(_) => None,
            },
            Some(Sharing::Snapshots) => {
                if let ResidentEngine::Nano(pair) = &self.engine {
                    return Ok(pair.image_layout(positions));
                }
                let mut cards = Vec::new();
                for engine in self.cards() {
                    let ResidentEngine::Mixed(engine) = engine else {
                        return Ok(None);
                    };
                    let shape = engine
                        .transfer_shape()
                        .map_err(|error| device_refusal(&error))?;
                    let Some(card) = card(positions / block, shape) else {
                        return Ok(None);
                    };
                    cards.push(card);
                }
                Some(ImageLayout {
                    engine: ENGINE_MIXED,
                    positions: positions as u64,
                    lanes: Vec::new(),
                    cards,
                })
            }
        };
        Ok(layout)
    }

    /// **`export_prefix`**: a query begins the handle's transfer image on every card and answers
    /// its length (0 a miss: a handle this model does not hold, one whose scope does not admit the
    /// asker, a count that is not the handle's, a model that does not transfer, banks the system
    /// refuses); a read copies one window out of the cards' banks and answers the image's length (0
    /// when no such export is in progress, or a spill moved one of the handle's blocks since). The
    /// export goes after the window that reaches its end, on the next query, or with the handle.
    pub fn export_prefix(
        &mut self,
        transfer: &tenta_device::plugin::repr::PrefixTransferRepr,
        destination: &mut [u8],
    ) -> AmdPluginResult<u64> {
        let share = &transfer.share;
        self.seat_of(share.slot)?;
        if transfer.image_bytes == 0 {
            self.release_staged();
            if !destination.is_empty() {
                return Err(AmdPluginRefusal::MalformedStepPayload(
                    "an export query writes no window",
                ));
            }
            return self.stage_export(share);
        }
        if !self.transfer.staged.as_ref().is_some_and(|staged| {
            staged.handle == share.handle && staged.image_bytes == transfer.image_bytes
        }) {
            return Ok(0);
        }
        // a frozen block spilled to the host store since the query is read where it lies no more
        self.rename_shared_blocks()?;
        let blocks_held = self
            .transfer
            .staged
            .as_ref()
            .zip(self.shares.get(&share.handle))
            .is_some_and(|(staged, held)| staged.blocks == held.blocks);
        if !blocks_held {
            self.release_export();
            return Ok(0);
        }
        let Some(staged) = self.transfer.staged.as_ref() else {
            return Ok(0);
        };
        let image_bytes = staged.image_bytes;
        let window_end = transfer
            .offset
            .checked_add(destination.len() as u64)
            .filter(|end| *end <= image_bytes)
            .ok_or(AmdPluginRefusal::MalformedStepPayload(
                "an export window past its image",
            ))?;
        let mut parts = Vec::with_capacity(staged.cards.len() + 1);
        parts.push(staged.header.len());
        parts.extend(staged.cards.iter().copied());
        let header = &staged.header;
        let mut engines: Vec<&mut ResidentEngine> = std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .collect();
        let read = super::transfer_image::copy_window(
            &parts,
            transfer.offset,
            destination,
            |part, at, into| match part {
                0 => {
                    into.copy_from_slice(header.get(at..at + into.len()).ok_or_else(|| {
                        std::io::Error::other("a window past the image's header")
                    })?);
                    Ok(())
                }
                card => match engines.get_mut(card - 1) {
                    Some(ResidentEngine::Whisper(_)) => Err(whisper_road("prefix transfer image")),
                    Some(ResidentEngine::Vision(_)) => Err(vision_road("prefix transfer image")),
                    Some(ResidentEngine::PostNorm(_)) => {
                        Err(post_norm_road("prefix transfer image"))
                    }
                    Some(ResidentEngine::Nano(_)) => {
                        Err(super::nano::nano_road("prefix transfer image"))
                    }
                    Some(ResidentEngine::Dense(engine)) => engine.read_export(at, into),
                    Some(ResidentEngine::Mixed(engine)) => engine.read_export(at, into),
                    None => Err(std::io::Error::other("a window past the image's cards")),
                },
            },
        );
        drop(engines);
        // **A window the banks cannot answer ends the export** (a copy that failed gives its card's
        // banks back): the host has no image, not a short one.
        if read.is_err() {
            self.release_export();
            return Ok(0);
        }
        if window_end == image_bytes {
            self.release_export();
        }
        Ok(image_bytes)
    }

    /// The query half of [`Self::export_prefix`]: every card begins its part through its banks,
    /// the copy engine filling the first two at once.
    fn stage_export(
        &mut self,
        share: &tenta_device::plugin::repr::PrefixShareRepr,
    ) -> AmdPluginResult<u64> {
        self.rename_shared_blocks()?;
        let asking = (share.owner_tenant, share.owner_context);
        let Some(held) = self.shares.get(&share.handle).cloned() else {
            return Ok(0);
        };
        if !tenta_device::plugin::repr::PrefixShareRepr::scope_admits(
            held.scope, held.owner, asking,
        ) || held.positions != share.positions
        {
            return Ok(0);
        }
        let Ok(positions) = usize::try_from(held.positions) else {
            return Ok(0);
        };
        let Some(mut layout) = self.transfer_layout(positions)? else {
            return Ok(0);
        };
        self.admit_unfenced()?;
        // (NemoChonk Nano's cards hold no banks: the image is asked for its length, and moves straight to the host's
        // regions, group 44; a window asked of it here finds no export and is a miss)
        if matches!(self.engine, ResidentEngine::Nano(_)) {
            return Ok(layout.image_bytes().filter(|_| held.snapshot).unwrap_or(0));
        }
        let mut cards = Vec::with_capacity(layout.cards.len());
        let mut failed = None;
        match self.sharing() {
            Some(Sharing::Blocks) => {
                let Some(ranks) = self.dense_ranks() else {
                    return Ok(0);
                };
                // every rank begins its part of the handle's blocks through its own banks, and its drafter's part of the
                // handle where it holds one (ADR-0054 amendment of 2026-12-11)
                for (rank, card) in ranks.into_iter().zip(layout.cards.iter_mut()) {
                    (card.state_bytes, card.ring) = rank.drafter_part(share.handle);
                    match rank.export_blocks(&held.blocks, share.handle) {
                        Ok(bytes) => cards.push(bytes),
                        Err(error) => {
                            failed = Some(error);
                            break;
                        }
                    }
                }
            }
            Some(Sharing::Snapshots) if held.snapshot => {
                let Some(engines) = self.snapshot_engines() else {
                    return Ok(0);
                };
                for (engine, card) in engines.into_iter().zip(layout.cards.iter_mut()) {
                    // The drafter positions this card's page carries, for the header (ADR-0053
                    // amendment of 2026-10-25); zero on a card with no drafter.
                    card.ring = u32::try_from(engine.snapshot_ring(share.handle)).unwrap_or(0);
                    // the shared drafter's window past the page, where the handle keeps one (ADR-0054 amendment of
                    // 2026-12-11)
                    let (bytes, positions) = engine.shared_drafter_part(share.handle);
                    if positions > 0 {
                        card.state_bytes += bytes;
                        card.ring = positions;
                    }
                    match engine.export_handle(&held.blocks, share.handle) {
                        Ok(bytes) => cards.push(bytes),
                        Err(error) => {
                            failed = Some(error);
                            break;
                        }
                    }
                }
            }
            _ => return Ok(0),
        }
        // **An export that could not begin is a miss, never a refusal** (critic H1): it reads a
        // frozen handle and moves nothing, so a plan the engine refuses or banks the host's memory
        // refuses leave the handle exactly as it was, and the host drops it as it would without a
        // tier.
        if let Some(error) = failed {
            // the miss is named, as a seat image's range miss is
            eprintln!(
                "tenta-backend-amd prefix-export miss handle={}: {error}",
                share.handle
            );
            self.release_export();
            return Ok(0);
        }
        let Some(image_bytes) = layout.image_bytes() else {
            self.release_export();
            return Ok(0);
        };
        if cards.len() != layout.cards.len()
            || cards
                .iter()
                .zip(&layout.cards)
                .any(|(staged, card)| *staged as u64 != card.bytes())
        {
            self.release_export();
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a card staged other bytes than its part of the image",
            ));
        }
        self.transfer.staged = Some(StagedExport {
            handle: share.handle,
            image_bytes,
            header: layout.header(),
            cards,
            blocks: held.blocks,
        });
        Ok(image_bytes)
    }

    /// **Forgets the export the last group 30 query began through the cards' banks, without
    /// waiting its fills** (a move straight to a region replaces it, ABI 54 group 44).
    pub(super) fn transfer_forget_staged(&mut self) {
        self.transfer.staged = None;
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            match engine {
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_) => {}
                ResidentEngine::Dense(engine) => engine.card_transfer().forget_export(),
                ResidentEngine::Mixed(engine) => engine.card_transfer().forget_export(),
            }
        }
    }

    /// The seat a windowed import (group 30) is receiving into, if one is.
    pub(super) fn transfer_receiving_slot(&self) -> Option<u32> {
        self.transfer
            .receiving
            .as_ref()
            .map(|pending| pending.windows.key.0)
    }

    /// **Ends the export in progress on every card**, and forgets it.
    fn release_export(&mut self) {
        self.transfer.staged = None;
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            match engine {
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_) => {}
                ResidentEngine::Dense(engine) => engine.end_export(),
                ResidentEngine::Mixed(engine) => engine.end_export(),
            }
        }
    }

    /// **Ends every transfer in progress on every card**: the export is forgotten, and an import
    /// that mapped its seat gives the seat back to nothing on every card, its copies waited first.
    fn release_staged(&mut self) {
        self.transfer.staged = None;
        let receiving = self.transfer.receiving.take();
        self.end_card_transfers();
        if let Some(pending) = receiving.filter(|pending| pending.mapped) {
            self.release_import_seat(pending.windows.key.0);
        }
        // an import's state page went back to the store as a spare: the store keeps what its
        // budget holds
        self.trim_snapshot_spares();
    }

    /// **Ends the transfer in progress on every card**, its copies waited first; the banks stay.
    fn end_card_transfers(&mut self) {
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            match engine {
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_) => {}
                ResidentEngine::Dense(engine) => engine.end_transfer(),
                ResidentEngine::Mixed(engine) => engine.end_transfer(),
            }
        }
    }

    /// **Gives the seat an unsettled import mapped back to nothing on every card**, after every
    /// card's copies in flight are waited (so no drain lands in a block going back to the pool). A
    /// card that cannot give it back no longer holds the state the others do: the model is fenced
    /// by name.
    pub(super) fn release_import_seat(&mut self, slot: u32) {
        self.end_card_transfers();
        self.give_import_seat_back(slot);
    }

    /// **Gives an import's seat back to nothing on every card**, the copies that wrote it waited
    /// already (a windowed import's by [`Self::release_import_seat`], a job's by its collect, ABI
    /// 54). A card that cannot give it back fences the model by name.
    pub(super) fn give_import_seat_back(&mut self, slot: u32) {
        // **A copy queue lost without a certain retirement may still write the seat's blocks**
        // (ADR-0032, A0's open L3): they stay the seat's, charged and out of reuse, and the model is
        // fenced by name
        if self.transfer_uncertain() {
            self.fenced = Some(format!(
                "an import's seat {slot} keeps its blocks: a copy queue that wrote them was lost \
                 without a certain retirement"
            ));
            return;
        }
        let Ok(seat) = self.seat_of(slot) else {
            return;
        };
        if self.sharing() == Some(Sharing::Blocks) && self.select(slot).is_err() {
            self.fenced = Some(format!("an import's seat {slot} could not be selected"));
            return;
        }
        let mut failed = None;
        for (card, engine) in std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .enumerate()
        {
            let released = match engine {
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_) => Ok(0),
                ResidentEngine::Nano(pair) => pair
                    .empty(seat.index())
                    .map_err(|refusal| io::Error::other(refusal.to_string())),
                ResidentEngine::Dense(engine) => engine.truncate_sequence(seat, 0),
                ResidentEngine::Mixed(engine) => engine.truncate_sequence(seat, 0),
            };
            if let Err(error) = released {
                failed.get_or_insert(format!(
                    "card {card} could not give an import's seat {slot} back: {error}"
                ));
            }
        }
        if let Some(cause) = failed {
            self.fenced = Some(cause);
            return;
        }
        // the seat's blocks gone, its tail is the card's other workspaces' (A12), as after a release
        self.trim_shared_tails();
    }

    /// **The image the export of `handle` writes, read by the copy program on every card** (the
    /// export before the banks): the card tests' reference that the banks' image is the same bytes.
    #[cfg(test)]
    pub(crate) fn reference_image(&mut self, handle: u64) -> std::io::Result<Vec<u8>> {
        let refused = |why: &str| std::io::Error::other(why.to_owned());
        self.rename_shared_blocks()
            .map_err(|_| refused("the blocks could not be renamed"))?;
        let held = self
            .shares
            .get(&handle)
            .cloned()
            .ok_or_else(|| refused("no such handle"))?;
        let positions = usize::try_from(held.positions).map_err(std::io::Error::other)?;
        let mut layout = self
            .transfer_layout(positions)
            .map_err(|_| refused("no layout"))?
            .ok_or_else(|| refused("a model that does not transfer"))?;
        let engines = self
            .snapshot_engines()
            .ok_or_else(|| refused("not the mixed engine"))?;
        let mut parts = Vec::new();
        for (engine, card) in engines.into_iter().zip(layout.cards.iter_mut()) {
            card.ring = u32::try_from(engine.snapshot_ring(handle)).unwrap_or(0);
            parts.push(engine.reference_export_part(&held.blocks, handle)?);
        }
        let mut image = layout.header();
        for part in parts {
            image.extend(part);
        }
        Ok(image)
    }

    /// **Every card's mixed engine**, in rank order, or `None` when a card's engine is not one.
    pub(super) fn snapshot_engines(
        &mut self,
    ) -> Option<Vec<&mut crate::kernels::schedule::ScheduleEngine>> {
        std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .map(|engine| match engine {
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_) => None,
                ResidentEngine::Mixed(engine) => Some(engine.as_mut()),
                ResidentEngine::Dense(_) => None,
            })
            .collect()
    }

    /// **`import_prefix`**: one window, in order, of an image for an empty seat. The first window
    /// maps the seat on every card (every card admitting its part first) and begins its import; each
    /// window is written into the cards' banks, which the copy engine drains into the seat's blocks
    /// bank by bank. Every window but the one reaching the image's end answers 0; that one answers
    /// `positions` (the seat stands there as after an attach, its blocks its own) or 0 — an image
    /// that is not this model's for those positions, or no room, a miss with the seat holding
    /// nothing. A seat holding positions, or a window out of order, is refused.
    ///
    /// **Beside the answer the group 39 record a miss leaves on the model's device**, at the window
    /// that answers it (the completing one): its reason, decided at the first window or at a window
    /// the banks could not take ([`super::import_miss`]: a room miss names `bytes_short`); a window
    /// that does not complete the image, and one that lands, leave none.
    pub fn import_prefix(
        &mut self,
        transfer: &tenta_device::plugin::repr::PrefixTransferRepr,
        source: &[u8],
    ) -> AmdPluginResult<(u64, Option<AmdPluginRefusal>)> {
        self.drop_prompt_cut(transfer.share.slot);
        let answered = self.import_window(transfer, source);
        // **A refused window ends the import** (review L6): its copies waited and the seat it
        // mapped given back, so no later word finds a pending import naming a seat that is another
        // request's by then
        if answered.is_err() && self.transfer.receiving.is_some() {
            self.release_staged();
        }
        answered
    }

    /// **An import in progress into `slot` ends** when the seat is released, retired or cut: its
    /// copies waited and whatever it mapped given back, before the word acts on the seat.
    fn abandon_import_of(&mut self, slot: u32) {
        if self
            .transfer
            .receiving
            .as_ref()
            .is_some_and(|pending| pending.windows.key.0 == slot)
        {
            self.release_staged();
        }
    }

    /// One window of [`Self::import_prefix`].
    fn import_window(
        &mut self,
        transfer: &tenta_device::plugin::repr::PrefixTransferRepr,
        source: &[u8],
    ) -> AmdPluginResult<(u64, Option<AmdPluginRefusal>)> {
        let share = &transfer.share;
        let seat = self.seat_of(share.slot)?;
        self.admit_not_pending(share.slot)?;
        self.ensure_seat(share.slot)?;
        if transfer.offset == 0 {
            self.release_staged();
            let (layout, miss) =
                match self.begin_import(seat, share, transfer.image_bytes, source)? {
                    Ok(layout) => (Some(layout), None),
                    Err(miss) => (None, Some(miss)),
                };
            self.transfer.receiving = Some(PendingImport {
                windows: tenta_pool_runtime::transfer::ImportWindows::open(
                    (share.slot, share.positions),
                    transfer.image_bytes,
                ),
                mapped: layout.is_some(),
                layout,
                miss,
            });
        }
        let in_order = self.transfer.receiving.as_ref().is_some_and(|pending| {
            pending.windows.follows(
                &(share.slot, share.positions),
                transfer.image_bytes,
                transfer.offset,
                source.len() as u64,
            )
        });
        if !in_order {
            // Nothing half-received is kept past a refusal (critic L): a seat it mapped goes back.
            self.release_staged();
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "an import window out of order or past its image",
            ));
        }
        let (layout, offset) = match self.transfer.receiving.as_mut() {
            Some(pending) => {
                let offset = pending.windows.received;
                pending.windows.received += source.len() as u64;
                (pending.layout.clone(), offset)
            }
            None => return Ok((0, None)),
        };
        // A window the banks cannot take turns the import into a miss; its later windows are
        // still taken in order, and the seat goes back at the end.
        if let Some(layout) = &layout
            && let Err(error) = self.write_import_window(layout, offset, source)
            && let Some(pending) = self.transfer.receiving.as_mut()
        {
            pending.layout = None;
            pending.miss = Some(super::import_miss::card_refused(
                &format!("the window at {offset} into its banks"),
                &error,
            ));
        }
        let complete = self
            .transfer
            .receiving
            .as_ref()
            .is_some_and(|pending| pending.windows.complete());
        if !complete {
            return Ok((0, None));
        }
        let Some(pending) = self.transfer.receiving.take() else {
            return Ok((0, None));
        };
        let answered = self.finish_import(seat, &pending);
        self.release_staged();
        answered
    }

    /// **The first window of an import**: its header must be this model's layout for the
    /// positions named and the image exactly that long, the seat must hold nothing on any card
    /// (`INVALID`), and every card maps the seat and begins its part's import; otherwise the import
    /// answers a miss when it completes (`Err`, the miss's group 39 record), the seat holding
    /// nothing.
    fn begin_import(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        share: &tenta_device::plugin::repr::PrefixShareRepr,
        image_bytes: u64,
        first: &[u8],
    ) -> AmdPluginResult<Result<super::transfer_image::ImageLayout, AmdPluginRefusal>> {
        use super::import_miss;
        let held = self.cards().any(|engine| match engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => false,
            ResidentEngine::Dense(engine) => engine.held_blocks(seat) != 0,
            ResidentEngine::Mixed(engine) => engine.held_blocks(seat) != 0,
        });
        if held {
            return Err(import_miss::seat_held(
                "an image is imported into a seat that holds positions",
            ));
        }
        let Ok(positions) = usize::try_from(share.positions) else {
            return Ok(Err(import_miss::no_layout(share.positions)));
        };
        let Some(expected) = self.transfer_layout(positions)? else {
            return Ok(Err(import_miss::no_layout(share.positions)));
        };
        // The header must be this model's for these positions in every word but the drafter
        // positions each card's part carries, which the image states and each card bounds at its
        // admission (ADR-0053 amendment of 2026-10-25).
        // (a dense card's state part is its drafter's, admitted beside a model that writes none: ADR-0054 amendment of
        // 2026-12-11)
        let Some(parsed) = super::transfer_image::ImageLayout::parse_header(first)
            .filter(|parsed| parsed.admits(&expected))
        else {
            return Ok(Err(import_miss::header(share.positions)));
        };
        if parsed.image_bytes() != Some(image_bytes) {
            return Ok(Err(import_miss::length(
                image_bytes,
                expected.image_bytes(),
                share.positions,
            )));
        }
        self.admit_unfenced()?;
        match self.sharing() {
            Some(Sharing::Blocks) => {
                self.select(share.slot)?;
                let Some(engine) = self.sharing_engine() else {
                    return Ok(Err(import_miss::no_sharing()));
                };
                // **an image the pool can never hold is a miss no room cures** (code `OTHER`)
                if let Some(never) = import_miss::never_fits_on(
                    "group-30",
                    [engine.import_fit(positions / crate::kernels::chunk::KV_BLOCK_POSITIONS)],
                ) {
                    return Ok(Err(never));
                }
                // a queue or pages the system refuses are a miss with nothing claimed
                if let Err(error) = engine.prepare_transfer() {
                    return Ok(Err(import_miss::card_refused(
                        "the import's queue or pages",
                        &error,
                    )));
                }
                let pool = engine.kv_pool();
                let block_bytes = pool.bytes() / (pool.blocks().max(1) as u64);
                let part = parsed
                    .cards
                    .first()
                    .and_then(|card| usize::try_from(card.bytes()).ok())
                    .unwrap_or(0);
                if let Err(error) = engine.map_import(positions, part) {
                    // The seat goes back to nothing: whatever the claim mapped is returned (the drafter's context an
                    // image's part gave it too). A card that cannot give it back no longer holds a state anyone knows:
                    // fenced by name.
                    engine.end_transfer();
                    if let Some(drafter) = engine
                        .gemma4_program_mut()
                        .and_then(crate::kernels::gemma4::Gemma4Engine::dflash_mut)
                    {
                        drafter.release(seat.index());
                    }
                    if let Err(released) = engine.truncate_sequence(seat, 0) {
                        let cause = format!(
                            "an import's seat {} could not be given back: {released}",
                            share.slot
                        );
                        self.fenced = Some(cause.clone());
                        return Err(AmdPluginRefusal::SpannedModelFenced(cause));
                    }
                    // **a pool with no blocks for the image is a room miss** (its bytes named, the
                    // host keeps the entry); any other refusal of the claim no room cures
                    let room = error.get_ref().is_some_and(|inner| {
                        matches!(
                            inner.downcast_ref::<tenta_cache::CapacityRefusal>(),
                            Some(tenta_cache::CapacityRefusal::PoolExhausted { .. })
                        )
                    });
                    return match error.kind() {
                        _ if room => Ok(Err(import_miss::card_room(
                            positions / crate::kernels::chunk::KV_BLOCK_POSITIONS,
                            dense_bytes_short(block_bytes, &error),
                        ))),
                        std::io::ErrorKind::OutOfMemory | std::io::ErrorKind::InvalidInput => {
                            Ok(Err(import_miss::card_refused("the seat's map", &error)))
                        }
                        _ if error
                            .get_ref()
                            .is_some_and(|inner| inner.is::<tenta_cache::CapacityRefusal>()) =>
                        {
                            Ok(Err(import_miss::card_refused("the seat's map", &error)))
                        }
                        _ => Err(device_refusal(&error)),
                    };
                }
            }
            Some(Sharing::Snapshots) => {
                let Some(mut engines) = self.snapshot_engines() else {
                    return Ok(Err(import_miss::no_sharing()));
                };
                // **an image the cards cannot place now is a miss on group 30** (its host makes a cold
                // run of it, as it does of every other room refusal here); nothing is mapped
                // group 30 is synchronous: its import lands the idle seats' spills in its word
                match split_import(&mut engines, seat, positions, true) {
                    Ok(()) => {}
                    // an image the model can never hold is a miss too, its record `other`
                    Err(never @ AmdPluginRefusal::ImportNeverFits(_)) => return Ok(Err(never)),
                    Err(AmdPluginRefusal::ImportRoomShort(why)) => {
                        eprintln!("tenta-backend-amd import_room_short road=group-30 {why}");
                        return Ok(Err(AmdPluginRefusal::ImportRoomShort(why)));
                    }
                    Err(refusal) => return Err(refusal),
                }
                let roads = vec![super::transfer_image::ImportRoad::Banks; engines.len()];
                let across = super::transfer_image::import_across(
                    &mut engines,
                    seat,
                    positions,
                    &parsed,
                    &roads,
                );
                drop(engines);
                // a first card's room short is a room miss on group 30 too (named, `bytes_short`)
                if let Err(miss) = self.settle_import_across(across)? {
                    return Ok(Err(miss));
                }
            }
            None => return Ok(Err(import_miss::no_sharing())),
        }
        Ok(Ok(parsed))
    }

    /// Writes one import window into the cards' banks (the header part is skipped: it was
    /// checked at the first window).
    fn write_import_window(
        &mut self,
        layout: &super::transfer_image::ImageLayout,
        offset: u64,
        source: &[u8],
    ) -> std::io::Result<()> {
        let mut parts = Vec::with_capacity(layout.cards.len() + 1);
        parts.push(layout.header_bytes());
        for card in &layout.cards {
            parts.push(usize::try_from(card.bytes()).map_err(std::io::Error::other)?);
        }
        let mut engines: Vec<&mut ResidentEngine> = std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .collect();
        super::transfer_image::write_window(&parts, offset, source, |part, at, from| {
            if part == 0 {
                return Ok(());
            }
            match engines.get_mut(part - 1) {
                Some(ResidentEngine::Whisper(_)) => Err(whisper_road("prefix transfer image")),
                Some(ResidentEngine::Vision(_)) => Err(vision_road("prefix transfer image")),
                Some(ResidentEngine::PostNorm(_)) => Err(post_norm_road("prefix transfer image")),
                Some(ResidentEngine::Nano(_)) => {
                    Err(super::nano::nano_road("prefix transfer image"))
                }
                Some(ResidentEngine::Dense(engine)) => engine.write_import(at, from),
                Some(ResidentEngine::Mixed(engine)) => engine.write_import(at, from),
                None => Err(std::io::Error::other("a window past the image's cards")),
            }
        })
    }

    /// **The completing window of an import**: an image that will not land is a miss, the seat
    /// it mapped given back; otherwise every card waits its last copies and (the mixed engine)
    /// copies the state part into the seat. A card that cannot settle gives the seat back on
    /// every card and the import is a miss.
    fn finish_import(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        pending: &PendingImport,
    ) -> AmdPluginResult<(u64, Option<AmdPluginRefusal>)> {
        let Some(layout) = pending.layout.as_ref() else {
            if pending.mapped {
                self.release_import_seat(pending.windows.key.0);
            }
            return Ok((
                0,
                Some(
                    pending
                        .miss
                        .clone()
                        .unwrap_or_else(|| super::import_miss::header(pending.windows.key.1)),
                ),
            ));
        };
        let mut settled = Ok(());
        // the drafter positions a card's part carries were bounded at its admission and landed
        // with its state part
        for engine in std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .take(layout.cards.len())
        {
            settled = match engine {
                ResidentEngine::Whisper(_) => Err(whisper_road("prefix transfer image")),
                ResidentEngine::Vision(_) => Err(vision_road("prefix transfer image")),
                ResidentEngine::PostNorm(_) => Err(post_norm_road("prefix transfer image")),
                ResidentEngine::Nano(_) => Err(super::nano::nano_road("prefix transfer image")),
                ResidentEngine::Dense(engine) => engine.settle_import(),
                ResidentEngine::Mixed(engine) => engine.settle_import(seat),
            };
            if settled.is_err() {
                break;
            }
        }
        if let Err(error) = settled {
            self.release_staged();
            self.release_import_seat(pending.windows.key.0);
            self.admit_unfenced()?;
            return Ok((
                0,
                Some(super::import_miss::card_refused(
                    "the import's settling",
                    &error,
                )),
            ));
        }
        self.mark_written(pending.windows.key.0 as usize, Some(pending.windows.key.1));
        Ok((pending.windows.key.1, None))
    }

    // ---- recurrent snapshots (ABI 27 group 29, ADR-0053) --------------------------------------

    /// **`set_snapshot_budget`**: the host bytes the snapshot store may hold; zero switches it off.
    /// Refused `BUSY` while any handle holds a page. Spare pages beyond what the budget holds are
    /// released on every card.
    pub fn set_snapshot_budget(&mut self, bytes: u64) -> AmdPluginResult<()> {
        admit_snapshot_budget(self.snapshots_held())?;
        self.snapshot_budget = bytes;
        self.trim_snapshot_spares();
        let pages = self.snapshot_store()?.pages;
        if let ResidentEngine::Nano(pair) = &mut self.engine {
            pair.keep_in_pass(bytes > 0)
                .map_err(|error| device_refusal(&error))?;
            pair.fill_spare_pages(usize::try_from(pages).unwrap_or(0));
        }
        Ok(())
    }

    /// **`get_snapshot_store`**: one snapshot's host bytes summed over every card, the pages the
    /// budget holds, the pages live handles hold, the grid a snapshot stands on and where pages
    /// live. A model that takes no snapshot answers no pages.
    pub fn snapshot_store(&self) -> AmdPluginResult<tenta_device::plugin::repr::SnapshotStoreRepr> {
        use tenta_device::plugin::repr::SnapshotStoreRepr;
        let page = self.snapshot_page_bytes();
        let (grid, flags) = match &self.engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Dense(_) => (crate::kernels::chunk::KV_BLOCK_POSITIONS, 0),
            ResidentEngine::Mixed(engine) => (engine.snapshot_grid(), 0),
            // the exact products keep nothing inside a block that the host leads: such a handle is a miss there
            ResidentEngine::Nano(_) => {
                let flags = SnapshotStoreRepr::FLAG_STANDING_CUT_EXACT
                    | SnapshotStoreRepr::FLAG_IN_PASS_SNAPSHOTS;
                (super::nano::SNAPSHOT_GRID, flags)
            }
        };
        Ok(SnapshotStoreRepr {
            struct_size: std::mem::size_of::<SnapshotStoreRepr>(),
            page_bytes: page.unwrap_or(0),
            pages: page.map_or(0, |page| self.snapshot_budget / page),
            held: self.snapshots_held() as u64,
            grid_positions: (grid.max(1)) as u64,
            residence: SnapshotStoreRepr::RESIDENCE_HOST,
            flags,
        })
    }

    /// The dense engine, or `None` when this model's engine holds no prefix store.
    ///
    /// Every prefix operation answers a **miss** on the mixed engine rather than a refusal: a store
    /// that is not there kept nothing, which is what the caller acts on. Turning these into errors
    /// broke a run with prefix sharing on once, because the caller took the error rather than
    /// prefilling.
    fn prefix_store(&mut self) -> Option<&mut NativePrefillEngine> {
        // A spanned model keeps no prefix store in this build: every prefix word is a miss.
        if self.spanned() {
            return None;
        }
        match &mut self.engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => None,
            ResidentEngine::Dense(engine) => Some(engine),
            ResidentEngine::Mixed(_) => None,
        }
    }

    /// **Every card's mixed engine as a [`SeatCard`]**, in rank order, for a model whose seats
    /// cannot rewind and whose seats are parked whole (ADR-0055, group 16 on such a seat): one card,
    /// or every rank of an in-process tensor group. `None` — every park a miss — for a member of a
    /// group across processes, a pipeline-spanned model, a dense card and a model whose seats
    /// rewind (the dense store's road).
    fn seat_cards(&mut self) -> Option<Vec<&mut dyn SeatCard>> {
        if self.member.is_some() || self.shape.rewinds() || (self.spanned() && !self.tensor) {
            return None;
        }
        std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .map(|engine| match engine {
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_) => None,
                ResidentEngine::Nano(pair) => Some(pair.as_mut() as &mut dyn SeatCard),
                ResidentEngine::Mixed(engine) => Some(engine.as_mut() as &mut dyn SeatCard),
                ResidentEngine::Dense(_) => None,
            })
            .collect()
    }

    /// Whether this model's seats are parked whole on its mixed engines rather than through the
    /// dense prefix store.
    fn parks_whole_seats(&self) -> bool {
        !self.shape.rewinds()
            && matches!(
                self.engine,
                ResidentEngine::Mixed(_) | ResidentEngine::Nano(_)
            )
    }

    /// Selects the seat the prefix operations act on.
    pub(super) fn select(&mut self, slot: u32) -> AmdPluginResult<()> {
        let seat = self.seat_of(slot)?;
        match &mut self.engine {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => Ok(()),
            ResidentEngine::Dense(engine) => engine.set_sequence(seat),
            ResidentEngine::Mixed(engine) => engine.select_seat(seat),
        }
        .map_err(|error| device_refusal(&error))
    }

    /// **Parks the prefix of the seat `slot` names.** The seat is selected here, explicitly: the
    /// engine captures "the selected seat", and without this it captured whichever seat the last
    /// step happened to leave selected.
    pub fn park_prefix(&mut self, slot: u32, positions: u64, handle: u64) -> AmdPluginResult<bool> {
        self.drop_prompt_cut(slot);
        self.admit_not_pending(slot)?;
        self.seat_of(slot)?;
        let Ok(positions) = usize::try_from(positions) else {
            return Ok(false);
        };
        // **A seat that cannot rewind is parked whole** (ADR-0055): its blocks and its recurrent
        // state at exactly `positions`, on every card, only while it stands exactly there; any
        // other count is the existing miss.
        if self.parks_whole_seats() {
            let seat = self.seat_of(slot)?;
            self.admit_unfenced()?;
            let Some(mut cards) = self.seat_cards() else {
                return Ok(false);
            };
            let across = park_across(&mut cards, seat, positions, handle);
            drop(cards);
            return Ok(self.settle_across(across)?.is_some());
        }
        if self.prefix_store().is_none() {
            return Ok(false);
        }
        self.select(slot)?;
        let Some(engine) = self.prefix_store() else {
            return Ok(false);
        };
        // A copy the engine refuses before it submits (its own input check) is not a lost device.
        engine
            .park_prefix(positions, handle)
            .map_err(|error| prefix_bytes_refusal(&error))
    }

    /// Brings a parked prefix back into the seat `slot` names.
    pub fn unpark_prefix(&mut self, slot: u32, handle: u64) -> AmdPluginResult<u64> {
        self.admit_not_pending(slot)?;
        self.ensure_seat(slot)?;
        // A prefix word moves positions this layer does not count.
        self.mark_written(slot as usize, None);
        self.seat_of(slot)?;
        // **A parked whole seat comes back only into an empty seat**, which then stands exactly
        // where it stood (ADR-0055); a seat that holds anything is refused, a handle no card holds
        // is a miss.
        if self.parks_whole_seats() {
            let seat = self.seat_of(slot)?;
            self.admit_unfenced()?;
            // (a tensor group's ranks back one map, all or none: ADR-0069 slice 2b-6)
            let held = {
                let mut ranks: Vec<&mut ScheduleEngine> = self.mixed_cards_mut().collect();
                crate::kernels::schedule::hold_group_map(&mut ranks)
            };
            let Some(mut cards) = self.seat_cards() else {
                let mut ranks: Vec<&mut ScheduleEngine> = self.mixed_cards_mut().collect();
                crate::kernels::schedule::settle_group_map(&mut ranks, held)
                    .map_err(|error| prefix_bytes_refusal(&error))?;
                return Ok(0);
            };
            let across = unpark_across(&mut cards, seat, handle);
            drop(cards);
            {
                let mut ranks: Vec<&mut ScheduleEngine> = self.mixed_cards_mut().collect();
                crate::kernels::schedule::settle_group_map(&mut ranks, held)
                    .map_err(|error| prefix_bytes_refusal(&error))?;
            }
            // **A first card that refused gave its seat back to nothing**: the request fails, the
            // model does not (review M1). Only a later card's failure fences.
            let across = match across {
                Across::Refused(error) => return Err(prefix_bytes_refusal(&error)),
                across => across,
            };
            let Some(positions) = self.settle_across(across)? else {
                return Ok(0);
            };
            self.mark_written(slot as usize, Some(positions as u64));
            return Ok(positions as u64);
        }
        if self.prefix_store().is_none() {
            return Ok(0);
        }
        self.select(slot)?;
        let Some(engine) = self.prefix_store() else {
            return Ok(0);
        };
        // A copy the engine refuses before it submits (its own input check) is not a lost device.
        engine
            .unpark_prefix(handle)
            .map(|positions| positions.unwrap_or(0) as u64)
            .map_err(|error| prefix_bytes_refusal(&error))
    }

    /// Forgets one parked prefix. The store is the workspace's; `slot` is admitted and not used.
    pub fn drop_parked_prefix(&mut self, slot: u32, handle: u64) -> AmdPluginResult<bool> {
        self.seat_of(slot)?;
        if self.parks_whole_seats() {
            return Ok(self
                .seat_cards()
                .is_some_and(|mut cards| drop_parked_across(&mut cards, handle)));
        }
        Ok(self
            .prefix_store()
            .is_some_and(|engine| engine.drop_parked_prefix(handle)))
    }

    /// Reads a parked prefix into `destination`. The store is the workspace's; `slot` is admitted
    /// and not used.
    ///
    /// The prefix is checked against the destination **before** a byte is written: a buffer
    /// shorter than the prefix is refused by name and is never a truncated read.
    pub fn read_parked_prefix(
        &mut self,
        slot: u32,
        handle: u64,
        destination: &mut [u8],
    ) -> AmdPluginResult<u64> {
        self.seat_of(slot)?;
        let Some(engine) = self.prefix_store() else {
            return Ok(0);
        };
        let Some((positions, bytes)) = engine
            .read_parked_prefix(handle)
            .map_err(|error| device_refusal(&error))?
        else {
            return Ok(0);
        };
        let Some(window) = destination.get_mut(..bytes.len()) else {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a parked prefix buffer shorter than the prefix",
            ));
        };
        window.copy_from_slice(&bytes);
        Ok(positions as u64)
    }

    /// Puts a prefix from a tier below into the store. `slot` is admitted and not used.
    pub fn admit_parked_prefix(
        &mut self,
        slot: u32,
        handle: u64,
        positions: u64,
        bytes: &[u8],
    ) -> AmdPluginResult<bool> {
        self.seat_of(slot)?;
        self.admit_not_pending(slot)?;
        let Ok(positions) = usize::try_from(positions) else {
            return Ok(false);
        };
        let Some(engine) = self.prefix_store() else {
            return Ok(false);
        };
        engine
            .admit_parked_prefix(handle, positions, bytes)
            .map_err(|error| prefix_bytes_refusal(&error))
    }

    /// Writes prefix bytes straight into the seat `slot` names.
    pub fn restore_prefix_bytes(
        &mut self,
        slot: u32,
        positions: u64,
        bytes: &[u8],
    ) -> AmdPluginResult<bool> {
        self.seat_of(slot)?;
        self.admit_not_pending(slot)?;
        self.ensure_seat(slot)?;
        // A prefix word moves positions this layer does not count.
        self.mark_written(slot as usize, None);
        let Ok(count) = usize::try_from(positions) else {
            return Ok(false);
        };
        if self.prefix_store().is_none() {
            return Ok(false);
        }
        self.select(slot)?;
        let Some(engine) = self.prefix_store() else {
            return Ok(false);
        };
        engine
            .restore_prefix_bytes(count, bytes)
            .map_err(|error| prefix_bytes_refusal(&error))?;
        Ok(true)
    }

    /// ADR-0010's graft.
    ///
    /// **Not implemented by this backend, and that is a declared miss rather than a refusal.** The
    /// keys of a span computed at another position have to be rotated through the distance before
    /// they are admissible, and no kernel reachable from this plugin does it; answering `false`
    /// blends nothing and writes nothing, which is the only safe answer a backend without the
    /// rotation can give, and the caller prefills instead. The seat is still admitted, so a slot
    /// outside the workspace is refused here as it is everywhere else.
    pub fn graft_prefix_bytes(
        &mut self,
        slot: u32,
        _at: u64,
        _was_at: u64,
        _positions: u64,
        _bytes: &[u8],
    ) -> AmdPluginResult<bool> {
        self.seat_of(slot)?;
        self.admit_not_pending(slot)?;
        // A prefix word moves positions this layer does not count.
        self.mark_written(slot as usize, None);
        Ok(false)
    }

    /// **The longest input `encode` takes on this model**, zero for no bound: the seat's window,
    /// held to one pass for a bidirectional encoder (TF-P02-079 Nemotron), which reads each input
    /// whole — a pass as wide as the window's power of two up to 8192 rows, cut once at the load
    /// (`kernels::schedule::pass_tokens`). What the C entry compares every input against before a
    /// token is copied.
    #[must_use]
    pub fn encode_window(&self) -> u64 {
        let limit = match &self.engine {
            ResidentEngine::Whisper(_) | ResidentEngine::Vision(_) | ResidentEngine::Nano(_) => {
                None
            }
            ResidentEngine::PostNorm(engine) => Some(engine.window()),
            ResidentEngine::Mixed(engine) => engine.encode_limit(),
            ResidentEngine::Dense(_) => None,
        };
        encode_window_of(limit, self.window)
    }

    /// **Whether this model lays out the first position** (ABI 68): the post-norm encoder alone.
    #[must_use]
    pub fn encode_answers_first(&self) -> bool {
        matches!(self.engine, ResidentEngine::PostNorm(_))
    }

    /// **The post-norm encoder's encode word** (profile kind 15): the inputs packed in their order
    /// into passes on the card, each its first (ABI 68) or its last hidden row answered; a mean and selected logits are
    /// refused by name before anything runs. Every answer is computed before any destination is
    /// written; the seat holds nothing before or after.
    fn encode_post_norm(
        &mut self,
        inputs: &[EncodeRequest],
        outputs: &mut [&mut [f32]],
    ) -> AmdPluginResult<usize> {
        use crate::kernels::post_norm::PostNormRow;
        if inputs.iter().any(|input| input.mean) {
            return Err(post_norm_refused("mean-pooled encode in this slice"));
        }
        let ResidentEngine::PostNorm(engine) = &self.engine else {
            return Err(AmdPluginRefusal::NoResidentModel("not a post-norm encoder"));
        };
        let (hidden, vocabulary) = (engine.shape().hidden, engine.shape().vocabulary);
        let widths: Vec<usize> = outputs.iter().map(|output| output.len()).collect();
        admit_encode_inputs(inputs, &widths, hidden, vocabulary, self.encode_window(), 0)?;
        let ResidentEngine::PostNorm(engine) = &mut self.engine else {
            return Err(AmdPluginRefusal::NoResidentModel("not a post-norm encoder"));
        };
        let asked: Vec<(&[u32], PostNormRow)> = inputs
            .iter()
            .map(|input| {
                let row = if input.first {
                    PostNormRow::First
                } else {
                    PostNormRow::Last
                };
                (input.tokens.as_slice(), row)
            })
            .collect();
        let mut answers = vec![vec![0.0_f32; hidden]; inputs.len()];
        engine
            .encode_many(&asked, &mut answers)
            .map_err(|error| encode_refusal(&error))?;
        for (output, answer) in outputs.iter_mut().zip(&answers) {
            output.copy_from_slice(answer);
        }
        Ok(answers.len())
    }

    /// **ADR-0043's `encode` on this model**: each input run as a whole sequence from position zero
    /// on `slot`'s seat, its answer written into its own destination, and the seat holding no
    /// positions before or after.
    ///
    /// Every answer is computed before any destination is written, so a refusal part way leaves
    /// the caller's storage as it was. The seat is reserved for each input, run, and then given
    /// back whole — truncated to nothing and its promise released — whatever the outcome, so the
    /// host's read of the seat afterwards finds it empty.
    ///
    /// The mixed engine answers; the dense engine has no encode word yet and is refused.
    pub fn encode(
        &mut self,
        slot: u32,
        inputs: &[EncodeRequest],
        outputs: &mut [&mut [f32]],
    ) -> AmdPluginResult<usize> {
        if inputs.iter().any(|input| !input.select.is_empty()) {
            self.admit_vocabulary_head()?;
        }
        // a seat a transfer in flight holds takes no encode (ABI 54, the backend's own rule)
        self.admit_not_moving(slot)?;
        self.ensure_seat(slot)?;
        // **a tensor group encodes on every card at once** (the reranker's split cache): each card's pass runs its share
        // and meets the others at the exchanges, and the first answers; a span by layers offers no encode word
        if self.spanned() && !self.tensor {
            return Err(AmdPluginRefusal::SpanRefused(
                "a model spanned by layers offers no encode word in this build".to_owned(),
            ));
        }
        let seat = self.seat_of(slot)?;
        if inputs.len() != outputs.len() || inputs.is_empty() {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "an encode with not one destination per input",
            ));
        }
        if self.encode_answers_first() {
            return self.encode_post_norm(inputs, outputs);
        }
        if inputs.iter().any(|input| input.first) {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a first-position encode input to a model that lays out no first position",
            ));
        }
        let hidden = self.shape.hidden;
        let vocabulary = self.vocabulary;
        // **Everything the request can be refused for is refused here, before a seat moves**
        // (TF-P02-079 review MEDIUM-2): the longest input this model's engine reads — the seat's
        // window, and one pass for a bidirectional encoder (TF-P02-079 Nemotron), which reads each
        // input whole — and the longest a mean covers, one pass.
        let mean_limit = match &self.engine {
            ResidentEngine::Whisper(_) => {
                return Err(whisper_refused(
                    "encode word: it is a speech model, reached by group 32",
                ));
            }
            ResidentEngine::Vision(_) => {
                return Err(vision_refused(
                    "encode word: it is an image encoder, reached by group 32",
                ));
            }
            ResidentEngine::PostNorm(_) => {
                return Err(AmdPluginRefusal::NoResidentModel(
                    "the post-norm encoder's encode word is its own",
                ));
            }
            ResidentEngine::Nano(_) => return Err(super::nano::nano_refused("encode word")),
            ResidentEngine::Mixed(engine) => engine.encode_mean_limit(),
            ResidentEngine::Dense(_) => 0,
        };
        let widths: Vec<usize> = outputs.iter().map(|output| output.len()).collect();
        admit_encode_inputs(
            inputs,
            &widths,
            hidden,
            vocabulary,
            self.encode_window(),
            mean_limit,
        )?;
        let held = match &self.engine {
            ResidentEngine::Whisper(_) => {
                return Err(whisper_refused(
                    "encode word: it is a speech model, reached by group 32",
                ));
            }
            ResidentEngine::Vision(_) => {
                return Err(vision_refused(
                    "encode word: it is an image encoder, reached by group 32",
                ));
            }
            ResidentEngine::PostNorm(_) => {
                return Err(AmdPluginRefusal::NoResidentModel(
                    "the post-norm encoder's encode word is its own",
                ));
            }
            ResidentEngine::Nano(_) => return Err(super::nano::nano_refused("encode word")),
            ResidentEngine::Mixed(engine) => engine.held_blocks(seat),
            ResidentEngine::Dense(_) => {
                return Err(AmdPluginRefusal::NoResidentModel(
                    "the dense engine has no encode word",
                ));
            }
        };
        admit_encode_seat(held)?;
        let mut answers: Vec<Vec<f32>> = inputs
            .iter()
            .map(|request| {
                vec![
                    0.0_f32;
                    if request.select.is_empty() {
                        hidden
                    } else {
                        request.select.len()
                    }
                ]
            })
            .collect();
        let mut outcome = Ok(());
        // **Short inputs share a pass** (varlen, TF-P02-079 step 5): consecutive inputs are packed
        // while their sixteen-row tiles fit one pass and their answers fit the answer buffer, and
        // an input that packs with nothing — a long one — runs on its own, in as many passes as
        // its prompt takes. Either way the seat is reserved for the pass, and given back after it.
        // The seat's own window bounds a group as much as the engine does (third review LOW-2): a
        // seat cut small packs fewer inputs a pass.
        let positions_cap = if self.window == 0 {
            usize::MAX
        } else {
            usize::try_from(self.window).unwrap_or(usize::MAX)
        };
        // **Every group's pass and the positions it reserves, laid out before any runs**: a packed
        // group's seat positions, an input that packs with nothing its own length
        let (plan, reach) = {
            let ResidentEngine::Mixed(engine) = &self.engine else {
                return Err(AmdPluginRefusal::NoResidentModel(
                    "the dense engine has no encode word",
                ));
            };
            let plan: Vec<(std::ops::Range<usize>, bool, usize)> =
                crate::kernels::schedule::encode_groups(inputs.len(), |range| {
                    engine.encode_group_fits(&borrowed(&inputs[range]), positions_cap)
                })
                .into_iter()
                .map(|range| {
                    let group = borrowed(&inputs[range.clone()]);
                    let packed = group.len() > 1 || engine.encode_group_fits(&group, positions_cap);
                    let positions = if packed {
                        engine.encode_group_positions(&group).unwrap_or(0)
                    } else {
                        group[0].0.len()
                    };
                    (range, packed, positions)
                })
                .collect();
            (plan, engine.one_budget_reach_blocks())
        };
        // the bytes `blocks` more blocks take of the card's account, for a refusal's shortfall
        let bytes_for = |model: &Self, blocks: usize| match &model.engine {
            ResidentEngine::Mixed(engine) => engine.one_budget_bytes_for_blocks(blocks),
            _ => None,
        };
        // **The room for the widest group is asked before any pass runs** (and its promise given
        // back at once, the extents it backed left mapped for the passes), so a pool that cannot
        // hold it refuses the word with nothing run, the seat given back and every destination
        // untouched
        let most = plan
            .iter()
            .map(|(_, _, positions)| *positions)
            .max()
            .unwrap_or(0);
        match self.reserve_seat(slot, most as u64) {
            Ok(None) => self.reserve_seat(slot, 0).map(|_| ())?,
            Ok(Some((wanted, room))) => {
                let short = bytes_for(self, wanted.saturating_sub(room));
                let refusal = encode_reservation_refusal(most, (wanted, room, short), reach);
                self.release_seat(slot)?;
                return Err(refusal);
            }
            Err(error) => {
                let _ = self.release_seat(slot);
                return Err(error);
            }
        }
        for (range, packed, positions) in plan {
            let (first, end) = (range.start, range.end);
            let group = borrowed(&inputs[first..end]);
            let means: Vec<bool> = inputs[first..end]
                .iter()
                .map(|request| request.mean)
                .collect();
            let ran = self
                .reserve_seat(slot, positions as u64)
                .and_then(|shortfall| match shortfall {
                    None => Ok(()),
                    Some((wanted, room)) => {
                        let short = bytes_for(self, wanted.saturating_sub(room));
                        Err(encode_reservation_refusal(
                            positions,
                            (wanted, room, short),
                            reach,
                        ))
                    }
                })
                .and_then(|()| {
                    let mut destinations: Vec<&mut [f32]> = answers[first..end]
                        .iter_mut()
                        .map(Vec::as_mut_slice)
                        .collect();
                    if self.tensor {
                        return self.tensor_encode_pass(
                            seat,
                            (&group, &means),
                            packed,
                            &mut destinations,
                        );
                    }
                    let ResidentEngine::Mixed(engine) = &mut self.engine else {
                        return Err(AmdPluginRefusal::NoResidentModel(
                            "the dense engine has no encode word",
                        ));
                    };
                    engine
                        .select_seat(seat)
                        .and_then(|()| {
                            if packed {
                                engine.encode_packed_into(&group, &means, &mut destinations)
                            } else {
                                engine.encode_into(
                                    group[0].0,
                                    group[0].1,
                                    means[0],
                                    destinations[0],
                                )
                            }
                        })
                        .map(|_| ())
                        .map_err(|error| encode_refusal(&error))
                });
            // **The seat is given back whatever happened**, before the next pass or the answer.
            let given_back = self.release_untrimmed(slot);
            if let Err(error) = ran.and(given_back) {
                outcome = Err(error);
                break;
            }
        }
        // the seat's blocks and promise gone, the pool's tail is the card's other workspaces' (A12)
        self.trim_shared_tails();
        outcome?;
        for (output, answer) in outputs.iter_mut().zip(&answers) {
            output.copy_from_slice(answer);
        }
        Ok(answers.len())
    }

    /// **Admits a whole batched decode before any seat moves**, answering each step's seat.
    ///
    /// Every seat inside the workspace, no seat named twice, every position inside the window: a
    /// batch that fails any of them is refused with nothing dispatched, so a refusal never leaves
    /// some seats advanced and others not.
    pub fn admit_batch(&self, steps: &[(u32, u32, u64)]) -> AmdPluginResult<Vec<usize>> {
        self.admit_vocabulary_head()?;
        if steps.is_empty() {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a batch of no steps",
            ));
        }
        let mut seats = Vec::with_capacity(steps.len());
        for (slot, _, position) in steps {
            let seat = self.seat_of(*slot)?.index();
            self.admit_not_pending(*slot)?;
            if seats.contains(&seat) {
                return Err(AmdPluginRefusal::MalformedStepPayload(
                    "a batch that names one seat twice",
                ));
            }
            if self.window != 0 && position.saturating_add(1) > self.window {
                return Err(AmdPluginRefusal::PositionOutsideWindow {
                    first: *position,
                    count: 1,
                    window: self.window,
                });
            }
            if u32::try_from(*position).is_err() {
                return Err(AmdPluginRefusal::PositionOutsideWindow {
                    first: *position,
                    count: 1,
                    window: self.window,
                });
            }
            seats.push(seat);
        }
        Ok(seats)
    }

    /// **Runs one decode step for several seats in one pass over the weights**, writing each
    /// step's row into `into` in submitted order and answering how many it wrote.
    ///
    /// The engines' own batched step: the dense engine's `decode_batch` and batched head, and the
    /// recurrent engine's `decode_batch_logits_into`, both of which stream each weight once for the
    /// whole batch and run the per-seat stages over each seat's own region, position and state. A
    /// batch of one is the ordinary step, which is what a batch of one costs least as.
    ///
    /// **Each row goes straight into `into`** — the output allocation's window, host memory — at
    /// `index * vocabulary`: no vector per row and no second copy on this side. `into` must hold
    /// exactly one row per step; the engines check that before they dispatch.
    ///
    /// The caller has admitted the batch with [`Self::admit_batch`]; this is called only after
    /// every other check of the call has passed, because from here on the seats move.
    /// **[`Self::decode_batched`] into one destination per row** (ADR-0038, group 17).
    ///
    /// The same two roads and the same answers: a batch of one is a serial step and a batch of
    /// several is a batched dispatch. Only the destination differs — each row goes into storage the
    /// caller owns rather than into one span the caller then has to cut up, which is one copy of
    /// every row this does not make.
    pub fn step_rows(
        &mut self,
        steps: &[(u32, u32, u64)],
        seats: &[usize],
        rows: &mut [&mut [f32]],
    ) -> AmdPluginResult<usize> {
        let mut answers: Vec<RowAnswer<'_>> =
            rows.iter_mut().map(|row| RowAnswer::Row(row)).collect();
        self.step_answers(steps, seats, &mut answers)
    }

    /// **[`Self::step_rows`] with a greedy pick in place of any row** (ADR-0063, ABI 32
    /// `step_greedy`), on a model that answers picks on the card ([`Self::picks_on_card`]): the
    /// same roads and seat effects, a picked step's row never leaving the card.
    pub fn step_answers(
        &mut self,
        steps: &[(u32, u32, u64)],
        seats: &[usize],
        answers: &mut [RowAnswer<'_>],
    ) -> AmdPluginResult<usize> {
        self.admit_vocabulary_head()?;
        for (slot, _, _) in steps {
            self.ensure_seat(*slot)?;
        }
        if answers.len() != steps.len() || !answers_fit(answers, self.vocabulary) {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a row destination that is not one vocabulary wide",
            ));
        }
        if answers.iter().any(RowAnswer::is_pick) && !self.decode_picks_on_card(answers.len()) {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a greedy pick asked of a model that answers rows only",
            ));
        }
        if let ([(_, token, position)], [seat]) = (steps, seats) {
            let request = StepRequest {
                tokens: vec![*token],
                first_position: *position,
                seat: None,
                prompt: false,
            };
            match answers.first_mut() {
                Some(RowAnswer::Row(row)) => self
                    .step_into(*seat, &request, row)
                    .map_err(|error| device_refusal(&error))?,
                Some(
                    pick @ (RowAnswer::Pick(_)
                    | RowAnswer::Sampled(..)
                    | RowAnswer::Speculative(..)),
                ) => self
                    .step_pick(*seat, *token, *position, pick)
                    .map_err(|error| device_refusal(&error))?,
                None => {
                    return Err(AmdPluginRefusal::MalformedStepPayload(
                        "a row destination that is not one vocabulary wide",
                    ));
                }
            }
            return Ok(1);
        }
        // **The batch is read into the caller's own rows**, one copy each, by the engines' own
        // per-row readers: the span version this mirrors exists for the road that writes into a
        // bound allocation, and cutting such a span up afterwards is a second copy of every row.
        let mut tokens = Vec::with_capacity(steps.len());
        let mut batch_streams = Vec::with_capacity(steps.len());
        for ((_, token, position), seat) in steps.iter().zip(seats) {
            tokens.push(*token);
            batch_streams.push(crate::kernels::chunk::BatchStream {
                position: u32::try_from(*position).map_err(|_| {
                    AmdPluginRefusal::PositionOutsideWindow {
                        first: *position,
                        count: 1,
                        window: self.window,
                    }
                })?,
                region: u32::try_from(*seat).map_err(|_| {
                    AmdPluginRefusal::MalformedStepPayload("a seat this device cannot name")
                })?,
            });
        }
        apply_occupancy(&mut self.occupancy, seats, None);
        self.stamp_batch(2, &tokens, &batch_streams);
        // One dispatch, so every seat it moved reports the whole batch's device time, exactly as
        // `decode_batched` does.
        let (written, elapsed) = if self.spanned() {
            if self.tensor {
                self.tensor_batch_answers(&tokens, &batch_streams, answers)?
            } else {
                let mut rows = rows_only(answers)?;
                self.spanned_batch(&tokens, &batch_streams, &mut rows)?
            }
        } else {
            match &mut self.engine {
                ResidentEngine::Vision(_) => return Err(vision_refused("step word")),
                ResidentEngine::PostNorm(_) => return Err(post_norm_refused("step word")),
                ResidentEngine::Nano(pair) => {
                    let steps = super::nano::NanoStep::of(steps, seats);
                    let ran = super::nano::fencing(&mut self.fenced, pair.step(&steps, answers));
                    (steps.len(), ran?)
                }
                ResidentEngine::Whisper(engine) => {
                    let elapsed = whisper_batch(engine, &self.written, steps, seats)?;
                    for (index, row) in rows_only(answers)?.iter_mut().enumerate() {
                        engine
                            .logits_into(index, row)
                            .map_err(|error| device_refusal(&error))?;
                    }
                    (steps.len(), elapsed)
                }
                ResidentEngine::Dense(engine) if engine.runs_gemma4() => {
                    let began = std::time::Instant::now();
                    gemma4_answers(engine, &tokens, &batch_streams, answers, false)
                        .map_err(|error| device_refusal(&error))?;
                    (steps.len(), began.elapsed())
                }
                ResidentEngine::Dense(engine) => {
                    let mut rows = rows_only(answers)?;
                    let elapsed = engine
                        .decode_batch(&tokens, &batch_streams)
                        .map_err(|error| device_refusal(&error))?;
                    let written = engine
                        .run_output_head_batch_logits_rows(&mut rows)
                        .map_err(|error| device_refusal(&error))?;
                    (written, elapsed)
                }
                ResidentEngine::Mixed(engine) => {
                    let elapsed = engine
                        .decode_batch_answers(&tokens, &batch_streams, answers)
                        .map_err(|error| device_refusal(&error))?;
                    (steps.len(), elapsed)
                }
            }
        };
        // The refusal comes before the occupancy write, as in `decode_batched`.
        if written != steps.len() {
            return Err(AmdPluginRefusal::NoResidentModel(
                "the engine answered rows that are not one vocabulary per step",
            ));
        }
        for ((_, _, position), seat) in steps.iter().zip(seats) {
            self.mark_written(*seat, Some(position + 1));
        }
        apply_occupancy(&mut self.occupancy, seats, Some(elapsed));
        Ok(written)
    }

    /// **The speculative verify pass (ABI 20 group 22)**: one batched pass over every run, each
    /// row the single step's own, bit for bit, into the caller's rows in run order.
    ///
    /// A run is `(slot, first, tokens)`: the token at `first` the seat has not folded, then drafted
    /// tokens. Every seat named is verify-pending afterwards, its cache holding `first + len`
    /// positions, until [`Self::commit_verified`] says how many it keeps. The hybrid engine walks a
    /// run of more than one token through the seat's shadow and replays the kept ones at the commit
    /// (`kernels::schedule::ScheduleEngine::verify_rows`); the dense engine runs the batched step
    /// over the rows with its attention appended before it attends
    /// (`kernels::chunk::NativePrefillEngine::verify_rows`) and cuts the cache back at the commit.
    /// **Attaches a drafter to this model** (ABI 20 group 22, `attach_drafter`): the mixed engine
    /// drafts with `drafter`'s image for every seat, each seat's drafter cache cut for this model's
    /// window. Refused `BUSY` while a seat holds positions; a model that verifies nothing, or a
    /// drafter for another width, vocabulary or card, is refused before anything moves.
    /// **Why `drafter` cannot attach to this model now**, asked before anything moves (ABI 20: a
    /// refused `attach_drafter` has no effect): every check [`Self::attach_drafter`] makes, with
    /// a drafter lent elsewhere answered `DrafterSeatsHeld` (BUSY).
    /// **Whether Gemma 4's drafter can attach to this model**: a Gemma 4 program whole on one card, or an in-process
    /// tensor group whose last rank (the drafter's card, `tenta_tensor_parallel::drafter`) holds it whole: every rank
    /// holds the residual whole after each layer's sums and the tied head and word table whole, so the drafter drafts
    /// there alone, as a whole card's does (ADR-0049 decision 7, the mixed group's drafter that is not split). A span by
    /// layers and a member of a group across processes are refused; the drafter not lent elsewhere and its figures the
    /// model's.
    fn admit_gemma4_drafter(&self, drafter: &LoadedDrafter) -> AmdPluginResult<()> {
        if drafter.gemma4.is_none() {
            return Err(AmdPluginRefusal::DrafterSeatsHeld);
        }
        if (self.spanned() && !self.tensor) || self.member.is_some() || self.member_link.is_some() {
            return Err(gemma4_drafter_refused());
        }
        let ResidentEngine::Dense(engine) = self.drafting_engine() else {
            return Err(gemma4_drafter_refused());
        };
        if !engine.runs_gemma4() {
            return Err(gemma4_drafter_refused());
        }
        Ok(())
    }

    /// **Whether the shared DFlash 2 drafter can attach to this model**: a routed stream whole on one card, or a tensor
    /// pair in this process that splits it by key heads (`capability::stream_dflash_splits`, every rank asked with its
    /// share's shape); no span by layers, no member; the drafter not lent elsewhere, and the engine's own checks
    /// (`ScheduleEngine::shared_drafter_refusal`).
    fn admit_stream_drafter(&self, drafter: &LoadedDrafter) -> AmdPluginResult<()> {
        let lent = drafter
            .gemma4
            .as_deref()
            .ok_or(AmdPluginRefusal::DrafterSeatsHeld)?;
        if (self.spanned() && !self.tensor) || self.member.is_some() || self.member_link.is_some() {
            return Err(stream_drafter_refused());
        }
        let answer = |refusal: Option<io::Error>| match refusal {
            None => Ok(()),
            Some(error) if error.kind() == io::ErrorKind::ResourceBusy => {
                Err(AmdPluginRefusal::DrafterSeatsHeld)
            }
            Some(error) => Err(verify_refusal(&error)),
        };
        if self.tensor {
            let ranks = self.stages.len() + 1;
            if !super::capability::stream_dflash_splits(lent.shape(), ranks) {
                return Err(stream_drafter_refused());
            }
            let rank_shape = tenta_execution_artifact::dflash_rank_shape(lent.shape(), ranks)
                .map_err(|_| stream_drafter_refused())?;
            for card in std::iter::once(&self.engine).chain(self.stages.iter()) {
                let ResidentEngine::Mixed(engine) = card else {
                    return Err(stream_drafter_refused());
                };
                answer(
                    engine.shared_drafter_refusal_of(&rank_shape, |rows| lent.captures_pass(rows)),
                )?;
            }
            return Ok(());
        }
        let ResidentEngine::Mixed(engine) = self.drafting_engine() else {
            return Err(stream_drafter_refused());
        };
        answer(engine.shared_drafter_refusal(lent))
    }

    /// **Splits the shared DFlash 2 drafter over this tensor pair by key heads** (as [`Self::split_gemma4_drafter`],
    /// vLLM's cut of a DFlash drafter): every rank's image cut out of the whole one on the drafter's card (its
    /// convolutions, norms, selector projection and codebooks whole on each), the whole drafter dropped once the last
    /// rank's image is read, each share made on its rank's card and attached to that rank's engine. Admitted first
    /// ([`Self::admit_stream_drafter`]); a cut that fails before the whole drafter is dropped answers it back, and a share
    /// a rank refuses gives every attached share back (a split drafts on every rank or on none).
    #[allow(clippy::type_complexity)]
    fn split_stream_drafter(
        &mut self,
        mut lent: Box<crate::kernels::gemma4::dflash::Gemma4Drafter>,
    ) -> Result<
        (),
        (
            AmdPluginRefusal,
            Option<Box<crate::kernels::gemma4::dflash::Gemma4Drafter>>,
        ),
    > {
        use crate::kernels::gemma4::dflash::Gemma4Drafter;
        use tenta_execution_artifact::{DFlashLayout, dflash_rank_shape, dflash_rank_shares};
        let ranks = self.stages.len() + 1;
        let shape = lent.shape().clone();
        let text = |error: &dyn std::fmt::Display| error.to_string();
        let (seats, window, rows) = lent.made_for();
        let cut = (|| -> Result<(Vec<Box<Gemma4Drafter>>, Vec<u8>, tenta_execution_artifact::DFlashShape, usize), String> {
            let shares = dflash_rank_shares(&shape, ranks).map_err(|error| text(&error))?;
            let rank_shape = dflash_rank_shape(&shape, ranks).map_err(|error| text(&error))?;
            let whole = DFlashLayout::of(&shape).map_err(|error| text(&error))?;
            let rank = DFlashLayout::of(&rank_shape).map_err(|error| text(&error))?;
            let device = rank.device_bytes();
            let mut made = Vec::with_capacity(ranks - 1);
            let mut last_image = Vec::new();
            for (index, share) in shares.iter().enumerate() {
                let copies = whole.rank_copies(&rank, share).map_err(|error| text(&error))?;
                let mut image = lent
                    .cut_rank_image(&copies, rank.total_bytes())
                    .map_err(|error| text(&error))?;
                if index + 1 == ranks {
                    last_image = image;
                    break;
                }
                let tables = image.split_off(device);
                let ResidentEngine::Mixed(engine) = (if index == 0 {
                    &self.engine
                } else {
                    &self.stages[index - 1]
                }) else {
                    return Err("a rank of another engine".to_owned());
                };
                let context = engine.card().clone();
                let drafter = rank_drafter(
                    &context,
                    (&rank_shape, tenta_execution_artifact::DFlashEncoding::Q8_0),
                    (image, tables),
                    (seats, window, rows),
                )
                    .map_err(|error| format!("rank {index}: {}", text(&error)))?;
                made.push(drafter);
            }
            Ok((made, last_image, rank_shape, device))
        })();
        let (mut made, mut last_image, rank_shape, device) = match cut {
            Ok(cut) => cut,
            Err(why) => {
                return Err((
                    AmdPluginRefusal::VerifyRefused(format!(
                        "the shared DFlash 2 drafter does not split over the pair: {why}"
                    )),
                    Some(lent),
                ));
            }
        };
        let context = lent.card().clone();
        drop(lent);
        let tables = last_image.split_off(device);
        let last = rank_drafter(
            &context,
            (&rank_shape, tenta_execution_artifact::DFlashEncoding::Q8_0),
            (last_image, tables),
            (seats, window, rows),
        )
        .map_err(|error| (load_refusal(&error), None))?;
        made.push(last);
        for (rank, drafter) in made.into_iter().enumerate() {
            let engine = if rank == 0 {
                &mut self.engine
            } else {
                &mut self.stages[rank - 1]
            };
            let attached = match engine {
                ResidentEngine::Mixed(engine) => engine
                    .attach_shared_drafter(drafter)
                    .map_err(|(error, _)| error),
                _ => Err(io::Error::other("a rank of another engine")),
            };
            if let Err(error) = attached {
                for engine in self.mixed_cards_mut() {
                    drop(engine.detach_shared_drafter());
                }
                return Err((verify_refusal(&error), None));
            }
        }
        eprintln!(
            "tenta-backend-amd drafter split=over-{ranks} kv_heads_a_rank={} image_a_rank={device}",
            rank_shape.kv_heads
        );
        Ok(())
    }

    pub fn admit_drafter(&self, drafter: &LoadedDrafter) -> AmdPluginResult<()> {
        self.admit_vocabulary_head()?;
        self.admit_unfenced()?;
        if drafter.physical != self.drafting_card() {
            return Err(AmdPluginRefusal::VerifyRefused(
                "the drafter is resident on another card than the stage that runs the head"
                    .to_owned(),
            ));
        }
        if let ResidentEngine::Nano(pair) = &self.engine {
            if !matches!(drafter.shape, ResidentDrafterShape::Nano(_)) {
                return Err(super::nano::nano_refused(
                    "drafter but its own prediction head",
                ));
            }
            if drafter.nano.is_none() {
                return Err(AmdPluginRefusal::DrafterSeatsHeld);
            }
            return pair.admit_head();
        }
        if matches!(drafter.shape, ResidentDrafterShape::Nano(_)) {
            return Err(AmdPluginRefusal::VerifyRefused(
                "NemoChonk Nano's prediction head drafts for NemoChonk Nano alone".to_owned(),
            ));
        }
        if drafts_in_gemma4(drafter) {
            return self.admit_gemma4_drafter(drafter);
        }
        if drafts_in_the_stream(drafter) {
            return self.admit_stream_drafter(drafter);
        }
        let ResidentEngine::Mixed(engine) = self.drafting_engine() else {
            return Err(AmdPluginRefusal::VerifyRefused(
                "the dense engine runs no drafter".to_owned(),
            ));
        };
        let lent = drafter
            .drafter
            .as_deref()
            .ok_or(AmdPluginRefusal::DrafterSeatsHeld)?;
        self.shipped_captures(lent.target_layers())?;
        match engine.drafter_refusal(lent) {
            None => Ok(()),
            Some(error) if error.kind() == io::ErrorKind::ResourceBusy => {
                Err(AmdPluginRefusal::DrafterSeatsHeld)
            }
            Some(error) => Err(verify_refusal(&error)),
        }
    }

    /// **Splits Gemma 4's drafter over this tensor group by key heads** (ADR-0049, as vLLM's DFlash attention is cut:
    /// each rank its query heads, the key heads they read, its rows of the feed-forward, and the two partials of a layer
    /// summed over the group): every rank's image cut out of the whole one on the drafter's card, each made into a
    /// drafter of the rank shape on its card and attached to its rank's program, so each rank holds `1/N` of the
    /// drafter's contexts and of its matrices. The whole drafter is dropped once the drafter's card's own image is cut.
    ///
    /// Answers `None` once split, or the whole drafter back where the group does not split it (a group whose key heads
    /// do not cut into a rank program's geometry, which the plan prices whole on the last rank), the line saying why; it
    /// then drafts whole on the last rank, alone. A cut that fails is refused, the whole drafter given back unattached. A rank's share lent again is refused by name: its image holds a
    /// rank's planes alone.
    #[allow(clippy::type_complexity)]
    fn split_gemma4_drafter(
        &mut self,
        mut lent: Box<crate::kernels::gemma4::dflash::Gemma4Drafter>,
    ) -> Result<
        Option<Box<crate::kernels::gemma4::dflash::Gemma4Drafter>>,
        (
            AmdPluginRefusal,
            Option<Box<crate::kernels::gemma4::dflash::Gemma4Drafter>>,
        ),
    > {
        use crate::kernels::gemma4::dflash::Gemma4Drafter;
        use tenta_execution_artifact::{DFlashLayout, dflash_rank_shares};
        let ranks = self.stages.len() + 1;
        let (shape, projections) = lent.published().clone();
        if !lent.cuts_into_ranks() {
            return Err((
                AmdPluginRefusal::VerifyRefused(
                    "a rank's share of a split Gemma 4 drafter attaches no more: its image holds a rank's planes alone \
                     (or its `Q4_K` planes were laid out at an attach)"
                        .to_owned(),
                ),
                Some(lent),
            ));
        }
        if !super::capability::gemma4_dflash_splits(&shape, ranks) {
            eprintln!(
                "tenta-backend-amd drafter split=one-card reason=no-rank-program-over-{ranks}-cards"
            );
            return Ok(Some(lent));
        }
        let text = |error: &dyn std::fmt::Display| error.to_string().replace(' ', "-");
        let (seats, window, rows) = lent.made_for();
        // **every rank's image cut before anything is attached**: the helpers' made on their cards, the drafter card's
        // read into host memory, the whole drafter then dropped and that card's made in what it gave back
        let cut = (|| -> Result<(Vec<Box<Gemma4Drafter>>, Vec<u8>, tenta_execution_artifact::DFlashShape, usize), String> {
            let shares = dflash_rank_shares(&shape, ranks).map_err(|error| text(&error))?;
            let rank_shape = crate::kernels::gemma4::dflash::rank_shape_of(&shape, ranks, projections)
                .map_err(|error| text(&error))?;
            let whole =
                DFlashLayout::with_projections(&shape, projections).map_err(|error| text(&error))?;
            let rank = DFlashLayout::with_projections(&rank_shape, projections)
                .map_err(|error| text(&error))?;
            let device = rank.device_bytes();
            let mut made = Vec::with_capacity(ranks - 1);
            let mut last_image = Vec::new();
            for (index, share) in shares.iter().enumerate() {
                let copies = whole.rank_copies(&rank, share).map_err(|error| text(&error))?;
                let mut image = lent
                    .cut_rank_image(&copies, rank.total_bytes())
                    .map_err(|error| text(&error))?;
                if index + 1 == ranks {
                    last_image = image;
                    break;
                }
                let tables = image.split_off(device);
                let ResidentEngine::Dense(engine) = (if index == 0 {
                    &self.engine
                } else {
                    &self.stages[index - 1]
                }) else {
                    return Err("a-rank-of-another-engine".to_owned());
                };
                let context = engine.card().clone();
                let drafter = rank_drafter(
                    &context,
                    (&rank_shape, projections),
                    (image, tables),
                    (seats, window, rows),
                )
                    .map_err(|error| format!("rank={index}:{}", text(&error)))?;
                made.push(drafter);
            }
            Ok((made, last_image, rank_shape, device))
        })();
        // **a cut that failed attaches nothing**: the plan priced each rank its share, not the whole drafter on one rank,
        // so the whole drafter goes back unattached and the drafter is refused by name (the review of 2e765b554)
        let (mut made, mut last_image, rank_shape, device) = match cut {
            Ok(cut) => cut,
            Err(why) => {
                return Err((
                    AmdPluginRefusal::VerifyRefused(format!(
                        "the drafter's split over {ranks} cards failed ({why}), and the plan priced no whole drafter on \
                         one of them"
                    )),
                    Some(lent),
                ));
            }
        };
        let context = lent.card().clone();
        drop(lent);
        let tables = last_image.split_off(device);
        let last = rank_drafter(
            &context,
            (&rank_shape, projections),
            (last_image, tables),
            (seats, window, rows),
        )
        .map_err(|error| (load_refusal(&error), None))?;
        made.push(last);
        let image_bytes = device;
        for (rank, drafter) in made.into_iter().enumerate() {
            let engine = if rank == 0 {
                &mut self.engine
            } else {
                &mut self.stages[rank - 1]
            };
            let attached = match engine {
                ResidentEngine::Dense(engine) => engine.attach_gemma4_dflash(drafter),
                _ => Err(io::Error::other("a rank of another engine")),
            };
            if let Err(error) = attached {
                // (every rank attached so far gives its share back: a split drafts on every rank or on none)
                self.drop_gemma4_rank_drafters();
                return Err((verify_refusal(&error), None));
            }
        }
        eprintln!(
            "tenta-backend-amd drafter split=over-{ranks} kv_heads_a_rank={} image_a_rank={image_bytes}",
            rank_shape.kv_heads
        );
        Ok(None)
    }

    /// **Every rank's share of a split Gemma 4 drafter given back** (dropped: a rank's share has no owner to return
    /// to but its group).
    fn drop_gemma4_rank_drafters(&mut self) {
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            if let ResidentEngine::Dense(engine) = engine {
                drop(
                    engine
                        .gemma4_program_mut()
                        .and_then(crate::kernels::gemma4::Gemma4Engine::detach_dflash),
                );
            }
        }
    }

    /// Every card's mixed engine, for a card test that reads them.
    #[cfg(test)]
    pub(crate) fn mixed_cards_for_a_test(&mut self) -> impl Iterator<Item = &mut ScheduleEngine> {
        self.mixed_cards_mut()
    }

    /// The card that runs the head, for a card test that attaches a drafter itself.
    #[cfg(test)]
    pub(crate) fn last_stage_for_a_test(&mut self) -> &mut ResidentEngine {
        self.last_stage()
    }

    pub fn attach_drafter(&mut self, drafter: &mut LoadedDrafter) -> AmdPluginResult<()> {
        self.admit_vocabulary_head()?;
        self.admit_unfenced()?;
        // **A member of a group across plugin instances drafts on its own card** (ADR-0049 slice
        // S24-13b): every member attaches a drafter of its own to its last card and drafts there
        // alone over the whole head every rank holds, from the hidden states every rank shares
        // after each exchange — so every member proposes the same tokens, and no draft crosses a
        // link (see `share_drafter_mlp` and `tensor::verify_then_ahead`)
        if drafter.physical != self.drafting_card() {
            return Err(AmdPluginRefusal::VerifyRefused(
                "the drafter is resident on another card than the stage that runs the head"
                    .to_owned(),
            ));
        }
        if let (ResidentEngine::Nano(pair), ResidentDrafterShape::Nano(head)) =
            (&mut self.engine, &drafter.shape)
        {
            pair.admit_head()?;
            let image = drafter
                .nano
                .take()
                .ok_or(AmdPluginRefusal::DrafterSeatsHeld)?;
            return pair.attach_head(head, image).map_err(|(error, image)| {
                drafter.nano = Some(image);
                verify_refusal(&error)
            });
        }
        if drafts_in_gemma4(drafter) {
            self.admit_gemma4_drafter(drafter)?;
            let lent = drafter
                .gemma4
                .take()
                .ok_or(AmdPluginRefusal::DrafterSeatsHeld)?;
            // **a tensor group splits it by key heads** where it can (ADR-0049, the drafter's cache split as the
            // target's), else it drafts whole on the last rank, the line saying why
            let lent = if self.tensor && !self.stages.is_empty() {
                match self.split_gemma4_drafter(lent) {
                    Ok(None) => return Ok(()),
                    Ok(Some(whole)) => whole,
                    Err((refusal, returned)) => {
                        drafter.gemma4 = returned;
                        return Err(refusal);
                    }
                }
            } else {
                lent
            };
            // (the drafter's card: the whole card, or a group's last rank)
            let ResidentEngine::Dense(engine) = self.last_stage() else {
                drafter.gemma4 = Some(lent);
                return Err(gemma4_drafter_refused());
            };
            if engine.gemma4_program_mut().is_none() {
                drafter.gemma4 = Some(lent);
                return Err(gemma4_drafter_refused());
            }
            return engine
                .attach_gemma4_dflash(lent)
                .map_err(|error| verify_refusal(&error));
        }
        if drafts_in_the_stream(drafter) {
            self.admit_stream_drafter(drafter)?;
            let lent = drafter
                .gemma4
                .take()
                .ok_or(AmdPluginRefusal::DrafterSeatsHeld)?;
            // **a tensor pair splits it by key heads** (admitted above), every rank drafting its share
            if self.tensor {
                if let Err((refusal, returned)) = self.split_stream_drafter(lent) {
                    drafter.gemma4 = returned;
                    return Err(refusal);
                }
                self.set_group_drafts(true);
                return Ok(());
            }
            let ResidentEngine::Mixed(engine) = self.last_stage() else {
                drafter.gemma4 = Some(lent);
                return Err(stream_drafter_refused());
            };
            engine
                .attach_shared_drafter(lent)
                .map_err(|(error, returned)| {
                    drafter.gemma4 = Some(returned);
                    if error.kind() == io::ErrorKind::ResourceBusy {
                        AmdPluginRefusal::DrafterSeatsHeld
                    } else {
                        verify_refusal(&error)
                    }
                })?;
            // the card verifies with a shadow now
            self.set_group_drafts(true);
            return Ok(());
        }
        let shipped = match drafter.drafter.as_deref() {
            Some(lent) => self.shipped_captures(lent.target_layers())?,
            None => return Err(AmdPluginRefusal::DrafterSeatsHeld),
        };
        let ResidentEngine::Mixed(engine) = self.last_stage() else {
            return Err(AmdPluginRefusal::VerifyRefused(
                "the dense engine runs no drafter".to_owned(),
            ));
        };
        let lent = drafter
            .drafter
            .take()
            .ok_or(AmdPluginRefusal::DrafterSeatsHeld)?;
        engine.attach_drafter(lent).map_err(|(error, returned)| {
            drafter.drafter = Some(returned);
            if error.kind() == io::ErrorKind::ResourceBusy {
                AmdPluginRefusal::DrafterSeatsHeld
            } else {
                verify_refusal(&error)
            }
        })?;
        // **A spanned model's first stage hands the drafter's earlier layers over** (multi-GPU
        // slice E2). Checked by `shipped_captures` before anything moved, so this cannot refuse;
        // were it to, the drafter goes back and the attach has no effect.
        if self.spanned()
            && let ResidentEngine::Mixed(first) = &mut self.engine
            && let Err(error) = first.ship_captures(shipped)
        {
            if let ResidentEngine::Mixed(last) = self.last_stage() {
                drafter.drafter = last.detach_drafter();
            }
            return Err(verify_refusal(&error));
        }
        if self.tensor {
            self.share_drafter_mlp();
        }
        self.split_dspine_drafter();
        self.build_draft_heads();
        // every card of the model verifies with a shadow now, the drafter's or not
        self.set_group_drafts(true);
        Ok(())
    }

    /// **Tells every card of this model whether it drafts** (`ScheduleEngine::set_group_drafts`).
    fn set_group_drafts(&mut self, drafts: bool) {
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            if let ResidentEngine::Mixed(engine) = engine {
                engine.set_group_drafts(drafts);
            }
        }
    }

    /// **Splits a DSpine drafter over the group's cards** (TF-P02-104 S4, the `drafter-split` role,
    /// ADR-0050 amendment of 2026-11-09, the owner's decision of that date to make it the default): every
    /// rank holds its key heads, its rings and its share of the MLP, and the group sums a layer's two
    /// partials on the device. A plan whose role asks `0` keeps the drafter on its card; one that names no
    /// role splits a DSpine drafter of a tensor group and nothing else (a DFlash drafter and one card are
    /// untouched and say nothing). Wherever the split cannot be made (a group of 3 or 8 cards, no room on
    /// a card, a member across processes) the drafter stays whole on its card and the log says why.
    fn split_dspine_drafter(&mut self) {
        let named = self
            .plan
            .iter()
            .find(|entry| entry.role == tenta_device::plugin::repr::precision_role::DRAFTER_SPLIT)
            .map(|entry| entry.parameters[0]);
        let dspine_group = self.tensor
            && matches!(
                self.stages.last(),
                Some(ResidentEngine::Mixed(engine)) if engine.dspine_drafter().is_some()
            );
        match named {
            Some(0) => return,
            None if !dspine_group => return,
            _ => {}
        }
        match self.split_dspine_drafter_over_group() {
            Ok(line) => eprintln!("tenta-backend-amd drafter split={line}"),
            Err(why) => eprintln!("tenta-backend-amd drafter split=one-card reason={why}"),
        }
    }

    fn split_dspine_drafter_over_group(&mut self) -> Result<String, String> {
        use crate::kernels::dspine::DSpineExchange;
        use tenta_execution_artifact::{DSpineLayout, dspine_rank_shape, dspine_rank_shares};
        if !self.tensor {
            return Err("not-a-tensor-group".to_owned());
        }
        if self.member.is_some() {
            return Err("a-member-across-processes".to_owned());
        }
        let ranks = self.stages.len() + 1;
        if tenta_tensor_parallel::drafter::drafter_rank(ranks) != Ok(ranks - 1) {
            return Err(format!("the-shared-rule-drafts-on-another-rank-of-{ranks}"));
        }
        let (shape, seats, append_rows, draft_seats, codebook) = {
            let Some(ResidentEngine::Mixed(last)) = self.stages.last() else {
                return Err("a-dense-stage".to_owned());
            };
            let spine = last
                .dspine_drafter()
                .filter(|spine| !spine.is_rank())
                .ok_or_else(|| "not-a-whole-dspine-drafter".to_owned())?;
            (
                spine.shape().clone(),
                spine.seats(),
                spine.append_rows(),
                spine.draft_seats(),
                spine.codebook().to_vec(),
            )
        };
        let text = |error: &dyn std::fmt::Display| error.to_string().replace(' ', "-");
        let shares = dspine_rank_shares(&shape, ranks)
            .map_err(|error| format!("group-of-{ranks}:{}", text(&error)))?;
        let rank_shape = dspine_rank_shape(&shape, ranks).map_err(|error| text(&error))?;
        let whole = DSpineLayout::of(&shape).map_err(|error| text(&error))?;
        let card_bytes = DSpineLayout::of(&rank_shape)
            .map_err(|error| text(&error))?
            .device_bytes();
        let slot_bytes = DSpineExchange::slot_bytes(&rank_shape, draft_seats);
        let region = DSpineExchange::region_bytes(ranks, slot_bytes);
        // **What each rank holds, by part** (the host charged these before it cut the pool:
        // `capability::dspine_split_device_bytes`)
        let parts = crate::kernels::dspine::split_device_parts(&shape, seats, append_rows, ranks)
            .map_err(|error| text(&error))?;
        let needed: Vec<u64> = parts
            .iter()
            .map(|(parts, slots)| parts.total() + slots)
            .collect();
        let breakdown = {
            let (helper, slots) = parts[0];
            let (drafting, _) = parts[ranks - 1];
            format!(
                "image={} rings={} append={} draft={} slots={} drafting_draft={}",
                helper.image, helper.rings, helper.append, helper.draft, slots, drafting.draft
            )
        };
        let mut engines: Vec<&mut ScheduleEngine> = Vec::with_capacity(ranks);
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            let ResidentEngine::Mixed(engine) = engine else {
                return Err("a-dense-stage".to_owned());
            };
            engines.push(engine);
        }
        // **Every card admits its rank before anything moves**: the host charged it to the card's
        // placement before the pool was cut. A helper holds its share free; the drafter's card holds the
        // whole drafter now and cuts its share once that is taken apart down to its image, so it needs
        // its free bytes plus what the take-apart frees (`drafting_card_steps`; window a49-dspine-split3
        // refused the share against the free bytes beside the whole drafter)
        let steps = crate::kernels::dspine::drafting_card_steps(&shape, seats, append_rows, ranks)
            .map_err(|error| text(&error))?;
        // what taking the whole drafter apart frees: beside a group under the one byte budget its
        // fixed part alone, no ring record mapped yet (2026-11-15); every ring backed otherwise
        let freed = if engines
            .last()
            .is_some_and(|engine| engine.one_budget_mapped().is_some())
        {
            crate::kernels::dspine::whole_fixed_bytes(&shape, seats, append_rows)
                .map_err(|error| text(&error))?
        } else {
            steps[0]
        };
        for (rank, engine) in engines.iter().enumerate() {
            let free = engine
                .card()
                .device_memory()
                .map_err(|error| text(&error))?
                .available();
            let (wanted, room) = if rank + 1 == ranks {
                (steps[1], free.saturating_add(freed))
            } else {
                (needed[rank], free)
            };
            if room < wanted {
                return Err(format!(
                    "no-room rank={rank} needed={wanted} room={room} free={free} {breakdown}"
                ));
            }
        }
        // **Each helper's image, streamed range by range from the whole one on the drafter's card**
        let last = ranks - 1;
        let whole_va = engines[last]
            .drafter_image_va()
            .ok_or_else(|| "no-drafter-attached".to_owned())?;
        let mut images = Vec::with_capacity(ranks);
        for (rank, share) in shares.iter().enumerate().take(last) {
            let mut image =
                crate::kernels::dspine::image_buffer(engines[rank].card(), card_bytes as u64)
                    .map_err(|error| text(&error))?;
            let device = dspine_card_copies(&whole, &shape, share, card_bytes)?;
            let ranges: Vec<(usize, usize)> = device
                .iter()
                .map(|copy| (copy.source, copy.length))
                .collect();
            engines[last]
                .stream_drafter_ranges(whole_va, &ranges, |index, bytes| {
                    image.write(device[index].destination, bytes)
                })
                .map_err(|error| text(&error))?;
            images.push(image);
        }
        // **The whole drafter is taken apart before the drafting rank's share is cut on its card**: its
        // rings and buffers freed first, its image once the share is streamed, so the card never holds
        // more than the whole drafter did; a failure from here makes the whole one again
        let (whole_image, lent) = engines[last]
            .take_dspine_apart()
            .ok_or_else(|| "not-a-whole-dspine-drafter".to_owned())?;
        let finished = finish_dspine_split(
            &mut engines,
            images,
            &whole_image,
            DSpineSplitPlan {
                whole: &whole,
                shape: &shape,
                rank_shape: &rank_shape,
                shares: &shares,
                card_bytes,
                codebook: &codebook,
                dims: (seats, append_rows, draft_seats),
                region,
                slot_bytes,
                bf16: self.precision.exchange_bf16_runs_on(ranks),
                rings: lent.rings,
            },
        );
        if let Err(why) = finished {
            engines[last].retire_released();
            let card = engines[last].card().clone();
            let remade = lent
                .remake(&card, whole_image)
                .map(|whole| Box::new(crate::kernels::drafter::Drafter::DSpine(whole)))
                .and_then(|whole| {
                    engines[last]
                        .attach_drafter_walking(whole, true)
                        .map_err(|(error, _)| error)
                });
            if let Err(error) = remade {
                eprintln!(
                    "tenta-backend-amd drafter split=failed reason=the-whole-drafter-was-not-made-again error={}",
                    text(&error)
                );
            }
            return Err(why);
        }
        // the whole drafter is not made again from here: a detach keeps the ranks in this target
        // (`detach_drafter`), so what remaking it would need goes with the whole image
        drop((whole_image, lent));
        engines[last].retire_released();
        let bf16 = self.precision.exchange_bf16_runs_on(ranks);
        Ok(format!(
            "over-{ranks} rank_bytes={} {breakdown} exchange={}",
            needed
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(","),
            if bf16 { "bf16" } else { "f32" }
        ))
    }

    /// **Gives every card that runs a draft's head the MXFP4 copy of its head rows the lossy decode
    /// mode reads** (TF-P02-095 S17): the whole head on one card, each card's half on a pair. Without
    /// the mode no copy is built and every draft reads the target's own head (owner decision of
    /// 2026-11-13); a card that cannot build one reads the BF16 head, and the outcome is logged.
    fn build_draft_heads(&mut self) {
        let tensor = self.tensor;
        let spanned = self.spanned();
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            let ResidentEngine::Mixed(engine) = engine else {
                continue;
            };
            if !tensor && (spanned && !engine.is_last_stage()) {
                engine.runs_no_draft_head();
                continue;
            }
            if let Err(error) = engine.build_draft_head(super::tensor::DRAFTER_HALVES_HEADROOM) {
                engine.draft_head_failed();
                eprintln!("tenta-backend-amd draft head bf16 reason=failed error={error}");
            }
        }
    }

    /// **Hands rank zero of a tensor-parallel group the halves of the drafter's feed-forwards**
    /// (TF-P02-095 S12 for a pair, ADR-0049 slice S24-10 for any group), so a split draft computes
    /// half of each on rank zero and half on the drafter's card, the last.
    ///
    /// The halves are weights on the first card, charged to its placement (review M1); they are
    /// cut only when the card has them free beyond [`super::tensor::DRAFTER_HALVES_HEADROOM`], and
    /// streamed in one range at a time. A pair that does not hold them drafts its feed-forwards on
    /// the second card alone — the same values — and says why, once, in a typed outcome
    /// (the `drafter_feed_forwards` field) and on the log.
    fn share_drafter_mlp(&mut self) {
        use super::tensor::{DrafterFeedForwards, OneCardCause, admit_drafter_halves};
        let outcome = (|| {
            // a member's rank zero may run in another plugin instance: its drafter keeps its
            // feed-forwards on its own card (ADR-0049 slice S24-13b)
            if self.member.is_some() {
                return Err(OneCardCause::Member);
            }
            // **The halves go to rank zero, the drafter's on the last rank, in a group of any
            // size** (ADR-0049 slice S24-10, the shared rule `tenta_tensor_parallel::drafter`): the
            // pair's split for any group; every card between them helps with the head alone
            let ranks = self.stages.len() + 1;
            let roles = (
                tenta_tensor_parallel::drafter::feed_forward_helper(ranks),
                tenta_tensor_parallel::drafter::drafter_rank(ranks),
            );
            if roles != (Ok(Some(0)), Ok(self.stages.len())) {
                return Err(OneCardCause::Failed(format!(
                    "the shared drafter rule names other cards than rank 0 and the last of {ranks}: {roles:?}"
                )));
            }
            let (ResidentEngine::Mixed(first), Some(ResidentEngine::Mixed(second))) =
                (&mut self.engine, self.stages.last_mut())
            else {
                return Err(OneCardCause::Shape);
            };
            let plan = second.drafter_mlp_layout().ok_or(OneCardCause::Shape)?;
            let free = first
                .card()
                .device_memory()
                .map_err(|error| OneCardCause::Failed(error.to_string()))?
                .available();
            admit_drafter_halves(plan.bytes, free)?;
            let failed = |error: io::Error| OneCardCause::Failed(error.to_string());
            first.attach_drafter_mlp(&plan).map_err(failed)?;
            let streamed =
                second.stream_drafter_mlp(&plan, |at, bytes| first.write_drafter_mlp(at, bytes));
            if let Err(error) = streamed {
                first.detach_drafter_mlp();
                return Err(failed(error));
            }
            second.split_drafter_mlp(true);
            Ok(first.drafter_mlp_bytes())
        })();
        let outcome = match outcome {
            Ok(bytes) => DrafterFeedForwards::Split {
                bytes,
                ranks: self.stages.len() + 1,
            },
            Err(cause) => DrafterFeedForwards::OneCard(cause),
        };
        eprintln!("tenta-backend-amd drafter feed-forwards {outcome}");
        // **Where a draft's head runs** (ADR-0049 slice S24-10): split over every card of the
        // group, or on the drafter's card alone
        if let Some(ResidentEngine::Mixed(drafter)) = self.stages.last() {
            eprintln!(
                "tenta-backend-amd drafter head {}",
                if drafter.draft_splits_head() {
                    format!("split=over-{}", self.stages.len() + 1)
                } else {
                    "split=one-card".to_owned()
                }
            );
        }
        self.drafter_feed_forwards = Some(outcome);
    }

    /// **Detaches this model's drafter**, if it has one, and answers what its owner gets back: the whole
    /// drafter, or, for a DSpine drafter split over the tensor group, nothing but the word that every rank
    /// is kept detached in this model's cards (TF-P02-104, 2026-11-20): it drafts, appends and captures
    /// nothing, its rings and housed rows are given back, and nothing is allocated or made again; it
    /// attaches again to this model alone ([`Self::attach_kept_split`]) and goes with its drafter's release
    /// ([`Self::drop_kept_split`]) or with this model. With no drafter attached it changes nothing a
    /// second detach would see: every step below is a no-op on a model holding none.
    pub(crate) fn detach_drafter(&mut self) -> DetachedDrafter {
        if let ResidentEngine::Nano(pair) = &mut self.engine {
            let image = pair.detach_head();
            return image.map_or(DetachedDrafter::Nothing, DetachedDrafter::Nano);
        }
        self.set_group_drafts(false);
        for engine in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            if let ResidentEngine::Mixed(engine) = engine {
                engine.drop_draft_head();
            }
        }
        if self.spanned()
            && let ResidentEngine::Mixed(first) = &mut self.engine
        {
            let _ = first.ship_captures(Vec::new());
        }
        // **the shared DFlash 2 drafter split over a pair: every rank's share kept here** (the review of cbf15f7a4), as a
        // split DSpine drafter's ranks are, so it attaches again to this model alone
        if self.tensor
            && self.mixed_cards().count() == self.stages.len() + 1
            && self.mixed_cards().all(ScheduleEngine::drafts_shared)
        {
            let mut kept = 0;
            for engine in self.mixed_cards_mut() {
                kept += usize::from(engine.keep_detached_share());
            }
            eprintln!(
                "tenta-backend-amd drafter split=detached kept=over-{} shares_kept={kept}",
                self.stages.len() + 1
            );
            return DetachedDrafter::SplitKept;
        }
        let split = self.tensor
            && matches!(self.last_stage(), ResidentEngine::Mixed(engine) if engine.drafts_split_only());
        if self.tensor {
            let last = self.stages.len();
            let mut kept = 0;
            for (rank, engine) in std::iter::once(&mut self.engine)
                .chain(self.stages.iter_mut())
                .enumerate()
            {
                if let ResidentEngine::Mixed(engine) = engine {
                    engine.detach_drafter_mlp();
                    if split {
                        kept += usize::from(engine.keep_detached_rank());
                    } else if rank < last {
                        // a helper holds no rank of a drafter that is not split
                        drop(engine.detach_drafter());
                    }
                }
            }
            self.drafter_feed_forwards = None;
            if split {
                eprintln!(
                    "tenta-backend-amd drafter split=detached kept=over-{} ranks_kept={kept}",
                    last + 1
                );
                return DetachedDrafter::SplitKept;
            }
        }
        // a Gemma 4 drafter split over the group: every helper's share dropped, the drafter card's returned (a rank's
        // share, which attaches no more)
        if self.tensor {
            let last = self.stages.len();
            for (rank, engine) in std::iter::once(&mut self.engine)
                .chain(self.stages.iter_mut())
                .enumerate()
            {
                if rank < last
                    && let ResidentEngine::Dense(engine) = engine
                {
                    drop(
                        engine
                            .gemma4_program_mut()
                            .and_then(crate::kernels::gemma4::Gemma4Engine::detach_dflash),
                    );
                }
            }
        }
        if let ResidentEngine::Dense(engine) = self.last_stage()
            && let Some(drafter) = engine
                .gemma4_program_mut()
                .and_then(crate::kernels::gemma4::Gemma4Engine::detach_dflash)
        {
            return DetachedDrafter::Gemma4(drafter);
        }
        if let ResidentEngine::Mixed(engine) = self.last_stage()
            && let Some(drafter) = engine.detach_shared_drafter()
        {
            return DetachedDrafter::Gemma4(drafter);
        }
        let detached = match self.last_stage() {
            ResidentEngine::Whisper(_)
            | ResidentEngine::Vision(_)
            | ResidentEngine::PostNorm(_)
            | ResidentEngine::Nano(_) => None,
            ResidentEngine::Mixed(engine) => engine.detach_drafter(),
            ResidentEngine::Dense(_) => None,
        };
        detached
            .filter(|drafter| !drafter.is_split_rank())
            .map_or(DetachedDrafter::Nothing, DetachedDrafter::Whole)
    }

    /// Every card's mixed engine of this model, in rank order, read.
    fn mixed_cards(&self) -> impl Iterator<Item = &ScheduleEngine> {
        std::iter::once(&self.engine)
            .chain(self.stages.iter())
            .filter_map(|engine| match engine {
                ResidentEngine::Mixed(engine) => Some(engine.as_ref()),
                ResidentEngine::Whisper(_)
                | ResidentEngine::Vision(_)
                | ResidentEngine::PostNorm(_)
                | ResidentEngine::Nano(_)
                | ResidentEngine::Dense(_) => None,
            })
    }

    /// **Why the split this model keeps cannot attach again now**, asked before anything moves (ABI 20:
    /// a refused `attach_drafter` has no effect): the checks a first attach makes of the model, and every
    /// card's of its rank, a seat holding positions answered `DrafterSeatsHeld` (BUSY).
    pub(crate) fn admit_kept_split(&self) -> AmdPluginResult<()> {
        self.admit_vocabulary_head()?;
        self.admit_unfenced()?;
        let mut kept = 0;
        for engine in self.mixed_cards() {
            // (a share of the shared DFlash 2 drafter split over a pair, kept as a rank is)
            if let Some(refusal) = engine.kept_share_refusal() {
                kept += 1;
                match refusal {
                    None => {}
                    Some(error) if error.kind() == io::ErrorKind::ResourceBusy => {
                        return Err(AmdPluginRefusal::DrafterSeatsHeld);
                    }
                    Some(error) => return Err(verify_refusal(&error)),
                }
                continue;
            }
            let Some(rank) = engine.kept_rank() else {
                continue;
            };
            kept += 1;
            match engine.drafter_refusal(rank) {
                None => {}
                Some(error) if error.kind() == io::ErrorKind::ResourceBusy => {
                    return Err(AmdPluginRefusal::DrafterSeatsHeld);
                }
                Some(error) => return Err(verify_refusal(&error)),
            }
        }
        if kept != self.stages.len() + 1 {
            return Err(AmdPluginRefusal::VerifyRefused(format!(
                "{kept} of the {} cards keep a rank of the split drafter",
                self.stages.len() + 1
            )));
        }
        Ok(())
    }

    /// **Attaches the split this model keeps again** (TF-P02-104, 2026-11-20): every card's rank where it
    /// is, no copy and nothing made again, then what a first attach sets beside the drafter (the
    /// feed-forwards' outcome, the lossy decode mode's head copies, every card drafting). A card that
    /// refuses has every card's rank kept again.
    ///
    /// # Errors
    ///
    /// A card's refusal of its rank; [`Self::admit_kept_split`] is asked first.
    pub(crate) fn attach_kept_split(&mut self) -> AmdPluginResult<()> {
        let mut attached = 0;
        let mut outcome = Ok(());
        let shares = self.mixed_cards().any(ScheduleEngine::keeps_a_share);
        for engine in self.mixed_cards_mut() {
            let again = if shares {
                engine.attach_kept_share()
            } else {
                engine.attach_kept_rank()
            };
            if let Err(error) = again {
                outcome = Err(if error.kind() == io::ErrorKind::ResourceBusy {
                    AmdPluginRefusal::DrafterSeatsHeld
                } else {
                    verify_refusal(&error)
                });
                break;
            }
            attached += 1;
        }
        if outcome.is_err() {
            for engine in self.mixed_cards_mut().take(attached) {
                if shares {
                    engine.keep_detached_share();
                } else {
                    engine.keep_detached_rank();
                }
            }
            return outcome;
        }
        // (the shared drafter's split drafts on every rank, as its first attach set it: no feed-forward halves, no head
        // copies of the older drafter)
        if shares {
            self.set_group_drafts(true);
            eprintln!("tenta-backend-amd drafter split=attached-again shares={attached}");
            return Ok(());
        }
        if self.tensor {
            self.share_drafter_mlp();
        }
        self.build_draft_heads();
        self.set_group_drafts(true);
        eprintln!("tenta-backend-amd drafter split=attached-again ranks={attached}");
        Ok(())
    }

    /// **Drops the split drafter's ranks this model keeps** (the drafter is released, or another drafter
    /// attaches in its place): every card gives back what its rank held. Answers whether any was kept.
    pub(crate) fn drop_kept_split(&mut self) -> bool {
        let mut dropped = false;
        for engine in self.mixed_cards_mut() {
            dropped |= engine.drop_kept_rank();
            dropped |= engine.drop_kept_share();
        }
        dropped
    }

    /// **The engine a drafter attaches to**: the whole model's, or the last stage of a spanned one,
    /// which holds the head the drafter proposes through (multi-GPU slice E2).
    fn drafting_engine(&self) -> &ResidentEngine {
        // the shared rule the host loads the drafter by (`tenta_tensor_parallel::drafter`): the
        // last stage or rank
        match tenta_tensor_parallel::drafter::drafter_rank(self.stages.len() + 1) {
            Ok(rank) if rank > 0 => self.stages.get(rank - 1).unwrap_or(&self.engine),
            _ => &self.engine,
        }
    }

    /// The `gpu_id` of the card a drafter must be resident on.
    fn drafting_card(&self) -> u64 {
        if let ResidentEngine::Nano(pair) = &self.engine {
            return u64::from(pair.drafting_card());
        }
        if self.spanned() {
            u64::from(self.drafting_engine().card().gpu_id())
        } else {
            self.physical
        }
    }

    /// **The drafter's target layers a spanned model's first stage hands over** (multi-GPU slice
    /// E2): those before the last stage's first layer. Refused for a span of more than two stages
    /// (the middle one would forward them) and for more than a seam carries; empty when the model
    /// is not spanned.
    fn shipped_captures(&self, target_layers: &[u32]) -> AmdPluginResult<Vec<usize>> {
        // a tensor-parallel group's ranks run every layer, the drafter's last rank included, so
        // nothing is handed over however many cards the group has (ADR-0049 S24-6)
        if !self.spanned() || self.tensor {
            return Ok(Vec::new());
        }
        let ResidentEngine::Mixed(last) = self.drafting_engine() else {
            return Err(AmdPluginRefusal::VerifyRefused(
                "the dense engine runs no drafter".to_owned(),
            ));
        };
        if self.stage_count() != 2 {
            return Err(AmdPluginRefusal::SpanRefused(
                "a drafter drafts beside a model spanned over two cards in this build".to_owned(),
            ));
        }
        let start = last.layer_range().start;
        let shipped: Vec<usize> = target_layers
            .iter()
            .map(|layer| *layer as usize)
            .filter(|layer| *layer < start)
            .collect();
        if shipped.len() > crate::kernels::stage::SHIPPED_CAPTURES {
            return Err(AmdPluginRefusal::SpanRefused(format!(
                "the drafter captures {} layers before the last stage and a seam carries {}",
                shipped.len(),
                crate::kernels::stage::SHIPPED_CAPTURES
            )));
        }
        Ok(shipped)
    }

    /// **Drafts after `last_token` on `slot`** (ABI 20 group 22, `draft`): up to `out.len()` of
    /// the drafter's block proposals, the target seat untouched. Answers how many were written.
    pub fn draft(&mut self, slot: u32, last_token: u32, out: &mut [u32]) -> AmdPluginResult<usize> {
        crate::kernels::round_clock::mark("draft.enter", 0);
        // a greedy draft: the seat drafts under no draw from now on (ABI 46)
        let seat = self.seat_of(slot)?.index();
        // a seat the host's gate let go drafts nothing until its next request (ABI 86)
        if self.drafting_let_go(seat) {
            return Ok(0);
        }
        for stage in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            if let ResidentEngine::Mixed(engine) = stage {
                engine.drawn_drafts().set(seat, None);
            }
        }
        let answered = self.draft_word(slot, last_token, out);
        crate::kernels::round_clock::mark("draft.exit", 0);
        answered
    }

    /// **The host's gate let `slot`'s request go** (ABI 86 group 22, `let_go_drafting`): on every card of the model (a
    /// group's ranks each hold a share of Gemma 4's drafter), the mixed engine's feed note and shared drafter and Gemma 4's
    /// drafter let the seat go now. Nothing where no drafter is attached.
    pub fn let_go_drafting(&mut self, slot: u32) -> AmdPluginResult<()> {
        let seat = self.seat_of(slot)?.index();
        for stage in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            match stage {
                ResidentEngine::Mixed(engine) => engine.let_go_drafting(seat),
                ResidentEngine::Dense(engine) => {
                    if let Some(drafter) = engine
                        .gemma4_program_mut()
                        .and_then(|program| program.dflash_mut())
                    {
                        drafter.let_go_for_good(seat);
                    }
                }
                ResidentEngine::Nano(pair) => pair.let_go_drafting(seat),
                _ => {}
            }
        }
        Ok(())
    }

    /// **Whether the host's gate let `seat`'s request go** on a card whose engine keeps the mark (the mixed engine's,
    /// `ScheduleEngine::drafting_let_go`): its drafts write nothing. Gemma 4's drafter holds no context of such a seat.
    fn drafting_let_go(&self, seat: usize) -> bool {
        std::iter::once(&self.engine).chain(self.stages.iter()).any(
            |stage| matches!(stage, ResidentEngine::Mixed(engine) if engine.drafting_let_go(seat)),
        )
    }

    /// **Stops (or resumes) the drafts run ahead of verify passes on every card** (ABI 46): a pass
    /// whose tokens the host chooses from its rows leaves selection words that are not its commits.
    pub(crate) fn set_ahead_off(&mut self, off: bool) {
        for stage in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            if let ResidentEngine::Mixed(engine) = stage {
                engine.set_ahead_off(off);
            }
        }
    }

    /// **Drafts after `last_token` on `slot` under a draw** (ABI 46 group 42, `draft_sampled`):
    /// [`Self::draft`] with every proposal drawn from the drafter's candidates under `params` (the
    /// counter of the first proposal; the seat's draw kept for the drafts run ahead after its
    /// verifies), each answered as its record. A proposal the drafter made without candidates is
    /// answered as the point mass on its token.
    pub fn draft_drawn(
        &mut self,
        slot: u32,
        last_token: u32,
        params: &tenta_device::plugin::repr::SamplingParamsRepr,
        out: &mut [tenta_device::plugin::repr::DraftProposalRepr],
    ) -> AmdPluginResult<usize> {
        crate::kernels::round_clock::mark("draft.enter", 0);
        let seat = self.seat_of(slot)?.index();
        if self.drafting_let_go(seat) {
            return Ok(0);
        }
        // **Gemma 4's drafter and NemoChonk Nano's head propose their greedy tokens**, each answered as the point mass on it: the host's
        // rejection sampling then accepts a proposal with the target's probability of it
        let greedy = match self.last_stage() {
            ResidentEngine::Dense(engine) => engine
                .gemma4_program_mut()
                .is_some_and(|program| program.dflash().is_some()),
            ResidentEngine::Nano(pair) => pair.has_head(),
            _ => false,
        };
        if greedy {
            let mut tokens = vec![0_u32; out.len()];
            let answered = self.draft_word(slot, last_token, &mut tokens);
            crate::kernels::round_clock::mark("draft.exit", 0);
            let written = answered?;
            for (record, token) in out.iter_mut().zip(&tokens).take(written) {
                *record = tenta_device::plugin::repr::DraftProposalRepr::point(*token);
            }
            return Ok(written);
        }
        let ResidentEngine::Mixed(engine) = self.last_stage() else {
            return Err(AmdPluginRefusal::VerifyRefused(
                "only the mixed engine drafts".to_owned(),
            ));
        };
        let position = engine.folded_positions(crate::kernels::chunk::Seat::admitted(seat));
        // every card of a group: the card that walks a split drafter's draft is any of them
        for stage in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            if let ResidentEngine::Mixed(engine) = stage {
                engine.drawn_drafts().set(seat, Some((position, *params)));
            }
        }
        let mut tokens = vec![0_u32; out.len()];
        let answered = self.draft_word(slot, last_token, &mut tokens);
        crate::kernels::round_clock::mark("draft.exit", 0);
        let written = answered?;
        let records = std::iter::once(&mut self.engine)
            .chain(self.stages.iter_mut())
            .find_map(|stage| match stage {
                ResidentEngine::Mixed(engine) => engine
                    .drawn_drafts()
                    .records(seat, position, last_token)
                    .map(<[_]>::to_vec),
                _ => None,
            })
            .unwrap_or_default();
        for (index, (record, token)) in out.iter_mut().zip(&tokens).take(written).enumerate() {
            let held = records.get(index).filter(|held| held.token == *token);
            crate::diagnostics::note_draft(held.is_some());
            *record = held
                .copied()
                .unwrap_or_else(|| tenta_device::plugin::repr::DraftProposalRepr::point(*token));
        }
        Ok(written)
    }

    fn draft_word(
        &mut self,
        slot: u32,
        last_token: u32,
        out: &mut [u32],
    ) -> AmdPluginResult<usize> {
        let seat = self.seat_of(slot)?.index();
        self.admit_not_pending(slot)?;
        if last_token as usize >= self.vocabulary || out.is_empty() {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a draft names a token outside the vocabulary or asks for nothing",
            ));
        }
        self.admit_unfenced()?;
        // **a seat promised undrafted proposes nothing** (the shared `SeatPool::store_promise_drafts`'s mark on any
        // card): the empty answer, before any ring is taken or a shadow's backing probed
        if self.mixed_cards().any(|engine| !engine.seat_drafts(seat)) {
            return Ok(0);
        }
        if self.tensor {
            let span = tenta_device::hot_trace::Span::start();
            let proposed = self.tensor_draft(seat, last_token, out.len())?;
            span.stop(tenta_device::hot_trace::Point::AmdDraftPass);
            if let Some(proposals) = proposed {
                let written = proposals.len().min(out.len());
                out.get_mut(..written)
                    .ok_or(AmdPluginRefusal::MalformedStepPayload(
                        "a draft destination",
                    ))?
                    .copy_from_slice(proposals.get(..written).unwrap_or_default());
                return Ok(written);
            }
        }
        // the positions a dense seat holds: Gemma 4's drafter drafts the block after them
        let position = self.written.get(seat).copied().flatten().unwrap_or(0) as usize;
        match self.last_stage() {
            ResidentEngine::Whisper(_) => Err(whisper_refused("drafter")),
            ResidentEngine::Vision(_) => Err(vision_refused("drafter")),
            ResidentEngine::PostNorm(_) => Err(post_norm_refused("drafter")),
            ResidentEngine::Nano(pair) => {
                if !pair.has_head() {
                    return Err(AmdPluginRefusal::VerifyRefused(
                        "NemoChonk Nano drafts with its prediction head, and none is attached"
                            .to_owned(),
                    ));
                }
                let drafted = pair.draft(seat, last_token, out.len());
                let proposed = super::nano::fencing(&mut self.fenced, drafted)?;
                for (into, token) in out.iter_mut().zip(&proposed) {
                    *into = *token;
                }
                Ok(proposed.len())
            }
            ResidentEngine::Mixed(engine) => {
                let position = engine.folded_positions(crate::kernels::chunk::Seat::admitted(seat));
                // **the shared DFlash 2 drafter** (`kernels::schedule::shared_drafter`): a seat whose context does not
                // stand at its position proposes nothing, the empty answer
                if engine.drafts_shared() {
                    if engine
                        .lacks_verify_shadow(seat)
                        .map_err(|error| AmdPluginRefusal::DraftPassFailed(error.to_string()))?
                    {
                        engine.note_draft_asked(seat);
                        return Err(AmdPluginRefusal::PoolRoomShort(
                            engine.verify_shadow_room_short(seat, 1).detail,
                        ));
                    }
                    // (an ask keeps the seat feeding the drafter: the shared idle rule)
                    engine.note_draft_asked(seat);
                    let span = tenta_device::hot_trace::Span::start();
                    let proposed = engine
                        .shared_draft(seat, position, last_token, out.len())
                        .map_err(|error| AmdPluginRefusal::DraftPassFailed(error.to_string()))?;
                    span.stop(tenta_device::hot_trace::Point::AmdDraftPass);
                    let written = proposed.len().min(out.len());
                    out.get_mut(..written)
                        .ok_or(AmdPluginRefusal::MalformedStepPayload(
                            "a draft destination",
                        ))?
                        .copy_from_slice(proposed.get(..written).unwrap_or_default());
                    return Ok(written);
                }
                // a seat the ring pool left without a ring has no proposal: the empty answer, not a refusal
                if engine.lacks_drafter_ring(seat) {
                    return Ok(0);
                }
                // nor one the budget holds no verify shadow for; its ask is noted, so the drafter
                // keeps feeding it and drafts again once the room is back
                if engine
                    .lacks_verify_shadow(seat)
                    .map_err(|error| AmdPluginRefusal::DraftPassFailed(error.to_string()))?
                {
                    engine.note_draft_asked(seat);
                    return Err(AmdPluginRefusal::PoolRoomShort(
                        engine.verify_shadow_room_short(seat, 1).detail,
                    ));
                }
                if !engine.can_draft(seat, position) {
                    return Err(AmdPluginRefusal::VerifyRefused(format!(
                        "seat {seat} has no drafter context at position {position}"
                    )));
                }
                let span = tenta_device::hot_trace::Span::start();
                let proposals = engine
                    .draft_one(seat, position, last_token, out.len())
                    .map_err(|error| AmdPluginRefusal::DraftPassFailed(error.to_string()))?;
                span.stop(tenta_device::hot_trace::Point::AmdDraftPass);
                let proposed = proposals.as_slice();
                let written = proposed.len().min(out.len());
                out.get_mut(..written)
                    .ok_or(AmdPluginRefusal::MalformedStepPayload(
                        "a draft destination",
                    ))?
                    .copy_from_slice(proposed.get(..written).unwrap_or_default());
                Ok(written)
            }
            ResidentEngine::Dense(engine) => {
                // **Gemma 4's drafter** (ADR-0016 amendment of 2026-12-07): the block after the positions the seat holds
                // past the measured row's live seats the drafter proposes nothing: the empty answer, a plain step
                if engine.gemma4_drafts_nothing() {
                    return Ok(0);
                }
                let Some(program) = engine
                    .gemma4_program_mut()
                    .filter(|program| program.dflash().is_some())
                else {
                    return Err(AmdPluginRefusal::VerifyRefused(
                        "the dense engine runs no drafter".to_owned(),
                    ));
                };
                let span = tenta_device::hot_trace::Span::start();
                let proposals = program
                    .draft(&[(seat, position, last_token)], out.len())
                    .map_err(|error| AmdPluginRefusal::DraftPassFailed(error.to_string()))?;
                span.stop(tenta_device::hot_trace::Point::AmdDraftPass);
                let proposed = proposals.first().map_or(&[][..], Vec::as_slice);
                let written = proposed.len().min(out.len());
                out.get_mut(..written)
                    .ok_or(AmdPluginRefusal::MalformedStepPayload(
                        "a draft destination",
                    ))?
                    .copy_from_slice(proposed.get(..written).unwrap_or_default());
                Ok(written)
            }
        }
    }

    /// **ABI 30 group 31's `prefill_rows`** (ADR-0058): one prompt chunk on each named seat, every
    /// chunk bit for bit what the ordinary prefill of that chunk computes.
    ///
    /// Every chunk is admitted before any runs — its seat named once, not waiting for a verify's
    /// commit, its tokens inside the vocabulary and its positions inside the window, then by its
    /// engine as its own pass admits it (the positions its seat holds, its padded run inside the
    /// cache, no frozen block) — so a refusal of any of those has no effect. The chunks then run on the road the ordinary prefill takes, one after
    /// another, each through [`Self::step_into`]: the same engine words with the same arguments,
    /// so each answers what its own `execute` would. A chunk that decides writes its row into the
    /// next destination; one that does not answers into a scratch row nothing reads. A failure
    /// after a chunk ran leaves that seat where its engine's fold says, which the next word on it
    /// is held to.
    pub(crate) fn prefill_rows(
        &mut self,
        chunks: &[SeatPrefillChunk],
        rows: &mut [&mut [f32]],
    ) -> AmdPluginResult<usize> {
        let mut answers: Vec<RowAnswer<'_>> =
            rows.iter_mut().map(|row| RowAnswer::Row(row)).collect();
        self.prefill_answers(chunks, &mut answers)
    }

    /// **ABI 72 group 48's `prefill_chunk_run`** (the ADR-0013 amendments of 2026-12-04 and 2026-12-08): one seat's
    /// consecutive chunks, admitted whole at the boundary (`repr::admit_prefill_chunk_run`), each bit for bit the
    /// [`Self::prefill_rows`] call of that one chunk. Where the engine runs a lone prompt's joined words in one pass
    /// (Gemma 4's FP8 prompt on a whole card or every rank of an in-process pair, and the mixed engine's routed stream
    /// on one card or every rank of an in-process group, `joined_prompt_words`), whole words that decide nothing and the chunk after them, up to the widest
    /// word, run as one chunk: on Gemma 4 every wave of that pass is cut on the word grid and every row reads what its
    /// own word's pass reads (`a_wide_waves_rows_are_its_pieces_rows_bit_for_bit`); on the routed stream a row answers
    /// the same bits in a pass of either width (`qwen4_rows_bits_do_not_depend_on_the_prompt_pass`). A pair is offered only where its seat's
    /// rings are promised for the joined word (`promises_joined_run`), and a joined pass still refused (an ordinary
    /// `BUSY`, nothing moved) runs its two chunks one after the other. `completed` counts the chunks written whole,
    /// whatever the answer.
    pub(crate) fn prefill_chunk_run(
        &mut self,
        chunks: &[SeatPrefillChunk],
        rows: &mut [&mut [f32]],
        completed: &std::cell::Cell<usize>,
    ) -> AmdPluginResult<()> {
        let answer = self.prefill_chunk_run_joined(chunks, rows, completed);
        // (the run's pass scratch goes back as the one spare, a room road's to give: ADR-0067 amendment of 2026-12-08)
        for card in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            if let ResidentEngine::Dense(engine) = card {
                engine.settle_pass_scratch();
            }
        }
        answer
    }

    /// [`Self::prefill_chunk_run`]'s chunks, whole words and the chunk after them joined, up to the widest word, where
    /// every card runs them as one wave: Gemma 4's pairs on the dense engine, and on the mixed engine's routed stream
    /// (Qwen4-35B-A3B on one card or every rank of an in-process group) up to eight 256-row words a pass
    /// (`ScheduleEngine::joined_prompt_words`), and a pair of 2,048 rows on NemoChonk Nano's matrix units, where a row's bits
    /// do not depend on its block (`a_block_on_the_units_does_not_depend_on_its_cut`).
    fn prefill_chunk_run_joined(
        &mut self,
        chunks: &[SeatPrefillChunk],
        rows: &mut [&mut [f32]],
        completed: &std::cell::Cell<usize>,
    ) -> AmdPluginResult<()> {
        // (one card, or every rank of an in-process tensor pair, each its own words alike: a pair's ranks run the wide
        // wave too, 2026-12-08)
        let in_process_group = self.tensor && self.member.is_none() && self.member_link.is_none();
        let joined = if in_process_group || !self.spanned() {
            let mut words = std::iter::once(&self.engine)
                .chain(self.stages.iter())
                .map(|card| match card {
                    ResidentEngine::Dense(engine) => engine.joined_prompt_words(),
                    ResidentEngine::Mixed(engine) => engine.joined_prompt_words(),
                    ResidentEngine::Nano(pair) => pair.joined_prompt_words(),
                    _ => None,
                });
            let first = words.next().flatten();
            words.all(|other| other == first).then_some(first).flatten()
        } else {
            None
        };
        let mut rows = rows.iter_mut();
        let mut at = 0_usize;
        while let Some(chunk) = chunks.get(at) {
            // **the chunks one pass joins**: whole words that decide nothing, then the chunk after them, no wider than
            // the widest word
            let joins = joined.map_or(1, |(word, widest)| {
                let mut count = 1;
                let mut joined_rows = chunk.tokens.len();
                while let Some(next) = chunks.get(at + count) {
                    let last = &chunks[at + count - 1];
                    if last.decides
                        || last.tokens.len() != word
                        || joined_rows + next.tokens.len() > widest
                    {
                        break;
                    }
                    joined_rows += next.tokens.len();
                    count += 1;
                }
                // (and no more than every card's cache holds at the joined pass's padding: a piece resumed near the
                // window's end whose words fit alone may pad past it once joined, so the join shrinks, down to the
                // chunk alone; the review of the pair's wide passes, its second High, on one card as on a group)
                let base = usize::try_from(chunk.first).unwrap_or(usize::MAX);
                while count > 1 {
                    let tokens = chunks[at..at + count]
                        .iter()
                        .map(|piece| piece.tokens.len())
                        .sum();
                    if self.joined_pass_fits(base, tokens, widest) {
                        break;
                    }
                    count -= 1;
                }
                count
            });
            let group = &chunks[at..at + joins];
            let joined_rows: usize = group.iter().map(|piece| piece.tokens.len()).sum();
            // (a pair is offered only where its seat's rings are promised for it on every card that runs it, before
            // they meet: the joined pass's own first ask, a granted promise kept where another card refused)
            let mut promised = |rows: usize| {
                std::iter::once(&mut self.engine)
                    .chain(self.stages.iter_mut())
                    .fold(true, |all, card| {
                        // (and its wide wave's rows: a whole card maps them as the pass scratch record of `P`, ADR-0067
                        // amendment of 2026-12-08; a card short of them runs the words one a pass)
                        let granted = match card {
                            ResidentEngine::Dense(engine) => {
                                engine.promises_joined_run(chunk.slot as usize, rows)
                                    && engine.takes_pass_scratch().unwrap_or(false)
                            }
                            // (the mixed engine's buffers are cut for its joined pass, and the pass makes its own room;
                            // NemoChonk Nano's block is priced at its widest)
                            ResidentEngine::Mixed(_) | ResidentEngine::Nano(_) => true,
                            _ => false,
                        };
                        all && granted
                    })
            };
            if joins > 1 && promised(joined_rows) {
                let last = &group[joins - 1];
                let joined_chunk = SeatPrefillChunk {
                    tokens: group
                        .iter()
                        .flat_map(|piece| piece.tokens.iter().copied())
                        .collect(),
                    decides: last.decides,
                    ..chunk.clone()
                };
                let mut destination: Vec<&mut [f32]> = Vec::new();
                if last.decides {
                    let row = rows.next().ok_or(AmdPluginRefusal::MalformedStepPayload(
                        "a prompt chunk run's destination",
                    ))?;
                    destination.push(&mut **row);
                }
                self.set_joined_pass(joined.map(|(_, widest)| widest));
                let answered =
                    self.prefill_rows(std::slice::from_ref(&joined_chunk), &mut destination);
                self.set_joined_pass(None);
                match answered {
                    Ok(_) => {
                        completed.set(completed.get() + joins);
                        at += joins;
                        continue;
                    }
                    Err(refusal)
                        if refusal.status() == tenta_device::plugin::status::Status::BUSY =>
                    {
                        // the joined pass moved nothing: its chunks run one a pass below
                        if last.decides {
                            let row =
                                destination
                                    .pop()
                                    .ok_or(AmdPluginRefusal::MalformedStepPayload(
                                        "a prompt chunk run's destination",
                                    ))?;
                            for piece in &group[..joins - 1] {
                                self.prefill_rows(std::slice::from_ref(piece), &mut [])?;
                                completed.set(completed.get() + 1);
                            }
                            self.prefill_rows(std::slice::from_ref(last), &mut [row])?;
                            completed.set(completed.get() + 1);
                            return Ok(());
                        }
                    }
                    Err(refusal) => return Err(refusal),
                }
            }
            let mut destination: Vec<&mut [f32]> = Vec::new();
            if chunk.decides {
                let row = rows.next().ok_or(AmdPluginRefusal::MalformedStepPayload(
                    "a prompt chunk run's destination",
                ))?;
                destination.push(&mut **row);
            }
            self.prefill_rows(std::slice::from_ref(chunk), &mut destination)?;
            completed.set(completed.get() + 1);
            at += 1;
        }
        Ok(())
    }

    /// **Whether a joined pass of `widest` rows over `tokens` prompt tokens at `base` stays inside every card's cache**
    /// (`ScheduleEngine::joined_pass_fits`, its padding included); the dense engine pads a joined wave no further than
    /// its words alone (`chunk::dense_prompt_reach` cuts at the same 256-row pieces), so it always does.
    fn joined_pass_fits(&self, base: usize, tokens: usize, widest: usize) -> bool {
        std::iter::once(&self.engine)
            .chain(self.stages.iter())
            .all(|card| match card {
                ResidentEngine::Mixed(engine) => engine.joined_pass_fits(base, tokens, widest),
                _ => true,
            })
    }

    /// **The rows the mixed engine's joined words take a pass** (`ScheduleEngine::set_joined_pass`), on every card that
    /// runs them; the dense engine reads its joined pass from the words' own length.
    fn set_joined_pass(&mut self, rows: Option<usize>) {
        for card in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            if let ResidentEngine::Mixed(engine) = card {
                engine.set_joined_pass(rows);
            }
        }
    }

    /// **[`Self::prefill_rows`] with a greedy pick in place of any deciding chunk's row**
    /// (ADR-0063, ABI 32 `prefill_greedy`), on a model that answers picks on the card: a packed
    /// group's picks are made on the card; a chunk on its own road answers its row into scratch and
    /// its pick is that row's scan.
    pub(crate) fn prefill_answers(
        &mut self,
        chunks: &[SeatPrefillChunk],
        rows: &mut [RowAnswer<'_>],
    ) -> AmdPluginResult<usize> {
        self.admit_vocabulary_head()?;
        for chunk in chunks {
            self.ensure_seat(chunk.slot)?;
        }
        let deciding = chunks.iter().filter(|chunk| chunk.decides).count();
        if chunks.is_empty() || rows.len() != deciding || !answers_fit(rows, self.vocabulary) {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a batched prefill answers one vocabulary-wide row per deciding chunk",
            ));
        }
        if rows.iter().any(RowAnswer::is_pick) && !self.picks_on_card(rows.len()) {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a greedy pick asked of a model that answers rows only",
            ));
        }
        let mut seats = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let seat = self.seat_of(chunk.slot)?.index();
            if seats.contains(&seat) || chunk.tokens.is_empty() {
                return Err(AmdPluginRefusal::MalformedStepPayload(
                    "a batched prefill names one seat twice or a chunk of no tokens",
                ));
            }
            seats.push(seat);
            self.admit_not_pending(chunk.slot)?;
            let count = chunk.tokens.len();
            let end = chunk.first.checked_add(count as u64).ok_or(
                AmdPluginRefusal::PositionOutsideWindow {
                    first: chunk.first,
                    count,
                    window: self.window,
                },
            )?;
            if (self.window != 0 && end > self.window) || u32::try_from(end).is_err() {
                return Err(AmdPluginRefusal::PositionOutsideWindow {
                    first: chunk.first,
                    count,
                    window: self.window,
                });
            }
            if chunk
                .tokens
                .iter()
                .any(|token| *token as usize >= self.vocabulary)
            {
                return Err(AmdPluginRefusal::MalformedStepPayload(
                    "a batched prefill carries a token outside the vocabulary",
                ));
            }
        }
        // **Every chunk is admitted by its engine before any runs** (the review's H1): what each
        // chunk's own pass would refuse — its padded positions, the positions its seat holds, a
        // frozen block — refuses the call with nothing moved. Only a fault inside a dispatch (a
        // pool run dry under a promise, a lost device) can still stop a call part-way.
        for (chunk, seat) in chunks.iter().zip(&seats) {
            let seat = crate::kernels::chunk::Seat::admitted(*seat);
            let first = usize::try_from(chunk.first).map_err(|_| {
                AmdPluginRefusal::PositionOutsideWindow {
                    first: chunk.first,
                    count: chunk.tokens.len(),
                    window: self.window,
                }
            })?;
            let admitted = match &self.engine {
                // **A speech decoder's prompt chunk runs its step word's own pass** (its lone road,
                // `step_chunk`; a speech model packs nothing), admitted by that word's own rule: the
                // host sends every prompt chunk through this group where it is offered
                // (`ModelStepExecutor::prefills_rows`), so a speech prompt must not refuse here
                ResidentEngine::Whisper(_) => {
                    admit_speech_step(
                        chunk.first,
                        self.written.get(seat.index()).copied().flatten(),
                    )?;
                    Ok(())
                }
                ResidentEngine::Vision(_) => {
                    return Err(vision_refused("prompt words"));
                }
                ResidentEngine::PostNorm(_) => {
                    return Err(post_norm_refused("prompt words"));
                }
                ResidentEngine::Nano(pair) => {
                    pair.admit(seat.index(), chunk.first, &chunk.tokens)?;
                    Ok(())
                }
                ResidentEngine::Mixed(engine) => {
                    engine.admit_prompt_chunk(seat, first, chunk.tokens.len())
                }
                ResidentEngine::Dense(engine) => {
                    engine.admit_prompt_chunk(seat, first, chunk.tokens.len())
                }
            };
            admitted.map_err(|error| device_refusal(&error))?;
        }
        // **Where each chunk's prompt ends reaches the drafter's card** (ABI 48) for the call alone:
        // a prompt pass whose runs the drafter's window will not hold at their prompts' ends is
        // passed over there, and no other road sees a prompt end.
        let ends: Vec<(usize, usize)> = chunks
            .iter()
            .zip(&seats)
            .filter_map(|(chunk, seat)| {
                usize::try_from(chunk.prompt_end)
                    .ok()
                    .map(|end| (*seat, end))
            })
            .collect();
        self.set_prompt_ends(&ends);
        // **a lone chunk's cut budget** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its layers):
        // its pass may stop at a layer's end on a whole card's Gemma 4 program, answering the ordinary `BUSY` recorded
        // `a step is in flight: a-prompt-pass-cut` with nothing committed; every other road runs it whole. **A packed
        // call's** (ABI 82, the amendment of 2026-12-11 on a packed call's cut): the mixed engine's packed pass of
        // several seats' chunks takes the one budget the admission held equal on every chunk
        let whole_card = !self.tensor && !self.spanned() && !self.piped();
        // (a lone chunk's on the mixed engine's in-process tensor group too: every rank cuts at the layer its rank 0
        // chose, `tensor::order_group_cut`)
        let in_process_group = self.tensor
            && self.member.is_none()
            && self.member_link.is_none()
            && matches!(&self.engine, ResidentEngine::Mixed(engine) if engine.keeps_cut_regions());
        let cut = match chunks {
            [chunk] if chunk.cut_ms > 0 && (whole_card || in_process_group) => {
                Some(std::time::Duration::from_millis(u64::from(chunk.cut_ms)))
            }
            // (only a call that runs as one packed pass: a call of several groups or lone chunks runs whole)
            [first, rest @ ..]
                if first.cut_ms > 0
                    && whole_card
                    && rest.iter().all(|chunk| chunk.cut_ms == first.cut_ms)
                    && self.packs_as_one_cut_pass(chunks) =>
            {
                Some(std::time::Duration::from_millis(u64::from(first.cut_ms)))
            }
            _ => None,
        };
        // (and on the mixed engine on one card, `ScheduleEngine::cuts_prompt_passes`)
        self.set_prompt_cut(cut);
        let answered = self.prefill_admitted(chunks, &seats, rows);
        self.set_prompt_cut(None);
        self.set_prompt_ends(&[]);
        answered
    }

    /// **A word that moves `slot`'s seat gives up the prompt pass a cut left on it** (ABI 80): the pass's next call
    /// runs from its first layer.
    pub(super) fn drop_prompt_cut(&mut self, slot: u32) {
        let Ok(seat) = self.seat_of(slot) else {
            return;
        };
        let seat = seat.index();
        for card in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            match card {
                ResidentEngine::Dense(engine) => engine.gemma4_drop_cut_of(seat),
                ResidentEngine::Mixed(engine) => engine.drop_cut_of(seat),
                ResidentEngine::Nano(pair) => pair.drop_stopped(seat),
                _ => {}
            }
        }
    }

    /// **The cut budget of the prompt word about to run on this card** (ABI 80), and on every rank of a tensor group
    /// (whose rank 0 chooses the layers), `None` after it.
    fn set_prompt_cut(&mut self, budget: Option<std::time::Duration>) {
        let ranks = if self.tensor { self.stages.len() } else { 0 };
        for card in std::iter::once(&mut self.engine).chain(self.stages.iter_mut().take(ranks)) {
            match card {
                ResidentEngine::Dense(engine) => engine.set_prompt_cut(budget),
                ResidentEngine::Mixed(engine) => engine.set_prompt_cut(budget),
                _ => {}
            }
        }
    }

    /// **The prompt ends of a call on every card that runs its passes** (ABI 48): one card, or
    /// every rank of an in-process tensor group; a pipeline span keeps following every pass (its
    /// drafter reads what a seam hands it).
    fn set_prompt_ends(&mut self, ends: &[(usize, usize)]) {
        if self.piped() || (self.spanned() && !self.tensor) {
            return;
        }
        for card in std::iter::once(&mut self.engine).chain(self.stages.iter_mut()) {
            match card {
                ResidentEngine::Mixed(engine) => engine.set_prompt_ends(ends),
                // Gemma 4's drafter: a prompt past where a lone request last stopped drafting builds no context
                ResidentEngine::Dense(engine) => engine.set_gemma4_prompt_ends(ends),
                _ => {}
            }
        }
    }

    /// The admitted chunks of NemoChonk Nano's seats as one call, which its engine packs into blocks and stops behind a
    /// layer once the chunks' cut budget is over (ABI 80 and 82): the call then answers the ordinary `BUSY` of a cut pass,
    /// no seat has moved, and the same chunks go on from there. A refusal before the first block moves nobody either, and
    /// any later one ends the engine.
    fn prefill_nano(
        &mut self,
        chunks: &[SeatPrefillChunk],
        seats: &[usize],
        rows: &mut [RowAnswer<'_>],
    ) -> AmdPluginResult<usize> {
        let ResidentEngine::Nano(pair) = &mut self.engine else {
            return Err(super::nano::nano_refused("prompt pass"));
        };
        let runs = chunks.iter().zip(seats);
        let runs = runs.map(|(chunk, &seat)| super::nano::NanoChunk {
            seat,
            first: chunk.first,
            tokens: &chunk.tokens,
            last: chunk.decides,
            prompt_end: usize::try_from(chunk.prompt_end)
                .ok()
                .filter(|&end| end as u64 >= chunk.first + chunk.tokens.len() as u64),
        });
        let runs = runs.collect::<Vec<_>>();
        let budget = chunks.first().map_or(0, |chunk| chunk.cut_ms);
        let cuts = budget > 0 && chunks.iter().all(|chunk| chunk.cut_ms == budget);
        let left = cuts.then(|| std::time::Duration::from_millis(u64::from(budget)));
        let ran = super::nano::fencing(&mut self.fenced, pair.prompt(&runs, left))?;
        let (answered, elapsed) = ran.ok_or(AmdPluginRefusal::StepInFlight(
            crate::kernels::gemma4::PROMPT_PASS_CUT,
        ))?;
        let asked = answered
            .iter()
            .zip(chunks)
            .filter(|(_, chunk)| chunk.decides);
        for (into, (row, _)) in rows.iter_mut().zip(asked) {
            super::nano::put_prompt(into, row.as_deref())?;
        }
        for (chunk, seat) in chunks.iter().zip(seats) {
            self.mark_written(*seat, Some(chunk.first + chunk.tokens.len() as u64));
        }
        apply_occupancy(&mut self.occupancy, seats, Some(elapsed));
        Ok(rows.len())
    }

    /// [`Self::prefill_answers`] past its admission: every chunk admitted by its engine, run.
    fn prefill_admitted(
        &mut self,
        chunks: &[SeatPrefillChunk],
        seats: &[usize],
        rows: &mut [RowAnswer<'_>],
    ) -> AmdPluginResult<usize> {
        if matches!(self.engine, ResidentEngine::Nano(_)) {
            return self.prefill_nano(chunks, seats, rows);
        }
        let deciding = chunks.iter().filter(|chunk| chunk.decides).count();
        // **A refusal before any group or chunk ran is the call's refusal; after one, `PARTIAL`**
        // (the ordinary `BUSY` contract, `plugin::error`): an ordinary `BUSY` of the first group or
        // chunk (a room shortfall, a dry state pool) moved nothing, so the call answers it and the
        // host asks again; anything else, or anything once a group or chunk ran, answers `PARTIAL`
        // and the host abandons the seats it named. The host falls back to each seat's own chunk and
        // refuses there by the seat's poisoned state, so the cause is named here once (and in the
        // group 39 record).
        let mut ran = false;
        let partial = |ran: bool, refusal: AmdPluginRefusal| {
            let answered = prefill_rows_failure(ran, refusal);
            if answered.status() == tenta_device::plugin::status::Status::PARTIAL {
                eprintln!("tenta-backend-amd prefill_rows {answered}");
            }
            answered
        };
        // **The narrower chunks pack** (TF-P02-100): every group of two or more that fits one pass
        // of the engine runs as one packed pass; every other chunk runs on its own road.
        let groups = self.packed_groups(chunks);
        let mut packed = vec![false; chunks.len()];
        // each deciding chunk's destination, in chunk order
        let row_of: Vec<Option<usize>> = chunks
            .iter()
            .scan(0_usize, |next, chunk| {
                Some(chunk.decides.then(|| {
                    *next += 1;
                    *next - 1
                }))
            })
            .collect();
        for group in &groups {
            let planned: Vec<(crate::kernels::chunk::Seat, &[u32], usize, bool)> = group
                .iter()
                .map(|index| {
                    let chunk = &chunks[*index];
                    (
                        crate::kernels::chunk::Seat::admitted(seats[*index]),
                        chunk.tokens.as_slice(),
                        chunk.first as usize,
                        chunk.decides,
                    )
                })
                .collect();
            let wanted: Vec<usize> = group.iter().filter_map(|index| row_of[*index]).collect();
            let mut destinations: Vec<RowAnswer<'_>> = rows
                .iter_mut()
                .enumerate()
                .filter(|(at, _)| wanted.contains(at))
                .map(|(_, row)| row.reborrow())
                .collect();
            // **a road that answers rows only is asked no pick** (a tensor group's or the dense
            // engine's packed pass): refused as it is, before the seats' occupancy moves, and after a
            // group ran as the call's `PARTIAL`
            if (self.tensor || matches!(self.engine, ResidentEngine::Dense(_)))
                && destinations
                    .iter()
                    .any(|answer| !matches!(answer, RowAnswer::Row(_)))
            {
                let refusal = AmdPluginRefusal::MalformedStepPayload(
                    "a pick asked of a road that answers rows only",
                );
                return Err(if ran { partial(true, refusal) } else { refusal });
            }
            let group_seats: Vec<usize> = group.iter().map(|index| seats[*index]).collect();
            let before: Vec<u64> = group_seats
                .iter()
                .map(|seat| self.occupancy.get(*seat).copied().unwrap_or(0))
                .collect();
            apply_occupancy(&mut self.occupancy, &group_seats, None);
            let answered = if self.tensor {
                rows_only(&mut destinations).and_then(|mut destinations| {
                    self.tensor_prefill_packed(&planned, &mut destinations)
                })
            } else {
                match &mut self.engine {
                    // a speech model packs nothing (`packed_groups`): its chunks run on their lone
                    // road below, so no group of one reaches this pass
                    ResidentEngine::Whisper(_) => {
                        return Err(whisper_refused("a packed prompt pass"));
                    }
                    ResidentEngine::Vision(_) => {
                        return Err(vision_refused("prompt words"));
                    }
                    ResidentEngine::PostNorm(_) => {
                        return Err(post_norm_refused("prompt words"));
                    }
                    ResidentEngine::Nano(_) => {
                        return Err(super::nano::nano_refused("packed prompt pass"));
                    }
                    ResidentEngine::Mixed(engine) => engine
                        .prefill_packed_answers(&planned, &mut destinations)
                        .map_err(|error| device_refusal(&error)),
                    ResidentEngine::Dense(engine) => {
                        rows_only(&mut destinations).and_then(|mut rows| {
                            engine
                                .prefill_packed(&planned, &mut rows)
                                .map_err(|error| device_refusal(&error))
                        })
                    }
                }
            };
            let elapsed = match answered {
                Ok(elapsed) => elapsed,
                Err(refusal) => {
                    let answered = partial(ran, refusal);
                    if answered.status() != tenta_device::plugin::status::Status::PARTIAL {
                        // nothing ran: every seat reports what it reported before the call
                        for (seat, word) in group_seats.iter().zip(before) {
                            if let Some(slot) = self.occupancy.get_mut(*seat) {
                                *slot = word;
                            }
                        }
                    }
                    return Err(answered);
                }
            };
            ran = true;
            for index in group {
                let chunk = &chunks[*index];
                self.mark_written(seats[*index], Some(chunk.first + chunk.tokens.len() as u64));
                packed[*index] = true;
            }
            apply_occupancy(&mut self.occupancy, &group_seats, Some(elapsed));
        }
        let mut scratch: Vec<f32> = Vec::new();
        let mut next = 0_usize;
        for ((chunk, seat), packed) in chunks.iter().zip(seats).zip(&packed) {
            if *packed {
                if chunk.decides {
                    next += 1;
                }
                continue;
            }
            let request = StepRequest {
                tokens: chunk.tokens.clone(),
                first_position: chunk.first,
                seat: Some(chunk.slot),
                prompt: true,
            };
            let mut pick = None;
            let into: Option<&mut [f32]> = if chunk.decides {
                let answer = rows
                    .get_mut(next)
                    .ok_or(AmdPluginRefusal::PrefillRowsPartial(
                        "a batched prefill's destinations".to_owned(),
                    ))?;
                next += 1;
                match answer {
                    RowAnswer::Row(row) => Some(&mut **row),
                    // a lone chunk's pick is the scan of its row, answered into scratch
                    RowAnswer::Pick(record) => {
                        pick = Some(record);
                        scratch.resize(self.vocabulary, 0.0);
                        Some(scratch.as_mut_slice())
                    }
                    RowAnswer::Sampled(..) | RowAnswer::Speculative(..) => {
                        return Err(AmdPluginRefusal::MalformedStepPayload(
                            "a prompt chunk answers no sampled pick",
                        ));
                    }
                }
            } else {
                // a chunk that decides nothing asks its engine for no head (no row is read)
                None
            };
            // `step_chunk` leaves the seat's occupancy unknown whatever it answers, as a lone step
            if let Err(error) = self.step_chunk(*seat, &request, into) {
                return Err(partial(ran, device_refusal(&error)));
            }
            ran = true;
            if let Some(record) = pick {
                **record = tenta_device::plugin::repr::GreedyPickRepr::of_row(&scratch);
            }
        }
        Ok(deciding)
    }

    /// **Whether a call of several chunks runs as one packed pass a cut may walk** (ABI 82): the mixed engine whole on
    /// one card, whose cut regions hold a record for every chunk, each chunk of 2 to a pass's rows, their padded widths
    /// within the packed pass, and every run past the packing split (a run is multiplied as its own pass multiplies
    /// it). A call that does not would run as several groups or lone chunks, a later one of which could stop after an
    /// earlier one committed, so it is offered no cut budget ([`Self::prefill_answers`]).
    fn packs_as_one_cut_pass(&self, chunks: &[SeatPrefillChunk]) -> bool {
        let ResidentEngine::Mixed(engine) = &self.engine else {
            return false;
        };
        if !engine.packs_prompts()
            || self.tensor
            || !self.stages.is_empty()
            || self.piped()
            || self.spanned()
            || chunks.len() < 2
            || engine
                .cut_records()
                .is_none_or(|records| chunks.len() > records)
        {
            return false;
        }
        let pass = engine.packed_rows();
        let chunk_rows = engine.model_precision().pass;
        let rows = chunks.iter().try_fold(0_usize, |rows, chunk| {
            let length = chunk.tokens.len();
            (2..=chunk_rows)
                .contains(&length)
                .then(|| rows + crate::kernels::schedule::prefill_width(length, chunk_rows))
        });
        let past_split = engine.packing_split().is_none_or(|split| {
            chunks.iter().all(|chunk| {
                crate::kernels::schedule::prefill_width(chunk.tokens.len(), chunk_rows) >= split
            })
        });
        rows.is_some_and(|rows| rows <= pass) && past_split
    }

    /// **Which chunks of a `prefill_rows` call pack into one pass together** (TF-P02-100): on a
    /// mixed engine that packs ([`crate::kernels::schedule::ScheduleEngine::packs_prompts`]) — one
    /// card, or every card of an in-process tensor pair — the chunks of at least two and fewer than
    /// a pass of tokens, in call order, first fit into passes of the engine's rows by the width
    /// each chunk's own pass is cut at. A group is two chunks or more; a chunk in no group runs on
    /// its own road. Empty for every other model.
    fn packed_groups(&self, chunks: &[SeatPrefillChunk]) -> Vec<Vec<usize>> {
        if self.piped() || (self.spanned() && !self.tensor) {
            return Vec::new();
        }
        let cards = std::iter::once(&self.engine).chain(self.stages.iter());
        let mut pass = 0_usize;
        let mut chunk_rows = 0_usize;
        let mut floor = 16_usize;
        let mut split = None;
        for card in cards {
            match card {
                ResidentEngine::Mixed(engine) if engine.packs_prompts() => {
                    pass = engine.packed_rows();
                    chunk_rows = engine.model_precision().pass;
                    split = engine.packing_split();
                    // **a call offered a cut budget runs as one packed pass where it fits one** (ABI 82): the engine
                    // cuts a pass, never a call of several, so the host's packed call beside decoders is one pass of
                    // its chunks in call order, padded to the pass's width, at most the records the cut walks
                    if engine.packed_cut_runs().is_some() && self.packs_as_one_cut_pass(chunks) {
                        return vec![(0..chunks.len()).collect()];
                    }
                }
                // one card only: a dense group packs nothing
                ResidentEngine::Dense(engine) if engine.packs_prompts() && !self.spanned() => {
                    pass = crate::kernels::working::CHUNK_TOKENS;
                    chunk_rows = crate::kernels::working::CHUNK_TOKENS;
                    floor = crate::kernels::chunk::HEAD_TOKENS;
                }
                _ => return Vec::new(),
            }
        }
        packed_groups_of(
            chunks.iter().map(|chunk| chunk.tokens.len()),
            chunk_rows,
            pass,
            floor,
            split,
        )
    }

    pub fn verify_rows(
        &mut self,
        runs: &[(u32, u64, Vec<u32>)],
        rows: &mut [&mut [f32]],
    ) -> AmdPluginResult<usize> {
        let mut answers: Vec<RowAnswer<'_>> =
            rows.iter_mut().map(|row| RowAnswer::Row(row)).collect();
        self.verify_answers(runs, &mut answers)
    }

    /// **[`Self::verify_rows`] with a greedy pick in place of any row** (ADR-0063, ABI 33
    /// `verify_greedy`), on a model that answers picks on the card ([`Self::decode_picks_on_card`],
    /// the in-process tensor group included): one answer a row, run after run; every seat effect
    /// is `verify_rows`'.
    pub fn verify_answers(
        &mut self,
        runs: &[(u32, u64, Vec<u32>)],
        answers: &mut [RowAnswer<'_>],
    ) -> AmdPluginResult<usize> {
        crate::kernels::round_clock::mark("verify.enter", 0);
        if crate::kernels::round_clock::on() {
            let rows: usize = runs.iter().map(|(_, _, tokens)| tokens.len()).sum();
            eprintln!("tenta verify_call runs={} rows={rows}", runs.len());
        }
        let answered = self.verify_word(runs, answers);
        crate::kernels::round_clock::mark("verify.exit", 0);
        answered
    }

    fn verify_word(
        &mut self,
        runs: &[(u32, u64, Vec<u32>)],
        answers: &mut [RowAnswer<'_>],
    ) -> AmdPluginResult<usize> {
        self.admit_vocabulary_head()?;
        for (slot, _, _) in runs {
            self.ensure_seat(*slot)?;
        }
        let total: usize = runs.iter().map(|(_, _, tokens)| tokens.len()).sum();
        if runs.is_empty() || answers.len() != total || !answers_fit(answers, self.vocabulary) {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a verify pass answers one vocabulary-wide row per token",
            ));
        }
        if answers.iter().any(RowAnswer::is_pick) && !self.decode_picks_on_card(answers.len()) {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a greedy pick asked of a model that answers rows only",
            ));
        }
        let mut seats = Vec::with_capacity(runs.len());
        for (slot, first, tokens) in runs {
            let seat = self.seat_of(*slot)?.index();
            if seats.contains(&seat) || tokens.is_empty() {
                return Err(AmdPluginRefusal::MalformedStepPayload(
                    "a verify pass names one seat twice or a run of no tokens",
                ));
            }
            seats.push(seat);
            self.admit_not_pending(*slot)?;
            if matches!(self.engine, ResidentEngine::Dense(_))
                && let Some(held) = self.written.get(seat).copied().flatten()
                && held != *first
            {
                return Err(AmdPluginRefusal::VerifyRefused(format!(
                    "slot {slot} holds {held} positions and a verify must start there, not at {first}"
                )));
            }
            let end = first.saturating_add(tokens.len() as u64);
            if *first == 0 || (self.window != 0 && end > self.window) || u32::try_from(end).is_err()
            {
                return Err(AmdPluginRefusal::PositionOutsideWindow {
                    first: *first,
                    count: tokens.len(),
                    window: self.window,
                });
            }
        }
        let started = std::time::Instant::now();
        self.stamp_word(runs.iter().flat_map(|(slot, first, tokens)| {
            [3, u64::from(*slot), *first]
                .into_iter()
                .chain(tokens.iter().map(|token| u64::from(*token)))
        }));
        if self.spanned() {
            // (a run on a seat any card left undrafted waits on every card before any of them runs)
            if let Some(seat) = self.undrafted_run(runs) {
                return Err(AmdPluginRefusal::VerifyUndrafted { seat });
            }
            let planned: Vec<crate::kernels::schedule::VerifyRun<'_>> = runs
                .iter()
                .map(
                    |(slot, first, tokens)| crate::kernels::schedule::VerifyRun {
                        seat: crate::kernels::chunk::Seat::admitted(*slot as usize),
                        first: *first as usize,
                        tokens,
                    },
                )
                .collect();
            let mut tokens = Vec::with_capacity(total);
            let mut streams = Vec::with_capacity(total);
            for (slot, first, run) in runs {
                for (step, token) in run.iter().enumerate() {
                    tokens.push(*token);
                    streams.push(crate::kernels::chunk::BatchStream {
                        position: (*first + step as u64) as u32,
                        region: *slot,
                    });
                }
            }
            // **The tensor group answers picks on its first card** (L12, as its steps do); a
            // pipeline span answers rows only
            let answered = if self.tensor {
                self.tensor_verify(runs, answers)
            } else {
                let mut rows = rows_only(answers)?;
                let rows = rows.as_mut_slice();
                if self.piped() {
                    self.piped_verify(runs, rows)
                } else {
                    self.through_stages(verify_refusal, |engine| match engine {
                        ResidentEngine::Whisper(_) => Err(whisper_road("verify pass")),
                        ResidentEngine::Vision(_) => Err(vision_road("verify pass")),
                        ResidentEngine::PostNorm(_) => Err(post_norm_road("verify pass")),
                        ResidentEngine::Nano(_) => Err(super::nano::nano_road("verify pass")),
                        ResidentEngine::Mixed(engine) => engine.verify_rows(&planned, rows),
                        ResidentEngine::Dense(engine) => engine.verify_rows(&tokens, &streams),
                    })
                    .and_then(|_| match self.last_stage() {
                        ResidentEngine::Whisper(_) => Err(whisper_refused("verify pass")),
                        ResidentEngine::Vision(_) => Err(vision_refused("verify pass")),
                        ResidentEngine::PostNorm(_) => Err(post_norm_refused("verify pass")),
                        ResidentEngine::Nano(_) => Err(super::nano::nano_refused("verify pass")),
                        ResidentEngine::Dense(engine) => engine
                            .run_output_head_batch_logits_rows(rows)
                            .map_err(|error| device_refusal(&error)),
                        ResidentEngine::Mixed(_) => Ok(total),
                    })
                }
            };
            match answered {
                Ok(written) if written == total => {}
                Ok(_) => {
                    apply_occupancy(&mut self.occupancy, &seats, None);
                    return Err(AmdPluginRefusal::NoResidentModel(
                        "the engine answered rows that are not one vocabulary per token",
                    ));
                }
                Err(refusal) => {
                    // (a pass refused for room another seat's verify holds, or for a seat promised undrafted,
                    // moved nothing: every seat's figure stays, as on one card)
                    if !matches!(
                        refusal,
                        AmdPluginRefusal::VerifyRoomHeld(_)
                            | AmdPluginRefusal::VerifyUndrafted { .. }
                    ) {
                        apply_occupancy(&mut self.occupancy, &seats, None);
                    }
                    return Err(refusal);
                }
            }
            for (slot, first, tokens) in runs {
                self.pending[*slot as usize] = Some((*first, tokens.len() as u64));
                self.mark_written(*slot as usize, Some(*first + tokens.len() as u64));
            }
            apply_occupancy(&mut self.occupancy, &seats, Some(started.elapsed()));
            return Ok(total);
        }
        match &mut self.engine {
            ResidentEngine::Whisper(_) => return Err(whisper_refused("verify pass")),
            ResidentEngine::Vision(_) => return Err(vision_refused("verify pass")),
            ResidentEngine::PostNorm(_) => return Err(post_norm_refused("verify pass")),
            // A verify that waits or is refused moved nothing, so every seat's figure stays.
            ResidentEngine::Nano(pair) => {
                let runs = runs.iter().zip(&seats);
                let runs =
                    runs.map(|((_, first, tokens), &seat)| (seat, *first, tokens.as_slice()));
                let ran = pair.verify(&runs.collect::<Vec<_>>(), answers);
                super::nano::fencing(&mut self.fenced, ran)?;
            }
            ResidentEngine::Mixed(engine) => {
                let planned: Vec<crate::kernels::schedule::VerifyRun<'_>> = runs
                    .iter()
                    .map(
                        |(slot, first, tokens)| crate::kernels::schedule::VerifyRun {
                            seat: crate::kernels::chunk::Seat::admitted(*slot as usize),
                            first: *first as usize,
                            tokens,
                        },
                    )
                    .collect();
                // A pass refused for room another seat's verify holds, or for a seat promised
                // undrafted, moved nothing, and leaves every seat's figure as it was; anything else
                // leaves them unknown.
                if let Err(error) = engine.verify_answers(&planned, answers) {
                    let refusal = verify_refusal(&error);
                    if !matches!(
                        refusal,
                        AmdPluginRefusal::VerifyRoomHeld(_)
                            | AmdPluginRefusal::VerifyUndrafted { .. }
                    ) {
                        apply_occupancy(&mut self.occupancy, &seats, None);
                    }
                    return Err(refusal);
                }
            }
            ResidentEngine::Dense(engine) => {
                let mut tokens = Vec::with_capacity(total);
                let mut streams = Vec::with_capacity(total);
                for (slot, first, run) in runs {
                    for (step, token) in run.iter().enumerate() {
                        tokens.push(*token);
                        streams.push(crate::kernels::chunk::BatchStream {
                            position: (*first + step as u64) as u32,
                            region: *slot,
                        });
                    }
                }
                if engine.runs_gemma4() {
                    let span = tenta_device::hot_trace::Span::start();
                    let answered = gemma4_answers(engine, &tokens, &streams, answers, true);
                    span.stop(tenta_device::hot_trace::Point::AmdVerifyPass);
                    if let Err(error) = answered {
                        apply_occupancy(&mut self.occupancy, &seats, None);
                        return Err(verify_refusal(&error));
                    }
                    for (slot, first, tokens) in runs {
                        self.pending[*slot as usize] = Some((*first, tokens.len() as u64));
                        self.mark_written(*slot as usize, Some(*first + tokens.len() as u64));
                    }
                    apply_occupancy(&mut self.occupancy, &seats, Some(started.elapsed()));
                    return Ok(total);
                }
                let span = tenta_device::hot_trace::Span::start();
                let answered = engine
                    .verify_rows(&tokens, &streams)
                    .map_err(|error| verify_refusal(&error));
                span.stop(tenta_device::hot_trace::Point::AmdVerifyPass);
                let span = tenta_device::hot_trace::Span::start();
                let answered = answered.and_then(|_| {
                    let mut rows = rows_only(answers)?;
                    engine
                        .run_output_head_batch_logits_rows(&mut rows)
                        .map_err(|error| device_refusal(&error))
                });
                span.stop(tenta_device::hot_trace::Point::AmdVerifyRead);
                match answered {
                    Ok(written) if written == total => {}
                    Ok(_) => {
                        apply_occupancy(&mut self.occupancy, &seats, None);
                        return Err(AmdPluginRefusal::NoResidentModel(
                            "the engine answered rows that are not one vocabulary per token",
                        ));
                    }
                    Err(refusal) => {
                        apply_occupancy(&mut self.occupancy, &seats, None);
                        return Err(refusal);
                    }
                }
            }
        }
        for (slot, first, tokens) in runs {
            self.pending[*slot as usize] = Some((*first, tokens.len() as u64));
            self.mark_written(*slot as usize, Some(*first + tokens.len() as u64));
        }
        apply_occupancy(&mut self.occupancy, &seats, Some(started.elapsed()));
        Ok(total)
    }

    /// **The rows one verify call of this model takes** (ABI 84): [`MUSE_GLIMMER_VERIFY_CALL_ROWS`] on Muse Glimmer's
    /// engine whole on one card (its table's eight live seats at sixteen rows each in one call,
    /// `kernels::dflash::MUSE_GLIMMER_DFLASH_VERIFY`; the engine's head reads up to `GEMMA4_HEAD_ROWS` rows a pass),
    /// [`NANO_VERIFY_CALL_ROWS`] on NemoChonk Nano's pair, the default on every other model, on a tensor group (where 128 rows moved nothing) and on a span by layers.
    pub fn verify_call_rows(&self) -> u64 {
        let muse = !self.tensor
            && self.stages.is_empty()
            && matches!(
                &self.engine,
                ResidentEngine::Dense(engine)
                    if engine.gemma4_program().is_some_and(crate::kernels::gemma4::Gemma4Engine::runs_muse)
            );
        if muse {
            MUSE_GLIMMER_VERIFY_CALL_ROWS
        } else if matches!(&self.engine, ResidentEngine::Nano(_)) {
            NANO_VERIFY_CALL_ROWS
        } else {
            tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS
        }
    }

    /// **Ends each named seat's verify, keeping the first `kept` positions of its run** (ABI 20
    /// group 22). Every commit is admitted before any seat moves.
    pub fn commit_verified(&mut self, commits: &[(u32, u64)]) -> AmdPluginResult<usize> {
        crate::kernels::round_clock::mark("commit.enter", 0);
        let answered = self.commit_word(commits);
        crate::kernels::round_clock::mark("commit.exit", 0);
        answered
    }

    fn commit_word(&mut self, commits: &[(u32, u64)]) -> AmdPluginResult<usize> {
        // the runs one commit names are the model's verify-call rows (ABI 84)
        let most = self.verify_call_rows();
        if commits.len() as u64 > most {
            return Err(AmdPluginRefusal::VerifyRefused(format!(
                "a commit of {} runs: the model's verify_call_rows is {most}",
                commits.len(),
            )));
        }
        let mut seen = Vec::with_capacity(commits.len());
        for (slot, kept) in commits {
            let seat = self.seat_of(*slot)?.index();
            let Some((_, length)) = self.pending.get(seat).copied().flatten() else {
                return Err(AmdPluginRefusal::VerifyRefused(format!(
                    "slot {slot} has no verify waiting for its commit"
                )));
            };
            // A run of one token is an ordinary step, kept as it ran, on both engines.
            if seen.contains(&seat) || *kept > length || (length == 1 && *kept != 1) {
                return Err(AmdPluginRefusal::VerifyRefused(format!(
                    "slot {slot} verified {length} positions and was asked to keep {kept}"
                )));
            }
            seen.push(seat);
        }
        if self.spanned() {
            // **Every stage commits, in stage order, before the word answers** (ADR-0038 note,
            // item 2): each keeps the same prefix of its own layers' state and cache.
            let planned: Vec<(crate::kernels::chunk::Seat, usize)> = commits
                .iter()
                .map(|(slot, kept)| {
                    (
                        crate::kernels::chunk::Seat::admitted(*slot as usize),
                        *kept as usize,
                    )
                })
                .collect();
            // **Every stage admits every commit before any stage moves** (M1): a refusal here
            // moved nothing anywhere. After it, any error of a word — the first stage's included
            // — fences the model, because a seat may already have moved.
            self.admit_unfenced()?;
            for engine in std::iter::once(&self.engine).chain(self.stages.iter()) {
                admit_commit_on(engine, &planned).map_err(|error| verify_refusal(&error))?;
            }
            let pending = self.pending.clone();
            match self.tensor {
                // a pair's cards replay their own heads' state and exchange nothing: both at once
                true => self.tensor_commit(&planned, &pending)?,
                false => {
                    self.through_stages(verify_refusal, |engine| {
                        commit_on(engine, &planned, &pending).map_err(moved)
                    })?;
                }
            }
        } else {
            match &mut self.engine {
                ResidentEngine::Whisper(_) => return Err(whisper_refused("verify pass")),
                ResidentEngine::Vision(_) => return Err(vision_refused("verify pass")),
                ResidentEngine::PostNorm(_) => return Err(post_norm_refused("verify pass")),
                ResidentEngine::Nano(pair) => {
                    let kept = commits.iter().zip(&seen);
                    let kept = kept.map(|(&(_, kept), &seat)| (seat, kept as usize));
                    let moved = pair.commit(&kept.collect::<Vec<_>>());
                    super::nano::fencing(&mut self.fenced, moved)?;
                }
                ResidentEngine::Mixed(engine) => {
                    let planned: Vec<(crate::kernels::chunk::Seat, usize)> = commits
                        .iter()
                        .map(|(slot, kept)| {
                            (
                                crate::kernels::chunk::Seat::admitted(*slot as usize),
                                *kept as usize,
                            )
                        })
                        .collect();
                    engine
                        .commit_verified(&planned)
                        .map_err(|error| verify_refusal(&error))?;
                    // the shared DFlash 2 drafter keeps the context its target kept
                    for (slot, kept) in commits {
                        let (first, _) = self.pending[*slot as usize].unwrap_or((0, 0));
                        engine.shared_drafter_keep(*slot as usize, (first + kept) as usize);
                    }
                }
                ResidentEngine::Dense(engine) => {
                    for (slot, kept) in commits {
                        let (first, _) = self.pending[*slot as usize].unwrap_or((0, 0));
                        engine
                            .truncate_sequence(
                                crate::kernels::chunk::Seat::admitted(*slot as usize),
                                (first + kept) as usize,
                            )
                            .map_err(|error| device_refusal(&error))?;
                        // Gemma 4's drafter keeps the context its target kept
                        if let Some(drafter) = engine
                            .gemma4_program_mut()
                            .and_then(crate::kernels::gemma4::Gemma4Engine::dflash_mut)
                        {
                            drafter.keep(*slot as usize, (first + kept) as usize);
                        }
                    }
                }
            }
        }
        for (slot, kept) in commits {
            let first = self.pending[*slot as usize].map_or(0, |(first, _)| first);
            self.pending[*slot as usize] = None;
            self.mark_written(*slot as usize, Some(first + kept));
        }
        Ok(commits.len())
    }

    pub fn decode_batched(
        &mut self,
        steps: &[(u32, u32, u64)],
        seats: &[usize],
        into: &mut [f32],
    ) -> AmdPluginResult<usize> {
        self.admit_vocabulary_head()?;
        for (slot, _, _) in steps {
            self.ensure_seat(*slot)?;
        }
        if steps.len().checked_mul(self.vocabulary) != Some(into.len()) {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a batch of rows wider than the bound output window",
            ));
        }
        if let ([(_, token, position)], [seat]) = (steps, seats) {
            let request = StepRequest {
                tokens: vec![*token],
                first_position: *position,
                seat: None,
                prompt: false,
            };
            self.step_into(*seat, &request, into)
                .map_err(|error| device_refusal(&error))?;
            return Ok(1);
        }
        let mut tokens = Vec::with_capacity(steps.len());
        let mut streams = Vec::with_capacity(steps.len());
        for ((_, token, position), seat) in steps.iter().zip(seats) {
            tokens.push(*token);
            streams.push(crate::kernels::chunk::BatchStream {
                position: u32::try_from(*position).map_err(|_| {
                    AmdPluginRefusal::PositionOutsideWindow {
                        first: *position,
                        count: 1,
                        window: self.window,
                    }
                })?,
                region: u32::try_from(*seat).map_err(|_| {
                    AmdPluginRefusal::MalformedStepPayload("a seat this device cannot name")
                })?,
            });
        }
        apply_occupancy(&mut self.occupancy, seats, None);
        self.stamp_batch(2, &tokens, &streams);
        // **One dispatch, so every seat it moved reports the whole batch's device time** — the
        // direct path's rule for a batched step, and the same interval: the dense engine's
        // `decode_batch`, the recurrent engine's batched step.
        let (written, elapsed) = if self.spanned() {
            let mut rows: Vec<&mut [f32]> = into.chunks_exact_mut(self.vocabulary).collect();
            self.spanned_batch(&tokens, &streams, &mut rows)?
        } else {
            match &mut self.engine {
                ResidentEngine::Vision(_) => return Err(vision_refused("step word")),
                ResidentEngine::PostNorm(_) => return Err(post_norm_refused("step word")),
                ResidentEngine::Nano(pair) => {
                    let steps = super::nano::NanoStep::of(steps, seats);
                    let rows = into.chunks_exact_mut(self.vocabulary);
                    let mut rows = rows.map(RowAnswer::Row).collect::<Vec<_>>();
                    let ran = super::nano::fencing(&mut self.fenced, pair.step(&steps, &mut rows));
                    (steps.len(), ran?)
                }
                ResidentEngine::Whisper(engine) => {
                    let elapsed = whisper_batch(engine, &self.written, steps, seats)?;
                    for (index, row) in into.chunks_exact_mut(self.vocabulary).enumerate() {
                        engine
                            .logits_into(index, row)
                            .map_err(|error| device_refusal(&error))?;
                    }
                    (steps.len(), elapsed)
                }
                ResidentEngine::Dense(engine) => {
                    let elapsed = engine
                        .decode_batch(&tokens, &streams)
                        .map_err(|error| device_refusal(&error))?;
                    let written = engine
                        .run_output_head_batch_logits_into(into)
                        .map_err(|error| device_refusal(&error))?;
                    (written, elapsed)
                }
                ResidentEngine::Mixed(engine) => {
                    let elapsed = engine
                        .decode_batch_logits_into(&tokens, &streams, into)
                        .map_err(|error| device_refusal(&error))?;
                    (steps.len(), elapsed)
                }
            }
        };
        // The refusal comes before the occupancy write: a batch the engine did not answer in full
        // is not a step whose device time this seat should report (ADR-0037).
        if written != steps.len() {
            return Err(AmdPluginRefusal::NoResidentModel(
                "the engine answered rows that are not one vocabulary per step",
            ));
        }
        for ((_, _, position), seat) in steps.iter().zip(seats) {
            self.mark_written(*seat, Some(position + 1));
        }
        apply_occupancy(&mut self.occupancy, seats, Some(elapsed));
        Ok(written)
    }
}

// ---- greedy picks (ABI 32/33 group 33, ADR-0063) ----------------------------------------------

/// Whether every answer is a pick or a row exactly `vocabulary` wide.
fn answers_fit(answers: &[RowAnswer<'_>], vocabulary: usize) -> bool {
    answers.iter().all(|answer| match answer {
        RowAnswer::Row(row) => row.len() == vocabulary,
        RowAnswer::Pick(_) | RowAnswer::Sampled(..) | RowAnswer::Speculative(..) => true,
    })
}

/// **The rows of answers that hold no pick**, for a road that answers rows only; a pick there is
/// refused (the greedy words send such a model through [`with_rows_for_picks`]).
pub(super) fn rows_only<'a>(
    answers: &'a mut [RowAnswer<'_>],
) -> AmdPluginResult<Vec<&'a mut [f32]>> {
    answers
        .iter_mut()
        .map(|answer| match answer {
            RowAnswer::Row(row) => Ok(&mut **row),
            RowAnswer::Pick(_) | RowAnswer::Sampled(..) | RowAnswer::Speculative(..) => {
                Err(AmdPluginRefusal::MalformedStepPayload(
                    "a pick asked of a road that answers rows only",
                ))
            }
        })
        .collect()
}

/// **A batched decode or a verify pass of Gemma 4's program answering `answers`** (ADR-0063, ABI 45 group 42), one
/// a stream: a greedy, sampled or speculative pick made on the card, only its record crossing; a row answered from the
/// row copied whole. A speculative row with no token to judge (a run's last, or a proposal the definition judges as
/// none) is the plain draw, as every engine answers it (`StreamDraw::judge`).
pub(super) fn gemma4_answers(
    engine: &mut crate::kernels::chunk::NativePrefillEngine,
    tokens: &[u32],
    streams: &[crate::kernels::chunk::BatchStream],
    answers: &mut [RowAnswer<'_>],
    verify: bool,
) -> io::Result<()> {
    use crate::kernels::gemma4::{Picked, RowDraw};
    // a sampled row longer than the programs draw from is drawn on the host, from its row
    let vocabulary = engine.vocabulary();
    let drawn_on_card = vocabulary <= crate::kernels::schedule::SAMPLED_PICK_MOST_ELEMENTS;
    let draws: Vec<RowDraw> = answers
        .iter()
        .map(|answer| match answer {
            RowAnswer::Row(_) => RowDraw::Row,
            RowAnswer::Pick(_) => RowDraw::Greedy,
            RowAnswer::Sampled(..) | RowAnswer::Speculative(..) if !drawn_on_card => RowDraw::Row,
            RowAnswer::Sampled(params, _) => RowDraw::Sampled(*params),
            RowAnswer::Speculative(params, proposal, _) => {
                RowDraw::speculative(*params, proposal.as_ref(), vocabulary)
            }
        })
        .collect();
    let picked = if verify {
        engine.gemma4_verify_drawn(tokens, streams, &draws)?
    } else {
        engine.gemma4_decode_drawn(tokens, streams, &draws)?
    };
    let rows = if draws.contains(&RowDraw::Row) {
        engine.gemma4_take_rows()?
    } else {
        Vec::new()
    };
    let (mut rows, mut picked) = (rows.into_iter(), picked.into_iter());
    let short =
        || io::Error::other("a Gemma 4 step answered fewer rows or picks than it was asked");
    for answer in answers.iter_mut() {
        match answer {
            RowAnswer::Row(into) => {
                let row = rows.next().ok_or_else(short)?;
                if row.len() != into.len() {
                    return Err(io::Error::other(
                        "a Gemma 4 row that is not one vocabulary wide",
                    ));
                }
                into.copy_from_slice(&row);
            }
            RowAnswer::Speculative(params, proposal, pick) if !drawn_on_card => {
                let row = rows.next().ok_or_else(short)?;
                **pick = tenta_device::plugin::repr::SpeculativePickRepr::of_row(
                    &row,
                    params,
                    proposal.as_ref(),
                );
            }
            RowAnswer::Pick(pick) => match picked.next().ok_or_else(short)? {
                Picked::Greedy(record) => **pick = record,
                Picked::Sampled(_) | Picked::Judged(_) => {
                    return Err(io::Error::other("a greedy row answered a draw"));
                }
            },
            RowAnswer::Sampled(params, pick) if !drawn_on_card => {
                let row = rows.next().ok_or_else(short)?;
                **pick = tenta_device::plugin::repr::SampledPickRepr::of_row(&row, params);
            }
            RowAnswer::Sampled(_, pick) => match picked.next().ok_or_else(short)? {
                Picked::Sampled(record) => **pick = record,
                Picked::Greedy(_) | Picked::Judged(_) => {
                    return Err(io::Error::other("a sampled row answered another pick"));
                }
            },
            RowAnswer::Speculative(_, _, pick) => match picked.next().ok_or_else(short)? {
                Picked::Judged(record) => **pick = record,
                Picked::Sampled(record) => {
                    **pick = crate::kernels::schedule::plain_speculative(record);
                }
                Picked::Greedy(_) => {
                    return Err(io::Error::other("a speculative row answered a scan"));
                }
            },
        }
    }
    Ok(())
}

/// **Answers picks by scanning rows on the host** (ADR-0063 §4, the road of a model that does not
/// pick on the card): each pick gets a row of scratch, `run` answers every row as the ordinary word
/// does, and each pick is then `GreedyPickRepr::of_row` of its row — the one definition.
pub(crate) fn with_rows_for_picks<R>(
    answers: &mut [RowAnswer<'_>],
    vocabulary: usize,
    run: impl FnOnce(&mut [&mut [f32]]) -> AmdPluginResult<R>,
) -> AmdPluginResult<R> {
    let picked = answers.iter().filter(|answer| answer.is_pick()).count();
    let mut scratch = vec![0.0_f32; picked.saturating_mul(vocabulary)];
    let mut scratch_rows = scratch.chunks_mut(vocabulary.max(1));
    let mut rows: Vec<&mut [f32]> = Vec::with_capacity(answers.len());
    // **A pick computed on the host from the row the road answered**: the greedy scan, or the
    // sampled pick's one definition (ABI 45 group 42) under its own parameters
    enum HostPick<'a> {
        Greedy(&'a mut tenta_device::plugin::repr::GreedyPickRepr),
        Sampled(
            tenta_device::plugin::repr::SamplingParamsRepr,
            &'a mut tenta_device::plugin::repr::SampledPickRepr,
        ),
        Speculative(
            tenta_device::plugin::repr::SamplingParamsRepr,
            Option<tenta_device::plugin::repr::DraftProposalRepr>,
            &'a mut tenta_device::plugin::repr::SpeculativePickRepr,
        ),
    }
    let mut picks: Vec<HostPick<'_>> = Vec::with_capacity(picked);
    for answer in answers.iter_mut() {
        let missing = || AmdPluginRefusal::MalformedStepPayload("a pick without a scratch row");
        match answer {
            RowAnswer::Row(row) => rows.push(&mut **row),
            RowAnswer::Pick(pick) => {
                rows.push(scratch_rows.next().ok_or_else(missing)?);
                picks.push(HostPick::Greedy(pick));
            }
            RowAnswer::Sampled(params, pick) => {
                rows.push(scratch_rows.next().ok_or_else(missing)?);
                picks.push(HostPick::Sampled(*params, pick));
            }
            RowAnswer::Speculative(params, proposal, pick) => {
                rows.push(scratch_rows.next().ok_or_else(missing)?);
                picks.push(HostPick::Speculative(*params, *proposal, pick));
            }
        }
    }
    let answered = run(&mut rows)?;
    let scan = tenta_device::hot_trace::Span::inner();
    let mut scanned = scratch.chunks(vocabulary.max(1));
    for pick in picks {
        let row = scanned
            .next()
            .ok_or(AmdPluginRefusal::MalformedStepPayload(
                "a pick without a scratch row",
            ))?;
        match pick {
            HostPick::Greedy(pick) => {
                *pick = tenta_device::plugin::repr::GreedyPickRepr::of_row(row);
            }
            HostPick::Sampled(params, pick) => {
                *pick = tenta_device::plugin::repr::SampledPickRepr::of_row(row, &params);
            }
            HostPick::Speculative(params, proposal, pick) => {
                *pick = tenta_device::plugin::repr::SpeculativePickRepr::of_row(
                    row,
                    &params,
                    proposal.as_ref(),
                );
            }
        }
    }
    scan.stop(tenta_device::hot_trace::Point::AmdPickScan);
    Ok(answered)
}

// ---- a model spanned across cards (ABI 21 group 23) --------------------------------------------

impl LoadedModel {
    /// Whether this model runs as stages on several cards.
    #[must_use]
    pub fn spanned(&self) -> bool {
        !self.stages.is_empty()
    }

    /// How many stages this model runs as: one for a model that is not spanned.
    #[must_use]
    pub fn stage_count(&self) -> usize {
        1 + self.stages.len()
    }

    /// Refuses every word on a spanned model a failed stage fenced.
    pub fn admit_unfenced(&self) -> AmdPluginResult<()> {
        match &self.fenced {
            Some(cause) => Err(AmdPluginRefusal::SpannedModelFenced(cause.clone())),
            None => Ok(()),
        }
    }

    /// **One stage's placement ledger**, or the whole model's for stage zero of a model that is
    /// not spanned (group 23 `get_stage_ledger`).
    pub fn stage_ledger(&self, stage: usize) -> AmdPluginResult<PlacementLedgerRepr> {
        // A single Nano owner executes both ranks. Only the model ledger folds them.
        if let ResidentEngine::Nano(pair) = &self.engine {
            let cards = pair.placements().map_err(|error| device_refusal(&error))?;
            let count = cards.len();
            let (_, plan, retention) = cards.into_iter().nth(stage).ok_or_else(|| {
                AmdPluginRefusal::SpanRefused(format!(
                    "rank {stage} of a Nano group of {count} ranks"
                ))
            })?;
            return Ok(placement_ledger_of(&plan, retention));
        }
        let engine = match stage {
            0 => &self.engine,
            _ => self
                .stages
                .get(stage - 1)
                .ok_or(AmdPluginRefusal::SpanRefused(format!(
                    "stage {stage} of a model of {} stages",
                    self.stage_count()
                )))?,
        };
        engine
            .placement_ledger()
            .map_err(|error| device_refusal(&error))
    }

    /// The whole model's ledger: every stage's figures summed, each card counted once
    /// ([`fold_stage_ledgers`]).
    fn spanned_ledger(&self) -> AmdPluginResult<PlacementLedgerRepr> {
        let mut stages = Vec::with_capacity(self.stage_count());
        for stage in 0..self.stage_count() {
            let engine = if stage == 0 {
                &self.engine
            } else {
                &self.stages[stage - 1]
            };
            let card = match engine {
                ResidentEngine::Whisper(engine) => engine.card().gpu_id(),
                ResidentEngine::Vision(engine) => engine.card().gpu_id(),
                ResidentEngine::PostNorm(engine) => engine.card().gpu_id(),
                ResidentEngine::Nano(_) => return Err(super::nano::placement_refused("a stage")),
                ResidentEngine::Dense(engine) => engine.card().gpu_id(),
                ResidentEngine::Mixed(engine) => engine.card().gpu_id(),
            };
            stages.push((card, self.stage_ledger(stage)?));
        }
        fold_stage_ledgers(&stages).ok_or(AmdPluginRefusal::NoResidentModel(
            "a spanned model of no stages",
        ))
    }

    /// **Runs `word` on every stage in order**, handing each stage's seam to the next, and answers
    /// every stage's result. A failure of the first stage is that stage's own refusal and leaves the
    /// others as they were; **a failure anywhere after it fences the whole model**, because the
    /// stages before it have already moved.
    fn through_stages<T>(
        &mut self,
        refusal: fn(&io::Error) -> AmdPluginRefusal,
        mut word: impl FnMut(&mut ResidentEngine) -> io::Result<T>,
    ) -> AmdPluginResult<Vec<T>> {
        self.admit_unfenced()?;
        let tensor = self.tensor;
        let mut answers = Vec::with_capacity(self.stage_count());
        let first = match word(&mut self.engine) {
            Ok(answer) => answer,
            // A refusal moved nothing; anything else may have left the first stage where the
            // others are not.
            Err(error) if refused_before_moving(&error) => return Err(refusal(&error)),
            Err(error) => {
                let cause = format!("stage 0: {error}");
                self.fenced = Some(cause.clone());
                return Err(AmdPluginRefusal::SpannedModelFenced(cause));
            }
        };
        answers.push(first);
        for index in 0..self.stages.len() {
            let outcome = {
                let (before, after) = self.stages.split_at_mut(index);
                let from = match before.last_mut() {
                    Some(engine) => engine,
                    None => &mut self.engine,
                };
                let to = &mut after[0];
                // The stages of a tensor-parallel group are whole models and hand nothing over.
                let linked = if tensor {
                    Ok(())
                } else {
                    match (from.stage_port(), to.stage_port()) {
                        (Some(from), Some(to)) => {
                            crate::kernels::stage::StagePort::handoff(from, to)
                        }
                        _ => Err(io::Error::other("a spanned model's stage has no seam")),
                    }
                };
                linked.and_then(|()| word(to))
            };
            match outcome {
                Ok(answer) => answers.push(answer),
                // **The last stage ran its pass to its end and only its answer is unusable**:
                // every stage moved alike, as one engine's refused selection leaves it, so this is
                // the word's ordinary refusal and the model is not fenced.
                Err(error)
                    if index + 1 == self.stages.len()
                        && crate::kernels::chunk::SelectionUnconfirmed::is(&error) =>
                {
                    return Err(refusal(&error));
                }
                Err(error) => {
                    let cause = format!("stage {}: {error}", index + 1);
                    self.fenced = Some(cause.clone());
                    return Err(AmdPluginRefusal::SpannedModelFenced(cause));
                }
            }
        }
        Ok(answers)
    }

    /// **Runs a seat-bookkeeping word on every stage**, holding them to one answer: the stages
    /// share one block-table geometry, so two different answers mean they no longer hold one
    /// state, and the model is fenced.
    fn on_every_stage<T: PartialEq + Copy>(
        &mut self,
        mut word: impl FnMut(&mut ResidentEngine) -> io::Result<T>,
    ) -> AmdPluginResult<T> {
        self.admit_unfenced()?;
        let first = word(&mut self.engine).map_err(|error| device_refusal(&error))?;
        for index in 0..self.stages.len() {
            match word(&mut self.stages[index]) {
                Ok(answer) if answer == first => {}
                Ok(_) => {
                    let cause = format!("stage {} answered a seat word differently", index + 1);
                    self.fenced = Some(cause.clone());
                    return Err(AmdPluginRefusal::SpannedModelFenced(cause));
                }
                Err(error) => {
                    let cause = format!("stage {}: {error}", index + 1);
                    self.fenced = Some(cause.clone());
                    return Err(AmdPluginRefusal::SpannedModelFenced(cause));
                }
            }
        }
        Ok(first)
    }

    /// **A promise on every stage, held to one answer** ([`Self::on_every_stage`]), except where
    /// the stages' one byte budgets answer it differently: each card backs its own room
    /// (`ScheduleEngine::one_budget_room`; a drafter's card holds a smaller `P`), so stages that
    /// refuse it the same blocks answer the least room, and a promise some cards granted and others
    /// refused is put back to what it was on the cards that granted it
    /// (`ScheduleEngine::granted_positions`), the model answering the refusal. Refusals of
    /// different blocks, a stage's error, a grant on a dense card (which keeps no grant to put
    /// back) or a put-back a card refuses fence the model.
    ///
    /// **A tensor group's ranks back one map, all or none** (ADR-0069 slice 2b-6): the word runs
    /// under the group's caps and a refused or apart map is given back on every rank after it
    /// (`hold_group_map`, `settle_group_map`).
    fn reserve_on_every_stage(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
    ) -> AmdPluginResult<Option<(usize, usize)>> {
        self.admit_unfenced()?;
        let held = {
            let mut cards: Vec<&mut ScheduleEngine> = self.mixed_cards_mut().collect();
            crate::kernels::schedule::hold_group_map(&mut cards)
        };
        let answer = self.reserve_on_every_stage_held(seat, positions);
        let mut cards: Vec<&mut ScheduleEngine> = self.mixed_cards_mut().collect();
        crate::kernels::schedule::settle_group_map(&mut cards, held)
            .map_err(|error| device_refusal(&error))?;
        answer
    }

    /// [`Self::reserve_on_every_stage`]'s word on every stage.
    fn reserve_on_every_stage_held(
        &mut self,
        seat: crate::kernels::chunk::Seat,
        positions: usize,
    ) -> AmdPluginResult<Option<(usize, usize)>> {
        let word = |engine: &mut ResidentEngine, positions: usize| match engine {
            ResidentEngine::Whisper(_) => Err(whisper_road("a span")),
            ResidentEngine::Vision(_) => Err(vision_road("a span")),
            ResidentEngine::PostNorm(_) => Err(post_norm_road("a span")),
            ResidentEngine::Nano(_) => Err(super::nano::nano_road("span")),
            ResidentEngine::Dense(engine) => engine.reserve_sequence(seat, positions),
            ResidentEngine::Mixed(engine) => engine.reserve_sequence(seat, positions),
        };
        let mut previous = Vec::with_capacity(self.stage_count());
        let mut answers = Vec::with_capacity(self.stage_count());
        for stage in 0..self.stage_count() {
            let engine = if stage == 0 {
                &mut self.engine
            } else {
                &mut self.stages[stage - 1]
            };
            previous.push(match engine {
                ResidentEngine::Mixed(engine) => Some(engine.granted_positions(seat)),
                _ => None,
            });
            match word(engine, positions) {
                Ok(answer) => answers.push(answer),
                Err(error) => return Err(self.fence(format!("stage {}: {error}", stage + 1))),
            }
        }
        let (answer, put_back) = match stage_answers(&answers) {
            Some(both) => both,
            None => {
                return Err(self.fence(format!(
                    "the stages answered a seat word differently: {answers:?}"
                )));
            }
        };
        for stage in put_back {
            let engine = if stage == 0 {
                &mut self.engine
            } else {
                &mut self.stages[stage - 1]
            };
            let Some(before) = previous[stage] else {
                return Err(self.fence(format!(
                    "stage {} granted a promise the others refused and keeps no grant to put back",
                    stage + 1
                )));
            };
            match word(engine, before) {
                Ok(None) => {}
                Ok(Some(_)) | Err(_) => {
                    return Err(self.fence(format!(
                        "stage {} refused its promise put back to {before} positions",
                        stage + 1
                    )));
                }
            }
        }
        // **one drafting decision for the group or span** (the review's H1 of 2026-12-12): each card asked
        // `SeatPool::store_promise_drafts` alone, so where any card left the seat undrafted, every card does, and
        // a verify of it is refused on all of them before any card runs (`Self::undrafted_run`)
        if answer.is_none() {
            crate::kernels::schedule::one_drafting_decision(self.mixed_cards_mut(), seat.index());
        }
        Ok(answer)
    }

    /// **The seat of a verify run of more than one token that a card left undrafted** (the shared
    /// `SeatPool::store_promise_drafts`), asked of every card before any rehearsal or stage runs, so no card
    /// meets or runs a pass another refuses (a refusal releases no peer); `None` where every run's seat drafts
    /// or is one token.
    fn undrafted_run(&self, runs: &[(u32, u64, Vec<u32>)]) -> Option<usize> {
        let cards: Vec<&ScheduleEngine> = self.mixed_cards().collect();
        crate::kernels::schedule::undrafted_run_of(
            cards.iter().copied(),
            runs.iter()
                .map(|(slot, _, tokens)| (*slot as usize, tokens.len())),
        )
    }

    /// Fences the model by `cause`, answered as the refusal that says so.
    fn fence(&mut self, cause: String) -> AmdPluginRefusal {
        self.fenced = Some(cause.clone());
        AmdPluginRefusal::SpannedModelFenced(cause)
    }

    /// The last stage, which answers the rows.
    fn last_stage(&mut self) -> &mut ResidentEngine {
        match self.stages.last_mut() {
            Some(engine) => engine,
            None => &mut self.engine,
        }
    }

    /// **One step of a spanned model on `seat`**: a decode of one token, or a prompt cut into the
    /// passes one engine would cut it into — a whole chunk while a chunk is left, then the rest —
    /// each run through every stage before the next, so every stage folds the same passes as the
    /// unspanned model does. The last stage answers the row of the prompt's last position.
    fn spanned_step(
        &mut self,
        seat: usize,
        request: &StepRequest,
        into: Option<&mut [f32]>,
    ) -> AmdPluginResult<std::time::Duration> {
        if self.tensor {
            return self.tensor_step(seat, request, into);
        }
        if self.piped() {
            return self.piped_step(seat, request, into);
        }
        let first = usize::try_from(request.first_position)
            .map_err(|_| AmdPluginRefusal::MalformedStepPayload("a position past the host"))?;
        let chosen = crate::kernels::chunk::Seat::admitted(seat);
        if let Some(token) = request.decode_token() {
            let into = decode_row(into)?;
            let at = u32::try_from(first).map_err(|_| {
                AmdPluginRefusal::MalformedStepPayload("a position past the device")
            })?;
            let elapsed = self.through_stages(device_refusal, |engine| {
                engine.select(chosen)?;
                match engine {
                    ResidentEngine::Whisper(_) => Err(whisper_road("a span")),
                    ResidentEngine::Vision(_) => Err(vision_road("a span")),
                    ResidentEngine::PostNorm(_) => Err(post_norm_road("a span")),
                    ResidentEngine::Nano(_) => Err(super::nano::nano_road("span")),
                    ResidentEngine::Dense(engine) => {
                        engine.decode_step_logits_into(token, at, into)
                    }
                    ResidentEngine::Mixed(engine) => engine.decode_logits_into(token, first, into),
                }
            })?;
            return Ok(elapsed.into_iter().sum());
        }
        let chunk = self.precision.pass;
        let mut elapsed = std::time::Duration::ZERO;
        let mut offset = 0_usize;
        let mut row = None;
        while offset < request.tokens.len() {
            let width = chunk.min(request.tokens.len() - offset);
            let piece = &request.tokens[offset..offset + width];
            let decide = into.is_some() && offset + width == request.tokens.len();
            let base = first + offset;
            let answers = self.through_stages(device_refusal, |engine| {
                engine.select(chosen)?;
                match engine {
                    ResidentEngine::Whisper(_) => Err(whisper_road("a span")),
                    ResidentEngine::Vision(_) => Err(vision_road("a span")),
                    ResidentEngine::PostNorm(_) => Err(post_norm_road("a span")),
                    ResidentEngine::Nano(_) => Err(super::nano::nano_road("span")),
                    ResidentEngine::Dense(engine) => engine.prefill_span(piece, base, decide),
                    ResidentEngine::Mixed(engine) => engine.prefill_span(piece, base, decide),
                }
            })?;
            for (answer, time) in answers {
                elapsed += time;
                if answer.is_some() {
                    row = answer;
                }
            }
            offset += width;
        }
        answer_row(into, row)?;
        Ok(elapsed)
    }

    /// **A batched decode of a spanned model**: every stage runs the batch, the last answers one
    /// row a step into `rows`.
    fn spanned_batch(
        &mut self,
        tokens: &[u32],
        streams: &[crate::kernels::chunk::BatchStream],
        rows: &mut [&mut [f32]],
    ) -> AmdPluginResult<(usize, std::time::Duration)> {
        if self.tensor {
            return self.tensor_batch(tokens, streams, rows);
        }
        if self.piped() {
            return self.piped_batch(tokens, streams, rows);
        }
        let elapsed: std::time::Duration = self
            .through_stages(device_refusal, |engine| match engine {
                ResidentEngine::Whisper(_) => Err(whisper_road("a span")),
                ResidentEngine::Vision(_) => Err(vision_road("a span")),
                ResidentEngine::PostNorm(_) => Err(post_norm_road("a span")),
                ResidentEngine::Nano(_) => Err(super::nano::nano_road("span")),
                ResidentEngine::Dense(engine) => engine.decode_batch(tokens, streams),
                ResidentEngine::Mixed(engine) => {
                    engine.decode_batch_logits_rows(tokens, streams, rows)
                }
            })?
            .into_iter()
            .sum();
        let written = match self.last_stage() {
            ResidentEngine::Whisper(_) => return Err(whisper_refused("a span")),
            ResidentEngine::Vision(_) => return Err(vision_refused("a span")),
            ResidentEngine::PostNorm(_) => return Err(post_norm_refused("a span")),
            ResidentEngine::Nano(_) => return Err(super::nano::nano_refused("span")),
            ResidentEngine::Dense(engine) => engine
                .run_output_head_batch_logits_rows(rows)
                .map_err(|error| device_refusal(&error))?,
            ResidentEngine::Mixed(_) => tokens.len(),
        };
        Ok((written, elapsed))
    }
}

/// **The tail one stage keeps** (multi-GPU slice E2): the head only on the stage that runs it,
/// the embedding only on the stage that embeds — and on the last stage too when
/// `embedding_on_last`, for a drafter there. A head tied to the embedding is one piece, kept by
/// both ends. Each piece is the arena record that begins at its offset; one that is not found is
/// kept.
fn stage_tail(
    window: crate::kernels::tiers::StageWindow,
    layers: &std::ops::Range<usize>,
    total: usize,
    sources: &[ArenaSource],
    (head, embedding): (u64, u64),
    embedding_on_last: bool,
) -> crate::kernels::tiers::StageWindow {
    let record = |offset: u64| {
        sources
            .iter()
            .find(|source| source.offset == offset)
            .map(|source| source.offset..source.offset + source.length)
    };
    let (first, last) = (layers.start == 0, layers.end == total);
    let (Some(head), Some(embedding)) = (record(head), record(embedding)) else {
        return window;
    };
    let tied = head.start < embedding.end && embedding.start < head.end;
    let mut window = window;
    if tied {
        if !first && !last {
            window = window.without(head.start.min(embedding.start)..head.end.max(embedding.end));
        }
        return window;
    }
    if !last {
        window = window.without(head);
    }
    if !first && !(last && embedding_on_last) {
        window = window.without(embedding);
    }
    window
}

/// **What a `prefill_rows` call answers for a group's or a chunk's `refusal`** (the ordinary `BUSY`
/// contract, `plugin::error`): before any group or chunk `ran`, an ordinary `BUSY` (a room
/// shortfall, a dry state pool: nothing moved) as it is, and `PARTIAL` for anything else, a fault
/// inside a dispatch included, or for any refusal once one ran (ADR-0058 amendment). A refusal
/// already `PARTIAL` is kept as it is.
pub(super) fn prefill_rows_failure(ran: bool, refusal: AmdPluginRefusal) -> AmdPluginRefusal {
    use tenta_device::plugin::refusal::PartAnswer;
    match refusal.refusal_class().of_a_word_over_parts(ran) {
        PartAnswer::AsRefused => refusal,
        PartAnswer::Partial => AmdPluginRefusal::PrefillRowsPartial(refusal.to_string()),
    }
}

/// Whether an engine's error is a refusal made before the word moved anything: the kinds a
/// refusal crosses with, built by the engine itself (no OS error behind it), as opposed to a
/// device fault part way through a submission. A driver's `EINVAL`/`EBUSY`/`EAGAIN` carries an OS
/// error and is a fault. The rule is the shared layer's (ADR-0069 step 1).
pub(super) use tenta_device::plugin::refusal::refused_before_moving;

/// **An error of a word that may already have moved state**, re-kinded so that
/// [`refused_before_moving`] never reads it as a refusal: the stage fences instead.
pub(super) fn moved(error: io::Error) -> io::Error {
    io::Error::other(format!("after the word moved state: {error}"))
}

/// Whether one stage admits a spanned model's verify commit, moving nothing.
fn admit_commit_on(
    engine: &ResidentEngine,
    planned: &[(crate::kernels::chunk::Seat, usize)],
) -> io::Result<()> {
    match engine {
        ResidentEngine::Whisper(_) => Err(whisper_road("verify pass")),
        ResidentEngine::Vision(_) => Err(vision_road("verify pass")),
        ResidentEngine::PostNorm(_) => Err(post_norm_road("verify pass")),
        ResidentEngine::Nano(_) => Err(super::nano::nano_road("verify pass")),
        ResidentEngine::Mixed(engine) => engine.admit_commit(planned),
        ResidentEngine::Dense(engine) => planned
            .iter()
            .try_for_each(|(seat, _)| engine.admit_truncation(*seat)),
    }
}

/// One stage's verify commit: the mixed engine's own, or the dense engine's truncation of each
/// seat to its run's first position plus what it keeps.
pub(super) fn commit_on(
    engine: &mut ResidentEngine,
    planned: &[(crate::kernels::chunk::Seat, usize)],
    pending: &[Option<(u64, u64)>],
) -> io::Result<()> {
    match engine {
        ResidentEngine::Whisper(_) => Err(whisper_road("verify pass")),
        ResidentEngine::Vision(_) => Err(vision_road("verify pass")),
        ResidentEngine::PostNorm(_) => Err(post_norm_road("verify pass")),
        ResidentEngine::Nano(_) => Err(super::nano::nano_road("verify pass")),
        ResidentEngine::Mixed(engine) => {
            engine.commit_verified(planned)?;
            // the shared DFlash 2 drafter's share on this rank keeps the context its target kept
            for (seat, kept) in planned {
                let (first, _) = pending
                    .get(seat.index())
                    .copied()
                    .flatten()
                    .unwrap_or((0, 0));
                engine.shared_drafter_keep(seat.index(), first as usize + kept);
            }
            Ok(())
        }
        ResidentEngine::Dense(engine) => {
            for (seat, kept) in planned {
                let (first, _) = pending
                    .get(seat.index())
                    .copied()
                    .flatten()
                    .unwrap_or((0, 0));
                engine.truncate_sequence(*seat, first as usize + kept)?;
                // Gemma 4's drafter (a group's last rank) keeps the context its target kept
                if let Some(drafter) = engine
                    .gemma4_program_mut()
                    .and_then(crate::kernels::gemma4::Gemma4Engine::dflash_mut)
                {
                    drafter.keep(seat.index(), first as usize + kept);
                }
            }
            Ok(())
        }
    }
}

/// **What each engine says about its narrowest prefill chunk** (design Q7, ADR-0034 Stage 3).
///
/// The dense engine's pass is `HEAD_TOKENS` wide and it says so; **the mixed engine says nothing**,
/// which is what `MixedEngine` has always answered on the direct path, and the host then charges it
/// the configured prefill chunk. Answering `HEAD_TOKENS` for the mixed engine moved a live Qwen
/// seat's reuse grid from 256 to 128 and shortened every served window by the difference against
/// the same fit on the direct path.
///
/// A function rather than two literals at the two construction sites, because a literal in a
/// struct initialiser is a value no test can name: this one is
/// `the_mixed_engine_says_nothing_about_its_prefill_chunk`.
#[must_use]
pub const fn declared_prefill_chunk(mixed: bool) -> usize {
    if mixed {
        0
    } else {
        crate::kernels::chunk::HEAD_TOKENS
    }
}

/// **The pool the operator's `tenta kv_pool` line is read off, as it crosses the ABI.**
///
/// A free function over the pool, so the direct path prints its start-up line from the same
/// conversion the ABI path's backend answers `get_seat_capacity` with (ADR-0034 Stage 3, S4): a
/// second conversion on the host side would be a table to keep in agreement by hand, and the line
/// exists precisely so a transcript cannot say "fit" about a pool that was cut whole.
///
/// **The pool is `tenta-placement`'s since TF-P02-068 slice S2; the projection stays here.** It
/// answers `tenta-device`'s `PlacementReportRepr`, and the neutral crate takes no edge to the
/// ABI: the disposition of 2026-09-24 authorises `tenta-core-types` and `tenta-cache` for it and
/// nothing else. So the report is neutral and its one road across the ABI is at the boundary that
/// already names both.
#[must_use]
pub fn placement_report_of(pool: &crate::kernels::chunk::KvPool) -> PlacementReportRepr {
    let asked = pool.asked();
    let memory = pool.fitted_from();
    PlacementReportRepr {
        struct_size: std::mem::size_of::<PlacementReportRepr>(),
        blocks: pool.blocks() as u64,
        free: pool.free() as u64,
        cache_bytes: pool.bytes(),
        asked_kind: match asked {
            KvPoolSize::Whole => WorkspacePolicyRepr::POOL_WHOLE,
            KvPoolSize::Positions(_) => WorkspacePolicyRepr::POOL_POSITIONS,
            KvPoolSize::FitDevice => WorkspacePolicyRepr::POOL_FIT_DEVICE,
            KvPoolSize::FitBudget(_) => WorkspacePolicyRepr::POOL_FIT_BUDGET,
        },
        asked_reserved: 0,
        asked_value: match asked {
            KvPoolSize::Positions(positions) => positions as u64,
            KvPoolSize::FitBudget(bytes) => bytes,
            KvPoolSize::Whole | KvPoolSize::FitDevice => 0,
        },
        fitted_present: u32::from(memory.is_some()),
        // Zero is the exact condition under which the operator's line says the card's own memory
        // counter could not be read and the pool was fitted to KFD's figure alone.
        card_free_present: u32::from(memory.is_some_and(|reading| reading.card_free.is_some())),
        kfd_available: memory.map_or(0, |reading| reading.kfd_available),
        card_free: memory.and_then(|reading| reading.card_free).unwrap_or(0),
        fitted_to_present: u32::from(pool.fitted_to().is_some()),
        reserved: 0,
        fitted_to: pool.fitted_to().unwrap_or(0),
        // ABI 61's store figures: zero for a pool without a host key/value store; a mixed engine's
        // report is given its store's figures by `LoadedModel::seat_capacity`
        store_blocks: 0,
        store_free: 0,
        // ABI 62's `leaving`: zero for a pool with no store (its spills land inside the word); a
        // mixed engine's report with a host store is given its spill jobs' by `LoadedModel::seat_capacity`
        leaving: 0,
    }
}

/// **Folds the ledgers of a spanned model's stages into the model's**, each stage given with its
/// card's `gpu_id`. What an engine placed — its weights and cache, on the card and in host memory
/// — is summed over every stage. What a stage reads off its **card** — the card's free memory
/// before and now, the process's resident ledger on it and in host memory, the card's retention
/// owner — is counted once a card: several rank engines of an emulated group share one card's
/// context (S24-E), and summing those figures would count the card once a rank. Of the ranks on
/// one card, the earliest open reading (the largest free figure) is the card's `card_before`.
/// The derived figures are derived again from the folded ones, as one card's are from its own.
fn fold_stage_ledgers(stages: &[(u32, PlacementLedgerRepr)]) -> Option<PlacementLedgerRepr> {
    let ((first_card, first), rest) = stages.split_first()?;
    let mut total = *first;
    let mut cards = vec![*first_card];
    for (card, next) in rest {
        total.weights += next.weights;
        total.weights_on_card += next.weights_on_card;
        total.weights_in_host += next.weights_in_host;
        total.cache += next.cache;
        total.cache_on_card += next.cache_on_card;
        total.cache_in_host += next.cache_in_host;
        if cards.contains(card) {
            // the same card's reading again: only its earliest open reading can differ
            total.card_before = total.card_before.max(next.card_before);
            continue;
        }
        cards.push(*card);
        total.card_before += next.card_before;
        total.card_now += next.card_now;
        total.host += next.host;
        total.on_card_total += next.on_card_total;
        total.live_card += next.live_card;
        total.live_host += next.live_host;
        total.parked_card += next.parked_card;
        total.parked_host += next.parked_host;
        total.parked_units += next.parked_units;
        total.quarantined_card += next.quarantined_card;
        total.quarantined_host += next.quarantined_host;
        total.quarantined_units += next.quarantined_units;
        total.kernel_owned_card += next.kernel_owned_card;
        total.kernel_owned_host += next.kernel_owned_host;
        total.retired_units += next.retired_units;
        total.blocking_queues += next.blocking_queues;
        total.queue_create_failures += next.queue_create_failures;
        total.unrung_destroy_failures += next.unrung_destroy_failures;
        total.frozen_queues += next.frozen_queues;
    }
    total.working = total
        .on_card_total
        .saturating_sub(total.weights_on_card)
        .saturating_sub(total.cache_on_card);
    total.card_says = i64::try_from(i128::from(total.card_before) - i128::from(total.card_now))
        .unwrap_or(i64::MAX);
    total.unaccounted = total
        .card_says
        .saturating_sub(i64::try_from(total.on_card_total).unwrap_or(i64::MAX));
    total.consistent = u32::from(
        total
            .weights_on_card
            .checked_add(total.cache_on_card)
            .is_some_and(|named| named <= total.on_card_total),
    );
    Some(total)
}

/// **The ledger a placement report crosses as (ADR-0037).**
///
/// A free function over the report, so a test reaches it without a card: every figure is read off
/// the report's own accessor — the derived ones too — so the ledger is the line `tenta placement`
/// prints, word for word.
///
/// **Two arguments since TF-P02-068 slice S2.** The plan is `tenta-placement`'s and the retention
/// report is this backend's (ADR-0032): its queues, freezes and parked bytes are vocabulary the
/// neutral crate has no word for, so the retention report is handed in beside the plan — read by
/// the engine at the instant it was read when it was one of the plan's fields — rather than
/// carried inside it. The projection stays here for the reason `placement_report_of` does.
#[must_use]
pub fn placement_ledger_of(
    plan: &crate::kernels::chunk::Placement,
    retention: crate::memory::RetentionReport,
) -> PlacementLedgerRepr {
    use crate::memory::{FreezeCause, QueuePhase, QueueQuarantine};
    let (queue_quarantine_kind, queue_quarantine_errno) = match retention.first_queue_quarantine() {
        None => (PlacementLedgerRepr::QUARANTINE_NONE, 0),
        Some(QueueQuarantine::CreateEntered { errno }) => {
            (PlacementLedgerRepr::QUARANTINE_CREATE_ENTERED, errno)
        }
        Some(QueueQuarantine::UnrungDestroyEntered { errno }) => (
            PlacementLedgerRepr::QUARANTINE_UNRUNG_DESTROY_ENTERED,
            errno,
        ),
    };
    let phase = |was: QueuePhase| match was {
        QueuePhase::Creating => PlacementLedgerRepr::PHASE_CREATING,
        QueuePhase::Idle => PlacementLedgerRepr::PHASE_IDLE,
        QueuePhase::Committed => PlacementLedgerRepr::PHASE_COMMITTED,
        QueuePhase::WaitFailed => PlacementLedgerRepr::PHASE_WAIT_FAILED,
    };
    let (freeze_kind, freeze_errno, freeze_phase) = match retention.first_freeze() {
        None => (PlacementLedgerRepr::FREEZE_NONE, 0, 0),
        Some(FreezeCause::DestroyEntered { errno, was }) => (
            PlacementLedgerRepr::FREEZE_DESTROY_ENTERED,
            errno,
            phase(was),
        ),
        Some(FreezeCause::DroppedWithoutDestroy { was }) => (
            PlacementLedgerRepr::FREEZE_DROPPED_WITHOUT_DESTROY,
            0,
            phase(was),
        ),
    };
    PlacementLedgerRepr {
        struct_size: std::mem::size_of::<PlacementLedgerRepr>(),
        card_before: plan.opened_with(),
        card_now: plan.now(),
        weights: plan.weights(),
        weights_on_card: plan.weights_on_card(),
        weights_in_host: plan.weights_in_host(),
        cache: plan.cache(),
        cache_on_card: plan.cache_on_card(),
        cache_in_host: plan.cache_in_host(),
        working: plan.working(),
        host: plan.in_host_memory(),
        on_card_total: plan.on_the_card(),
        card_says: plan.measured(),
        unaccounted: plan.unaccounted(),
        consistent: u32::from(plan.consistent()),
        reserved: 0,
        live_card: retention.live_on_the_card(),
        live_host: retention.live_in_host_memory(),
        parked_card: retention.parked_on_the_card(),
        parked_host: retention.parked_in_host_memory(),
        parked_units: retention.parked_units(),
        quarantined_card: retention.quarantined_on_the_card(),
        quarantined_host: retention.quarantined_in_host_memory(),
        quarantined_units: retention.quarantined_units(),
        kernel_owned_card: retention.kernel_owned_on_the_card(),
        kernel_owned_host: retention.kernel_owned_in_host_memory(),
        retired_units: retention.retired_units(),
        blocking_queues: retention.blocking_queues(),
        queue_create_failures: retention.queue_create_failures(),
        unrung_destroy_failures: retention.unrung_destroy_failures(),
        frozen_queues: retention.frozen_queues(),
        queue_quarantine_kind,
        queue_quarantine_errno,
        freeze_kind,
        freeze_errno,
        freeze_phase,
        freeze_reserved: 0,
    }
}

/// **Whether a seat may be truncated to `positions`, as a value decision.**
///
/// A free function for the reason `executor::the_one_resident` is one: a `LoadedModel` cannot exist
/// without an engine cut on a card, so the rule is written where a test can reach it.
/// `a_recurrent_seat_is_truncated_to_zero_or_to_what_it_holds` exercises every answer.
///
/// The rule itself is [`tenta_core_types::truncation_is_exact`], the one every truncation and every
/// prefix reuse asks; this is where the plugin names its refusal. A dense seat's cache is the whole
/// of its state, so every truncation is true. A recurrent seat's state folds every position it
/// took, so only zero — which the next step at position zero clears the state for — and anything
/// at or above what it holds are true; between the two is refused by name.
pub(super) fn admit_truncation(
    recurrent: bool,
    slot: u32,
    positions: u64,
    holds: u64,
) -> AmdPluginResult<()> {
    if !tenta_core_types::truncation_is_exact(!recurrent, positions, holds) {
        return Err(AmdPluginRefusal::RecurrentSeatCannotRewind {
            seat: slot,
            asked: positions,
            holds,
        });
    }
    Ok(())
}

/// **Whether a prefix store's budget may change, as a value decision.**
///
/// A free function for the same reason [`admit_truncation`] is one: a `LoadedModel` cannot exist
/// without an engine cut on a card, so the rule is written where a test can reach it.
///
/// `parked` is whether the store's *list* holds anything — not whether it sums to a nonzero byte
/// count, which a prefix whose size fails `prefix_bytes` would understate. `used` is carried only
/// to name the bytes the refusal reports; it does not decide the refusal.
pub(super) fn admit_prefix_store_budget(parked: bool, used: u64) -> AmdPluginResult<()> {
    if parked {
        return Err(AmdPluginRefusal::PrefixesParked { bytes: used });
    }
    Ok(())
}

// ---- the load protocol ---------------------------------------------------------------------

/// The destination-component codes ADR-0012 reserves, defined once in the shared codec.
pub use tenta_execution_artifact::{COMPONENT_CONSTANTS, COMPONENT_METADATA, COMPONENT_WEIGHTS};

/// The schema domain a chunk hash is taken under.
const CHUNK_HASH_DOMAIN: &str = "tentaforge-model-chunk";

/// The most threads one weights write is verified on (ADR-0035): a 16 MiB write is 16 leaves —
/// the same bound a staged layer is verified on.
use tenta_spill::MAX_VERIFY_THREADS;

/// Which leaves of which weights tensors a load has verified, and where each tensor starts.
///
/// ADR-0035: the manifest carries every leaf of every tensor, so a weights write is checked
/// against the leaves the manifest declares for its range *before* its bytes are placed, and a seal
/// is refused while any leaf of any weights tensor is still unverified. Both are answered from here.
#[derive(Default)]
struct LeafLedger {
    /// `(offset, manifest tensor index)` of every weights-span tensor, ordered by offset.
    starts: Vec<(u64, usize)>,
    /// Per manifest tensor, one flag per leaf; empty for a tensor outside the weights span.
    verified: Vec<Vec<bool>>,
}

impl LeafLedger {
    fn of(manifest: &ExecutionManifest) -> Self {
        let mut starts: Vec<(u64, usize)> = manifest
            .tensors
            .iter()
            .enumerate()
            .filter(|(_, tensor)| tensor.span == 0)
            .map(|(index, tensor)| (tensor.offset, index))
            .collect();
        starts.sort_unstable();
        let verified = manifest
            .tensors
            .iter()
            .map(|tensor| {
                if tensor.span == 0 {
                    vec![false; tensor.chunks.len()]
                } else {
                    Vec::new()
                }
            })
            .collect();
        Self { starts, verified }
    }

    /// The weights tensor whose extent holds `offset`, if one does.
    fn tensor_at(&self, manifest: &ExecutionManifest, offset: u64) -> Option<usize> {
        let position = self.starts.partition_point(|(start, _)| *start <= offset);
        let (_, index) = *self.starts.get(position.checked_sub(1)?)?;
        let tensor = manifest.tensors.get(index)?;
        (offset < tensor.offset.checked_add(tensor.length)?).then_some(index)
    }

    /// The first weights tensor, in manifest order, with a leaf nothing verified.
    fn first_unverified(&self, manifest: &ExecutionManifest) -> Option<(String, u64)> {
        self.verified
            .iter()
            .enumerate()
            .find_map(|(index, leaves)| {
                let leaf = leaves.iter().position(|verified| !verified)?;
                let tensor = manifest.tensors.get(index)?;
                Some((tensor.name.clone(), leaf as u64))
            })
    }
}

/// A staged component, written by offset and read back as one span.
#[derive(Default)]
struct Staged {
    bytes: Vec<u8>,
    written: Coverage,
}

impl Staged {
    fn place(&mut self, offset: u64, bytes: &[u8]) -> AmdPluginResult<()> {
        let start = usize::try_from(offset)
            .map_err(|_| AmdPluginRefusal::MalformedStepPayload("chunk offset"))?;
        let end = start
            .checked_add(bytes.len())
            .ok_or(AmdPluginRefusal::MalformedStepPayload("chunk extent"))?;
        if end > MAX_STAGED_COMPONENT_BYTES {
            return Err(AmdPluginRefusal::BeyondDeclaredLimit {
                asked: end as u64,
                limit: MAX_STAGED_COMPONENT_BYTES as u64,
            });
        }
        if self.bytes.len() < end {
            self.bytes.resize(end, 0);
        }
        self.bytes
            .get_mut(start..end)
            .ok_or(AmdPluginRefusal::MalformedStepPayload("chunk extent"))?
            .copy_from_slice(bytes);
        self.written.add(offset, bytes.len() as u64)
    }
}

/// How large a staged host component may become.
///
/// The constants span of the largest profile is a few mebibytes and the metadata is bounded by
/// ADR-0016's own four-mebibyte manifest budget; this is a ceiling a malformed offset cannot walk
/// past, not a capacity.
const MAX_STAGED_COMPONENT_BYTES: usize = 64 * 1024 * 1024;

/// The half-open extents a component has been written over, merged.
#[derive(Default)]
struct Coverage {
    spans: BTreeMap<u64, u64>,
}

impl Coverage {
    /// Records `[offset, offset + length)`. Nothing here refuses an overlap.
    ///
    /// **It is a map keyed on the offset, so a second write at an offset already recorded replaces
    /// the first rather than merging with it.** That loses coverage when the second write is the
    /// shorter of the two, and losing coverage is the safe direction: [`Self::covers`] then answers
    /// `false` for bytes that were in fact written, and the load is refused at seal. The other
    /// direction — a hole reported as covered — is the one that would seal an arena holding
    /// whatever the driver last left there, and no write can produce it.
    ///
    /// The only refusal here is an extent that overflows `u64`.
    fn add(&mut self, offset: u64, length: u64) -> AmdPluginResult<()> {
        let end = offset
            .checked_add(length)
            .ok_or(AmdPluginRefusal::MalformedStepPayload("chunk extent"))?;
        self.spans.insert(offset, end);
        Ok(())
    }

    /// Whether every byte of `[start, end)` has been written.
    fn covers(&self, start: u64, end: u64) -> bool {
        let mut reached = start;
        for (at, span_end) in &self.spans {
            if *at > reached {
                return false;
            }
            if *span_end > reached {
                reached = *span_end;
            }
            if reached >= end {
                return true;
            }
        }
        reached >= end
    }
}

/// Where a load's weight bytes go once the plan is known.
enum WeightsDestination {
    /// Before the metadata has been decoded. No weight byte may be placed yet.
    Unplanned,
    /// The dense engine, cut and written straight into: the arena is on the card and a chunk is
    /// copied into it as it arrives.
    Dense {
        plan: Box<DensePlan>,
        engine: Box<NativePrefillEngine>,
        /// The shape the metadata declared. The dense plan keeps only the widths its programs
        /// need, so the model's own shape is carried beside it to the sealed model.
        shape: ModelShape,
    },
    /// **The dense engine running Gemma 4's program** (profile kind 16), cut and written straight into as the Bielik
    /// plan's is; the program is made resident at the seal over the constants span.
    Gemma4 {
        engine: Box<NativePrefillEngine>,
        shape: ModelShape,
        arena_bytes: u64,
    },
    /// **The dense engine running VoxCPM2** (profile kind 17, schedule class 6, ADR-0071), cut and written straight into
    /// as Gemma 4's is; the program is made resident at the seal over the planes the load kept on the host.
    Vox {
        engine: Box<NativePrefillEngine>,
        shape: ModelShape,
        arena_bytes: u64,
    },
    /// **The ranks of a Gemma 4 tensor group** (ADR-0049 amendment of 2026-12-06): one dense engine running Gemma 4's
    /// program a rank, each cut on its card over the rank's packed window of the arena; a write lands in every rank
    /// whose window it touches, as a span's stages' do.
    Gemma4Ranks {
        engines: Vec<(Box<NativePrefillEngine>, crate::kernels::tiers::StageWindow)>,
        shape: ModelShape,
    },
    /// The mixed engine's arena, **cut and written straight into** (S2d), as the dense one is.
    ///
    /// This was a staged host copy of the whole arena — 17.7 GiB for `qwen38-27b` — copied into
    /// the card at seal, because `ScheduleEngine::new` allocated the arena and drove the fill in one
    /// call. The constructor is now split: the cut happens when the first weights write arrives
    /// (the plan needs the metadata and the constants, which the host writes first), each write is
    /// placed into the arena's card or host piece as it is verified, and the engine is finished at
    /// seal. Nothing can read the arena before then: a [`MixedWeights`] can be written and
    /// finished, and nothing else.
    Mixed {
        plan: Box<MixedPlan>,
        arena: Box<dyn MixedWeights>,
    },
    /// **A DFlash drafter's image** (TF-P02-021): one device allocation the length of the image's
    /// layout for the shape its metadata declares, written straight into as the weights arrive.
    Drafter {
        shape: ResidentDrafterShape,
        image: crate::memory::MemoryBuffer,
        /// The image's host part past [`tenta_execution_artifact::DFlashLayout::device_bytes`]:
        /// a selector's codebooks (TF-P02-095), empty without one.
        tables: Vec<u8>,
        /// Where the card's part ends and the tables begin, in image bytes.
        card: usize,
    },
    /// **A dense model spanned across cards** (ABI 21 group 23): one engine a stage, each cut on
    /// its own card for its own layers, with the part of the arena those layers and the tail hold.
    /// A write lands in every stage whose part it lies in — the tail in all of them.
    DenseStages {
        plan: Box<DensePlan>,
        engines: Vec<(Box<NativePrefillEngine>, crate::kernels::tiers::StageWindow)>,
        shape: ModelShape,
    },
    /// **A hybrid model spanned across cards**: one cut a stage, finished at seal as the mixed
    /// engine's single cut is.
    MixedStages {
        plan: Box<MixedPlan>,
        cuts: Vec<(Box<ScheduleCut>, crate::kernels::tiers::StageWindow)>,
        /// **A routed stream's landing** (schedule class 5 as a tensor group): the file's tensors re-laid as they
        /// land, each arena write placed in every rank that holds it and each vector in every rank; `None` for a
        /// model whose file is its arena.
        landing: Option<Box<tenta_schedule::stream::StreamLanding>>,
    },
    /// **A Whisper model's weights span** (TF-P02-129, schedule class 2): one arena on the card,
    /// written straight into as the weights arrive; the seal reorders the convolutions and builds
    /// the engine.
    Whisper {
        cut: Box<crate::kernels::whisper::WhisperCut>,
        vocabulary: usize,
        shape: ModelShape,
    },
    /// **A vision tower's weights span** (ADR-0065 S3): staged in host memory as the weights arrive;
    /// the seal converts the planes to half precision, pads the heads and builds the engine.
    Vision {
        cut: Box<crate::kernels::vision_model::VisionCut>,
        shape: ModelShape,
    },
    /// **A post-norm cross-encoder's weights span** (profile kind 15): one arena on the card, written
    /// straight into as the weights arrive; the seal puts the constants beside it and builds the
    /// engine.
    PostNorm {
        cut: Box<crate::kernels::post_norm::PostNormCut>,
        shape: ModelShape,
    },
    /// **NemoChonk Nano over its two cards** (schedule class 7, ADR-0016 amendment of 2026-12-22): one
    /// load over both, which checks a write against the manifest before either card gets a byte of it.
    Nano(Box<super::nano::NanoLoad>),
    /// A poisoned or aborted load's destination, **released**: whatever it held was dropped, which
    /// parks every allocation with the card's retention owner (ADR-0032). No write reaches it and no
    /// seal can build on it, so a byte placed by a refused write is never read by anything.
    Released,
}

/// **A Piper voice this backend holds** (ABI 35 group 34): no seat and no pool; the voice behind
/// its own lock, so a request runs without the backend's, and what `get_voice` answers.
pub(crate) struct LoadedVoice {
    /// The envelope and the device incarnation the voice was sealed under, which every word on it
    /// is held to.
    pub security: SecurityEnvelope,
    pub incarnation: u64,
    /// The raw device handle the voice was sealed on, whose group 39 record its refusals set.
    pub device: u64,
    pub(crate) voice: std::sync::Arc<std::sync::Mutex<crate::kernels::piper::AmdVoice>>,
    pub(crate) facts: crate::kernels::piper::AmdVoiceFacts,
}

/// **A drafter's shape, whichever kind** (TF-P02-104 S4b): what its load's metadata decodes to under
/// its profile.
#[derive(Clone, Debug, PartialEq)]
pub enum ResidentDrafterShape {
    /// A DFlash drafter's shape and how its image keeps its projections (interleaved `Q8_0`, or a GGUF drafter's `Q4_K`
    /// blocks: Muse Glimmer's, ADR-0012 amendment of 2026-12-19).
    DFlash(
        tenta_execution_artifact::DFlashShape,
        tenta_execution_artifact::DFlashEncoding,
    ),
    DSpine(tenta_execution_artifact::DSpineShape),
    /// NemoChonk Nano's own prediction head: the type of each of its tensors.
    Nano(tenta_execution_artifact::NanoMtpHead),
}

impl ResidentDrafterShape {
    /// The bytes of the image its layout cuts: the card part and the host tables.
    fn image_bytes(&self) -> Option<usize> {
        match self {
            Self::DFlash(shape, projections) => {
                tenta_execution_artifact::DFlashLayout::with_projections(shape, *projections)
                    .ok()
                    .map(|layout| layout.total_bytes())
            }
            Self::DSpine(shape) => tenta_execution_artifact::DSpineLayout::of(shape)
                .ok()
                .map(|layout| layout.total_bytes()),
            Self::Nano(head) => usize::try_from(head.image_bytes()).ok(),
        }
    }

    /// Where the card part of its image ends.
    fn card_bytes(&self) -> Option<usize> {
        match self {
            Self::DFlash(shape, projections) => {
                tenta_execution_artifact::DFlashLayout::with_projections(shape, *projections)
                    .ok()
                    .map(|layout| layout.device_bytes())
            }
            Self::DSpine(shape) => tenta_execution_artifact::DSpineLayout::of(shape)
                .ok()
                .map(|layout| layout.device_bytes()),
            Self::Nano(_) => self.image_bytes(),
        }
    }
}

/// **What a detach gives a drafter's owner back** ([`LoadedModel::detach_drafter`]).
/// **Whether `drafter` drafts inside Gemma 4's program**: a DFlash shape whose layers attend under their own windows
/// (z-lab's Gemma 4 31B drafter, ADR-0016 amendment of 2026-12-07).
fn drafts_in_gemma4(drafter: &LoadedDrafter) -> bool {
    matches!(&drafter.shape, ResidentDrafterShape::DFlash(shape, _)
        if (shape.has_layer_windows() && !crate::kernels::gemma4::dflash::stream_geometry(shape))
            || crate::kernels::gemma4::dflash::muse_geometry(shape))
}

/// **Whether `drafter` is the mixed engine's shared DFlash 2 drafter**: every layer sliding, its convolutions and its
/// selector (RadixArk's Qwen4-35B-A3B drafter, ADR-0016 amendment of 2026-12-09), cut as Gemma 4's drafter is.
fn drafts_in_the_stream(drafter: &LoadedDrafter) -> bool {
    matches!(&drafter.shape, ResidentDrafterShape::DFlash(shape, _)
        if crate::kernels::gemma4::dflash::stream_geometry(shape))
}

fn stream_drafter_refused() -> AmdPluginRefusal {
    AmdPluginRefusal::VerifyRefused(
        "the shared DFlash 2 drafter drafts only beside a routed stream whole on one card or split over a tensor pair \
         in this process"
            .to_owned(),
    )
}

/// **A rank's share of Gemma 4's drafter made on its card**: its image (`device` part, then its host tables) written into
/// a buffer of that card, the drafter made over it for the whole drafter's seats, window and capture rows.
fn rank_drafter(
    context: &crate::submit::NativeContext,
    (shape, projections): (
        &tenta_execution_artifact::DFlashShape,
        tenta_execution_artifact::DFlashEncoding,
    ),
    (device, tables): (Vec<u8>, Vec<u8>),
    made: (usize, usize, usize),
) -> io::Result<Box<crate::kernels::gemma4::dflash::Gemma4Drafter>> {
    let mut buffer = crate::memory::MemoryBuffer::allocate(
        context,
        crate::kernels::qwen::allocation_bytes(device.len() as u64),
        crate::memory::MemoryKind::DeviceData,
    )?;
    buffer.write(0, &device)?;
    drop(device);
    crate::kernels::gemma4::dflash::Gemma4Drafter::new(
        context,
        (shape.clone(), projections),
        (std::rc::Rc::new(buffer), tables),
        made,
    )
    .map(Box::new)
}

fn gemma4_drafter_refused() -> AmdPluginRefusal {
    AmdPluginRefusal::VerifyRefused(
        "Gemma 4's drafter drafts only beside Gemma 4's program on one card or a tensor group in this process"
            .to_owned(),
    )
}

pub(crate) enum DetachedDrafter {
    /// No drafter was attached.
    Nothing,
    /// The whole drafter, its owner's again.
    Whole(Box<crate::kernels::drafter::Drafter>),
    /// Gemma 4's drafter, its owner's again.
    Gemma4(Box<crate::kernels::gemma4::dflash::Gemma4Drafter>),
    /// The image of NemoChonk Nano's prediction head, its owner's again.
    Nano(crate::memory::MemoryBuffer),
    /// **A drafter split over the tensor group**: every rank kept, detached, in the target's cards
    /// (TF-P02-104, 2026-11-20); the owner holds nothing until it attaches to that target again.
    SplitKept,
}

/// **A drafter model this backend holds** (TF-P02-021): its shape and its resident image,
/// shared with every target it is attached to. It runs no step of its own; group 22's
/// `attach_drafter` lends it to a target, whose engine drafts with it.
pub struct LoadedDrafter {
    pub device: u64,
    pub physical: u64,
    pub snapshot: ContentHashRepr,
    pub shape: ResidentDrafterShape,
    /// **The drafter itself**, cut at seal for the load's seats — image, per-seat caches and pass
    /// buffers, everything it will allocate — and lent to the target it is attached to: `None`
    /// while it is.
    pub drafter: Option<Box<crate::kernels::drafter::Drafter>>,
    /// **Gemma 4's DFlash drafter** (a shape whose layers attend under their own windows, ADR-0016 amendment of
    /// 2026-12-07), lent to the Gemma 4 program it drafts for as [`Self::drafter`] is to a mixed engine: `None`
    /// while it is, and for every other drafter.
    pub(crate) gemma4: Option<Box<crate::kernels::gemma4::dflash::Gemma4Drafter>>,
    /// The image of NemoChonk Nano's prediction head, lent to the pair it drafts for: `None` while it is, and for every other
    /// drafter.
    pub(crate) nano: Option<crate::memory::MemoryBuffer>,
}

// SAFETY: as for `ResidentEngine`: the image is a mapped allocation owned by the process, and every
// `LoadedDrafter` lives inside `AmdBackend`, reachable only through the mutex in
// `executor::backend`, so no two threads hold one — or the `Rc` it shares with a target — at once.
// **The shared record table**: while attached the drafter is not here at all (`drafter` is `None`):
// it lives inside the target's engine, sharing that engine's one `Rc<RefCell<PoolRecords>>`
// (`state_pages::SharedRecords`) from attach to detach, so both clones move with the engine when
// `run_group` hands a rank engine to a follower thread; every detach road (and `take_dspine_apart`)
// takes the rings back into a table of the drafter's own before the `Box<Drafter>` returns here, so
// a `LoadedDrafter` never holds an `Rc` another value shares (`RingPool::take_back` debug-asserts
// `strong_count == 1`).
unsafe impl Send for LoadedDrafter {}

/// **A mixed engine between its cut and its seal**: an arena that can be written and finished,
/// and not read.
///
/// The one implementation that reaches a card is [`ScheduleCut`]; the load protocol is written
/// against this so its ordering and its release can be exercised as values without one. Dropping
/// the value releases the arena.
pub(crate) trait MixedWeights {
    /// Places one verified-or-being-verified write at its arena offset.
    fn place(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()>;
    /// Fits the pool to what the placed weights left and answers the engine. Called by `seal`
    /// alone, after every leaf is verified and every record covered.
    fn finish(self: Box<Self>) -> io::Result<ScheduleEngine>;
}

impl MixedWeights for ScheduleCut {
    fn place(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        self.write_weights(offset, bytes)
    }

    fn finish(self: Box<Self>) -> io::Result<ScheduleEngine> {
        ScheduleEngine::finish(*self)
    }
}

/// **A routed-stream load's arena** (schedule class 5): the host writes the file's tensors as the metadata places
/// them, and each lands re-laid in the cut's arena or its vector arena once its last byte is in.
pub(crate) struct StreamCut {
    pub(crate) cut: ScheduleCut,
    pub(crate) landing: tenta_schedule::stream::StreamLanding,
}

impl MixedWeights for StreamCut {
    fn place(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        for landed in self.landing.land(offset, bytes)? {
            match landed {
                tenta_schedule::stream::StreamLanded::Arena { offset, bytes } => {
                    self.cut.write_weights(offset, &bytes)?;
                }
                tenta_schedule::stream::StreamLanded::Vector { offset, values } => {
                    self.cut.write_vectors(offset, &values)?;
                }
                tenta_schedule::stream::StreamLanded::Kept { .. } => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "a router kept as stored: the route programs read an f32 router (StreamRouter::Widened)",
                    ));
                }
            }
        }
        Ok(())
    }

    fn finish(self: Box<Self>) -> io::Result<ScheduleEngine> {
        if !self.landing.whole() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "a routed-stream load sealed before every tensor landed",
            ));
        }
        ScheduleEngine::finish(self.cut)
    }
}

// SAFETY: the same argument `unsafe impl Send for ResidentEngine` makes, for the engine a load has
// already cut: a mapped KFD allocation, its handle and its file descriptors belong to the process
// and not to the thread that made them. A `PendingLoad` lives only inside `AmdBackend`, behind the
// process's one mutex. The Nano pair's load is its engine's buffers before they are bound.
unsafe impl Send for WeightsDestination {}

/// One model load in progress.
pub struct PendingLoad {
    /// The raw device handle this load belongs to.
    pub device: u64,
    /// The card's `gpu_id`, as the device record carries it.
    pub physical: u64,
    /// The envelope this load was begun under.
    pub security: SecurityEnvelope,
    /// The incarnation the context named.
    pub incarnation: u64,
    /// The raw workspace handle begun beside it.
    pub workspace: u64,
    snapshot: ModelSnapshotRepr,
    policy: WorkspacePolicyRepr,
    manifest: ExecutionManifest,
    metadata: Staged,
    constants: Staged,
    weights: WeightsDestination,
    arena: Coverage,
    leaves: LeafLedger,
    /// **The watch for a Muse Glimmer product plane off the trained grid** (ADR-0050 amendment of 2026-12-19): its
    /// writes' superblock heads read as they arrive, the plane named at the seal.
    grid: crate::kernels::gemma4::muse::GridWatch,
    /// **The weight tiers a host set before the first write** (ADR-0040, group 19), or `None`: a
    /// load with none places its weights as every load before ABI 15 did.
    tiers: Option<WeightTiersRepr>,
    /// **The directory a host set for the load's own unnamed disk files** (ABI 66, group 46), or
    /// `None`: today the key/value disk tier's file (plan role 21 `kv-disk-store`).
    disk_directory: Option<std::path::PathBuf>,
    /// **The unit homes a host set before the first write** (ABI 47, group 19's `set_unit_homes`,
    /// ADR-0068 §4.2), or `None`; only a shape that places weights by unit takes them
    /// (`unit_tiers::admit_homes`).
    unit_homes: Option<tenta_device::plugin::repr::UnitHomesRepr>,
    /// Set when a semantic refusal has made this session unusable.
    pub poisoned: bool,
    /// **The pipeline stages a host declared with `span_model`** (group 23): each stage's card and
    /// the layer its range ends at, in order. Empty for a load that is not spanned.
    pub span: Vec<(crate::submit::NativeContext, u32)>,
    /// **Whether `span` is a tensor-parallel group a host declared with `span_tensor`** (ABI 23
    /// group 25): its cards are ranks in list order, every one over every layer, and their layer
    /// ends are not read. `false` for a span of stages and for a load that is not spanned.
    pub tensor_span: bool,
    /// The byte budget of each rank's own card, zero for the policy's (ABI 94).
    pub rank_pools: Vec<u64>,
    /// **The group this load is one member of, across plugin instances** (ABI 25 group 27,
    /// `join_tensor_group`): `span` holds this member's cards, ranks `first_rank..` of a group of
    /// `ranks`, and every other rank runs in another plugin instance, reached through the host's
    /// exchange link the member connects to at the seal. `None` for every other load.
    pub member: Option<tenta_device::plugin::repr::TensorMemberRepr>,
    /// **The card this load was begun on** (ADR-0061 prerequisite P1): the context of the card the
    /// load's device record names, which every engine of an unspanned load opens its runner on and
    /// a DFlash drafter allocates on. A spanned model's drafter sits beside its last stage, on that
    /// stage's card (multi-GPU slice E2); a replica of a served model sits on its own card. `None`
    /// only for a load assembled without the door (tests), which opens the primary card.
    pub card: Option<crate::submit::NativeContext>,
    /// **The emulated tensor-parallel group this load runs as** (ADR-0049 slice S24-E,
    /// `tp-emulate`): the number of rank engines cut on the load's one card. `None` for every
    /// load not emulated. A developer and test mode, bug-finding only, no speed claims.
    emulated: Option<usize>,
    /// The card an emulated group's rank engines run on, set with [`Self::emulated`].
    emulated_card: Option<crate::submit::NativeContext>,
    /// **What this model computes in** (ABI 22 group 24): its plan with the developer variables
    /// applied, or the native path with them for a load no plan was set on. Every engine this
    /// load cuts is cut with it.
    precision: crate::kernels::precision::ModelPrecision,
    /// **The plan a host requested** (ABI 22), before the first write, once: the requirement each
    /// role of the effective plan echoes. `None` for a load no plan was set on.
    plan: Option<Vec<tenta_device::plugin::repr::PrecisionRoleRepr>>,
    /// **Why the developer variables were refused at begin**, raised where an engine is cut (the
    /// weights' first write), as the variables were refused where they were read before ABI 22.
    precision_refusal: Option<String>,
    /// **The host move pool this load promised KFD's bound** (ADR-0050 role 20 `move-pool`, times the
    /// cards its regions register on): made at the first cut, handed to the model at the seal.
    move_pool_promise: Option<crate::memory::system_bound::MovePoolPromise>,
}

/// **The bytes of a manifest's weight arena that never stream** (ADR-0040, group 19): the manifest
/// decoded and its content address held to `artifact_hash`, as a load's `begin` holds it, and then
/// [`plan::resident_tail`]'s span — the reading a load that streams refuses to differ from.
pub fn resident_bytes_of_manifest(
    manifest_bytes: &[u8],
    artifact_hash: ContentHashRepr,
) -> AmdPluginResult<u64> {
    let manifest = manifest_named(manifest_bytes, artifact_hash)?;
    let (start, end) = plan::resident_tail(&manifest.tensors)
        .map_err(|error| AmdPluginRefusal::ModelManifest(error.to_string()))?;
    Ok(end - start)
}

/// Decodes the manifest that `artifact_hash` names.
///
/// # Errors
///
/// Bytes that are no manifest, or another one's address.
pub(crate) fn manifest_named(
    manifest_bytes: &[u8],
    artifact_hash: ContentHashRepr,
) -> AmdPluginResult<ExecutionManifest> {
    let manifest =
        ExecutionManifest::decode(manifest_bytes).map_err(|error| manifest_refusal(&error))?;
    let address = manifest
        .content_address()
        .map_err(|error| manifest_refusal(&error))?;
    if ContentHashRepr::of(&address).map_err(|_| AmdPluginRefusal::ArtifactHashMismatch)?
        != artifact_hash
    {
        return Err(AmdPluginRefusal::ArtifactHashMismatch);
    }
    Ok(manifest)
}

/// **A written FP8 cache over a Gemma 4 tensor group whose ranks' layers have no FP8 programs** (ADR-0049 amendment of
/// 2026-12-07, the group's FP8 cache): the 31B's pair reads it; any other group keeps half precision, the model's own
/// FP8 default falling back to it.
const GEMMA4_GROUP_FP8_CACHE_REFUSED: &str = "a Gemma 4 tensor group whose ranks' layers have no FP8 attention \
     programs holds its cache in half precision (the 31B's pair reads the FP8 cache)";

/// Keep the entire rank set private until every check, write and wait succeeds.
/// No scratch allocation or rank admission follows the first layout write.
fn seal_layouts<T, E>(
    first: &mut T,
    others: &mut [T],
    mut check: impl FnMut(&mut T) -> Result<(), E>,
    mut finish: impl FnMut(&mut T) -> Result<(), E>,
) -> Result<(), E> {
    std::iter::once(&mut *first)
        .chain(others.iter_mut())
        .try_for_each(&mut check)?;
    std::iter::once(first)
        .chain(others.iter_mut())
        .try_for_each(&mut finish)
}

impl PendingLoad {
    /// Admits a manifest and opens a load session. Allocates nothing.
    ///
    /// Nine arguments and none of them is grouped: eight of them are the ABI's own words for this
    /// call — the device, the card, the envelope, the incarnation, the workspace, the manifest, its
    /// content address, the snapshot and the policy — and a struct here would be a tenth name for
    /// the argument list of one function.
    #[allow(clippy::too_many_arguments)]
    ///
    /// The card comparison and the event-page admission belong to the caller and run **before**
    /// this, because they are what stands between a wrong card and the first allocation.
    pub fn begin(
        device: u64,
        physical: u64,
        security: SecurityEnvelope,
        incarnation: u64,
        workspace: u64,
        manifest_bytes: &[u8],
        artifact_hash: ContentHashRepr,
        snapshot: &ModelSnapshotRepr,
        policy: &WorkspacePolicyRepr,
    ) -> AmdPluginResult<Self> {
        let manifest =
            ExecutionManifest::decode(manifest_bytes).map_err(|error| manifest_refusal(&error))?;
        let address = manifest
            .content_address()
            .map_err(|error| manifest_refusal(&error))?;
        let declared =
            ContentHashRepr::of(&address).map_err(|_| AmdPluginRefusal::ArtifactHashMismatch)?;
        if declared != artifact_hash {
            return Err(AmdPluginRefusal::ArtifactHashMismatch);
        }
        let declared_profile = snapshot.profile.name().map_err(|_| {
            AmdPluginRefusal::ModelManifest("the profile name is unreadable".to_owned())
        })?;
        if manifest.profile.name != declared_profile
            || manifest.profile.version != snapshot.profile.version
            || ContentHashRepr::of(&manifest.profile.body_hash)
                .map_err(|_| AmdPluginRefusal::ArtifactHashMismatch)?
                != snapshot.profile.body_hash
            || ContentHashRepr::of(&manifest.profile.schema_ref)
                .map_err(|_| AmdPluginRefusal::ArtifactHashMismatch)?
                != snapshot.profile.schema_ref
        {
            return Err(AmdPluginRefusal::ModelManifest(
                "the manifest and the load declare different resident profiles".to_owned(),
            ));
        }
        if manifest.model_snapshot_hash
            != snapshot
                .snapshot_hash
                .to_hash()
                .map_err(|_| AmdPluginRefusal::ArtifactHashMismatch)?
        {
            return Err(AmdPluginRefusal::ModelManifest(
                "the manifest names a different model snapshot than the one the load declares"
                    .to_owned(),
            ));
        }
        if super::nano::is_nano(&manifest) {
            super::nano::admit_policy(policy)?;
        }
        let leaves = LeafLedger::of(&manifest);
        // **A developer variable the backend refuses is refused where its part is cut** (review
        // L5): at the engines' cut, not at every begin, so a drafter's load is not refused for a
        // variable it never reads. The native path stands until then.
        let (precision, precision_refusal) =
            match crate::kernels::precision::ModelPrecision::native() {
                Ok(precision) => (precision, None),
                Err(error) => (
                    crate::kernels::precision::ModelPrecision::EXACT,
                    Some(error.to_string()),
                ),
            };
        Ok(Self {
            device,
            physical,
            security,
            incarnation,
            workspace,
            snapshot: *snapshot,
            policy: *policy,
            manifest,
            metadata: Staged::default(),
            constants: Staged::default(),
            weights: WeightsDestination::Unplanned,
            arena: Coverage::default(),
            leaves,
            grid: crate::kernels::gemma4::muse::GridWatch::default(),
            tiers: None,
            disk_directory: None,
            unit_homes: None,
            poisoned: false,
            span: Vec::new(),
            tensor_span: false,
            rank_pools: Vec::new(),
            member: None,
            emulated: None,
            emulated_card: None,
            card: None,
            precision,
            plan: None,
            precision_refusal,
            move_pool_promise: None,
        })
    }

    /// **Takes the compute-precision plan a host requested on this load** (ABI 22 group 24):
    /// before the first write cut the plan, once, on a session that is not poisoned — refused
    /// otherwise, with nothing changed. Answers one entry per request, the developer variables
    /// applied; a required entry this backend does not compute is the outer `Err`, which crosses
    /// as `UNSUPPORTED` with nothing changed.
    pub fn set_precision(
        &mut self,
        plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    ) -> AmdPluginResult<Result<Vec<tenta_device::plugin::repr::PrecisionRoleRepr>, String>> {
        if self.poisoned {
            return Err(AmdPluginRefusal::ModelLoadPoisoned);
        }
        if !matches!(self.weights, WeightsDestination::Unplanned)
            || !self.metadata.bytes.is_empty()
            || !self.constants.bytes.is_empty()
            || !self.arena.spans.is_empty()
        {
            return Err(AmdPluginRefusal::PrecisionRefused(
                "the load's weights were already placed: a plan is set before the first write"
                    .to_owned(),
            ));
        }
        if self.plan.is_some() {
            return Err(AmdPluginRefusal::PrecisionRefused(
                "the load's plan was already set".to_owned(),
            ));
        }
        if tenta_device::plugin::repr::admit_precision_plan(
            plan,
            tenta_device::plugin::groups::GroupFunction::SetPrecisionPlan,
        )
        .is_err()
        {
            return Err(AmdPluginRefusal::MalformedStruct("PrecisionRoleRepr"));
        }
        // **NemoChonk Nano's one road** (ADR-0016 amendment of 2026-12-22): its own answers, since the
        // roles below are read against a periodic shape
        if super::nano::is_nano(&self.manifest) {
            let (precision, answers) = match super::nano::resolve_plan(plan) {
                Ok(value) => value,
                Err(why) => return Ok(Err(why)),
            };
            if let Some(why) = self.one_budget_refusal(plan) {
                return Ok(Err(why));
            }
            self.take_precision(precision, plan)?;
            return Ok(Ok(answers));
        }
        // **VoxCPM2's one road** (ADR-0050 amendment of 2026-12-18): the exact road, a required E4M3 cache and a pool
        // outside the one byte budget refused by name, with no effect
        let vox = self.manifest.profile.name == tenta_execution_artifact::VOXCPM2_PROFILE_NAME;
        if vox && let Some(why) = super::precision::voxcpm2_plan_refusal(plan) {
            return Ok(Err(why.to_owned()));
        }
        let shape = super::placement::plan_shape(&self.snapshot.shape)?;
        let (planned, mut answers) = match super::precision::resolve_plan(plan, Some(&shape)) {
            Ok(value) => value,
            Err(why) => return Ok(Err(why)),
        };
        if vox {
            super::precision::voxcpm2_cache_falls_back(plan, &mut answers);
        }
        if let Err(why) = super::precision::group_attention_answers(
            plan,
            &shape,
            self.tensor_ranks(),
            &mut answers,
        ) {
            return Ok(Err(why));
        }
        // **A required exchange row for another group than this load's** (ADR-0049 S24-9 review
        // L3) is refused here, with no effect, rather than answered `NOT_COMPUTED` after the load
        if let Some(why) = super::precision::exchange_group_refusal(plan, self.tensor_ranks()) {
            return Ok(Err(why));
        }
        // **A plan's pool accounting is the workspace's** (ABI 50 role `pool-accounting`): a plan
        // that names the one byte budget for a workspace of another pool kind is refused, with no
        // effect
        // **A host KV store is the one byte budget's** (ABI 50 role `kv-host-store`, the memory
        // plan's section 3.6b): its pool reaches into it past the card; a store asked of a workspace
        // of another pool kind is refused, with no effect
        // **A move pool the bound cannot leave room for** (ADR-0050 role 20 `move-pool`) is refused
        // here by name, with no effect
        if let Some(why) = super::precision::move_pool_refusal(plan) {
            return Ok(Err(why));
        }
        // **A key/value disk tier lies below the one byte budget's host store** (ABI 66 role
        // `kv-disk-store`): asked of a workspace of another pool kind it is refused, with no effect
        if super::precision::kv_disk_store_of(plan).is_some()
            && self.policy.pool_kind != WorkspacePolicyRepr::POOL_ONE_BUDGET
        {
            return Ok(Err(format!(
                "the plan names a key/value disk store (kv-disk-store) for a workspace whose pool \
                 kind is {}, not POOL_ONE_BUDGET",
                self.policy.pool_kind
            )));
        }
        if super::precision::kv_host_store_of(plan) > 0
            && self.policy.pool_kind != WorkspacePolicyRepr::POOL_ONE_BUDGET
        {
            return Ok(Err(format!(
                "the plan names a host key/value store (kv-host-store) for a workspace whose pool \
                 kind is {}, not POOL_ONE_BUDGET",
                self.policy.pool_kind
            )));
        }
        if let Some(why) = self.one_budget_refusal(plan) {
            return Ok(Err(why));
        }
        let mut precision = crate::kernels::precision::ModelPrecision::resolve(planned)
            .map_err(|error| load_refusal(&error))?;
        if vox {
            precision.cache = crate::kernels::catalogue::CacheStreams::HALF;
        }
        self.take_precision(precision, plan)?;
        Ok(Ok(answers))
    }

    /// Why the workspace cannot run under the byte budget the plan or its policy names, if it cannot.
    fn one_budget_refusal(
        &self,
        plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    ) -> Option<String> {
        if super::precision::pool_mode_of(plan) == tenta_cache::one_budget::PoolMode::OneBudget
            && self.policy.pool_kind != WorkspacePolicyRepr::POOL_ONE_BUDGET
        {
            return Some(format!(
                "the plan names the one byte budget (pool-accounting 1) for a workspace whose pool \
                 kind is {}, not POOL_ONE_BUDGET",
                self.policy.pool_kind
            ));
        }
        // **One `P` a card** (the memory plan's A12): a workspace under the one byte budget whose card's
        // ledger already holds another `P` is refused here, with no effect, rather than at the cut
        // after its weights are written
        if self.policy.pool_kind == WorkspacePolicyRepr::POOL_ONE_BUDGET
            && self.emulated.is_none()
            && let Some(card) = self.card.as_ref()
            && let Err(mismatch) = card.device_ledger().account(
                self.policy.pool_value,
                crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES,
            )
        {
            return Some(format!("tenta-backend-amd one_budget refused: {mismatch}"));
        }
        None
    }

    /// Holds the load to what its plan resolved to.
    fn take_precision(
        &mut self,
        precision: crate::kernels::precision::ModelPrecision,
        plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    ) -> AmdPluginResult<()> {
        // **ADR-0050 decision 8**: the model's pass is at least the host's cut, which the policy
        // declared at begin; a plan for a shorter one is refused, with nothing changed.
        if (precision.pass as u64) < self.policy.prefill_chunk_tokens {
            return Err(AmdPluginRefusal::PrecisionRefused(format!(
                "the plan cuts prompt passes of {} rows, shorter than the policy's {}",
                precision.pass, self.policy.prefill_chunk_tokens
            )));
        }
        self.precision = precision;
        self.precision_refusal = None;
        self.plan = Some(plan.to_vec());
        Ok(())
    }

    /// **Takes the weight tiers a host set on this load** (ADR-0040): before the first weights
    /// write cut the plan, once, on a session that is not poisoned — refused otherwise, with
    /// nothing changed. The tiers are admitted again here, whatever the host did.
    pub fn set_tiers(&mut self, tiers: &WeightTiersRepr) -> AmdPluginResult<()> {
        if self.poisoned {
            return Err(AmdPluginRefusal::ModelLoadPoisoned);
        }
        if tiers.admit().is_err() {
            return Err(AmdPluginRefusal::MalformedStruct("weight tiers"));
        }
        if !matches!(self.weights, WeightsDestination::Unplanned) {
            return Err(AmdPluginRefusal::WeightTiers(
                "the load's weights were already placed: tiers are set before the first write"
                    .to_owned(),
            ));
        }
        if self.tiers.is_some() {
            return Err(AmdPluginRefusal::WeightTiers(
                "the load's tiers were already set".to_owned(),
            ));
        }
        if super::nano::is_nano(&self.manifest) {
            return Err(AmdPluginRefusal::WeightTiers(
                "NemoChonk Nano holds its weights on its cards: it streams none from disk"
                    .to_owned(),
            ));
        }
        // **A spanned or emulated load streams nothing from disk**: `admit_span` refuses a span
        // declared after tiers; this is the other order, and the emulated group (declared at
        // begin, before any tier can be) — accepted, the tiers would be ignored by the stage cut.
        if !self.span.is_empty() || self.emulated.is_some() {
            return Err(AmdPluginRefusal::WeightTiers(
                "a spanned or emulated load streams no layer from disk in this build".to_owned(),
            ));
        }
        self.tiers = Some(*tiers);
        Ok(())
    }

    /// **Takes the directory the load's own unnamed disk files are made in** (ABI 66 group 46
    /// `set_disk_directory`): before the first write and once, group 19's rule. Policy input,
    /// never authority: an unnamed file is made and dropped there now, and a directory that
    /// refuses it is refused by name; no other directory is tried. A refusal has no effect.
    ///
    /// # Errors
    ///
    /// A poisoned load, a load written to or whose directory was set, or the directory's own
    /// refusal of an unnamed file.
    pub fn set_disk_directory(&mut self, directory: std::path::PathBuf) -> AmdPluginResult<()> {
        if self.poisoned {
            return Err(AmdPluginRefusal::ModelLoadPoisoned);
        }
        if !matches!(self.weights, WeightsDestination::Unplanned) {
            return Err(AmdPluginRefusal::DiskDirectory(
                "the directory is set before the first write, and the load's weights were \
                 already placed"
                    .to_owned(),
            ));
        }
        if self.disk_directory.is_some() {
            return Err(AmdPluginRefusal::DiskDirectory(
                "the directory of this load was already set".to_owned(),
            ));
        }
        tenta_spill::CachedSpillFile::create(&directory, 0)
            .map(drop)
            .map_err(|error| AmdPluginRefusal::DiskDirectory(error.to_string()))?;
        self.disk_directory = Some(directory);
        Ok(())
    }

    /// **Takes the load's unit homes** (ABI 47 `set_unit_homes`, ADR-0068 §4.2): before the first
    /// write, once, for a shape that places weights by unit, every class's homes adding up to its
    /// units and what they put on disk fitting the disk tier the load was given. A refusal has no
    /// effect: the homes stay open, so the host may set others.
    ///
    /// # Errors
    ///
    /// A poisoned load, homes the host's rule refuses, a load written to or whose homes were set,
    /// or [`super::unit_tiers::admit_homes`]'s refusal.
    pub fn set_unit_homes(
        &mut self,
        homes: &tenta_device::plugin::repr::UnitHomesRepr,
    ) -> AmdPluginResult<()> {
        if self.poisoned {
            return Err(AmdPluginRefusal::ModelLoadPoisoned);
        }
        if homes.admit().is_err() {
            return Err(AmdPluginRefusal::MalformedStruct("unit homes"));
        }
        if !matches!(self.weights, WeightsDestination::Unplanned) || self.unit_homes.is_some() {
            return Err(AmdPluginRefusal::WeightTiers(
                "unit tiers: homes are set once, before the load's first write".to_owned(),
            ));
        }
        let disk = self.tiers.map_or(0, |tiers| tiers.disk_bytes);
        super::unit_tiers::admit_homes(&self.snapshot.shape, homes, disk)?;
        self.unit_homes = Some(*homes);
        Ok(())
    }

    /// **What the placer needs to stream a run**, when a host set tiers on this load (ADR-0040):
    /// the ask the weight decision reads — the layers' starts, the host ceiling, the window this
    /// shape costs and the disk ceiling — the directory, the manifest's weights tensors with their
    /// leaves, and the size a staging slot is cut at. `None` with no tiers.
    fn stream_setup(
        &self,
        shape: &ModelShape,
        layers: &[Vec<crate::kernels::resident::Plane>],
        sources: &[ArenaSource],
    ) -> AmdPluginResult<Option<StreamSetup>> {
        let Some(tiers) = self.tiers else {
            return Ok(None);
        };
        let manifest = |error: std::io::Error| AmdPluginRefusal::ModelManifest(error.to_string());
        let unit_starts = plan::streaming_unit_starts(layers, sources).map_err(manifest)?;
        // **The tail this load keeps is the tail the host was told of** (ADR-0040): group 19's
        // window report answered the manifest's resident bytes before the load, and a host held
        // its ceiling to them. A plan whose tail or arena end is not the manifest's is refused
        // here, before a byte is placed, rather than keeping more than the host counted.
        let (tail, end) = plan::resident_tail(&self.manifest.tensors).map_err(manifest)?;
        let arena_end = sources
            .iter()
            .map(|source| source.offset.saturating_add(source.length))
            .max()
            .unwrap_or(0);
        if unit_starts.last() != Some(&tail) || arena_end != end {
            return Err(AmdPluginRefusal::WeightTiers(format!(
                "the plan keeps the arena from {:?} to {arena_end} in host memory and the \
                 manifest's resident bytes run from {tail} to {end}: the load would keep other \
                 bytes than the host was told of",
                unit_starts.last()
            )));
        }
        let (slot_bytes, window) = crate::plugin::placement::window_of(shape)?;
        let ask = tenta_placement::StreamingAsk::new(
            unit_starts,
            tiers.host_bytes,
            window,
            tiers.disk_bytes,
        )
        .map_err(manifest)?;
        let directory = tiers
            .spill_dir()
            .map_err(|_| AmdPluginRefusal::MalformedStruct("weight tiers"))?
            .map(std::path::PathBuf::from)
            .unwrap_or_default();
        let tensors = self
            .manifest
            .tensors
            .iter()
            .filter(|tensor| tensor.span == 0)
            .map(|tensor| StagedTensor {
                name: tensor.name.clone(),
                offset: tensor.offset,
                length: tensor.length,
                leaves: tensor.chunks.clone(),
            })
            .collect();
        Ok(Some(StreamSetup {
            ask,
            directory,
            tensors,
            slot_bytes,
        }))
    }

    /// The cache extent this load's policy asks for.
    fn extent(&self) -> AmdPluginResult<CacheExtent> {
        Ok(CacheExtent {
            regions: usize::try_from(self.policy.seats)
                .map_err(|_| AmdPluginRefusal::MalformedStruct("workspace seats"))?
                .max(1),
            positions: usize::try_from(self.policy.selected_context)
                .map_err(|_| AmdPluginRefusal::MalformedStruct("workspace context"))?,
            pool: self.pool()?,
        })
    }

    /// **How this load's pool is accounted** (the memory plan's section 3.1): every pool kind on the
    /// wire today is [`PoolMode::Seats`], the state records backed at the cut; the one byte budget
    /// ([`PoolMode::OneBudget`]) is reached by the card tests until S2's pool kind maps onto it.
    fn pool_mode(&self) -> tenta_cache::one_budget::PoolMode {
        #[cfg(test)]
        if one_budget_for_tests::on() {
            return tenta_cache::one_budget::PoolMode::OneBudget;
        }
        let planned = super::precision::pool_mode_of(self.plan.as_deref().unwrap_or(&[]));
        if self.policy.pool_kind == WorkspacePolicyRepr::POOL_ONE_BUDGET
            || planned == tenta_cache::one_budget::PoolMode::OneBudget
        {
            tenta_cache::one_budget::PoolMode::OneBudget
        } else {
            tenta_cache::one_budget::PoolMode::Seats
        }
    }

    /// **Whether a load of `stages` stages is a span by layers under the one byte budget**
    /// (`POOL_ONE_BUDGET`, the host's one `P` over every stage's card).
    fn span_stages_under_one_budget(&self, stages: usize) -> bool {
        stages > 1
            && self.member.is_none()
            && self.policy.pool_kind == WorkspacePolicyRepr::POOL_ONE_BUDGET
            && self.pool_mode() == tenta_cache::one_budget::PoolMode::OneBudget
    }

    /// **The dense engine's pool under the one byte budget** (`POOL_ONE_BUDGET`, not a member's):
    /// the blocks `min(P, @budget)` backs in whole charged extents of the arenas over the most layers
    /// any of the load's cards caches (`stage_layers`: one card's every layer, each stage's of a
    /// span, every layer on a group's rank), each over `row_elements` (the widest row a card holds),
    /// at most every seat's whole window, never the card's whole fit
    /// ([`crate::kernels::chunk::dense_budget_blocks`]); and the budget the cut draws the arenas'
    /// extents from as grants of the card's account (`kernels::schedule::budget_cache`, the mixed
    /// engine's cut), so a workspace beside it on the card sees them taken. The dense engine backs
    /// no pool on demand yet, so every extent is mapped at the cut. Every other pool kind keeps
    /// `extent` as it is and takes no account.
    fn dense_budget_extent(
        &self,
        extent: CacheExtent,
        stage_layers: &[usize],
        row_elements: usize,
        cache: crate::kernels::catalogue::CacheStreams,
    ) -> AmdPluginResult<(CacheExtent, Option<crate::kernels::chunk::DenseBudget>)> {
        if self.member.is_some()
            || self.policy.pool_kind != WorkspacePolicyRepr::POOL_ONE_BUDGET
            || self.pool_mode() != tenta_cache::one_budget::PoolMode::OneBudget
        {
            return Ok((extent, None));
        }
        let p = self.policy.pool_value;
        let cap = super::precision::account_cap_of(self.plan.as_deref().unwrap_or(&[]));
        let budget = cap.map_or(p, |cap| cap.min(p));
        let blocks = crate::kernels::chunk::dense_budget_blocks(
            budget,
            stage_layers.iter().copied().max().unwrap_or(0),
            (extent.regions, extent.positions),
            row_elements,
            cache,
        )
        .map_err(|error| load_refusal(&error))?;
        Ok((
            CacheExtent {
                pool: KvPoolSize::Positions(blocks * crate::kernels::chunk::KV_BLOCK_POSITIONS),
                ..extent
            },
            Some(crate::kernels::chunk::DenseBudget {
                p,
                cap,
                card: self.emulated.is_none(),
                // **the host tier** (plan role 19, as the mixed cut's `cap_budget`): a model whole
                // on one card cuts a store from it; a stage of a span and a rank of a group cut
                // none (`NativePrefillEngine`'s cut), and the host's move pool is kept out of the
                // card's bound beside it (role 20)
                host_store: self.kv_host_store_bytes()
                    / u64::try_from(self.local_ranks().max(1)).unwrap_or(1),
                move_pool: match super::precision::move_pool_of(self.plan.as_deref().unwrap_or(&[]))
                {
                    Some(bytes) => crate::kernels::schedule::RegionsKept::Pool(bytes),
                    None => crate::kernels::schedule::RegionsKept::Fallback,
                },
                disk_store: self.disk_store_ask(),
            }),
        ))
    }

    /// **Caps a cut's one byte budget at the `P` the workspace names** (`POOL_ONE_BUDGET`), every
    /// other pool kind leaving it the card's free bytes.
    /// **Promises the plan's move pool to KFD's bound, once** (ADR-0050 role 20): its bytes, from the
    /// first cut until the regions are lent or the model goes. The host lends the pool wherever this
    /// backend offers group 44 (ABI 76, group 49 is declared beside it): one `GTT` allocation a chunk,
    /// charged once however many cards it is mapped into. Nothing for a member of a group across
    /// processes (its host lends no region from it) or a plan without a pool.
    fn promise_move_pool(&mut self) {
        if self.move_pool_promise.is_some() || self.member.is_some() {
            return;
        }
        if let Some(bytes) = super::precision::move_pool_of(self.plan.as_deref().unwrap_or(&[])) {
            self.move_pool_promise = Some(crate::memory::system_bound::MovePoolPromise::new(bytes));
        }
    }

    fn cap_budget(&self, cut: &mut ScheduleCut) {
        if self.policy.pool_kind == WorkspacePolicyRepr::POOL_ONE_BUDGET {
            cut.cap_budget(self.policy.pool_value);
            // **the `P` the host names is the card's, one for every workspace on it** (the memory
            // plan's A12): the pool is an account of the card's one ledger, capped at the model's
            // `@budget` (ABI 52); an emulated rank shares its card with its group's other ranks, each
            // of which the host gave its own `P`, so it keeps a ledger of its own
            if self.emulated.is_none() {
                cut.share_card_ledger(super::precision::account_cap_of(
                    self.plan.as_deref().unwrap_or(&[]),
                ));
            }
        }
        // **The host tier, under the one byte budget alone** (ABI 50 `kv-host-store`): each rank of
        // a tensor group holds its own key heads' share of the store, the same blocks on every rank.
        // The role names the bytes this process holds: the whole group's in one process, a
        // member's for its own ranks (its host's memory holds those alone), so a member divides by
        // the ranks it runs; its host states the same share a rank as every other member's
        if self.pool_mode() == tenta_cache::one_budget::PoolMode::OneBudget {
            let bytes = self.kv_host_store_bytes();
            let ranks = u64::try_from(self.local_ranks().max(1)).unwrap_or(1);
            cut.host_store(bytes / ranks);
            // **the disk tier below the store** (ABI 66 role 21 `kv-disk-store`, its file in the
            // directory group 46 named): the cut opens it on one whole card whose pool has a store
            if let Some(ask) = self.disk_store_ask() {
                cut.disk_store(ask);
            }
            // (a load whose plan names the tier cuts no prompt pass at a layer's end, as its placement words priced it)
            if self.kv_disk_store_asked().is_some() {
                cut.ask_disk_tier();
            }
            // the host's move pool, kept out of KFD's bound beside the store (ADR-0050 role 20)
            // a member of a group across processes registers no region with this process: nothing
            // is kept back for it
            if self.member.is_some() {
                cut.move_pool(crate::kernels::schedule::RegionsKept::Nothing);
            } else {
                cut.move_pool(
                    match super::precision::move_pool_of(self.plan.as_deref().unwrap_or(&[])) {
                        Some(bytes) => crate::kernels::schedule::RegionsKept::Pool(bytes),
                        None => crate::kernels::schedule::RegionsKept::Fallback,
                    },
                );
            }
        }
    }

    /// **The ranks this process runs of its group**: a member's own (its cards, or an emulated
    /// member's emulated ranks on its one card), every rank of a group in this process, one card
    /// otherwise.
    fn local_ranks(&self) -> usize {
        match (self.member.as_ref(), self.emulated) {
            (Some(_), Some(local)) => local,
            (Some(_), None) => self.span.len().max(1),
            (None, _) => self.tensor_ranks(),
        }
    }

    /// **The host bytes the plan's `kv-host-store` role names** (ABI 50), zero where it names none;
    /// a card test's store where one is set ([`kv_host_store_for_tests`]).
    fn kv_host_store_bytes(&self) -> u64 {
        #[cfg(test)]
        if kv_host_store_for_tests::bytes() > 0 {
            return kv_host_store_for_tests::bytes();
        }
        super::precision::kv_host_store_of(self.plan.as_deref().unwrap_or(&[]))
    }

    /// **The disk tier a load's cut is asked** (role 21's bytes and seal in the directory group 46
    /// named), for either engine; `None`, named once, where the load was told no directory.
    fn disk_store_ask(&self) -> Option<tenta_pool_runtime::deep_queue::DiskStoreAsk> {
        match (self.kv_disk_store_asked(), self.disk_directory.clone()) {
            (Some((bytes, sealed)), Some(directory)) => {
                Some(tenta_pool_runtime::deep_queue::DiskStoreAsk {
                    bytes,
                    sealed,
                    directory,
                })
            }
            (Some((bytes, _)), None) => {
                eprintln!(
                    "tenta-backend-amd kv_disk_store asked={bytes} slots=0 cut=\"the load was \
                     told no disk directory (group 46)\""
                );
                None
            }
            (None, _) => None,
        }
    }

    /// **The disk tier the plan's `kv-disk-store` role names** (ABI 66 role 21), `(bytes, sealed)`;
    /// a card test's tier where one is set ([`kv_disk_store_for_tests`]).
    fn kv_disk_store_asked(&self) -> Option<(u64, bool)> {
        #[cfg(test)]
        if let Some(asked) = kv_disk_store_for_tests::asked() {
            return Some(asked);
        }
        super::precision::kv_disk_store_of(self.plan.as_deref().unwrap_or(&[]))
    }

    fn pool(&self) -> AmdPluginResult<KvPoolSize> {
        Ok(match self.policy.pool_kind {
            WorkspacePolicyRepr::POOL_WHOLE => KvPoolSize::Whole,
            WorkspacePolicyRepr::POOL_POSITIONS => KvPoolSize::Positions(
                usize::try_from(self.policy.pool_value)
                    .map_err(|_| AmdPluginRefusal::MalformedStruct("workspace pool positions"))?,
            ),
            WorkspacePolicyRepr::POOL_FIT_DEVICE => KvPoolSize::FitDevice,
            WorkspacePolicyRepr::POOL_FIT_BUDGET => KvPoolSize::FitBudget(self.policy.pool_value),
            // **The one byte budget** (ABI 50): the arenas span what the card's fit allows and are
            // backed on demand from `pool_value` bytes ([`ScheduleCut::cap_budget`])
            WorkspacePolicyRepr::POOL_ONE_BUDGET => KvPoolSize::FitDevice,
            _ => return Err(AmdPluginRefusal::MalformedStruct("workspace pool kind")),
        })
    }

    fn weights_on_card(&self) -> AmdPluginResult<WeightsOnCard> {
        Ok(match self.policy.weights_on_card_kind {
            WorkspacePolicyRepr::WEIGHTS_FIT => WeightsOnCard::Fit,
            WorkspacePolicyRepr::WEIGHTS_WHOLE => WeightsOnCard::Whole,
            WorkspacePolicyRepr::WEIGHTS_AT_MOST => {
                WeightsOnCard::AtMost(self.policy.weights_on_card_value)
            }
            _ => return Err(AmdPluginRefusal::MalformedStruct("weights placement kind")),
        })
    }

    /// Decodes the staged metadata against the manifest this load was begun with.
    fn decode_metadata(&self) -> AmdPluginResult<ResidentMetadata> {
        self.with_metadata_context(|context| {
            ResidentMetadata::decode(&self.metadata.bytes, context)
                .map(crate::kernels::gemma4::muse::onto_gemma4_road)
                .map_err(|error| manifest_refusal(&error))
        })
    }

    /// Runs `read` with what this load was begun with, which its metadata is held to.
    fn with_metadata_context<T>(
        &self,
        read: impl FnOnce(&ResidentMetadataContext<'_>) -> AmdPluginResult<T>,
    ) -> AmdPluginResult<T> {
        // The manifest's own descriptor, which `begin` has already compared with the snapshot's
        // profile reference. One profile, named once.
        let profile = lookup_resident_profile(&self.manifest.profile)
            .map_err(|error| manifest_refusal(&error))?;
        let admitted_source = AdmittedSourceDescriptor {
            identity: self
                .snapshot
                .source_artifact_hash
                .to_hash()
                .map_err(|_| AmdPluginRefusal::ArtifactHashMismatch)?,
            length: self.snapshot.source_artifact_length,
        };
        let expected_snapshot = self
            .snapshot
            .snapshot_hash
            .to_hash()
            .map_err(|_| AmdPluginRefusal::ArtifactHashMismatch)?;
        let expected_binding_schema = BindingSchemaExpectation {
            id: self.manifest.binding_schema_id.clone(),
            version: self.manifest.binding_schema_version,
            hash: self.manifest.binding_schema_hash.clone(),
        };
        read(&ResidentMetadataContext {
            profile,
            manifest: Some(&self.manifest),
            admitted_source: &admitted_source,
            expected_model_snapshot: &expected_snapshot,
            expected_binding_schema: &expected_binding_schema,
        })
    }

    /// **NemoChonk Nano's cut** (ADR-0016 amendment of 2026-12-22): the pair priced and its memory taken over the two
    /// cards `span_tensor` named, then the constants, which arrived before the first weight.
    fn cut_nano(&self) -> AmdPluginResult<super::nano::NanoLoad> {
        if !self.tensor_span || self.member.is_some() || self.emulated.is_some() {
            return Err(super::nano::placement_refused("one card"));
        }
        let address = self
            .manifest
            .content_address()
            .map_err(|error| manifest_refusal(&error))?;
        let mut load = self.with_metadata_context(|context| {
            super::nano::NanoLoad::open(
                self.span.iter().map(|(card, _)| card.clone()).collect(),
                context,
                &address,
                &self.metadata.bytes,
                (&self.policy, &self.rank_pools),
                self.plan.as_deref().unwrap_or(&[]),
            )
        })?;
        let constants = self
            .manifest
            .tensors
            .iter()
            .filter(|tensor| tensor.span == 1);
        for tensor in constants {
            let bytes = usize::try_from(tensor.offset)
                .ok()
                .zip(usize::try_from(tensor.length).ok())
                .and_then(|(start, length)| {
                    self.constants.bytes.get(start..start.checked_add(length)?)
                })
                .filter(|_| {
                    let end = tensor.offset + tensor.length;
                    self.constants.written.covers(tensor.offset, end)
                })
                .ok_or_else(|| {
                    AmdPluginRefusal::ModelManifest(format!(
                        "constants tensor {} was not written whole",
                        tensor.name
                    ))
                })?;
            let pieces = bytes.chunks(tenta_execution_artifact::MAX_CHUNK_BYTES);
            for (at, piece) in (tensor.offset..)
                .step_by(tenta_execution_artifact::MAX_CHUNK_BYTES)
                .zip(pieces)
            {
                let hash = tenta_execution_artifact::chunk_hash(piece)
                    .map_err(|error| manifest_refusal(&error))?;
                load.put(COMPONENT_CONSTANTS, at, piece, &hash)?;
            }
        }
        Ok(load)
    }

    /// **Whether this load is a Piper voice's** (ABI 35 group 34): the manifest names the voice
    /// profile, which the snapshot was already held to at `begin`.
    #[must_use]
    pub fn is_voice(&self) -> bool {
        is_voice_profile(&self.manifest.profile.name)
    }

    /// **Seals a voice** (ADR-0016 amendment of 2026-11-01): no weights span, so the metadata and
    /// the constants are the whole model; the metadata decoded against the manifest, every
    /// constants leaf compared with it, then the voice cut on the load's card (`kernels::piper`),
    /// its tensors reordered and uploaded once.
    ///
    /// # Errors
    /// A poisoned session, a metadata or a constants leaf the manifest does not name, a voice the
    /// programs do not compute, or the card's refusal.
    pub(crate) fn seal_voice(self) -> AmdPluginResult<LoadedVoice> {
        if self.poisoned {
            return Err(AmdPluginRefusal::ModelLoadPoisoned);
        }
        let length = self.metadata.bytes.len() as u64;
        if length == 0 || !self.metadata.written.covers(0, length) {
            return Err(AmdPluginRefusal::ModelManifest(
                "a voice seal arrived before its metadata was written".to_owned(),
            ));
        }
        let metadata = self.decode_metadata()?;
        check_constants_leaves(&self.manifest, &self.constants.bytes)?;
        let context = match &self.card {
            Some(card) => card.clone(),
            None => crate::submit::NativeContext::open_primary().map_err(|e| load_refusal(&e))?,
        };
        let voice = crate::kernels::piper::AmdVoice::from_resident(
            &context,
            &metadata,
            &self.constants.bytes,
        )
        .map_err(|error| {
            if error.kind() == io::ErrorKind::InvalidInput {
                AmdPluginRefusal::ModelManifest(error.to_string())
            } else {
                load_refusal(&error)
            }
        })?;
        let facts = *voice.facts();
        Ok(LoadedVoice {
            security: self.security,
            incarnation: self.incarnation,
            device: self.device,
            voice: std::sync::Arc::new(std::sync::Mutex::new(voice)),
            facts,
        })
    }

    /// **Whether this load is a DFlash drafter's** (TF-P02-021): the manifest names the drafter
    /// profile, which the snapshot was already held to at `begin`.
    #[must_use]
    pub fn is_drafter(&self) -> bool {
        let profile = &self.manifest.profile;
        tenta_execution_artifact::is_dflash_profile(&profile.name, profile.version)
            || tenta_execution_artifact::is_dspine_profile(&profile.name, profile.version)
            || tenta_execution_artifact::is_nano_mtp_profile(&profile.name, profile.version)
    }

    /// **Cuts a drafter's destination**: the metadata, complete and checked against its section,
    /// decodes to a shape whose layout is exactly the manifest's one weights tensor, and one device
    /// allocation of that length takes the writes.
    fn plan_drafter(&mut self) -> AmdPluginResult<()> {
        let length = self.metadata.bytes.len() as u64;
        if length == 0 || !self.metadata.written.covers(0, length) {
            return Err(AmdPluginRefusal::ModelManifest(
                "a drafter's weights arrived before its whole metadata".to_owned(),
            ));
        }
        let section = self
            .manifest
            .sections
            .first()
            .filter(|section| section.length == length)
            .ok_or_else(|| {
                AmdPluginRefusal::ModelManifest(
                    "the drafter metadata is not the manifest's section".to_owned(),
                )
            })?;
        let digest: [u8; 32] = Sha256::digest(&self.metadata.bytes).into();
        if section.hash.digest() != &digest {
            return Err(AmdPluginRefusal::ArtifactHashMismatch);
        }
        let profile = &self.manifest.profile;
        let (shape, tensor_name) =
            if tenta_execution_artifact::is_dspine_profile(&profile.name, profile.version) {
                (
                    ResidentDrafterShape::DSpine(
                        tenta_execution_artifact::decode_dspine_shape(&self.metadata.bytes)
                            .map_err(|error| manifest_refusal(&error))?,
                    ),
                    tenta_execution_artifact::DSPINE_IMAGE_TENSOR,
                )
            } else if tenta_execution_artifact::is_nano_mtp_profile(&profile.name, profile.version)
            {
                let head = tenta_execution_artifact::NanoMtpHead::decode(&self.metadata.bytes)
                    .map_err(|error| manifest_refusal(&error))?;
                (
                    ResidentDrafterShape::Nano(head),
                    tenta_execution_artifact::NANO_MTP_IMAGE_TENSOR,
                )
            } else {
                let (shape, projections) =
                    tenta_execution_artifact::decode_dflash_image_shape(&self.metadata.bytes)
                        .map_err(|error| manifest_refusal(&error))?;
                // (an image of `Q4_K` projections loads under its own version, `TFDFSH06`'s)
                if tenta_execution_artifact::dflash_image_profile_version(&shape, projections)
                    != profile.version
                {
                    return Err(AmdPluginRefusal::ModelManifest(
                        "the drafter's profile version is not the one its shape loads under"
                            .to_owned(),
                    ));
                }
                (
                    ResidentDrafterShape::DFlash(shape, projections),
                    tenta_execution_artifact::DFLASH_IMAGE_TENSOR,
                )
            };
        let (Some(total), Some(card_bytes)) = (shape.image_bytes(), shape.card_bytes()) else {
            return Err(AmdPluginRefusal::ModelManifest(
                "the drafter's shape cuts no layout".to_owned(),
            ));
        };
        let image = match self.manifest.tensors.as_slice() {
            [tensor]
                if tensor.name == tensor_name
                    && tensor.span == 0
                    && tensor.offset == 0
                    && tensor.length == total as u64 =>
            {
                tensor.length
            }
            _ => {
                return Err(AmdPluginRefusal::ModelManifest(
                    "a drafter manifest holds exactly its image".to_owned(),
                ));
            }
        };
        // **On the card the load was begun on** (multi-GPU slice E2): a spanned model's drafter
        // loads on its last card, which is not the selected one.
        let context = match self.card.clone() {
            Some(card) => card,
            None => crate::submit::NativeContext::open_primary().map_err(|e| load_refusal(&e))?,
        };
        let card = card_bytes as u64;
        let mut tables = Vec::new();
        tables
            .try_reserve_exact(usize::try_from(image - card).unwrap_or(usize::MAX))
            .map_err(|error| {
                AmdPluginRefusal::ModelManifest(format!("the drafter's host tables: {error}"))
            })?;
        tables.resize(usize::try_from(image - card).unwrap_or(0), 0);
        let mut buffer = crate::memory::MemoryBuffer::allocate(
            &context,
            card,
            crate::memory::MemoryKind::DeviceData,
        )
        .map_err(|error| load_refusal(&error))?;
        buffer.zero().map_err(|error| load_refusal(&error))?;
        self.weights = WeightsDestination::Drafter {
            shape,
            image: buffer,
            tables,
            card: card_bytes,
        };
        Ok(())
    }

    /// **Seals a drafter's load**: every leaf written, the image whole.
    pub fn seal_drafter(self) -> AmdPluginResult<LoadedDrafter> {
        if self.poisoned {
            return Err(AmdPluginRefusal::ModelLoadPoisoned);
        }
        if let Some((tensor, leaf)) = self.leaves.first_unverified(&self.manifest) {
            return Err(AmdPluginRefusal::ModelManifest(format!(
                "weights leaf {leaf} of tensor {tensor} was never written"
            )));
        }
        let Self {
            device,
            physical,
            snapshot,
            policy,
            weights,
            card,
            precision,
            ..
        } = self;
        match weights {
            WeightsDestination::Drafter {
                shape,
                image,
                tables,
                ..
            } => {
                // The pair cuts everything but the image when it takes the head in.
                if matches!(shape, ResidentDrafterShape::Nano(_)) {
                    return Ok(LoadedDrafter {
                        device,
                        physical,
                        snapshot: snapshot.snapshot_hash,
                        shape,
                        drafter: None,
                        gemma4: None,
                        nano: Some(image),
                    });
                }
                let seats = usize::try_from(policy.seats).unwrap_or(1).max(1);
                // **A drafter's rings are records reserved at its load, whatever pool kind the load
                // names** (the memory plan's S4b; TF-P02-104, 2026-11-15): its load holds its fixed
                // part alone, and its attach decides the rest. Beside a target under the one byte
                // budget a ring is a record of that card's `P`, mapped when a seat's drafting takes it;
                // beside a target cut at its size every ring is backed at the attach. A host loads its
                // drafter `POOL_WHOLE`, so housing the rings by the drafter load's own kind backed them
                // at the load beside a one-budget target, past the fixed part the host plans it at.
                let rings = crate::kernels::ring_cache::RingMode::Records;
                let context = match card {
                    Some(card) => card,
                    None => crate::submit::NativeContext::open_primary()
                        .map_err(|e| load_refusal(&e))?,
                };
                // the rows of the target's prompt passes it appends: the plan's pass (ABI 22), which
                // the host asks of the drafter's load as of its target's
                // **Gemma 4's drafter** (its layers attend under their own windows) and **Muse Glimmer's** (one radius,
                // non-causal, its `Q4_K` projections the GGUF's own): cut for Gemma's program
                if let ResidentDrafterShape::DFlash(dflash, projections) = &shape
                    && (dflash.has_layer_windows()
                        || crate::kernels::gemma4::dflash::muse_geometry(dflash))
                {
                    let drafter = crate::kernels::gemma4::dflash::Gemma4Drafter::new(
                        &context,
                        (dflash.clone(), *projections),
                        (std::rc::Rc::new(image), tables),
                        (
                            seats,
                            // its contexts address the target's served window (zero names none: the whole-backed
                            // pool's)
                            usize::try_from(policy.selected_context)
                                .ok()
                                .filter(|&window| window > 0)
                                .unwrap_or(crate::kernels::gemma4::dflash::GEMMA4_DRAFT_POSITIONS),
                            // the mixed engine's drafter captures its target's widest pass (ABI 22's pass at least)
                            precision.pass,
                        ),
                    )
                    .map_err(|error| load_refusal(&error))?;
                    return Ok(LoadedDrafter {
                        device,
                        physical,
                        snapshot: snapshot.snapshot_hash,
                        shape,
                        drafter: None,
                        gemma4: Some(Box::new(drafter)),
                        nano: None,
                    });
                }
                let drafter = match &shape {
                    ResidentDrafterShape::DFlash(_, projections)
                        if *projections != tenta_execution_artifact::DFlashEncoding::Q8_0 =>
                    {
                        return Err(AmdPluginRefusal::ModelManifest(
                            "the mixed engine's DFlash drafter reads interleaved Q8_0 projections only: a GGUF \
                             drafter's Q4_K image drafts in Gemma 4's program (Muse Glimmer's)"
                                .to_owned(),
                        ));
                    }
                    ResidentDrafterShape::DFlash(dflash, _) => {
                        crate::kernels::drafter::Drafter::DFlash(
                            crate::kernels::dflash::DFlashDrafter::with_rings(
                                &context,
                                dflash.clone(),
                                std::rc::Rc::new(image),
                                tables,
                                (
                                    seats,
                                    precision.pass,
                                    seats.min(crate::kernels::schedule::DRAFT_SEATS),
                                ),
                                rings,
                            )
                            .map_err(|error| load_refusal(&error))?,
                        )
                    }
                    ResidentDrafterShape::DSpine(dspine) => {
                        crate::kernels::drafter::Drafter::DSpine(
                            crate::kernels::dspine::DSpineDrafter::resident_with_rings(
                                &context,
                                dspine.clone(),
                                image,
                                tables,
                                (
                                    seats,
                                    precision.pass,
                                    crate::kernels::dspine::dspine_pool_rings(seats),
                                ),
                                dspine.vocabulary as usize,
                                rings,
                            )
                            .map_err(|error| load_refusal(&error))?,
                        )
                    }
                    ResidentDrafterShape::Nano(_) => {
                        return Err(AmdPluginRefusal::ModelLoadPoisoned);
                    }
                };
                Ok(LoadedDrafter {
                    device,
                    physical,
                    snapshot: snapshot.snapshot_hash,
                    shape,
                    drafter: Some(Box::new(drafter)),
                    gemma4: None,
                    nano: None,
                })
            }
            WeightsDestination::Released => Err(AmdPluginRefusal::ModelLoadPoisoned),
            _ => Err(AmdPluginRefusal::ModelManifest(
                "a drafter seal arrived before its image was written".to_owned(),
            )),
        }
    }

    /// Builds the plan and cuts the engine, once the metadata and the constants are complete.
    ///
    /// **The ordering rule, stated rather than assumed.** A host writes the resident metadata
    /// (component 2), then the constants span (component 1), then the weights arena (component 0).
    /// A weights chunk that arrives before the first two are complete is refused by name: the
    /// arena's size, the planes inside it and the norms the engine uploads all come out of the
    /// metadata, so there is nowhere for that byte to go.
    /// **The cut of a Gemma 4 text load** (profile kind 16) on AMD's dense engine
    /// (`NativePrefillEngine::with_gemma4`): one card, half-precision cache, the pool priced by the model's
    /// `KvRows` (`dense_budget_extent` over its rows and their width); or a tensor group in this process, real cards
    /// or emulated ranks ([`Self::cut_gemma4_ranks`]). A span by layers, a member of a group across processes and a
    /// weight tier the host set (`set_tiers`: weights streamed from disk) are refused by name, as is a weights placement
    /// that splits past the per-layer token table. **The FP8 cache** (ADR-0050 amendment of 2026-12-07) is cut where
    /// the model is whole on one card and its layers' attention has FP8 programs (the 31B,
    /// `kernels::gemma4::gemma4_fp8_cache_runs`): plain codes, `CacheStreams::GEMMA4_FP8`; a group's ranks where every rank's
    /// shape has the FP8 programs (the 31B's pair), elsewhere half precision, a written FP8 cache there refused by name.
    fn cut_gemma4(&mut self, metadata: ResidentMetadata) -> AmdPluginResult<WeightsDestination> {
        if (!self.span.is_empty() && !self.tensor_span)
            || self.member.is_some()
            || self.tiers.is_some()
        {
            return Err(AmdPluginRefusal::ModelManifest(format!(
                "{}; a span by layers, a member of a group across processes or streamed weights were asked",
                crate::plugin::placement::GEMMA4_PRICED_BY_ITS_ROWS
            )));
        }
        let asked = self.precision.cache;
        if self.tensor_group() {
            // **a group's ranks cut the FP8 cache where every rank's layers have its programs** (ADR-0049 amendment of
            // 2026-12-07, the group's FP8 cache: the 31B's pair); elsewhere the model's own FP8 default falls back to
            // half precision, as the effective plan reports, and a written FP8 cache is refused by name
            let ranks = self.tensor_ranks();
            let runs = (0..ranks).all(|rank| {
                crate::kernels::gemma4::gemma4_rank_shape(&metadata.shape, rank, ranks)
                    .is_ok_and(|own| crate::kernels::gemma4::gemma4_fp8_cache_runs(&own))
            });
            let cache = if asked == crate::kernels::catalogue::CacheStreams::HALF {
                asked
            } else if asked.fp8_keys && runs {
                crate::kernels::catalogue::CacheStreams::GEMMA4_FP8
            } else if self.precision.cache_demanded() {
                return Err(AmdPluginRefusal::ModelManifest(
                    GEMMA4_GROUP_FP8_CACHE_REFUSED.to_owned(),
                ));
            } else {
                crate::kernels::catalogue::CacheStreams::HALF
            };
            self.precision.cache = cache;
            return self.cut_gemma4_ranks(metadata, cache);
        }
        let cache = if asked == crate::kernels::catalogue::CacheStreams::HALF {
            asked
        } else if asked.fp8_keys && crate::kernels::gemma4::gemma4_fp8_cache_runs(&metadata.shape) {
            crate::kernels::catalogue::CacheStreams::GEMMA4_FP8
        } else {
            return Err(AmdPluginRefusal::ModelManifest(
                crate::kernels::gemma4::GEMMA4_FP8_CACHE_SHAPE_REFUSED.to_owned(),
            ));
        };
        let rows = tenta_pool_runtime::KvRows::of(&metadata.shape).ok_or_else(|| {
            AmdPluginRefusal::ModelManifest("the Gemma 4 shape states no key/value rows".to_owned())
        })?;
        self.promise_move_pool();
        let (extent, budget) =
            self.dense_budget_extent(self.extent()?, &[rows.rows()], rows.row_elements(), cache)?;
        let shape = metadata.shape;
        let arena_bytes = tenta_execution_artifact::gemma4_weight_parts(&metadata)
            .map(|[_, table]| table.offset + table.length)
            .map_err(|error| AmdPluginRefusal::ModelManifest(error.to_string()))?;
        // the host's prompt word (the policy's chunk, ADR-0050 decision 8): a ring pool is cut for it
        let word_rows = usize::try_from(self.policy.prefill_chunk_tokens).unwrap_or(usize::MAX);
        let engine = NativePrefillEngine::with_gemma4(
            metadata,
            word_rows,
            extent,
            self.weights_on_card()?,
            self.policy.kv_in_host,
            self.card.clone(),
            budget,
            None,
            self.precision.w4a8(),
            self.precision.token_int8,
            cache,
        )
        .map_err(|error| load_refusal(&error))?;
        Ok(WeightsDestination::Gemma4 {
            engine: Box::new(engine),
            shape,
            arena_bytes,
        })
    }

    /// **VoxCPM2 on the dense engine** (ADR-0071): one whole card (a span, a group, an emulated rank or a weight tier
    /// refused by name), under the one byte budget alone (`voxcpm2_plan_refusal`), its pool cut over both LMs' key/value
    /// layers in half precision and its weights whole on the card.
    fn cut_voxcpm2(&mut self, metadata: ResidentMetadata) -> AmdPluginResult<WeightsDestination> {
        if !self.span.is_empty()
            || self.member.is_some()
            || self.emulated.is_some()
            || self.tiers.is_some()
        {
            return Err(AmdPluginRefusal::ModelManifest(
                "VoxCPM2 runs whole on one card: no span, group or weight tier".to_owned(),
            ));
        }
        if self.pool_mode() != tenta_cache::one_budget::PoolMode::OneBudget {
            return Err(AmdPluginRefusal::ModelManifest(
                "VoxCPM2's seats are records of P: its pool runs under the one byte budget (pool-accounting) alone"
                    .to_owned(),
            ));
        }
        let block = metadata.vox.as_ref().ok_or_else(|| {
            AmdPluginRefusal::ModelManifest("a VoxCPM2 load carries no VoxCPM2 block".to_owned())
        })?;
        let vox = tenta_voxcpm2::shape::VoxShape::of_metadata(block)
            .map_err(|error| AmdPluginRefusal::ModelManifest(error.to_string()))?;
        let layers = vox.base_lm.layers + vox.residual_lm.layers;
        let arena_bytes = metadata
            .sources
            .iter()
            .filter(|source| source.destination_span == 0)
            .map(|source| source.destination_offset + source.destination_length)
            .max()
            .unwrap_or(0);
        self.promise_move_pool();
        let (extent, budget) = self.dense_budget_extent(
            self.extent()?,
            &[layers],
            crate::kernels::voxcpm2::KV_ROW,
            crate::kernels::catalogue::CacheStreams::HALF,
        )?;
        let shape = metadata.shape;
        let engine = NativePrefillEngine::with_voxcpm2(
            metadata,
            extent,
            self.weights_on_card()?,
            self.policy.kv_in_host,
            self.card.clone(),
            budget,
        )
        .map_err(|error| load_refusal(&error))?;
        Ok(WeightsDestination::Vox {
            engine: Box::new(engine),
            shape,
            arena_bytes,
        })
    }

    /// **The ranks of a Gemma 4 tensor group** (ADR-0049 amendment of 2026-12-06, a layer's own cut): one dense engine
    /// a rank on its card (each emulated rank on the load's one card), each holding its window of the arena
    /// (`gemma4_rank_window` over the residency's model of this load's manifest, the reading the host's placement
    /// prices a rank by) whole on its card, and a pool over its own shape's rows (`gemma4_rank_shape`); the ranks'
    /// rows agree, so they cut one table under one budget, and they serve one host store.
    fn cut_gemma4_ranks(
        &mut self,
        metadata: ResidentMetadata,
        cache: crate::kernels::catalogue::CacheStreams,
    ) -> AmdPluginResult<WeightsDestination> {
        let span = |error: &dyn std::fmt::Display| AmdPluginRefusal::SpanRefused(error.to_string());
        let shape = metadata.shape;
        let stages = self.stage_ranges(shape.layers)?;
        let ranks = self.tensor_ranks();
        if stages.len() != ranks {
            return Err(AmdPluginRefusal::SpanRefused(format!(
                "a Gemma 4 group of {ranks} ranks over {} cards in this process",
                stages.len()
            )));
        }
        self.admit_emulated_pool()?;
        let facts = crate::kernels::gemma4::gemma4_facts(&shape);
        let model =
            tenta_tensor_parallel::residency::ShardModel::of_manifest(&self.manifest, &facts)
                .map_err(|error| span(&error))?;
        let mut windows = Vec::with_capacity(ranks);
        let mut rows = Vec::with_capacity(ranks);
        for rank in 0..ranks {
            windows.push(
                crate::kernels::gemma4::gemma4_rank_window(&model, rank, ranks)
                    .map_err(|error| span(&error))?,
            );
            let own = crate::kernels::gemma4::gemma4_pool_shape(&shape, rank, ranks)
                .map_err(|error| span(&error))?;
            rows.push(tenta_pool_runtime::KvRows::of(&own).ok_or_else(|| {
                AmdPluginRefusal::ModelManifest("a Gemma 4 rank's shape states no rows".to_owned())
            })?);
        }
        // **one table over the ranks** (`one_pool` below): every rank's rows are of one count and width
        let (count, width) = (rows[0].rows(), rows[0].row_elements());
        if rows
            .iter()
            .any(|own| (own.rows(), own.row_elements()) != (count, width))
        {
            return Err(AmdPluginRefusal::SpanRefused(
                "a Gemma 4 group whose ranks cache rows of different counts or widths".to_owned(),
            ));
        }
        let arena_bytes = tenta_execution_artifact::gemma4_weight_parts(&metadata)
            .map(|[_, table]| table.offset + table.length)
            .map_err(|error| AmdPluginRefusal::ModelManifest(error.to_string()))?;
        let cards: Vec<&crate::submit::NativeContext> =
            stages.iter().map(|(card, _)| card).collect();
        let extent = super::tensor::reserve_for_shards(
            self.extent()?,
            &cards,
            ranks,
            arena_bytes,
            true,
            true,
        )
        .map_err(|error| load_refusal(&error))?;
        self.promise_move_pool();
        let (extent, mut budget) = self.dense_budget_extent(extent, &[count], width, cache)?;
        // **a rank's host store within its share of KFD's system bound** (the dense group's rule)
        if ranks > 1
            && let Some(budget) = budget.as_mut()
            && let Some(room) = crate::memory::system_bound::registrable()
        {
            budget.host_store = budget
                .host_store
                .min(crate::kernels::schedule::group_store_share(
                    room,
                    ranks,
                    crate::memory::system_bound::promised(),
                    budget.move_pool,
                ));
        }
        let word_rows = usize::try_from(self.policy.prefill_chunk_tokens).unwrap_or(usize::MAX);
        let asked = self.weights_on_card()?;
        let mut engines = Vec::with_capacity(ranks);
        for (rank, ((card, _), window)) in stages.iter().zip(windows).enumerate() {
            let engine = NativePrefillEngine::with_gemma4(
                metadata.clone(),
                word_rows,
                extent,
                asked,
                self.policy.kv_in_host,
                Some(card.clone()),
                budget.clone(),
                Some(crate::kernels::gemma4::Gemma4Share {
                    rank,
                    ranks,
                    window: window.clone(),
                    bf16: self.precision.exchange_bf16_runs_on(ranks),
                }),
                // (the FP8 prompt products where the model's precision names them, each rank over its own planes)
                self.precision.w4a8(),
                // (Muse Glimmer's eight-bit activations: a row-parallel input's scale is the rank's slice's, ADR-0049
                // amendment of 2026-12-19, decision 3)
                self.precision.token_int8,
                cache,
            )
            .map_err(|error| load_refusal(&error))?;
            engines.push((Box::new(engine), window));
        }
        // **the ranks serve one store and one table** (the dense group's rule)
        if let Some(least) = engines
            .iter()
            .map(|(engine, _)| engine.host_store_chunks())
            .min()
        {
            for (engine, _) in &mut engines {
                engine
                    .cut_host_store_to(least)
                    .map_err(|error| load_refusal(&error))?;
            }
        }
        one_store(
            engines
                .iter()
                .map(|(engine, _)| engine.host_tier().map_or(0, |(_, slots, ..)| slots)),
        )?;
        one_pool(engines.iter().map(|(engine, _)| engine.kv_pool().blocks()))?;
        Ok(WeightsDestination::Gemma4Ranks { engines, shape })
    }

    fn plan_now(&mut self) -> AmdPluginResult<()> {
        match self.weights {
            WeightsDestination::Unplanned => {}
            WeightsDestination::Released => return Err(AmdPluginRefusal::ModelLoadPoisoned),
            WeightsDestination::Dense { .. }
            | WeightsDestination::Gemma4 { .. }
            | WeightsDestination::Vox { .. }
            | WeightsDestination::Gemma4Ranks { .. }
            | WeightsDestination::Mixed { .. }
            | WeightsDestination::DenseStages { .. }
            | WeightsDestination::MixedStages { .. }
            | WeightsDestination::Drafter { .. }
            | WeightsDestination::Whisper { .. }
            | WeightsDestination::Vision { .. }
            | WeightsDestination::PostNorm { .. }
            | WeightsDestination::Nano(_) => return Ok(()),
        }
        if self.is_drafter() {
            return self.plan_drafter();
        }
        if self.metadata.bytes.is_empty() {
            return Err(AmdPluginRefusal::ModelManifest(
                "a weights chunk arrived before the resident metadata it is described by"
                    .to_owned(),
            ));
        }
        // **The metadata is read as one span, so it is checked as one span.**
        //
        // The constants span below and the weights arena at seal are both checked against a length
        // the metadata *declares*; the metadata itself is the thing that would declare its own, so
        // there is no such number before it is decoded. What there is, is the extent the host has
        // written: `Staged::place` grows the buffer to the highest end it has seen and fills the
        // gap with zeros, so a chunk that was skipped between two that arrived reads back as a run
        // of zeros no decoder can tell from data. `[0, bytes.len())` is exactly that case, and it
        // is the one a coverage map can answer. A metadata *truncated* at its tail is a different
        // failure and is caught by `ResidentMetadata::decode`, which runs out of bytes.
        if !self
            .metadata
            .written
            .covers(0, self.metadata.bytes.len() as u64)
        {
            return Err(AmdPluginRefusal::ModelManifest(format!(
                "the resident metadata is not complete: {} bytes were staged and the written \
                 extents do not cover them",
                self.metadata.bytes.len()
            )));
        }
        // The pair's receiver decodes the metadata and checks the constants itself, a tensor at a time.
        if super::nano::is_nano(&self.manifest) {
            self.promise_move_pool();
            self.weights = WeightsDestination::Nano(Box::new(self.cut_nano()?));
            return Ok(());
        }
        let metadata = self.decode_metadata()?;
        let constants_end = metadata
            .sources
            .iter()
            .filter(|source| source.destination_span == 1)
            .try_fold(0_u64, |end, source| {
                source
                    .destination_offset
                    .checked_add(source.destination_length)
                    .map(|record_end| end.max(record_end))
            })
            .ok_or_else(|| {
                AmdPluginRefusal::ModelManifest("a constants record ends past the span".to_owned())
            })?;
        if !self.constants.written.covers(0, constants_end) {
            return Err(AmdPluginRefusal::ModelManifest(format!(
                "the constants span is not complete: {constants_end} bytes are described and the \
                 written extents do not cover them"
            )));
        }
        // ADR-0035: the constants arrive as flat writes (their chunk hash is the digest of the
        // write's own bytes), so the tensors inside them are checked here, whole, against the
        // manifest's leaves, before any of them reaches a plan. A few MiB.
        check_constants_leaves(&self.manifest, &self.constants.bytes)?;
        if let Some(why) = &self.precision_refusal {
            return Err(load_refusal(&io::Error::new(
                io::ErrorKind::InvalidInput,
                why.clone(),
            )));
        }
        // **a lone decode row's own product is answered only where it runs** (role 23, ADR-0050 amendment of
        // 2026-12-07): every other load refuses a REQUIRED entry and drops a PREFERRED one, unechoed
        let runs = super::precision::lone_decode_row_runs(
            metadata.schedule_class,
            !self.span.is_empty(),
            self.emulated.is_some(),
            self.member.is_some(),
        );
        super::precision::answer_lone_decode_row(
            self.plan.as_deref().unwrap_or(&[]),
            runs,
            &mut self.precision,
        )
        .map_err(|why| load_refusal(&io::Error::new(io::ErrorKind::InvalidInput, why)))?;
        // **a prompt's delta rule over split bfloat16 halves is answered only where a recurrence is walked** (role 25,
        // ADR-0050 amendment of 2026-12-10)
        super::precision::answer_delta_split(
            self.plan.as_deref().unwrap_or(&[]),
            super::precision::delta_split_runs(
                metadata.schedule_class,
                metadata.shape.recurrence.is_some(),
            ),
            &mut self.precision,
        )
        .map_err(|why| load_refusal(&io::Error::new(io::ErrorKind::InvalidInput, why)))?;
        self.weights = match metadata.schedule_class {
            0 => {
                let plan = plan::dense_plan(&metadata, &self.constants.bytes)
                    .map_err(|error| AmdPluginRefusal::ModelManifest(error.to_string()))?;
                crate::plugin::placement::admit_shape(0, &metadata.shape)?;
                let stages = self.stage_ranges(plan.layer_count)?;
                if !stages.is_empty() {
                    return self.cut_dense_stages(plan, metadata.shape, stages);
                }
                let streaming = self.stream_setup(
                    &metadata.shape,
                    &plan::dense_layer_planes(&plan),
                    &plan.arena_sources,
                )?;
                // **The weight ask reaches the dense engine too** (TF-P02-068 phase C item 2). It
                // crossed in the same policy words and was dropped here, so `--vram-budget` bound a
                // Bielik's pool and never its weights. **And the host tier's allowance** (slice
                // D2): the policy word the mixed cut below reads, dropped here until the dense pool
                // could spend host memory.
                // (the plan's move pool promised to the card's bound before the cut counts what a
                // host store may still register, as the mixed load below)
                self.promise_move_pool();
                // **The plan's cache, which a model whole on its card holds** (ADR-0050 amendment
                // of 2026-11-27): half precision or the dense engine's FP8 cache.
                let cache = self.precision.cache;
                let (extent, budget) = self.dense_budget_extent(
                    self.extent()?,
                    &[plan.layer_count],
                    crate::kernels::chunk::DenseHeads::WHOLE.kv_elements(),
                    cache,
                )?;
                // **On the card the load was begun on** (ADR-0061 prerequisite P1).
                let mut engine = NativePrefillEngine::with_pooled_cache_staged(
                    plan.arena_bytes,
                    plan.layer_count,
                    extent,
                    self.weights_on_card()?,
                    self.policy.kv_in_host,
                    plan.rms_epsilon,
                    plan.feed_forward,
                    plan.shape,
                    streaming,
                    None,
                    self.card.clone(),
                    budget,
                    cache,
                )
                .map_err(|error| load_refusal(&error))?;
                // **a lone decode row's own product** where the plan names it (role 23): the model whole on its card
                engine.set_lone_decode_row(self.precision.lone_decode_row);
                WeightsDestination::Dense {
                    plan: Box::new(plan),
                    engine: Box::new(engine),
                    shape: metadata.shape,
                }
            }
            // **Gemma 4's text program runs on AMD's dense engine** (profile kind 16, the owner's order of
            // 2026-12-02: a dense model like the others), told apart by the Gemma 4 block its metadata carries
            // under its schedule class 1: one card, its pool cut over the model's rows under the one byte budget
            // where the plan names it, the weights whole on the card or with the per-layer token table alone in
            // host memory
            tenta_execution_artifact::GEMMA4_SCHEDULE_CLASS if metadata.gemma4.is_some() => {
                self.cut_gemma4(metadata)?
            }
            // **VoxCPM2 runs on AMD's dense engine** (profile kind 17, schedule class 6, ADR-0071): one card, its pool
            // cut over both LMs' key/value layers under the one byte budget, its weights whole on the card
            tenta_execution_artifact::VOX_SCHEDULE_CLASS if metadata.vox.is_some() => {
                self.cut_voxcpm2(metadata)?
            }
            // **The post-norm cross-encoder runs on one card** (profile kind 15, ADR-0043 amendment of
            // 2026-12-01), on the mixed engine's schedule number under its own profile, told apart by
            // the post-norm block its metadata carries.
            tenta_execution_artifact::POST_NORM_SCHEDULE_CLASS if metadata.post_norm.is_some() => {
                if !self.span.is_empty()
                    || self.member.is_some()
                    || self.emulated.is_some()
                    || self.tiers.is_some()
                {
                    return Err(AmdPluginRefusal::ModelManifest(
                        "a post-norm encoder runs whole on one card: no span, group or weight tier"
                            .to_owned(),
                    ));
                }
                let context = match &self.card {
                    Some(card) => card.clone(),
                    None => crate::submit::NativeContext::open_primary()
                        .map_err(|error| load_refusal(&error))?,
                };
                let cut = crate::kernels::post_norm::PostNormCut::new(
                    &context,
                    &metadata,
                    self.policy.selected_context,
                )
                .map_err(|error| AmdPluginRefusal::ModelManifest(error.to_string()))?;
                WeightsDestination::PostNorm {
                    cut: Box::new(cut),
                    shape: metadata.shape,
                }
            }
            1 => {
                let plan = plan::mixed_plan(&metadata, &self.constants.bytes)
                    .map_err(|error| AmdPluginRefusal::ModelManifest(error.to_string()))?;
                // A shape no engine runs is the load's named refusal, before the cut opens
                // anything: the cut's own refusal would cross as an error of the device.
                crate::plugin::placement::admit_shape(1, &metadata.shape)?;
                // A plane its product would write past its buffer with is refused by name too:
                // the write would fault the card and fence every model on it (the stock 27B's
                // `Q4_K` coefficient planes, 2026-11-05).
                plan::admit_mixed_plan_buffers(&plan).map_err(|error| {
                    AmdPluginRefusal::ModelManifest(format!(
                        "the AMD backend's mixed engine does not run this model's planes: {error}"
                    ))
                })?;
                let stages = self.stage_ranges(plan.shape.layers)?;
                if !stages.is_empty() {
                    return self.cut_mixed_stages(plan, stages, None);
                }
                let extent = self.extent()?;
                let streaming = self.stream_setup(
                    &plan.shape,
                    &plan::mixed_layer_planes(&plan),
                    &plan.arena_sources,
                )?;
                // The same four policy readers the seal used to hand the whole constructor, read
                // at the cut: the fit (`--vram-budget`, `weights_on_card`, the host tier) decides
                // here which piece each write lands in.
                let mut arena = plan::mixed_cut(
                    &plan,
                    extent.regions,
                    extent.positions,
                    extent.pool,
                    self.weights_on_card()?,
                    self.policy.kv_in_host,
                    streaming,
                    self.precision,
                    // **On the card the load was begun on** (ADR-0061 prerequisite P1).
                    self.card.clone(),
                    self.pool_mode(),
                )
                .map_err(|error| load_refusal(&error))?;
                self.promise_move_pool();
                self.cap_budget(&mut arena);
                WeightsDestination::Mixed {
                    plan: Box::new(plan),
                    arena: Box::new(arena),
                }
            }
            // **The routed-stream engine** (schedule class 5, a `qwen4exp` GGUF): the mixed engine with the stream's
            // gated residual, the shared expert and the n-gram layer, whole on one card. The file's tensors are
            // re-laid into the engine's own layout as they land.
            tenta_device::plugin::repr::stream_profile::SCHEDULE_CLASS => {
                let plan = plan::stream_plan(&metadata)
                    .map_err(|error| AmdPluginRefusal::ModelManifest(error.to_string()))?;
                crate::plugin::placement::admit_shape(
                    tenta_device::plugin::repr::stream_profile::SCHEDULE_CLASS,
                    &metadata.shape,
                )?;
                let parts = plan
                    .stream
                    .as_deref()
                    .ok_or_else(|| AmdPluginRefusal::ModelManifest("no stream part".to_owned()))?;
                let landing = tenta_schedule::stream::StreamLanding::new(parts, &metadata)
                    .map_err(|error| AmdPluginRefusal::ModelManifest(error.to_string()))?;
                // **A routed stream as a tensor group in one process** (ADR-0068 beside ADR-0049): every rank holds its
                // share of every expert's and the shared expert's width and of the recurrence's value heads, the
                // attention whole on every card; no span by layers and no member across instances
                if self.member.is_none() && self.tensor_group() {
                    let stages = self.stage_ranges(plan.shape.layers)?;
                    return self.cut_mixed_stages(plan, stages, Some(Box::new(landing)));
                }
                if !self.span.is_empty() || self.member.is_some() || self.emulated.is_some() {
                    return Err(AmdPluginRefusal::SpanRefused(
                        crate::plugin::placement::STREAM_SPAN_REFUSAL.to_owned(),
                    ));
                }
                let extent = self.extent()?;
                let mut cut = plan::mixed_cut(
                    &plan,
                    extent.regions,
                    extent.positions,
                    extent.pool,
                    self.weights_on_card()?,
                    self.policy.kv_in_host,
                    None,
                    self.precision,
                    self.card.clone(),
                    self.pool_mode(),
                )
                .map_err(|error| load_refusal(&error))?;
                self.promise_move_pool();
                self.cap_budget(&mut cut);
                WeightsDestination::Mixed {
                    plan: Box::new(plan),
                    arena: Box::new(StreamCut { cut, landing }),
                }
            }
            // **The routed-experts engine** (schedule class 4, ADR-0066 amendment of 2026-11-05): the
            // mixed engine's attention-only schedule whose every layer's feed-forward is the routed
            // block. A routed model is served whole on one card or as a tensor group in one process
            // (ADR-0049 amendment of 2026-12-07: every expert split by its width, the attention whole
            // on every card); no span by layers and no member across instances.
            tenta_execution_artifact::MOE_SCHEDULE_CLASS => {
                let plan = plan::routed_plan(&metadata, &self.constants.bytes)
                    .map_err(|error| AmdPluginRefusal::ModelManifest(error.to_string()))?;
                crate::plugin::placement::admit_shape(
                    tenta_execution_artifact::MOE_SCHEDULE_CLASS,
                    &metadata.shape,
                )?;
                if self.member.is_none() && self.tensor_group() {
                    let stages = self.stage_ranges(plan.shape.layers)?;
                    return self.cut_mixed_stages(plan, stages, None);
                }
                if !self.span.is_empty() || self.member.is_some() || self.emulated.is_some() {
                    return Err(AmdPluginRefusal::SpanRefused(
                        crate::plugin::placement::ROUTED_SPAN_REFUSAL.to_owned(),
                    ));
                }
                let extent = self.extent()?;
                let streaming = self.stream_setup(
                    &plan.shape,
                    &plan::mixed_layer_planes(&plan),
                    &plan.arena_sources,
                )?;
                let mut arena = plan::mixed_cut(
                    &plan,
                    extent.regions,
                    extent.positions,
                    extent.pool,
                    self.weights_on_card()?,
                    self.policy.kv_in_host,
                    streaming,
                    self.precision,
                    self.card.clone(),
                    self.pool_mode(),
                )
                .map_err(|error| load_refusal(&error))?;
                self.promise_move_pool();
                self.cap_budget(&mut arena);
                WeightsDestination::Mixed {
                    plan: Box::new(plan),
                    arena: Box::new(arena),
                }
            }
            // **The vision tower runs on one card** (ADR-0065 S3), on the Whisper encoder's schedule
            // class under its own profile, told apart by the vision block its metadata carries.
            tenta_execution_artifact::ENCODER_DECODER_SCHEDULE_CLASS
                if metadata.vision.is_some() =>
            {
                if !self.span.is_empty()
                    || self.member.is_some()
                    || self.emulated.is_some()
                    || self.tiers.is_some()
                {
                    return Err(AmdPluginRefusal::ModelManifest(
                        "a vision tower runs whole on one card: no span, group or weight tier"
                            .to_owned(),
                    ));
                }
                let context = match &self.card {
                    Some(card) => card.clone(),
                    None => crate::submit::NativeContext::open_primary()
                        .map_err(|error| load_refusal(&error))?,
                };
                let seats = usize::try_from(self.policy.seats)
                    .map_err(|_| AmdPluginRefusal::MalformedStruct("workspace seats"))?
                    .max(1);
                let cut = crate::kernels::vision_model::VisionCut::new(&context, &metadata, seats)
                    .map_err(|error| AmdPluginRefusal::ModelManifest(error.to_string()))?;
                WeightsDestination::Vision {
                    cut: Box::new(cut),
                    shape: metadata.shape,
                }
            }
            tenta_execution_artifact::ENCODER_DECODER_SCHEDULE_CLASS => {
                // **The Whisper engine runs on one card** (TF-P02-129): a span, a tensor group, a
                // member, an emulated group or weight tiers are refused by name before anything
                // is cut.
                if !self.span.is_empty()
                    || self.member.is_some()
                    || self.emulated.is_some()
                    || self.tiers.is_some()
                {
                    return Err(AmdPluginRefusal::ModelManifest(
                        "a Whisper model runs whole on one card: no span, group or weight tier"
                            .to_owned(),
                    ));
                }
                let context = match &self.card {
                    Some(card) => card.clone(),
                    None => crate::submit::NativeContext::open_primary()
                        .map_err(|error| load_refusal(&error))?,
                };
                let seats = usize::try_from(self.policy.seats)
                    .map_err(|_| AmdPluginRefusal::MalformedStruct("workspace seats"))?
                    .max(1);
                let cut = crate::kernels::whisper::WhisperCut::new(&context, &metadata, seats)
                    .map_err(|error| AmdPluginRefusal::ModelManifest(error.to_string()))?;
                WeightsDestination::Whisper {
                    cut: Box::new(cut),
                    vocabulary: metadata.shape.vocabulary,
                    shape: metadata.shape,
                }
            }
            other => {
                // A routed (class 4) manifest is refused with the routed shape's own sentence
                // (ADR-0066 slice S4: its placement answers, its load waits for the engine).
                crate::plugin::placement::admit_shape(other, &metadata.shape)?;
                return Err(AmdPluginRefusal::ModelManifest(format!(
                    "schedule class {other} has no engine in this backend"
                )));
            }
        };
        Ok(())
    }

    /// **Every check a span makes, on the cards' `gpu_id`s alone** (ABI 21 group 23): asked by
    /// `span_model` before it opens any card's context, so a refused span opens, caches and
    /// changes nothing. Refused unless it arrives before any chunk of a load that set no weight
    /// tiers and declared no span before, is two to thirty-two stages (ABI 24) whose ends strictly
    /// increase, names each card once and begins on the loading card; the last stage's end is held to the
    /// model's layer count once the metadata is read.
    pub fn admit_span(&self, stages: &[(u64, u32)]) -> AmdPluginResult<()> {
        if self.poisoned {
            return Err(AmdPluginRefusal::ModelLoadPoisoned);
        }
        // a plan set before the span, whose required exchange row names a group (S24-9 review
        // L3): a span of stages exchanges no partials, so the span is refused, the load as it was
        if let Some(why) = self
            .plan
            .as_deref()
            .and_then(|plan| super::precision::exchange_group_refusal(plan, 1))
        {
            return Err(AmdPluginRefusal::SpanRefused(why));
        }
        self.admit_unspanned()?;
        if super::nano::is_nano(&self.manifest) {
            return Err(super::nano::placement_refused("a span by layers"));
        }
        let most = tenta_device::plugin::repr::DEVICE_SPAN_MAX_STAGES;
        if !(2..=most).contains(&stages.len())
            || stages.windows(2).any(|pair| pair[0].1 >= pair[1].1)
            || stages.first().is_some_and(|(_, end)| *end == 0)
        {
            return Err(AmdPluginRefusal::SpanRefused(format!(
                "a span is two to {most} stages whose layer ends strictly increase"
            )));
        }
        let cards: Vec<u64> = stages.iter().map(|(card, _)| *card).collect();
        self.admit_span_cards(&cards)
    }

    /// **Every check a tensor-parallel group makes, on the cards' `gpu_id`s alone** (ABI 23 group
    /// 25): asked by `span_tensor` before it opens any card's context, so a refused group opens,
    /// caches and changes nothing. Refused unless it arrives before any chunk of a load that set no
    /// weight tiers and declared no span of either kind, is two to thirty-two ranks (ABI 24) of
    /// distinct cards
    /// whose rank zero is the loading card, and is a group this backend's engines run the model's
    /// schedule class in (a plan's exchange row naming another group, the dense pair's pipelined
    /// prompt and a class no engine sums refused by name). A group the model's units cannot give
    /// every rank a share of is refused by the residency rule at the cut.
    pub fn admit_tensor_span(&self, cards: &[u64]) -> AmdPluginResult<()> {
        if let Some(why) = self
            .plan
            .as_deref()
            .and_then(|plan| super::precision::exchange_group_refusal(plan, cards.len()))
        {
            return Err(AmdPluginRefusal::SpanRefused(why));
        }
        self.admit_unspanned()?;
        if !(2..=crate::kernels::group::MAX_GROUP_CARDS).contains(&cards.len()) {
            return Err(AmdPluginRefusal::SpanRefused(format!(
                "a tensor-parallel group is two to {} ranks",
                crate::kernels::group::MAX_GROUP_CARDS
            )));
        }
        if super::nano::is_nano(&self.manifest) {
            super::nano::admit_ranks(cards.len())?;
        }
        super::tensor::admit_group_cards(true, cards.len(), self.manifest.schedule_class)?;
        self.admit_span_cards(cards)
    }

    /// The byte budgets the ranks name for their own cards (ABI 94), held to the policy. NemoChonk Nano's pair cuts each card
    /// by its own; every other engine cuts all of them by the policy's one and refuses a figure.
    pub fn admit_rank_pools(
        &self,
        ranks: &[tenta_device::plugin::repr::TensorRankRepr],
    ) -> AmdPluginResult<()> {
        if tenta_device::plugin::repr::admit_rank_pools(ranks, &self.policy).is_err() {
            return Err(AmdPluginRefusal::SpanRefused(
                "a rank's byte budget under the policy's, or beside no byte budget".to_owned(),
            ));
        }
        if ranks.iter().any(|rank| rank.pool_bytes != 0) && !super::nano::is_nano(&self.manifest) {
            return Err(AmdPluginRefusal::SpanRefused(
                "a byte budget of its own for a rank: this engine cuts every rank's pool by the policy's"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// The checks a span of either kind makes of the load before its cards: a load that is not
    /// poisoned, declared no span, wrote nothing, set no weight tiers, is no drafter and is not
    /// emulated.
    fn admit_unspanned(&self) -> AmdPluginResult<()> {
        self.admit_unspanned_but_emulated()?;
        if self.emulated.is_some() {
            let refusal = format!(
                "tp-emulate runs a load on one card as a group of rank engines; a span of \
                 --devices names real cards ({})",
                crate::kernels::group::EMULATION_LABEL
            );
            eprintln!("tenta-backend-amd emulation refused: {refusal}");
            return Err(AmdPluginRefusal::SpanRefused(refusal));
        }
        Ok(())
    }

    /// [`Self::admit_unspanned`] but for emulation, which a member of a group across plugin
    /// instances may run its own ranks as (ADR-0049 slice S24-13b).
    fn admit_unspanned_but_emulated(&self) -> AmdPluginResult<()> {
        if self.poisoned {
            return Err(AmdPluginRefusal::ModelLoadPoisoned);
        }
        if !self.span.is_empty() {
            return Err(AmdPluginRefusal::SpanRefused(
                "this load already declared its stages".to_owned(),
            ));
        }
        if !self.metadata.bytes.is_empty()
            || !self.constants.bytes.is_empty()
            || !matches!(self.weights, WeightsDestination::Unplanned)
        {
            return Err(AmdPluginRefusal::SpanRefused(
                "a span is declared before the first chunk of its load".to_owned(),
            ));
        }
        if self.tiers.is_some() {
            return Err(AmdPluginRefusal::SpanRefused(
                "a spanned model streams no layer from disk in this build".to_owned(),
            ));
        }
        if self.is_drafter() {
            return Err(AmdPluginRefusal::SpanRefused(
                "a drafter model is not spanned".to_owned(),
            ));
        }
        Ok(())
    }

    /// A span's cards, by `gpu_id`: each named once, the first the loading card.
    fn admit_span_cards(&self, cards: &[u64]) -> AmdPluginResult<()> {
        for (index, card) in cards.iter().enumerate() {
            if cards[..index].contains(card) {
                return Err(AmdPluginRefusal::SpanRefused(
                    "a span names one card twice".to_owned(),
                ));
            }
        }
        if cards.first().copied() != Some(self.physical) {
            return Err(AmdPluginRefusal::SpanRefused(
                "the first stage is the card the load was begun on".to_owned(),
            ));
        }
        Ok(())
    }

    /// **The tensor group this load runs as, as far as it is declared**: an emulated group's ranks,
    /// a tensor span's ranks (ABI 23 `span_tensor`), one card otherwise (a pipeline's stages
    /// exchange no partials).
    fn tensor_ranks(&self) -> usize {
        // a member's group is the whole group across plugin instances, emulated ranks or not
        // (ADR-0049 slice S24-13b: an emulated member runs some of its ranks on one card)
        match (self.emulated, self.member.as_ref()) {
            (_, Some(member)) => member.ranks as usize,
            (Some(ranks), None) => ranks,
            (None, None) if self.tensor_span => self.span.len(),
            (None, None) => 1,
        }
    }

    /// **The rank this load's first card runs**: a member's first rank (ABI 25), zero otherwise.
    fn first_rank(&self) -> usize {
        self.member
            .as_ref()
            .map_or(0, |member| member.first_rank as usize)
    }

    /// **Every check a member of a group across plugin instances makes, on the cards' `gpu_id`s
    /// alone** (ABI 25 group 27): asked by `join_tensor_group` before it opens any card's context,
    /// so a refused member opens, caches and changes nothing. Refused unless the member is admitted
    /// with its listed cards (one to `ranks - 1` of them), arrives before any chunk of a load that
    /// set no weight tiers, declared no span of either kind and joined no group, names each card
    /// once with the loading card first, and is a group this backend's engines run the model's
    /// schedule class in. **An emulated member** (ADR-0049 slice S24-13b, `tp-emulate=k` beside
    /// `join_tensor_group`, bug-finding only) names its one card and runs `k` of the group's ranks on
    /// it: its ranks `first_rank..first_rank + k`, some and not all of the group.
    pub fn admit_tensor_member(
        &self,
        member: &tenta_device::plugin::repr::TensorMemberRepr,
        cards: &[u64],
    ) -> AmdPluginResult<()> {
        member
            .admit(cards.len())
            .map_err(|_| AmdPluginRefusal::SpanRefused("a member the ABI refuses".to_owned()))?;
        if let Some(local) = self.emulated {
            member.admit(local).map_err(|_| {
                AmdPluginRefusal::SpanRefused(format!(
                    "an emulated member runs {local} ranks from rank {} of a group of {}: some \
                     and not all of the group ({})",
                    member.first_rank,
                    member.ranks,
                    crate::kernels::group::EMULATION_LABEL
                ))
            })?;
            if cards.len() != 1 {
                return Err(AmdPluginRefusal::SpanRefused(format!(
                    "an emulated member runs its ranks on its one card and names {} ({})",
                    cards.len(),
                    crate::kernels::group::EMULATION_LABEL
                )));
            }
        }
        if self.member.is_some() || self.tensor_span {
            return Err(AmdPluginRefusal::SpanRefused(
                "this load already declared its group".to_owned(),
            ));
        }
        let ranks = member.ranks as usize;
        if let Some(why) = self
            .plan
            .as_deref()
            .and_then(|plan| super::precision::exchange_group_refusal(plan, ranks))
        {
            return Err(AmdPluginRefusal::SpanRefused(why));
        }
        self.admit_unspanned_but_emulated()?;
        if super::nano::is_nano(&self.manifest) {
            return Err(super::nano::placement_refused(
                "a member of a group across processes",
            ));
        }
        super::tensor::admit_group_cards(true, ranks, self.manifest.schedule_class)?;
        self.admit_span_cards(cards)
    }

    /// **Records the member a host declared with `join_tensor_group`** (ABI 25 group 27), its cards
    /// in rank order, after [`Self::admit_tensor_member`] holds them again on the opened contexts'
    /// `gpu_id`s. A refusal changes nothing.
    pub fn set_tensor_member(
        &mut self,
        member: tenta_device::plugin::repr::TensorMemberRepr,
        ranks: Vec<crate::submit::NativeContext>,
    ) -> AmdPluginResult<()> {
        let named: Vec<u64> = ranks.iter().map(|card| u64::from(card.gpu_id())).collect();
        self.admit_tensor_member(&member, &named)?;
        // an emulated member's ranks are its emulated stages on its one card (S24-13b)
        if self.emulated.is_none() {
            self.span = ranks.into_iter().map(|card| (card, 0)).collect();
            self.tensor_span = true;
        }
        self.member = Some(member);
        Ok(())
    }

    /// **Records the stages a host declared with `span_model`**, each stage's card and the layer
    /// its range ends at, after [`Self::admit_span`] holds them again on the opened contexts'
    /// `gpu_id`s. A refusal changes nothing.
    pub fn set_span(
        &mut self,
        stages: Vec<(crate::submit::NativeContext, u32)>,
    ) -> AmdPluginResult<()> {
        let named: Vec<(u64, u32)> = stages
            .iter()
            .map(|(card, end)| (u64::from(card.gpu_id()), *end))
            .collect();
        self.admit_span(&named)?;
        self.span = stages;
        Ok(())
    }

    /// **Records the ranks a host declared with `span_tensor`** (ABI 23 group 25), each rank's card
    /// in rank order, after [`Self::admit_tensor_span`] holds them again on the opened contexts'
    /// `gpu_id`s. A refusal changes nothing.
    pub fn set_tensor_span(
        &mut self,
        ranks: Vec<crate::submit::NativeContext>,
        pools: Vec<u64>,
    ) -> AmdPluginResult<()> {
        let named: Vec<u64> = ranks.iter().map(|card| u64::from(card.gpu_id())).collect();
        self.admit_tensor_span(&named)?;
        self.rank_pools = pools;
        // the layer ends of a group's ranks are not read: every rank runs every layer
        self.span = ranks.into_iter().map(|card| (card, 0)).collect();
        self.tensor_span = true;
        Ok(())
    }

    /// **Runs this load as an emulated tensor-parallel group of `ranks` rank engines on `card`**
    /// (ADR-0049 slice S24-E, `--diagnostics tp-emulate`), asked by `begin_model_load` before the first chunk
    /// of a model that is no drafter. The group size is refused by the words a group of real cards
    /// is (`admit_group_cards`: either engine's group of any size the span admits, slices S24-5 and
    /// S24-6). A refusal changes nothing.
    ///
    /// # Errors
    ///
    /// Refused for a drafter, a load that already streamed or declared a span, or a group the
    /// engines' sums do not run.
    pub fn emulate_group(
        &mut self,
        card: crate::submit::NativeContext,
        ranks: usize,
    ) -> AmdPluginResult<()> {
        self.admit_emulated(ranks)?;
        self.emulated = Some(ranks);
        self.emulated_card = Some(card);
        Ok(())
    }

    /// Every check [`Self::emulate_group`] makes, on the group size alone.
    fn admit_emulated(&self, ranks: usize) -> AmdPluginResult<()> {
        if self.is_drafter() || !self.span.is_empty() || self.emulated.is_some() {
            return Err(AmdPluginRefusal::SpanRefused(
                "an emulated group is a model's own load, declared once and never spanned"
                    .to_owned(),
            ));
        }
        if !self.metadata.bytes.is_empty() || !matches!(self.weights, WeightsDestination::Unplanned)
        {
            return Err(AmdPluginRefusal::SpanRefused(
                "an emulated group is declared before the first chunk of its load".to_owned(),
            ));
        }
        if super::nano::is_nano(&self.manifest) {
            return Err(super::nano::placement_refused("a group of emulated ranks"));
        }
        super::tensor::admit_group_cards(true, ranks, self.manifest.schedule_class)?;
        crate::kernels::group::TensorRank::new(0, ranks)
            .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))?;
        Ok(())
    }

    /// **Whether this load's stages run as a tensor-parallel group**: the host declared one with
    /// `span_tensor` (ABI 23 group 25) or the load is emulated.
    fn tensor_group(&self) -> bool {
        self.tensor_span || self.emulated.is_some()
    }

    /// [`super::tensor::admit_emulated_host_arenas`] for an emulated load: the most its ranks after
    /// the first on a card may place in host memory, `arena_of(rank)` each; nothing for any other
    /// load.
    fn admit_emulated_host_arenas(
        &self,
        cards: &[&crate::submit::NativeContext],
        arena_of: impl Fn(usize) -> AmdPluginResult<u64>,
    ) -> AmdPluginResult<()> {
        if self.emulated.is_none() {
            return Ok(());
        }
        let ids: Vec<u32> = cards.iter().map(|card| card.gpu_id()).collect();
        let mut needed = 0_u64;
        for rank in later_ranks_on_a_card(&ids) {
            needed = needed.saturating_add(arena_of(rank)?);
        }
        super::tensor::admit_emulated_host_arenas(needed)
    }

    /// **The weights a later rank of an emulated group places on its card** (S24-E, S24-4): the
    /// load's own ask for the first rank on a card and for every rank of a load that is not
    /// emulated; for a rank after the first on a card, at most what the card has free now less
    /// its headroom, this rank's working set and the declared pool of every rank on the card —
    /// so its shards stay on the card where the numbers allow, and the rest of them go to host
    /// memory rather than taking the room the pools are cut from at the seal.
    ///
    /// `split` is whether the cut caches each rank's key heads alone (its own decision,
    /// `tensor_cache_split`), so every rank on the card reserves the pool of its own share of the
    /// key heads (ADR-0049 S24-7); every rank on the card holds the exchange too. Both engines'
    /// ranks hold their contraction shards inside their arenas (slices S24-4 and S24-5), so nothing
    /// is cut beside it after the pool.
    fn rank_weights(
        &self,
        cards: &[&crate::submit::NativeContext],
        rank: usize,
        asked: WeightsOnCard,
        split: bool,
    ) -> AmdPluginResult<WeightsOnCard> {
        let ids: Vec<u32> = cards.iter().map(|card| card.gpu_id()).collect();
        if self.emulated.is_none() || !later_ranks_on_a_card(&ids).contains(&rank) {
            return Ok(asked);
        }
        let card = cards
            .get(rank)
            .ok_or_else(|| AmdPluginRefusal::SpanRefused("a rank with no card".to_owned()))?;
        // the whole group's size and this member's first rank (an emulated member's, S24-13b)
        let (ranks, first) = (self.tensor_ranks(), self.first_rank());
        let sharing = ids.iter().filter(|id| **id == ids[rank]).count() as u64;
        // **A bound, not the rank's figure** (2026-11-16): `residency::exchange_bytes` is the most a rank's
        // exchange takes for a pass of 2,048 rows of a hidden width up to 8,192 and a head of up to 262,144
        // rows, at least the hybrid engine's own buffers (`kernels::schedule::exchange_device_bytes`, which
        // group 25 answers and the one byte budget is cut beside); this reserve runs before the cut knows
        // the engine's figures, so it keeps the bound
        let exchange = tenta_tensor_parallel::residency::exchange_bytes(ranks)
            .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))?;
        // every rank on this card's own pool: its share of the key heads where the cut splits
        let mut pools = 0_u64;
        for other in (0..ids.len()).filter(|other| ids[*other] == ids[rank]) {
            pools = pools.saturating_add(self.emulated_pool_bytes(first + other, ranks, split)?);
        }
        let reserve = sharing
            .saturating_mul(exchange)
            .saturating_add(pools)
            .saturating_add(self.emulated_working_bytes(card, ranks)?)
            .saturating_add(crate::kernels::chunk::CHARGE.headroom());
        crate::kernels::chunk::settle_card(card);
        let free = card
            .device_memory()
            .map_err(|error| load_refusal(&error))?
            .available();
        let room = free.saturating_sub(reserve);
        Ok(match asked {
            WeightsOnCard::AtMost(bytes) => WeightsOnCard::AtMost(bytes.min(room)),
            _ => WeightsOnCard::AtMost(room),
        })
    }

    /// **The bytes rank `rank` of `ranks`'s declared pool takes** (an emulated load's pool is
    /// declared: [`super::tensor::admit_emulated_pool`]): its blocks of every cached layer at the
    /// placement words' figure a block, read back to the whole row and cut to the key heads the rank
    /// caches — its share where the cut splits by key heads (`split`, the cut's own decision;
    /// `kernels::schedule::cached_key_heads`, ADR-0049 S24-7), or its key-head group's for its
    /// grid slice's blocks (S24-8) — and the slack.
    fn emulated_pool_bytes(&self, rank: usize, ranks: usize, split: bool) -> AmdPluginResult<u64> {
        use tenta_device::plugin::repr::KvBlockBytesRepr as Kv;
        let extent = self.extent()?;
        let positions = match extent.pool {
            KvPoolSize::Positions(positions) => positions,
            _ => extent.regions.saturating_mul(extent.positions),
        };
        let shape = super::placement::shape_of(&self.snapshot.shape)?;
        let fp8 = super::placement::fp8_cache_selected(&shape, self.precision.cache);
        let encoding = if fp8 {
            Kv::ENCODING_FP8_E4M3
        } else {
            Kv::ENCODING_FP16
        };
        let block = super::placement::kv_block_bytes(&self.snapshot.shape, encoding, encoding)?;
        let group = crate::kernels::group::TensorRank::new(rank, ranks)
            .map_err(|error| load_refusal(&error))?;
        // **A grid card holds its slice's blocks** (ADR-0049 S24-8): every seat's share of the
        // group's pool at the slice's ceiling, as its cut cuts it
        // (`SlicedTable::slice_pool_blocks`, review M1), and the slack block beside them
        let slices = crate::kernels::schedule::cached_slices(&shape, Some(group), split)
            .map_err(|error| load_refusal(&error))?;
        let group_blocks = (positions as u64).div_ceil(block.block_positions.max(1));
        let blocks = if slices > 1 {
            tenta_cache::SlicedTable::slice_pool_blocks(
                usize::try_from(group_blocks).unwrap_or(usize::MAX),
                extent.regions,
                slices,
            ) as u64
        } else {
            group_blocks
        };
        let bytes = blocks
            .saturating_mul(block.key_bytes_per_block + block.value_bytes_per_block)
            .saturating_add(block.key_slack_bytes + block.value_slack_bytes)
            .saturating_mul(block.cache_layers);
        // the key heads the words' block holds (every one: group 18's words answer one card's
        // block, ABI 23), and the ones this rank caches; a block is linear in its key heads
        let words = shape.kv_heads;
        let held = crate::kernels::schedule::cached_key_heads(&shape, Some(group), split)
            .map_err(|error| load_refusal(&error))?;
        Ok(bytes
            .div_ceil(words.max(1) as u64)
            .saturating_mul(held as u64))
    }

    /// **The working set one rank engine of a group of `ranks` opens on `card`**, as the placement
    /// words predict it for this load's seats, window and plan, at the group's own attention share
    /// (ADR-0049 S24-7: the FP8 cache's partials are its busiest card's heads).
    fn emulated_working_bytes(
        &self,
        card: &crate::submit::NativeContext,
        ranks: usize,
    ) -> AmdPluginResult<u64> {
        Ok(super::placement::working_set_in_mode(
            self.pool_mode(),
            &self.snapshot.shape,
            u64::from(self.policy.seats.max(1)),
            self.policy.selected_context,
            &self.precision,
            card.memory_totals().device_total,
            Some((ranks, self.busiest_state_heads(ranks)?)),
        )?
        .budgeted)
    }

    /// **The value heads of the recurrent state the busiest rank of `ranks` holds** (TF-P02-099),
    /// by the residency rule over this load's manifest, as `get_tensor_placement` answers it;
    /// `None` for a model with no recurrence.
    fn busiest_state_heads(&self, ranks: usize) -> AmdPluginResult<Option<usize>> {
        let refused = |error: tenta_tensor_parallel::TensorParallelError| {
            AmdPluginRefusal::SpanRefused(error.to_string())
        };
        let engine = tenta_tensor_parallel::residency::ShardEngine::of_schedule_class(
            self.manifest.schedule_class,
        )
        .map_err(refused)?;
        let facts =
            tenta_tensor_parallel::residency::ShapeFacts::of_abi(&self.snapshot.shape, engine)
                .map_err(refused)?;
        Ok(
            tenta_tensor_parallel::residency::ShardModel::of_manifest(&self.manifest, &facts)
                .map_err(refused)?
                .busiest_state_heads(ranks),
        )
    }

    /// [`super::tensor::admit_emulated_pool`] for an emulated load; nothing for any other.
    fn admit_emulated_pool(&self) -> AmdPluginResult<()> {
        if self.emulated.is_some() {
            super::tensor::admit_emulated_pool(self.pool()?)?;
        }
        Ok(())
    }

    /// The stages a span declared, the last one's end held to `layers` (the load poisons
    /// otherwise); or nothing for a load that declared no span, which runs unstaged on the primary
    /// card exactly as every load before a span did — no stage cut, no seam. An unspanned load
    /// runs whole on the card it was begun on (`PendingLoad::card`, ADR-0061 P1), so no other card
    /// is in question.
    fn stage_ranges(
        &mut self,
        layers: usize,
    ) -> AmdPluginResult<Vec<(crate::submit::NativeContext, std::ops::Range<usize>)>> {
        if self.span.is_empty() {
            // **An emulated group** (S24-E, `tp-emulate`): every rank engine on the load's one
            // card, every layer on each. Any other unspanned load answers no stage.
            return match (self.emulated, &self.emulated_card) {
                (None, _) => Ok(Vec::new()),
                (Some(ranks), Some(card)) => Ok(emulated_stages(card, ranks, layers)),
                (Some(_), None) => Err(AmdPluginRefusal::SpanRefused(
                    "an emulated group without its card".to_owned(),
                )),
            };
        }
        if self.tensor_group() {
            // A tensor-parallel group: every card holds every layer.
            return Ok(self
                .span
                .iter()
                .map(|(card, _)| (card.clone(), 0..layers))
                .collect());
        }
        if self.span.last().map(|(_, end)| *end as usize) != Some(layers) {
            return Err(AmdPluginRefusal::SpanRefused(format!(
                "the last stage ends at layer {} and the model has {layers}",
                self.span.last().map_or(0, |(_, end)| *end)
            )));
        }
        let mut start = 0_usize;
        Ok(self
            .span
            .iter()
            .map(|(card, end)| {
                let range = start..*end as usize;
                start = *end as usize;
                (card.clone(), range)
            })
            .collect())
    }

    /// **Cuts one dense engine a stage** (ABI 21 group 23), each on its card for its layers and its
    /// part of the arena, every stage holding the one pool the host declared: a seat's blocks are
    /// one table every stage maps the same way.
    fn cut_dense_stages(
        &mut self,
        plan: DensePlan,
        shape: ModelShape,
        stages: Vec<(crate::submit::NativeContext, std::ops::Range<usize>)>,
    ) -> AmdPluginResult<()> {
        let starts =
            plan::streaming_unit_starts(&plan::dense_layer_planes(&plan), &plan.arena_sources)
                .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))?;
        let cards: Vec<&crate::submit::NativeContext> =
            stages.iter().map(|(card, _)| card).collect();
        let group = self.tensor_group();
        self.admit_emulated_pool()?;
        // the group's ranks, and the rank this load's first card runs (a member's, ABI 25)
        let ranks = if group {
            self.tensor_ranks()
        } else {
            stages.len()
        };
        let first_rank = self.first_rank();
        let facts = tenta_tensor_parallel::residency::ShapeFacts::of_abi(
            &self.snapshot.shape,
            tenta_tensor_parallel::residency::ShardEngine::Dense,
        )
        .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))?;
        // **a group that would hold its attention or cache whole on a rank is refused by name** (the owner's rule, the
        // placement's own `whole_cache_refusal` over the cache this process names)
        if group
            && let Some(why) = tenta_tensor_parallel::residency::whole_cache_refusal(
                &facts,
                ranks,
                tenta_tensor_parallel::residency::AttentionInputs::of_cache(
                    self.precision.cache.keeps_attention_whole(),
                    false,
                ),
            )
        {
            return Err(AmdPluginRefusal::SpanRefused(why));
        }
        // **Whether the group splits the attention by key heads** (ADR-0049 slice S24-7b), the
        // engine's own rule over this process's cache: the window, the ledger's check and every
        // rank's pool reserve read it, and each engine holds its cache to the residency rule
        let split = group
            && crate::kernels::chunk::dense_cache_split(
                &facts,
                ranks,
                self.precision.cache.keeps_attention_whole(),
            );
        // a rank of the dense engine holds its shards (ADR-0049 slice S24-5), the manifest's
        self.admit_emulated_host_arenas(&cards, |rank| {
            tenta_tensor_parallel::residency::ShardModel::of_manifest(&self.manifest, &facts)
                .and_then(|model| model.rank_weight_bytes(first_rank + rank, ranks, split))
                .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))
        })?;
        let extent = super::tensor::reserve_for_shards(
            self.extent()?,
            &cards,
            ranks,
            plan.arena_bytes,
            group,
            group,
        )
        .map_err(|error| load_refusal(&error))?;
        // **The cards of a span or a group under the one byte budget cut one table** (they share one
        // block table, `one_pool` at the seal): every card's pool is the range the host's one `P`
        // backs over the most layers any card caches (a stage's; every layer on a group's rank), in
        // the widest row any card holds, never its own card's fit
        let counts: Vec<usize> = if group {
            vec![plan.layer_count]
        } else {
            stages.iter().map(|(_, range)| range.len()).collect()
        };
        let row = crate::kernels::chunk::dense_widest_row(&facts, ranks, split)
            .map_err(|error| load_refusal(&error))?;
        // (the plan's move pool promised to the card's bound before the ranks' stores count what
        // may still register, as the mixed group's load)
        self.promise_move_pool();
        // **Every card holds the plan's cache** (ADR-0050 amendment of 2026-11-27): a stage of a
        // span attends every key head, a rank of a group its share through the share's programs.
        let cache = self.precision.cache;
        let (extent, mut budget) = self.dense_budget_extent(extent, &counts, row, cache)?;
        // **A rank's host store within its share of KFD's system bound** (the mixed group's rule,
        // `group_store_share`): every rank of a group in this process reserves its store whole at
        // load under the one bound of the process. A span's stages keep no store
        // (`NativePrefillEngine`'s cut), so nothing is asked of the bound for them
        if group
            && ranks > 1
            && let Some(budget) = budget.as_mut()
            && let Some(room) = crate::memory::system_bound::registrable()
        {
            budget.host_store = budget
                .host_store
                .min(crate::kernels::schedule::group_store_share(
                    room,
                    ranks,
                    crate::memory::system_bound::promised(),
                    budget.move_pool,
                ));
        }
        let asked = self.weights_on_card()?;
        let kv_in_host = self.policy.kv_in_host;
        let cut = |rank: usize,
                   card: &crate::submit::NativeContext,
                   range: &std::ops::Range<usize>,
                   extent: CacheExtent|
         -> AmdPluginResult<(
            Box<NativePrefillEngine>,
            crate::kernels::tiers::StageWindow,
        )> {
            let window = stage_tail(
                crate::kernels::tiers::StageWindow::of(&starts, range.clone(), plan.arena_bytes)
                    .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))?,
                range,
                plan.layer_count,
                &plan.arena_sources,
                (plan.head.offset, plan.embedding_offset),
                false,
            );
            let tensor = super::tensor::stage_rank(first_rank + rank, ranks, group)?;
            // **A rank of a tensor group holds its shards alone** (ADR-0049 slice S24-5): its
            // window narrowed by the residency rule over the planes this engine reads, and held to
            // the one the host's ledger read off the manifest before any byte is placed.
            let window = match tensor {
                Some(group) => {
                    let held = crate::kernels::chunk::tensor_shard_window(
                        &window,
                        &plan.layers,
                        facts,
                        group,
                        split,
                    )
                    .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))?;
                    admit_shards(&self.manifest, facts, &window, &held, group, split.into())?;
                    crate::kernels::chunk::admit_packed_shards(
                        &held,
                        &plan.layers,
                        facts,
                        group,
                        split,
                    )
                    .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))?;
                    held
                }
                None => window,
            };
            let weights_on_card = self.rank_weights(&cards, rank, asked, split)?;
            let engine = NativePrefillEngine::with_pooled_cache_staged(
                plan.arena_bytes,
                plan.layer_count,
                extent,
                weights_on_card,
                kv_in_host,
                plan.rms_epsilon,
                plan.feed_forward,
                plan.shape,
                None,
                Some(crate::kernels::stage::StageCut {
                    context: card.clone(),
                    layers: range.clone(),
                    total_layers: plan.layer_count,
                    window: window.clone(),
                    tensor,
                }),
                None,
                budget.clone(),
                cache,
            )
            .map_err(|error| load_refusal(&error))?;
            Ok((Box::new(engine), window))
        };
        let mut engines = Vec::with_capacity(stages.len());
        for (rank, (card, range)) in stages.iter().enumerate() {
            engines.push(cut(rank, card, range, extent)?);
        }
        // **the ranks of a group serve one store** (the mixed group's rule): each cut to the least
        // any rank reserved while it holds nothing, and a load that still left them unequal is
        // refused here by name
        if group {
            if let Some(least) = engines
                .iter()
                .map(|(engine, _)| engine.host_store_chunks())
                .min()
            {
                for (engine, _) in &mut engines {
                    engine
                        .cut_host_store_to(least)
                        .map_err(|error| load_refusal(&error))?;
                }
            }
            one_store(
                engines
                    .iter()
                    .map(|(engine, _)| engine.host_tier().map_or(0, |(_, slots, ..)| slots)),
            )?;
        }
        one_pool(engines.iter().map(|(engine, _)| engine.kv_pool().blocks()))?;
        self.weights = WeightsDestination::DenseStages {
            plan: Box::new(plan),
            engines,
            shape,
        };
        Ok(())
    }

    /// Places one chunk of one component.
    ///
    /// A metadata or constants chunk's flat `tentaforge-model-chunk`/1 digest is verified over the
    /// slice **before** it is placed, the rule `compile_region` applies to an artifact; the
    /// constants tensors are then checked against the manifest's leaves when the plan is cut. A
    /// weights chunk is checked leaf by leaf against the manifest (ADR-0035, see
    /// [`Self::write_weights`]) before this call answers, and every refusal poisons the session.
    pub fn write_chunk(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        chunk_hash: ContentHashRepr,
    ) -> AmdPluginResult<()> {
        if self.poisoned {
            return Err(AmdPluginRefusal::ModelLoadPoisoned);
        }
        if bytes.is_empty() {
            self.poison();
            return Err(AmdPluginRefusal::MalformedStepPayload("empty model chunk"));
        }
        if component == COMPONENT_WEIGHTS {
            let outcome = self.write_weights(offset, bytes, chunk_hash);
            if outcome.is_err() {
                self.poison();
            }
            return outcome;
        }
        let digest: [u8; 32] = Sha256::digest(bytes).into();
        let name_len = usize::try_from(chunk_hash.schema_name_len).unwrap_or(usize::MAX);
        let name = chunk_hash
            .schema_name
            .get(..name_len.min(ContentHashRepr::SCHEMA_NAME_CAPACITY))
            .unwrap_or_default();
        if digest != chunk_hash.digest
            || name != CHUNK_HASH_DOMAIN.as_bytes()
            || chunk_hash.schema_version != 1
        {
            self.poison();
            return Err(AmdPluginRefusal::ArtifactHashMismatch);
        }
        let outcome = match component {
            COMPONENT_METADATA => self.metadata.place(offset, bytes),
            COMPONENT_CONSTANTS => self.constants.place(offset, bytes),
            other => Err(AmdPluginRefusal::UnknownRequestKind {
                subject: "model chunk component",
                raw: other,
            }),
        };
        if outcome.is_err() {
            self.poison();
        }
        outcome
    }

    /// **Poisons the session and releases its destination, now** (ADR-0012, S2d).
    ///
    /// A refused write may already have placed bytes (ADR-0035 places while it hashes). Dropping
    /// the destination here, rather than when the host gets round to aborting, gives the arena back
    /// to the card's retention owner at the refusal: an arena the cut sized for the whole model is
    /// not held by a session nothing can use, and the bytes the refused write placed go with it.
    fn poison(&mut self) {
        self.poisoned = true;
        self.weights = WeightsDestination::Released;
    }

    /// **Abandons the load, releasing everything it holds** through the card's retention owner
    /// (ADR-0032): the cut engine or arena, the staged metadata and constants. Answers how many
    /// arena bytes the released destination had been cut for, zero when nothing was cut.
    ///
    /// Dropping a session releases the same things; this is the call `abort_model_load` makes so
    /// that the release is one named step and not a side effect of a map removal.
    pub fn abort(mut self) -> u64 {
        let released = match &self.weights {
            WeightsDestination::Dense { plan, .. } => plan.arena_bytes,
            WeightsDestination::Gemma4 { arena_bytes, .. }
            | WeightsDestination::Vox { arena_bytes, .. } => *arena_bytes,
            WeightsDestination::Mixed { plan, .. } => plan.arena_bytes,
            WeightsDestination::DenseStages { engines, .. }
            | WeightsDestination::Gemma4Ranks { engines, .. } => {
                engines.iter().map(|(_, window)| window.bytes()).sum()
            }
            WeightsDestination::MixedStages { cuts, .. } => {
                cuts.iter().map(|(_, window)| window.bytes()).sum()
            }
            WeightsDestination::Drafter { shape, .. } => {
                shape.image_bytes().map_or(0, |bytes| bytes as u64)
            }
            WeightsDestination::Whisper { cut, .. } => cut.arena_bytes(),
            WeightsDestination::Vision { cut, .. } => cut.arena_bytes(),
            WeightsDestination::PostNorm { cut, .. } => cut.arena_bytes(),
            WeightsDestination::Nano(load) => load.weights(),
            WeightsDestination::Unplanned | WeightsDestination::Released => 0,
        };
        self.weights = WeightsDestination::Released;
        drop(self);
        released
    }

    /// One weights write (ADR-0035): the plan cut, the write's place on the tensor's leaf grid
    /// checked, then its leaves hashed on a scoped pool **while** the calling thread places the
    /// bytes, and every leaf compared with the manifest before the call answers.
    ///
    /// **Why placing before the comparison is safe.** Nothing reads the arena before `seal`, and
    /// `seal` refuses while any leaf is unverified. A write whose leaves differ answers its refusal
    /// from this call and the caller poisons the session, which releases the arena at once (see
    /// [`Self::poison`]): the bytes it placed are never reachable. Overlapping the two takes the
    /// receiver's hash off the load's critical path. The place on the leaf grid is checked
    /// **before** a byte is placed, so a write that names no leaf places nothing.
    ///
    /// For both engines the bytes go straight into the cut arena — the card's piece or the host
    /// piece the fit chose — through the arena's CPU mapping; no staging copy of the model exists.
    fn write_weights(
        &mut self,
        offset: u64,
        bytes: &[u8],
        chunk_hash: ContentHashRepr,
    ) -> AmdPluginResult<()> {
        self.plan_now()?;
        let (index, first) = self.locate_weights(offset, bytes.len() as u64)?;
        // The pair's own receiver compares the leaves with the manifest before it places a byte.
        if let WeightsDestination::Nano(load) = &mut self.weights {
            let hash = chunk_hash
                .to_hash()
                .map_err(|_| AmdPluginRefusal::ArtifactHashMismatch)?;
            load.put(COMPONENT_WEIGHTS, offset, bytes, &hash)?;
            let leaves = bytes.len().div_ceil(TREE_CHUNK_BYTES as usize);
            self.mark_verified(index, first, leaves);
            return Ok(());
        }
        let threads = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .min(MAX_VERIFY_THREADS);
        // (a Muse Glimmer product plane's superblock heads read beside the hash, `GridWatch`)
        let watched = self.manifest.tensors.get(index).and_then(|tensor| {
            crate::kernels::gemma4::muse::GridWatch::watches(
                &self.manifest.profile.name,
                (&tensor.name, tensor.encoding, tensor.span),
            )
            .then(|| (tensor.name.clone(), offset - tensor.offset))
        });
        let mut grid = std::mem::take(&mut self.grid);
        let (leaves, placed) = std::thread::scope(|scope| {
            let hashing = scope.spawn(|| chunk_leaves_parallel(bytes, threads));
            let watching = watched.as_ref().map(|(name, relative)| {
                let grid = &mut grid;
                scope.spawn(move || grid.watch((index, name), *relative, bytes, threads))
            });
            let placed = self.place_weights(offset, bytes);
            if let Some(watching) = watching {
                let _ = watching.join();
            }
            (hashing.join(), placed)
        });
        self.grid = grid;
        let leaves = leaves.map_err(|_| {
            AmdPluginRefusal::ModelManifest("a weights hash worker panicked".to_owned())
        })?;
        placed?;
        self.verify_weights(index, first, bytes.len() as u64, &leaves, chunk_hash)?;
        self.mark_verified(index, first, leaves.len());
        Ok(())
    }

    /// Records `leaves` of tensor `index` from leaf `first` as written and compared with the manifest.
    fn mark_verified(&mut self, index: usize, first: usize, leaves: usize) {
        if let Some(flags) = self
            .leaves
            .verified
            .get_mut(index)
            .and_then(|flags| flags.get_mut(first..first + leaves))
        {
            flags.fill(true);
        }
    }

    /// The weights tensor a write of `length` bytes at `offset` belongs to, and its first leaf.
    ///
    /// The write must start on a leaf of one tensor and end on a leaf boundary or at the tensor's
    /// end; anything else is refused naming the leaf it starts in, before a byte is placed.
    fn locate_weights(&self, offset: u64, length: u64) -> AmdPluginResult<(usize, usize)> {
        let index = self
            .leaves
            .tensor_at(&self.manifest, offset)
            .ok_or_else(|| {
                AmdPluginRefusal::ModelManifest(format!(
                    "a weights write at {offset} lies in no tensor of the manifest"
                ))
            })?;
        let tensor =
            self.manifest.tensors.get(index).ok_or_else(|| {
                AmdPluginRefusal::ModelManifest("a weights tensor index".to_owned())
            })?;
        let relative = offset - tensor.offset;
        let first = usize::try_from(relative / TREE_CHUNK_BYTES).unwrap_or(usize::MAX);
        let off_grid = AmdPluginRefusal::ModelChunkMismatch {
            tensor: tensor.name.clone(),
            leaf: first as u64,
        };
        let Some(end) = relative.checked_add(length) else {
            return Err(off_grid);
        };
        if !relative.is_multiple_of(TREE_CHUNK_BYTES)
            || end > tensor.length
            || (end % TREE_CHUNK_BYTES != 0 && end != tensor.length)
        {
            return Err(off_grid);
        }
        Ok((index, first))
    }

    /// Compares one weights write's leaves with its `tentaforge-model-chunk`/2 node and with the
    /// manifest's leaves for its range; the first leaf that differs is named.
    fn verify_weights(
        &self,
        index: usize,
        first: usize,
        length: u64,
        leaves: &[tenta_execution_artifact::ChunkDigest],
        chunk_hash: ContentHashRepr,
    ) -> AmdPluginResult<()> {
        let node = write_tree_hash(length, leaves).map_err(|error| manifest_refusal(&error))?;
        if ContentHashRepr::of(&node).map_err(|_| AmdPluginRefusal::ArtifactHashMismatch)?
            != chunk_hash
        {
            return Err(AmdPluginRefusal::ArtifactHashMismatch);
        }
        let tensor =
            self.manifest.tensors.get(index).ok_or_else(|| {
                AmdPluginRefusal::ModelManifest("a weights tensor index".to_owned())
            })?;
        for (at, leaf) in leaves.iter().enumerate() {
            if tensor.chunks.get(first + at) != Some(leaf) {
                return Err(AmdPluginRefusal::ModelChunkMismatch {
                    tensor: tensor.name.clone(),
                    leaf: (first + at) as u64,
                });
            }
        }
        Ok(())
    }

    fn place_weights(&mut self, offset: u64, bytes: &[u8]) -> AmdPluginResult<()> {
        match &mut self.weights {
            WeightsDestination::Unplanned => Err(AmdPluginRefusal::ModelManifest(
                "the weights destination was not cut".to_owned(),
            )),
            WeightsDestination::Released => Err(AmdPluginRefusal::ModelLoadPoisoned),
            WeightsDestination::Nano(_) => Err(AmdPluginRefusal::ModelManifest(
                "the pair takes its weights with their hash".to_owned(),
            )),
            WeightsDestination::Dense { engine, .. }
            | WeightsDestination::Gemma4 { engine, .. }
            | WeightsDestination::Vox { engine, .. } => engine
                .load_weights(offset, bytes)
                .map_err(|error| load_refusal(&error)),
            WeightsDestination::Mixed { arena, .. } => arena
                .place(offset, bytes)
                .map_err(|error| load_refusal(&error)),
            WeightsDestination::Whisper { cut, .. } => cut
                .place(offset, bytes)
                .map_err(|error| load_refusal(&error)),
            WeightsDestination::Vision { cut, .. } => cut
                .place(offset, bytes)
                .map_err(|error| load_refusal(&error)),
            WeightsDestination::PostNorm { cut, .. } => cut
                .place(offset, bytes)
                .map_err(|error| load_refusal(&error)),
            WeightsDestination::DenseStages { engines, .. }
            | WeightsDestination::Gemma4Ranks { engines, .. } => {
                let mut outcome = Ok(());
                for (engine, window) in engines.iter_mut() {
                    if window.touches(offset, bytes.len() as u64) {
                        outcome = outcome.and_then(|()| {
                            engine
                                .load_weights(offset, bytes)
                                .map_err(|error| load_refusal(&error))
                        });
                    }
                }
                outcome
            }
            WeightsDestination::MixedStages {
                cuts,
                landing: Some(landing),
                ..
            } => {
                // **a routed stream's ranks**: each tensor re-laid once its last byte is in, its arena rows placed in
                // every rank that holds them and its vector values in every rank
                let landed = landing
                    .land(offset, bytes)
                    .map_err(|error| load_refusal(&error))?;
                let mut outcome = Ok(());
                for landed in landed {
                    for (cut, window) in cuts.iter_mut() {
                        outcome = outcome.and_then(|()| match &landed {
                            tenta_schedule::stream::StreamLanded::Arena { offset, bytes } => {
                                if window.touches(*offset, bytes.len() as u64) {
                                    cut.write_weights(*offset, bytes)
                                        .map_err(|error| load_refusal(&error))
                                } else {
                                    Ok(())
                                }
                            }
                            tenta_schedule::stream::StreamLanded::Vector { offset, values } => cut
                                .write_vectors(*offset, values)
                                .map_err(|error| load_refusal(&error)),
                            tenta_schedule::stream::StreamLanded::Kept { .. } => {
                                Err(load_refusal(&io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "a router kept as stored: the route programs read an f32 router \
                                     (StreamRouter::Widened)",
                                )))
                            }
                        });
                    }
                }
                outcome
            }
            WeightsDestination::MixedStages { cuts, .. } => {
                let mut outcome = Ok(());
                for (cut, window) in cuts.iter_mut() {
                    if window.touches(offset, bytes.len() as u64) {
                        outcome = outcome.and_then(|()| {
                            cut.write_weights(offset, bytes)
                                .map_err(|error| load_refusal(&error))
                        });
                    }
                }
                outcome
            }
            // **A write lands on the card, in the host tables, or split at the boundary**
            // (TF-P02-095): the selector's codebooks never reach the card.
            WeightsDestination::Drafter {
                image,
                tables,
                card,
                ..
            } => usize::try_from(offset)
                .map_err(|_| AmdPluginRefusal::ModelManifest("an offset past the host".to_owned()))
                .and_then(|at| {
                    let card = *card;
                    let split = card.saturating_sub(at).min(bytes.len());
                    let (head, tail) = bytes.split_at(split);
                    if !head.is_empty() {
                        image
                            .write(at, head)
                            .map_err(|error| load_refusal(&error))?;
                    }
                    if !tail.is_empty() {
                        let from = at + split - card;
                        tables
                            .get_mut(from..from + tail.len())
                            .ok_or_else(|| {
                                AmdPluginRefusal::ModelManifest(
                                    "a drafter write reaches past its image".to_owned(),
                                )
                            })?
                            .copy_from_slice(tail);
                    }
                    Ok(())
                }),
        }
        .inspect(|()| {
            let _ = self.arena.add(offset, bytes.len() as u64);
        })
    }

    /// Finishes the load: every declared extent covered, the rotary table built, the model resident.
    pub fn seal(self) -> AmdPluginResult<LoadedModel> {
        // **the words no pick answers** (ABI 85): every engine of the model holds their list on its card, and the one
        // that computes the head masks them out of its rows
        let suppressed = self.snapshot.shape.suppressed;
        let mut model = self.seal_engines()?;
        for engine in std::iter::once(&mut model.engine).chain(model.stages.iter_mut()) {
            match engine {
                ResidentEngine::Dense(engine) => engine.set_suppressed(suppressed.ids()),
                ResidentEngine::Mixed(engine) => engine.set_suppressed(suppressed.ids()),
                // (the Nano pair's shape is admitted without such words)
                _ => Ok(()),
            }
            .map_err(|error| load_refusal(&error))?;
        }
        seal_layouts(
            &mut model.engine,
            &mut model.stages,
            |engine| {
                if let ResidentEngine::Dense(engine) = engine
                    && let Some(program) = engine.gemma4_program_mut()
                {
                    program.check_muse_layout()?;
                }
                Ok(())
            },
            |engine| {
                if let ResidentEngine::Dense(engine) = engine
                    && let Some(program) = engine.gemma4_program_mut()
                {
                    program.finish_muse_layout()?;
                }
                Ok(())
            },
        )
        .map_err(|error: std::io::Error| load_refusal(&error))?;
        Ok(model)
    }

    fn seal_engines(mut self) -> AmdPluginResult<LoadedModel> {
        // the move pool's promise goes with the model (whichever arm builds it)
        let mut move_pool_promise = self.move_pool_promise.take();
        if self.poisoned {
            return Err(AmdPluginRefusal::ModelLoadPoisoned);
        }
        // ADR-0035: the whole weights span, compared. Every leaf was checked against the manifest
        // when its write arrived; the manifest's tensor and span nodes were checked against those
        // leaves when it was decoded. What is left is that no leaf is missing.
        if let Some((tensor, leaf)) = self.leaves.first_unverified(&self.manifest) {
            return Err(AmdPluginRefusal::ModelManifest(format!(
                "weights leaf {leaf} of tensor {tensor} was never written"
            )));
        }
        let group = self.tensor_group();
        // **Whether the model takes image rows** (ADR-0065 §4): its architecture's placeholder, read
        // off the metadata every leaf of which was verified above.
        let image_token = self.decode_metadata().ok().and_then(|metadata| {
            super::image_rows::image_embedding_token(&metadata.architecture_name)
        });
        // **Gemma 4's weights records** (the weights span, `destination_span` 0): every one must have been written, as a
        // dense plan's `arena_sources` must (the review of `eb021eace`, L4); a rank's window is a part of them
        let gemma4_sources = match &self.weights {
            WeightsDestination::Gemma4 { .. }
            | WeightsDestination::Gemma4Ranks { .. }
            | WeightsDestination::Vox { .. } => self
                .decode_metadata()?
                .sources
                .iter()
                .enumerate()
                .filter(|(_, source)| source.destination_span == 0)
                .map(|(index, source)| {
                    Ok(tenta_schedule::manifest::ArenaSource {
                        index: u32::try_from(index).map_err(|_| {
                            AmdPluginRefusal::ModelManifest("a record past u32".to_owned())
                        })?,
                        offset: source.destination_offset,
                        length: source.destination_length,
                    })
                })
                .collect::<AmdPluginResult<Vec<_>>>()?,
            _ => Vec::new(),
        };
        let Self {
            device,
            physical,
            snapshot,
            policy,
            weights,
            arena,
            precision,
            plan: requested,
            member,
            constants,
            ..
        } = self;
        // The plan the effective plan echoes (ABI 22): what the host asked, or nothing.
        let precision_plan = requested.unwrap_or_default();
        let seats = usize::try_from(policy.seats).unwrap_or(1).max(1);
        let window = policy.selected_context;
        let covered = |sources: &[ArenaSource]| -> AmdPluginResult<()> {
            for source in sources {
                let end = source.offset.checked_add(source.length).ok_or_else(|| {
                    AmdPluginRefusal::ModelManifest("a record ends past the arena".to_owned())
                })?;
                if !arena.covers(source.offset, end) {
                    return Err(AmdPluginRefusal::ModelManifest(format!(
                        "source {} was never written over [{}, {end})",
                        source.index, source.offset
                    )));
                }
            }
            Ok(())
        };
        match weights {
            WeightsDestination::Unplanned => Err(AmdPluginRefusal::ModelManifest(
                "a seal arrived before any weights were written".to_owned(),
            )),
            WeightsDestination::Drafter { .. } => Err(AmdPluginRefusal::ModelManifest(
                "a drafter is sealed as a drafter".to_owned(),
            )),
            WeightsDestination::Released => Err(AmdPluginRefusal::ModelLoadPoisoned),
            // **the dense engine, whichever program it runs**: the Bielik plan made resident over its layout, or
            // Gemma 4's program over the constants span; one sealed model either way
            dense @ (WeightsDestination::Dense { .. }
            | WeightsDestination::Gemma4 { .. }
            | WeightsDestination::Vox { .. }) => {
                let (engine, vocabulary, shape) = match dense {
                    WeightsDestination::Dense {
                        plan,
                        mut engine,
                        shape,
                    } => {
                        covered(&plan.arena_sources)?;
                        engine
                            .build_rotary_table(plan.rope_frequency_base)
                            .map_err(|error| load_refusal(&error))?;
                        engine
                            .make_resident(crate::kernels::chunk::ResidentLayout {
                                layers: plan.layers.clone(),
                                head: plan.head,
                                output_norm: plan.output_norm.clone(),
                                embedding_offset: plan.embedding_offset,
                                embedding_row_bytes: plan.embedding_row_bytes,
                                vocabulary: plan.vocabulary,
                            })
                            .map_err(|error| load_refusal(&error))?;
                        (engine, plan.vocabulary, shape)
                    }
                    WeightsDestination::Gemma4 {
                        mut engine, shape, ..
                    } => {
                        covered(&gemma4_sources)?;
                        engine
                            .make_gemma4_resident(&constants.bytes, self.grid.off_grid())
                            .map_err(|error| load_refusal(&error))?;
                        let vocabulary = engine.vocabulary();
                        (engine, vocabulary, shape)
                    }
                    WeightsDestination::Vox {
                        mut engine, shape, ..
                    } => {
                        covered(&gemma4_sources)?;
                        engine
                            .make_vox_resident()
                            .map_err(|error| load_refusal(&error))?;
                        let vocabulary = engine.vocabulary();
                        (engine, vocabulary, shape)
                    }
                    _ => {
                        return Err(AmdPluginRefusal::ModelManifest(
                            "a dense seal of another destination".to_owned(),
                        ));
                    }
                };
                Ok(LoadedModel {
                    device,
                    physical,
                    snapshot: snapshot.snapshot_hash,
                    vocabulary,
                    seats,
                    minimum_prefill_chunk: declared_prefill_chunk(false),
                    window,
                    engine: ResidentEngine::Dense(engine),
                    stages: Vec::new(),
                    fenced: None,
                    in_flight: tenta_pool_runtime::FlightSlot::default(),
                    chained: tenta_pool_runtime::ChainedRounds::new(
                        super::async_step::AMD_TICKET_LIMITS.chained,
                    ),
                    shape,
                    occupancy: vec![OCCUPANCY_UNKNOWN; seats],
                    pending: vec![None; seats],
                    seat_ids: vec![false; seats],
                    seat_cost_named: None,
                    seat_credit_named: None,
                    card_queues_named: None,
                    seat_image: super::seat_images::SeatImageState::default(),
                    pages_started: false,
                    written: vec![Some(0); seats],
                    road: None,
                    tensor: false,
                    tensor_rows: Vec::new(),
                    tensor_links: Vec::new(),
                    tensor_composition: None,
                    member,
                    member_link: None,
                    member_pool_least: None,
                    tensor_meeting: None,
                    drafter_feed_forwards: None,
                    precision,
                    plan: precision_plan.clone(),
                    move_pool_promise: move_pool_promise.take(),
                    shares: std::collections::BTreeMap::new(),
                    snapshot_budget: 0,
                    transfer: TransferState::default(),
                    transfers: Default::default(),
                    image_token,
                    images: None,
                })
            }
            // **the dense engine's stages or ranks, whichever program they run**: the Bielik plan made resident on
            // each, or Gemma 4's program on each rank over the constants span
            staged @ (WeightsDestination::DenseStages { .. }
            | WeightsDestination::Gemma4Ranks { .. }) => {
                let (built, vocabulary, shape) = match staged {
                    WeightsDestination::DenseStages {
                        plan,
                        engines,
                        shape,
                    } => {
                        covered(&plan.arena_sources)?;
                        let mut built = Vec::with_capacity(engines.len());
                        for (mut engine, _) in engines {
                            engine
                                .build_rotary_table(plan.rope_frequency_base)
                                .map_err(|error| load_refusal(&error))?;
                            engine
                                .make_resident(crate::kernels::chunk::ResidentLayout {
                                    layers: plan.layers.clone(),
                                    head: plan.head,
                                    output_norm: plan.output_norm.clone(),
                                    embedding_offset: plan.embedding_offset,
                                    embedding_row_bytes: plan.embedding_row_bytes,
                                    vocabulary: plan.vocabulary,
                                })
                                .map_err(|error| load_refusal(&error))?;
                            built.push(ResidentEngine::Dense(engine));
                        }
                        (built, plan.vocabulary, shape)
                    }
                    WeightsDestination::Gemma4Ranks { engines, shape } => {
                        covered(&gemma4_sources)?;
                        let mut built = Vec::with_capacity(engines.len());
                        let mut vocabulary = 0;
                        for (mut engine, _) in engines {
                            engine
                                .make_gemma4_resident(&constants.bytes, self.grid.off_grid())
                                .map_err(|error| load_refusal(&error))?;
                            vocabulary = engine.vocabulary();
                            built.push(ResidentEngine::Dense(engine));
                        }
                        (built, vocabulary, shape)
                    }
                    _ => {
                        return Err(AmdPluginRefusal::ModelManifest(
                            "a staged seal of another destination".to_owned(),
                        ));
                    }
                };
                one_cache(built.iter().map(ResidentEngine::cache_streams))?;
                let mut built = built.into_iter();
                let engine = built.next().ok_or_else(|| {
                    AmdPluginRefusal::SpanRefused("a spanned load of no stages".to_owned())
                })?;
                let model = LoadedModel {
                    device,
                    physical,
                    snapshot: snapshot.snapshot_hash,
                    vocabulary,
                    seats,
                    minimum_prefill_chunk: declared_prefill_chunk(false),
                    window,
                    engine,
                    stages: built.collect(),
                    fenced: None,
                    in_flight: tenta_pool_runtime::FlightSlot::default(),
                    chained: tenta_pool_runtime::ChainedRounds::new(
                        super::async_step::AMD_TICKET_LIMITS.chained,
                    ),
                    shape,
                    occupancy: vec![OCCUPANCY_UNKNOWN; seats],
                    pending: vec![None; seats],
                    seat_ids: vec![false; seats],
                    seat_cost_named: None,
                    seat_credit_named: None,
                    card_queues_named: None,
                    seat_image: super::seat_images::SeatImageState::default(),
                    pages_started: false,
                    written: vec![Some(0); seats],
                    road: None,
                    tensor: false,
                    tensor_rows: Vec::new(),
                    tensor_links: Vec::new(),
                    tensor_composition: None,
                    member,
                    member_link: None,
                    member_pool_least: None,
                    tensor_meeting: None,
                    drafter_feed_forwards: None,
                    precision,
                    plan: precision_plan.clone(),
                    move_pool_promise: move_pool_promise.take(),
                    shares: std::collections::BTreeMap::new(),
                    snapshot_budget: 0,
                    transfer: TransferState::default(),
                    transfers: Default::default(),
                    image_token,
                    images: None,
                };
                if group {
                    model.with_tensor_road()
                } else {
                    Ok(model.with_peer_road())
                }
            }
            WeightsDestination::MixedStages {
                plan,
                cuts,
                landing,
            } => {
                covered(&plan.arena_sources)?;
                if landing.as_ref().is_some_and(|landing| !landing.whole()) {
                    return Err(load_refusal(&io::Error::new(
                        io::ErrorKind::InvalidData,
                        "a routed-stream load sealed before every tensor landed",
                    )));
                }
                // **every rank of an in-process group reserves one store size** (a store is
                // reserved whole at load under KFD's one system bound for the process): each rank's
                // share of what the bound still registers past what is kept back, then every rank
                // cut to the least any rank registered, so the ranks cut one pool
                let ranks = cuts.len();
                let mut cuts = cuts;
                if ranks > 1
                    && let Some(room) = crate::memory::system_bound::registrable()
                {
                    let share = crate::kernels::schedule::group_store_share(
                        room,
                        ranks,
                        crate::memory::system_bound::promised(),
                        cuts.first().map_or(
                            crate::kernels::schedule::RegionsKept::Fallback,
                            |(cut, _)| cut.move_pool_bytes(),
                        ),
                    );
                    for (cut, _) in &mut cuts {
                        let asked = cut.host_store_bytes();
                        cut.host_store(asked.min(share));
                    }
                }
                let mut built = Vec::with_capacity(cuts.len());
                for (cut, _) in cuts {
                    built.push(ScheduleEngine::finish(*cut).map_err(|error| load_refusal(&error))?);
                }
                if let Some(least) = built.iter().map(ScheduleEngine::host_store_chunks).min() {
                    for engine in &mut built {
                        engine
                            .cut_host_store_to(least)
                            .map_err(|error| load_refusal(&error))?;
                    }
                }
                one_pool(built.iter().map(|engine| engine.kv_pool().blocks()))?;
                // the cards serve one store: the group's report (`card_figures`) refuses unequal stores
                // too, but at the first capacity word, where the host would read no figures and quietly
                // stop its room road, so a load that cut them unequal is refused here by name
                one_store(
                    built
                        .iter()
                        .map(|engine| engine.host_tier().map_or(0, |(_, slots, ..)| slots)),
                )?;
                // **a tensor group's ranks back one map** (ADR-0069 slice 2b-6): every rank's extents
                // agree but in what is backed, or the load is refused by name
                if group {
                    one_map(&built)?;
                }
                let built: Vec<ResidentEngine> = built
                    .into_iter()
                    .map(|engine| ResidentEngine::Mixed(Box::new(engine)))
                    .collect();
                one_cache(built.iter().map(ResidentEngine::cache_streams))?;
                let mut built = built.into_iter();
                let engine = built.next().ok_or_else(|| {
                    AmdPluginRefusal::SpanRefused("a spanned load of no stages".to_owned())
                })?;
                let model = LoadedModel {
                    device,
                    physical,
                    snapshot: snapshot.snapshot_hash,
                    vocabulary: plan.vocabulary,
                    seats,
                    minimum_prefill_chunk: declared_prefill_chunk(true),
                    window,
                    engine,
                    stages: built.collect(),
                    fenced: None,
                    in_flight: tenta_pool_runtime::FlightSlot::default(),
                    chained: tenta_pool_runtime::ChainedRounds::new(
                        super::async_step::AMD_TICKET_LIMITS.chained,
                    ),
                    shape: plan.shape,
                    occupancy: vec![OCCUPANCY_UNKNOWN; seats],
                    pending: vec![None; seats],
                    seat_ids: vec![false; seats],
                    seat_cost_named: None,
                    seat_credit_named: None,
                    card_queues_named: None,
                    seat_image: super::seat_images::SeatImageState::default(),
                    pages_started: false,
                    written: vec![Some(0); seats],
                    road: None,
                    tensor: false,
                    tensor_rows: Vec::new(),
                    tensor_links: Vec::new(),
                    tensor_composition: None,
                    member,
                    member_link: None,
                    member_pool_least: None,
                    tensor_meeting: None,
                    drafter_feed_forwards: None,
                    precision,
                    plan: precision_plan.clone(),
                    move_pool_promise: move_pool_promise.take(),
                    shares: std::collections::BTreeMap::new(),
                    snapshot_budget: 0,
                    transfer: TransferState::default(),
                    transfers: Default::default(),
                    image_token,
                    images: None,
                };
                if group {
                    model.with_tensor_road()
                } else {
                    Ok(model.with_peer_road())
                }
            }
            WeightsDestination::Whisper {
                cut,
                vocabulary,
                shape,
            } => {
                // Every leaf of every plane was verified above; the constants were checked whole at
                // the cut. The engine reorders the convolutions and allocates every seat's buffers.
                let engine = cut
                    .finish(&constants.bytes)
                    .map_err(|error| load_refusal(&error))?;
                Ok(LoadedModel {
                    device,
                    physical,
                    snapshot: snapshot.snapshot_hash,
                    vocabulary,
                    seats,
                    minimum_prefill_chunk: 1,
                    window,
                    engine: ResidentEngine::Whisper(Box::new(engine)),
                    stages: Vec::new(),
                    fenced: None,
                    in_flight: tenta_pool_runtime::FlightSlot::default(),
                    chained: tenta_pool_runtime::ChainedRounds::new(
                        super::async_step::AMD_TICKET_LIMITS.chained,
                    ),
                    shape,
                    occupancy: vec![OCCUPANCY_UNKNOWN; seats],
                    pending: vec![None; seats],
                    seat_ids: vec![false; seats],
                    seat_cost_named: None,
                    seat_credit_named: None,
                    card_queues_named: None,
                    seat_image: super::seat_images::SeatImageState::default(),
                    pages_started: false,
                    written: vec![Some(0); seats],
                    road: None,
                    tensor: false,
                    tensor_rows: Vec::new(),
                    tensor_links: Vec::new(),
                    tensor_composition: None,
                    member,
                    member_link: None,
                    member_pool_least: None,
                    tensor_meeting: None,
                    drafter_feed_forwards: None,
                    precision,
                    plan: precision_plan.clone(),
                    move_pool_promise: move_pool_promise.take(),
                    shares: std::collections::BTreeMap::new(),
                    snapshot_budget: 0,
                    transfer: TransferState::default(),
                    transfers: Default::default(),
                    image_token,
                    images: None,
                })
            }
            WeightsDestination::Vision { cut, shape } => {
                // Every leaf of every plane was verified above; the constants were checked whole at
                // the cut. The seal converts the planes and builds the engine; a seat's region is
                // allocated by the window that fills it. A plane half precision does not hold is
                // refused by its tensor's name.
                let engine = cut
                    .finish(&constants.bytes)
                    .map_err(|error| AmdPluginRefusal::ModelManifest(error.to_string()))?;
                Ok(LoadedModel {
                    device,
                    physical,
                    snapshot: snapshot.snapshot_hash,
                    vocabulary: shape.vocabulary,
                    seats,
                    minimum_prefill_chunk: 1,
                    window,
                    engine: ResidentEngine::Vision(Box::new(engine)),
                    stages: Vec::new(),
                    fenced: None,
                    in_flight: tenta_pool_runtime::FlightSlot::default(),
                    chained: tenta_pool_runtime::ChainedRounds::new(
                        super::async_step::AMD_TICKET_LIMITS.chained,
                    ),
                    shape,
                    occupancy: vec![OCCUPANCY_UNKNOWN; seats],
                    pending: vec![None; seats],
                    seat_ids: vec![false; seats],
                    seat_cost_named: None,
                    seat_credit_named: None,
                    card_queues_named: None,
                    seat_image: super::seat_images::SeatImageState::default(),
                    pages_started: false,
                    written: vec![Some(0); seats],
                    road: None,
                    tensor: false,
                    tensor_rows: Vec::new(),
                    tensor_links: Vec::new(),
                    tensor_composition: None,
                    member,
                    member_link: None,
                    member_pool_least: None,
                    tensor_meeting: None,
                    drafter_feed_forwards: None,
                    precision,
                    plan: precision_plan.clone(),
                    move_pool_promise: move_pool_promise.take(),
                    shares: std::collections::BTreeMap::new(),
                    snapshot_budget: 0,
                    transfer: TransferState::default(),
                    transfers: Default::default(),
                    image_token,
                    images: None,
                })
            }
            WeightsDestination::PostNorm { cut, shape } => {
                // Every leaf of every plane was verified above; the constants were checked whole at
                // the cut. The seal puts the constants on the card and builds the engine; a source
                // of another geometry is refused by its tensor's name.
                let engine = cut
                    .finish(&constants.bytes)
                    .map_err(|error| AmdPluginRefusal::ModelManifest(error.to_string()))?;
                Ok(LoadedModel {
                    device,
                    physical,
                    snapshot: snapshot.snapshot_hash,
                    vocabulary: engine.shape().vocabulary,
                    seats,
                    minimum_prefill_chunk: 1,
                    window,
                    engine: ResidentEngine::PostNorm(Box::new(engine)),
                    stages: Vec::new(),
                    fenced: None,
                    in_flight: tenta_pool_runtime::FlightSlot::default(),
                    chained: tenta_pool_runtime::ChainedRounds::new(
                        super::async_step::AMD_TICKET_LIMITS.chained,
                    ),
                    shape,
                    occupancy: vec![OCCUPANCY_UNKNOWN; seats],
                    pending: vec![None; seats],
                    seat_ids: vec![false; seats],
                    seat_cost_named: None,
                    seat_credit_named: None,
                    card_queues_named: None,
                    seat_image: super::seat_images::SeatImageState::default(),
                    pages_started: false,
                    written: vec![Some(0); seats],
                    road: None,
                    tensor: false,
                    tensor_rows: Vec::new(),
                    tensor_links: Vec::new(),
                    tensor_composition: None,
                    member,
                    member_link: None,
                    member_pool_least: None,
                    tensor_meeting: None,
                    drafter_feed_forwards: None,
                    precision,
                    plan: precision_plan.clone(),
                    move_pool_promise: move_pool_promise.take(),
                    shares: std::collections::BTreeMap::new(),
                    snapshot_budget: 0,
                    transfer: TransferState::default(),
                    transfers: Default::default(),
                    image_token,
                    images: None,
                })
            }
            WeightsDestination::Nano(load) => {
                let pair = load.finish()?;
                Ok(LoadedModel {
                    device,
                    physical,
                    snapshot: snapshot.snapshot_hash,
                    vocabulary: ModelShape::nemochonk_nano().vocabulary,
                    seats,
                    minimum_prefill_chunk: 1,
                    window,
                    engine: ResidentEngine::Nano(Box::new(pair)),
                    // One engine over both cards: no stage follows, and no rank reduces a partial sum of another
                    stages: Vec::new(),
                    fenced: None,
                    in_flight: tenta_pool_runtime::FlightSlot::default(),
                    chained: tenta_pool_runtime::ChainedRounds::new(
                        super::async_step::AMD_TICKET_LIMITS.chained,
                    ),
                    shape: ModelShape::nemochonk_nano(),
                    occupancy: vec![OCCUPANCY_UNKNOWN; seats],
                    pending: vec![None; seats],
                    seat_ids: vec![false; seats],
                    seat_cost_named: None,
                    seat_credit_named: None,
                    card_queues_named: None,
                    seat_image: super::seat_images::SeatImageState::default(),
                    pages_started: false,
                    written: vec![Some(0); seats],
                    road: None,
                    tensor: false,
                    tensor_rows: Vec::new(),
                    tensor_links: Vec::new(),
                    tensor_composition: None,
                    member,
                    member_link: None,
                    member_pool_least: None,
                    tensor_meeting: None,
                    drafter_feed_forwards: None,
                    precision,
                    plan: precision_plan.clone(),
                    move_pool_promise: move_pool_promise.take(),
                    shares: std::collections::BTreeMap::new(),
                    snapshot_budget: 0,
                    transfer: TransferState::default(),
                    transfers: Default::default(),
                    image_token,
                    images: None,
                })
            }
            WeightsDestination::Mixed { plan, arena } => {
                covered(&plan.arena_sources)?;
                let vocabulary = plan.vocabulary;
                // The first point at which anything can read the arena: every leaf verified above,
                // every record covered here. A refusal below drops the finished pieces, which
                // parks them with the retention owner like any other dropped engine.
                let engine = arena.finish().map_err(|error| load_refusal(&error))?;
                Ok(LoadedModel {
                    device,
                    physical,
                    snapshot: snapshot.snapshot_hash,
                    vocabulary,
                    seats,
                    minimum_prefill_chunk: declared_prefill_chunk(true),
                    window,
                    engine: ResidentEngine::Mixed(Box::new(engine)),
                    stages: Vec::new(),
                    fenced: None,
                    in_flight: tenta_pool_runtime::FlightSlot::default(),
                    chained: tenta_pool_runtime::ChainedRounds::new(
                        super::async_step::AMD_TICKET_LIMITS.chained,
                    ),
                    shape: plan.shape,
                    occupancy: vec![OCCUPANCY_UNKNOWN; seats],
                    pending: vec![None; seats],
                    seat_ids: vec![false; seats],
                    seat_cost_named: None,
                    seat_credit_named: None,
                    card_queues_named: None,
                    seat_image: super::seat_images::SeatImageState::default(),
                    pages_started: false,
                    written: vec![Some(0); seats],
                    road: None,
                    tensor: false,
                    tensor_rows: Vec::new(),
                    tensor_links: Vec::new(),
                    tensor_composition: None,
                    member,
                    member_link: None,
                    member_pool_least: None,
                    tensor_meeting: None,
                    drafter_feed_forwards: None,
                    precision,
                    plan: precision_plan.clone(),
                    move_pool_promise: move_pool_promise.take(),
                    shares: std::collections::BTreeMap::new(),
                    snapshot_budget: 0,
                    transfer: TransferState::default(),
                    transfers: Default::default(),
                    image_token,
                    images: None,
                })
            }
        }
    }
}

impl PendingLoad {
    /// **Cuts one hybrid engine a stage** (ABI 21 group 23), each on its card for its layers and
    /// its part of the arena. Each pool is cut at seal; the seal refuses stages that cut different
    /// ones.
    fn cut_mixed_stages(
        &mut self,
        plan: MixedPlan,
        stages: Vec<(crate::submit::NativeContext, std::ops::Range<usize>)>,
        landing: Option<Box<tenta_schedule::stream::StreamLanding>>,
    ) -> AmdPluginResult<()> {
        let cards: Vec<&crate::submit::NativeContext> =
            stages.iter().map(|(card, _)| card).collect();
        let group = self.tensor_group();
        // **a tensor group's rank holds every layer**, so its stage window is the whole arena, narrowed to its shards
        // below: a routed stream's arena keeps its stream records before its layers (ADR-0068), which no span by layers
        // can stream and a group never needs to
        let starts = if group {
            let mut whole = vec![0; plan.shape.layers];
            whole.push(plan.arena_bytes);
            whole
        } else {
            plan::streaming_unit_starts(&plan::mixed_layer_planes(&plan), &plan.arena_sources)
                .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))?
        };
        self.admit_emulated_pool()?;
        // the group's ranks, and the rank this load's first card runs (a member's, ABI 25)
        let ranks = if group {
            self.tensor_ranks()
        } else {
            stages.len()
        };
        let first_rank = self.first_rank();
        // the cut's own decision of whether a rank caches its key heads alone: an emulated rank's host arena holds the
        // shards that cut keeps (its value rows, and its query and key rows where they are cut), and its pool reserve
        let split = self.emulated.is_some()
            && crate::kernels::schedule::tensor_cache_split(
                &plan.shape,
                crate::kernels::schedule::AttentionForm {
                    bidirectional: plan.bidirectional,
                    head_norms: plan.head_norms,
                    rope_table: plan.rope_table,
                },
                self.precision.cache,
                ranks,
            )
            .map_err(|error| load_refusal(&error))?;
        // a rank of the hybrid engine holds its shards (ADR-0049 slice S24-4): its share of the attention where the
        // cut splits it, the attention whole otherwise; a routed stream's are cut from the arena its plan re-lays, as
        // the placement prices them (ABI 83), never from the manifest's
        let model = if plan.stream.is_some() {
            crate::kernels::schedule::shard_model(
                &plan.layers,
                &plan.shape,
                &plan.recurrence,
                plan.arena_bytes,
                plan.stream.as_deref(),
            )
            .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))?
        } else {
            tenta_tensor_parallel::residency::ShardModel::of_manifest(
                &self.manifest,
                &shard_facts(&plan),
            )
            .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))?
        };
        self.admit_emulated_host_arenas(&cards, |rank| {
            model
                .rank_weight_bytes(first_rank + rank, ranks, split)
                .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))
        })?;
        let extent = super::tensor::reserve_for_shards(
            self.extent()?,
            &cards,
            ranks,
            plan.arena_bytes,
            group,
            group,
        )
        .map_err(|error| load_refusal(&error))?;
        let asked = self.weights_on_card()?;
        // **a span's stages take no host store yet** (the plan role `kv-host-store` for spans is a
        // later item): each stage would spill to its own store and the stages share one block table
        if !group && stages.len() > 1 && self.kv_host_store_bytes() > 0 {
            return Err(AmdPluginRefusal::SpanRefused(
                "a span of stages by layers takes no kv-host-store yet: its stages share one block \
                 table, which per-stage spills would part"
                    .to_owned(),
            ));
        }
        let mut cuts = Vec::with_capacity(stages.len());
        for (rank, (card, range)) in stages.iter().enumerate() {
            // The last stage of a hybrid model keeps the embedding: a DFlash drafter attached
            // there gathers its block's rows from it (multi-GPU slice E2).
            let window = stage_tail(
                crate::kernels::tiers::StageWindow::of(&starts, range.clone(), plan.arena_bytes)
                    .map_err(|error| AmdPluginRefusal::SpanRefused(error.to_string()))?,
                range,
                plan.shape.layers,
                &plan.arena_sources,
                (plan.head.offset, plan.embedding_offset),
                true,
            );
            let tensor = super::tensor::stage_rank(first_rank + rank, ranks, group)?;
            let weights_on_card = self.rank_weights(&cards, rank, asked, split)?;
            let mut cut = plan::mixed_cut_staged(
                &plan,
                extent.regions,
                extent.positions,
                extent.pool,
                weights_on_card,
                self.policy.kv_in_host,
                crate::kernels::stage::StageCut {
                    context: card.clone(),
                    layers: range.clone(),
                    total_layers: plan.shape.layers,
                    window: window.clone(),
                    tensor,
                },
                self.precision,
                self.pool_mode(),
            )
            .map_err(|error| load_refusal(&error))?;
            self.promise_move_pool();
            self.cap_budget(&mut cut);
            // **A member's ranks cut one table from one `P`** (ABI 25 beside ABI 50): its range is
            // what `P` backs, not what its own card fits, so every member of the group cuts the pool
            // the seal's agreement compares, whatever the other members' cards have free
            if self.member.is_some() {
                cut.range_from_budget();
            }
            // **A write lands where the cut holds it**: a rank of a tensor group holds its shards
            // alone (ADR-0049 slice S24-4), so its window is the stage's narrowed — and held to the
            // one the host's ledger read off the manifest before any byte is placed.
            let held = cut.window().cloned().ok_or_else(|| {
                AmdPluginRefusal::SpanRefused("a stage cut that holds no window".to_owned())
            })?;
            // (a routed stream's file is not its arena: a rank's window is the engine's own rule over the planes it
            // re-lays, which the manifest's offsets do not name; the host's placement prices the same shares off the
            // manifest's tensors)
            if let Some(group) = tensor.filter(|_| landing.is_none()) {
                admit_shards(
                    &self.manifest,
                    shard_facts(&plan),
                    &window,
                    &held,
                    group,
                    cut.attention_cut(),
                )?;
            }
            cuts.push((Box::new(cut), held));
        }
        // **The stages of a span under the one byte budget cut one table** (they share one block
        // table, `one_pool` at the seal): every stage's range is what the host's one `P` backs over
        // the most attention layers any stage holds, never its own card's fit
        if !group && self.span_stages_under_one_budget(stages.len()) {
            let counts: Vec<usize> = cuts
                .iter()
                .map(|(cut, _)| cut.attention_layer_count())
                .collect();
            let layers = crate::kernels::schedule::span_range_layers(&counts);
            for (cut, _) in &mut cuts {
                cut.range_from_budget_over(layers);
            }
        }
        self.weights = WeightsDestination::MixedStages {
            plan: Box::new(plan),
            cuts,
            landing,
        };
        Ok(())
    }
}

/// **Holds a rank's shards to the manifest's** (ADR-0049 slice S24-4): the ranges the cut kept of
/// its stage's `window`, read off the planes its engine reads, must be the ranges the residency
/// rule answers for the manifest's own tensors — the reading the host's span ledger charged the
/// card by before the load. A model whose planes and manifest disagree is refused by name before a
/// weight byte is placed, rather than charged one figure and holding another.
fn admit_shards(
    manifest: &ExecutionManifest,
    facts: tenta_tensor_parallel::residency::ShapeFacts,
    window: &crate::kernels::tiers::StageWindow,
    held: &crate::kernels::tiers::StageWindow,
    group: crate::kernels::group::TensorRank,
    cut: tenta_tensor_parallel::residency::AttentionCut,
) -> AmdPluginResult<()> {
    let refuse = |why: String| {
        eprintln!("tenta-backend-amd span road=tensor refused: {why}");
        AmdPluginRefusal::SpanRefused(why)
    };
    let base: Vec<(u64, u64)> = window.ranges().collect();
    let named = tenta_tensor_parallel::residency::ShardModel::of_manifest(manifest, &facts)
        .and_then(|model| model.rank_ranges(&base, group.rank(), group.ranks(), cut))
        .map_err(|error| refuse(error.to_string()))?;
    let cut: Vec<(u64, u64)> = held.ranges().collect();
    if named != cut {
        return Err(refuse(format!(
            "rank {} of {} holds {} bytes in {} ranges of its planes and the manifest names {} bytes \
             in {}: the planes this engine reads are not the manifest's tensors",
            group.rank(),
            group.ranks(),
            held.bytes(),
            cut.len(),
            named.iter().map(|(start, end)| end - start).sum::<u64>(),
            named.len()
        )));
    }
    Ok(())
}

/// **An emulated group's stages**: `ranks` rank engines on `card`, every layer on each.
fn emulated_stages<C: Clone>(
    card: &C,
    ranks: usize,
    layers: usize,
) -> Vec<(C, std::ops::Range<usize>)> {
    (0..ranks).map(|_| (card.clone(), 0..layers)).collect()
}

/// **The ranks that share a card with a rank before them** (emulated ranks, S24-E), by the cards'
/// `gpu_id`s in rank order. Every rank places its weights as the load asked (ADR-0049 slice S24-4:
/// a rank holds its shards, so two of Qwen 3.8's fit one card where two whole arenas did not); a
/// later rank on a card fits what the ranks before it left and puts the rest in host memory, which
/// is what the emulated load's host check bounds.
fn later_ranks_on_a_card(ids: &[u32]) -> Vec<usize> {
    (0..ids.len())
        .filter(|rank| {
            ids.get(..*rank)
                .is_some_and(|earlier| earlier.contains(&ids[*rank]))
        })
        .collect()
}

/// The shape figures the residency rule reads off a mixed plan (ADR-0049 slice S24-4).
fn shard_facts(plan: &MixedPlan) -> tenta_tensor_parallel::residency::ShapeFacts {
    tenta_tensor_parallel::residency::ShapeFacts {
        layer_kinds: None,
        engine: tenta_tensor_parallel::residency::ShardEngine::Hybrid,
        layers: plan.shape.layers,
        query_heads: plan.shape.query_heads,
        kv_heads: plan.shape.kv_heads,
        head_dim: plan.shape.head_dim,
        recurrence: plan.shape.recurrence.map(|_| {
            tenta_tensor_parallel::residency::RecurrenceFacts {
                value_heads: plan.recurrence.value_heads,
                key_heads: plan.recurrence.key_heads,
                state: plan.recurrence.state,
            }
        }),
    }
}

/// **The bytes a dense pool lacks for an image's claim it refused** (groups 30 and 44): the blocks a
/// `PoolExhausted` refusal wanted past those free, at the pool's `block_bytes` a block; zero where
/// the refusal names no figure.
pub(super) fn dense_bytes_short(block_bytes: u64, error: &io::Error) -> u64 {
    let short = error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<tenta_cache::CapacityRefusal>())
        .map_or(0, |refusal| match refusal {
            tenta_cache::CapacityRefusal::PoolExhausted { wanted, free } => {
                wanted.saturating_sub(*free)
            }
            _ => 0,
        });
    block_bytes.saturating_mul(short as u64)
}

/// **Splits an import of `positions` into `seat` over every card of the model, before any card maps**
/// (groups 30 and 44, under a host store): every card makes its room first
/// ([`ScheduleEngine::prepare_import_room`]: backed, the keep tail spilled for where short), then every
/// card takes the least card share, so a group maps one table, and every card's lead is held to its
/// own store's room. A card that cannot place the image now refuses the import
/// ([`AmdPluginRefusal::ImportRoomShort`], `BUSY`, the most bytes any card is short named) with
/// nothing mapped for the seat; group 30 answers that a miss, group 44 waits on it. **An image a card
/// can never hold** ([`crate::kernels::schedule::ImportFit`]) is refused first, before any card makes
/// room or spills ([`AmdPluginRefusal::ImportNeverFits`], code `OTHER`): group 30 answers it a miss,
/// group 44 a move that answers `FAILED` (landed 0).
///
/// [`ScheduleEngine::prepare_import_room`]: crate::kernels::schedule::ScheduleEngine::prepare_import_room
pub(super) fn split_import(
    engines: &mut [&mut crate::kernels::schedule::ScheduleEngine],
    seat: crate::kernels::chunk::Seat,
    positions: usize,
    synchronous: bool,
) -> AmdPluginResult<()> {
    use tenta_pool_runtime::PoolRefusal;
    let blocks = positions / crate::kernels::chunk::KV_BLOCK_POSITIONS;
    let refused = |bytes_short: u64| {
        AmdPluginRefusal::ImportRoomShort(
            PoolRefusal::ImportShort {
                blocks,
                bytes_short,
            }
            .to_string(),
        )
    };
    if let Some(never) = super::import_miss::never_fits_on(
        if synchronous { "group-30" } else { "group-44" },
        engines.iter().map(|engine| engine.import_fit(blocks, true)),
    ) {
        return Err(never);
    }
    // **a card with no host store backs the whole image's extents or none, on every card or on
    // none**: every card is asked what it lacks before any card backs (2026-11-21), so a group's
    // ranks never back apart for an import one of them cannot place
    if let Some(bytes_short) = engines
        .iter()
        .filter_map(|engine| engine.storeless_import_short(seat.index(), blocks))
        .max()
    {
        return Err(refused(bytes_short));
    }
    // what each card with no store has backed before this import: a card short after another backed
    // (a map the device itself refused after the check) gives every card's backing back
    let floors: Vec<Option<usize>> = engines
        .iter()
        .map(|engine| engine.storeless_backed_extents())
        .collect();
    // **a synchronous import (group 30) lands the spills its card share waits for in its word**; an
    // asynchronous one asks again once they landed; the model's answer over its cards is the shared
    // pool's (`ImportRoom::of_the_cards`: a card short first, then spills landing, else the least
    // share)
    // (a tensor group's ranks back one map, all or none: ADR-0069 slice 2b-6)
    let held = crate::kernels::schedule::hold_group_map(engines);
    let mut answers = Vec::with_capacity(engines.len());
    let mut failed = None;
    for engine in engines.iter_mut() {
        match engine.prepare_import_room(seat.index(), blocks, synchronous) {
            Ok(answer) => answers.push(answer),
            Err(error) => {
                failed = Some(device_refusal(&error));
                break;
            }
        }
    }
    crate::kernels::schedule::settle_group_map(engines, held)
        .map_err(|error| device_refusal(&error))?;
    if let Some(refusal) = failed {
        return Err(refusal);
    }
    let card = match crate::kernels::schedule::ImportRoom::of_the_cards(&answers, blocks) {
        crate::kernels::schedule::ImportRoom::Card(card) => card,
        crate::kernels::schedule::ImportRoom::Short(bytes_short) => {
            for (engine, floor) in engines.iter_mut().zip(&floors) {
                if let Some(floor) = floor {
                    engine
                        .give_back_storeless_backing(*floor)
                        .map_err(|error| device_refusal(&error))?;
                }
            }
            return Err(refused(bytes_short));
        }
        // **the card share waits for the idle seats' spills in flight** (their blocks move to the
        // host store on the transfer queue beside the steps): the bytes the card's account lacks
        // for the image until they land are named, the most any card lacks, so the record reads a
        // room miss
        crate::kernels::schedule::ImportRoom::Landing {
            blocks: landing,
            bytes_short,
        } => {
            return Err(AmdPluginRefusal::ImportRoomShort(
                PoolRefusal::Landing {
                    landing,
                    blocks,
                    bytes_short,
                }
                .to_string(),
            ));
        }
    };
    // **the lead goes to the store, registered whole at load**: a store too full for it is the
    // import's wait, the bytes it lacks named
    let lead = blocks - card;
    let mut store_short = 0_u64;
    for engine in engines.iter() {
        let room = engine.import_store_room();
        if lead > room {
            store_short =
                store_short.max(engine.one_budget_bytes_for_blocks(lead - room).unwrap_or(0));
        }
    }
    if store_short > 0
        || engines
            .iter()
            .any(|engine| lead > engine.import_store_room())
    {
        return Err(refused(store_short));
    }
    for engine in engines.iter_mut() {
        engine.cap_import_card_blocks(card);
    }
    Ok(())
}

/// **A host key/value store's figures in the placement report** (ABI 61): its slots and the slots no
/// block holds (`store_free` never past `store_blocks`, the rule both sides admit).
pub(super) fn store_figures(slots: usize, held: usize) -> (u64, u64) {
    let blocks = slots as u64;
    (blocks, blocks.saturating_sub(held as u64))
}

/// **One card's figures of the placement report** (ABI 61), which the group's report is the least
/// of: a mixed engine with a host store answers its card blocks (the pool's less the store's
/// slots), the card's free blocks it can still map, its store's slots and free slots, and (ABI 62)
/// its card blocks leaving in spill jobs the host's words asked for; any other card answers its pool's blocks
/// and free blocks and no store and nothing leaving (so a group mixing the two is refused by the
/// store's rule).
fn card_figures(engine: &ResidentEngine) -> tenta_pool_runtime::CardFigures {
    let pool = match engine {
        ResidentEngine::Whisper(engine) => engine.kv_pool(),
        ResidentEngine::Vision(engine) => engine.kv_pool(),
        ResidentEngine::PostNorm(engine) => engine.kv_pool(),
        ResidentEngine::Nano(pair) => pair.kv_pool(),
        ResidentEngine::Dense(engine) => engine.kv_pool(),
        ResidentEngine::Mixed(engine) => engine.kv_pool(),
    };
    let report = placement_report_of(&pool);
    match engine
        .store_card()
        .and_then(|card| Some((card, card.host_tier()?)))
    {
        Some((card, (store_held, slots, ..))) => {
            let blocks = report.blocks.saturating_sub(slots as u64);
            let (store_blocks, store_free) = store_figures(slots, store_held);
            tenta_pool_runtime::CardFigures {
                blocks,
                free: (card.card_free_blocks() as u64).min(blocks),
                store_blocks,
                store_free,
                leaving: (card.leaving_blocks() as u64).min(blocks),
            }
        }
        None => plain_figures(&report),
    }
}

/// A report's card figures with no store.
const fn plain_figures(report: &PlacementReportRepr) -> tenta_pool_runtime::CardFigures {
    tenta_pool_runtime::CardFigures {
        blocks: report.blocks,
        free: report.free,
        store_blocks: 0,
        store_free: 0,
        leaving: 0,
    }
}

/// **Holds the stages or ranks of a model to one cache pair** (ABI 22 `get_precision_plan`,
/// 2026-11-19): the effective plan answers the key and value cache roles from stage zero's cut
/// cache, so a load whose engines cut different pairs is refused at the seal by name, never answered
/// with the first engine's. Every engine of a load is cut under one plan, so this is a check of
/// that, not a rule a load can meet another way.
fn one_cache(
    streams: impl Iterator<Item = crate::kernels::catalogue::CacheStreams>,
) -> AmdPluginResult<()> {
    let mut streams = streams.enumerate();
    let Some((_, first)) = streams.next() else {
        return Ok(());
    };
    match streams.find(|(_, pair)| *pair != first) {
        Some((engine, pair)) => Err(AmdPluginRefusal::SpanRefused(format!(
            "cache_differs: engine {engine} cut the cache pair {pair:?} and the first {first:?}; \
             a model's stages and ranks hold one cache pair"
        ))),
        None => Ok(()),
    }
}

/// **Holds the stages of a spanned model to one pool** (ABI 21 group 23): the stages share one
/// block table, so a span whose stages cut different pools — a pool fitted to each card rather
/// than the one declared pool a host sends with a span — is refused at the load.
fn one_pool(blocks: impl Iterator<Item = usize>) -> AmdPluginResult<()> {
    let mut blocks = blocks.peekable();
    let first = blocks.peek().copied();
    if blocks.any(|count| Some(count) != first) {
        return Err(AmdPluginRefusal::SpanRefused(
            "the stages cut different pools; a spanned model is loaded with one declared pool"
                .to_owned(),
        ));
    }
    Ok(())
}

/// **Holds a tensor group's ranks to one map of extents** (ADR-0069 slice 2b-6): every rank's
/// extents of its pool (`KvExtents`: the blocks an extent, the slack, the range, the pool and the
/// store's chunks) agree with rank zero's but in what is backed, so a word maps extent `k` on every
/// rank or on none; refused by name (`group_extents_differ`) otherwise.
fn one_map(built: &[ScheduleEngine]) -> AmdPluginResult<()> {
    let extents: Vec<_> = built
        .iter()
        .filter_map(ScheduleEngine::kv_extents)
        .collect();
    if extents.len() != built.len() {
        return Ok(());
    }
    tenta_pool_runtime::extents_agree(&extents)
        .map_err(|differ| AmdPluginRefusal::SpanRefused(differ.to_string()))
}

/// **Holds the cards of a group to one host store** (ABI 61, the group report's rule): every rank is cut
/// to the least store any rank reserved ([`ScheduleEngine::cut_host_store_to`]), so a group whose cards
/// still hold stores of different slots (none counted as zero) went wrong at the load, and is refused
/// there, never answered with the first card's figures.
fn one_store(slots: impl Iterator<Item = usize>) -> AmdPluginResult<()> {
    let mut slots = slots.enumerate();
    let Some((_, first)) = slots.next() else {
        return Ok(());
    };
    match slots.find(|(_, count)| *count != first) {
        Some((card, count)) => Err(AmdPluginRefusal::SpanRefused(format!(
            "group_store_differs: card {card} holds a host store of {count} slots and the first \
             card {first}; a group serves one store"
        ))),
        None => Ok(()),
    }
}

/// One workspace this backend has handed out.
pub struct WorkspaceRecord {
    pub device: u64,
    pub security: SecurityEnvelope,
    /// The raw model handle this workspace belongs to, once one is sealed.
    pub model: Option<u64>,
    pub policy: WorkspacePolicyRepr,
    pub released: bool,
}

/// Every constants-span tensor of `manifest`, checked against the staged constants leaf by leaf.
fn check_constants_leaves(manifest: &ExecutionManifest, constants: &[u8]) -> AmdPluginResult<()> {
    for tensor in manifest.tensors.iter().filter(|tensor| tensor.span == 1) {
        let bytes = usize::try_from(tensor.offset)
            .ok()
            .zip(usize::try_from(tensor.length).ok())
            .and_then(|(start, length)| constants.get(start..start.checked_add(length)?))
            .ok_or_else(|| {
                AmdPluginRefusal::ModelManifest(format!(
                    "constants tensor {} lies past the staged constants",
                    tensor.name
                ))
            })?;
        let leaves = chunk_leaves(bytes);
        if let Some(leaf) = (0..tensor.chunks.len().max(leaves.len()))
            .find(|leaf| leaves.get(*leaf) != tensor.chunks.get(*leaf))
        {
            return Err(AmdPluginRefusal::ModelChunkMismatch {
                tensor: tensor.name.clone(),
                leaf: leaf as u64,
            });
        }
    }
    Ok(())
}

fn manifest_refusal(
    error: &tenta_execution_artifact::ExecutionArtifactRefusal,
) -> AmdPluginRefusal {
    AmdPluginRefusal::ModelManifest(error.to_string())
}

/// The inputs of an encode as the engine reads them: borrowed tokens and selections.
fn borrowed(inputs: &[EncodeRequest]) -> Vec<(&[u32], &[u32])> {
    inputs
        .iter()
        .map(|request| (request.tokens.as_slice(), request.select.as_slice()))
        .collect()
}

/// **One input of ADR-0043's encode word, as the C entry copied it**: its tokens, the ids whose
/// logits it asks for (empty for a pooled answer), and whether the pooled answer is the average
/// over every position (ABI 19's `ENCODE_OUTPUT_MEAN_HIDDEN`) rather than the last position's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodeRequest {
    pub tokens: Vec<u32>,
    pub select: Vec<u32>,
    pub mean: bool,
    /// ABI 68: the first position's hidden row (`ENCODE_OUTPUT_FIRST_HIDDEN`), the post-norm
    /// cross-encoder's alone.
    pub first: bool,
}

/// **The longest input a workspace answers**: its `window` (zero: no bound), held to the engine's
/// one-pass `limit` where it has one — a bidirectional encoder's. What the encode word compares
/// every input against, and what the workspace reports as its served window (TF-P02-079 review
/// MEDIUM-1).
pub(crate) fn encode_window_of(limit: Option<usize>, window: u64) -> u64 {
    match (limit.map(|limit| limit as u64), window) {
        (Some(limit), 0) => limit,
        (Some(limit), window) => limit.min(window),
        (None, window) => window,
    }
}

/// **An `encode` input set, admitted before anything runs** (ADR-0043; TF-P02-079 review
/// MEDIUM-2): each input a non-empty run of the vocabulary's ids, its destination the hidden width
/// for a pooled answer or one value a selected id, no mean beside a selection, no input past
/// `window` positions (zero: no bound) and no mean over more than `mean_limit` positions — a mean
/// is taken over rows one pass holds, and a causal prompt longer than one pass has its earlier
/// rows gone by the last.
///
/// A pure function of the request and four figures of the model, so every refusal of it is held
/// by a test without a card; each is `INVALID` or the window's own refusal, and none of them is a
/// lost device.
pub(crate) fn admit_encode_inputs(
    inputs: &[EncodeRequest],
    widths: &[usize],
    hidden: usize,
    vocabulary: usize,
    window: u64,
    mean_limit: usize,
) -> AmdPluginResult<()> {
    if inputs.len() != widths.len() {
        return Err(AmdPluginRefusal::MalformedStepPayload(
            "an encode with not one destination per input",
        ));
    }
    for (request, width) in inputs.iter().zip(widths) {
        let (tokens, select) = (&request.tokens, &request.select);
        if request.mean && !select.is_empty() {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a mean-pooled encode input that selects token ids",
            ));
        }
        let wanted = if select.is_empty() {
            hidden
        } else {
            select.len()
        };
        if tokens.is_empty()
            || *width != wanted
            || tokens
                .iter()
                .chain(select)
                .any(|id| *id as usize >= vocabulary)
        {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "an encode input outside this model's vocabulary, or a destination of the wrong \
                 width",
            ));
        }
        if window != 0 && tokens.len() as u64 > window {
            return Err(AmdPluginRefusal::PositionOutsideWindow {
                first: 0,
                count: tokens.len(),
                window,
            });
        }
        if request.mean && tokens.len() > mean_limit {
            return Err(AmdPluginRefusal::EncodeRefused(format!(
                "a mean over an input of {} tokens: one pass of this model holds {mean_limit}, \
                 and the rows of the earlier passes are not held when the last one ends",
                tokens.len()
            )));
        }
    }
    Ok(())
}

/// **What an engine error of the encode word crosses as** (TF-P02-079 review MEDIUM-2): a refusal
/// the engine made before any pass reached the card ([`crate::kernels::schedule::PassRefused`]) is
/// [`AmdPluginRefusal::EncodeRefused`], `INVALID`, and fences nothing; every other error is the
/// device's, as before.
///
/// By the refusal's type and not by its `io::ErrorKind`: an `ioctl` that answered `EINVAL` is
/// `InvalidInput` too, and so is a queue wait that failed with it — those are the card's, and a
/// host must keep fencing on them.
pub(crate) fn encode_refusal(error: &io::Error) -> AmdPluginRefusal {
    match error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<crate::kernels::schedule::PassRefused>())
    {
        Some(refused) => AmdPluginRefusal::EncodeRefused(refused.to_string()),
        None => device_refusal(error),
    }
}

/// **What a refused encode reservation of `positions` positions is answered** (ADR-0043), the
/// promise's `(wanted, room)` in blocks: under the one byte budget (`reach`, the most blocks the
/// pool's account could ever hand out, `ScheduleEngine::one_budget_reach_blocks`) a pass the reach
/// holds waits, `BUSY` (`EncodeRoomShort`: the card's other workspaces hold the room, and a pass of
/// theirs that ends gives it back), whether or not the cut checked `P` against one request; one the
/// reach can never hold is the request's, `INVALID` (`EncodeRefused`, a memory reason); a pool cut at
/// its size cannot hold the input at all. A waiting refusal names `bytes_short`: what the blocks
/// past `room` take of the card's account (`short`, whole extents of every arena), the bytes a host
/// spills from the card's other workspaces to let the pass run.
pub(crate) fn encode_reservation_refusal(
    positions: usize,
    (wanted, room, short): (usize, usize, Option<u64>),
    reach: Option<usize>,
) -> AmdPluginRefusal {
    match reach {
        Some(reach) if wanted <= reach => AmdPluginRefusal::EncodeRoomShort(format!(
            "the one byte budget cannot back this pass's {positions} positions now: {wanted} \
             blocks asked, {room} free beside the card's other workspaces, of the {reach} the \
             model's budget reaches bytes_short={}",
            short.unwrap_or(0)
        )),
        Some(reach) => AmdPluginRefusal::EncodeRefused(format!(
            "the one byte budget can never back this pass's {positions} positions: {wanted} blocks \
             asked, the model's budget reaches {reach}"
        )),
        None => {
            AmdPluginRefusal::MalformedStepPayload("the pool cannot hold this input's positions")
        }
    }
}

/// **The encode word runs on an empty seat only** (ADR-0043): one holding `held` blocks is some
/// request's, or a prefix kept warm, and is refused `BUSY` before anything runs — the caller may
/// take another seat, or this one once it is released (TF-P02-079 review M2).
pub(crate) fn admit_encode_seat(held: usize) -> AmdPluginResult<()> {
    if held == 0 {
        Ok(())
    } else {
        Err(AmdPluginRefusal::EncodeSeatHeld { blocks: held })
    }
}

/// A promise's answer: `None` granted, else `(blocks wanted, room)`.
type Reservation = Option<(usize, usize)>;

/// **Every stage's answer to one promise as the model's** (`ResidentModel::reserve_on_every_stage`),
/// and the stages whose grant is put back: every stage granting is the grant; any refusal, every
/// refusal naming the same blocks, is the model's refusal with the least room (each card's budget
/// backs its own), the stages that granted it put back; refusals of different blocks are `None`,
/// stages that no longer hold one state.
fn stage_answers(answers: &[Reservation]) -> Option<(Reservation, Vec<usize>)> {
    let mut refusal: Option<(usize, usize)> = None;
    for &(wanted, room) in answers.iter().flatten() {
        refusal = match refusal {
            None => Some((wanted, room)),
            Some((first, least)) if first == wanted => Some((wanted, least.min(room))),
            Some(_) => return None,
        };
    }
    let put_back = match refusal {
        None => Vec::new(),
        Some(_) => answers
            .iter()
            .enumerate()
            .filter(|(_, answer)| answer.is_none())
            .map(|(stage, _)| stage)
            .collect(),
    };
    Some((refusal, put_back))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::kernels::plan::MixedPlan;
    use crate::kernels::resident::{Kind, row_major};
    use tenta_core_types::{ContentHash, ModelShape, RecurrenceShape, SchemaId};
    use tenta_device::plugin::repr::{ModelShapeRepr, ProfileRefRepr};

    #[test]
    fn compact_second_rank_failure_never_finishes_the_group() {
        for fail in [1, 4, 6] {
            let mut first = 0;
            let mut others = [1, 2];
            let events = std::cell::RefCell::new(Vec::new());
            let visit = |n| {
                events.borrow_mut().push(n);
                if n == fail { Err(n) } else { Ok(()) }
            };
            let answer = seal_layouts(
                &mut first,
                &mut others,
                |rank| visit(*rank),
                |rank| visit(*rank + 3),
            );
            assert_eq!(answer.is_ok(), fail == 6);
            assert_eq!(*events.borrow(), (0..=fail.min(5)).collect::<Vec<_>>());
        }
    }

    /// **Every card's answer to one promise is one answer of the model** (`stage_answers`): a pair's
    /// two budgets back their own rooms, so refusals of the same blocks answer the least room; a
    /// grant beside a refusal is the refusal with the granting card put back (a drafter's card holds
    /// a smaller `P` than the other); refusals of different blocks are cards that no longer hold one
    /// state.
    ///
    /// **Mutation.** Answer the first card's room or the larger room, keep a grant beside a
    /// refusal, put back a card that refused, or join refusals of different blocks: a row fails.
    #[test]
    fn every_cards_answer_to_one_promise_is_one_answer() {
        assert_eq!(stage_answers(&[None, None]), Some((None, vec![])));
        assert_eq!(
            stage_answers(&[Some((16_512, 9_000)), Some((16_512, 7_976))]),
            Some((Some((16_512, 7_976)), vec![]))
        );
        assert_eq!(
            stage_answers(&[Some((16_512, 7_976)), Some((16_512, 9_000))]),
            Some((Some((16_512, 7_976)), vec![]))
        );
        assert_eq!(
            stage_answers(&[None, Some((16_512, 9_000))]),
            Some((Some((16_512, 9_000)), vec![0]))
        );
        assert_eq!(
            stage_answers(&[Some((16_512, 9_000)), None, None, Some((16_512, 8_000))]),
            Some((Some((16_512, 8_000)), vec![1, 2]))
        );
        assert_eq!(
            stage_answers(&[Some((16_512, 9_000)), Some((16_511, 9_000))]),
            None
        );
    }

    /// **An encode on a seat that holds positions is refused `BUSY`, before anything runs**
    /// (ADR-0043, TF-P02-079 review M2). The refusal is the retryable class: the seat is not the
    /// caller's scratch now, and another empty seat serves the word.
    ///
    /// The order is pinned in the source too, because the run behind it needs a card: `encode`
    /// reads the seat's blocks and admits them before it reserves, selects or runs anything, so a
    /// prefix kept warm in the seat is never overwritten and then truncated away.
    ///
    /// **Mutation.** Admit a held seat, refuse it `INVALID`, or move the admission below the
    /// first reservation: a row fails.
    #[test]
    fn an_encode_on_a_held_seat_is_refused_busy_before_it_runs() {
        assert_eq!(admit_encode_seat(0), Ok(()));
        let refused = admit_encode_seat(3).expect_err("a held seat");
        assert_eq!(refused, AmdPluginRefusal::EncodeSeatHeld { blocks: 3 });
        assert_eq!(refused.status(), tenta_device::plugin::Status::BUSY);
        let source = include_str!("resident.rs");
        let encode = source
            .split_once("    pub fn encode(")
            .expect("`encode` is in this file")
            .1
            .split_once("\n    pub fn ")
            .expect("`encode` is followed by another method")
            .0;
        let admitted = encode
            .find("admit_encode_seat(held)?;")
            .expect("`encode` admits the seat");
        for work in [".reserve_seat(", ".select_seat(", ".encode_into("] {
            let at = encode
                .find(work)
                .unwrap_or_else(|| panic!("`{work}` is not in `encode`"));
            assert!(admitted < at, "`{work}` runs before the seat is admitted");
        }
    }

    /// **An engine refusal of the encode word is `INVALID` and fences nothing; a device error is
    /// still the device's** (TF-P02-079 review MEDIUM-2).
    ///
    /// The engine marks what it refuses before a pass reaches the card with `PassRefused`, of
    /// either kind it uses; that crosses as `EncodeRefused`. An untyped error of the same kinds —
    /// what a failed `ioctl` or queue wait answers, `EINVAL` included — stays `DEVICE_LOST`, so a
    /// card that failed mid-pass is still fenced.
    ///
    /// **Mutation caught:** the classification by `io::ErrorKind` (the `EINVAL` row turns
    /// `INVALID`), `encode` mapping through `device_refusal` again (the census below), or the
    /// variant crossing as `DEVICE_LOST`.
    #[test]
    fn an_engine_refusal_of_the_encode_word_keeps_its_status_and_a_device_error_its_own() {
        use crate::kernels::schedule::PassRefused;
        use tenta_device::plugin::Status;
        for kind in [io::ErrorKind::InvalidInput, io::ErrorKind::Unsupported] {
            let refusal = encode_refusal(&io::Error::new(
                kind,
                PassRefused("an input of 300 tokens is more than one pass holds".to_owned()),
            ));
            assert_eq!(
                refusal,
                AmdPluginRefusal::EncodeRefused(
                    "an input of 300 tokens is more than one pass holds".to_owned()
                )
            );
            assert_eq!(refusal.status(), Status::INVALID);
        }
        for device in [
            io::Error::new(io::ErrorKind::InvalidInput, "the queue stopped"),
            io::Error::from_raw_os_error(22),
            io::Error::other("a page fault"),
        ] {
            assert_eq!(encode_refusal(&device).status(), Status::DEVICE_LOST);
        }
        let source = include_str!("resident.rs");
        let encode = source
            .split_once("    pub fn encode(")
            .expect("`encode` is in this file")
            .1
            .split_once("\n    pub fn ")
            .expect("`encode` is followed by another method")
            .0;
        assert!(encode.contains(".map_err(|error| encode_refusal(&error))"));
        assert!(
            !encode.contains("device_refusal"),
            "the encode word maps an engine error through `device_refusal` again"
        );
    }

    /// **What the encode word refuses before anything runs** (TF-P02-079 review MEDIUM-2): a mean
    /// over a causal input longer than one pass, at one past the pass and not at the pass; an
    /// input past the window, by the window's own refusal; a mean beside a selection; a
    /// destination of the wrong width; an id outside the vocabulary; an empty input. Each is a
    /// refusal of the request, none of them a lost device.
    ///
    /// **Mutation caught:** the mean bound dropped or loosened by one, the window check dropped, or
    /// any of the shape checks dropped: a row fails.
    #[test]
    fn the_encode_word_refuses_what_it_cannot_run_before_anything_runs() {
        use tenta_device::plugin::Status;
        let request = |tokens: usize, select: Vec<u32>, mean: bool| EncodeRequest {
            tokens: vec![7; tokens],
            select,
            mean,
            first: false,
        };
        let admit = |inputs: &[EncodeRequest], widths: &[usize], window: u64| {
            admit_encode_inputs(inputs, widths, 64, 1_000, window, 256)
        };
        assert_eq!(
            admit(&[request(256, Vec::new(), true)], &[64], 4_096),
            Ok(())
        );
        assert_eq!(
            admit(&[request(300, Vec::new(), false)], &[64], 4_096),
            Ok(())
        );
        let mean_past_the_pass = admit(&[request(257, Vec::new(), true)], &[64], 4_096)
            .expect_err("a mean over two passes");
        assert!(
            matches!(&mean_past_the_pass, AmdPluginRefusal::EncodeRefused(reason)
                if reason.contains("257 tokens") && reason.contains("holds 256")),
            "{mean_past_the_pass}"
        );
        assert_eq!(
            admit(&[request(257, Vec::new(), false)], &[64], 256),
            Err(AmdPluginRefusal::PositionOutsideWindow {
                first: 0,
                count: 257,
                window: 256
            })
        );
        for (inputs, widths) in [
            (vec![request(4, vec![3], true)], vec![1]),
            (vec![request(4, Vec::new(), false)], vec![63]),
            (vec![request(4, vec![1_000], false)], vec![1]),
            (vec![request(0, Vec::new(), false)], vec![64]),
            (vec![request(4, Vec::new(), false)], vec![64, 64]),
        ] {
            let refused = admit(&inputs, &widths, 4_096).expect_err("refused before it runs");
            assert_eq!(refused.status(), Status::INVALID, "{refused}");
        }
        for refused in [
            mean_past_the_pass,
            AmdPluginRefusal::PositionOutsideWindow {
                first: 0,
                count: 257,
                window: 256,
            },
        ] {
            assert_eq!(refused.status(), Status::INVALID);
        }
    }

    /// **A refused encode reservation waits only where the model's budget could ever hold it**
    /// (ABI 50): under the one byte budget a pass within the account's reach is `BUSY`
    /// (`EncodeRoomShort`, a memory reason, never a held seat), one past it the request's `INVALID`
    /// (a memory reason too); a pool cut at its size keeps its `INVALID` of a malformed payload.
    ///
    /// **Mutation caught:** a pass past the reach answered `BUSY` (a host would retry it forever on
    /// a quiet card), or the waiting refusal crossing as anything but `BUSY`.
    #[test]
    fn a_refused_encode_reservation_waits_only_where_the_budget_could_hold_it() {
        use tenta_device::plugin::Status;
        use tenta_device::plugin::repr::RefusalReasonRepr;
        let waits = encode_reservation_refusal(4_096, (256, 40, Some(1 << 30)), Some(600));
        assert!(
            matches!(waits, AmdPluginRefusal::EncodeRoomShort(_)),
            "{waits:?}"
        );
        assert_eq!(waits.status(), Status::BUSY);
        let record = super::super::reason::record_of(&waits).expect("a reason");
        assert_eq!(record.code, RefusalReasonRepr::MEMORY);
        let detail = String::from_utf8_lossy(&record.detail[..record.detail_len as usize]);
        assert!(
            detail.starts_with("the encode word waits: the one byte budget cannot back"),
            "{waits}"
        );
        // the exact shortfall in bytes, last, for the host to spill (`bytes_short=<N>`)
        assert!(detail.ends_with(" bytes_short=1073741824"), "{detail}");
        let never = encode_reservation_refusal(16_384, (1_024, 40, Some(1 << 30)), Some(600));
        assert!(
            matches!(never, AmdPluginRefusal::EncodeRefused(_)),
            "{never:?}"
        );
        assert_eq!(never.status(), Status::INVALID);
        assert_eq!(
            super::super::reason::record_of(&never).map(|record| record.code),
            Some(RefusalReasonRepr::MEMORY)
        );
        let cut = encode_reservation_refusal(4_096, (256, 40, None), None);
        assert_eq!(cut.status(), Status::INVALID);
    }

    /// **A workspace serves the window it was cut for, and a bidirectional encoder's one pass of
    /// it** (TF-P02-079 review MEDIUM-1): the served window `capacity` reports is the encode
    /// word's own bound, so a host's advertised window, its length check and the word agree.
    ///
    /// **Mutation caught:** the capacity reporting the policy's window again (the census), the
    /// pass ignored, or a window of zero read as a bound of zero.
    #[test]
    fn a_workspace_serves_its_window_and_a_bidirectional_encoder_one_pass_of_it() {
        assert_eq!(encode_window_of(Some(256), 4_096), 256);
        assert_eq!(encode_window_of(Some(256), 100), 100);
        assert_eq!(encode_window_of(Some(256), 0), 256);
        assert_eq!(encode_window_of(None, 4_096), 4_096);
        assert_eq!(encode_window_of(None, 0), 0);
        let source = include_str!("resident.rs");
        let capacity = source
            .split_once("    pub fn capacity(&self) -> WorkspaceCapacityRepr {")
            .expect("`capacity` is in this file")
            .1
            .split_once("\n    }\n")
            .expect("`capacity` ends")
            .0;
        assert!(capacity.contains("served_window: self.encode_window(),"));
    }

    fn a_hash(value: u8) -> ContentHash {
        ContentHash::new(
            SchemaId::of_source("tentaforge-model-source").expect("a schema"),
            [value; 32],
        )
    }

    /// The hash `write_chunk` verifies a chunk against, over the chunk's own bytes.
    fn chunk_hash(bytes: &[u8]) -> ContentHashRepr {
        let mut schema_name = [0_u8; ContentHashRepr::SCHEMA_NAME_CAPACITY];
        for (slot, byte) in schema_name.iter_mut().zip(CHUNK_HASH_DOMAIN.as_bytes()) {
            *slot = *byte;
        }
        ContentHashRepr {
            digest: Sha256::digest(bytes).into(),
            schema_name,
            schema_version: 1,
            schema_name_len: CHUNK_HASH_DOMAIN.len() as u32,
        }
    }

    fn a_manifest() -> ExecutionManifest {
        ExecutionManifest {
            profile: tenta_execution_artifact::ProfileDescriptor {
                name: "amd-mixed-native".to_owned(),
                version: 1,
                body_hash: a_hash(2),
                schema_ref: a_hash(3),
            },
            model_snapshot_hash: a_hash(4),
            binding_schema_id: "tentaforge-binding".to_owned(),
            binding_schema_version: 1,
            binding_schema_hash: a_hash(5),
            schedule_class: 1,
            schedule_hash: a_hash(6),
            spans: Vec::new(),
            tensors: Vec::new(),
            sections: Vec::new(),
            regions: Vec::new(),
        }
    }

    fn a_snapshot() -> ModelSnapshotRepr {
        let hash = |value: u8| ContentHashRepr::of(&a_hash(value)).expect("a wire hash");
        ModelSnapshotRepr {
            struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
            source_artifact_hash: hash(1),
            source_artifact_length: 1_024,
            profile: ProfileRefRepr::new("amd-mixed-native", 1, hash(2), hash(3))
                .expect("a profile"),
            shape_hash: hash(4),
            shape: ModelShapeRepr {
                struct_size: std::mem::size_of::<ModelShapeRepr>(),
                layers: 1,
                hidden: 256,
                feed_forward: 512,
                query_heads: 4,
                kv_heads: 2,
                head_dim: 64,
                kv_elements: 128,
                rotary_dim: 64,
                rope_base_bits: 10_000.0_f32.to_bits(),
                epsilon_bits: 1e-5_f32.to_bits(),
                context: 512,
                vocabulary: 8,
                recurrence_present: 0,
                recurrence_reserved: 0,
                gdp: [0; 4],
                recurrence_state: 0,
                recurrence_key_heads: 0,
                recurrence_value_heads: 0,
                recurrence_conv_kernel: 0,
                recurrence_full_attention_interval: 0,
                moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
                stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
                kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
                suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
            },
            pinned_model_hash: hash(5),
            pinned_processors_hash: hash(6),
            pinned_configuration_hash: hash(7),
            snapshot_hash: hash(8),
        }
    }

    fn a_policy() -> WorkspacePolicyRepr {
        WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: WorkspacePolicyRepr::POOL_POSITIONS,
            pool_reserved: 0,
            pool_value: 64,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_WHOLE,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 1,
            seats_reserved: 0,
            selected_context: 64,
            prefill_chunk_tokens: 32,
        }
    }

    /// **Each cut asks its own class's shape before it opens anything, and a refusal it builds is
    /// the load's** (TF-P02-077 second review, LOW 2). A source census over the production half of
    /// this file: in the class-0 arm `admit_shape(0, …)` precedes the dense engine's construction,
    /// in the class-1 arm `admit_shape(1, …)` precedes the mixed cut, and both cuts' errors cross
    /// through `load_refusal`, never straight through `device_refusal`. Driving the cut itself needs
    /// a card; the shape rules are `placement`'s tests and the error mapping is
    /// `an_engine_refusal_is_the_loads_and_a_driver_error_the_devices`.
    ///
    /// **Mutation.** Drop either cut-time `admit_shape`, swap their classes, or map a cut's error
    /// through `device_refusal` again: this fails.
    #[test]
    fn each_cut_asks_its_own_class_before_it_opens_anything() {
        let source = include_str!("resident.rs");
        let production = source
            .split("#[cfg(test)]\nmod tests")
            .next()
            .expect("production");
        let arm = |start: &str, end: &str| -> String {
            let from = production.find(start).expect(start);
            let rest = &production[from..];
            rest[..rest.find(end).expect(end)].to_owned()
        };
        let dense = arm(
            "            0 => {\n                let plan = plan::dense_plan(",
            "            1 => {",
        );
        let mixed = arm(
            "            1 => {\n                let plan = plan::mixed_plan(",
            "            other => {",
        );
        for (name, body, check, cut) in [
            (
                "dense",
                &dense,
                "admit_shape(0, &metadata.shape)?;",
                "NativePrefillEngine::with_pooled_cache_staged(",
            ),
            (
                "mixed",
                &mixed,
                "admit_shape(1, &metadata.shape)?;",
                "plan::mixed_cut(",
            ),
        ] {
            let checked = body
                .find(check)
                .unwrap_or_else(|| panic!("{name}: {check}"));
            let opened = body.find(cut).unwrap_or_else(|| panic!("{name}: {cut}"));
            assert!(checked < opened, "{name}: the shape is asked after the cut");
            assert!(
                body.contains(".map_err(|error| load_refusal(&error))?;")
                    && !body.contains("device_refusal"),
                "{name}: the cut's errors cross through load_refusal"
            );
        }
        // The weights writes and the seal cross the same way.
        for (start, end) in [
            ("    fn place_weights(", "    pub fn seal("),
            ("    pub fn seal(", "\n    }\n}"),
        ] {
            let body = arm(start, end);
            assert!(
                body.contains("load_refusal(&error)") && !body.contains("device_refusal"),
                "{start}: an engine's refusal crosses through load_refusal"
            );
        }
    }

    /// **Only an engine-built refusal moved nothing** (multi-GPU E1 review, M1). A driver's
    /// `EINVAL`, `EBUSY` or `EAGAIN` reads as `InvalidInput`, `ResourceBusy` or `WouldBlock` too,
    /// but it carries an OS error and may have come part way through a submission, so a spanned
    /// model fences on it; and an error a word re-kinds as [`moved`] never reads as a refusal.
    ///
    /// **Mutation.** Drop the `raw_os_error` condition, or let `moved` keep the kind: this fails.
    #[test]
    fn only_an_engine_built_refusal_counts_as_having_moved_nothing() {
        for kind in [
            io::ErrorKind::InvalidInput,
            io::ErrorKind::Unsupported,
            io::ErrorKind::ResourceBusy,
            io::ErrorKind::WouldBlock,
            io::ErrorKind::InvalidData,
        ] {
            let built = io::Error::new(kind, "the engine refused");
            assert!(refused_before_moving(&built), "{kind:?}");
            assert!(
                !refused_before_moving(&moved(io::Error::new(kind, "x"))),
                "{kind:?}"
            );
        }
        for errno in [22, 16, 11, 5, 12] {
            let driver = io::Error::from_raw_os_error(errno);
            assert!(
                !refused_before_moving(&driver),
                "errno {errno} ({:?}) is a driver's answer, not a refusal",
                driver.kind()
            );
        }
        assert!(!refused_before_moving(&io::Error::other("a fault")));
    }

    /// **A spanned commit admits on every stage before any moves** (M1). A source census of
    /// `commit_verified`'s spanned branch: every stage's `admit_commit_on` runs before
    /// `through_stages`, and the word's errors cross as [`moved`], so a stage-0 error after its
    /// first truncation fences instead of reading as a refusal.
    ///
    /// **Mutation.** Admit inside the stage loop, drop the `moved` mapping, or commit a pair before
    /// it admits: this fails.
    #[test]
    fn a_spanned_commit_is_admitted_on_every_stage_before_any_moves() {
        let source = include_str!("resident.rs");
        let production = source
            .split("#[cfg(test)]\nmod tests")
            .next()
            .expect("production");
        let body = production
            .split_once("    pub fn commit_verified(")
            .expect("commit_verified")
            .1;
        let body = &body[..body.find("        } else {").expect("the spanned branch")];
        let admitted = body
            .find("admit_commit_on(engine, &planned)")
            .expect("every stage admits");
        let chain = body
            .find("std::iter::once(&self.engine).chain(self.stages.iter())")
            .expect("over every stage");
        let ran = body.find("self.through_stages(").expect("the stages run");
        assert!(chain < admitted && admitted < ran);
        assert!(body[ran..].contains(".map_err(moved)"));
        // a tensor-parallel pair commits both cards at once, after the same admission, and its
        // word's errors cross as `moved` too (TF-P02-095 S9)
        let paired = body.find("self.tensor_commit(").expect("the pair commits");
        assert!(admitted < paired);
        let tensor = include_str!("tensor.rs");
        let commit = tensor
            .split_once("    pub(super) fn tensor_commit(")
            .expect("tensor_commit")
            .1;
        let commit = &commit[..commit.find("\n    }\n").expect("its end")];
        assert!(commit.contains(".map_err(super::resident::moved)"));
    }

    /// **A refused span changes nothing** (multi-GPU E1 review, M2). Every rule `admit_span`
    /// holds is refused on the device records' `gpu_id`s, leaving the session without a span and
    /// unpoisoned; a legal span is admitted. The load is begun on `gpu_id` 2.
    ///
    /// **Mutation.** Drop any rule, or compare a card other than the first to the loading card:
    /// this fails.
    #[test]
    fn a_refused_span_changes_nothing() {
        let load = a_load(WeightsDestination::Unplanned);
        for (why, stages) in [
            ("one stage", vec![(2_u64, 4_u32)]),
            (
                "thirty-three stages",
                (0..33).map(|i| (2 + i, 1 + i as u32)).collect(),
            ),
            ("ends not increasing", vec![(2, 4), (3, 4)]),
            ("ends decreasing", vec![(2, 4), (3, 2)]),
            ("an empty first stage", vec![(2, 0), (3, 4)]),
            ("one card twice", vec![(2, 2), (3, 4), (2, 6)]),
            ("the first stage elsewhere", vec![(3, 2), (2, 4)]),
        ] {
            let refusal = load.admit_span(&stages).expect_err(why);
            assert!(
                matches!(refusal, AmdPluginRefusal::SpanRefused(_)),
                "{why}: {refusal}"
            );
            assert!(load.span.is_empty() && !load.poisoned, "{why}");
        }
        load.admit_span(&[(2, 20), (3, 40)]).expect("a legal span");
        // ABI 24: nine to thirty-two stages are a legal span
        let nine: Vec<(u64, u32)> = (0..9).map(|i| (2 + i, 1 + i as u32)).collect();
        load.admit_span(&nine).expect("nine stages");

        let mut tiered = a_load(WeightsDestination::Unplanned);
        tiered.tiers =
            Some(WeightTiersRepr::with_disk(1 << 30, 1 << 30, "/tmp").expect("legal tiers"));
        assert!(matches!(
            tiered.admit_span(&[(2, 20), (3, 40)]),
            Err(AmdPluginRefusal::SpanRefused(_))
        ));
        let mut written = a_load(WeightsDestination::Unplanned);
        written.metadata.bytes.push(0);
        assert!(matches!(
            written.admit_span(&[(2, 20), (3, 40)]),
            Err(AmdPluginRefusal::SpanRefused(_))
        ));
        let mut poisoned = a_load(WeightsDestination::Unplanned);
        poisoned.poisoned = true;
        assert!(matches!(
            poisoned.admit_span(&[(2, 20), (3, 40)]),
            Err(AmdPluginRefusal::ModelLoadPoisoned)
        ));
    }

    /// **`span_model` checks everything before it opens a card** (M2): a source census of the
    /// executor word. The session's `admit_span` runs before the first context is opened, the
    /// opening never caches (`context_uncached`), and what it opened is cached only after
    /// `set_span` recorded the span.
    ///
    /// **Mutation.** Resolve contexts through `context_for` in the stage loop again, or cache
    /// before `set_span`: this fails.
    #[test]
    fn span_model_checks_everything_before_it_opens_a_card() {
        let executor = include_str!("executor.rs");
        let body = executor
            .split_once("    pub fn span_model(")
            .expect("span_model")
            .1;
        let body = &body[..body.find("\n    }\n").expect("its end")];
        assert!(
            !body.contains("context_for("),
            "span_model opens through the cache"
        );
        let admitted = body.find(".admit_span(&named)?;").expect("admit_span");
        let opened = body.find("self.context_uncached(").expect("the opening");
        let recorded = body.find(".set_span(resolved)?;").expect("set_span");
        let cached = body
            .find("self.peer_contexts.extend(opened_here);")
            .expect("the caching");
        assert!(admitted < opened && opened < recorded && recorded < cached);
        assert!(body[..admitted].contains("device_physical(stage.device)"));
    }

    /// **A refused selection is told from every other error** (multi-GPU E1 review, LOW): the
    /// guard's refusal carries [`crate::kernels::chunk::SelectionUnconfirmed`], with the kind and
    /// message it always had, so a spanned model's last stage answers it as the word's ordinary
    /// refusal instead of fencing; any other `InvalidData` is not it. And `through_stages` exempts it
    /// on the last stage alone.
    ///
    /// **Mutation.** Build the guard's error as a plain message again, or exempt it on any stage:
    /// this fails.
    #[test]
    fn a_refused_selection_is_told_from_every_other_error() {
        use crate::kernels::chunk::{SelectionUnconfirmed, confirm_selection};
        for (selected, row) in [(9_u32, vec![1.0_f32, 2.0]), (0, vec![1.0, 2.0])] {
            let error = confirm_selection(selected, &row).expect_err("refused");
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(SelectionUnconfirmed::is(&error), "{error}");
            assert!(error.to_string().starts_with("the selection named token"));
        }
        confirm_selection(1, &[1.0, 2.0]).expect("the maximum");
        assert!(!SelectionUnconfirmed::is(&io::Error::new(
            io::ErrorKind::InvalidData,
            "another refusal"
        )));
        let source = include_str!("resident.rs");
        let body = source
            .split_once("    fn through_stages<T>(")
            .expect("through_stages")
            .1;
        let body = &body[..body.find("\n    }\n").expect("its end")];
        assert!(body.contains(
            "if index + 1 == self.stages.len()\n                        && crate::kernels::chunk::SelectionUnconfirmed::is(&error) =>"
        ));
    }

    /// **An ordinary load cuts no stage** (multi-GPU E1 review, H1): a load on the primary card
    /// that declared no span answers no stage range at any layer count, so both class arms take
    /// the unstaged engine — the disk tier's `stream_setup`, the encoders' bidirectional and Gemma
    /// cuts — exactly as on main, and no seam is allocated.
    ///
    /// **Mutation.** Answer one whole-model stage for an unspanned load again: this fails.
    ///
    /// **And an emulated one cuts its ranks** (S24-E): `N` rank engines on its one card, every
    /// layer on each, never without the card; an emulated load takes no disk tier.
    #[test]
    fn an_emulated_load_cuts_its_ranks_on_its_card_and_takes_no_tier() {
        assert_eq!(emulated_stages(&7_u32, 2, 64), [(7, 0..64), (7, 0..64)]);
        assert_eq!(emulated_stages(&7_u32, 3, 1).len(), 3);
        let mut load = a_load(WeightsDestination::Unplanned);
        load.emulated = Some(2);
        assert!(
            load.stage_ranges(64).is_err(),
            "an emulated group without its card"
        );
        let tiers = WeightTiersRepr::host_only(1 << 30);
        let refusal = load
            .set_tiers(&tiers)
            .expect_err("an emulated load streams nothing");
        assert!(
            refusal.to_string().contains("spanned or emulated"),
            "{refusal}"
        );
        assert!(load.tiers.is_none(), "a refusal changes nothing");
    }

    #[test]
    fn an_unspanned_load_on_the_primary_card_cuts_no_stage() {
        for layers in [1_usize, 24, 32, 40, 64] {
            let mut load = a_load(WeightsDestination::Unplanned);
            let stages = load
                .stage_ranges(layers)
                .unwrap_or_else(|refusal| panic!("{layers} layers: {refusal}"));
            assert!(
                stages.is_empty(),
                "{layers} layers: an unspanned load cut a stage"
            );
            assert!(!load.poisoned);
        }
    }

    /// **The unstaged path is the one main ran, and the seam belongs to a stage alone** (H1). A
    /// source census: in both class arms the stage cut is reached only through a non-empty
    /// `stage_ranges` answer, before `stream_setup` and the unstaged constructor; the unstaged
    /// constructors forward no stage; the only seam allocation is `StagePort::open`, reached only
    /// from a `Some(cut)`; and `begin_model_load` holds every load to the card its device names.
    ///
    /// **Mutation.** Run the stage cut for an empty answer, forward a stage from `with_pooled_cache`
    /// or `mixed_cut`, open a seam outside a stage, or let the load door open a card other than
    /// its device's: this fails.
    #[test]
    fn an_unspanned_load_takes_the_unstaged_path_and_allocates_no_seam() {
        let source = include_str!("resident.rs");
        let production = source
            .split("#[cfg(test)]\nmod tests")
            .next()
            .expect("production");
        let arm = |start: &str, end: &str| -> String {
            let from = production.find(start).expect(start);
            let rest = &production[from..];
            rest[..rest.find(end).expect(end)].to_owned()
        };
        for (name, body, staged, unstaged) in [
            (
                "dense",
                arm(
                    "            0 => {\n                let plan = plan::dense_plan(",
                    "            1 => {",
                ),
                "return self.cut_dense_stages(",
                "NativePrefillEngine::with_pooled_cache_staged(",
            ),
            (
                "mixed",
                arm(
                    "            1 => {\n                let plan = plan::mixed_plan(",
                    "            other => {",
                ),
                "return self.cut_mixed_stages(",
                "plan::mixed_cut(",
            ),
        ] {
            let guard = body
                .find("if !stages.is_empty() {")
                .unwrap_or_else(|| panic!("{name}: the stage guard"));
            let cut = body
                .find(staged)
                .unwrap_or_else(|| panic!("{name}: {staged}"));
            let stream = body
                .find("self.stream_setup(")
                .unwrap_or_else(|| panic!("{name}: stream_setup"));
            let engine = body
                .find(unstaged)
                .unwrap_or_else(|| panic!("{name}: {unstaged}"));
            assert!(
                guard < cut && cut < stream && stream < engine,
                "{name}: order"
            );
            // the unstaged cut forwards no stage, only the load's own card (ADR-0061 P1)
            let call = &body[engine..];
            let call = &call[..call.find(".map_err(").expect("the cut's end")];
            assert!(
                (call.trim_end().ends_with("self.card.clone(),\n                )")
                    || call
                        .trim_end()
                        .ends_with("self.card.clone(),\n                    budget,\n                    cache,\n                )")
                    || call.trim_end().ends_with(
                        "self.card.clone(),\n                    self.pool_mode(),\n                )"
                    ))
                    && !call.contains("StageCut"),
                "{name}: the unstaged cut forwards a stage"
            );
            if name == "dense" {
                assert!(
                    call.contains("streaming,\n                    None,\n                    self.card.clone(),"),
                    "dense: the unstaged cut forwards a stage"
                );
            }
        }
        // that an unspanned load answers no stage is held by behaviour, in
        // `an_unspanned_load_on_the_primary_card_cuts_no_stage`

        let chunk = include_str!("../kernels/chunk.rs");
        let forward = chunk
            .split_once("    ) -> io::Result<Self> {\n        Self::with_pooled_cache_staged(")
            .expect("with_pooled_cache forwards")
            .1;
        let forward = &forward[..forward.find(")\n    }").expect("the forward's end")];
        assert!(
            forward.trim_end().ends_with(
                "None,\n            None,\n            None,\n            \
                 crate::kernels::catalogue::CacheStreams::HALF,"
            ),
            "with_pooled_cache forwards no stage"
        );
        let plan = include_str!("../kernels/plan.rs");
        let mixed = plan.split_once("pub fn mixed_cut(").expect("mixed_cut").1;
        let mixed = &mixed[..mixed.find("pub fn mixed_cut_staged(").expect("staged")];
        assert!(
            mixed.contains(
                "        streaming,\n        None,\n        precision,\n        card,\n        pool_mode,\n        plan.stream.clone(),\n    )"
            ),
            "mixed_cut forwards no stage"
        );
        for (file, text) in [
            ("chunk.rs", chunk),
            ("schedule.rs", include_str!("../kernels/schedule.rs")),
        ] {
            let opens = text.matches("StagePort::open(").count();
            let guarded = text.matches("Some(cut) => Some(").count();
            assert!(opens >= 1, "{file}: the seam opens in a stage");
            assert_eq!(
                text.matches("Some(cut) => Some(super::stage::StagePort::open(")
                    .count()
                    + text
                        .matches("Some(cut) => Some(crate::kernels::stage::StagePort::open(")
                        .count(),
                opens,
                "{file}: every seam opens from a stage's cut ({guarded} guarded arms)"
            );
        }

        let executor = include_str!("executor.rs");
        let begin = executor
            .split_once("    pub fn begin_model_load(")
            .expect("begin_model_load")
            .1;
        let begin = &begin[..begin.find("\n    }\n").expect("its end")];
        // **A load begins on the card its device names** (ADR-0061 P1): the primary context when
        // the record names that card, the other card's otherwise, and the record held to the
        // context the load allocates through, which the session keeps.
        assert!(
            begin.contains("let primary = self.context()?.clone();")
                && begin.contains(
                    "let card = if asked == u64::from(primary.gpu_id()) {\n            primary\n        } else {\n            self.context_for(asked)?\n        };"
                )
                && begin.contains("Self::admit_model_card(asked, u64::from(card.gpu_id()), &card.profile().bdf)?;")
                && begin.contains("pending.card = Some(card.clone());"),
            "a load is held to the card its device names"
        );
        assert_eq!(begin.matches("context_for(").count(), 1);
        // the manifest is read before any card is opened
        assert!(
            begin.find("PendingLoad::begin(").expect("the manifest")
                < begin.find("context_for(").expect("the card"),
            "the door opens a card before it reads the manifest"
        );
    }

    /// One stage's ledger: what its engine placed (`weights_on_card`, `weights_in_host`, `cache`)
    /// and what it read off its card (free 100 before, 40 now; 60 resident on the card, 20 in host
    /// memory; 60 live and one blocking queue in the card's retention owner).
    fn a_stage_ledger(
        weights_on_card: u64,
        weights_in_host: u64,
        cache: u64,
    ) -> PlacementLedgerRepr {
        PlacementLedgerRepr {
            struct_size: std::mem::size_of::<PlacementLedgerRepr>(),
            card_before: 100,
            card_now: 40,
            weights: weights_on_card + weights_in_host,
            weights_on_card,
            weights_in_host,
            cache,
            cache_on_card: cache,
            cache_in_host: 0,
            working: 0,
            host: 20,
            on_card_total: 60,
            card_says: 60,
            unaccounted: 0,
            consistent: 1,
            reserved: 0,
            live_card: 60,
            live_host: 20,
            parked_card: 0,
            parked_host: 0,
            parked_units: 0,
            quarantined_card: 0,
            quarantined_host: 0,
            quarantined_units: 0,
            kernel_owned_card: 0,
            kernel_owned_host: 0,
            retired_units: 3,
            blocking_queues: 1,
            queue_create_failures: 0,
            unrung_destroy_failures: 0,
            frozen_queues: 0,
            queue_quarantine_kind: PlacementLedgerRepr::QUARANTINE_NONE,
            queue_quarantine_errno: 0,
            freeze_kind: PlacementLedgerRepr::FREEZE_NONE,
            freeze_errno: 0,
            freeze_phase: 0,
            freeze_reserved: 0,
        }
    }

    /// **A spanned model's ledger counts each card once** (S24-E review M1): two rank engines on one
    /// card share its context, so the card's figures — free before and now, the resident ledger,
    /// the retention owner — are read twice and must be taken once, while what each engine placed
    /// is summed. Two stages on two cards sum everything, as a real span always did.
    ///
    /// **Mutation caught:** the card-wide figures summed over every stage (an emulated pair reports
    /// its card twice: 200 before, 120 on it, `card_says` 120), or the per-engine figures taken
    /// once a card (rank 1's host arena disappears).
    #[test]
    fn a_spanned_ledger_counts_each_card_once() {
        let one_card =
            fold_stage_ledgers(&[(7, a_stage_ledger(10, 0, 5)), (7, a_stage_ledger(0, 10, 5))])
                .expect("two stages");
        assert_eq!(
            (one_card.card_before, one_card.card_now, one_card.card_says),
            (100, 40, 60)
        );
        assert_eq!((one_card.on_card_total, one_card.host), (60, 20));
        assert_eq!((one_card.live_card, one_card.live_host), (60, 20));
        assert_eq!((one_card.retired_units, one_card.blocking_queues), (3, 1));
        assert_eq!(
            (
                one_card.weights,
                one_card.weights_on_card,
                one_card.weights_in_host
            ),
            (20, 10, 10)
        );
        assert_eq!((one_card.cache, one_card.cache_on_card), (10, 10));
        assert_eq!(
            one_card.working, 40,
            "the card's total less what the engines named on it"
        );
        assert_eq!(one_card.unaccounted, 0);
        assert_eq!(one_card.consistent, 1);
        let two_cards =
            fold_stage_ledgers(&[(7, a_stage_ledger(10, 0, 5)), (9, a_stage_ledger(10, 0, 5))])
                .expect("two stages");
        assert_eq!(
            (
                two_cards.card_before,
                two_cards.card_now,
                two_cards.on_card_total
            ),
            (200, 80, 120)
        );
        assert_eq!((two_cards.host, two_cards.blocking_queues), (40, 2));
        assert_eq!((two_cards.weights_on_card, two_cards.working), (20, 90));
        assert!(fold_stage_ledgers(&[]).is_none());
    }

    /// **A rank's cut is held to the manifest's shards** (ADR-0049 slice S24-4): the window the
    /// cut narrowed to the ranges the residency rule names for the manifest's own tensors is
    /// admitted; a cut that kept its stage whole, or kept a range the manifest does not name, is
    /// refused by name before any weight byte is placed.
    ///
    /// **Mutation caught:** the comparison dropped (a load charged one figure and holding another),
    /// or made against the stage's window rather than the rank's.
    #[test]
    fn a_ranks_cut_is_held_to_the_manifests_shards() {
        let plan = a_mixed_plan();
        let mut manifest = a_manifest();
        let mut offset = 0_u64;
        // one layer's feed-forward of two 256-row units, MXFP4 at 136 bytes a 256-column step
        for (role, columns, rows) in [
            ("ffn_gate", 256, 512),
            ("ffn_up", 256, 512),
            ("ffn_down", 512, 256),
        ] {
            let length = rows * (columns / 256) * 136;
            manifest
                .tensors
                .push(tenta_execution_artifact::ManifestTensorDescriptor {
                    role: 0,
                    name: format!("blk.0.{role}.weight"),
                    dimensions: vec![columns, rows],
                    encoding: tenta_core_types::encoding_code::MXFP4_RESIDENT,
                    span: COMPONENT_WEIGHTS,
                    offset,
                    length,
                    alignment: 256,
                    chunks: Vec::new(),
                    hash: a_hash(9),
                    provenance: String::new(),
                });
            offset += length;
        }
        let arena = offset + 4_096;
        let stage =
            crate::kernels::tiers::StageWindow::of(&[0, offset], 0..1, arena).expect("the stage");
        let model = tenta_tensor_parallel::residency::ShardModel::of_manifest(
            &manifest,
            &shard_facts(&plan),
        )
        .expect("the manifest's shards");
        for rank in 0..2 {
            let group = crate::kernels::group::TensorRank::new(rank, 2).expect("a pair");
            let named = model
                .rank_ranges(&[(0, arena)], rank, 2, false)
                .expect("the ranges");
            let held = stage.narrowed(&named).expect("inside the stage");
            assert!(
                admit_shards(
                    &manifest,
                    shard_facts(&plan),
                    &stage,
                    &held,
                    group,
                    tenta_tensor_parallel::residency::AttentionCut::Whole
                )
                .is_ok()
            );
            assert_eq!(held.bytes(), arena - offset / 2);
            let refusal = admit_shards(
                &manifest,
                shard_facts(&plan),
                &stage,
                &stage,
                group,
                tenta_tensor_parallel::residency::AttentionCut::Whole,
            )
            .expect_err("a whole stage");
            assert!(
                refusal.to_string().contains("not the manifest's tensors"),
                "{refusal}"
            );
            let mut other = named.clone();
            other.pop();
            let short = stage.narrowed(&other).expect("inside the stage");
            assert!(
                admit_shards(
                    &manifest,
                    shard_facts(&plan),
                    &stage,
                    &short,
                    group,
                    tenta_tensor_parallel::residency::AttentionCut::Whole
                )
                .is_err()
            );
        }
    }

    /// **An emulated rank reserves its declared pool's blocks of every cached layer**, at the
    /// placement words' figure a block (S24-4: a later rank on a card leaves the pools of every
    /// rank there before it places its shards): twice the positions are twice the blocks, the
    /// slack once, a whole cache is every seat's window, and a rank that caches its key heads
    /// alone — the cut's own decision, `tensor_cache_split`, which a Qwen 3.8 group of two to four
    /// over a half-precision cache makes (ADR-0049 S24-7) — reserves its share: half on a pair,
    /// `1, 1, 2` quarters over three cards, a quarter each over four, the whole past four.
    ///
    /// **Mutation caught:** the blocks counted by the window rather than the pool, the slack
    /// counted a block, the share dropped, or every rank given the busiest rank's share.
    #[test]
    fn an_emulated_rank_reserves_its_declared_pool() {
        use tenta_device::plugin::repr::KvBlockBytesRepr as Kv;
        let mut load = a_load(WeightsDestination::Unplanned);
        load.emulated = Some(2);
        // Qwen 3.8 27B's hybrid shape: 16 cached layers of 4 key heads of 256
        let shape = &mut load.snapshot.shape;
        (shape.layers, shape.hidden, shape.feed_forward) = (64, 5_120, 17_408);
        (
            shape.query_heads,
            shape.kv_heads,
            shape.head_dim,
            shape.kv_elements,
        ) = (24, 4, 256, 1_024);
        (shape.vocabulary, shape.rotary_dim, shape.context) = (248_320, 64, 262_144);
        shape.recurrence_present = 1;
        (
            shape.recurrence_state,
            shape.recurrence_key_heads,
            shape.recurrence_value_heads,
        ) = (128, 16, 48);
        (
            shape.recurrence_conv_kernel,
            shape.recurrence_full_attention_interval,
        ) = (4, 4);
        let block = super::super::placement::kv_block_bytes(
            &load.snapshot.shape,
            Kv::ENCODING_FP16,
            Kv::ENCODING_FP16,
        )
        .expect("a block");
        assert_eq!(block.cache_layers, 16);
        let per_block =
            (block.key_bytes_per_block + block.value_bytes_per_block) * block.cache_layers;
        let slack = (block.key_slack_bytes + block.value_slack_bytes) * block.cache_layers;
        load.policy.pool_value = 64;
        assert_eq!(
            load.emulated_pool_bytes(0, 2, false).unwrap(),
            4 * per_block + slack
        );
        load.policy.pool_value = 128;
        assert_eq!(
            load.emulated_pool_bytes(0, 2, false).unwrap(),
            8 * per_block + slack
        );
        let model_shape = super::super::placement::shape_of(&load.snapshot.shape).expect("a shape");
        let split = |ranks| {
            crate::kernels::schedule::tensor_cache_split(
                &model_shape,
                crate::kernels::schedule::AttentionForm {
                    bidirectional: false,
                    head_norms: true,
                    rope_table: None,
                },
                load.precision.cache,
                ranks,
            )
            .expect("the cut's decision")
        };
        let whole = 8 * per_block + slack;
        assert_eq!(whole % 4, 0);
        for (ranks, quarters) in [
            (2, vec![2_u64, 2]),
            (3, vec![1, 1, 2]),
            (4, vec![1, 1, 1, 1]),
        ] {
            assert!(split(ranks), "{ranks}");
            for (rank, quarters) in quarters.iter().enumerate() {
                assert_eq!(
                    load.emulated_pool_bytes(rank, ranks, split(ranks)).unwrap(),
                    whole / 4 * quarters,
                    "rank {rank} of {ranks}"
                );
            }
        }
        // **past the key heads the grid** (ADR-0049 S24-8): a card holds its slice's blocks of the
        // seat's eight at the slice's ceiling (`ceil(8 / slices)`, review M1: the floor cut left
        // the seat's first slice short) of its key-head group's row, and the slack block: five
        // cards two blocks of every key head, six three of two, eight four blocks of one key head
        for (ranks, blocks, key_heads) in [(5, 2_u64, 4_u64), (6, 3, 2), (8, 4, 1)] {
            assert!(split(ranks), "{ranks}");
            for rank in 0..ranks {
                assert_eq!(
                    load.emulated_pool_bytes(rank, ranks, split(ranks)).unwrap(),
                    (blocks * per_block + slack).div_ceil(4) * key_heads,
                    "rank {rank} of {ranks}"
                );
            }
        }
        load.policy.pool_kind = WorkspacePolicyRepr::POOL_WHOLE;
        load.policy.seats = 2;
        assert_eq!(
            load.emulated_pool_bytes(0, 2, false).unwrap(),
            8 * per_block + slack
        );
    }

    /// **An emulated dense rank reserves its share of the key heads' pool** (ADR-0049 S24-7b): the
    /// dense engine's cut splits Bielik 7B's eight key heads over every group of two to eight cards
    /// (`chunk::dense_cache_split`), so each rank reserves its eighths of the whole pool — `4, 4`,
    /// `2, 3, 3`, two each, `1, 2, 1, 2, 2`, one each — and a narrow cache keeps the whole.
    ///
    /// **Mutation caught:** the dense cut's decision ignored (every rank would reserve the whole
    /// pool, the S24-5 rule), or a rank reserving another's share.
    #[test]
    fn an_emulated_dense_rank_reserves_its_share_of_the_pool() {
        let mut load = a_load(WeightsDestination::Unplanned);
        load.emulated = Some(2);
        // Bielik 7B v3's dense shape: 40 cached layers of 8 key heads of 128
        let shape = &mut load.snapshot.shape;
        (shape.layers, shape.hidden, shape.feed_forward) = (40, 4_096, 11_264);
        (
            shape.query_heads,
            shape.kv_heads,
            shape.head_dim,
            shape.kv_elements,
        ) = (32, 8, 128, 1_024);
        (shape.vocabulary, shape.rotary_dim, shape.context) = (32_128, 128, 32_768);
        shape.recurrence_present = 0;
        load.policy.pool_value = 128;
        let whole = load.emulated_pool_bytes(0, 2, false).unwrap();
        assert_eq!(whole % 8, 0);
        let model_shape = super::super::placement::shape_of(&load.snapshot.shape).expect("a shape");
        let facts = crate::kernels::chunk::dense_facts(
            model_shape.layers,
            model_shape.query_heads,
            model_shape.kv_layout,
        );
        for (ranks, eighths) in [
            (2, vec![4_u64, 4]),
            (3, vec![2, 3, 3]),
            (4, vec![2; 4]),
            (5, vec![1, 2, 1, 2, 2]),
            (8, vec![1; 8]),
        ] {
            let split = crate::kernels::chunk::dense_cache_split(&facts, ranks, false);
            assert!(split, "{ranks}");
            assert!(!crate::kernels::chunk::dense_cache_split(
                &facts, ranks, true
            ));
            for (rank, eighths) in eighths.iter().enumerate() {
                assert_eq!(
                    load.emulated_pool_bytes(rank, ranks, split).unwrap(),
                    whole / 8 * eighths,
                    "rank {rank} of {ranks}"
                );
            }
        }
        assert!(!crate::kernels::chunk::dense_cache_split(&facts, 9, false));
    }

    /// **The ranks after the first on a card are the ones an emulated load's host check bounds**
    /// (emulated ranks, S24-E; every rank places its weights as asked since S24-4), and a real
    /// pair has none.
    ///
    /// **Mutation caught:** the test over every rank rather than the earlier ones (the first rank on
    /// a card would be counted), or a later rank on the same card left out.
    #[test]
    fn the_later_ranks_on_a_card_are_the_ones_host_memory_may_take() {
        assert!(later_ranks_on_a_card(&[7, 9]).is_empty(), "a real pair");
        assert_eq!(later_ranks_on_a_card(&[7, 7]), [1]);
        assert_eq!(later_ranks_on_a_card(&[7, 7, 9, 9]), [1, 3]);
        assert_eq!(later_ranks_on_a_card(&[7, 9, 7, 9]), [2, 3]);
        assert_eq!(later_ranks_on_a_card(&[7; 4]), [1, 2, 3]);
    }

    /// **An emulated group takes a declared pool and the group sizes a real group takes** (S24-E):
    /// a fitted pool is refused by name, and either engine's group of 2 to 8 ranks is admitted
    /// (their rank-tree sums, ADR-0049 slices S24-5 and S24-6).
    #[test]
    fn an_emulated_group_takes_a_declared_pool_and_a_pair() {
        use crate::kernels::chunk::KvPoolSize;
        for pool in [KvPoolSize::FitDevice, KvPoolSize::FitBudget(1 << 30)] {
            let refusal = super::super::tensor::admit_emulated_pool(pool)
                .expect_err("a fitted pool")
                .to_string();
            assert!(refusal.contains("--kv-positions") && refusal.contains("bug-finding only"));
        }
        assert!(super::super::tensor::admit_emulated_pool(KvPoolSize::Whole).is_ok());
        assert!(super::super::tensor::admit_emulated_pool(KvPoolSize::Positions(4096)).is_ok());
        // a hybrid model's emulated group of any size the span admits (ADR-0049 slice S24-6)
        let load = a_load(WeightsDestination::Unplanned);
        for ranks in 2..=crate::kernels::group::MAX_GROUP_CARDS {
            assert!(load.admit_emulated(ranks).is_ok(), "{ranks}");
        }
        assert!(load.admit_emulated(1).is_err() && load.admit_emulated(33).is_err());
        // a dense model's emulated group of any size the span admits (ADR-0049 slice S24-5)
        let mut dense = a_load(WeightsDestination::Unplanned);
        dense.manifest.schedule_class = 0;
        for ranks in 2..=crate::kernels::group::MAX_GROUP_CARDS {
            assert!(dense.admit_emulated(ranks).is_ok(), "{ranks}");
        }
        assert!(dense.admit_emulated(1).is_err() && dense.admit_emulated(33).is_err());
        let mut streamed = a_load(WeightsDestination::Unplanned);
        streamed.metadata.bytes.push(0);
        assert!(streamed.admit_emulated(2).is_err(), "after the first chunk");
    }

    /// A load of NemoChonk Nano, named as its own profile and schedule class name it.
    fn a_nano_load() -> PendingLoad {
        let mut load = a_load(WeightsDestination::Unplanned);
        load.manifest.profile = tenta_execution_artifact::resident_profiles()
            .expect("the profiles")
            .iter()
            .find(|profile| profile.name == tenta_execution_artifact::NEMOCHONK_PROFILE_NAME)
            .expect("the profile")
            .descriptor();
        load.manifest.schedule_class = 7;
        let hash = |schema: &str, version, digest| {
            ContentHash::new(SchemaId::new(schema, version).expect("a schema"), digest)
        };
        load.manifest.model_snapshot_hash = hash("model-snapshot", 2, [4; 32]);
        // The schedule of a manifest without regions is its class alone.
        let schedule = [
            &b"tentaforge-execution-schedule/1"[..],
            &7_u32.to_le_bytes(),
        ]
        .concat();
        load.manifest.schedule_hash = hash(
            "tentaforge-execution-schedule",
            1,
            Sha256::digest(schedule).into(),
        );
        load.snapshot.shape = ModelShapeRepr::nemochonk_nano();
        load.policy.pool_kind = WorkspacePolicyRepr::POOL_WHOLE;
        load
    }

    /// **NemoChonk Nano is placed on two whole cards and nowhere else** (ADR-0016 amendment of 2026-12-22): every other
    /// placement word refuses it by name, before a card is opened and with the load as it was.
    #[test]
    fn a_nano_load_takes_two_cards_and_no_other_placement() {
        let mut load = a_nano_load();
        load.admit_tensor_span(&[2, 9]).expect("a pair");
        let refused = |answer: AmdPluginResult<()>, named: &str| {
            let refusal = answer.expect_err(named).to_string();
            assert!(
                refusal.contains("NemoChonk Nano") && refusal.contains(named),
                "{refusal}"
            );
        };
        refused(load.admit_tensor_span(&[2, 9, 10]), "a group of 3");
        refused(load.admit_span(&[(2, 20), (9, 48)]), "a span by layers");
        refused(load.admit_emulated(2), "emulated ranks");
        let member =
            tenta_device::plugin::repr::TensorMemberRepr::new(2, 0, 1_000, [1; 32], "/tmp/relay")
                .expect("a member");
        refused(load.admit_tensor_member(&member, &[2]), "across processes");
        let tiers = WeightTiersRepr::host_only(1 << 30);
        refused(load.set_tiers(&tiers), "streams none from disk");
        // One card names no group, so a first write finds no road before anything is opened.
        refused(load.cut_nano().map(drop), "one card");
        assert!(load.span.is_empty() && load.tiers.is_none() && !load.poisoned);
    }

    /// **NemoChonk Nano's plan is answered by its own rules**: the shape's periodic checks never see it, a plan without
    /// the required FP8 cache is refused with nothing changed, and the workspace's budget is still the plan's.
    #[test]
    fn a_nano_loads_plan_requires_the_fp8_cache() {
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        let pair = [role::KV_CACHE_KEY, role::KV_CACHE_VALUE].map(|id| {
            let fp8 = tenta_core_types::encoding_code::PLAN_FP8_E4M3;
            Role::request(id, Role::REQUIRED, fp8, [0; 4])
        });
        let mut load = a_nano_load();
        assert!(load.set_precision(&pair[..1]).expect("a call").is_err());
        let budget = Role::request(
            role::POOL_ACCOUNTING,
            Role::REQUIRED,
            Role::NATIVE,
            [1, 0, 0, 0],
        );
        let answer = load
            .set_precision(&[pair[0], pair[1], budget])
            .expect("a call");
        assert!(
            answer
                .expect_err("another pool")
                .contains("POOL_ONE_BUDGET")
        );
        assert!(load.plan.is_none());
        let answers = load
            .set_precision(&pair)
            .expect("a call")
            .expect("the plan");
        assert_eq!(answers.len(), 2);
        assert_eq!(
            load.precision.cache,
            crate::kernels::catalogue::CacheStreams::FP8
        );
        let mut long = a_nano_load();
        long.policy.prefill_chunk_tokens = 1 << 20;
        assert!(long.set_precision(&pair).is_err() && long.plan.is_none());
    }

    /// **A workspace NemoChonk Nano does not serve is refused as the load begins**, before its card is asked.
    #[test]
    fn a_nano_load_begins_with_the_seats_of_its_window() {
        let load = a_nano_load();
        let hash = |hash: &ContentHash| ContentHashRepr::of(hash).expect("a wire hash");
        let profile = &load.manifest.profile;
        let mut snapshot = load.snapshot;
        snapshot.profile = ProfileRefRepr::new(
            &profile.name,
            profile.version,
            hash(&profile.body_hash),
            hash(&profile.schema_ref),
        )
        .expect("a profile");
        snapshot.snapshot_hash = hash(&load.manifest.model_snapshot_hash);
        let bytes = load.manifest.encode().expect("a manifest");
        let address = hash(&load.manifest.content_address().expect("an address"));
        let begin = |policy: &WorkspacePolicyRepr| {
            PendingLoad::begin(
                1,
                2,
                load.security,
                1,
                3,
                &bytes,
                address,
                &snapshot,
                policy,
            )
            .map(drop)
        };
        for seats in [1, 32] {
            let policy = WorkspacePolicyRepr {
                seats,
                ..load.policy
            };
            begin(&policy).expect("seats of 64 positions");
        }
        for (seats, positions) in [(0, 64), (1, 1_048_577)] {
            let refusal = begin(&WorkspacePolicyRepr {
                seats,
                selected_context: positions,
                ..load.policy
            })
            .expect_err("another workspace");
            assert!(matches!(refusal, AmdPluginRefusal::PlacementUnanswered(_)));
        }
    }

    /// A load session whose manifest and snapshot are never read, for the two rules below.
    ///
    /// Built field by field rather than through [`PendingLoad::begin`] deliberately: the rules under
    /// test are the completeness rules, and going through the door would put an encoded manifest,
    /// a content address and a profile allowlist between the test and the thing it checks.
    fn a_load(weights: WeightsDestination) -> PendingLoad {
        PendingLoad {
            device: 1,
            physical: 2,
            security: SecurityEnvelope {
                security_context: 1,
                tenant: 1,
            },
            incarnation: 1,
            workspace: 3,
            snapshot: a_snapshot(),
            policy: a_policy(),
            manifest: a_manifest(),
            metadata: Staged::default(),
            constants: Staged::default(),
            weights,
            arena: Coverage::default(),
            leaves: LeafLedger::default(),
            grid: crate::kernels::gemma4::muse::GridWatch::default(),
            tiers: None,
            disk_directory: None,
            unit_homes: None,
            poisoned: false,
            span: Vec::new(),
            tensor_span: false,
            rank_pools: Vec::new(),
            member: None,
            emulated: None,
            emulated_card: None,
            card: None,
            precision: crate::kernels::precision::ModelPrecision::EXACT,
            plan: None,
            precision_refusal: None,
            move_pool_promise: None,
        }
    }

    fn a_mixed_plan() -> MixedPlan {
        MixedPlan {
            shape: ModelShape {
                kv_layout: None,
                moe: None,
                stream: None,
                layers: 1,
                hidden: 256,
                feed_forward: 512,
                query_heads: 4,
                kv_heads: 2,
                head_dim: 64,
                kv_elements: 128,
                rotary_dim: 64,
                rope_base: 10_000.0,
                epsilon: 1e-5,
                context: 64,
                vocabulary: 8,
                recurrence: Some(RecurrenceShape {
                    gdp: None,
                    state: 64,
                    key_heads: 2,
                    value_heads: 4,
                    conv_kernel: 4,
                    full_attention_interval: 1,
                }),
            },
            bidirectional: false,
            head_norms: true,
            rope_table: None,
            recurrence: RecurrenceShape {
                gdp: None,
                state: 64,
                key_heads: 2,
                value_heads: 4,
                conv_kernel: 4,
                full_attention_interval: 1,
            },
            layers: Vec::new(),
            head: row_major(0, 8, 256, Kind::Q6),
            output_norm: 0,
            embedding_offset: 0,
            embedding_row_bytes: 144,
            embedding_kind: Kind::Q4,
            embedding_group_shift: 0,
            vocabulary: 8,
            arena_bytes: 128,
            vector_values: Vec::new(),
            arena_sources: vec![
                ArenaSource {
                    index: 0,
                    offset: 0,
                    length: 64,
                },
                ArenaSource {
                    index: 1,
                    offset: 64,
                    length: 64,
                },
            ],
            stream: None,
        }
    }

    // ---- S2d: a fake cut arena, so the cut / fill / seal ordering is a value --------------------

    /// What a [`FakeArena`] saw, in order.
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum ArenaEvent {
        Placed { offset: u64, length: usize },
        Finished,
        Released,
    }

    /// The fake's shared record: its events and a copy of what was placed where.
    #[derive(Clone, Default)]
    struct ArenaLog(std::sync::Arc<std::sync::Mutex<(Vec<ArenaEvent>, Vec<u8>)>>);

    impl ArenaLog {
        fn events(&self) -> Vec<ArenaEvent> {
            self.0.lock().expect("the log").0.clone()
        }

        fn bytes(&self, start: usize, end: usize) -> Vec<u8> {
            self.0.lock().expect("the log").1[start..end].to_vec()
        }

        fn released(&self) -> bool {
            self.events().contains(&ArenaEvent::Released)
        }

        fn finished(&self) -> bool {
            self.events().contains(&ArenaEvent::Finished)
        }
    }

    /// **A cut arena without a card.** It records every placement, whether it was finished, and
    /// when it was dropped — which, for the real [`ScheduleCut`], is the release of every
    /// allocation to the card's retention owner. Its `finish` refuses, because building an engine
    /// needs a card; what the tests read is whether and when it was asked.
    struct FakeArena {
        log: ArenaLog,
    }

    impl FakeArena {
        fn cut(bytes: u64) -> (Box<dyn MixedWeights>, ArenaLog) {
            let log = ArenaLog::default();
            log.0.lock().expect("the log").1 = vec![0; bytes as usize];
            (Box::new(Self { log: log.clone() }), log)
        }
    }

    impl MixedWeights for FakeArena {
        fn place(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
            let mut log = self.log.0.lock().expect("the log");
            let start = offset as usize;
            log.1
                .get_mut(start..start + bytes.len())
                .ok_or_else(|| io::Error::other("a write past the fake arena"))?
                .copy_from_slice(bytes);
            log.0.push(ArenaEvent::Placed {
                offset,
                length: bytes.len(),
            });
            Ok(())
        }

        fn finish(self: Box<Self>) -> io::Result<ScheduleEngine> {
            self.log
                .0
                .lock()
                .expect("the log")
                .0
                .push(ArenaEvent::Finished);
            Err(io::Error::other("the fake arena cannot build an engine"))
        }
    }

    impl Drop for FakeArena {
        fn drop(&mut self) {
            if let Ok(mut log) = self.log.0.lock() {
                log.0.push(ArenaEvent::Released);
            }
        }
    }

    /// **A byte nobody wrote is not covered, whatever surrounds it.**
    ///
    /// The rule every completeness check in this file is built on, exercised as a value: the
    /// constants span at plan time, the metadata beside it and the weights arena at seal all ask
    /// this one question, and the answer decides whether a partially written model is sealed and
    /// served.
    ///
    /// **Mutation caught.** `covers` answering `true` unconditionally; the merge losing the
    /// `reached >= end` answer for an extent that ends exactly at `end`.
    #[test]
    fn a_hole_in_the_written_extents_is_not_covered() {
        let mut coverage = Coverage::default();
        assert!(!coverage.covers(0, 1), "nothing written covers nothing");
        coverage.add(0, 8).expect("a first write");
        coverage.add(24, 8).expect("a second write past a hole");
        assert!(coverage.covers(0, 8), "the first extent is covered");
        assert!(
            !coverage.covers(0, 32),
            "the hole between the two writes is not covered"
        );
        assert!(
            !coverage.covers(0, 9),
            "one byte past the first extent is not covered"
        );
        coverage.add(8, 16).expect("the hole, written");
        assert!(coverage.covers(0, 32), "the filled hole closes the span");
        assert!(
            !coverage.covers(0, 33),
            "a byte past everything written is not covered"
        );
    }

    /// **A metadata chunk that never arrived is a run of zeros, and it is refused before it is
    /// decoded.**
    ///
    /// `Staged::place` grows its buffer to the highest end it has seen, so a skipped chunk between
    /// two that arrived reads back as zeros that no decoder can tell from declared values — an
    /// offset of zero, a length of zero, an encoding of zero. The refusal happens at plan time,
    /// before the profile is looked up and long before anything is cut.
    ///
    /// **Mutation caught.** Deleting the metadata coverage check; `Coverage::covers` answering
    /// `true`.
    #[test]
    fn a_hole_in_the_staged_metadata_is_refused_before_it_is_decoded() {
        let mut load = a_load(WeightsDestination::Unplanned);
        let head = [1_u8; 8];
        let tail = [2_u8; 8];
        load.write_chunk(COMPONENT_METADATA, 0, &head, chunk_hash(&head))
            .expect("the first metadata chunk");
        load.write_chunk(COMPONENT_METADATA, 24, &tail, chunk_hash(&tail))
            .expect("the third metadata chunk");
        let weights = [3_u8; 4];
        let refusal = load
            .write_chunk(COMPONENT_WEIGHTS, 0, &weights, chunk_hash(&weights))
            .expect_err("a weights chunk over incomplete metadata is refused");
        match refusal {
            AmdPluginRefusal::ModelManifest(message) => assert!(
                message.contains("the resident metadata is not complete")
                    && message.contains("32 bytes were staged"),
                "the refusal names the incomplete metadata: {message}"
            ),
            other => panic!("the refusal is the metadata's: {other:?}"),
        }
    }

    /// **A declared weights record that was never written refuses at seal, before the engine.**
    ///
    /// The plan lists every record's place in the arena; the arena's coverage is what the chunks
    /// actually wrote. A record the host skipped leaves whatever the allocation held, and a model
    /// sealed over it answers logits computed from it. The refusal names the record and its extent
    /// so the host can say which chunk it lost.
    ///
    /// The engine below this check needs the card, which is why the plan here is built by hand and
    /// the arena is short by one record: the refusal is reached with nothing opened.
    ///
    /// **Mutation caught.** `Coverage::covers` answering `true`; the `covered` call dropped from
    /// the mixed arm of `seal`.
    ///
    /// S2d: the refusal comes **before the arena is finished** — nothing is built over the hole —
    /// and the refused seal releases the cut arena. Mutation caught as well: `finish` called
    /// before the coverage check.
    #[test]
    fn a_weights_record_that_was_never_written_refuses_at_seal() {
        let (arena, log) = FakeArena::cut(128);
        let mut load = a_load(WeightsDestination::Mixed {
            plan: Box::new(a_mixed_plan()),
            arena,
        });
        load.arena.add(0, 64).expect("the first record, written");
        let refusal = load.seal().err().expect("an incomplete arena is refused");
        match refusal {
            AmdPluginRefusal::ModelManifest(message) => assert!(
                message.contains("source 1 was never written over [64, 128)"),
                "the refusal names the record and its extent: {message}"
            ),
            other => panic!("the refusal is the arena's: {other:?}"),
        }
        assert_eq!(
            log.events(),
            vec![ArenaEvent::Released],
            "a coverage refusal never finishes the arena, and it releases it"
        );
    }

    // ---- ADR-0035: every weights write is checked against the manifest's leaves ----------------

    const LEAF: usize = TREE_CHUNK_BYTES as usize;
    /// The fake arena is the card-free seam inside PendingLoad::seal. Route
    /// its finish through the same two-pass rank ordering and fail after the
    /// first rank wrote. The executor must retire the private load exactly once.
    #[test]
    fn compact_second_rank_refusal_consumes_the_load_without_publishing() {
        struct Pair(Box<dyn MixedWeights>);
        impl MixedWeights for Pair {
            fn place(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
                self.0.place(offset, bytes)
            }
            fn finish(mut self: Box<Self>) -> io::Result<ScheduleEngine> {
                seal_layouts(
                    &mut 0,
                    &mut [1],
                    |_| Ok(()),
                    |rank| {
                        if *rank == 1 {
                            return Err(io::Error::other("second layout refused"));
                        }
                        self.0.place(0, &[7])
                    },
                )?;
                panic!("second rank must fail")
            }
        }
        let bytes = leaf_bytes(256, 5);
        let (mut load, log) = a_logged_leaf_load(0, &bytes);
        load.write_chunk(COMPONENT_WEIGHTS, 0, &bytes, write_hash(&bytes))
            .unwrap();
        let WeightsDestination::Mixed { plan, arena } = load.weights else {
            panic!("mixed fixture")
        };
        load.weights = WeightsDestination::Mixed {
            plan,
            arena: Box::new(Pair(arena)),
        };
        let refusal = crate::plugin::executor::rejected_seal_for_a_test(load, a_policy());
        assert!(
            matches!(refusal,AmdPluginRefusal::Device(ref message) if message.contains("second layout refused")),
            "{refusal:?}"
        );
        assert_eq!(
            log.events(),
            vec![
                ArenaEvent::Placed {
                    offset: 0,
                    length: 256
                },
                ArenaEvent::Placed {
                    offset: 0,
                    length: 1
                },
                ArenaEvent::Released
            ]
        );
    }

    fn leaf_bytes(length: usize, salt: u8) -> Vec<u8> {
        (0..length)
            .map(|index| (index % 251) as u8 ^ salt)
            .collect()
    }

    /// A mixed load whose manifest declares one weights tensor of `bytes`, at `offset`, cut into
    /// a [`FakeArena`] so the whole check runs without a card.
    fn a_leaf_load(offset: u64, bytes: &[u8]) -> PendingLoad {
        a_logged_leaf_load(offset, bytes).0
    }

    /// [`a_leaf_load`], and the log of its arena.
    fn a_logged_leaf_load(offset: u64, bytes: &[u8]) -> (PendingLoad, ArenaLog) {
        let mut manifest = a_manifest();
        manifest.tensors = vec![tenta_execution_artifact::ManifestTensorDescriptor {
            role: 0,
            name: "blk.0.attn_q.weight".to_owned(),
            dimensions: vec![bytes.len() as u64],
            encoding: 3,
            span: 0,
            offset,
            length: bytes.len() as u64,
            alignment: 256,
            chunks: chunk_leaves(bytes),
            hash: a_hash(9),
            provenance: "fixture".to_owned(),
        }];
        let mut plan = a_mixed_plan();
        plan.arena_bytes = offset + bytes.len() as u64;
        plan.arena_sources = vec![ArenaSource {
            index: 0,
            offset,
            length: bytes.len() as u64,
        }];
        let (arena, log) = FakeArena::cut(plan.arena_bytes);
        let mut load = a_load(WeightsDestination::Mixed {
            plan: Box::new(plan),
            arena,
        });
        load.leaves = LeafLedger::of(&manifest);
        load.manifest = manifest;
        (load, log)
    }

    fn write_hash(bytes: &[u8]) -> ContentHashRepr {
        let node = write_tree_hash(bytes.len() as u64, &chunk_leaves(bytes)).expect("a node");
        ContentHashRepr::of(&node).expect("a wire hash")
    }

    /// **A write whose bytes are the manifest's is placed; the seal still refuses the leaf that
    /// never arrived, by name.**
    ///
    /// **Mutation caught.** `first_unverified` answering `None`; the `fill(true)` dropped (then the
    /// accepted write never counts and the seal names leaf 0).
    #[test]
    fn a_matching_weights_write_is_placed_and_the_missing_leaf_refuses_the_seal() {
        let bytes = leaf_bytes(3 * LEAF + 100, 0);
        let (mut load, log) = a_logged_leaf_load(256, &bytes);
        let head = &bytes[..2 * LEAF];
        load.write_chunk(COMPONENT_WEIGHTS, 256, head, write_hash(head))
            .expect("two leaves the manifest declares");
        assert_eq!(log.bytes(256, 256 + 2 * LEAF), head, "the write is placed");
        match load.seal().err().expect("leaf 2 was never written") {
            AmdPluginRefusal::ModelManifest(message) => assert!(
                message.contains("weights leaf 2 of tensor blk.0.attn_q.weight was never written"),
                "the seal names the missing leaf: {message}"
            ),
            other => panic!("the refusal is the ledger's: {other:?}"),
        }
    }

    /// **One changed byte in one leaf is refused by this call, naming that leaf, and the session
    /// can neither take another write nor seal.**
    ///
    /// The write carries a node over its own (changed) bytes, so the transport check passes; it is
    /// the comparison with the manifest's leaves that refuses it, and it names the third leaf of the
    /// write, which is leaf 3 of the tensor.
    ///
    /// **Mutation caught.** The leaf comparison loop removed from `verify_weights`; the leaf index
    /// reported as the write's first leaf instead of the one that differs.
    #[test]
    fn a_single_changed_leaf_is_refused_by_name_and_poisons_the_load() {
        let bytes = leaf_bytes(4 * LEAF, 1);
        let mut load = a_leaf_load(0, &bytes);
        let mut changed = bytes[LEAF..].to_vec();
        changed[2 * LEAF + 17] ^= 0x40;
        let refusal = load
            .write_chunk(
                COMPONENT_WEIGHTS,
                LEAF as u64,
                &changed,
                write_hash(&changed),
            )
            .expect_err("a leaf the manifest does not declare");
        assert_eq!(
            refusal,
            AmdPluginRefusal::ModelChunkMismatch {
                tensor: "blk.0.attn_q.weight".to_owned(),
                leaf: 3,
            }
        );
        assert!(load.poisoned, "a semantic refusal poisons the session");
        assert_eq!(
            load.write_chunk(COMPONENT_WEIGHTS, 0, &bytes, write_hash(&bytes)),
            Err(AmdPluginRefusal::ModelLoadPoisoned),
            "a poisoned session takes no further write"
        );
        assert!(matches!(
            load.seal(),
            Err(AmdPluginRefusal::ModelLoadPoisoned)
        ));
    }

    /// **A write off the tensor's leaf grid, or ending inside a leaf, is refused; so is a write
    /// whose own node is not the one it was sent with.**
    ///
    /// **Mutation caught.** The alignment test dropped (the misaligned write would then be compared
    /// leaf by leaf against the wrong leaves and refused only by luck); the node comparison dropped.
    #[test]
    fn writes_off_the_leaf_grid_or_with_a_wrong_node_are_refused() {
        let bytes = leaf_bytes(2 * LEAF, 2);
        let off_grid = &bytes[1..LEAF + 1];
        let mut load = a_leaf_load(0, &bytes);
        assert!(matches!(
            load.write_chunk(COMPONENT_WEIGHTS, 1, off_grid, write_hash(off_grid)),
            Err(AmdPluginRefusal::ModelChunkMismatch { leaf: 0, .. })
        ));
        let short = &bytes[..LEAF - 1];
        let mut load = a_leaf_load(0, &bytes);
        assert!(matches!(
            load.write_chunk(COMPONENT_WEIGHTS, 0, short, write_hash(short)),
            Err(AmdPluginRefusal::ModelChunkMismatch { leaf: 0, .. })
        ));
        // Uniform bytes: every whole leaf has the same digest, so a write half a leaf off the grid
        // carries leaves the manifest does declare. Only the grid rule refuses it.
        let uniform = vec![0_u8; 3 * LEAF];
        let shifted = &uniform[..LEAF];
        let mut load = a_leaf_load(0, &uniform);
        assert!(matches!(
            load.write_chunk(
                COMPONENT_WEIGHTS,
                (LEAF / 2) as u64,
                shifted,
                write_hash(shifted)
            ),
            Err(AmdPluginRefusal::ModelChunkMismatch { leaf: 0, .. })
        ));
        let whole = &bytes[..];
        let mut load = a_leaf_load(0, &bytes);
        assert_eq!(
            load.write_chunk(COMPONENT_WEIGHTS, 0, whole, chunk_hash(whole)),
            Err(AmdPluginRefusal::ArtifactHashMismatch),
            "a flat chunk/1 digest is not a weights write's node"
        );
        let mut load = a_leaf_load(0, &bytes);
        load.write_chunk(COMPONENT_WEIGHTS, 0, whole, write_hash(whole))
            .expect("the whole tensor, on the grid");
        assert!(load.leaves.first_unverified(&load.manifest).is_none());
    }

    // ---- S2d: cut, fill, seal — the arena is written as it arrives and finished only at seal -----

    /// **Every verified write goes straight into the cut arena, and the arena is finished only by
    /// the seal, after the last write.**
    ///
    /// The mixed load stages nothing: each write is one placement into the arena, at its offset,
    /// in the order the writes came. Until the seal nothing is finished, so nothing can read the
    /// arena — a model is only built over bytes every leaf of which was compared. The fake's
    /// `finish` refuses (it has no card), so the seal answers that refusal and the arena is
    /// released after it.
    ///
    /// **Mutation caught.** The arena finished when the last leaf arrives, or at the cut (then
    /// `Finished` precedes the seal); the write staged elsewhere instead of placed (no `Placed`).
    #[test]
    fn the_mixed_arena_is_filled_by_each_write_and_finished_only_at_seal() {
        let bytes = leaf_bytes(3 * LEAF + 100, 4);
        let (mut load, log) = a_logged_leaf_load(0, &bytes);
        let (head, tail) = bytes.split_at(2 * LEAF);
        load.write_chunk(COMPONENT_WEIGHTS, 0, head, write_hash(head))
            .expect("the first write");
        load.write_chunk(COMPONENT_WEIGHTS, 2 * LEAF as u64, tail, write_hash(tail))
            .expect("the last write");
        assert!(load.arena.covers(0, bytes.len() as u64));
        assert_eq!(
            log.events(),
            vec![
                ArenaEvent::Placed {
                    offset: 0,
                    length: 2 * LEAF
                },
                ArenaEvent::Placed {
                    offset: 2 * LEAF as u64,
                    length: LEAF + 100
                },
            ],
            "two writes are two placements, and nothing is finished before the seal"
        );
        assert_eq!(
            log.bytes(0, bytes.len()),
            bytes,
            "the arena holds the writes"
        );
        assert!(load.leaves.first_unverified(&load.manifest).is_none());
        match load.seal().err().expect("the fake cannot build an engine") {
            AmdPluginRefusal::Device(message) => assert!(
                message.contains("the fake arena cannot build an engine"),
                "the seal reached the arena's finish: {message}"
            ),
            other => panic!("the seal answers the finish's refusal: {other:?}"),
        }
        let events = log.events();
        assert_eq!(
            &events[2..],
            &[ArenaEvent::Finished, ArenaEvent::Released],
            "the seal finishes the arena, and a refused finish releases it"
        );
    }

    /// **A leaf that differs in the middle of the stream refuses that write, poisons the session
    /// and releases the whole arena at once** — not when the host gets round to aborting.
    ///
    /// The bytes the refused write placed are in the released arena, so nothing can read them;
    /// the session takes no other write and cannot seal, and the arena is never finished.
    ///
    /// **Mutation caught.** Poisoning that only sets the flag (the arena stays held by a session
    /// nothing can use: no `Released` while the load is alive); the leaf comparison removed.
    #[test]
    fn a_mismatch_mid_stream_poisons_the_load_and_releases_the_arena_at_once() {
        let bytes = leaf_bytes(4 * LEAF, 5);
        let (mut load, log) = a_logged_leaf_load(0, &bytes);
        let first = &bytes[..LEAF];
        load.write_chunk(COMPONENT_WEIGHTS, 0, first, write_hash(first))
            .expect("the first leaf matches");
        let mut changed = bytes[LEAF..3 * LEAF].to_vec();
        changed[LEAF + 5] ^= 0x01;
        assert_eq!(
            load.write_chunk(
                COMPONENT_WEIGHTS,
                LEAF as u64,
                &changed,
                write_hash(&changed)
            ),
            Err(AmdPluginRefusal::ModelChunkMismatch {
                tensor: "blk.0.attn_q.weight".to_owned(),
                leaf: 2,
            })
        );
        assert!(load.poisoned);
        assert!(
            log.released(),
            "the arena is released by the refusal, while the session still exists"
        );
        assert!(matches!(load.weights, WeightsDestination::Released));
        let rest = &bytes[3 * LEAF..];
        assert_eq!(
            load.write_chunk(COMPONENT_WEIGHTS, 3 * LEAF as u64, rest, write_hash(rest)),
            Err(AmdPluginRefusal::ModelLoadPoisoned)
        );
        assert!(matches!(
            load.seal(),
            Err(AmdPluginRefusal::ModelLoadPoisoned)
        ));
        assert!(!log.finished(), "a poisoned arena is never finished");
        assert_eq!(
            log.events()
                .iter()
                .filter(|event| **event == ArenaEvent::Released)
                .count(),
            1,
            "released exactly once"
        );
    }

    /// **A write that names no leaf of the manifest places nothing**: the grid is checked before a
    /// byte reaches the arena, and the refusal releases the arena.
    ///
    /// **Mutation caught.** The place on the leaf grid checked after the bytes are placed, or not
    /// at all (then a `Placed` event precedes the refusal).
    #[test]
    fn a_write_off_the_leaf_grid_places_nothing_and_releases_the_arena() {
        let bytes = leaf_bytes(2 * LEAF, 6);
        let (mut load, log) = a_logged_leaf_load(0, &bytes);
        let off_grid = &bytes[1..LEAF + 1];
        assert!(matches!(
            load.write_chunk(COMPONENT_WEIGHTS, 1, off_grid, write_hash(off_grid)),
            Err(AmdPluginRefusal::ModelChunkMismatch { leaf: 0, .. })
        ));
        assert_eq!(log.events(), vec![ArenaEvent::Released]);
    }

    /// **A write that runs past the end of its tensor places nothing over the next one.**
    ///
    /// Two weights tensors, back to back: a write that starts on the first one's grid and ends on a
    /// leaf boundary inside the second is refused by the tensor bound, before a byte reaches the
    /// arena, and names the first tensor's first leaf. Without the bound the write would pass the
    /// grid rule, be placed over the second tensor, and only then be refused by the leaf comparison.
    ///
    /// **Mutation caught.** `|| end > tensor.length` dropped from `locate_weights` (a `Placed`
    /// event precedes the refusal, which then names leaf 2).
    #[test]
    fn a_write_past_its_tensor_places_nothing_over_the_next() {
        let first = leaf_bytes(2 * LEAF, 9);
        let second = leaf_bytes(2 * LEAF, 10);
        let tensor = |name: &str, offset: u64, bytes: &[u8]| {
            tenta_execution_artifact::ManifestTensorDescriptor {
                role: 0,
                name: name.to_owned(),
                dimensions: vec![bytes.len() as u64],
                encoding: 3,
                span: 0,
                offset,
                length: bytes.len() as u64,
                alignment: 256,
                chunks: chunk_leaves(bytes),
                hash: a_hash(9),
                provenance: "fixture".to_owned(),
            }
        };
        let mut manifest = a_manifest();
        manifest.tensors = vec![
            tensor("blk.0.attn_q.weight", 0, &first),
            tensor("blk.0.attn_k.weight", 2 * LEAF as u64, &second),
        ];
        let mut plan = a_mixed_plan();
        plan.arena_bytes = 4 * LEAF as u64;
        plan.arena_sources = vec![ArenaSource {
            index: 0,
            offset: 0,
            length: 4 * LEAF as u64,
        }];
        let (arena, log) = FakeArena::cut(plan.arena_bytes);
        let mut load = a_load(WeightsDestination::Mixed {
            plan: Box::new(plan),
            arena,
        });
        load.leaves = LeafLedger::of(&manifest);
        load.manifest = manifest;

        let mut spill = first.clone();
        spill.extend_from_slice(&second[..LEAF]);
        assert_eq!(
            load.write_chunk(COMPONENT_WEIGHTS, 0, &spill, write_hash(&spill)),
            Err(AmdPluginRefusal::ModelChunkMismatch {
                tensor: "blk.0.attn_q.weight".to_owned(),
                leaf: 0,
            })
        );
        assert_eq!(
            log.events(),
            vec![ArenaEvent::Released],
            "nothing was placed before the refusal"
        );
    }

    /// **Aborting a load releases the cut arena through its owner**, and says how much it was.
    ///
    /// **Mutation caught.** `abort` that forgets the destination instead of dropping it (the
    /// allocation is then never parked with the retention owner: no `Released`).
    #[test]
    fn aborting_a_load_releases_its_cut_arena() {
        let bytes = leaf_bytes(2 * LEAF, 7);
        let (mut load, log) = a_logged_leaf_load(0, &bytes);
        let first = &bytes[..LEAF];
        load.write_chunk(COMPONENT_WEIGHTS, 0, first, write_hash(first))
            .expect("one write");
        assert!(!log.released(), "a live load holds its arena");
        assert_eq!(load.abort(), 2 * LEAF as u64, "the arena the cut sized");
        assert_eq!(
            log.events(),
            vec![
                ArenaEvent::Placed {
                    offset: 0,
                    length: LEAF
                },
                ArenaEvent::Released
            ],
            "abort releases the arena and finishes nothing"
        );
        assert_eq!(a_load(WeightsDestination::Unplanned).abort(), 0);
    }

    /// **A seal with a leaf missing is refused before the arena is finished**, and releases it.
    ///
    /// **Mutation caught.** `finish` moved above the leaf ledger's check.
    #[test]
    fn a_missing_leaf_refuses_the_seal_before_the_arena_is_finished() {
        let bytes = leaf_bytes(2 * LEAF, 8);
        let (mut load, log) = a_logged_leaf_load(0, &bytes);
        let first = &bytes[..LEAF];
        load.write_chunk(COMPONENT_WEIGHTS, 0, first, write_hash(first))
            .expect("one write");
        match load.seal().err().expect("leaf 1 is missing") {
            AmdPluginRefusal::ModelManifest(message) => {
                assert!(message.contains("weights leaf 1 of tensor blk.0.attn_q.weight"));
            }
            other => panic!("the ledger's refusal: {other:?}"),
        }
        assert!(!log.finished());
        assert!(log.released());
    }

    /// **A constants tensor whose staged bytes differ from its leaves is refused by name.**
    ///
    /// **Mutation caught.** `check_constants_leaves` answering `Ok` without comparing.
    #[test]
    fn a_changed_constants_tensor_is_refused_by_name() {
        let norm = leaf_bytes(4096, 3);
        let mut manifest = a_manifest();
        manifest.tensors = vec![tenta_execution_artifact::ManifestTensorDescriptor {
            role: 1,
            name: "blk.0.attn_norm.weight".to_owned(),
            dimensions: vec![1024],
            encoding: 0,
            span: 1,
            offset: 64,
            length: norm.len() as u64,
            alignment: 4,
            chunks: chunk_leaves(&norm),
            hash: a_hash(9),
            provenance: "fixture".to_owned(),
        }];
        let mut constants = vec![0_u8; 64];
        constants.extend_from_slice(&norm);
        check_constants_leaves(&manifest, &constants).expect("the staged constants match");
        constants[64 + 100] ^= 1;
        assert_eq!(
            check_constants_leaves(&manifest, &constants),
            Err(AmdPluginRefusal::ModelChunkMismatch {
                tensor: "blk.0.attn_norm.weight".to_owned(),
                leaf: 0,
            })
        );
        assert!(check_constants_leaves(&manifest, &constants[..100]).is_err());
    }

    /// The version the capability row declares is the one the shared codec reads: the device crate
    /// cannot depend on the codec, so the two constants are tied here.
    #[test]
    fn the_declared_manifest_version_is_the_codec_version() {
        assert_eq!(
            tenta_device::plugin::repr::ModelArtifactLoadCapabilityRepr::MANIFEST_VERSION,
            tenta_execution_artifact::MANIFEST_FORMAT_VERSION
        );
    }

    /// A weights-span tensor record at `offset`, for the tail witnesses below.
    fn a_tensor(
        name: &str,
        offset: u64,
        length: u64,
    ) -> tenta_execution_artifact::ManifestTensorDescriptor {
        tenta_execution_artifact::ManifestTensorDescriptor {
            role: 0,
            name: name.to_owned(),
            dimensions: vec![length],
            encoding: 0,
            span: 0,
            offset,
            length,
            alignment: 256,
            chunks: vec![[7; 32]; length.div_ceil(1 << 20) as usize],
            hash: a_hash(9),
            provenance: "gguf".to_owned(),
        }
    }

    /// **The group-19 window answers the manifest's own tail, through the content address a load
    /// holds it to** (ADR-0040, ABI 15): the bytes past the last layer for a manifest that is one,
    /// and a refusal for bytes that are not a manifest or an address that is not theirs.
    ///
    /// **Mutation.** Skip the address comparison, or answer the arena's end rather than the span:
    /// a row fails.
    #[test]
    fn the_resident_bytes_are_the_manifest_s_tail_under_its_own_address() {
        let mut manifest = a_manifest();
        manifest.spans = vec![tenta_execution_artifact::SpanDescriptor {
            ordinal: 0,
            kind: 0,
            arena_offset: 0,
            length: 4096,
            alignment: 256,
            hash: a_hash(10),
        }];
        manifest.tensors = vec![
            a_tensor("blk.0.attn_q.weight", 0, 1000),
            a_tensor("output.weight", 1024, 700),
            a_tensor("token_embd.weight", 1792, 600),
        ];
        let manifest = manifest.with_derived_hashes().expect("hashes");
        let bytes = manifest.encode().expect("encoded");
        let address =
            ContentHashRepr::of(&manifest.content_address().expect("an address")).expect("wire");
        assert_eq!(resident_bytes_of_manifest(&bytes, address), Ok(2392 - 1024));
        let mut other = address;
        other.digest[0] ^= 1;
        assert_eq!(
            resident_bytes_of_manifest(&bytes, other),
            Err(AmdPluginRefusal::ArtifactHashMismatch)
        );
        assert!(resident_bytes_of_manifest(b"not a manifest", address).is_err());
    }

    /// **A load that streams keeps exactly the tail the window report answered** (ADR-0040, ABI
    /// 15): a plan whose tail starts or whose arena ends anywhere but where the manifest's records
    /// say is refused as `WeightTiers` before a byte is placed, so the bytes a host held its
    /// ceiling to before the load are the bytes the load keeps in host memory.
    ///
    /// **Mutation.** Drop the comparison of the plan's tail with the manifest's, or of the arena
    /// ends: a row answers a setup.
    #[test]
    fn a_streaming_load_keeps_the_tail_its_window_report_answered() {
        let layer = row_major(0, 8, 256, Kind::Q6);
        let layer_end = layer.bytes as u64;
        let head = layer_end.next_multiple_of(256);
        let mut load = a_load(WeightsDestination::Unplanned);
        load.manifest.tensors = vec![
            a_tensor("blk.0.attn_q.weight", 0, layer_end),
            a_tensor("output.weight", head, 512),
            a_tensor("token_embd.weight", head + 512, 512),
        ];
        load.tiers = Some(
            tenta_device::plugin::repr::WeightTiersRepr::with_disk(1 << 30, 1 << 30, "/var/tmp")
                .expect("tiers"),
        );
        // A shape the dense engine sizes a window for: `bielik-7b`'s.
        let shape = ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 40,
            hidden: 4_096,
            feed_forward: 11_264,
            query_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            kv_elements: 1_024,
            rotary_dim: 128,
            rope_base: 1_000_000.0,
            epsilon: 1e-5,
            context: 32_768,
            vocabulary: 32_128,
            recurrence: None,
        };
        let source = |index: u32, offset: u64, length: u64| crate::kernels::plan::ArenaSource {
            index,
            offset,
            length,
        };
        let layers = [vec![layer]];
        let setup = load
            .stream_setup(
                &shape,
                &layers,
                &[
                    source(0, 0, layer_end),
                    source(1, head, 512),
                    source(2, head + 512, 512),
                ],
            )
            .expect("the plan's tail is the manifest's")
            .expect("a setup, since tiers were set");
        assert_eq!(setup.ask.unit_starts(), &[0, head]);
        assert_eq!(
            crate::kernels::plan::resident_tail(&load.manifest.tensors).expect("a tail"),
            (head, head + 1024)
        );
        for (case, sources) in [
            (
                "a tail that starts past the manifest's",
                [
                    source(0, 0, layer_end),
                    source(1, head + 256, 256),
                    source(2, head + 512, 512),
                ],
            ),
            (
                "an arena that ends before the manifest's",
                [
                    source(0, 0, layer_end),
                    source(1, head, 512),
                    source(2, head + 512, 256),
                ],
            ),
        ] {
            assert!(
                matches!(
                    load.stream_setup(&shape, &layers, &sources),
                    Err(AmdPluginRefusal::WeightTiers(_))
                ),
                "{case}"
            );
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod snapshot_rule_tests {
    use super::*;

    fn facts() -> SharingFacts {
        SharingFacts {
            member: false,
            rewinds: false,
            dense: false,
            spanned: false,
            tensor: false,
            snapshot_budget: 4 << 30,
            every_card_shares: true,
        }
    }

    /// **Who shares, and how** (ADR-0052, ADR-0053): a recurrent model on the mixed engine shares
    /// with snapshots on one card and on an in-process tensor group, once it has a budget; a member,
    /// a pipeline span, a grid card, a zero budget and an encoder whose seats rewind do not; the
    /// dense engine shares blocks unspanned.
    ///
    /// **Mutation.** Drop `facts.snapshot_budget > 0` or `(!facts.spanned || facts.tensor)`: a row
    /// moves.
    #[test]
    fn who_shares_and_how() {
        assert_eq!(sharing_of(facts()), Some(Sharing::Snapshots));
        assert_eq!(
            sharing_of(SharingFacts {
                spanned: true,
                tensor: true,
                ..facts()
            }),
            Some(Sharing::Snapshots),
            "the in-process pair"
        );
        assert_eq!(
            sharing_of(SharingFacts {
                spanned: true,
                ..facts()
            }),
            None,
            "a pipeline"
        );
        assert_eq!(
            sharing_of(SharingFacts {
                member: true,
                ..facts()
            }),
            None
        );
        assert_eq!(
            sharing_of(SharingFacts {
                snapshot_budget: 0,
                ..facts()
            }),
            None
        );
        assert_eq!(
            sharing_of(SharingFacts {
                every_card_shares: false,
                ..facts()
            }),
            None,
            "a grid card"
        );
        // the mixed engine of a model whose seats rewind (the routed-experts engine) shares
        // blocks on one card whose table shares and on every rank of an in-process tensor group
        // (ADR-0049 amendment of 2026-12-07), and nothing spanned by layers or on a grid card
        let rewinding = SharingFacts {
            rewinds: true,
            ..facts()
        };
        assert_eq!(
            sharing_of(rewinding),
            Some(Sharing::Blocks),
            "a rewinding mixed model"
        );
        assert_eq!(
            sharing_of(SharingFacts {
                spanned: true,
                tensor: true,
                ..rewinding
            }),
            Some(Sharing::Blocks),
            "a rewinding mixed model's in-process tensor group"
        );
        for (case, what) in [
            (
                SharingFacts {
                    spanned: true,
                    ..rewinding
                },
                "spanned",
            ),
            (
                SharingFacts {
                    every_card_shares: false,
                    ..rewinding
                },
                "a grid card",
            ),
            (
                SharingFacts {
                    member: true,
                    ..rewinding
                },
                "a member",
            ),
        ] {
            assert_eq!(sharing_of(case), None, "{what}");
        }
        let dense = SharingFacts {
            dense: true,
            rewinds: true,
            ..facts()
        };
        assert_eq!(sharing_of(dense), Some(Sharing::Blocks));
        // the dense engine's in-process tensor group shares blocks on every rank (ADR-0052 amendment of
        // 2026-12-07); a pipeline span and a member do not
        assert_eq!(
            sharing_of(SharingFacts {
                spanned: true,
                tensor: true,
                ..dense
            }),
            Some(Sharing::Blocks),
            "a dense tensor group"
        );
        assert_eq!(
            sharing_of(SharingFacts {
                spanned: true,
                ..dense
            }),
            None,
            "a dense pipeline"
        );
        assert_eq!(
            sharing_of(SharingFacts {
                member: true,
                spanned: true,
                tensor: true,
                ..dense
            }),
            None,
            "a dense member"
        );
    }

    /// A rank of a dense group as the block words see it: the blocks it shares, and whether it fails.
    struct ScriptedRank {
        shares: Vec<u32>,
        fails: bool,
        adopted: usize,
        unshared: usize,
    }

    impl PrefixBlocks for ScriptedRank {
        fn held_blocks(&self, _seat: crate::kernels::chunk::Seat) -> usize {
            self.shares.len()
        }
        fn share_prefix(
            &mut self,
            _seat: crate::kernels::chunk::Seat,
            _positions: usize,
        ) -> io::Result<Vec<u32>> {
            if self.fails {
                return Err(io::Error::other("scripted"));
            }
            Ok(self.shares.clone())
        }
        fn adopt_prefix(
            &mut self,
            _seat: crate::kernels::chunk::Seat,
            _positions: usize,
            _blocks: &[u32],
        ) -> io::Result<()> {
            if self.fails {
                return Err(io::Error::other("scripted"));
            }
            self.adopted += 1;
            Ok(())
        }
        fn unshare_prefix(&mut self, blocks: &[u32]) -> io::Result<usize> {
            if self.fails {
                return Err(io::Error::other("scripted"));
            }
            self.unshared += 1;
            Ok(blocks.len())
        }
        fn prefix_holding(
            &self,
            _blocks: &[u32],
            _seat: crate::kernels::chunk::Seat,
        ) -> (usize, usize) {
            (0, 0)
        }
        fn rings(&self) -> bool {
            false
        }
    }

    fn rank(shares: &[u32], fails: bool) -> ScriptedRank {
        ScriptedRank {
            shares: shares.to_vec(),
            fails,
            adopted: 0,
            unshared: 0,
        }
    }

    /// **A dense tensor group's block words run on every rank** (ADR-0052 amendment of 2026-12-07): the ranks hold one
    /// map, so a handle is one list; a first rank that fails holds nothing (a refusal), a later rank that fails or
    /// shares another list fences.
    ///
    /// **Mutation.** Skip every rank past the first in `share_blocks_across`: the "other blocks" row answers `Done`.
    #[test]
    fn a_dense_groups_block_words_run_on_every_rank() {
        const SEAT: crate::kernels::chunk::Seat = crate::kernels::chunk::Seat::admitted(0);
        let (mut a, mut b) = (rank(&[4, 5], false), rank(&[4, 5], false));
        let across = share_blocks_across(&mut [&mut a, &mut b], SEAT, 512);
        assert!(matches!(across, Across::Done(ref blocks) if blocks == &[4, 5]));
        let (mut a, mut b) = (rank(&[4, 5], false), rank(&[4, 6], false));
        let across = share_blocks_across(&mut [&mut a, &mut b], SEAT, 512);
        assert!(matches!(across, Across::Fenced(_)), "other blocks");
        let (mut a, mut b) = (rank(&[4, 5], true), rank(&[4, 5], false));
        let across = share_blocks_across(&mut [&mut a, &mut b], SEAT, 512);
        assert!(matches!(across, Across::Refused(_)), "the first rank");
        let (mut a, mut b) = (rank(&[4, 5], false), rank(&[4, 5], true));
        let across = share_blocks_across(&mut [&mut a, &mut b], SEAT, 512);
        assert!(matches!(across, Across::Fenced(_)), "a later rank");
        let (mut a, mut b) = (rank(&[], false), rank(&[], false));
        let across = adopt_blocks_across(&mut [&mut a, &mut b], SEAT, 512, &[4, 5]);
        assert!(matches!(across, Across::Done(())));
        assert_eq!((a.adopted, b.adopted), (1, 1), "every rank maps the handle");
        let across = unshare_blocks_across(&mut [&mut a, &mut b], &[4, 5]);
        assert!(matches!(across, Across::Done(())));
        assert_eq!((a.unshared, b.unshared), (1, 1), "every rank gives it back");
        let (mut a, mut b) = (rank(&[], false), rank(&[], true));
        let across = adopt_blocks_across(&mut [&mut a, &mut b], SEAT, 512, &[4, 5]);
        assert!(matches!(across, Across::Fenced(_)), "a later rank's map");
    }

    /// **A spill of a handle the asking scope cannot reach is no spill** (ABI 59: a foreign handle is
    /// answered as an absent one, zero): a context-scoped handle spills for its own context only, a
    /// tenant-scoped one for its tenant, an all-scoped one for anyone, a snapshot handle as any other.
    ///
    /// **Mutation.** Admit every handle (the word before the review): the foreign rows fail.
    #[test]
    fn a_spill_of_a_foreign_handle_is_no_spill() {
        use tenta_device::plugin::repr::PrefixShareRepr;
        let mut held = SharedPrefix {
            blocks: vec![0; 128],
            positions: 2048,
            scope: PrefixShareRepr::SCOPE_CONTEXT,
            owner: (1, 1),
            snapshot: true,
            at_own_end: false,
        };
        assert!(
            spill_admits(&held, (1, 1)),
            "its own context, a snapshot handle"
        );
        assert!(!spill_admits(&held, (1, 2)), "another context");
        assert!(!spill_admits(&held, (2, 1)), "another tenant");
        held.scope = PrefixShareRepr::SCOPE_TENANT;
        assert!(spill_admits(&held, (1, 2)), "the tenant's other context");
        assert!(!spill_admits(&held, (2, 1)), "another tenant");
        held.scope = PrefixShareRepr::SCOPE_ALL;
        assert!(spill_admits(&held, (2, 2)), "anyone");
    }

    /// **A handle with a snapshot or of a ring's lanes attaches only at exactly its positions; a block handle at any
    /// whole-block count within it** (ADR-0053 decision 3; ABI 73).
    ///
    /// **Mutation.** Drop `(!held.snapshot || positions == held.positions)`: the snapshot handle
    /// attaches at 1,024.
    #[test]
    fn a_snapshot_handle_attaches_only_at_its_own_positions() {
        let mut held = SharedPrefix {
            blocks: vec![0; 128],
            positions: 2048,
            scope: tenta_device::plugin::repr::PrefixShareRepr::SCOPE_CONTEXT,
            owner: (1, 1),
            snapshot: true,
            at_own_end: false,
        };
        assert!(attach_admits(&held, 2048, (1, 1)));
        assert!(!attach_admits(&held, 1024, (1, 1)));
        assert!(!attach_admits(&held, 2048, (1, 2)), "another context");
        held.snapshot = false;
        assert!(attach_admits(&held, 1024, (1, 1)));
        assert!(!attach_admits(&held, 1000, (1, 1)), "not whole blocks");
        assert!(!attach_admits(&held, 4096, (1, 1)), "past the handle");
        // a ring's handle (ABI 73): its window stands at its end alone
        held.at_own_end = true;
        assert!(attach_admits(&held, 2048, (1, 1)));
        assert!(
            !attach_admits(&held, 1024, (1, 1)),
            "a ring's handle short of its end"
        );
    }

    /// **The budget changes only while no snapshot is held**, `BUSY` otherwise.
    #[test]
    fn the_snapshot_budget_is_busy_while_snapshots_are_held() {
        assert!(admit_snapshot_budget(0).is_ok());
        let refused = admit_snapshot_budget(3).unwrap_err();
        assert!(matches!(
            refused,
            AmdPluginRefusal::SnapshotsHeld { pages: 3 }
        ));
        assert_eq!(refused.status(), tenta_device::plugin::Status::BUSY);
    }
}

#[cfg(test)]
mod packed_prefill_tests {
    use super::packed_groups_of;

    /// **The narrower chunks of a call pack into passes of the engine's rows, in call order, by
    /// the width each chunk's own pass is cut at** (TF-P02-100): a chunk of a whole pass or more,
    /// or of one token, is no group's, and a group is two chunks or more.
    ///
    /// **Mutation caught:** packing a full chunk with another, packing by real tokens rather than
    /// the chunk's own width (a 17-token chunk is a 32-row run), or keeping groups of one.
    /// **Whole chunks pack in powers of two where a pass holds several** (a routed-stream model's 2,048-row pass of
    /// 256-row chunks): eight are one pass, five a pass of four and one alone, three a pair and one alone, beside the
    /// narrower chunks' own first fit; a pass of one chunk packs none.
    ///
    /// **Mutation caught:** a group of three or five whole chunks (a pass padded past its runs), a whole chunk packed
    /// where the pass is the chunk, or a whole chunk lost from the call.
    #[test]
    fn whole_chunks_pack_in_powers_of_two_where_the_pass_holds_several() {
        assert_eq!(
            packed_groups_of([256; 8], 256, 2_048, 16, None),
            vec![(0..8).collect::<Vec<_>>()]
        );
        assert_eq!(
            packed_groups_of([256; 5], 256, 2_048, 16, None),
            vec![vec![0, 1, 2, 3]]
        );
        assert_eq!(
            packed_groups_of([256, 100, 256, 256, 40], 256, 2_048, 16, None),
            vec![vec![0, 2], vec![1, 4]]
        );
        assert_eq!(
            packed_groups_of([256; 16], 256, 2_048, 16, None),
            vec![(0..8).collect::<Vec<_>>(), (8..16).collect::<Vec<_>>()]
        );
        assert!(packed_groups_of([256; 4], 256, 256, 16, None).is_empty());
    }

    #[test]
    fn chunks_pack_first_fit_by_their_own_widths() {
        // widths 128, 64, -, 32, -, 128, 16, 64
        let lengths = [100, 40, 256, 17, 1, 128, 9, 33];
        assert_eq!(
            packed_groups_of(lengths, 256, 256, 16, None),
            vec![vec![0, 1, 3, 6], vec![5, 7]]
        );
        // a pass of 128 rows takes a 128-row run alone, so it is no group's
        assert_eq!(
            packed_groups_of(lengths, 256, 128, 16, None),
            vec![vec![1, 3, 6]]
        );
        assert!(packed_groups_of([300, 256, 1], 256, 256, 16, None).is_empty());
        assert!(packed_groups_of([100], 256, 256, 16, None).is_empty());
        // the dense engine's runs are its head tile wide: two to a pass
        assert_eq!(
            packed_groups_of([17, 100, 40, 129], 256, 256, 128, None),
            vec![vec![0, 1]]
        );
        // the FP8 prompt mode's pass: two 620-token prompts are two 1024-row runs of one pass
        assert_eq!(
            packed_groups_of([620, 700], 2048, 2048, 16, Some(256)),
            vec![vec![0, 1]]
        );
        // under the FP8 prompt mode's split a narrow run packs only into a pass under 256 rows,
        // a wide one only with wide ones: 32 + 64 in a 128-row pass, the 128-row run alone; past
        // 256 rows a group takes a run only while its rows stay a power of two, so 256 + 512 rows
        // (a 1024-row pass) is no group, and 256 + 256 + 512 is one
        assert_eq!(
            packed_groups_of([17, 40, 64, 100, 200, 300], 2048, 2048, 16, Some(256)),
            vec![vec![0, 1]]
        );
        assert_eq!(
            packed_groups_of([200, 255, 300, 400], 2048, 2048, 16, Some(256)),
            vec![vec![0, 1, 2]]
        );
        // the differential's twelve prompts: [256, 256, 512, 1024] and [1024, 1024], nothing padded
        assert_eq!(
            packed_groups_of(
                [17, 40, 64, 100, 128, 200, 255, 300, 400, 513, 620, 700],
                2048,
                2048,
                16,
                Some(256)
            ),
            vec![vec![0, 1], vec![5, 6, 7, 9], vec![10, 11]]
        );
    }
}

/// **The copies of a rank's image that land in its card part** (TF-P02-104 S4): those past it are the
/// codebook, which every rank holds whole in host memory. Refused by name where one straddles the card
/// part.
fn dspine_card_copies(
    whole: &tenta_execution_artifact::DSpineLayout,
    shape: &tenta_execution_artifact::DSpineShape,
    share: &tenta_execution_artifact::DSpineRankShare,
    card_bytes: usize,
) -> Result<Vec<tenta_execution_artifact::DSpineCopy>, String> {
    let text = |error: &dyn std::fmt::Display| error.to_string().replace(' ', "-");
    let cut = tenta_execution_artifact::DSpineLayout::of_rank(shape, share)
        .map_err(|error| text(&error))?;
    let copies = whole
        .rank_copies(&cut, share)
        .map_err(|error| text(&error))?;
    let device: Vec<_> = copies
        .into_iter()
        .filter(|copy| copy.destination < card_bytes)
        .collect();
    if device.iter().any(|copy| {
        copy.destination + copy.length > card_bytes || copy.source >= whole.device_bytes()
    }) {
        return Err("a-rank-copy-straddles-the-card-part".to_owned());
    }
    Ok(device)
}

/// What a split of a DSpine drafter over a group is cut by ([`finish_dspine_split`]).
struct DSpineSplitPlan<'a> {
    whole: &'a tenta_execution_artifact::DSpineLayout,
    shape: &'a tenta_execution_artifact::DSpineShape,
    rank_shape: &'a tenta_execution_artifact::DSpineShape,
    shares: &'a [tenta_execution_artifact::DSpineRankShare],
    card_bytes: usize,
    codebook: &'a [u8],
    dims: (usize, usize, usize),
    region: u64,
    slot_bytes: u64,
    bf16: bool,
    /// How the whole drafter's rings were housed: every rank's are housed alike.
    rings: crate::kernels::ring_cache::RingMode,
}

/// **The split finished once the whole drafter is taken apart** (TF-P02-104 S4): the drafting rank's image
/// streamed from `whole_image` on its card, every rank's drafter made over its image, one slot region a card
/// mapped into every other card, and every rank's drafter attached with its exchange (the drafting rank's
/// with its walk). A failure leaves no rank attached.
fn finish_dspine_split(
    engines: &mut [&mut ScheduleEngine],
    mut images: Vec<crate::memory::MemoryBuffer>,
    whole_image: &crate::memory::MemoryBuffer,
    plan: DSpineSplitPlan<'_>,
) -> Result<(), String> {
    use crate::kernels::dspine::{DSpineDrafter, DSpineExchange};
    let text = |error: &dyn std::fmt::Display| error.to_string().replace(' ', "-");
    let ranks = engines.len();
    let last = ranks - 1;
    let mut image =
        crate::kernels::dspine::image_buffer(engines[last].card(), plan.card_bytes as u64)
            .map_err(|error| text(&error))?;
    let device = dspine_card_copies(plan.whole, plan.shape, &plan.shares[last], plan.card_bytes)?;
    let ranges: Vec<(usize, usize)> = device
        .iter()
        .map(|copy| (copy.source, copy.length))
        .collect();
    engines[last]
        .stream_drafter_ranges(whole_image.va(), &ranges, |index, bytes| {
            image.write(device[index].destination, bytes)
        })
        .map_err(|error| text(&error))?;
    images.push(image);
    let mut drafters = Vec::with_capacity(ranks);
    for (rank, (engine, image)) in engines.iter().zip(images).enumerate() {
        let head_rows = if rank == last {
            plan.shape.vocabulary as usize / ranks
        } else {
            0
        };
        drafters.push(
            DSpineDrafter::resident_with_rings(
                engine.card(),
                plan.rank_shape.clone(),
                image,
                plan.codebook.to_vec(),
                plan.dims,
                head_rows,
                plan.rings,
            )
            .map_err(|error| text(&error))?,
        );
    }
    // **The slots: one region a card, mapped into every other card** (one address space a process, so a
    // region's address is the same on every card)
    let mut regions = Vec::with_capacity(ranks);
    let mut fresh = Vec::with_capacity(ranks);
    for engine in engines.iter_mut() {
        let (va, new) = engine
            .drafter_slots(plan.region)
            .map_err(|error| text(&error))?;
        regions.push(va);
        fresh.push(new);
    }
    for (rank, engine) in engines.iter().enumerate() {
        if !fresh[rank] {
            continue;
        }
        for (other, peer) in engines.iter().enumerate() {
            if other != rank {
                engine.map_drafter_slots(peer.card()).map_err(|error| {
                    format!("slots-of-rank-{rank}-into-{other}:{}", text(&error))
                })?;
            }
        }
    }
    let mut attached = 0;
    let mut outcome = Ok(());
    for (rank, drafter) in drafters.into_iter().enumerate() {
        let mut boxed = Box::new(crate::kernels::drafter::Drafter::DSpine(drafter));
        let exchange = DSpineExchange {
            ranks,
            rank,
            bf16: plan.bf16,
            regions: regions.clone(),
            slot_bytes: plan.slot_bytes,
        };
        let set = boxed
            .dspine_mut()
            .map_or(Ok(()), |spine| spine.set_exchange(Some(exchange)));
        let result = set.and_then(|()| {
            engines[rank]
                .attach_drafter_walking(boxed, rank == last)
                .map_err(|(error, _)| error)
        });
        if let Err(error) = result {
            outcome = Err(text(&error));
            break;
        }
        attached += 1;
    }
    if outcome.is_err() {
        for engine in engines.iter_mut().take(attached) {
            drop(engine.detach_drafter());
        }
    }
    outcome
}

/// **The card tests' road to the one byte budget** until a pool kind on the wire selects it (S2):
/// a load begun while it is on cuts its mixed engines under [`tenta_cache::one_budget::PoolMode::OneBudget`].
/// Process-wide, so a test that turns it on holds the plugin lock and turns it off again.
/// **The card tests' host KV store** until the host writes the plan role (S2): a load begun while it
/// is non-zero under the one byte budget cuts its pool's host tier of that many bytes. Process-wide,
/// so a test that sets it holds the plugin lock and clears it again.
#[cfg(test)]
pub(crate) mod kv_host_store_for_tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    static BYTES: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn bytes() -> u64 {
        BYTES.load(Ordering::SeqCst)
    }

    pub(crate) fn set(bytes: u64) {
        BYTES.store(bytes, Ordering::SeqCst);
    }
}

/// **The card tests' key/value disk tier** (a card test loads under no host plan): a load begun
/// while it is set, under the one byte budget with a host store and a disk
/// directory, opens a tier of that many bytes, sealed or not. Process-wide, so a test that sets it
/// holds the plugin lock and clears it again.
#[cfg(test)]
pub(crate) mod kv_disk_store_for_tests {
    use std::sync::Mutex;

    static ASKED: Mutex<Option<(u64, bool)>> = Mutex::new(None);

    pub(crate) fn asked() -> Option<(u64, bool)> {
        ASKED.lock().ok().and_then(|asked| *asked)
    }

    pub(crate) fn set(asked: Option<(u64, bool)>) {
        if let Ok(mut held) = ASKED.lock() {
            *held = asked;
        }
    }
}

#[cfg(test)]
pub(crate) mod one_budget_for_tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    static ON: AtomicBool = AtomicBool::new(false);

    pub(crate) fn on() -> bool {
        ON.load(Ordering::SeqCst)
    }

    pub(crate) fn set(on: bool) {
        ON.store(on, Ordering::SeqCst);
    }
}

/// **The placement report's store figures** (ABI 61): the store's slots, and its free slots the slots
/// less the blocks it holds, never past the slots (the rule `PlacementReportRepr::admit` holds).
#[cfg(test)]
mod store_figures_tests {
    use super::{AmdPluginRefusal, one_cache, one_store, store_figures};

    /// **Mutation.** Answer the held blocks as free, or the free slots past the slots: this fails.
    #[test]
    fn the_store_answers_its_slots_and_the_slots_no_block_holds() {
        assert_eq!(store_figures(1_000, 0), (1_000, 1_000));
        assert_eq!(store_figures(1_000, 264), (1_000, 736));
        assert_eq!(store_figures(1_000, 1_000), (1_000, 0));
        assert_eq!(store_figures(0, 0), (0, 0));
        // a held count past the slots (never answered) still keeps free within the slots
        assert_eq!(store_figures(10, 12), (10, 0));
    }

    /// **A group whose cards hold different stores is refused at the load, by name** (`one_store`, beside
    /// `cut_host_store_to`): one store on every card (or none on any) loads.
    ///
    /// **Mutation.** Compare only the first two cards, or answer the first card's: this fails.
    #[test]
    fn a_group_of_unequal_stores_is_refused_at_the_load() {
        assert!(one_store([16_127, 16_127].into_iter()).is_ok());
        assert!(one_store([0, 0, 0].into_iter()).is_ok());
        assert!(one_store(std::iter::empty()).is_ok());
        let refused = one_store([16_127, 16_127, 16_000].into_iter()).expect_err("refused");
        assert_eq!(
            refused,
            AmdPluginRefusal::SpanRefused(
                "group_store_differs: card 2 holds a host store of 16000 slots and the first card \
                 16127; a group serves one store"
                    .to_owned()
            )
        );
        assert!(
            one_store([0, 64].into_iter()).is_err(),
            "a store on one card only"
        );
    }

    /// **A model whose stages or ranks cut different cache pairs is refused at the seal, by name**
    /// (`one_cache`, 2026-11-19): the effective plan answers the cache roles from stage zero's cut,
    /// so it must be every engine's.
    ///
    /// **Mutation.** Compare only the first two engines, or answer the first engine's: this fails.
    #[test]
    fn a_model_of_unequal_cache_pairs_is_refused_at_the_seal() {
        use crate::kernels::catalogue::CacheStreams;
        assert!(one_cache([CacheStreams::FP8; 4].into_iter()).is_ok());
        assert!(one_cache([CacheStreams::HALF].into_iter()).is_ok());
        assert!(one_cache(std::iter::empty()).is_ok());
        let refused =
            one_cache([CacheStreams::FP8, CacheStreams::FP8, CacheStreams::HALF].into_iter())
                .expect_err("refused");
        assert!(
            matches!(&refused, AmdPluginRefusal::SpanRefused(why) if why.starts_with("cache_differs: engine 2 ")),
            "{refused:?}"
        );
    }
}

/// **A `prefill_rows` call refused before any group or chunk ran answers its refusal**
/// ([`prefill_rows_failure`], the ordinary `BUSY` contract).
#[cfg(test)]
mod prefill_rows_failure_tests {
    use super::{AmdPluginRefusal, prefill_rows_failure};
    use tenta_device::plugin::status::Status;

    /// **An ordinary `BUSY` before anything ran is the call's `BUSY`; once a group or chunk ran, or
    /// for any other refusal, the call is `PARTIAL`**; a prompt's own `PARTIAL` is kept as it was.
    ///
    /// **Mutation.** Answer `PARTIAL` for every failure (the road before): the first assertion
    /// fails; drop the `ran` guard: the second does.
    #[test]
    fn a_shortfall_before_any_chunk_is_busy_and_after_one_partial() {
        let short = || AmdPluginRefusal::PoolRoomShort("bytes_short=4096".to_owned());
        let before = prefill_rows_failure(false, short());
        assert_eq!(before, short());
        assert_eq!(before.status(), Status::BUSY);
        assert_eq!(
            prefill_rows_failure(true, short()).status(),
            Status::PARTIAL
        );
        let dry = AmdPluginRefusal::StatePagesDry("every page is held".to_owned());
        assert_eq!(prefill_rows_failure(false, dry.clone()), dry);
        for other in [
            AmdPluginRefusal::Device("a fault inside a dispatch".to_owned()),
            AmdPluginRefusal::CacheRefused("a frozen block".to_owned()),
        ] {
            assert!(matches!(
                prefill_rows_failure(false, other),
                AmdPluginRefusal::PrefillRowsPartial(_)
            ));
        }
        let prompt = AmdPluginRefusal::PromptPartial("after 1 passes".to_owned());
        assert_eq!(prefill_rows_failure(false, prompt.clone()), prompt);
    }
}

/// **A vision tower word's refusals cross by their type** ([`vision_word_refusal`]): an image's
/// rows past the region by a fixed rule, every other refusal of the call by its words.
#[cfg(test)]
mod vision_word_refusal_tests {
    use super::vision_word_refusal;
    use crate::kernels::vision_model::{
        ImageWindow, VisionSeat, VisionWordRefusal, WindowFrame, admit_window,
    };
    use crate::plugin::error::AmdPluginRefusal;
    use crate::plugin::reason::record_of;
    use tenta_device::plugin::repr::{FEATURE_WINDOW_FLAG_IMAGE_PATCHES, RefusalReasonRepr};
    use tenta_device::plugin::status::Status;

    fn window(w: u16, h: u16) -> ImageWindow {
        ImageWindow {
            flags: FEATURE_WINDOW_FLAG_IMAGE_PATCHES,
            cut_ms: 0,
            bins: 768,
            frames: u32::from(w) * u32::from(h),
            grid_width: w,
            grid_height: h,
        }
    }

    fn admitted(image: ImageWindow, rows: usize) -> Result<usize, VisionWordRefusal> {
        let seat = VisionSeat {
            rows,
            windows: Vec::new(),
            consumed: 0,
        };
        admit_window(
            &image,
            image.frames as usize * image.bins as usize,
            &WindowFrame::of_qwen(768, 4096),
            &seat,
        )
    }

    /// **Rows past the region record `OTHER` by a fixed rule; a window the tower does not take its
    /// words**: the admission's `image-rows-past-the-region` (its sentence says "exceed") crosses as
    /// `SpeechInputRefused`, an odd grid as `SpeechRefused`, both `INVALID` with the sentence
    /// unchanged; a refusal of the call that says "width" keeps `UNSUPPORTED_WIDTH`.
    ///
    /// **Mutation.** Map `RowsPastRegion` to `SpeechRefused` (the road before 57a8f9503): its code is
    /// `MEMORY` and the first assertions fail; map every `Invalid` to `SpeechInputRefused` (the road
    /// of 57a8f9503): the grid crosses as `SpeechInputRefused` and the width sentence records `OTHER`.
    #[test]
    fn rows_past_the_region_are_fixed_and_every_other_invalid_keeps_its_words() {
        let past = vision_word_refusal(admitted(window(8, 6), 8181).expect_err("past the region"));
        assert_eq!(
            past,
            AmdPluginRefusal::SpeechInputRefused(
                "image-rows-past-the-region: 8181 rows held and 12 more exceed the 8192 a seat holds"
                    .to_owned()
            )
        );
        assert_eq!(
            record_of(&past).map(|record| record.code),
            Some(RefusalReasonRepr::OTHER)
        );
        let grid = vision_word_refusal(admitted(window(7, 6), 0).expect_err("an odd side"));
        assert!(
            matches!(&grid, AmdPluginRefusal::SpeechRefused(why) if why.starts_with("a 7 x 6 grid")),
            "{grid:?}"
        );
        let width = vision_word_refusal(VisionWordRefusal::Invalid(
            "vision tower shape: a feed-forward width not a multiple of 16".to_owned(),
        ));
        assert_eq!(
            record_of(&width).map(|record| record.code),
            Some(RefusalReasonRepr::UNSUPPORTED_WIDTH)
        );
        for refusal in [&past, &grid, &width] {
            assert_eq!(refusal.status(), Status::INVALID, "{refusal:?}");
        }
    }
}

/// **What an acquire that took nothing records** ([`SeatShort`]): a state record the one byte budget
/// could not back names its bytes, a pool with no free slot its own `OTHER` record.
#[cfg(test)]
mod seat_short_tests {
    use super::SeatShort;
    use crate::kernels::schedule::StatePageTake;
    use crate::plugin::error::AmdPluginRefusal;
    use crate::plugin::reason::record_of;
    use tenta_device::plugin::repr::{RefusalReasonRepr, SeatAcquireRepr};
    use tenta_device::plugin::status::Status;

    /// **A dry record writes `records-short bytes=<N> need=state` (code `MEMORY`), a slot-count
    /// shortfall none; both answer `EXHAUSTED_STATE_PAGES`.**
    ///
    /// **Mutation.** Record the shortfall for a pool with no free slot, drop the bytes, or answer
    /// another exhausted code for either: this fails.
    #[test]
    fn a_dry_record_names_its_bytes_and_a_slot_shortfall_nothing() {
        assert!(StatePageTake::Taken.taken());
        assert!(!StatePageTake::NoSlot.taken());
        assert!(!StatePageTake::RecordDry { bytes: 1 }.taken());
        let dry = SeatShort::of_state_pages(StatePageTake::RecordDry { bytes: 83_886_080 });
        assert_eq!(dry.exhausted, SeatAcquireRepr::EXHAUSTED_STATE_PAGES);
        let record = dry.record().expect("a record");
        assert_eq!(
            record,
            AmdPluginRefusal::RecordsShort {
                bytes: 83_886_080,
                need: "state"
            }
        );
        let written = record_of(&record).expect("a reason");
        assert_eq!(written.code, RefusalReasonRepr::MEMORY);
        assert_eq!(
            written.text(),
            Some("records-short bytes=83886080 need=state")
        );
        assert_eq!(record.status(), Status::BUSY);
        let no_slot = SeatShort::of_state_pages(StatePageTake::NoSlot);
        assert_eq!(no_slot.exhausted, SeatAcquireRepr::EXHAUSTED_STATE_PAGES);
        assert_eq!(no_slot.record(), None);
        // the acquire's own record: the dry record, or the slots held (code `OTHER`), never none
        assert_eq!(dry.acquire_record(), record);
        let held = record_of(&no_slot.acquire_record()).expect("a reason");
        assert_eq!(held.code, RefusalReasonRepr::OTHER);
        assert_eq!(
            held.text(),
            Some("state-pages: every slot of the pool is held by an acquired seat")
        );
        assert_eq!(no_slot.acquire_record().status(), Status::BUSY);
    }
}

/// The row a word that always answers one writes into: a decode token's, a Whisper window's
/// (`step_chunk` gives them a scratch row where none is asked).
fn answered<'a>(into: &'a mut Option<&mut [f32]>) -> io::Result<&'a mut [f32]> {
    into.as_deref_mut()
        .ok_or_else(|| io::Error::other("a decode token or a Whisper window answers its row"))
}

/// The row a spanned decode token writes into (`step_chunk` gives it a scratch row where none is
/// asked).
pub(super) fn decode_row(into: Option<&mut [f32]>) -> AmdPluginResult<&mut [f32]> {
    into.ok_or(AmdPluginRefusal::MalformedStepPayload(
        "a decode token answers its row",
    ))
}

/// **A spanned prompt's row into `into`**, where its word asks for one: the last piece's row, of
/// the model's vocabulary; a prompt that asks for none ran no head and answers nothing.
pub(super) fn answer_row(into: Option<&mut [f32]>, row: Option<Vec<f32>>) -> AmdPluginResult<()> {
    let Some(into) = into else {
        return Ok(());
    };
    let row = row.ok_or(AmdPluginRefusal::NoResidentModel(
        "a step that decides a token answers a logits row",
    ))?;
    if row.len() != into.len() {
        return Err(AmdPluginRefusal::NoResidentModel(
            "the engine answered a row that is not this model's vocabulary",
        ));
    }
    into.copy_from_slice(&row);
    Ok(())
}
