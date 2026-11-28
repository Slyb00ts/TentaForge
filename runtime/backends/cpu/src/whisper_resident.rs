// =============================================================================
// File: whisper_resident.rs
// Description: The CPU's resident Whisper model (TF-P02-118 slice 3): the begin-time charges of a whisper-encoder-decoder manifest, the sealed model read in place from its arena with one seat (self cache and cross region) per policy seat, and the words over it — ABI 31 group 32 (encode_features, get_cross_region, drop_cross), the TFS2 decoder step through execute, and the seat words.
// Example: let positions = encode_features(&mut backend, executable, &seat, &window)?;
// =============================================================================

//! **What this module is.** The plugin side of [`crate::whisper_engine`]: the load path is the
//! shared resident one (`encoder_load`'s begin, write and seal, with every chunk checked against the
//! manifest's leaves), and this module supplies what differs for profile kind 8 — the charges the
//! begin reserves, the model and seats the seal builds, and the words. The engine reads the sealed
//! weights arena in place.
//!
//! **Charges.** A seat holds its self-attention cache at the served window and its cross region
//! (`SpeechMetadata::seat_bytes`'s rule: `layers x 2 x positions x text_state x 2` each), allocated at
//! the seal so no word allocates them. The encoder's and the decoder's working buffers are counted
//! once a seat ([`working_bytes`]): a seat's engine work runs without the backend's lock, so every
//! seat may be computing at once, and one seat runs one word at a time (it is claimed).

use crate::encoder_load::CpuResidentError;
use crate::executor::CpuBackend;
use crate::memory_budget::charge;
use crate::whisper_engine::{WhisperModel, WhisperRefusal, WhisperSeat};
use std::sync::Arc;
use tenta_device::plugin::api::ExecuteResultRepr;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    BackendSubmitIdentity, CrossRegionRepr, ExecutableHandle, ExecutionBufferRepr,
    FeatureWindowInput, ModelSnapshotRepr, STEP_PAYLOAD_SEAT_HEADER_BYTES, STEP_PAYLOAD_SEAT_MAGIC,
    SeatContextRepr, WorkspacePolicyRepr,
};
use tenta_execution_artifact::{ExecutionManifest, ResidentProfileKind};

/// The most tokens one decoder step carries: the decoder's whole context at most.
pub(crate) const MAX_STEP_TOKENS: usize = 4096;

fn invalid(reason: impl Into<String>) -> CpuResidentError {
    CpuResidentError::invalid(reason)
}

fn refused(error: WhisperRefusal) -> CpuResidentError {
    match error {
        WhisperRefusal::Busy(reason) => CpuResidentError::busy(reason),
        WhisperRefusal::Invalid(reason) => CpuResidentError::invalid(reason),
        WhisperRefusal::OutOfMemory(reason) => CpuResidentError::busy(reason),
    }
}

/// Whether a profile kind is the speech profile this module serves.
pub(crate) const fn is_whisper(kind: ResidentProfileKind) -> bool {
    matches!(kind, ResidentProfileKind::WhisperEncoderDecoder)
}

/// **The geometry a manifest's tensors declare**, read before any chunk: the dimensions of the
/// position tables, the first convolution and the token embedding, and the block count of each
/// stack. The seal holds the admitted metadata's speech block to the same figures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ManifestGeometry {
    pub mel_bins: u64,
    pub audio_context: u64,
    pub audio_state: u64,
    pub audio_layers: u64,
    pub text_context: u64,
    pub text_state: u64,
    pub text_layers: u64,
    pub vocabulary: u64,
}

impl ManifestGeometry {
    pub(crate) fn of(manifest: &ExecutionManifest) -> Result<Self, CpuResidentError> {
        let dimensions = |name: &str| -> Result<&[u64], CpuResidentError> {
            manifest
                .tensors
                .iter()
                .find(|tensor| tensor.name == name)
                .map(|tensor| tensor.dimensions.as_slice())
                .ok_or_else(|| invalid(format!("the Whisper manifest has no {name}")))
        };
        let pair = |name: &str| -> Result<(u64, u64), CpuResidentError> {
            match dimensions(name)? {
                [inner, outer] => Ok((*inner, *outer)),
                _ => Err(invalid(format!("{name} is not two-dimensional"))),
            }
        };
        let blocks = |stack: &str| {
            (0_u64..)
                .take_while(|layer| {
                    let name = format!("{stack}.blocks.{layer}.attn_ln.weight");
                    manifest.tensors.iter().any(|tensor| tensor.name == name)
                })
                .count() as u64
        };
        let (audio_state, audio_context) = pair("encoder.positional_embedding")?;
        let (text_state, text_context) = pair("decoder.positional_embedding")?;
        let (_, vocabulary) = pair("decoder.token_embedding.weight")?;
        let mel_bins = match dimensions("encoder.conv1.weight")? {
            [3, bins, _] => *bins,
            _ => return Err(invalid("encoder.conv1.weight is not [3, bins, state]")),
        };
        let geometry = Self {
            mel_bins,
            audio_context,
            audio_state,
            audio_layers: blocks("encoder"),
            text_context,
            text_state,
            text_layers: blocks("decoder"),
            vocabulary,
        };
        let widths = [
            geometry.mel_bins,
            geometry.audio_context,
            geometry.audio_state,
            geometry.text_context,
            geometry.text_state,
        ];
        if widths.iter().any(|width| *width == 0 || *width > 1 << 16)
            || geometry.vocabulary == 0
            || geometry.vocabulary > 1 << 24
            || geometry.audio_layers == 0
            || geometry.text_layers == 0
            || geometry.audio_layers + geometry.text_layers > 64
        {
            return Err(invalid("the Whisper manifest's geometry is out of bounds"));
        }
        Ok(geometry)
    }

    /// The bytes of one seat's cross region and of its self cache at `positions`.
    fn seat_bytes(&self, positions: u64) -> (u64, u64) {
        let plane = |at: u64| self.text_layers * 2 * at * self.text_state * 2;
        (plane(self.audio_context), plane(positions))
    }
}

/// **The bytes of the encoder's 8-bit planes** (owner decision of 2026-11-06): the second stem convolution and every block's query, key, value, out, up and down whose width is whole
/// 256-column steps, `Q8` steps of 272 bytes ([`crate::whisper_engine::IntPlane`]). **A second layout of the encoder's weights, held by
/// the model** (the memory contract's C1.1, as the text encoders' prepared Q8 tiles are): promised with the model's charge at the
/// begin ([`plane_charge`], `CpuResidentLoad::prepared_charge`), backed with it at the seal when the plan keeps the integer product,
/// and given back at the seal when it does not; released with the model, which owns the planes (`WhisperModel`).
pub(crate) fn encoder_plane_bytes(g: &ManifestGeometry) -> u64 {
    use crate::whisper_engine::IntPlane;
    let (d, layers) = (g.audio_state as usize, g.audio_layers);
    let one = |rows: usize, columns: usize| IntPlane::bytes_of(rows, columns).unwrap_or(0) as u64;
    one(d, 3 * d) + layers * (4 * one(d, d) + one(4 * d, d) + one(d, 4 * d))
}

/// **The model's charge for the encoder's 8-bit planes**, page charged as the seal backs them (one charge of their bytes).
pub(crate) fn plane_charge(g: &ManifestGeometry, page: u64) -> Result<u64, CpuResidentError> {
    charge(encoder_plane_bytes(g), page).map_err(|e| invalid(format!("{e:?}")))
}

/// **The working buffers of the largest word**, `f32` values counted with the shared cells the
/// products write: the encoder over one window (the two im2col inputs, the convolution outputs,
/// the block's activations and the MLP's hidden layer, each with its product cells, and the cross
/// keys and values of one layer), or a decoder step over the whole served window.
pub(crate) fn working_bytes(g: &ManifestGeometry, positions: u64) -> u64 {
    let frames = 2 * g.audio_context;
    let p = g.audio_context;
    let encoder = frames * 3 * g.mel_bins * 2
        + frames * g.audio_state * 3
        + p * 3 * g.audio_state * 2
        + p * g.audio_state * 24
        + p * 4 * g.audio_state * 3
        + p * g.text_state * 4;
    let decoder =
        positions * g.text_state * 24 + positions * 4 * g.text_state * 3 + 2 * g.vocabulary;
    4 * encoder.max(decoder)
}

/// **What a Whisper begin reserves for its workspace and, beside the model, for the encoder's planes**: every seat's region,
/// cache and working set (none under one budget, where each seat is a record of `P`), pages charged, and the planes' charge,
/// which the begin adds to the model's ([`plane_charge`]). Answers `(positions, workspace, planes)`; `positions` is the served
/// window, the policy's selected context, which must lie within the decoder's. The room is held to the model, its planes and
/// the seats it must admit together, before anything is reserved.
pub(crate) fn begin_workspace(
    manifest: &ExecutionManifest,
    snapshot: &ModelSnapshotRepr,
    policy: &WorkspacePolicyRepr,
    model: u64,
    room: u64,
    page: u64,
) -> Result<(u64, u64, u64), CpuResidentError> {
    let g = ManifestGeometry::of(manifest)?;
    let positions = policy.selected_context;
    if policy.seats == 0
        || positions == 0
        || positions > g.text_context
        || snapshot.shape.context != g.text_context
        || snapshot.shape.vocabulary != g.vocabulary
        || !matches!(
            policy.pool_kind,
            WorkspacePolicyRepr::POOL_WHOLE
                | WorkspacePolicyRepr::POOL_FIT_DEVICE
                | WorkspacePolicyRepr::POOL_FIT_BUDGET
                | WorkspacePolicyRepr::POOL_ONE_BUDGET
        )
    {
        return Err(invalid(
            "the Whisper seat policy is not one this backend serves",
        ));
    }
    // the encoder's planes are the model's (a second layout of its weights, C1.1), charged with it beside every pool kind
    let planes = plane_charge(&g, page)?;
    // **Under one budget** (ABI 50) the begin reserves no seat (the memory contract's C2.2): every seat, the first
    // included, is a record of `P` made at `acquire_seat` (`seat_lifecycle`); the workspace holds the id-bound tables, and
    // the begin is still held to a model that can serve one request (the room holds the model, its planes and one seat, and
    // `P` holds one seat's record)
    let mode = crate::placement::pool_mode(policy);
    let workspace = workspace_reservation(&g, mode, u64::from(policy.seats), positions, page)?;
    let admitted = if mode == crate::placement::PoolMode::OneBudget {
        let seat = workspace_charge(&g, positions, 1, page)?;
        // a made seat draws the seat alone from `P` (`seat_charges`); the planes are the model's, in the ledger
        crate::seat_lifecycle::admit_one_seat("whisper", policy, seat)?;
        seat.checked_add(workspace)
            .ok_or_else(|| invalid("the Whisper workspace overflows"))?
    } else {
        workspace
    };
    let limit = if policy.pool_kind == WorkspacePolicyRepr::POOL_FIT_BUDGET {
        room.min(policy.pool_value)
    } else {
        room
    };
    if model
        .checked_add(planes)
        .and_then(|held| held.checked_add(admitted))
        .is_none_or(|total| total > limit)
    {
        return Err(CpuResidentError::busy(
            "the Whisper model and its seats exceed the available budget",
        ));
    }
    Ok((positions, workspace, planes))
}

/// **What a Whisper begin reserves for its workspace under `mode`** for `seats` seats (or ids) of `positions` positions:
/// under one budget the id-bound tables alone ([`id_tables`]: every seat a record of `P`, C2.2), under every other pool
/// kind every seat's region, cache and working buffers ([`workspace_charge`]).
pub(crate) fn workspace_reservation(
    g: &ManifestGeometry,
    mode: crate::placement::PoolMode,
    seats: u64,
    positions: u64,
    page: u64,
) -> Result<u64, CpuResidentError> {
    if mode == crate::placement::PoolMode::OneBudget {
        id_tables(seats, page)
    } else {
        workspace_charge(g, positions, seats, page)
    }
}

/// **The page-charged bytes a Whisper workspace of `seats` seats of `positions` positions
/// reserves**: each seat's cross region, self cache and working buffers. The begin's figure under every other pool kind;
/// under one budget, at one seat the record `P` must hold (`seat_lifecycle::admit_one_seat`). The encoder's planes are the
/// model's ([`plane_charge`]), in no seat and in no workspace.
pub(crate) fn workspace_charge(
    g: &ManifestGeometry,
    positions: u64,
    seats: u64,
    page: u64,
) -> Result<u64, CpuResidentError> {
    let (cross, own) = g.seat_bytes(positions);
    let seat = charge(cross, page)
        .and_then(|a| Ok(a + charge(own, page)?))
        .map_err(|e| invalid(format!("{e:?}")))?;
    let working =
        charge(working_bytes(g, positions), page).map_err(|e| invalid(format!("{e:?}")))?;
    seat.checked_add(working)
        .and_then(|per_seat| per_seat.checked_mul(seats))
        .ok_or_else(|| invalid("the Whisper workspace overflows"))
}

/// The epsilon a Whisper shape states (`SpeechMetadata::model_shape`): the layer norms' 1e-5.
const WHISPER_EPSILON_BITS: u32 = 0x3727_c5ac;

/// **The Whisper releases a shape names, with the geometry the shape does not carry**: the shape a
/// speech block determines (`SpeechMetadata::model_shape`) is the decoder's widths and the two
/// stacks' layers together, so the encoder's mel bins, window and state and the split of the layers
/// are this table's, one row a release of OpenAI's Whisper (`n_mels`, `n_audio_layer`,
/// `n_text_layer` of its published hyperparameters; every release's audio window is 1,500 frames
/// and its audio state its text state): `(text_state, text_heads, layers, vocabulary, mel_bins,
/// audio_layers)`. The English-only releases are the multilingual rows with a vocabulary of 51,864.
const WHISPER_RELEASES: [(u64, u64, u64, u64, u64, u64); 11] = [
    (384, 6, 8, 51_865, 80, 4),      // tiny
    (384, 6, 8, 51_864, 80, 4),      // tiny.en
    (512, 8, 12, 51_865, 80, 6),     // base
    (512, 8, 12, 51_864, 80, 6),     // base.en
    (768, 12, 24, 51_865, 80, 12),   // small
    (768, 12, 24, 51_864, 80, 12),   // small.en
    (1024, 16, 48, 51_865, 80, 24),  // medium
    (1024, 16, 48, 51_864, 80, 24),  // medium.en
    (1280, 20, 64, 51_865, 80, 32),  // large, large-v2
    (1280, 20, 64, 51_866, 128, 32), // large-v3
    (1280, 20, 36, 51_866, 128, 32), // large-v3-turbo
];

/// **The geometry of the Whisper release `shape` names** ([`WHISPER_RELEASES`]), or `None` for a
/// shape that is not one: the planning word (ABI 50) has the shape alone, not the manifest the begin
/// reads its geometry from.
pub(crate) fn release_geometry(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
) -> Option<ManifestGeometry> {
    if shape.rotary_dim != 0
        || shape.rope_base_bits != 0
        || shape.epsilon_bits != WHISPER_EPSILON_BITS
        || shape.recurrence_present != 0
        || shape.context != 448
        || shape.kv_elements != shape.hidden
        || shape.feed_forward != 4 * shape.hidden
        || shape.query_heads != shape.kv_heads
        || shape.query_heads == 0
        || shape.head_dim * shape.query_heads != shape.hidden
    {
        return None;
    }
    WHISPER_RELEASES
        .iter()
        .find(|(state, heads, layers, vocabulary, _, _)| {
            (*state, *heads, *layers, *vocabulary)
                == (
                    shape.hidden,
                    shape.query_heads,
                    shape.layers,
                    shape.vocabulary,
                )
        })
        .map(
            |(state, _, layers, vocabulary, mel_bins, audio_layers)| ManifestGeometry {
                mel_bins: *mel_bins,
                audio_context: 1_500,
                audio_state: *state,
                audio_layers: *audio_layers,
                text_context: 448,
                text_state: *state,
                text_layers: layers - audio_layers,
                vocabulary: *vocabulary,
            },
        )
}

/// **The id-bound tables of a Whisper workspace of `seats` ids** ([`crate::seat_lifecycle::id_table_bytes`]).
pub(crate) fn id_tables(seats: u64, page: u64) -> Result<u64, CpuResidentError> {
    crate::seat_lifecycle::id_table_bytes(
        seats,
        std::mem::size_of::<Option<WhisperSeat>>() as u64,
        page,
    )
    .ok_or_else(|| invalid("the Whisper id tables overflow"))
}

/// **The working set a one-budget Whisper load holds** (ABI 50, `plan_working_set_bytes` under
/// `pool-accounting`): what its begin reserves for the workspace, the id-bound tables of `seats` ids, no seat (every seat a
/// record of `P`, the memory contract's C2.2); `None` for a shape that is no Whisper release ([`release_geometry`]). The
/// encoder's 8-bit planes are no part of it: they are a second layout of the weights the model holds (C1.1), charged with the
/// model at the begin, and the pricing word answers `weights_prepared_bytes` zero (ABI 51).
pub(crate) fn one_budget_working_set(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
    seats: u64,
    positions: u64,
    page: u64,
) -> Option<Result<tenta_device::plugin::repr::WorkingSetRepr, CpuResidentError>> {
    let g = release_geometry(shape)?;
    Some(working_set(
        &g,
        crate::placement::PoolMode::OneBudget,
        seats,
        positions,
        page,
    ))
}

/// **The working set a Whisper load of the geometry `g` holds under `mode`** (`plan_working_set_bytes`; beside the manifest
/// `g` is its own, [`ManifestGeometry::of`], as the begin reads it): what its begin reserves for the workspace
/// ([`workspace_reservation`]). Under one budget the id-bound tables of `seats` ids, all of it `code` (C1.4); under every
/// other pool kind every seat's working buffers as `pass_scratch` (C1.3) beside its cross region and self cache, which are
/// a seat's state (no part of C1 names them). The encoder's 8-bit planes are no part of it: they are a second layout of
/// the weights the model holds (C1.1), charged with the model at the begin, and the word answers `weights_prepared_bytes`
/// zero (ABI 51).
pub(crate) fn working_set(
    g: &ManifestGeometry,
    mode: crate::placement::PoolMode,
    seats: u64,
    positions: u64,
    page: u64,
) -> Result<tenta_device::plugin::repr::WorkingSetRepr, CpuResidentError> {
    if seats == 0 || positions == 0 || positions > g.text_context {
        return Err(invalid(
            "a Whisper working geometry this backend does not cut (no ids, or a window past the decoder's)",
        ));
    }
    let bytes = workspace_reservation(g, mode, seats, positions, page)?;
    let one_budget = mode == crate::placement::PoolMode::OneBudget;
    // (the CPU's device is host memory: the working set is already the device's, counted once, no host bytes)
    let parts = if one_budget {
        // the id-bound tables
        tenta_pool_runtime::WorkingParts {
            code: vec![bytes],
            allocations: Some(crate::seat_lifecycle::ID_TABLES),
            ..tenta_pool_runtime::WorkingParts::default()
        }
    } else {
        // a seat's cross region, self cache and working buffers; the buffers are its pass's, the cross region and the self
        // cache a seat's state, no part's
        let working = charge(working_bytes(g, positions), page)
            .ok()
            .and_then(|working| working.checked_mul(seats))
            .ok_or_else(|| invalid("the Whisper workspace overflows"))?;
        tenta_pool_runtime::WorkingParts {
            pass_scratch: vec![working],
            unattributed: vec![
                bytes
                    .checked_sub(working)
                    .ok_or_else(|| invalid("the Whisper workspace is less than its buffers"))?,
            ],
            allocations: Some(3 * seats),
            ..tenta_pool_runtime::WorkingParts::default()
        }
    };
    crate::memory_budget::priced(&parts)
}

/// **What a Whisper seal builds**: the model, its seats, the bytes the seats back (the workspace's), the model bytes the seal
/// copied out of the constants, and the page-charged bytes of the encoder's 8-bit planes the model built (the model's, a
/// second layout of its weights; zero when the plan computes the encoder in `f32`).
pub(crate) struct SealedSpeech {
    pub model: Arc<WhisperModel>,
    pub seats: Vec<Option<WhisperSeat>>,
    pub seats_backed: u64,
    pub copied: u64,
    pub planes: u64,
}

/// **The sealed model and its seats**: the model read in place from `weights`, one seat per
/// policy seat at the served window, the bytes they back (held to the begin's workspace reservation), the page-charged bytes
/// of the `f32` vectors the model copied out of `constants` (the model's, which then gives the span back), and of the 8-bit
/// planes the model built (the model's: the caller holds them to the model's promise). Under one budget (`on_demand`,
/// ABI 50) no seat is made here: every id's seat is made by `acquire_seat` (or the first word that names it) as a record of
/// `P`, and the seal backs no workspace byte.
#[allow(clippy::too_many_arguments)]
pub(crate) fn seal(
    metadata: &tenta_execution_artifact::ResidentMetadata,
    manifest: &ExecutionManifest,
    weights: &Arc<Vec<u8>>,
    constants: &[u8],
    compute: crate::encoder_int::Compute,
    seats: u32,
    on_demand: bool,
    positions: usize,
    reserved: u64,
    page: u64,
) -> Result<SealedSpeech, CpuResidentError> {
    let g = ManifestGeometry::of(manifest)?;
    let speech = metadata
        .speech
        .as_ref()
        .ok_or_else(|| invalid("the Whisper metadata has no speech block"))?;
    let declared = ManifestGeometry {
        mel_bins: speech.mel_bins.into(),
        audio_context: speech.audio_context.into(),
        audio_state: speech.audio_state.into(),
        audio_layers: speech.audio_layers.into(),
        text_context: speech.text_context.into(),
        text_state: speech.text_state.into(),
        text_layers: speech.text_layers.into(),
        vocabulary: speech.vocabulary.into(),
    };
    if declared != g {
        return Err(invalid("the Whisper metadata and its manifest disagree"));
    }
    let model =
        WhisperModel::from_resident(metadata, weights, constants, compute).map_err(refused)?;
    let (cross, own) = speech.seat_bytes();
    let own = own / u64::from(speech.text_context) * positions as u64;
    let seat_charge = charge(cross, page)
        .and_then(|a| Ok(a + charge(own, page)?))
        .map_err(|e| invalid(format!("{e:?}")))?;
    let working =
        charge(working_bytes(&g, positions as u64), page).map_err(|e| invalid(format!("{e:?}")))?;
    let planes = charge(model.int_bytes(), page).map_err(|e| invalid(format!("{e:?}")))?;
    let made = if on_demand { 0 } else { seats };
    let backed = seat_charge
        .checked_add(working)
        .and_then(|per_seat| per_seat.checked_mul(u64::from(made)))
        .ok_or_else(|| invalid("the Whisper workspace overflows"))?;
    if backed > reserved {
        return Err(invalid("the Whisper seats exceed the reserved workspace"));
    }
    let mut prepared = Vec::new();
    prepared
        .try_reserve_exact(seats as usize)
        .map_err(|e| CpuResidentError::busy(e.to_string()))?;
    for _ in 0..seats {
        prepared.push(if on_demand {
            None
        } else {
            Some(model.seat(positions).map_err(refused)?)
        });
    }
    let copied = charge(model.copied_bytes(), page).map_err(|e| invalid(format!("{e:?}")))?;
    Ok(SealedSpeech {
        model: Arc::new(model),
        seats: prepared,
        seats_backed: backed,
        copied,
        planes,
    })
}

/// **What one Whisper seat reserves under one budget** (ABI 50), page charged as the begin charges
/// it: its cross region, its self cache at the served window and its working buffers. `None` for every other model
/// and under every other pool kind, whose seats the seal makes. The encoder's planes are no seat's and no workspace's (the
/// model's).
pub(crate) fn seat_charges(row: &crate::encoder_load::CpuResidentLoad) -> Option<u64> {
    row.whisper.as_ref()?;
    if crate::placement::pool_mode(&row.policy) != crate::placement::PoolMode::OneBudget {
        return None;
    }
    let g = ManifestGeometry::of(&row.manifest).ok()?;
    let page = crate::placement::page_bytes();
    workspace_charge(&g, row.positions as u64, 1, page).ok()
}

/// The load of a Whisper seat, with its executable's binding checked when one is named.
fn whisper_load(
    backend: &CpuBackend,
    executable: Option<ExecutableHandle>,
    seat: &SeatContextRepr,
    function: GroupFunction,
) -> Result<u64, CpuResidentError> {
    let load = crate::encoder_runtime::seat_load(backend, seat, function)?;
    if backend.residents().loads[&load].whisper.is_none() {
        return Err(invalid("the seat's model is not a speech model"));
    }
    if let Some(handle) = executable {
        let exe = crate::encoder_runtime::executable(backend, handle)?;
        if exe.invalidated || exe.model != Some((seat.model.0.raw, seat.workspace.0.raw)) {
            return Err(invalid("the executable is not bound to the seat's model"));
        }
    }
    Ok(load)
}

/// Runs `work` on one seat with the seat taken out of its row, and always puts it back: for the
/// short words, under the caller's hold of the backend.
fn with_seat<T>(
    backend: &mut CpuBackend,
    load: u64,
    slot: u32,
    work: impl FnOnce(&WhisperModel, &mut WhisperSeat) -> Result<T, WhisperRefusal>,
) -> Result<T, CpuResidentError> {
    let mut claim = claim(backend, load, slot)?;
    let answer = work(&claim.model, &mut claim.seat);
    restore(backend, claim);
    answer.map_err(refused)
}

/// **A seat taken out of its row for engine work done without the backend's lock** (the encoder
/// and the decoder step run for up to a second; TF-P02-117 keeps no process-wide lock across
/// engine work). The row marks the seat claimed, so its seat words and the model's and
/// workspace's release answer `BUSY` until it is put back, and the backend counts a request, so a
/// drain waits for it.
pub(crate) struct SpeechClaim {
    load: u64,
    slot: u32,
    model: Arc<WhisperModel>,
    seat: WhisperSeat,
}

/// **Whether `slot` of `load` is a one-budget seat with no buffers** (ABI 50): one nobody acquired (the
/// seal makes none under one budget), or one whose record went back to the device's budget while
/// another workspace shares it (`seat_lifecycle::trim`, A12); either holds nothing, and the next word
/// that computes on it makes it. Every other pool kind's seats are the seal's.
fn holds_no_seat_under_one_budget(backend: &CpuBackend, load: u64, slot: u32) -> bool {
    backend.residents().loads.get(&load).is_some_and(|row| {
        crate::placement::pool_mode(&row.policy) == crate::placement::PoolMode::OneBudget
            && (row.acquired.get(slot as usize) == Some(&false)
                || crate::seat_lifecycle::unmade(row, slot as usize))
    })
}

/// **[`claim`] for a word that computes on the seat** (`encode_features` and the steps): under one
/// budget (ABI 50) a seat no word acquired is acquired implicitly first, `BUSY` with nothing taken
/// where `P` or the ledger cannot give its record. Release, truncation and `drop_cross` never
/// acquire: on such a seat they change nothing.
fn claim_to_compute(
    backend: &mut CpuBackend,
    load: u64,
    slot: u32,
) -> Result<SpeechClaim, CpuResidentError> {
    if holds_no_seat_under_one_budget(backend, load, slot)
        && backend
            .residents()
            .loads
            .get(&load)
            .is_some_and(|row| row.claimed.get(slot as usize) == Some(&false))
    {
        crate::seat_lifecycle::ensure(backend, load, &[slot])?;
    }
    claim(backend, load, slot)
}

fn claim(backend: &mut CpuBackend, load: u64, slot: u32) -> Result<SpeechClaim, CpuResidentError> {
    let row = backend
        .residents()
        .loads
        .get(&load)
        .ok_or_else(|| invalid("the speech load"))?;
    if row
        .claimed
        .get(slot as usize)
        .is_none_or(|claimed| *claimed)
    {
        return Err(CpuResidentError::busy("the speech seat is in use"));
    }
    backend.begin_encoder_request()?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the speech load"))?;
    let taken = row.whisper.clone().zip(
        row.speech_seats
            .get_mut(slot as usize)
            .and_then(Option::take),
    );
    let Some((model, seat)) = taken else {
        backend.finish_encoder_request();
        return Err(CpuResidentError::busy("the speech seat is in use"));
    };
    if let Some(claimed) = row.claimed.get_mut(slot as usize) {
        *claimed = true;
    }
    Ok(SpeechClaim {
        load,
        slot,
        model,
        seat,
    })
}

/// **Engine work on a claimed seat, a panic contained**: the claim is always put back, and a seat
/// whose work panicked is left holding neither a region nor positions (ADR-0013 amendment: a
/// failure inside the encoder leaves the seat with no cross region), answered `PANIC`.
fn guarded<T>(
    claim: &mut SpeechClaim,
    work: impl FnOnce(&WhisperModel, &mut WhisperSeat) -> Result<T, CpuResidentError>,
) -> Result<T, CpuResidentError> {
    let model = Arc::clone(&claim.model);
    let seat = &mut claim.seat;
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&model, seat))) {
        Ok(answer) => answer,
        Err(_) => {
            model.drop_cross(&mut claim.seat);
            Err(CpuResidentError::panicked(
                "the speech engine panicked; the seat holds nothing",
            ))
        }
    }
}

fn restore(backend: &mut CpuBackend, claim: SpeechClaim) {
    let (load, slot) = (claim.load, claim.slot);
    if let Some(row) = backend.residents_mut().loads.get_mut(&claim.load) {
        if let Some(home) = row.speech_seats.get_mut(claim.slot as usize) {
            *home = Some(claim.seat);
        }
        if let Some(claimed) = row.claimed.get_mut(claim.slot as usize) {
            *claimed = false;
        }
    }
    backend.finish_encoder_request();
    // a seat a failed word made and left empty goes back where another workspace shares the device's budget (ABI 50,
    // A12); a seat holding a region, positions or a promise is left as it is
    crate::seat_lifecycle::trim_all(
        backend,
        load,
        &[slot],
        crate::seat_lifecycle::SpareGrowth::WhenAPromiseWaits,
    );
}

/// **`encode_features`** (ABI 31, function 480): the seat is claimed under the lock, the encoder
/// runs without it, and the seat is put back.
pub(crate) fn encode_features(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    window: &FeatureWindowInput<'_>,
) -> Result<u64, CpuResidentError> {
    let mut claim = {
        let mut backend = crate::executor::backend();
        let load = whisper_load(
            &backend,
            Some(executable),
            seat,
            GroupFunction::EncodeFeatures,
        )?;
        claim_to_compute(&mut backend, load, seat.slot)?
    };
    let answer = guarded(&mut claim, |model, seat| {
        model
            .encode_features(
                seat,
                window.bins as usize,
                window.frames as usize,
                window.values,
            )
            .map_err(refused)
    });
    restore(&mut crate::executor::backend(), claim);
    answer
}

/// **`get_cross_region`** (ABI 31, function 481).
pub(crate) fn get_cross_region(
    backend: &CpuBackend,
    seat: &SeatContextRepr,
) -> Result<CrossRegionRepr, CpuResidentError> {
    let load = whisper_load(backend, None, seat, GroupFunction::GetCrossRegion)?;
    let model = backend.residents().loads[&load]
        .whisper
        .clone()
        .ok_or_else(|| invalid("the speech model"))?;
    let facts = model.cross_region();
    Ok(CrossRegionRepr {
        struct_size: std::mem::size_of::<CrossRegionRepr>(),
        needs_cross: u32::from(facts.needs_cross),
        bins: facts.bins,
        frames: facts.frames,
        cross_positions: facts.cross_positions,
        bytes: facts.bytes,
        flags: 0,
        row_width: 0,
    })
}

/// **`drop_cross`** (ABI 31, function 482): the region and the decoder positions that attended to
/// it are released; the seat's reservation stays.
pub(crate) fn drop_cross(
    backend: &mut CpuBackend,
    seat: &SeatContextRepr,
) -> Result<(), CpuResidentError> {
    let load = whisper_load(backend, None, seat, GroupFunction::DropCross)?;
    // a one-budget seat with no buffers holds no region: nothing to drop, and nothing is made
    if holds_no_seat_under_one_budget(backend, load, seat.slot) {
        return Ok(());
    }
    with_seat(backend, load, seat.slot, |model, held| {
        model.drop_cross(held);
        Ok(())
    })
    // a seat left holding nothing gives its record back where another workspace shares the budget (A12): the claim's
    // `restore` trims it
}

/// **The seat words on a speech seat**: a truncation keeps the region and cuts the decoder back
/// (`positions` within what it holds); a release drops both. Answers the positions held after.
pub(crate) fn clear(
    backend: &mut CpuBackend,
    seat: &SeatContextRepr,
    function: GroupFunction,
    positions: u64,
) -> Result<u64, CpuResidentError> {
    let load = whisper_load(backend, None, seat, function)?;
    // a one-budget seat with no buffers holds nothing: a release or a cut to zero changes nothing,
    // and nothing is made (as the decoders' seat words)
    if holds_no_seat_under_one_budget(backend, load, seat.slot) {
        // a release gives back the promise such a seat may hold (one nobody acquired, or an acquired seat whose record went
        // back under a shared budget), and its holds fall with it (A12)
        if function == GroupFunction::ReleaseSeat
            && let Some(row) = backend.residents_mut().loads.get_mut(&load)
            && let (Some(promise), Some(blocks)) = (
                row.promises.get_mut(seat.slot as usize),
                row.held.get_mut(seat.slot as usize),
            )
        {
            *promise = 0;
            *blocks = 0;
            crate::seat_lifecycle::settle(backend, load);
        }
        return if function == GroupFunction::ReleaseSeat || positions == 0 {
            Ok(0)
        } else {
            Err(invalid(
                "a speech seat with no buffers (nobody acquired it, or its record went back) holds no positions",
            ))
        };
    }
    let held = with_seat(backend, load, seat.slot, |model, held| {
        if function == GroupFunction::ReleaseSeat {
            model.drop_cross(held);
            return Ok(0);
        }
        held.truncate(usize::try_from(positions).unwrap_or(usize::MAX))?;
        Ok(held.positions() as u64)
    })?;
    // the block bookkeeping the seat words share: a release returns the seat's promise
    if function == GroupFunction::ReleaseSeat
        && let Some(row) = backend.residents_mut().loads.get_mut(&load)
        && let (Some(promise), Some(blocks)) = (
            row.promises.get_mut(seat.slot as usize),
            row.held.get_mut(seat.slot as usize),
        )
    {
        *promise = 0;
        *blocks = 0;
    }
    // the promise's holds fall with it, and a seat left holding nothing gives its record back where another workspace
    // shares the budget (ABI 50, A12); a trim the ledger refuses leaves the seat made, and the word took effect
    crate::seat_lifecycle::settle(backend, load);
    let _ = crate::seat_lifecycle::trim(backend, load, seat.slot as usize);
    Ok(held)
}

/// Whether the seat's model is a speech model.
pub(crate) fn is_speech_seat(backend: &CpuBackend, seat: &SeatContextRepr) -> bool {
    backend
        .residents()
        .models
        .get(&seat.model.0.raw)
        .and_then(|load| backend.residents().loads.get(load))
        .is_some_and(|row| row.whisper.is_some())
}

/// Whether the executable is bound to a speech model.
pub(crate) fn is_speech_executable(backend: &CpuBackend, executable: ExecutableHandle) -> bool {
    crate::encoder_runtime::executable(backend, executable)
        .ok()
        .and_then(|exe| exe.model)
        .and_then(|(model, _)| backend.residents().models.get(&model))
        .and_then(|load| backend.residents().loads.get(load))
        .is_some_and(|row| row.whisper.is_some())
}

/// **One decoder step through `execute`**: the TFS2 payload of the one input buffer names the
/// seat, the first position and the tokens; the logits row of the last token is written,
/// little-endian `f32`, at the start of the one output buffer. A first position before what the
/// seat holds rewinds it there (the decoder has no recurrent state); one past it is refused. The
/// payload is read and the seat claimed under the backend's lock, the step runs without it, and the
/// row is written under it again.
pub(crate) fn execute(
    executable: ExecutableHandle,
    identity: &BackendSubmitIdentity,
    preconditions: &[tenta_device::plugin::repr::StateRepresentationRequirementRepr],
    contracts: usize,
    inputs: &[ExecutionBufferRepr],
    outputs: &[ExecutionBufferRepr],
) -> Result<ExecuteResultRepr, CpuResidentError> {
    let ([input], [output]) = (inputs, outputs) else {
        return Err(invalid(
            "a speech step reads one input and writes one output",
        ));
    };
    let (mut claim, device, first, tokens) = {
        let mut backend = crate::executor::backend();
        if preconditions.is_empty() || contracts == 0 {
            return Err(invalid(
                "an execute carries its preconditions and publication contracts",
            ));
        }
        let exe = crate::encoder_runtime::executable(&backend, executable)?;
        if exe.invalidated {
            return Err(invalid("the executable is invalidated"));
        }
        let (model, workspace) = exe
            .model
            .ok_or_else(|| invalid("the executable is bound to no model"))?;
        let (device, security) = (exe.device, exe.security);
        backend.admit_resident_identity(device, identity)?;
        if security != Some(identity.security) {
            return Err(invalid("the submission's security is not the executable's"));
        }
        let (slot, first, tokens) = seat_step(&backend.resident_buffer_bytes(device, *input)?)?;
        let load = *backend
            .residents()
            .models
            .get(&model)
            .ok_or_else(|| invalid("the speech model"))?;
        let row = &backend.residents().loads[&load];
        if row.workspace != workspace
            || slot >= row.policy.seats
            || row.whisper.is_none()
            || row.model_released
            || row.workspace_released
        {
            return Err(invalid(
                "a speech step names a seat the model does not hold",
            ));
        }
        let vocabulary = row.snapshot.shape.vocabulary as usize;
        if !output.is_writable() || (output.length as usize) < vocabulary * 4 {
            return Err(invalid("a speech step's output holds no whole logits row"));
        }
        // the output is admitted before any work, so a row is never computed and then dropped
        backend.resident_buffer_bytes(device, *output)?;
        (
            claim_to_compute(&mut backend, load, slot)?,
            device,
            first,
            tokens,
        )
    };
    let answer = guarded(&mut claim, |model, seat| step(model, seat, first, &tokens));
    let mut backend = crate::executor::backend();
    restore(&mut backend, claim);
    let row = answer?;
    let mut bytes = Vec::with_capacity(row.len() * 4);
    for value in &row {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let written = backend.write_resident_buffer(device, *output, &bytes)?;
    let event = backend.resident_completed_event();
    Ok(ExecuteResultRepr {
        struct_size: std::mem::size_of::<ExecuteResultRepr>(),
        event,
        observed_submission_intent: identity.submission_intent,
        observed_precondition_digest: tenta_device::plugin::conformance::precondition_digest(
            preconditions,
        ),
        observed_security: identity.security,
        output_bytes_written: written,
    })
}

/// A TFS2 payload's seat, first position and tokens.
pub(crate) fn seat_step(payload: &[u8]) -> Result<(u32, usize, Vec<u32>), CpuResidentError> {
    let word = |at: usize| -> Option<u32> {
        payload
            .get(at..at + 4)
            .and_then(|bytes| bytes.try_into().ok())
            .map(u32::from_le_bytes)
    };
    let short = || invalid("a speech step's payload is shorter than its header");
    let (magic, count, slot, reserved) = (
        word(0).ok_or_else(short)?,
        word(4).ok_or_else(short)? as usize,
        word(16).ok_or_else(short)?,
        word(20).ok_or_else(short)?,
    );
    let first = payload
        .get(8..16)
        .and_then(|bytes| bytes.try_into().ok())
        .map(u64::from_le_bytes)
        .ok_or_else(short)?;
    if magic != STEP_PAYLOAD_SEAT_MAGIC
        || reserved != 0
        || count == 0
        || count > MAX_STEP_TOKENS
        || payload.len() != STEP_PAYLOAD_SEAT_HEADER_BYTES + 4 * count
    {
        return Err(invalid("a speech step's payload is not a seat step"));
    }
    let tokens = payload[STEP_PAYLOAD_SEAT_HEADER_BYTES..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect();
    let first = usize::try_from(first).map_err(|_| invalid("a speech step's position"))?;
    Ok((slot, first, tokens))
}

/// The step itself: every rule it holds is checked before the rewind, so a refused step leaves
/// the seat where it stood; the rewind is the only change before the decoder runs.
fn step(
    model: &WhisperModel,
    held: &mut WhisperSeat,
    first: usize,
    tokens: &[u32],
) -> Result<Vec<f32>, CpuResidentError> {
    if first > held.positions()
        || held.cross_positions() == 0
        || first
            .checked_add(tokens.len())
            .is_none_or(|end| end > held.capacity())
        || tokens
            .iter()
            .any(|token| *token as usize >= model.shape().vocabulary)
    {
        return Err(invalid(
            "a speech step the seat cannot take (position, region, capacity or token)",
        ));
    }
    held.truncate(first).map_err(refused)?;
    model
        .step(held, tokens, first, &[tokens.len() - 1])
        .map_err(refused)?
        .into_iter()
        .next()
        .ok_or_else(|| invalid("a speech step answered no row"))
}

/// **One decoder step on one claimed seat, its row into `row`**: the step word's road for a speech
/// seat, `execute`'s step with the row written where the caller owns it.
fn step_into(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    function: GroupFunction,
    slot: u32,
    first: usize,
    tokens: &[u32],
    row: &mut [f32],
) -> Result<(), CpuResidentError> {
    let mut claim = {
        let mut backend = crate::executor::backend();
        let load = whisper_load(&backend, Some(executable), seat, function)?;
        let vocabulary = backend.residents().loads[&load].snapshot.shape.vocabulary;
        if row.len() as u64 != vocabulary {
            return Err(invalid("a speech step's row is not one vocabulary wide"));
        }
        claim_to_compute(&mut backend, load, slot)?
    };
    let answer = guarded(&mut claim, |model, seat| step(model, seat, first, tokens));
    restore(&mut crate::executor::backend(), claim);
    row.copy_from_slice(&answer?);
    Ok(())
}

/// **`step_rows` on speech seats** (ABI 13 group 17): each step `execute`'s decoder step of one
/// token, its row into its own destination, in entry order.
pub(crate) fn step_rows(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    steps: &[tenta_device::plugin::repr::BatchedStepRepr],
    rows: &mut [&mut [f32]],
    presence: &mut [u8],
) -> Result<u64, CpuResidentError> {
    if steps.is_empty() || presence.len() != steps.len() || rows.len() != steps.len() {
        return Err(invalid(
            "a step word names one presence byte and one row a step",
        ));
    }
    for (step, row) in steps.iter().zip(rows.iter_mut()) {
        let first = usize::try_from(step.position).map_err(|_| invalid("a step's position"))?;
        step_into(
            executable,
            seat,
            GroupFunction::StepRows,
            step.slot,
            first,
            std::slice::from_ref(&step.token),
            row,
        )?;
    }
    presence.fill(1);
    Ok(steps.len() as u64)
}

/// **`prefill_rows` on speech seats** (ABI 30 group 31): each chunk `execute`'s decoder step of its
/// tokens, a deciding chunk's row into the next destination; a failure after the first chunk ran is
/// `PARTIAL`.
pub(crate) fn prefill_rows(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    chunks: &[tenta_device::plugin::repr::PrefillChunkInput<'_>],
    rows: &mut [&mut [f32]],
) -> Result<u64, CpuResidentError> {
    let deciding = chunks.iter().filter(|chunk| chunk.decides).count();
    if chunks.is_empty() || rows.len() != deciding {
        return Err(invalid(
            "a prefill word names one row for each deciding chunk",
        ));
    }
    let width = rows.first().map_or(0, |row| row.len());
    let mut scratch = Vec::new();
    let mut destinations = rows.iter_mut();
    for (index, chunk) in chunks.iter().enumerate() {
        let first =
            usize::try_from(chunk.first_position).map_err(|_| invalid("a chunk's position"))?;
        let row: &mut [f32] = if chunk.decides {
            destinations
                .next()
                .ok_or_else(|| invalid("a deciding chunk has no row"))?
        } else {
            // a chunk that decides nothing still runs the decoder's step; its row is dropped
            let vocabulary = {
                let backend = crate::executor::backend();
                let load =
                    whisper_load(&backend, Some(executable), seat, GroupFunction::PrefillRows)?;
                backend.residents().loads[&load].snapshot.shape.vocabulary as usize
            };
            scratch.resize(vocabulary.max(width), 0.0);
            &mut scratch[..vocabulary]
        };
        step_into(
            executable,
            seat,
            GroupFunction::PrefillRows,
            chunk.slot,
            first,
            chunk.tokens,
            row,
        )
        .map_err(|error| {
            if index == 0 {
                error
            } else {
                error.after_a_part_ran()
            }
        })?;
    }
    Ok(deciding as u64)
}

#[cfg(test)]
#[path = "whisper_resident_tests.rs"]
mod tests;
