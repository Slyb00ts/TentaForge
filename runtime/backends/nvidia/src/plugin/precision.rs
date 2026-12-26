// =============================================================================
// File: precision.rs
// Description: The NVIDIA backend's side of ABI 22 group 24 (ADR-0050): the precision roles it computes, a requested
//              plan resolved into one load's choices, and a sealed model's effective plan. One role is a choice here:
//              the recurrent state's storage.
// Example: let (state, answers) = precision::resolve(&plan, false, ActivationChoice::Fixed)?;
// =============================================================================

//! **What this backend computes, as plan roles.** Everything is native except:
//!
//! - `recurrent-state`: native or `f32` (exact), FP16 or BF16 (the state stored in sixteen bits, rounded after every
//!   token, which halves its traffic: the decode step of many seats reads and writes every seat's state). FP8 is not
//!   computed: the state spans eight orders of magnitude within a layer (largest 1 to 35, root mean square 0.004 to
//!   0.3), which an unscaled E4M3 cannot hold;
//! - `attention-qk` and `attention-pv`: half precision on the matrix unit (the default where the engine has it, the
//!   arithmetic AMD calls exact) or `f32` (the f32-probability CUDA-core prompt attention, a diagnostic);
//! - `kv-cache-key` and `kv-cache-value`: native or FP16 (the half-precision cache is the native one);
//! - `tensor-parallel-exchange`: BF16 on the wire (the default of a pairwise group) or `f32` (exact);
//! - `prompt-pass`: the engine's 256 rows;
//! - `prompt-activation` and `decode-activation`: native for every model; for a whole-input encoder the format of its
//!   products' activations, `Q8` blocks of 32 elements on the integer matrix unit (fixed code 9) or half precision
//!   (`FP16`). **`NATIVE` is the integer path** where every matrix of the model is a plain Q8_0 one (the Q8 encoders), and
//!   half precision where one is not (an affine or K-quant matrix: jina, the Q5_K rerankers). A required `Q8` entry on
//!   a model the integer product does not read is refused. The decoders compute their own activations, whatever is asked.
//!
//! A required entry the backend does not compute refuses the plan; a preferred one is answered `NOT_COMPUTED` with
//! what will run.

use crate::emitter::kernels::graph_conv_mma::ConvMmaOperands;
use crate::emitter::kernels::graph_program::Stored;
use crate::emitter::kernels::recurrence::StateFormat;
use crate::encoder::Activation;
use crate::engine::VERIFY_LANES;
use crate::plugin::placement::{LONGEST_PASS_OF_ANY_ENGINE, NVIDIA_PROMPT_PASS, runs_prompt_pass};
use crate::tp::ExchangeWire;
use tenta_core_types::encoding_code::PLAN_FP8_E4M3 as E4M3;
use tenta_core_types::encoding_code::PLAN_FP16 as FP16;
use tenta_device::plugin::repr::{
    PrecisionCapabilityRepr as Row, PrecisionRoleRepr as Role, precision_role as role,
};

/// Fixed code 0: `f32`; fixed code 1: BF16 (the shared plan code).
pub(crate) const PLAN_F32: u32 = 0;
pub(crate) use tenta_core_types::encoding_code::PLAN_BF16;
/// `int8` (fixed code 82): within Muse Glimmer the per-token INT8 road ([`ActivationChoice::MuseGlimmerToken`]).
pub(crate) use tenta_core_types::encoding_code::PLAN_INT8;
/// `gguf-q8-0`, row-major (fixed code 9): activation blocks of 32 elements, `s8` codes under an `f32` scale.
pub(crate) use tenta_core_types::encoding_code::{PLAN_INT16, PLAN_Q8_BLOCKS};

/// **Which activation formats a load can choose between**, known when the plan is set (the manifest's tensor encodings).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ActivationChoice {
    /// A model that computes its own activations (every decoder but Gemma 4 NVFP4): only the native entry is honoured.
    Fixed,
    /// One-card Gemma 4 NVFP4 with BF16 attention and a BF16 word table (ADR-0050 amendment of 2026-12-13): runs the
    /// BF16 intermediate activation road by default (residual `x` in `f32`, updates/Q/K/V/normed rows/combine output in
    /// BF16), honours `PLAN_BF16` on `prompt-activation`, and keeps exact `f32` on a required `NATIVE` entry
    /// (`--prompt-precision exact` / `--precision exact`).
    Gemma4Nvfp4,
    /// A whole-input encoder; `integer` is whether every matrix of the model is a plain Q8_0 one, which the integer
    /// product reads.
    Encoder { integer: bool },
    /// A shape priced before any manifest exists: all backend activation formats are honoured, none is chosen.
    Priced,
    /// **Muse Glimmer's per-token INT8 road** (profile kind 18, ADR-0050 amendment of 2026-12-19): its program reads every
    /// product of the prompt and the step on each token's int8 codes under one `f16` scale and has no other road, so it
    /// honours `INT8` on `prompt-activation` and `decode-activation` (the host's preferred default) and answers it in the
    /// effective plan ([`token_int8_echo`]); the exact road is refused by name
    /// (`placement::muse_glimmer_plan_refusal`).
    MuseGlimmerToken,
}

impl ActivationChoice {
    /// Whether this load can compute `role_id` in `encoding` (a non-native encoding of an activation role).
    const fn computes(self, role_id: u32, encoding: u32) -> bool {
        match (self, role_id, encoding) {
            (Self::Fixed, _, _) => false,
            (Self::Gemma4Nvfp4, role::PROMPT_ACTIVATION, PLAN_BF16) => true,
            (Self::Gemma4Nvfp4, _, _) => false,
            (
                Self::MuseGlimmerToken,
                role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION,
                PLAN_INT8,
            ) => true,
            (Self::MuseGlimmerToken, _, _) => false,
            (Self::Encoder { integer }, _, PLAN_Q8_BLOCKS) => integer,
            (Self::Priced, role::PROMPT_ACTIVATION, PLAN_BF16)
            | (Self::Priced, _, PLAN_Q8_BLOCKS)
            | (Self::Encoder { .. } | Self::Priced, _, FP16) => true,
            _ => false,
        }
    }
}
/// The plan encoding of an E4M3 cache.
pub(crate) const PLAN_E4M3: u32 = E4M3;

/// Whether every row of a model on `card` takes the one-row tensor-core attention, whose half-precision order serves
/// prompt and decode rows alike (the heads of a model it is not built for are refused at the seal).
#[must_use]
pub(crate) fn flash_attention(card: &crate::driver::Card) -> bool {
    crate::engine::target_of(card).is_ok()
}

/// **The capability rows this backend answers**, roles in increasing order.
#[must_use]
pub(crate) fn capability_rows() -> Vec<Row> {
    // the `f32` attention is computed by every encoder load and by a decoder load on a card whose decode attention is not the
    // flash one ([`resolve`] answers the others `NOT_COMPUTED`)
    let attention = |role| Row::native(role).with(FP16).with(PLAN_F32);
    // the activation rows are the device's: `f32` is computed by a graph load's convolutions only (an encoder or a decoder
    // load answers it `NOT_COMPUTED`)
    vec![
        Row::native(role::WEIGHT_STORAGE),
        // `int8` is Muse Glimmer's per-token road alone ([`ActivationChoice::MuseGlimmerToken`]); every other load answers
        // it `NOT_COMPUTED`
        Row::native(role::PROMPT_ACTIVATION)
            .with(PLAN_Q8_BLOCKS)
            .with(FP16)
            .with(PLAN_BF16)
            .with(PLAN_F32)
            .with(PLAN_INT8),
        // `int16` is NemoChonk Nano's alone (`plugin::nano`)
        Row::native(role::DECODE_ACTIVATION)
            .with(PLAN_Q8_BLOCKS)
            .with(FP16)
            .with(PLAN_F32)
            .with(PLAN_INT8)
            .with(PLAN_INT16),
        Row::native(role::VOCABULARY_HEAD),
        // half-precision operands and probabilities on the matrix unit (the arithmetic AMD calls exact: f16 query, key and
        // value, f32 accumulation and softmax, probabilities rounded to f16 for the value product).
        attention(role::ATTENTION_QK),
        attention(role::ATTENTION_PV),
        // an E4M3 cache is one pair (keys and values together), a scale a position and key head, on the dense engine
        Row::native(role::KV_CACHE_KEY).with(FP16).with(E4M3),
        Row::native(role::KV_CACHE_VALUE).with(FP16).with(E4M3),
        Row::native(role::RECURRENT_STATE)
            .with(PLAN_F32)
            .with(FP16)
            .with(PLAN_BF16),
        Row::native(role::TENSOR_PARALLEL_EXCHANGE)
            .with(PLAN_BF16)
            .with(PLAN_F32)
            .with(FP16)
            .with_parameter(0, role::EXCHANGE_VERIFY_PARTIALS),
        Row::native(role::PROMPT_PASS)
            .with_parameter(NVIDIA_PROMPT_PASS, LONGEST_PASS_OF_ANY_ENGINE),
        // the seats whose multi-token verification the host plans at once: the verify lanes (`engine::VERIFY_LANES` at
        // most), zero for a server that never verifies
        Row::native(role::VERIFY_LANES).with_parameter(0, VERIFY_LANES as u64),
        // the matrix unit's accumulators in the attention's two products: single or half precision, the architecture's
        // rule when the plan names none
        Row::native(role::ATTENTION_ACCUMULATE)
            .with(FP16)
            .with(PLAN_F32),
        // the one-budget accounting (ABI 50): a sequence's records come from the pool's one budget
        Row::native(role::POOL_ACCOUNTING),
        // the host KV store (ABI 50): the blocks past the card's pool live in registered host memory of these bytes
        Row::native(role::KV_HOST_STORE),
        // the host bytes the host reserves and registers as the model's move pool after the load (ADR-0050 role 20
        // `move-pool`): echoed; the card bounds no registration, so nothing is kept beside the store for it
        Row::native(role::MOVE_POOL).with_parameter(0, u64::MAX),
        // the disk bytes the pool's host store sinks its least recently used slots into (ABI 66 role 21
        // `kv-disk-store`, ADR-0069's amendment of 2026-11-23): any non-zero count, its second parameter the seal
        Row::native(role::KV_DISK_STORE).with_parameter(1, u64::MAX),
        // the host memory the process's other workspaces register (ADR-0050 role 22 `host-registrations`): every card maps
        // every portable registration of the process, so the card's page tables are priced over them too
        Row::native(role::HOST_REGISTRATIONS).with_parameter(0, u64::MAX),
        // the load-time `Q8_0` copy of a release's `BF16` matrices (ADR-0050 role 26 `weight-copy`): Gemma 4's program,
        // its layers' matrices and its tied head; and NemoChonk Nano's `Q8_0` projections under one scale a span
        Row::native(role::WEIGHT_COPY)
            .with(PLAN_Q8_BLOCKS)
            .with_parameter(u64::from(PLAN_BF16), u64::from(PLAN_Q8_BLOCKS)),
    ]
}

/// **The rows `get_precision_capabilities` lists on a card** (`stream_waits`: the card's open-time probe [`crate::driver::Card::stream_wait_gate`]): every row of [`capability_rows`], `kv-disk-store` (role 21) only
/// where [`lists_kv_disk_store`] holds (served cells held a staged request on a discrete card's tier,
/// `evidence/TF-P02-104/nvidia-staged-request-served-20261124.md`, and on the GB10's one-depth tier,
/// `evidence/TF-P02-104/gb10-one-depth-tier-served-20261124.md`).
#[must_use]
pub(crate) fn listed_rows(stream_waits: bool) -> Vec<Row> {
    capability_rows()
        .into_iter()
        .filter(|row| row.role != role::KV_DISK_STORE || lists_kv_disk_store(stream_waits))
        .collect()
}

/// **Whether a card lists, opens and echoes the key/value disk tier** (role 21): a card whose copy stream waits on a host
/// word (`stream_waits`: the staged request's passes are gated by that wait, and a backend lists only what it computes).
/// A discrete card's tier lies below its host store; a one-memory card's (the GB10) store is the tier itself (one depth,
/// `engine::tier_store`), listed since its card tests and its served cell held it
/// (`evidence/TF-P02-104/gb10-one-depth-tier-served-20261124.md`). A load on a card that does not list it cuts an asked
/// tier by name and echoes no role 21.
#[must_use]
pub(crate) const fn lists_kv_disk_store(stream_waits: bool) -> bool {
    stream_waits
}

/// **The key/value disk tier a plan's `kv-disk-store` role names** (ABI 66 role 21), `(bytes, sealed)`, `None` where it
/// names none: its one spelling is `NATIVE` with a non-zero byte count, a seal the list names (`KV_DISK_SEAL_NONE`,
/// `KV_DISK_SEAL_AES_256_GCM`) and nothing after it.
#[must_use]
pub(crate) fn kv_disk_store_of(plan: &[Role]) -> Option<(u64, bool)> {
    plan.iter()
        .find(|entry| names_kv_disk_store(entry))
        .map(|entry| {
            (
                entry.parameters[0],
                entry.parameters[1] == role::KV_DISK_SEAL_AES_256_GCM,
            )
        })
}

/// Whether `entry` is the one spelling of `kv-disk-store` ([`kv_disk_store_of`]).
fn names_kv_disk_store(entry: &Role) -> bool {
    entry.role == role::KV_DISK_STORE
        && entry.encoding == Role::NATIVE
        && entry.parameters[0] > 0
        && matches!(
            entry.parameters[1],
            role::KV_DISK_SEAL_NONE | role::KV_DISK_SEAL_AES_256_GCM
        )
        && entry.parameters[2..] == [0; 2]
}

/// **The cap a plan puts on the model's own account of the device's budget** (`pool-accounting`'s `parameters[1]`, ABI 52:
/// a model's `@budget`), `None` for none.
#[must_use]
pub(crate) fn account_cap(plan: &[Role]) -> Option<u64> {
    plan.iter()
        .find(|entry| entry.role == role::POOL_ACCOUNTING && entry.parameters[0] == 1)
        .map(|entry| entry.parameters[1])
        .filter(|cap| *cap > 0)
}

/// **Whether a plan names the one-budget accounting** (`pool-accounting`, REQUIRED `[1, 0, 0, 0]`).
#[must_use]
pub(crate) fn one_budget(plan: &[Role]) -> bool {
    plan.iter()
        .any(|entry| entry.role == role::POOL_ACCOUNTING && entry.parameters[0] == 1)
}

/// **The move pool's bytes a plan names** (`move-pool`, `NATIVE` with a non-zero `parameters[0]` and no other), `None`
/// where it names none.
#[must_use]
pub(crate) fn move_pool(plan: &[Role]) -> Option<u64> {
    plan.iter()
        .find(|entry| {
            entry.role == role::MOVE_POOL
                && entry.encoding == Role::NATIVE
                && entry.parameters[0] > 0
                && entry.parameters[1..] == [0; 3]
        })
        .map(|entry| entry.parameters[0])
}

/// **The host memory the process's other workspaces register beside this load** (`host-registrations`, role 22): the
/// bytes this load's card pays for beside its own and the part of them the workspaces before it on the card register,
/// `None` where the plan names none.
#[must_use]
pub(crate) fn host_registrations(plan: &[Role]) -> Option<(u64, u64)> {
    plan.iter()
        .find(|entry| {
            entry.role == role::HOST_REGISTRATIONS
                && entry.encoding == Role::NATIVE
                && entry.parameters[0] > 0
                && entry.parameters[1] <= entry.parameters[0]
        })
        .map(|entry| (entry.parameters[0], entry.parameters[1]))
}

/// **The host KV store's bytes a plan grants** (`kv-host-store`, `NATIVE` with a non-zero `parameters[0]`), `None` where
/// it names none: the key/value blocks past the card's pool live in registered host memory of at most these bytes.
#[must_use]
pub(crate) fn kv_host_store(plan: &[Role]) -> Option<u64> {
    plan.iter()
        .find(|entry| {
            entry.role == role::KV_HOST_STORE
                && entry.encoding == Role::NATIVE
                && entry.parameters[0] > 0
        })
        .map(|entry| entry.parameters[0])
}

/// **The recurrent state's storage where a plan names none** (owner direction of 2026-10-31: 16-bit is the default
/// arithmetic): f16, which halves a seat's state against f32 (24 slots against 15 beside the 27B on a 24 GB card) and
/// measured top-1 87-90 %, KL 0.07-0.10 nats against f32 on real text at 2k, 8k and 32k positions, no growth with length.
/// A plan entry changes it (`--state-precision f32`, the opt-out, or `bf16`); the developer switch
/// `TENTA_NVIDIA_STATE` is deleted by the no-environment rule.
#[must_use]
pub(crate) const fn default_state() -> StateFormat {
    StateFormat::F16
}

/// Whether a plan names the recurrent state's storage (an entry that is not the native one): a tensor group computes the
/// state in f32 and takes only the default, which for it is f32.
#[must_use]
pub(crate) fn state_written(plan: &[Role]) -> bool {
    plan.iter()
        .any(|entry| entry.role == role::RECURRENT_STATE && entry.encoding != Role::NATIVE)
}

/// The state format a recurrent-state encoding names, or `None` for an encoding this backend does not compute.
fn state_format_of(encoding: u32) -> Option<StateFormat> {
    match encoding {
        Role::NATIVE => Some(default_state()),
        PLAN_F32 => Some(StateFormat::F32),
        FP16 => Some(StateFormat::F16),
        PLAN_BF16 => Some(StateFormat::Bf16),
        _ => None,
    }
}

/// The plan encoding a state format is stored as.
#[must_use]
pub(crate) const fn state_encoding(format: StateFormat) -> u32 {
    match format {
        StateFormat::F32 => PLAN_F32,
        StateFormat::F16 => FP16,
        StateFormat::Bf16 => PLAN_BF16,
    }
}

/// **A graph load's plan resolved**: the operands the matrix unit multiplies (`None`: the exact `f32` kernels; `FP16` with
/// `parameters[0]` zero the `f16` operand pairs of a one-group Conv, the MatMuls staying exact; `FP16` with `parameters[0]` one, a
/// speech graph's word of the ADR-0050 amendment of 2026-12-01, one `f16` term an operand for the one-group Convs and the
/// MatMuls, every sum in `f32`; `FP16` with `parameters[0]` two, a speech graph's word of the amendment of 2026-12-04, the pairs on
/// the one-group Convs and on the MatMuls; `FP16` with `parameters[0]` three, the word of the amendment of 2026-12-16, one term on the
/// one-group Convs' inputs, the pairs on their weights and on the MatMuls) and the answer to each entry. The activation roles are the format; `NATIVE` and no entry are
/// the exact kernels, the half format is always asked for by name (so the effective format is what the plan says, and a model's
/// pins follow it); the prompt and the decode share one format and one term count, since a graph has one pass. Every other role
/// is honoured only as `NATIVE`: a graph has no such part. A required entry not computed is the `Err`.
///
/// **The storage** (ADR-0050 amendment of 2026-12-02): `FP16`'s `parameters[1]` beside any term count, `0` every activation
/// stored as `f32` and `1` every float value between two of the graph's steps stored as binary16 ([`Stored::F16`]); any other value
/// is not a word and is not computed. Beside storage `1`, `parameters[2]` is the Conv the half storage starts at (the ADR-0050 amendment
/// of 2026-12-04, half storage from a Conv: counted from one in the program's order, zero the whole graph; the values are the planner's
/// `produced_from_conv`); beside storage `0` it is zero. The prompt and the decode share one storage as they share the format, and the
/// answer says the storage as given. `f32` and `NATIVE` store as `f32`.
///
/// # Errors
/// The first required entry that is not computed.
pub(crate) fn resolve_graph(plan: &[Role]) -> Result<ResolvedGraph, String> {
    let mut operands = crate::plugin::graph::DEFAULT_CONV_OPERANDS;
    let mut matmuls = None;
    let mut storage = Stored::F32;
    let mut half_from = 0_u32;
    let mut chosen: Option<(u32, u64, u64, u64)> = None;
    let mut answers = Vec::with_capacity(plan.len());
    for entry in plan {
        let refuse = |why: &str| {
            Err(format!(
                "the plan requires {} in encoding {} with parameters {:?}, which a graph load {why}",
                role::name(entry.role).unwrap_or("an unknown role"),
                entry.encoding,
                entry.parameters
            ))
        };
        if !capability_rows().iter().any(|row| row.role == entry.role) {
            if entry.requirement == Role::REQUIRED {
                return refuse("does not know");
            }
            answers.push(Role::answer(
                entry,
                Role::NATIVE,
                [0; 4],
                Role::REASON_UNKNOWN_ROLE,
            ));
            continue;
        }
        let activation = matches!(
            entry.role,
            role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION
        );
        // `FP16` is the pair road (`parameters[0]` zero), one binary16 term an operand (`1`, a speech graph's word, ADR-0050
        // amendment of 2026-12-01), the pairs on the Convs and the MatMuls (`2`, the amendment of 2026-12-04) or one term on the Convs'
        // inputs and the pairs on their weights and on the MatMuls (`3`, the amendment of 2026-12-16), its activations
        // stored as `f32` (`parameters[1]` zero) or binary16 (`1`, the amendment of 2026-12-02), the binary16 storage from the Conv
        // `parameters[2]` names (zero the whole graph, the amendment of 2026-12-04); no other term count or storage is computed
        let computed = if activation {
            matches!(entry.encoding, Role::NATIVE | PLAN_F32)
                || (entry.encoding == FP16
                    && entry.parameters[0] <= 3
                    && entry.parameters[1] <= 1
                    && (entry.parameters[2] == 0
                        || (entry.parameters[1] == 1
                            && u32::try_from(entry.parameters[2]).is_ok())))
        } else {
            entry.encoding == Role::NATIVE
        };
        if !computed {
            if entry.requirement == Role::REQUIRED {
                return refuse(if activation {
                    "does not compute"
                } else {
                    "has no such part"
                });
            }
            let reason = if activation {
                Role::REASON_NOT_COMPUTED
            } else {
                Role::REASON_NOT_IN_MODEL
            };
            answers.push(Role::answer(entry, Role::NATIVE, [0; 4], reason));
            continue;
        }
        if activation && entry.encoding != Role::NATIVE {
            // the term count and the storage are `FP16`'s words alone; another format ignores its parameters
            let format = if entry.encoding == FP16 {
                (
                    entry.encoding,
                    entry.parameters[0],
                    entry.parameters[1],
                    entry.parameters[2],
                )
            } else {
                (entry.encoding, 0, 0, 0)
            };
            if chosen.is_some_and(|before| before != format) {
                if entry.requirement == Role::REQUIRED {
                    return refuse("computes in one format for the prompt and the decode");
                }
                answers.push(Role::answer(
                    entry,
                    Role::NATIVE,
                    [0; 4],
                    Role::REASON_COUPLED,
                ));
                continue;
            }
            chosen = Some(format);
            operands = (entry.encoding == FP16).then_some(match entry.parameters[0] {
                1 => ConvMmaOperands::Half,
                3 => ConvMmaOperands::WeightPair,
                _ => ConvMmaOperands::HalfPair,
            });
            // the MatMuls take the matrix unit under one term (`1`), under the pairs on both (`2`) and in pairs beside the Convs' one
            // input term (`3`); the pair road (`0`) keeps them exact
            matmuls = match (entry.encoding == FP16, entry.parameters[0]) {
                (true, 1) => Some(ConvMmaOperands::Half),
                (true, 2 | 3) => Some(ConvMmaOperands::HalfPair),
                _ => None,
            };
            storage = if entry.encoding == FP16 && entry.parameters[1] == 1 {
                Stored::F16
            } else {
                Stored::F32
            };
            half_from = if storage == Stored::F16 {
                u32::try_from(entry.parameters[2]).unwrap_or(0)
            } else {
                0
            };
        }
        answers.push(Role::answer(
            entry,
            entry.encoding,
            entry.parameters,
            Role::REASON_HONOURED,
        ));
    }
    Ok(ResolvedGraph {
        operands,
        matmuls,
        storage,
        half_from,
        answers,
    })
}

/// **A graph load's plan as [`resolve_graph`] resolved it.**
#[derive(Debug)]
pub(crate) struct ResolvedGraph {
    /// The operands the matrix unit multiplies a one-group Conv's in, `None` for the exact `f32` kernels.
    pub(crate) operands: Option<ConvMmaOperands>,
    /// The operands the matrix unit multiplies a MatMul's in, `None` for the exact `f32` kernels: one term (`parameters[0]` one) or the
    /// pairs (`2`); the pair road (`0`) keeps the MatMuls exact.
    pub(crate) matmuls: Option<ConvMmaOperands>,
    /// How the arena's float values are stored.
    pub(crate) storage: Stored,
    /// The Conv the binary16 storage starts at (`parameters[2]` beside storage `1`, the ADR-0050 amendment of 2026-12-04), zero for the
    /// whole graph.
    pub(crate) half_from: u32,
    /// The answer to each entry.
    pub(crate) answers: Vec<Role>,
}

/// **A requested plan resolved**: the recurrent state's storage the load will use and the answer to each entry. A
/// required entry this backend does not compute is the `Err`, naming it.
///
/// # Errors
/// The first required entry that is not computed or of an unknown role.
pub(crate) fn resolve(
    plan: &[Role],
    flash_attention: bool,
    activations: ActivationChoice,
) -> Result<(StateFormat, Vec<Role>), String> {
    let rows = capability_rows();
    let mut state = default_state();
    // the one activation format the prompt and the decode share
    let mut activation_encoding = Role::NATIVE;
    let mut answers = Vec::with_capacity(plan.len());
    for entry in plan {
        let refuse = |why: &str| {
            Err(format!(
                "the plan requires {} in encoding {} with parameters {:?}, which this backend {why}",
                role::name(entry.role).unwrap_or("an unknown role"),
                entry.encoding,
                entry.parameters
            ))
        };
        if !rows.iter().any(|row| row.role == entry.role) {
            if entry.requirement == Role::REQUIRED {
                return refuse("does not know");
            }
            answers.push(Role::answer(
                entry,
                Role::NATIVE,
                [0; 4],
                Role::REASON_UNKNOWN_ROLE,
            ));
            continue;
        }
        let honoured = match entry.role {
            // the disk tier's one spelling (ABI 66 role 21): echoed with its bytes and seal as asked; the model echoes it
            // in its effective plan only where its pool opened the tier
            role::KV_DISK_STORE => names_kv_disk_store(entry),
            // the move pool's one spelling: `NATIVE`, its bytes in `parameters[0]` and no other
            role::MOVE_POOL => {
                entry.encoding == Role::NATIVE
                    && entry.parameters[0] > 0
                    && entry.parameters[1..] == [0; 3]
            }
            // the host memory the process's other workspaces register: `NATIVE`, a non-zero count and its part before
            role::HOST_REGISTRATIONS => host_registrations(std::slice::from_ref(entry)).is_some(),
            // the copy's one spelling (role 26): `Q8_0` blocks of `BF16`, a scope of the defined bits; a load whose
            // program copies nothing (another program, a tensor group) reads it as nothing
            role::WEIGHT_COPY => weight_copy_asked(std::slice::from_ref(entry)) != 0,
            role::RECURRENT_STATE => match state_format_of(entry.encoding) {
                Some(format) => {
                    state = format;
                    true
                }
                None => false,
            },
            role::KV_CACHE_KEY | role::KV_CACHE_VALUE => {
                matches!(entry.encoding, Role::NATIVE | FP16 | E4M3)
            }
            role::ATTENTION_QK | role::ATTENTION_PV => {
                matches!(entry.encoding, Role::NATIVE | FP16)
                    || (entry.encoding == PLAN_F32
                        && (!flash_attention
                            || matches!(
                                activations,
                                ActivationChoice::Encoder { .. } | ActivationChoice::Priced
                            )))
            }
            role::TENSOR_PARALLEL_EXCHANGE => {
                matches!(entry.encoding, Role::NATIVE | PLAN_F32 | PLAN_BF16 | FP16)
            }
            role::ATTENTION_ACCUMULATE => {
                matches!(entry.encoding, Role::NATIVE | PLAN_F32 | FP16)
            }
            // `parameters[2]`, the widest prompt word a seat is offered (ADR-0050 amendment of 2026-12-08), is a pass the
            // engine runs and no narrower than the pass itself
            role::PROMPT_PASS => {
                entry.encoding == Role::NATIVE
                    && (entry.parameters[0] == 0 || runs_prompt_pass(entry.parameters[0]))
                    && (entry.parameters[2] == 0
                        || (runs_prompt_pass(entry.parameters[2])
                            && entry.parameters[2] >= entry.parameters[0]))
            }
            role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION => {
                // a decoder stores no graph arena: the storage word's binary16 (ADR-0050 amendment of 2026-12-02) is not computed
                let computed = (entry.encoding == Role::NATIVE
                    || activations.computes(entry.role, entry.encoding))
                    && entry.parameters[1] == 0;
                if computed && entry.encoding != Role::NATIVE {
                    if activation_encoding != Role::NATIVE && activation_encoding != entry.encoding
                    {
                        if entry.requirement == Role::REQUIRED {
                            return refuse(
                                "computes in one activation format for the prompt and the decode",
                            );
                        }
                        answers.push(Role::answer(
                            entry,
                            Role::NATIVE,
                            [0; 4],
                            Role::REASON_COUPLED,
                        ));
                        continue;
                    }
                    activation_encoding = entry.encoding;
                }
                computed
            }
            _ => entry.encoding == Role::NATIVE,
        };
        if honoured {
            let mut parameters = entry.parameters;
            if entry.role == role::VERIFY_LANES {
                // the lanes are at most the engine's (`engine::honoured_verify_lanes` also bounds them by the seats)
                parameters[0] = parameters[0].min(VERIFY_LANES as u64);
            }
            answers.push(Role::answer(
                entry,
                entry.encoding,
                parameters,
                Role::REASON_HONOURED,
            ));
        } else if entry.requirement == Role::REQUIRED {
            return refuse("does not compute");
        } else {
            let parameters = if entry.role == role::PROMPT_PASS {
                [NVIDIA_PROMPT_PASS, 0, 0, 0]
            } else {
                [0; 4]
            };
            answers.push(Role::answer(
                entry,
                Role::NATIVE,
                parameters,
                Role::REASON_NOT_COMPUTED,
            ));
        }
    }
    // the two attention products are one mode: half or f32 precision for one alone is not computed
    for lowered in [FP16, PLAN_F32] {
        let asked = |which: u32| {
            plan.iter()
                .any(|entry| entry.role == which && entry.encoding == lowered)
        };
        if asked(role::ATTENTION_QK) == asked(role::ATTENTION_PV) {
            continue;
        }
        for (entry, answer) in plan.iter().zip(&mut answers) {
            if matches!(entry.role, role::ATTENTION_QK | role::ATTENTION_PV)
                && entry.encoding == lowered
            {
                if entry.requirement == Role::REQUIRED {
                    return Err(format!(
                        "the plan requires {} in an encoding without the other attention product, which this backend computes only together",
                        role::name(entry.role).unwrap_or("an attention product")
                    ));
                }
                *answer = Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_COUPLED);
            }
        }
    }
    // the E4M3 cache is one pair
    let asks_e4m3 = |which: u32| {
        plan.iter()
            .any(|entry| entry.role == which && entry.encoding == E4M3)
    };
    let pair = asks_e4m3(role::KV_CACHE_KEY) && asks_e4m3(role::KV_CACHE_VALUE);
    for (entry, answer) in plan.iter().zip(&mut answers) {
        let lone = entry.encoding == E4M3
            && matches!(entry.role, role::KV_CACHE_KEY | role::KV_CACHE_VALUE)
            && !pair;
        if !lone {
            continue;
        }
        if entry.requirement == Role::REQUIRED {
            return Err(format!(
                "the plan requires {} in an encoding this backend computes only as the E4M3 key/value pair",
                role::name(entry.role).unwrap_or("a cache role")
            ));
        }
        *answer = Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_COUPLED);
    }
    // Gemma 4's BF16 intermediate activation road reads the BF16 attention matrices; the layers' Q8_0 weight copy
    // (`WEIGHT_COPY_LAYER_MATRICES`) replaces them with Q8Copy, so requiring both conflicts (head-only copy stays allowed).
    let copy_layers = weight_copy(plan, &answers) & role::WEIGHT_COPY_LAYER_MATRICES != 0;
    if copy_layers {
        for (entry, answer) in plan.iter().zip(&mut answers) {
            if entry.role == role::PROMPT_ACTIVATION
                && entry.encoding == PLAN_BF16
                && answer.honoured()
            {
                if entry.requirement == Role::REQUIRED {
                    return Err(
                        "the plan requires both BF16 prompt activations (prompt-activation) and the layers' Q8_0                          weight copy (weight-copy, WEIGHT_COPY_LAYER_MATRICES), which replaces the BF16 attention                          matrices; keep the head-only copy or exact prompt activations"
                            .to_owned(),
                    );
                }
                *answer = Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_COUPLED);
            }
        }
    }
    Ok((state, answers))
}

/// **Muse Glimmer's per-token INT8 road in a sealed model's effective plan** ([`ActivationChoice::MuseGlimmerToken`]):
/// `prompt-activation` and `decode-activation` answered `INT8`, so the host's start line names `int8-token`; every other
/// load's plan is left as [`effective`] wrote it.
pub(crate) fn token_int8_echo(activations: ActivationChoice, plan: &mut [Role]) {
    if activations != ActivationChoice::MuseGlimmerToken {
        return;
    }
    for entry in plan {
        if matches!(
            entry.role,
            role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION
        ) {
            entry.encoding = PLAN_INT8;
        }
    }
}

/// **Whether a plan asks for the E4M3 key/value cache**: both cache roles name E4M3 (the pair is one mode).
#[must_use]
pub(crate) fn kv_e4m3(plan: &[Role]) -> bool {
    let asks = |which: u32| {
        plan.iter()
            .any(|entry| entry.role == which && entry.encoding == E4M3)
    };
    asks(role::KV_CACHE_KEY) && asks(role::KV_CACHE_VALUE)
}

/// **Which prompt attention a load wants** (owner decision of 2026-10-30: the half-probability tensor-core attention is
/// the default, as AMD's `exact`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PromptAttention {
    /// The plan named nothing the backend holds to: half precision where the engine has it, else the f32 attention.
    Default,
    /// The plan required half precision: an engine without it refuses the load.
    Half,
    /// The plan required the f32-probability attention.
    F32,
}

/// **The prompt attention a plan asks for**: the query-key and probability-value products are one mode (the two roles
/// name the same encoding together; one alone is answered by its coupling), so both must. Only an entry the answers
/// honoured counts.
#[must_use]
pub(crate) fn prompt_attention(plan: &[Role], answers: &[Role]) -> PromptAttention {
    let asks = |encoding: u32| {
        let honoured = |which: u32| {
            plan.iter().zip(answers).any(|(entry, answer)| {
                entry.role == which
                    && entry.encoding == encoding
                    && (encoding != PLAN_F32 || entry.requirement == Role::REQUIRED)
                    && answer.honoured()
            })
        };
        honoured(role::ATTENTION_QK) && honoured(role::ATTENTION_PV)
    };
    if asks(PLAN_F32) {
        PromptAttention::F32
    } else if asks(FP16) {
        PromptAttention::Half
    } else {
        PromptAttention::Default
    }
}

/// **The accumulation width a plan asks the attention's matrix products for** and whether it requires it: the honoured
/// `attention-accumulate` entry's width, `None` where the plan names none (the architecture's rule decides).
#[must_use]
pub(crate) fn attention_accumulate(
    plan: &[Role],
    answers: &[Role],
) -> Option<(
    crate::emitter::kernels::paged_flash::AttentionAccumulate,
    bool,
)> {
    use crate::emitter::kernels::paged_flash::AttentionAccumulate;
    plan.iter()
        .zip(answers)
        .find(|(entry, answer)| entry.role == role::ATTENTION_ACCUMULATE && answer.honoured())
        .and_then(|(entry, _)| {
            let required = entry.requirement == Role::REQUIRED;
            match entry.encoding {
                FP16 => Some((AttentionAccumulate::F16, required)),
                PLAN_F32 => Some((AttentionAccumulate::F32, required)),
                _ => None,
            }
        })
}

/// **The scope of the load-time `Q8_0` copy `plan` asks** (role 26 in its one spelling: `Q8_0` blocks of `BF16`, a scope
/// of the defined bits), zero where it names none: the scope a load prices before its answer (the placement's figures).
#[must_use]
pub(crate) fn weight_copy_asked(plan: &[Role]) -> u64 {
    plan.iter()
        .find(|entry| {
            entry.role == role::WEIGHT_COPY
                && entry.encoding == PLAN_Q8_BLOCKS
                && entry.parameters[0] == u64::from(PLAN_BF16)
                && entry.parameters[1] != 0
                && entry.parameters[1] & !role::WEIGHT_COPY_SCOPES == 0
        })
        .map_or(0, |entry| entry.parameters[1])
}

/// **The scope of the load-time `Q8_0` copy a plan asks** (role 26 `weight-copy`, ADR-0050 amendment of 2026-12-12): its
/// honoured entry's scope bits, zero where the plan names none or it was not honoured.
#[must_use]
pub(crate) fn weight_copy(plan: &[Role], answers: &[Role]) -> u64 {
    plan.iter()
        .zip(answers)
        .find(|(entry, answer)| entry.role == role::WEIGHT_COPY && answer.honoured())
        .map_or(0, |(entry, _)| entry.parameters[1])
}

/// **The prompt pass a plan names** (its `prompt-pass` entry's rows, when it names a pass the engine runs), else
/// [`NVIDIA_PROMPT_PASS`]: what the working set of a load under the plan is sized for.
#[must_use]
pub(crate) fn prompt_pass(plan: &[Role]) -> u64 {
    plan.iter()
        .find(|entry| entry.role == role::PROMPT_PASS && entry.encoding == Role::NATIVE)
        .map(|entry| entry.parameters[0])
        .filter(|&rows| runs_prompt_pass(rows))
        .unwrap_or(NVIDIA_PROMPT_PASS)
}

/// **The widest prompt word a plan offers a seat** (its `prompt-pass` entry's `parameters[2]`, ADR-0050 amendment of
/// 2026-12-08, where it names a pass the engine runs), `None` where it names none: the pool then has one word, the
/// workspace's chunk. Where named, the engine's passes are cut to it ([`crate::plugin::placement::offered_pass_rows`]) and
/// a seat of a ring pool is seated at the widest word up to it that its promise fits.
#[must_use]
pub(crate) fn offered_prompt_word(plan: &[Role]) -> Option<u64> {
    plan.iter()
        .find(|entry| entry.role == role::PROMPT_PASS && entry.encoding == Role::NATIVE)
        .map(|entry| entry.parameters[2])
        .filter(|&rows| runs_prompt_pass(rows))
}

/// **The verify lanes a plan asks for** (the `verify-lanes` role's first parameter, at most the engine's 32), or `None`
/// when the plan names none: the host then plans the default, a lane a seat.
#[must_use]
pub(crate) fn verify_lanes(plan: &[Role]) -> Option<u64> {
    plan.iter()
        .find(|entry| entry.role == role::VERIFY_LANES && entry.encoding == Role::NATIVE)
        .map(|entry| entry.parameters[0].min(VERIFY_LANES as u64))
}

/// **The activation format of an encoder load**: the non-native encoding an honoured activation entry names, else the native
/// choice, the integer path where the model has one (`integer`) and half precision where it has not.
/// **Whether a one-card Gemma 4 NVFP4 load runs the BF16 intermediate activation road** (ADR-0050 amendment of
/// 2026-12-13), and whether the plan required `BF16` explicitly:
/// - default (no `prompt-activation` entry or a preferred `NATIVE` entry): `(true, false)`;
/// - `--prompt-precision exact` / `--precision exact` (required `NATIVE` entry): `(false, false)`;
/// - `--prompt-precision bf16` (honoured `BF16` entry): `(true, entry.requirement == Role::REQUIRED)`.
#[must_use]
pub(crate) fn gemma4_bf16_activations(plan: &[Role], answers: &[Role]) -> (bool, bool) {
    // the layers' Q8_0 copy replaces the BF16 attention matrices, so the BF16 intermediate road cannot run beside it
    if weight_copy(plan, answers) & role::WEIGHT_COPY_LAYER_MATRICES != 0 {
        return (false, false);
    }
    for (entry, answer) in plan.iter().zip(answers) {
        if entry.role == role::PROMPT_ACTIVATION {
            if entry.encoding == Role::NATIVE && entry.requirement == Role::REQUIRED {
                return (false, false);
            }
            if entry.encoding == PLAN_BF16 && answer.honoured() {
                return (true, entry.requirement == Role::REQUIRED);
            }
        }
    }
    (true, false)
}

#[must_use]
pub(crate) fn encoder_activation(plan: &[Role], answers: &[Role], integer: bool) -> Activation {
    plan.iter()
        .zip(answers)
        .find_map(|(entry, answer)| {
            if !matches!(
                entry.role,
                role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION
            ) || !answer.honoured()
            {
                return None;
            }
            match entry.encoding {
                PLAN_Q8_BLOCKS => Some(Activation::Q8Blocks),
                FP16 => Some(Activation::Half),
                _ => None,
            }
        })
        .unwrap_or(if integer {
            Activation::Q8Blocks
        } else {
            Activation::Half
        })
}

/// **The wire a plan asks the exchange of a tensor group for** (`bf16` or `f32` on an honoured `tensor-parallel-exchange`
/// entry) and whether the entry is required: a required wire the group cannot carry (the pull exchange) refuses the seal.
#[must_use]
pub(crate) fn exchange_wish(plan: &[Role], answers: &[Role]) -> Option<(ExchangeWire, bool)> {
    plan.iter().zip(answers).find_map(|(entry, answer)| {
        if entry.role != role::TENSOR_PARALLEL_EXCHANGE || !answer.honoured() {
            return None;
        }
        let wire = match entry.encoding {
            PLAN_F32 => ExchangeWire::F32,
            PLAN_BF16 => ExchangeWire::Bf16,
            FP16 => ExchangeWire::F16,
            _ => return None,
        };
        Some((wire, entry.requirement == Role::REQUIRED))
    })
}

/// **What a sealed model answers in its plan's `prompt-pass` entry**: the chunk its workspace was cut for (`parameters[0]`),
/// the grid a reused prefix may end on (`parameters[1]`, the engine's [`crate::plugin::placement::prompt_cut_grid`],
/// ADR-0052 amendment) and the widest prompt word a seat is offered (`parameters[2]`, zero for one word; ADR-0050
/// amendment of 2026-12-08), named so they are never passed one for another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PromptPassAnswer {
    pub(crate) pass: u64,
    pub(crate) reuse_grid: u64,
    pub(crate) offered: u64,
}

/// **A sealed model's effective plan**: one entry a capability row, as the load decided them (`half_prompt`: the
/// engine runs the half-precision prompt attention; `verify_lanes`: the lanes it allocated; `exchange`: what the
/// exchange of a tensor group carries, `None` for one card; `activation`: the format an encoder computes its products in,
/// `None` for a model that computes its own; `prompt_pass`: what `prompt-pass` answers, [`PromptPassAnswer`]).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub(crate) fn effective(
    state: StateFormat,
    half_prompt: bool,
    verify_lanes: usize,
    kv_e4m3: bool,
    (one_budget, kv_host_store, move_pool): (bool, Option<u64>, Option<u64>),
    kv_disk_store: Option<(u64, bool)>,
    exchange: Option<ExchangeWire>,
    activation: Option<Activation>,
    accumulate: Option<(
        crate::emitter::kernels::paged_flash::AttentionAccumulate,
        u32,
    )>,
    prompt_pass: PromptPassAnswer,
) -> Vec<Role> {
    capability_rows()
        .iter()
        .map(|row| {
            let (encoding, parameters) = match row.role {
                role::KV_CACHE_KEY | role::KV_CACHE_VALUE if kv_e4m3 => (E4M3, [0; 4]),
                role::KV_CACHE_KEY | role::KV_CACHE_VALUE => (FP16, [0; 4]),
                role::ATTENTION_QK | role::ATTENTION_PV if half_prompt => (FP16, [0; 4]),
                role::ATTENTION_QK | role::ATTENTION_PV => (PLAN_F32, [0; 4]),
                role::RECURRENT_STATE => (state_encoding(state), [0; 4]),
                role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION => (
                    match activation {
                        Some(Activation::Q8Blocks) => PLAN_Q8_BLOCKS,
                        Some(Activation::Half) => FP16,
                        None => Role::NATIVE,
                    },
                    [0; 4],
                ),
                role::TENSOR_PARALLEL_EXCHANGE => (
                    exchange.map_or(Role::NATIVE, ExchangeWire::plan_encoding),
                    [0; 4],
                ),
                // the pass is the chunk the workspace was cut for, beside the grid a reused prefix may end on and the
                // widest word a seat is offered
                role::PROMPT_PASS => (
                    Role::NATIVE,
                    [
                        prompt_pass.pass,
                        prompt_pass.reuse_grid,
                        prompt_pass.offered,
                        0,
                    ],
                ),
                role::VERIFY_LANES => (Role::NATIVE, [verify_lanes as u64, 0, 0, 0]),
                // the one-budget accounting is echoed `[1, 0, 0, 0]` where the plan named it
                role::POOL_ACCOUNTING if one_budget => (Role::NATIVE, [1, 0, 0, 0]),
                // the host KV store is echoed with the bytes the pool took of the plan's grant
                role::KV_HOST_STORE => (Role::NATIVE, [kv_host_store.unwrap_or(0), 0, 0, 0]),
                // the move pool is echoed with the bytes the plan named
                role::MOVE_POOL => (Role::NATIVE, [move_pool.unwrap_or(0), 0, 0, 0]),
                // the disk tier is echoed with its bytes and seal as asked where the pool opened one
                role::KV_DISK_STORE => (
                    Role::NATIVE,
                    kv_disk_store.map_or([0; 4], |(bytes, sealed)| {
                        [
                            bytes,
                            if sealed {
                                role::KV_DISK_SEAL_AES_256_GCM
                            } else {
                                role::KV_DISK_SEAL_NONE
                            },
                            0,
                            0,
                        ]
                    }),
                ),
                // `parameters[0]`: the blocks a row's splits fill (the architecture's split rule, zero for the earlier cap), so
                // the pins of a model on the block-capped rule differ from every other rule's
                role::ATTENTION_ACCUMULATE => match accumulate {
                    Some((
                        crate::emitter::kernels::paged_flash::AttentionAccumulate::F16,
                        blocks,
                    )) => (FP16, [u64::from(blocks), 0, 0, 0]),
                    Some((
                        crate::emitter::kernels::paged_flash::AttentionAccumulate::F32,
                        blocks,
                    )) => (PLAN_F32, [u64::from(blocks), 0, 0, 0]),
                    None => (Role::NATIVE, [0; 4]),
                },
                _ => (Role::NATIVE, [0; 4]),
            };
            // a role the plan did not name is unnamed (`pool-accounting`, `kv-host-store`, `move-pool` and
            // `kv-disk-store` are named REQUIRED, or not at all)
            let requirement = match row.role {
                role::POOL_ACCOUNTING if one_budget => Role::REQUIRED,
                role::KV_HOST_STORE if kv_host_store.is_some() => Role::REQUIRED,
                role::MOVE_POOL if move_pool.is_some() => Role::REQUIRED,
                role::KV_DISK_STORE if kv_disk_store.is_some() => Role::REQUIRED,
                // the other workspaces' registrations price the load and are no setting of the sealed model
                role::POOL_ACCOUNTING
                | role::KV_HOST_STORE
                | role::MOVE_POOL
                | role::KV_DISK_STORE
                | role::HOST_REGISTRATIONS => Role::UNNAMED,
                _ => Role::PREFERRED,
            };
            let asked = Role::request(row.role, requirement, encoding, parameters);
            Role::answer(&asked, encoding, parameters, Role::REASON_HONOURED)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(role: u32, requirement: u32, encoding: u32) -> Role {
        Role::request(role, requirement, encoding, [0; 4])
    }

    /// **The effective plan names the pass a workspace was cut for beside the grid its program's prompt may be cut on**:
    /// Gemma 4's program a reuse grid of 256 rows, every other program none (`prompt-pass`'s `parameters[1]` zero, so the
    /// host keeps its own grid).
    ///
    /// **Mutation.** Answer `prompt_cut_grid` zero for Gemma 4's program, or write `prompt-pass`'s `parameters[1]` as zero in
    /// `effective`: the host reuses a Gemma 4 prefix on no grid of the engine's and this fails.
    #[test]
    fn the_plan_answers_gemma4s_reuse_grid_and_none_for_the_others() {
        let prompt_pass = |gemma4: bool, pass: u64| {
            effective(
                StateFormat::F32,
                false,
                0,
                false,
                (false, None, None),
                None,
                None,
                None,
                None,
                PromptPassAnswer {
                    pass,
                    reuse_grid: crate::plugin::placement::prompt_cut_grid(gemma4),
                    offered: 0,
                },
            )
            .into_iter()
            .find(|r| r.role == role::PROMPT_PASS)
            .expect("the row")
        };
        let gemma4 = prompt_pass(true, 1024);
        assert!(gemma4.honoured());
        assert_eq!(gemma4.parameters, [1024, 256, 0, 0]);
        assert_eq!(prompt_pass(false, 256).parameters, [256, 0, 0, 0]);
    }
    /// **The host KV store is listed, honoured as asked and echoed with its bytes**: the role is a capability row; a
    /// required `kv-host-store` of `n` bytes is honoured with `n` and read back as `n`; the effective plan names it
    /// REQUIRED with `n` where the plan granted it and leaves it unnamed where it did not. **Mutation.** Drop the row, the
    /// read or the echo: this fails.
    #[test]
    fn the_host_kv_store_is_listed_honoured_and_echoed() {
        assert!(
            capability_rows()
                .iter()
                .any(|row| row.role == role::KV_HOST_STORE)
        );
        let plan = [Role::request(
            role::KV_HOST_STORE,
            Role::REQUIRED,
            Role::NATIVE,
            [3 << 30, 0, 0, 0],
        )];
        let (_, answers) = resolve(&plan, true, ActivationChoice::Fixed).expect("the store");
        assert!(answers[0].honoured());
        assert_eq!(answers[0].parameters[0], 3 << 30);
        assert_eq!(kv_host_store(&plan), Some(3 << 30));
        assert_eq!(kv_host_store(&[]), None);
        let entry = |store| {
            effective(
                StateFormat::F32,
                false,
                0,
                false,
                (false, store, None),
                None,
                None,
                None,
                None,
                PromptPassAnswer {
                    pass: NVIDIA_PROMPT_PASS,
                    reuse_grid: 0,
                    offered: 0,
                },
            )
            .into_iter()
            .find(|r| r.role == role::KV_HOST_STORE)
            .expect("the row")
        };
        let named = entry(Some(3 << 30));
        assert_eq!(
            (named.requirement, named.encoding, named.parameters[0]),
            (Role::REQUIRED, Role::NATIVE, 3 << 30)
        );
        assert!(named.honoured());
        assert_eq!(entry(None).requirement, Role::UNNAMED);
    }

    /// **What the process's other workspaces register is listed, honoured as asked and read back** (role 22,
    /// `host-registrations`): the role is a capability row; a required `[beside, before]` is honoured with both and read
    /// back as asked; a part past the count is not computed, so a required one refuses the plan; the effective plan
    /// leaves it unnamed (a price, not a setting). **Mutation.** Drop the row, honour a part past the count, or name the
    /// role in the effective plan: this fails.
    #[test]
    fn the_host_registrations_are_listed_honoured_and_read_back() {
        assert!(
            capability_rows()
                .iter()
                .any(|row| row.role == role::HOST_REGISTRATIONS)
        );
        let plan = [Role::request(
            role::HOST_REGISTRATIONS,
            Role::REQUIRED,
            Role::NATIVE,
            [8 << 30, 2 << 30, 0, 0],
        )];
        let (_, answers) =
            resolve(&plan, true, ActivationChoice::Fixed).expect("the registrations");
        assert!(answers[0].honoured());
        assert_eq!(answers[0].parameters, [8 << 30, 2 << 30, 0, 0]);
        assert_eq!(host_registrations(&plan), Some((8 << 30, 2 << 30)));
        assert_eq!(host_registrations(&[]), None);
        let past = [Role::request(
            role::HOST_REGISTRATIONS,
            Role::REQUIRED,
            Role::NATIVE,
            [1 << 30, 2 << 30, 0, 0],
        )];
        assert!(resolve(&past, true, ActivationChoice::Fixed).is_err());
        assert!(
            effective(
                StateFormat::F32,
                false,
                0,
                false,
                (false, None, None),
                None,
                None,
                None,
                None,
                PromptPassAnswer {
                    pass: NVIDIA_PROMPT_PASS,
                    reuse_grid: 0,
                    offered: 0,
                },
            )
            .into_iter()
            .find(|r| r.role == role::HOST_REGISTRATIONS)
            .is_none_or(|r| r.requirement == Role::UNNAMED)
        );
    }

    /// **Role 21 is listed only for a card whose copy stream waits on a host word**: the open-time probe's verdict
    /// decides it, and nothing else of the list moves. **Mutation.** List `capability_rows` whatever the verdict: the
    /// refused card lists the disk tier and this fails.
    #[test]
    fn the_disk_tier_is_listed_only_where_the_stream_wait_probe_passed() {
        let listed = |waits| {
            listed_rows(waits)
                .iter()
                .map(|row| row.role)
                .collect::<Vec<_>>()
        };
        assert!(listed(true).contains(&role::KV_DISK_STORE));
        assert!(!listed(false).contains(&role::KV_DISK_STORE));
        let mut without = listed(true);
        without.retain(|listed| *listed != role::KV_DISK_STORE);
        assert_eq!(listed(false), without);
    }

    /// **The disk tier's row is one row of an effective plan the host admits**: listed, `kv-disk-store` is answered once,
    /// REQUIRED with its bytes and seal where the pool opened a tier and unnamed where it opened none, and the plan passes
    /// the host's own check (roles strictly increasing). **Mutation.** Append the opened tier's row after the listed rows
    /// (a second role 21): the host refuses the plan as malformed and fences the session, and this fails.
    #[test]
    fn the_disk_tier_is_one_row_of_an_admitted_effective_plan() {
        assert!(
            listed_rows(true)
                .iter()
                .any(|row| row.role == role::KV_DISK_STORE)
        );
        let plan = |disk| {
            effective(
                StateFormat::F32,
                false,
                8,
                false,
                (true, Some(2 << 30), None),
                disk,
                None,
                None,
                None,
                PromptPassAnswer {
                    pass: NVIDIA_PROMPT_PASS,
                    reuse_grid: 0,
                    offered: 0,
                },
            )
        };
        for (disk, requirement, parameters) in [
            (
                Some((25 << 30, false)),
                Role::REQUIRED,
                [25 << 30, role::KV_DISK_SEAL_NONE, 0, 0],
            ),
            (
                Some((1 << 30, true)),
                Role::REQUIRED,
                [1 << 30, role::KV_DISK_SEAL_AES_256_GCM, 0, 0],
            ),
            (None, Role::UNNAMED, [0; 4]),
        ] {
            let answered = plan(disk);
            tenta_device::plugin::repr::admit_effective_plan(
                &answered,
                tenta_device::plugin::groups::GroupFunction::GetPrecisionPlan,
            )
            .expect("an effective plan the host admits");
            let rows: Vec<_> = answered
                .iter()
                .filter(|entry| entry.role == role::KV_DISK_STORE)
                .collect();
            assert_eq!(rows.len(), 1, "{disk:?}");
            assert_eq!(
                (rows[0].requirement, rows[0].encoding, rows[0].parameters),
                (requirement, Role::NATIVE, parameters),
                "{disk:?}"
            );
            assert_eq!(kv_disk_store_of(&answered), disk);
        }
    }

    /// **Every card whose copy stream waits on a host word lists the key/value disk tier, one-memory or discrete, and a card
    /// whose stream does not lists none, nothing else differing** (the GB10's one-depth tier listed since its served cell).
    ///
    /// **Mutation.** Drop role 21 on the GB10 or on a discrete card, or list it where the stream does not wait: this fails.
    #[test]
    fn a_card_whose_stream_waits_lists_the_disk_tier_on_either_memory() {
        assert!(lists_kv_disk_store(true) && !lists_kv_disk_store(false));
        // one rule on either memory: the GB10 and a discrete card ask the same word
        let waited = listed_rows(true);
        assert_eq!(waited, capability_rows());
        let unwaited = listed_rows(false);
        assert!(!unwaited.iter().any(|row| row.role == role::KV_DISK_STORE));
        let others: Vec<_> = waited
            .into_iter()
            .filter(|row| row.role != role::KV_DISK_STORE)
            .collect();
        assert_eq!(unwaited, others);
    }

    #[test]
    fn the_e4m3_cache_is_one_pair() {
        let pair = [
            ask(role::KV_CACHE_KEY, Role::REQUIRED, E4M3),
            ask(role::KV_CACHE_VALUE, Role::REQUIRED, E4M3),
        ];
        let (_, answers) = resolve(&pair, false, ActivationChoice::Fixed).expect("the pair");
        assert!(answers.iter().all(Role::honoured));
        assert!(kv_e4m3(&pair));
        // one alone: refused if required, answered native if preferred
        assert!(resolve(&pair[..1], false, ActivationChoice::Fixed).is_err());
        let lone = [ask(role::KV_CACHE_KEY, Role::PREFERRED, E4M3)];
        let (_, answers) = resolve(&lone, false, ActivationChoice::Fixed).expect("preferred");
        assert!(!answers[0].honoured());
        assert!(!kv_e4m3(&[
            ask(role::KV_CACHE_KEY, Role::PREFERRED, E4M3),
            ask(role::KV_CACHE_VALUE, Role::PREFERRED, FP16),
        ]));
        // the effective plan names the pair
        let effective = effective(
            StateFormat::F32,
            false,
            0,
            true,
            (false, None, None),
            None,
            None,
            None,
            None,
            PromptPassAnswer {
                pass: NVIDIA_PROMPT_PASS,
                reuse_grid: 0,
                offered: 0,
            },
        );
        let encoding = |which| {
            effective
                .iter()
                .find(|r| r.role == which)
                .map(|r| r.encoding)
        };
        assert_eq!(encoding(role::KV_CACHE_KEY), Some(E4M3));
        assert_eq!(encoding(role::KV_CACHE_VALUE), Some(E4M3));
    }

    #[test]
    fn the_prompt_attention_is_half_precision_unless_a_plan_asks_for_f32() {
        let pair = |requirement, encoding| {
            [
                ask(role::ATTENTION_QK, requirement, encoding),
                ask(role::ATTENTION_PV, requirement, encoding),
            ]
        };
        for (plan, expected) in [
            (
                pair(Role::PREFERRED, Role::NATIVE),
                PromptAttention::Default,
            ),
            (pair(Role::REQUIRED, FP16), PromptAttention::Half),
            (pair(Role::REQUIRED, PLAN_F32), PromptAttention::F32),
        ] {
            let (_, answers) = resolve(&plan, false, ActivationChoice::Fixed).expect("a pair");
            assert_eq!(prompt_attention(&plan, &answers), expected);
        }
        // a preferred f32 pair falls back to the default
        let (_, answers) = resolve(
            &pair(Role::PREFERRED, PLAN_F32),
            false,
            ActivationChoice::Fixed,
        )
        .expect("a pair");
        assert_eq!(
            prompt_attention(&pair(Role::PREFERRED, PLAN_F32), &answers),
            PromptAttention::Default
        );
        // one alone is coupled, so the default stays
        let lone = [ask(role::ATTENTION_QK, Role::PREFERRED, PLAN_F32)];
        let (_, answers) = resolve(&lone, false, ActivationChoice::Fixed).expect("preferred");
        assert_eq!(prompt_attention(&lone, &answers), PromptAttention::Default);
        assert!(
            resolve(
                &[ask(role::ATTENTION_QK, Role::REQUIRED, PLAN_F32)],
                false,
                ActivationChoice::Fixed
            )
            .is_err()
        );
        // where every row takes the one-row tensor-core attention, a required f32 pair is not computed
        assert!(
            resolve(
                &pair(Role::REQUIRED, PLAN_F32),
                true,
                ActivationChoice::Fixed
            )
            .is_err()
        );
        assert!(resolve(&pair(Role::REQUIRED, FP16), true, ActivationChoice::Fixed).is_ok());
        // the effective plan names what runs
        let encoding = |half| {
            effective(
                StateFormat::F32,
                half,
                0,
                false,
                (false, None, None),
                None,
                None,
                None,
                None,
                PromptPassAnswer {
                    pass: NVIDIA_PROMPT_PASS,
                    reuse_grid: 0,
                    offered: 0,
                },
            )
            .iter()
            .find(|r| r.role == role::ATTENTION_PV)
            .map(|r| r.encoding)
        };
        assert_eq!(encoding(true), Some(FP16));
        assert_eq!(encoding(false), Some(PLAN_F32));
    }

    #[test]
    fn the_state_is_sixteen_bit_unless_a_plan_asks_for_f32() {
        assert_eq!(default_state(), StateFormat::F16);
        let (format, answers) = resolve(
            &[ask(role::RECURRENT_STATE, Role::PREFERRED, Role::NATIVE)],
            false,
            ActivationChoice::Fixed,
        )
        .expect("native");
        assert_eq!(format, default_state());
        assert!(!state_written(&[ask(
            role::RECURRENT_STATE,
            Role::PREFERRED,
            Role::NATIVE
        )]));
        assert!(state_written(&[ask(
            role::RECURRENT_STATE,
            Role::REQUIRED,
            PLAN_F32
        )]));
        assert!(answers[0].honoured());
        for (encoding, expected) in [
            (FP16, StateFormat::F16),
            (PLAN_BF16, StateFormat::Bf16),
            (PLAN_F32, StateFormat::F32),
        ] {
            let (format, answers) = resolve(
                &[ask(role::RECURRENT_STATE, Role::REQUIRED, encoding)],
                false,
                ActivationChoice::Fixed,
            )
            .expect("a state");
            assert_eq!(format, expected);
            assert!(answers[0].honoured());
        }
    }

    #[test]
    fn what_is_not_computed_is_refused_if_required_and_answered_native_if_preferred() {
        // FP8 state, an FP8 prompt, an MXFP4 head
        for (role, encoding) in [
            (
                role::RECURRENT_STATE,
                tenta_core_types::encoding_code::PLAN_FP8_E4M3,
            ),
            (
                role::PROMPT_ACTIVATION,
                tenta_core_types::encoding_code::PLAN_FP8_E4M3,
            ),
            (
                role::VOCABULARY_HEAD,
                tenta_core_types::encoding_code::PLAN_MXFP4,
            ),
        ] {
            assert!(
                resolve(
                    &[ask(role, Role::REQUIRED, encoding)],
                    false,
                    ActivationChoice::Fixed
                )
                .is_err()
            );
            let (format, answers) = resolve(
                &[ask(role, Role::PREFERRED, encoding)],
                false,
                ActivationChoice::Fixed,
            )
            .expect("preferred");
            assert_eq!(format, default_state());
            assert_eq!(answers[0].reason, Role::REASON_NOT_COMPUTED);
            assert_eq!(answers[0].encoding, Role::NATIVE);
        }
        // a role nobody knows
        assert!(
            resolve(
                &[ask(99, Role::REQUIRED, Role::NATIVE)],
                false,
                ActivationChoice::Fixed
            )
            .is_err()
        );
        let (_, answers) = resolve(
            &[ask(99, Role::PREFERRED, Role::NATIVE)],
            false,
            ActivationChoice::Fixed,
        )
        .expect("unknown");
        assert_eq!(answers[0].reason, Role::REASON_UNKNOWN_ROLE);
    }

    #[test]
    fn the_hosts_default_plan_is_honoured_and_the_effective_plan_names_the_state() {
        let mut plan = vec![
            ask(role::PROMPT_ACTIVATION, Role::PREFERRED, Role::NATIVE),
            ask(role::VOCABULARY_HEAD, Role::PREFERRED, Role::NATIVE),
            ask(role::KV_CACHE_KEY, Role::PREFERRED, FP16),
            ask(role::KV_CACHE_VALUE, Role::PREFERRED, FP16),
        ];
        plan.push(Role::request(
            role::PROMPT_PASS,
            Role::PREFERRED,
            Role::NATIVE,
            [NVIDIA_PROMPT_PASS, 0, 0, 0],
        ));
        let (_, answers) = resolve(&plan, false, ActivationChoice::Fixed).expect("default");
        assert!(answers.iter().all(Role::honoured), "{answers:?}");
        let effective = effective(
            StateFormat::Bf16,
            false,
            8,
            false,
            (false, None, None),
            None,
            None,
            None,
            None,
            PromptPassAnswer {
                pass: NVIDIA_PROMPT_PASS,
                reuse_grid: 0,
                offered: 0,
            },
        );
        assert_eq!(effective.len(), listed_rows(true).len());
        let state = effective
            .iter()
            .find(|r| r.role == role::RECURRENT_STATE)
            .expect("a state entry");
        assert_eq!(state.encoding, PLAN_BF16);
        let lanes = effective
            .iter()
            .find(|r| r.role == role::VERIFY_LANES)
            .expect("a verify-lanes entry");
        assert_eq!(lanes.parameters[0], 8);
    }

    fn activation_plan(requirement: u32, prompt: u32, decode: u32) -> [Role; 2] {
        [
            ask(role::PROMPT_ACTIVATION, requirement, prompt),
            ask(role::DECODE_ACTIVATION, requirement, decode),
        ]
    }

    /// **The activation roles of an encoder**: `NATIVE` is the integer path where every matrix is a plain Q8_0 one and half
    /// precision where one is not; a written format is honoured when the model computes it; a required Q8 entry on a model
    /// the integer product does not read is refused, a preferred one answered `NOT_COMPUTED`, and so is a graph's storage word.
    #[test]
    fn an_encoders_activations_are_the_integer_path_where_the_model_has_one() {
        let integer = ActivationChoice::Encoder { integer: true };
        let affine = ActivationChoice::Encoder { integer: false };
        for (activations, expected) in [(integer, Activation::Q8Blocks), (affine, Activation::Half)]
        {
            let plan = activation_plan(Role::PREFERRED, Role::NATIVE, Role::NATIVE);
            let (_, answers) = resolve(&plan, false, activations).expect("native");
            assert!(answers.iter().all(Role::honoured));
            assert_eq!(
                encoder_activation(&plan, &answers, activations == integer),
                expected
            );
        }
        // a written format on a model that computes it
        for (encoding, expected) in [
            (PLAN_Q8_BLOCKS, Activation::Q8Blocks),
            (FP16, Activation::Half),
        ] {
            let plan = activation_plan(Role::REQUIRED, encoding, encoding);
            let (_, answers) = resolve(&plan, false, integer).expect("computed");
            assert!(answers.iter().all(Role::honoured));
            assert_eq!(encoder_activation(&plan, &answers, true), expected);
        }
        // a model on half precision: Q8 blocks required is refused, preferred is answered native and not computed
        let plan = activation_plan(Role::REQUIRED, PLAN_Q8_BLOCKS, PLAN_Q8_BLOCKS);
        assert!(resolve(&plan, false, affine).is_err());
        let plan = activation_plan(Role::PREFERRED, PLAN_Q8_BLOCKS, PLAN_Q8_BLOCKS);
        let (_, answers) = resolve(&plan, false, affine).expect("preferred");
        assert!(
            answers
                .iter()
                .all(|a| a.reason == Role::REASON_NOT_COMPUTED)
        );
        assert_eq!(encoder_activation(&plan, &answers, false), Activation::Half);
        // a graph's storage word is no decoder's or encoder's: a required binary16 arena is refused, a preferred one answered
        // native and not computed, never echoed as honoured
        let stored = |requirement| {
            [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION]
                .map(|which| Role::request(which, requirement, FP16, [0, 1, 0, 0]))
        };
        assert!(resolve(&stored(Role::REQUIRED), false, integer).is_err());
        let (_, answers) = resolve(&stored(Role::PREFERRED), false, integer).expect("preferred");
        assert!(answers.iter().all(|a| (a.encoding, a.parameters, a.reason)
            == (Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED)));
        // half precision is always computed by an encoder; f32 activations are not
        assert!(resolve(&activation_plan(Role::REQUIRED, FP16, FP16), false, affine).is_ok());
        let plan = activation_plan(Role::REQUIRED, PLAN_F32, PLAN_F32);
        assert!(resolve(&plan, false, integer).is_err());
    }

    /// **An encoder's attention roles**: half precision and `NATIVE` (the default, the flash kernels) and `f32` (the opt-out,
    /// the `f32` kernels) are computed whatever the card's decode attention is, as one pair; a decoder on a flash card
    /// still refuses `f32`. The prompt-attention mode follows the required pair.
    ///
    /// **Mutation.** Refuse `f32` for an encoder on a flash card, honour it for a decoder there, or let one product alone
    /// through: a row below fails.
    #[test]
    fn an_encoders_attention_computes_half_by_default_and_f32_as_the_opt_out() {
        let pair = |requirement, encoding| {
            [
                ask(role::ATTENTION_QK, requirement, encoding),
                ask(role::ATTENTION_PV, requirement, encoding),
            ]
        };
        let encoder = ActivationChoice::Encoder { integer: true };
        for flash in [true, false] {
            let plan = pair(Role::REQUIRED, PLAN_F32);
            let (_, answers) =
                resolve(&plan, flash, encoder).expect("an encoder computes f32 attention");
            assert!(answers.iter().all(Role::honoured));
            assert_eq!(prompt_attention(&plan, &answers), PromptAttention::F32);
            let plan = pair(Role::REQUIRED, FP16);
            let (_, answers) = resolve(&plan, flash, encoder).expect("and half");
            assert_eq!(prompt_attention(&plan, &answers), PromptAttention::Half);
            let plan = pair(Role::PREFERRED, Role::NATIVE);
            let (_, answers) = resolve(&plan, flash, encoder).expect("and the native choice");
            assert_eq!(prompt_attention(&plan, &answers), PromptAttention::Default);
        }
        // a decoder on a flash card has the half attention alone
        assert!(
            resolve(
                &pair(Role::REQUIRED, PLAN_F32),
                true,
                ActivationChoice::Fixed
            )
            .is_err()
        );
        assert!(
            resolve(
                &pair(Role::REQUIRED, PLAN_F32),
                false,
                ActivationChoice::Fixed
            )
            .is_ok()
        );
        // one product alone is not a mode
        let lone = [ask(role::ATTENTION_QK, Role::REQUIRED, PLAN_F32)];
        assert!(resolve(&lone, true, encoder).is_err());
        // the rows advertise both
        for row in capability_rows()
            .iter()
            .filter(|row| matches!(row.role, role::ATTENTION_QK | role::ATTENTION_PV))
        {
            assert!(row.computes(FP16) && row.computes(PLAN_F32));
        }
    }

    /// **A decoder computes its own activations**: only the native entry is honoured, and its effective plan names none.
    #[test]
    fn a_decoder_honours_no_activation_format() {
        let plan = activation_plan(Role::REQUIRED, PLAN_Q8_BLOCKS, PLAN_Q8_BLOCKS);
        assert!(resolve(&plan, false, ActivationChoice::Fixed).is_err());
        let plan = activation_plan(Role::PREFERRED, FP16, FP16);
        let (_, answers) = resolve(&plan, false, ActivationChoice::Fixed).expect("preferred");
        assert!(
            answers
                .iter()
                .all(|a| a.reason == Role::REASON_NOT_COMPUTED)
        );
        let plan = activation_plan(Role::REQUIRED, Role::NATIVE, Role::NATIVE);
        assert!(resolve(&plan, false, ActivationChoice::Fixed).is_ok());
        for entry in effective(
            StateFormat::F32,
            false,
            0,
            false,
            (false, None, None),
            None,
            None,
            None,
            None,
            PromptPassAnswer {
                pass: NVIDIA_PROMPT_PASS,
                reuse_grid: 0,
                offered: 0,
            },
        )
        .iter()
        .filter(|e| matches!(e.role, role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION))
        {
            assert_eq!(entry.encoding, Role::NATIVE);
        }
    }

    /// **The prompt and the decode share one activation format**: a second, different one is refused if required and
    /// answered coupled if preferred.
    #[test]
    fn the_prompt_and_the_decode_share_one_activation_format() {
        let integer = ActivationChoice::Encoder { integer: true };
        let plan = activation_plan(Role::REQUIRED, PLAN_Q8_BLOCKS, FP16);
        assert!(resolve(&plan, false, integer).is_err());
        let plan = activation_plan(Role::PREFERRED, PLAN_Q8_BLOCKS, FP16);
        let (_, answers) = resolve(&plan, false, integer).expect("preferred");
        assert!(answers[0].honoured());
        assert_eq!(answers[1].reason, Role::REASON_COUPLED);
        assert_eq!(
            encoder_activation(&plan, &answers, true),
            Activation::Q8Blocks
        );
    }

    /// **The effective plan names the format the encoder computes**, and the rows advertise the encoders' two formats and the
    /// `f32` that only a graph load computes.
    #[test]
    fn the_effective_plan_names_the_activation_format() {
        for (activation, expected) in [
            (Some(Activation::Q8Blocks), PLAN_Q8_BLOCKS),
            (Some(Activation::Half), FP16),
            (None, Role::NATIVE),
        ] {
            let plan = effective(
                StateFormat::F32,
                false,
                0,
                false,
                (false, None, None),
                None,
                None,
                activation,
                None,
                PromptPassAnswer {
                    pass: NVIDIA_PROMPT_PASS,
                    reuse_grid: 0,
                    offered: 0,
                },
            );
            for which in [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION] {
                let entry = plan.iter().find(|e| e.role == which).expect("an entry");
                assert_eq!(entry.encoding, expected);
                assert!(entry.honoured());
            }
        }
        for row in capability_rows()
            .iter()
            .filter(|row| matches!(row.role, role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION))
        {
            row.admit().expect("a row the host admits");
            assert!(row.computes(PLAN_Q8_BLOCKS) && row.computes(FP16) && row.computes(PLAN_F32));
            assert_eq!(row.computes(PLAN_BF16), row.role == role::PROMPT_ACTIVATION);
        }
    }

    /// **Muse Glimmer's load honours the host's per-token INT8 pair and answers it** (ADR-0050 amendment of 2026-12-19,
    /// the review's High): the host's default (`INT8` preferred on `prompt-activation` and `decode-activation`) is
    /// honoured `INT8` on both under [`ActivationChoice::MuseGlimmerToken`] and echoed `INT8` in the effective plan, so the
    /// start line reads `int8-token`; every other decoder's load (`Fixed`, Gemma 4's NVFP4 road) answers the same pair
    /// native, not computed, its effective plan unchanged, and a required `INT8` there is refused; the exact road on
    /// Muse Glimmer (a required native entry on either role, `--prompt-precision exact` or `--decode-precision exact`) is
    /// refused by name (`placement::muse_glimmer_plan_refusal`).
    ///
    /// **Mutation.** Drop the `MuseGlimmerToken` arm of `computes`: the pair answers native; drop [`token_int8_echo`]: the
    /// effective plan reads native.
    #[test]
    fn muse_glimmers_load_honours_and_answers_the_int8_token_pair() {
        let ask = |which, requirement| Role::request(which, requirement, PLAN_INT8, [0; 4]);
        let pair = [
            ask(role::PROMPT_ACTIVATION, Role::PREFERRED),
            ask(role::DECODE_ACTIVATION, Role::PREFERRED),
        ];
        let (_, answers) =
            resolve(&pair, true, ActivationChoice::MuseGlimmerToken).expect("the pair");
        for answer in &answers {
            assert_eq!(answer.encoding, PLAN_INT8);
            assert!(answer.honoured());
        }
        for other in [ActivationChoice::Fixed, ActivationChoice::Gemma4Nvfp4] {
            let (_, answers) = resolve(&pair, true, other).expect("answered");
            for answer in &answers {
                assert_eq!(answer.encoding, Role::NATIVE, "{other:?}");
                assert_eq!(answer.reason, Role::REASON_NOT_COMPUTED, "{other:?}");
            }
            assert!(
                resolve(&[ask(role::DECODE_ACTIVATION, Role::REQUIRED)], true, other).is_err(),
                "{other:?}"
            );
        }
        let effective_plan = || {
            effective(
                default_state(),
                true,
                0,
                false,
                (true, None, None),
                None,
                None,
                None,
                None,
                PromptPassAnswer {
                    pass: NVIDIA_PROMPT_PASS,
                    reuse_grid: 0,
                    offered: 0,
                },
            )
        };
        let mut plan = effective_plan();
        token_int8_echo(ActivationChoice::MuseGlimmerToken, &mut plan);
        for which in [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION] {
            let entry = plan
                .iter()
                .find(|entry| entry.role == which)
                .expect("an entry");
            assert_eq!(entry.encoding, PLAN_INT8);
        }
        for other in [ActivationChoice::Fixed, ActivationChoice::Gemma4Nvfp4] {
            let mut plan = effective_plan();
            token_int8_echo(other, &mut plan);
            assert_eq!(plan, effective_plan(), "{other:?}");
        }
        // the exact road on Muse Glimmer, either role, `NATIVE` or `f32`
        for which in [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION] {
            for encoding in [Role::NATIVE, PLAN_F32] {
                let exact = [Role::request(which, Role::REQUIRED, encoding, [0; 4])];
                assert_eq!(
                    crate::plugin::placement::muse_glimmer_plan_refusal(&exact),
                    Some(crate::dense::muse_glimmer::MUSE_GLIMMER_EXACT_REFUSED)
                );
            }
        }
        assert_eq!(
            crate::plugin::placement::muse_glimmer_plan_refusal(&pair),
            None
        );
    }

    /// **A graph load's activation roles name the operands its matrix unit multiplies**: `FP16` is the operand pair on the Convs alone
    /// (its `parameters[0]` zero), one `f16` term on the Convs and the MatMuls (one) or the pairs on both (two, ADR-0050 amendment of
    /// 2026-12-04), `f32` and `NATIVE` the exact kernels, the prompt and the decode one format and one term count, another term count
    /// and anything a graph does not read refused if required.
    ///
    /// The storage word (`parameters[1]`, ADR-0050 amendment of 2026-12-02) beside any term count: `1` stores every arena value as
    /// binary16 and is answered as given, `0` stores `f32`, any other value is not a word; the prompt and the decode share one storage, a
    /// mismatch refused when required and answered coupled when preferred.
    ///
    /// **Mutation.** Map `f32` to the matrix unit, let the decode role disagree with the prompt (in format, term count or storage), map
    /// one operand term to the pairs, put the pair road's MatMuls on the matrix unit or keep the word two's exact, honour a
    /// non-activation role in a format, answer storage `1` as `0` or store half without it, or honour a storage of `2`: a row below
    /// fails.
    #[test]
    fn a_graph_loads_activation_roles_choose_the_convolution_operands() {
        let both = |requirement, prompt, decode| {
            [
                ask(role::PROMPT_ACTIVATION, requirement, prompt),
                ask(role::DECODE_ACTIVATION, requirement, decode),
            ]
        };
        // no plan and the native choice are the exact kernels: the half format is asked for by name
        let none = resolve_graph(&[]).expect("no plan");
        assert_eq!(
            (
                none.operands,
                none.matmuls,
                none.storage,
                none.answers.len()
            ),
            (None, None, Stored::F32, 0)
        );
        let native = both(Role::PREFERRED, Role::NATIVE, Role::NATIVE);
        assert_eq!(resolve_graph(&native).expect("native").operands, None);
        for (encoding, want) in [(FP16, Some(ConvMmaOperands::HalfPair)), (PLAN_F32, None)] {
            let plan = both(Role::REQUIRED, encoding, encoding);
            let resolved = resolve_graph(&plan).expect("a computed format");
            // the pair road keeps the MatMuls exact
            assert_eq!(
                (resolved.operands, resolved.matmuls, resolved.storage),
                (want, None, Stored::F32)
            );
            assert!(
                resolved
                    .answers
                    .iter()
                    .all(|a| a.honoured() && a.encoding == encoding)
            );
        }
        // formats a graph does not read: refused if required, answered native if preferred
        for other in [PLAN_Q8_BLOCKS, PLAN_BF16] {
            assert!(resolve_graph(&both(Role::REQUIRED, other, other)).is_err());
            let resolved = resolve_graph(&both(Role::PREFERRED, other, other)).expect("preferred");
            assert_eq!((resolved.operands, resolved.matmuls), (None, None));
            assert!(resolved.answers.iter().all(|a| !a.honoured()));
        }
        // one binary16 term an operand (a speech graph's word, parameters[0] = 1) is the one-term mode on the Convs and the MatMuls;
        // the pairs on both (2) the pairs on the Convs and on the MatMuls; one term on the Convs' inputs (3) the weights' pairs on the
        // Convs and the pairs on the MatMuls; four is not computed
        let terms = |requirement, count| {
            [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION]
                .map(|which| Role::request(which, requirement, FP16, [count, 0, 0, 0]))
        };
        for (count, convs, matmuls) in [
            (1, ConvMmaOperands::Half, ConvMmaOperands::Half),
            (2, ConvMmaOperands::HalfPair, ConvMmaOperands::HalfPair),
            (3, ConvMmaOperands::WeightPair, ConvMmaOperands::HalfPair),
        ] {
            let resolved = resolve_graph(&terms(Role::REQUIRED, count)).expect("computed");
            assert_eq!(
                (resolved.operands, resolved.matmuls),
                (Some(convs), Some(matmuls))
            );
            assert!(
                resolved
                    .answers
                    .iter()
                    .all(|a| a.honoured() && a.encoding == FP16 && a.parameters[0] == count)
            );
        }
        assert!(resolve_graph(&terms(Role::REQUIRED, 4)).is_err());
        let resolved = resolve_graph(&terms(Role::PREFERRED, 4)).expect("preferred");
        assert_eq!((resolved.operands, resolved.matmuls), (None, None));
        assert!(
            resolved
                .answers
                .iter()
                .all(|a| !a.honoured() && a.encoding == Role::NATIVE)
        );
        // the storage word beside either term count: 1 is binary16 storage, answered as given; 0 is f32
        let stored = |requirement, terms, storage| {
            [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION]
                .map(|which| Role::request(which, requirement, FP16, [terms, storage, 0, 0]))
        };
        for (terms, operands) in [
            (0, ConvMmaOperands::HalfPair),
            (1, ConvMmaOperands::Half),
            (2, ConvMmaOperands::HalfPair),
        ] {
            for requirement in [Role::PREFERRED, Role::REQUIRED] {
                for (word, want) in [(0, Stored::F32), (1, Stored::F16)] {
                    let resolved =
                        resolve_graph(&stored(requirement, terms, word)).expect("computed");
                    assert_eq!(
                        (resolved.operands, resolved.storage),
                        (Some(operands), want)
                    );
                    assert!(resolved.answers.iter().all(|a| a.honoured()
                        && a.encoding == FP16
                        && a.parameters[..2] == [terms, word]));
                }
            }
            // a storage of 2 is no word: refused if required, answered native and f32 if preferred
            assert!(resolve_graph(&stored(Role::REQUIRED, terms, 2)).is_err());
            let resolved = resolve_graph(&stored(Role::PREFERRED, terms, 2)).expect("preferred");
            assert_eq!(
                (resolved.operands, resolved.matmuls, resolved.storage),
                (None, None, Stored::F32)
            );
            assert!(resolved.answers.iter().all(|a| !a.honoured()));
        }
        // the Conv the binary16 storage starts at (the amendment of 2026-12-04): beside storage 1, answered as given; beside storage 0
        // no word; and the prompt and the decode one Conv
        let from = |requirement, storage, conv| {
            [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION]
                .map(|which| Role::request(which, requirement, FP16, [0, storage, conv, 0]))
        };
        let resolved = resolve_graph(&from(Role::REQUIRED, 1, 34)).expect("computed");
        assert_eq!((resolved.storage, resolved.half_from), (Stored::F16, 34));
        assert!(
            resolved
                .answers
                .iter()
                .all(|a| a.honoured() && a.parameters[..3] == [0, 1, 34])
        );
        assert_eq!(
            resolve_graph(&from(Role::REQUIRED, 1, 0))
                .expect("whole")
                .half_from,
            0
        );
        assert!(resolve_graph(&from(Role::REQUIRED, 0, 34)).is_err());
        let resolved = resolve_graph(&from(Role::PREFERRED, 0, 34)).expect("preferred");
        assert_eq!((resolved.storage, resolved.half_from), (Stored::F32, 0));
        assert!(
            resolve_graph(&[
                Role::request(role::PROMPT_ACTIVATION, Role::REQUIRED, FP16, [0, 1, 34, 0]),
                Role::request(role::DECODE_ACTIVATION, Role::REQUIRED, FP16, [0, 1, 33, 0]),
            ])
            .is_err()
        );
        // the prompt and the decode one storage: a mismatch refused when required, answered coupled when preferred
        let split = |requirement| {
            [
                Role::request(role::PROMPT_ACTIVATION, requirement, FP16, [0, 1, 0, 0]),
                Role::request(role::DECODE_ACTIVATION, requirement, FP16, [0, 0, 0, 0]),
            ]
        };
        assert!(resolve_graph(&split(Role::REQUIRED)).is_err());
        let resolved = resolve_graph(&split(Role::PREFERRED)).expect("coupled");
        assert_eq!(
            (resolved.operands, resolved.storage),
            (Some(ConvMmaOperands::HalfPair), Stored::F16)
        );
        let answers = resolved.answers;
        assert!(answers[0].honoured() && answers[0].parameters[1] == 1);
        assert!(!answers[1].honoured() && answers[1].reason == Role::REASON_COUPLED);
        // `f32` stores f32 and ignores a stray storage word
        let f32_stray = both(Role::REQUIRED, PLAN_F32, PLAN_F32)
            .map(|entry| Role::request(entry.role, Role::REQUIRED, PLAN_F32, [0, 1, 0, 0]));
        assert_eq!(
            resolve_graph(&f32_stray).expect("one format").storage,
            Stored::F32
        );
        // the prompt and the decode one term count
        let mixed = [
            Role::request(role::PROMPT_ACTIVATION, Role::REQUIRED, FP16, [1, 0, 0, 0]),
            Role::request(role::DECODE_ACTIVATION, Role::REQUIRED, FP16, [0, 0, 0, 0]),
        ];
        assert!(resolve_graph(&mixed).is_err());
        // the pairs on the Convs alone (0) and on both (2) are two words: a prompt and a decode that differ are refused
        let pairs_mixed = [
            Role::request(role::PROMPT_ACTIVATION, Role::REQUIRED, FP16, [2, 0, 0, 0]),
            Role::request(role::DECODE_ACTIVATION, Role::REQUIRED, FP16, [0, 0, 0, 0]),
        ];
        assert!(resolve_graph(&pairs_mixed).is_err());
        // `f32` ignores a term count: a stray parameter does not split the prompt from the decode
        let stray = [
            Role::request(
                role::PROMPT_ACTIVATION,
                Role::REQUIRED,
                PLAN_F32,
                [3, 0, 0, 0],
            ),
            Role::request(
                role::DECODE_ACTIVATION,
                Role::REQUIRED,
                PLAN_F32,
                [0, 0, 0, 0],
            ),
        ];
        assert_eq!(resolve_graph(&stray).expect("one format").operands, None);
        // the two roles are one format
        assert!(resolve_graph(&both(Role::REQUIRED, FP16, PLAN_F32)).is_err());
        let resolved = resolve_graph(&both(Role::PREFERRED, FP16, PLAN_F32)).expect("coupled");
        assert_eq!(resolved.operands, Some(ConvMmaOperands::HalfPair));
        assert!(resolved.answers[0].honoured() && !resolved.answers[1].honoured());
        // a graph has no recurrent state or cache
        assert!(resolve_graph(&[ask(role::RECURRENT_STATE, Role::REQUIRED, FP16)]).is_err());
        let resolved =
            resolve_graph(&[ask(role::KV_CACHE_KEY, Role::PREFERRED, FP16)]).expect("preferred");
        assert!(!resolved.answers[0].honoured());
    }

    fn lanes_ask(requirement: u32, lanes: u64) -> Role {
        Role::request(
            role::VERIFY_LANES,
            requirement,
            Role::NATIVE,
            [lanes, 0, 0, 0],
        )
    }

    /// **The `verify-lanes` role (code 12)**: honoured with its first parameter (clamped to the engine's lanes), zero
    /// for a server that never verifies, absent when the plan does not name it.
    #[test]
    fn the_verify_lanes_role_carries_the_hosts_count() {
        assert_eq!(verify_lanes(&[]), None);
        assert_eq!(verify_lanes(&[lanes_ask(Role::PREFERRED, 8)]), Some(8));
        assert_eq!(verify_lanes(&[lanes_ask(Role::PREFERRED, 0)]), Some(0));
        assert_eq!(
            verify_lanes(&[lanes_ask(Role::PREFERRED, 500)]),
            Some(VERIFY_LANES as u64)
        );
        // a lane count in a non-native encoding is not a lane count
        let odd = Role::request(role::VERIFY_LANES, Role::PREFERRED, FP16, [8, 0, 0, 0]);
        assert_eq!(verify_lanes(&[odd]), None);
        for (asked, answered) in [(8, 8), (0, 0), (500, VERIFY_LANES as u64)] {
            let (_, answers) = resolve(
                &[lanes_ask(Role::REQUIRED, asked)],
                false,
                ActivationChoice::Fixed,
            )
            .expect("honoured");
            assert!(answers[0].honoured());
            assert_eq!(answers[0].parameters[0], answered);
        }
    }

    #[test]
    fn the_exchange_is_bf16_unless_a_plan_asks_for_f32() {
        let ask_exchange =
            |requirement, encoding| ask(role::TENSOR_PARALLEL_EXCHANGE, requirement, encoding);
        for (encoding, wire) in [
            (PLAN_BF16, Some(ExchangeWire::Bf16)),
            (PLAN_F32, Some(ExchangeWire::F32)),
            (FP16, Some(ExchangeWire::F16)),
            (Role::NATIVE, None),
        ] {
            let plan = [ask_exchange(Role::REQUIRED, encoding)];
            let (_, answers) = resolve(&plan, false, ActivationChoice::Fixed)
                .expect("a wire this backend carries");
            assert_eq!(
                exchange_wish(&plan, &answers),
                wire.map(|wire| (wire, true))
            );
        }
        // E4M3 is not carried: required refuses, preferred is answered native
        assert!(
            resolve(
                &[ask_exchange(Role::REQUIRED, E4M3)],
                false,
                ActivationChoice::Fixed
            )
            .is_err()
        );
        let plan = [ask_exchange(Role::PREFERRED, E4M3)];
        let (_, answers) = resolve(&plan, false, ActivationChoice::Fixed).expect("preferred");
        assert!(!answers[0].honoured());
        assert_eq!(exchange_wish(&plan, &answers), None);
        // the effective plan names the wire the group runs, and nothing on one card
        let named = |exchange| {
            effective(
                StateFormat::F32,
                false,
                0,
                false,
                (false, None, None),
                None,
                exchange,
                None,
                None,
                PromptPassAnswer {
                    pass: NVIDIA_PROMPT_PASS,
                    reuse_grid: 0,
                    offered: 0,
                },
            )
            .iter()
            .find(|r| r.role == role::TENSOR_PARALLEL_EXCHANGE)
            .map(|r| r.encoding)
        };
        assert_eq!(named(Some(ExchangeWire::Bf16)), Some(PLAN_BF16));
        assert_eq!(named(Some(ExchangeWire::F32)), Some(PLAN_F32));
        assert_eq!(named(None), Some(Role::NATIVE));
    }

    /// The host refuses a composed exchange the exchange row does not advertise, so every wire this backend can
    /// compose must be in its row.
    #[test]
    fn every_composable_wire_is_advertised() {
        let rows = capability_rows();
        let row = rows
            .iter()
            .find(|row| row.role == role::TENSOR_PARALLEL_EXCHANGE)
            .expect("the exchange row");
        for wire in [ExchangeWire::F32, ExchangeWire::Bf16, ExchangeWire::F16] {
            assert!(row.computes(wire.plan_encoding()), "{wire:?}");
        }
    }

    /// **The attention's accumulation width is a plan role**: half and single precision are computed, the native word is the
    /// architecture's, the width an honoured entry names is what the load runs and the effective plan reports it.
    #[test]
    fn the_attention_accumulation_width_is_a_plan_role() {
        use crate::emitter::kernels::paged_flash::AttentionAccumulate;
        for (encoding, width) in [
            (FP16, Some(AttentionAccumulate::F16)),
            (PLAN_F32, Some(AttentionAccumulate::F32)),
            (Role::NATIVE, None),
        ] {
            let plan = [ask(role::ATTENTION_ACCUMULATE, Role::REQUIRED, encoding)];
            let (_, answers) = resolve(&plan, true, ActivationChoice::Fixed).expect("computed");
            assert!(answers.iter().all(Role::honoured));
            assert_eq!(
                attention_accumulate(&plan, &answers),
                width.map(|width| (width, true))
            );
        }
        assert!(
            resolve(
                &[ask(role::ATTENTION_ACCUMULATE, Role::REQUIRED, PLAN_BF16)],
                true,
                ActivationChoice::Fixed
            )
            .is_err()
        );
        let row = |accumulate: Option<AttentionAccumulate>| {
            effective(
                StateFormat::F32,
                true,
                0,
                false,
                (false, None, None),
                None,
                None,
                None,
                accumulate.map(|width| (width, 192)),
                PromptPassAnswer {
                    pass: NVIDIA_PROMPT_PASS,
                    reuse_grid: 0,
                    offered: 0,
                },
            )
            .iter()
            .find(|entry| entry.role == role::ATTENTION_ACCUMULATE)
            .map(|entry| entry.encoding)
        };
        assert_eq!(row(Some(AttentionAccumulate::F16)), Some(FP16));
        assert_eq!(row(Some(AttentionAccumulate::F32)), Some(PLAN_F32));
        assert_eq!(row(None), Some(Role::NATIVE));
    }

    /// **Gemma 4 NVFP4 runs BF16 intermediate activations by default, opts out to `f32` on required `NATIVE`, and
    /// refuses `BF16` on other models** (ADR-0050 amendment of 2026-12-13).
    #[test]
    fn gemma4_nvfp4_defaults_to_bf16_activations_and_exact_opts_out() {
        let g4 = ActivationChoice::Gemma4Nvfp4;
        // Default / preferred native: enabled, not required
        let pref = [ask(role::PROMPT_ACTIVATION, Role::PREFERRED, Role::NATIVE)];
        let (_, answers) = resolve(&pref, true, g4).expect("preferred native");
        assert_eq!(gemma4_bf16_activations(&pref, &answers), (true, false));
        // --prompt-precision exact / --precision exact (required native): disabled
        let exact = [ask(role::PROMPT_ACTIVATION, Role::REQUIRED, Role::NATIVE)];
        let (_, answers) = resolve(&exact, true, g4).expect("required native");
        assert_eq!(gemma4_bf16_activations(&exact, &answers), (false, false));
        // --prompt-precision bf16 (required BF16): enabled and required
        let bf16 = [ask(role::PROMPT_ACTIVATION, Role::REQUIRED, PLAN_BF16)];
        let (_, answers) = resolve(&bf16, true, g4).expect("required bf16");
        assert!(answers[0].honoured());
        assert_eq!(gemma4_bf16_activations(&bf16, &answers), (true, true));
        // Another decoder refuses required BF16; Gemma 4 refuses BF16 on decode-activation and f32 flash attention
        assert!(resolve(&bf16, true, ActivationChoice::Fixed).is_err());
        assert!(
            resolve(
                &[ask(role::DECODE_ACTIVATION, Role::REQUIRED, PLAN_BF16)],
                true,
                g4
            )
            .is_err()
        );
        assert!(
            resolve(
                &[
                    ask(role::ATTENTION_QK, Role::REQUIRED, PLAN_F32),
                    ask(role::ATTENTION_PV, Role::REQUIRED, PLAN_F32),
                ],
                true,
                g4
            )
            .is_err()
        );
        // H1: required BF16 prompt-activation + WEIGHT_COPY_LAYER_MATRICES is refused by name; head-only copy stays allowed
        let copy_head = Role::request(
            role::WEIGHT_COPY,
            Role::REQUIRED,
            PLAN_Q8_BLOCKS,
            [u64::from(PLAN_BF16), role::WEIGHT_COPY_HEAD, 0, 0],
        );
        let copy_layers = Role::request(
            role::WEIGHT_COPY,
            Role::REQUIRED,
            PLAN_Q8_BLOCKS,
            [
                u64::from(PLAN_BF16),
                role::WEIGHT_COPY_HEAD | role::WEIGHT_COPY_LAYER_MATRICES,
                0,
                0,
            ],
        );
        let with_head = [
            ask(role::PROMPT_ACTIVATION, Role::REQUIRED, PLAN_BF16),
            copy_head,
        ];
        let (_, answers) = resolve(&with_head, true, g4).expect("bf16 + head-only copy allowed");
        assert!(answers.iter().all(Role::honoured));
        assert_eq!(gemma4_bf16_activations(&with_head, &answers), (true, true));
        let with_layers = [
            ask(role::PROMPT_ACTIVATION, Role::REQUIRED, PLAN_BF16),
            copy_layers,
        ];
        let refused = resolve(&with_layers, true, g4).expect_err("bf16 + layer copy refused");
        assert!(
            refused.contains("WEIGHT_COPY_LAYER_MATRICES") && refused.contains("prompt-activation"),
            "{refused}"
        );
        // Preferred BF16 + layer copy degrades cleanly (not refused, bf16 disabled, coupled answer)
        let pref_layers = [
            ask(role::PROMPT_ACTIVATION, Role::PREFERRED, PLAN_BF16),
            copy_layers,
        ];
        let (_, answers) = resolve(&pref_layers, true, g4).expect("preferred bf16 + layer copy");
        assert_eq!(answers[0].reason, Role::REASON_COUPLED);
        assert_eq!(
            gemma4_bf16_activations(&pref_layers, &answers),
            (false, false)
        );
        // Default (preferred native) + layer copy disables BF16 activations cleanly
        let def_layers = [
            ask(role::PROMPT_ACTIVATION, Role::PREFERRED, Role::NATIVE),
            copy_layers,
        ];
        let (_, answers) = resolve(&def_layers, true, g4).expect("default + layer copy");
        assert_eq!(
            gemma4_bf16_activations(&def_layers, &answers),
            (false, false)
        );
    }
}
