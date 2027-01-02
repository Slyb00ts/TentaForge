// =============================================================================
// File: precision.rs
// Description: This backend's side of ABI 22 group 24 (ADR-0050): the precision roles it computes,
//              a requested plan resolved into one model's precision, and a sealed model's
//              effective plan.
// Example: let (planned, answer) = precision::resolve_plan(&plan, Some(&shape))?;
// =============================================================================

//! **What the AMD engines compute, as plan roles** (ADR-0050, "Backends"):
//!
//! - `prompt-activation`, `attention-qk` and `attention-pv`: native or FP8 E4M3 — one mode, the
//!   W4A8 prompt (E4M3 activations under a token's scale and the E4M3 prompt attention, S14–S18), so
//!   the two attention roles answer `COUPLED` to the activation role;
//! - `vocabulary-head`: native or MXFP4 with the BF16 rerank of sixteen candidates a slice (S19/S20
//!   level 1), built when a drafter attaches;
//! - `tensor-parallel-exchange`: BF16 (fixed code 1, the default of a hybrid group of every size
//!   since the owner decisions of 2026-11-08: every partial rounded to BF16, summed in `f32` by the
//!   rank tree), `f32` (code 0, the exact exchange, `--exchange-precision f32`), or `e4m3-block16`
//!   for a pair's verify partials (S19 level 2), which needs the MXFP4 head; the dense engine's
//!   groups exchange `f32`;
//! - `kv-cache-key` and `kv-cache-value`: native, FP16 or FP8 E4M3, as a pair (the catalogue's
//!   `fp16/fp16` and `fp8-e4m3/fp8-e4m3`; the FP8 pair is the hybrid engine's);
//! - `prompt-pass`: 256 to 8192 rows, powers of two;
//! - `decode-activation`: native or FP8 E4M3 (`parameters[0]` zero, one scale a token): every MXFP4
//!   product of a step or verify pass reads its input rounded to E4M3 under the token's scale
//!   `max |x| / 448` (TF-P02-104, the W4A8 decode numerics); a prompt pass keeps the prompt part's;
//! - `prompt-activation` and `decode-activation` also `INT8` (no parameter): Muse Glimmer's per-token eight-bit
//!   activations (`tenta_quant::token_int8`, ADR-0050 amendment of 2026-12-19), each role its pass's alone, computed on
//!   Muse Glimmer's shape alone;
//! - `weight-storage` and `recurrent-state`: native only.

use crate::kernels::catalogue::CacheStreams;
use crate::kernels::precision::{
    DecodeActivation, DecodePrecision, Demands, GroupExchange, ModelPrecision, Outcome, Planned,
    PromptPrecision, TokenInt8,
};
use tenta_device::plugin::repr::{
    PrecisionCapabilityRepr as Row, PrecisionRoleRepr as Role, precision_role as role,
};

/// Fixed code 0: `f32`.
const F32: u32 = 0;
/// Fixed code 1: BF16, the tensor group's default exchange (ADR-0050 amendment of 2026-11-08).
const BF16: u32 = 1;
use tenta_core_types::encoding_code::{
    PLAN_FP8_E4M3 as FP8_E4M3, PLAN_FP16 as FP16, PLAN_INT8 as INT8, PLAN_INT16 as INT16,
    PLAN_MXFP4 as MXFP4, PLAN_Q8_BLOCKS as Q8_BLOCKS,
};
/// The parameters of a prompt whose activations are one BF16 term each, which is a composition of its own.
pub(super) const SINGLE_TERM: [u64; 4] = [1, 0, 0, 0];
/// The BF16 rerank's candidates a slice (TF-P02-095 S19).
const RERANK_CANDIDATES: u64 = 16;
/// **The capability rows this backend answers** (ADR-0050 decision 2), roles in increasing order.
#[must_use]
pub(crate) fn capability_rows() -> Vec<Row> {
    vec![
        Row::native(role::WEIGHT_STORAGE),
        // `Q8_BLOCKS`, `BF16` and `INT16` are NemoChonk Nano's alone (`super::nano`), and `BF16` its original release's
        Row::native(role::PROMPT_ACTIVATION)
            .with(FP8_E4M3)
            .with(INT8)
            .with(Q8_BLOCKS)
            .with(BF16),
        Row::native(role::DECODE_ACTIVATION)
            .with(FP8_E4M3)
            .with(INT8)
            .with(INT16),
        Row::native(role::VOCABULARY_HEAD).with(MXFP4),
        Row::native(role::ATTENTION_QK).with(FP8_E4M3),
        Row::native(role::ATTENTION_PV).with(FP8_E4M3),
        Row::native(role::KV_CACHE_KEY).with(FP16).with(FP8_E4M3),
        Row::native(role::KV_CACHE_VALUE).with(FP16).with(FP8_E4M3),
        Row::native(role::RECURRENT_STATE).with(F32),
        Row::native(role::TENSOR_PARALLEL_EXCHANGE)
            .with(F32)
            .with(BF16)
            .with(FP8_E4M3)
            .with_parameter(0, role::EXCHANGE_VERIFY_PARTIALS),
        // the passes a plan may name: up to the longest one, ABI 19's `prefill_chunk_positions`
        Row::native(role::PROMPT_PASS).with_parameter(
            crate::kernels::working::CHUNK_TOKENS as u64,
            crate::kernels::working::longest_pass() as u64,
        ),
        // `verify-lanes` (ADR-0050 amendment of 2026-10-28): the verify shadows the mixed engine holds for a routed stream
        // whole on one card, answered in the effective plan alone (`ModelReport::verify_lanes`); no plan sizes them
        Row::native(role::VERIFY_LANES),
        // a DSpine drafter of a group of two or four split over the group's cards (TF-P02-104 S4)
        Row::native(role::DRAFTER_SPLIT).with_parameter(0, 1),
        // how the pool is accounted: 1 is the one byte budget for everything a sequence holds, the
        // working set the fixed part alone (ABI 50, the memory plan's S2)
        Row::native(role::POOL_ACCOUNTING).with_parameter(0, 1),
        // the host bytes the one byte budget's pool reaches into past the card (ABI 50, the memory
        // plan's section 3.6b): the oldest blocks of the least recently used contexts, read over the
        // link
        Row::native(role::KV_HOST_STORE).with_parameter(0, u64::MAX),
        // the host bytes the host reserves and registers as the model's move pool after the load
        // (ADR-0050 role 20 `move-pool`): kept out of KFD's bound beside the host store reserved at
        // load
        Row::native(role::MOVE_POOL).with_parameter(0, u64::MAX),
        // the disk bytes the pool's host store sinks its least recently used slots into (ABI 66
        // role 21 `kv-disk-store`, ADR-0069's amendment of 2026-11-23): any non-zero count, its
        // second parameter the seal. Listed since the card tests hold seats sunk, risen and
        // staged to the resident rows and a served request past the card and the store answered
        // the resident run's text (`evidence/TF-P02-104/adr0069-staged-request-amd-served-20261123.md`)
        Row::native(role::KV_DISK_STORE).with_parameter(1, u64::MAX),
        // `lone-decode-row` (role 23, ADR-0050 amendments of 2026-12-05 and 2026-12-07): a pass of one decode row
        // runs its own product on the dense engine of a model whole on its card, and only that load answers it
        // (`answer_lone_decode_row`); its one spelling, `NATIVE` with no parameter, is the crate's admission rule
        Row::native(role::LONE_DECODE_ROW),
        // `delta-rule-product` (role 25, ADR-0050 amendment of 2026-12-10): a prompt's delta rule over split bfloat16
        // halves, answered by the loads whose engine walks a recurrence (`answer_delta_split`)
        Row::native(role::DELTA_RULE_PRODUCT),
    ]
}

/// **The key/value disk tier a plan's `kv-disk-store` role names** (ABI 66 role 21), `(bytes,
/// sealed)`, `None` where it names none: its one spelling is `NATIVE` with a non-zero byte count,
/// a seal the list names (`KV_DISK_SEAL_NONE`, `KV_DISK_SEAL_AES_256_GCM`) and nothing after it.
#[must_use]
pub(crate) fn kv_disk_store_of(
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> Option<(u64, bool)> {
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
fn names_kv_disk_store(entry: &tenta_device::plugin::repr::PrecisionRoleRepr) -> bool {
    entry.role == role::KV_DISK_STORE
        && entry.encoding == Role::NATIVE
        && entry.parameters[0] > 0
        && matches!(
            entry.parameters[1],
            role::KV_DISK_SEAL_NONE | role::KV_DISK_SEAL_AES_256_GCM
        )
        && entry.parameters[2..] == [0; 2]
}

/// **The host bytes a plan's `move-pool` role names** (ADR-0050 role 20), `None` where it names
/// none: its one spelling is `NATIVE` with a non-zero first parameter and no other.
#[must_use]
pub(crate) fn move_pool_of(plan: &[tenta_device::plugin::repr::PrecisionRoleRepr]) -> Option<u64> {
    plan.iter()
        .find(|entry| {
            entry.role == role::MOVE_POOL
                && entry.encoding == Role::NATIVE
                && entry.parameters[0] > 0
                && entry.parameters[1..] == [0; 3]
        })
        .map(|entry| entry.parameters[0])
}

/// **The refusal of a `move-pool` role no reservation could keep room for** (ADR-0050 role 20): a pool
/// past KFD's bound of every object's system memory, named; `None` for a plan without the role or a pool
/// under the bound (where the bound cannot be read, KFD's own refusal is the only one). The host lends
/// the pool from this backend (ABI 76): one `GTT` allocation a chunk, charged once however many cards
/// it is mapped into.
#[must_use]
pub(crate) fn move_pool_refusal(
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> Option<String> {
    let bytes = move_pool_of(plan)?;
    let bound = crate::memory::system_bound::bound()?;
    (bytes > bound).then(|| {
        format!(
            "the plan's move pool (move-pool) of {bytes} bytes is past KFD's bound of {bound} bytes \
             of system memory every object of this process may hold"
        )
    })
}

/// **The host bytes a plan's `kv-host-store` role names** (ABI 50), zero where it names none: its one
/// spelling is `NATIVE` with a non-zero first parameter.
#[must_use]
pub(crate) fn kv_host_store_of(plan: &[tenta_device::plugin::repr::PrecisionRoleRepr]) -> u64 {
    plan.iter()
        .find(|entry| {
            entry.role == role::KV_HOST_STORE
                && entry.encoding == Role::NATIVE
                && entry.parameters[1..] == [0; 3]
        })
        .map_or(0, |entry| entry.parameters[0])
}

/// **Whether `entry` names the one byte budget** (`pool-accounting`, its one spelling `NATIVE`
/// `[1, cap, 0, 0]`: ABI 50's parameter 1, and since ABI 52 the account cap, zero for none).
pub(super) fn names_one_budget(entry: &tenta_device::plugin::repr::PrecisionRoleRepr) -> bool {
    entry.role == role::POOL_ACCOUNTING
        && entry.encoding == Role::NATIVE
        && entry.parameters[0] == 1
        && entry.parameters[2..] == [0; 2]
}

/// **The cap a plan puts on the model's own account of its card's one budget** (`pool-accounting`'s
/// `parameters[1]`, ABI 52: a model's `@budget`), `None` for none or a plan that names no one budget.
#[must_use]
pub(crate) fn account_cap_of(
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> Option<u64> {
    plan.iter()
        .find(|entry| names_one_budget(entry))
        .map(|entry| entry.parameters[1])
        .filter(|cap| *cap > 0)
}

/// **How a plan accounts the pool** (ABI 50 plan role `pool-accounting`): the one byte budget where
/// the plan names the role native with parameter 1 (and any account cap, ABI 52), every pool kind's
/// seats otherwise.
#[must_use]
pub(crate) fn pool_mode_of(
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> tenta_cache::one_budget::PoolMode {
    let one_budget = plan.iter().any(names_one_budget);
    if one_budget {
        tenta_cache::one_budget::PoolMode::OneBudget
    } else {
        tenta_cache::one_budget::PoolMode::Seats
    }
}

/// **What VoxCPM2 refuses of a plan**, by name and before any effect (ADR-0050 amendment of 2026-12-18, ADR-0071): the
/// exact road (`--precision exact`, a required native prompt-activation entry), since its products take half operands
/// with `f32` sums and its exact road is the CPU oracle; a required E4M3 cache, since its attention reads half keys and
/// values; and a pool outside the one byte budget, since its seats' keys, values and stream records are records of P.
#[must_use]
pub(crate) fn voxcpm2_plan_refusal(
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
) -> Option<&'static str> {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    if plan.iter().any(|entry| {
        entry.role == role::PROMPT_ACTIVATION
            && entry.encoding == Role::NATIVE
            && entry.requirement == Role::REQUIRED
            && entry.parameters == [0; 4]
    }) {
        return Some(
            "VoxCPM2's GPU products take half operands with f32 sums (ADR-0050 amendment of 2026-12-18): its exact \
             road is the CPU oracle",
        );
    }
    if plan
        .iter()
        .any(|entry| vox_cache_entry_not_half(entry) && entry.requirement == Role::REQUIRED)
    {
        return Some(
            "VoxCPM2's keys and values are half precision: its kernels read no E4M3 cache",
        );
    }
    if pool_mode_of(plan) != tenta_cache::one_budget::PoolMode::OneBudget {
        return Some(
            "VoxCPM2's seats are records of P: its pool runs under the one byte budget (pool-accounting) alone",
        );
    }
    None
}

/// Whether `entry` names a key or value cache other than half precision.
fn vox_cache_entry_not_half(entry: &tenta_device::plugin::repr::PrecisionRoleRepr) -> bool {
    use tenta_device::plugin::repr::precision_role as role;
    matches!(entry.role, role::KV_CACHE_KEY | role::KV_CACHE_VALUE)
        && cache_name(entry.encoding) != Some("fp16")
}

/// **VoxCPM2's cache falls back to half precision**: a preferred cache of another encoding is answered native, not
/// computed (a required one is refused by [`voxcpm2_plan_refusal`]), so no E4M3 pool reaches its kernels.
pub(crate) fn voxcpm2_cache_falls_back(
    plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    answers: &mut [tenta_device::plugin::repr::PrecisionRoleRepr],
) {
    use tenta_device::plugin::repr::PrecisionRoleRepr as Role;
    for (entry, answer) in plan.iter().zip(answers) {
        if vox_cache_entry_not_half(entry) {
            *answer = Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED);
        }
    }
}

/// The cache's catalogue name a plan code names: native and `fp16` the half-precision stream, FP8
/// E4M3 the eight-bit one; `None` for any other code.
fn cache_name(code: u32) -> Option<&'static str> {
    match code {
        Role::NATIVE | FP16 => Some("fp16"),
        FP8_E4M3 => Some("fp8-e4m3"),
        _ => None,
    }
}

/// **The catalogue pair a plan's two cache roles name**, or `None` where they name no pair this
/// board runs (a role left out is half precision): what [`resolve_plan`] cuts before the shape has
/// its say, and what the effective plan reads to tell an FP8 pair the shape could not hold
/// (`NOT_IN_MODEL`) from a pair the catalogue does not run (`NOT_COMPUTED`).
fn cache_pair_asked(plan: &[Role]) -> Option<CacheStreams> {
    let name = |id: u32| {
        plan.iter()
            .find(|entry| entry.role == id)
            .map_or(Some("fp16"), |entry| cache_name(entry.encoding))
    };
    match (name(role::KV_CACHE_KEY), name(role::KV_CACHE_VALUE)) {
        (Some(keys), Some(values)) => crate::kernels::catalogue::streams_of(keys, values),
        _ => None,
    }
}

/// **A requested plan resolved** (ADR-0050 decision 3): what the plan asks of this backend
/// ([`Planned`]) and the answer to each entry, before the developer variables and the engines have
/// their say. A required entry this backend does not compute is the `Err`, naming it.
///
/// `shape`, where the caller knows it (a load's snapshot, a working-set question), holds the FP8
/// cache to the engine that would hold it: the hybrid engine, whose FP8 programs read gated heads
/// of 256 in whole rows and no vector attention (`kernels::schedule::fp8_cache_runs`). A preferred
/// FP8 cache a shape cannot hold falls back to half precision, `NOT_IN_MODEL`; a required one is
/// refused here rather than at the cut.
///
/// # Errors
///
/// The first required entry that is not computed, coupled away, or of an unknown role.
pub(crate) fn resolve_plan(
    plan: &[Role],
    shape: Option<&tenta_core_types::ModelShape>,
) -> Result<(Planned, Vec<Role>), String> {
    let named = |id: u32| plan.iter().find(|entry| entry.role == id);
    let refuse = |entry: &Role, why: &str| {
        Err(format!(
            "the plan requires {} in encoding {} with parameters {:?}, which this backend {why}",
            role::name(entry.role).unwrap_or("an unknown role"),
            entry.encoding,
            entry.parameters
        ))
    };
    // **Muse Glimmer's per-token eight-bit activations** (ADR-0050 amendment of 2026-12-19): `INT8` with no parameter on
    // an activation role, its pass's alone, computed on Muse Glimmer's shape alone; a required one on any other shape (or
    // on a shape the caller does not know) is refused by name
    let int8_asked = |entry: &Role| entry.encoding == INT8 && entry.parameters == [0; 4];
    let int8_runs = shape.is_some_and(crate::kernels::gemma4::muse::shape_reads_as_muse);
    for id in [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION] {
        if let Some(entry) = named(id)
            && int8_asked(entry)
            && !int8_runs
            && entry.requirement == Role::REQUIRED
        {
            return refuse(
                entry,
                "computes for Muse Glimmer's products alone (ADR-0050 amendment of 2026-12-19)",
            );
        }
    }
    let token_int8 = TokenInt8 {
        prompt: int8_runs && named(role::PROMPT_ACTIVATION).is_some_and(int8_asked),
        decode: int8_runs && named(role::DECODE_ACTIVATION).is_some_and(int8_asked),
    };
    // **The prompt mode**: the activation role decides it; the attention roles follow.
    let prompt = match named(role::PROMPT_ACTIVATION) {
        Some(entry) if entry.encoding == FP8_E4M3 && entry.parameters[0] == 0 => {
            PromptPrecision::Fp8
        }
        Some(entry) if entry.encoding == Role::NATIVE || int8_asked(entry) => {
            PromptPrecision::Exact
        }
        Some(entry) if entry.requirement == Role::REQUIRED => {
            return refuse(entry, "does not compute");
        }
        _ => PromptPrecision::Exact,
    };
    let prompt_code = if prompt == PromptPrecision::Fp8 {
        FP8_E4M3
    } else {
        Role::NATIVE
    };
    // **The decode passes' activations** (TF-P02-104): E4M3 under a token's scale, or the native
    // MXFP4 blocks.
    let decode_activation = match named(role::DECODE_ACTIVATION) {
        Some(entry) if entry.encoding == FP8_E4M3 && entry.parameters == [0; 4] => {
            DecodeActivation::Fp8
        }
        Some(entry) if entry.encoding == Role::NATIVE || int8_asked(entry) => {
            DecodeActivation::Exact
        }
        Some(entry) if entry.requirement == Role::REQUIRED => {
            return refuse(entry, "does not compute");
        }
        _ => DecodeActivation::Exact,
    };
    // **The decode mode**: the head decides level one, the exchange level two.
    let head = match named(role::VOCABULARY_HEAD) {
        Some(entry)
            if entry.encoding == MXFP4 && matches!(entry.parameters[0], 0 | RERANK_CANDIDATES) =>
        {
            true
        }
        Some(entry) if entry.encoding == Role::NATIVE => false,
        Some(entry) if entry.requirement == Role::REQUIRED => {
            return refuse(entry, "does not compute");
        }
        _ => false,
    };
    // **The row's participants** (`parameters[1]`, ADR-0049 S24-9 review L3): zero for any group,
    // or a group size, two to the widest group; anything else is refused by name if required and
    // computes the exact exchange if preferred
    let participants_admitted = |entry: &Role| {
        entry.parameters[1] == 0
            || (2..=crate::kernels::group::MAX_GROUP_CARDS as u64).contains(&entry.parameters[1])
    };
    if let Some(entry) = named(role::TENSOR_PARALLEL_EXCHANGE)
        && !participants_admitted(entry)
        && entry.requirement == Role::REQUIRED
    {
        return Err(format!(
            "the plan requires tensor-parallel-exchange for {} participants; a row names zero \
             (any group) or a group of two to {}",
            entry.parameters[1],
            crate::kernels::group::MAX_GROUP_CARDS
        ));
    }
    let exchange_fp8 = match named(role::TENSOR_PARALLEL_EXCHANGE) {
        Some(entry) if !participants_admitted(entry) => false,
        Some(entry)
            if entry.encoding == FP8_E4M3
                && entry.parameters[0] <= role::EXCHANGE_VERIFY_PARTIALS
                && matches!(entry.parameters[2], 0 | role::E4M3_BLOCK16_FEATURES) =>
        {
            if !head && entry.requirement == Role::REQUIRED {
                return refuse(entry, "computes only beside an MXFP4 vocabulary head");
            }
            head
        }
        Some(entry) if matches!(entry.encoding, Role::NATIVE | F32 | BF16) => false,
        Some(entry) if entry.requirement == Role::REQUIRED => {
            return refuse(entry, "does not compute");
        }
        _ => false,
    };
    // **What a pair's partials cross as outside the E4M3 exchange's passes** (ADR-0050 amendment
    // of 2026-11-08): BF16 unless the plan names `f32`; the E4M3 exchange's mode keeps the `f32`
    // rows of the passes it does not compress, as it always has
    let exchange = match named(role::TENSOR_PARALLEL_EXCHANGE) {
        _ if exchange_fp8 => GroupExchange::F32,
        Some(entry) if entry.encoding == F32 => GroupExchange::F32,
        _ => GroupExchange::Bf16,
    };
    let decode = match (head, exchange_fp8) {
        (false, _) => DecodePrecision::Exact,
        (true, false) => DecodePrecision::Fp8,
        (true, true) => DecodePrecision::Fp8Exchange,
    };
    // **The cache pair**: what the catalogue runs, or half precision.
    let key = named(role::KV_CACHE_KEY);
    let value = named(role::KV_CACHE_VALUE);
    let cache = match cache_pair_asked(plan) {
        Some(streams) => streams,
        None => {
            for entry in [key, value].into_iter().flatten() {
                if entry.requirement == Role::REQUIRED && entry.encoding != Role::NATIVE {
                    return refuse(entry, "does not compute as a key and value pair");
                }
            }
            CacheStreams::HALF
        }
    };
    // **The FP8 cache only where an engine holds it for this shape** (review M3).
    let cache_not_in_model = cache == CacheStreams::FP8
        && shape.is_some_and(|shape| {
            !crate::kernels::schedule::fp8_cache_runs(shape)
                && !super::placement::dense_fp8_cache_runs(shape)
                && !crate::kernels::gemma4::gemma4_fp8_cache_runs(shape)
        });
    if cache_not_in_model {
        for entry in [key, value].into_iter().flatten() {
            if entry.requirement == Role::REQUIRED && entry.encoding == FP8_E4M3 {
                return refuse(
                    entry,
                    "does not compute for this model's shape (the hybrid engine's FP8 cache reads \
                     gated heads of 256 in whole rows and no vector attention; the dense engine's \
                     reads whole key heads of 128)",
                );
            }
        }
    }
    let cache = if cache_not_in_model {
        CacheStreams::HALF
    } else {
        cache
    };
    // **The attention a prompt pass computes**: the prompt mode's, except over a shape of two layer kinds (Gemma 4,
    // ABI 75 `kv_layout`) on a half-precision cache, whose engine runs its attention exact and narrows the weights'
    // products alone under the FP8 prompt (ADR-0016 amendment of 2026-12-07); over the FP8 cache (the 31B's) its full
    // layers' walk runs on the eight-bit products (ADR-0016 amendment of 2026-12-10)
    let attention_code =
        if shape.is_some_and(|shape| shape.kv_layout.is_some()) && cache != CacheStreams::FP8 {
            Role::NATIVE
        } else {
            prompt_code
        };
    // the group size the exchange row names (ADR-0049 S24-9): zero for any, the pair's profile
    let exchange_participants = named(role::TENSOR_PARALLEL_EXCHANGE)
        .filter(|_| exchange_fp8)
        .map_or(0, |entry| entry.parameters[1]);
    let pass = match named(role::PROMPT_PASS) {
        Some(entry) if entry.parameters[0] == 0 => None,
        Some(entry)
            if usize::try_from(entry.parameters[0]).is_ok_and(|rows| {
                crate::kernels::working::is_pass(rows)
                    && rows <= crate::kernels::working::longest_pass()
            }) =>
        {
            usize::try_from(entry.parameters[0]).ok()
        }
        Some(entry) if entry.requirement == Role::REQUIRED => {
            return refuse(
                entry,
                "does not cut (a power of two from 256 to its longest pass, ABI 19's \
                 prefill_chunk_positions)",
            );
        }
        _ => None,
    };
    let planned = Planned {
        prompt,
        decode,
        decode_activation,
        cache,
        pass,
        demands: Demands {
            prompt: named(role::PROMPT_ACTIVATION).is_some_and(|entry| {
                entry.requirement == Role::REQUIRED && prompt == PromptPrecision::Fp8
            }),
            decode: named(role::VOCABULARY_HEAD)
                .is_some_and(|entry| entry.requirement == Role::REQUIRED && head),
            cache: cache.fp8_keys
                && [key, value]
                    .into_iter()
                    .flatten()
                    .any(|entry| entry.requirement == Role::REQUIRED && entry.encoding == FP8_E4M3),
        },
        exchange_participants,
        exchange,
        // naming the role is asking it: its one spelling is `tenta-device`'s admission rule
        lone_decode_row: named(role::LONE_DECODE_ROW).is_some(),
        delta_split: named(role::DELTA_RULE_PRODUCT).is_some(),
        token_int8,
    };
    // **The answer to each entry**: what this backend will compute, before the engines decide the
    // parts they decide (the weights streaming, a drafter attaching).
    let rows = capability_rows();
    let mut answers = Vec::with_capacity(plan.len());
    for entry in plan {
        let Some(row) = rows.iter().find(|row| row.role == entry.role) else {
            if entry.requirement == Role::REQUIRED {
                return refuse(entry, "does not know");
            }
            answers.push(Role::answer(
                entry,
                Role::NATIVE,
                [0; 4],
                Role::REASON_UNKNOWN_ROLE,
            ));
            continue;
        };
        let mut answer = planned_answer(entry, row, &planned, prompt_code, attention_code);
        if cache_not_in_model
            && matches!(entry.role, role::KV_CACHE_KEY | role::KV_CACHE_VALUE)
            && entry.encoding == FP8_E4M3
        {
            answer.reason = Role::REASON_NOT_IN_MODEL;
        }
        if entry.requirement == Role::REQUIRED
            && !answer.honoured()
            && answer.reason != Role::REASON_AWAITING_DRAFTER
        {
            return refuse(entry, "does not compute beside the rest of the plan");
        }
        answers.push(answer);
    }
    Ok((planned, answers))
}

/// **A Gemma 4 tensor group's attention answers** (ADR-0016 amendment of 2026-12-10): [`resolve_plan`] reads the shape
/// alone and answers a two-kind shape's attention over the FP8 cache as the eight-bit walk, which only one card runs; a
/// group of `ranks` past one keeps the exact shared walk on every rank, so its `attention-qk` and `attention-pv`
/// answers are made native here (coupled where FP8 was asked), and a required FP8 attention row is refused, with no
/// effect.
pub(crate) fn group_attention_answers(
    plan: &[Role],
    shape: &tenta_core_types::ModelShape,
    ranks: usize,
    answers: &mut [Role],
) -> Result<(), String> {
    if ranks <= 1 || shape.kv_layout.is_none() {
        return Ok(());
    }
    if let Some(entry) = plan.iter().find(|entry| {
        matches!(entry.role, role::ATTENTION_QK | role::ATTENTION_PV)
            && entry.requirement == Role::REQUIRED
            && entry.encoding == FP8_E4M3
    }) {
        return Err(format!(
            "the plan requires {} in encoding {} on a tensor group of {ranks} cards, whose ranks run this \
             model's attention exact",
            role::name(entry.role).unwrap_or("an attention role"),
            entry.encoding
        ));
    }
    for answer in answers
        .iter_mut()
        .filter(|answer| matches!(answer.role, role::ATTENTION_QK | role::ATTENTION_PV))
    {
        if answer.encoding == FP8_E4M3 {
            answer.encoding = Role::NATIVE;
            answer.parameters = [0; 4];
            answer.reason = Role::REASON_COUPLED;
        }
    }
    Ok(())
}

/// **Why a plan cannot be set on a load of a tensor group of `ranks`** (ADR-0049 S24-9 review L3):
/// its `tensor-parallel-exchange` row is required and names a group size (`parameters[1]`) that is
/// not the load's, or names any number (zero) on a group past a pair — the E4M3 exchange runs only on the group size its row names (a pair's on a row
/// naming two or any number), so a required row for another size could only end as `NOT_COMPUTED`.
/// A preferred one falls back to the exact exchange and answers why. `None` when nothing is
/// refused.
#[must_use]
pub(crate) fn exchange_group_refusal(plan: &[Role], ranks: usize) -> Option<String> {
    let entry = plan
        .iter()
        .find(|entry| entry.role == role::TENSOR_PARALLEL_EXCHANGE)?;
    let named = entry.parameters[1];
    // a row for any number of cards is the pair's profile alone, so past a pair it is another
    // group's too
    let other = if named == 0 {
        ranks > 2
    } else {
        named != ranks as u64
    };
    (entry.requirement == Role::REQUIRED && entry.encoding == FP8_E4M3 && other).then(|| {
        format!(
            "the plan requires tensor-parallel-exchange for a group of {named} and this load \
                 runs as {ranks} card(s): each group size is its own E4M3 profile"
        )
    })
}

/// The answer to one known role at plan time.
fn planned_answer(
    entry: &Role,
    row: &Row,
    planned: &Planned,
    prompt_code: u32,
    attention_code: u32,
) -> Role {
    let honoured = |encoding: u32, parameters: [u64; 4]| {
        let same = encoding == entry.encoding && parameters == entry.parameters;
        Role::answer(
            entry,
            encoding,
            parameters,
            if same {
                Role::REASON_HONOURED
            } else {
                Role::REASON_NOT_COMPUTED
            },
        )
    };
    let coupled = |encoding: u32| {
        let reason = if encoding == entry.encoding {
            Role::REASON_HONOURED
        } else {
            Role::REASON_COUPLED
        };
        Role::answer(entry, encoding, [0; 4], reason)
    };
    match entry.role {
        role::PROMPT_ACTIVATION if planned.token_int8.prompt => honoured(INT8, [0; 4]),
        role::DECODE_ACTIVATION if planned.token_int8.decode => honoured(INT8, [0; 4]),
        // (an `INT8` word on a shape that is not Muse Glimmer's: not in this model)
        role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION
            if entry.encoding == INT8 && entry.parameters == [0; 4] =>
        {
            Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_IN_MODEL)
        }
        role::PROMPT_ACTIVATION => honoured(prompt_code, [0; 4]),
        role::DECODE_ACTIVATION => honoured(
            if planned.decode_activation == DecodeActivation::Fp8 {
                FP8_E4M3
            } else {
                Role::NATIVE
            },
            [0; 4],
        ),
        role::ATTENTION_QK | role::ATTENTION_PV => coupled(attention_code),
        role::VOCABULARY_HEAD => {
            if planned.decode == DecodePrecision::Exact {
                honoured(Role::NATIVE, [0; 4])
            } else {
                // **Built when a drafter attaches**: until then the head is the BF16 one.
                Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_AWAITING_DRAFTER)
            }
        }
        role::TENSOR_PARALLEL_EXCHANGE => {
            if planned.decode == DecodePrecision::Fp8Exchange {
                Role::answer(
                    entry,
                    FP8_E4M3,
                    entry.parameters,
                    Role::REASON_AWAITING_DRAFTER,
                )
            } else if entry.encoding == FP8_E4M3 {
                Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_COUPLED)
            } else {
                Role::answer(
                    entry,
                    entry.encoding,
                    entry.parameters,
                    Role::REASON_HONOURED,
                )
            }
        }
        role::KV_CACHE_KEY | role::KV_CACHE_VALUE => {
            let code = if planned.cache == CacheStreams::FP8 {
                FP8_E4M3
            } else if entry.encoding == FP16 {
                FP16
            } else {
                Role::NATIVE
            };
            honoured(code, [0; 4])
        }
        role::PROMPT_PASS => {
            let rows = planned
                .pass
                .unwrap_or_else(|| crate::kernels::precision::default_chunk(planned.prompt));
            let asked = entry.parameters[0];
            let reason = if asked == 0 || asked == rows as u64 {
                Role::REASON_HONOURED
            } else {
                Role::REASON_NOT_COMPUTED
            };
            Role::answer(entry, Role::NATIVE, [rows as u64, 0, 0, 0], reason)
        }
        // decided where the drafter attaches; a split asked of a model with no drafter yet waits for it
        role::DRAFTER_SPLIT
            if entry.encoding == Role::NATIVE && entry.parameters[1..] == [0; 3] =>
        {
            match entry.parameters[0] {
                0 => Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_HONOURED),
                1 => Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_AWAITING_DRAFTER),
                _ => Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED),
            }
        }
        // the one byte budget: the working set is the fixed part, every record from the pool
        // and the cap on the model's own account of its card's budget, echoed (ABI 52)
        role::POOL_ACCOUNTING if names_one_budget(entry) => Role::answer(
            entry,
            Role::NATIVE,
            [1, entry.parameters[1], 0, 0],
            Role::REASON_HONOURED,
        ),
        // the pool's host tier holds what the plan grants (the memory plan's section 3.6b)
        role::KV_HOST_STORE
            if entry.encoding == Role::NATIVE
                && entry.parameters[0] > 0
                && entry.parameters[1..] == [0; 3] =>
        {
            Role::answer(
                entry,
                Role::NATIVE,
                [entry.parameters[0], 0, 0, 0],
                Role::REASON_HONOURED,
            )
        }
        // a store of no byte, another encoding or a second parameter is no spelling of the role
        role::KV_HOST_STORE => Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED),
        // the move pool's bytes are kept out of the store's reservation (ADR-0050 role 20), echoed
        role::MOVE_POOL
            if entry.encoding == Role::NATIVE
                && entry.parameters[0] > 0
                && entry.parameters[1..] == [0; 3] =>
        {
            Role::answer(
                entry,
                Role::NATIVE,
                [entry.parameters[0], 0, 0, 0],
                Role::REASON_HONOURED,
            )
        }
        // a pool of no byte, another encoding or a second parameter is no spelling of the role
        role::MOVE_POOL => Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED),
        // the disk tier below the host store holds what the plan grants, under the seal it names
        // (ABI 66 role 21); the model echoes it only where its pool opened the tier
        role::KV_DISK_STORE if names_kv_disk_store(entry) => Role::answer(
            entry,
            Role::NATIVE,
            [entry.parameters[0], entry.parameters[1], 0, 0],
            Role::REASON_HONOURED,
        ),
        // a tier of no byte, another encoding, an unnamed seal or a third parameter is no spelling
        role::KV_DISK_STORE => Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED),
        // the lanes are the engine's verify shadows, cut with its pool: a plan sizes none (a REQUIRED entry is refused)
        role::VERIFY_LANES => Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED),
        _ => {
            if row.computes(entry.encoding) && entry.parameters == [0; 4] {
                Role::answer(entry, entry.encoding, [0; 4], Role::REASON_HONOURED)
            } else {
                Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED)
            }
        }
    }
}

/// **What a sealed model's engines report**, gathered for its effective plan.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ModelReport {
    pub precision: ModelPrecision,
    /// The prompt part over the model's engines: `None` when no engine has MXFP4 products.
    pub prompt: Option<crate::kernels::precision::PartReport>,
    /// The decode head over the model's engines: `None` when no engine runs a head.
    pub decode: Option<crate::kernels::precision::PartReport>,
    /// Whether any engine reports the decode part as level two.
    pub exchange: bool,
    /// The engines that exchange as E4M3, the group's size (ADR-0049 S24-9): what the effective
    /// row's `parameters[1]` answers.
    pub participants: u64,
    /// The model's engines: its stages, or its group's cards.
    pub engines: usize,
    /// Whether the engines are one tensor group (a span's stages are not): set by the model.
    pub tensor_group: bool,
    /// Whether the group's partials cross as BF16 (TF-P02-104): set by the model.
    pub bf16_exchange: bool,
    /// Whether the model's drafter is split over its group's cards (TF-P02-104 S4): set by the model.
    pub drafter_split: bool,
    /// Whether the pool is accounted as the one byte budget (ABI 50 `pool-accounting`): set by the
    /// model.
    pub one_budget: bool,
    /// The host bytes the one byte budget's pool reaches into past the card (ABI 50
    /// `kv-host-store`): set by the model, zero for none.
    pub kv_host_store: u64,
    /// The host move pool's bytes the plan named (ADR-0050 role 20 `move-pool`), kept beside the
    /// store: set by the model, zero for none.
    pub move_pool: u64,
    /// The disk tier below the host store the model's pool opened (ABI 66 role 21
    /// `kv-disk-store`), `(bytes asked, sealed)`: set by the model, `None` for none.
    pub kv_disk_store: Option<(u64, bool)>,
    /// The cap on the model's own account of its card's one budget (ABI 52 `pool-accounting`'s
    /// `parameters[1]`): set by the model, zero for none.
    pub account_cap: u64,
    /// The cache the model's engines hold.
    pub cache: CacheStreams,
    /// The rows a prompt pass is cut for.
    pub pass: usize,
    /// **Whether the prompt's attention is exact whatever the prompt part** (Gemma 4's engine where its FP8 prompt
    /// narrows the weights' products alone: a half-precision cache, or a tensor group's rank): set by the model.
    pub attention_exact: bool,
    /// **The verify lanes the model's engine holds** (`verify-lanes`, ADR-0050 amendment of 2026-10-28): the verify
    /// shadows of the mixed engine serving a routed stream whole on one card, which the host gates a side-reading model's
    /// verify on (`side_reading_model_verifies`); absence leaves verification to the device declaration.
    /// An explicit zero declines verification for the sealed model.
    pub verify_lanes: Option<u64>,
    /// **Which passes' products read Muse Glimmer's per-token eight-bit activations** (ADR-0050 amendment of 2026-12-19):
    /// what its engine admitted over its planes, set by the model; neither for any other model.
    pub token_int8: TokenInt8,
    /// Whether NemoChonk Nano's prompt runs on INT8 activations with a scale a block of 32 (ADR-0050 amendment of
    /// 2026-12-23 on Nano's prompt units); none for any other model.
    pub coded_prompt: Option<bool>,
    /// Whether NemoChonk Nano's prompt runs on activations of one BF16 term (ADR-0050 amendment of 2027-01-01 on the
    /// release's BF16 prompt): what its engine was loaded with, never what the plan asked; false for any other model.
    pub single_prompt: bool,
    /// Whether its steps run on INT16 activations of the same blocks (ADR-0050 amendment of 2026-12-23 on Nano's 16-bit
    /// decode); none for any other model.
    pub coded_decode: Option<bool>,
}

impl ModelReport {
    /// The report over `outcomes`, one pair an engine.
    pub(crate) fn of(
        precision: ModelPrecision,
        outcomes: &[(Option<Outcome>, Option<Outcome>)],
        cache: CacheStreams,
        pass: usize,
    ) -> Self {
        let prompts: Vec<Outcome> = outcomes.iter().filter_map(|(prompt, _)| *prompt).collect();
        let decodes: Vec<Outcome> = outcomes.iter().filter_map(|(_, decode)| *decode).collect();
        Self {
            precision,
            prompt: (!prompts.is_empty())
                .then(|| crate::kernels::precision::part_of(prompts.iter().copied())),
            decode: (!decodes.is_empty())
                .then(|| crate::kernels::precision::part_of(decodes.iter().copied())),
            exchange: decodes.contains(&Outcome::Fp8Exchange),
            participants: if decodes.contains(&Outcome::Fp8Exchange) {
                outcomes.len() as u64
            } else {
                0
            },
            engines: outcomes.len(),
            tensor_group: false,
            bf16_exchange: false,
            drafter_split: false,
            one_budget: false,
            kv_host_store: 0,
            move_pool: 0,
            kv_disk_store: None,
            account_cap: 0,
            cache,
            pass,
            attention_exact: false,
            verify_lanes: None,
            token_int8: TokenInt8::NONE,
            coded_prompt: None,
            single_prompt: false,
            coded_decode: None,
        }
    }
}

/// The reason a part that fell back names, as a plan reason.
fn fallback_reason(reason: Option<&'static str>) -> u32 {
    match reason {
        Some("weights-stream") => Role::REASON_WEIGHTS_STREAM,
        Some("no-drafter") => Role::REASON_AWAITING_DRAFTER,
        Some("no-room-for-the-mxfp4-head") => Role::REASON_NO_ROOM,
        _ => Role::REASON_NOT_COMPUTED,
    }
}

/// **Whether a load runs a lone decode row's own product** (role 23, ADR-0050 amendment of 2026-12-07): the dense engine
/// (schedule class 0) of a model whole on its card, never a span by layers, a tensor group, an emulated group or a
/// member across processes.
pub(crate) const fn lone_decode_row_runs(
    schedule_class: u32,
    spanned: bool,
    emulated: bool,
    member: bool,
) -> bool {
    schedule_class == 0 && !spanned && !emulated && !member
}

/// **The answer to role 23 of a load that does not run it** ([`lone_decode_row_runs`]): a REQUIRED entry is refused by
/// name; a PREFERRED one is dropped from the model's precision, so the load neither runs nor echoes it. A load that runs
/// it keeps what the plan named.
///
/// # Errors
///
/// The plan requires the role of a load that does not run it.
pub(crate) fn answer_lone_decode_row(
    plan: &[Role],
    runs: bool,
    precision: &mut ModelPrecision,
) -> Result<(), String> {
    if runs {
        return Ok(());
    }
    if plan
        .iter()
        .any(|entry| entry.role == role::LONE_DECODE_ROW && entry.requirement == Role::REQUIRED)
    {
        return Err("the plan requires lone-decode-row, which only the dense engine of a model whole on its \
                    card runs (ADR-0050 amendment of 2026-12-07)"
            .to_owned());
    }
    precision.lone_decode_row = false;
    Ok(())
}

/// **Whether a load runs a prompt's delta rule over split bfloat16 halves** (role 25, ADR-0050 amendment of 2026-12-10):
/// the mixed engine (schedule classes 1 and 5) of a model whose shape declares a recurrence, on any placement, since the
/// program takes the exact form's arguments and grid.
pub(crate) const fn delta_split_runs(schedule_class: u32, recurrent: bool) -> bool {
    matches!(schedule_class, 1 | 5) && recurrent
}

/// **The answer to role 25 of a load that does not run it** ([`delta_split_runs`]): a REQUIRED entry is refused by name;
/// a PREFERRED one is dropped from the model's precision, unechoed. A load that runs it keeps what the plan named.
///
/// # Errors
///
/// The plan requires the role of a load that does not run it.
pub(crate) fn answer_delta_split(
    plan: &[Role],
    runs: bool,
    precision: &mut ModelPrecision,
) -> Result<(), String> {
    if runs {
        return Ok(());
    }
    if plan
        .iter()
        .any(|entry| entry.role == role::DELTA_RULE_PRODUCT && entry.requirement == Role::REQUIRED)
    {
        return Err("the plan requires delta-rule-product, which only a model whose layers walk a recurrence runs \
                    (ADR-0050 amendment of 2026-12-10)"
            .to_owned());
    }
    precision.delta_split = false;
    Ok(())
}

/// **A sealed model's effective plan** (ADR-0050, `get_precision_plan`): one entry per capability
/// row, in order, each with the requirement `plan` asked (zero for a role it did not name), the
/// encoding and parameters the model's engines compute, and the reason where they differ from the
/// request.
#[must_use]
pub(crate) fn effective_plan(report: &ModelReport, plan: &[Role]) -> Vec<Role> {
    let precision = &report.precision;
    capability_rows()
        .iter()
        // the pool's accounting is answered only where it is the one byte budget: its one spelling
        // is a parameter of 1 (ABI 50)
        .filter(|row| row.role != role::POOL_ACCOUNTING || report.one_budget)
        // the host store is answered only where the pool holds one: its one spelling is a non-zero
        // byte count (ABI 50)
        .filter(|row| row.role != role::KV_HOST_STORE || report.kv_host_store > 0)
        // the move pool is answered only where the plan named one (ADR-0050 role 20)
        .filter(|row| row.role != role::MOVE_POOL || report.move_pool > 0)
        // the disk tier is answered only where the pool opened one: never a zero (ABI 66)
        .filter(|row| row.role != role::KV_DISK_STORE || report.kv_disk_store.is_some())
        // a lone decode row's order is answered only where the plan named it (role 23)
        .filter(|row| row.role != role::LONE_DECODE_ROW || precision.lone_decode_row)
        // the split delta rule is answered only where the plan named it and the load runs it (role 25)
        .filter(|row| row.role != role::DELTA_RULE_PRODUCT || precision.delta_split)
        // the verify lanes where the engine sizes or explicitly declines them (role 12)
        .filter(|row| row.role != role::VERIFY_LANES || report.verify_lanes.is_some())
        .map(|row| {
            let asked = plan.iter().find(|entry| entry.role == row.role).copied();
            let base = asked.unwrap_or(Role {
                struct_size: std::mem::size_of::<Role>(),
                role: row.role,
                requirement: Role::UNNAMED,
                encoding: Role::NATIVE,
                reason: 0,
                parameters: [0; 4],
            });
            let asked_lossy = asked.is_some_and(|entry| entry.encoding != Role::NATIVE);
            // A parameter the plan left zero is the backend's to choose, so only a named one can
            // differ.
            let differs = |encoding: u32, parameters: [u64; 4]| {
                asked.is_some_and(|entry| {
                    entry.encoding != encoding
                        || entry
                            .parameters
                            .iter()
                            .zip(parameters)
                            .any(|(wanted, got)| *wanted != 0 && *wanted != got)
                })
            };
            let settle = |encoding: u32, parameters: [u64; 4], reason: u32| {
                let reason = if !differs(encoding, parameters) {
                    Role::REASON_HONOURED
                } else {
                    reason
                };
                Role::answer(&base, encoding, parameters, reason)
            };
            // (an `INT8` word asked of an activation role)
            let int8_asked =
                asked.is_some_and(|entry| entry.encoding == INT8 && entry.parameters == [0; 4]);
            match row.role {
                // **Muse Glimmer's eight-bit activations** (ADR-0050 amendment of 2026-12-19): each pass's as its engine
                // runs it; asked of a model that runs it not (another model, or a plane off the trained grid), not in
                // the model
                role::PROMPT_ACTIVATION if report.coded_prompt.is_some() => {
                    // a file with a matrix no unit product reads runs the exact chain, whatever was preferred
                    let (runs, parameters) = if report.single_prompt {
                        (BF16, SINGLE_TERM)
                    } else if report.coded_prompt == Some(true) {
                        (Q8_BLOCKS, [0; 4])
                    } else {
                        (Role::NATIVE, [0; 4])
                    };
                    settle(runs, parameters, Role::REASON_NOT_COMPUTED)
                }
                role::DECODE_ACTIVATION if report.coded_decode.is_some() => {
                    let runs = if report.coded_decode == Some(true) {
                        INT16
                    } else {
                        Role::NATIVE
                    };
                    settle(runs, [0; 4], Role::REASON_NOT_COMPUTED)
                }
                role::PROMPT_ACTIVATION if report.token_int8.prompt => {
                    settle(INT8, [0; 4], Role::REASON_NOT_COMPUTED)
                }
                role::DECODE_ACTIVATION if report.token_int8.decode => {
                    settle(INT8, [0; 4], Role::REASON_NOT_COMPUTED)
                }
                role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION if int8_asked => {
                    settle(Role::NATIVE, [0; 4], Role::REASON_NOT_IN_MODEL)
                }
                role::ATTENTION_QK | role::ATTENTION_PV if report.attention_exact => {
                    settle(Role::NATIVE, [0; 4], Role::REASON_COUPLED)
                }
                role::PROMPT_ACTIVATION | role::ATTENTION_QK | role::ATTENTION_PV => {
                    let coupled = row.role != role::PROMPT_ACTIVATION;
                    match report.prompt {
                        Some(part) if part.word == "fp8" => settle(
                            FP8_E4M3,
                            [0; 4],
                            if coupled {
                                Role::REASON_COUPLED
                            } else {
                                Role::REASON_NOT_COMPUTED
                            },
                        ),
                        Some(part) => settle(
                            Role::NATIVE,
                            [0; 4],
                            if part.fell_back.is_some() {
                                fallback_reason(part.fell_back)
                            } else if coupled {
                                Role::REASON_COUPLED
                            } else {
                                Role::REASON_NOT_COMPUTED
                            },
                        ),
                        None => settle(
                            Role::NATIVE,
                            [0; 4],
                            if asked_lossy {
                                Role::REASON_NOT_IN_MODEL
                            } else {
                                Role::REASON_NOT_COMPUTED
                            },
                        ),
                    }
                }
                // **The decode passes' activations** (TF-P02-104): E4M3 wherever the model has MXFP4
                // products (the prompt part's report says whether any engine has one)
                role::DECODE_ACTIVATION => match report.prompt {
                    Some(_) if precision.decode_fp8() => {
                        settle(FP8_E4M3, [0; 4], Role::REASON_NOT_COMPUTED)
                    }
                    Some(_) => settle(Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED),
                    None => settle(
                        Role::NATIVE,
                        [0; 4],
                        if asked_lossy {
                            Role::REASON_NOT_IN_MODEL
                        } else {
                            Role::REASON_NOT_COMPUTED
                        },
                    ),
                },
                role::VOCABULARY_HEAD => match report.decode {
                    Some(part) if matches!(part.word, "fp8" | "fp8-exchange") => settle(
                        MXFP4,
                        [RERANK_CANDIDATES, 0, 0, 0],
                        Role::REASON_NOT_COMPUTED,
                    ),
                    Some(part) => settle(Role::NATIVE, [0; 4], fallback_reason(part.fell_back)),
                    None => settle(Role::NATIVE, [0; 4], Role::REASON_NOT_IN_MODEL),
                },
                role::TENSOR_PARALLEL_EXCHANGE => {
                    if report.exchange {
                        settle(
                            FP8_E4M3,
                            [
                                role::EXCHANGE_VERIFY_PARTIALS,
                                report.participants,
                                role::E4M3_BLOCK16_FEATURES,
                                0,
                            ],
                            Role::REASON_NOT_COMPUTED,
                        )
                    } else if report.bf16_exchange {
                        settle(BF16, [0; 4], Role::REASON_NOT_COMPUTED)
                    } else {
                        let reason = if precision.decode == DecodePrecision::Fp8Exchange {
                            // one card exchanges nothing; a group past a pair whose row does not
                            // name its size has no lossy profile of its own (ADR-0049 S24-9)
                            // (S24-9 review L4) a model of one engine, or a span of stages none
                            // of which exchanges partials, answers as one card always did
                            if !report.tensor_group || report.engines <= 1 {
                                Role::REASON_SINGLE_DEVICE
                            } else {
                                Role::REASON_NOT_COMPUTED
                            }
                        } else {
                            Role::REASON_COUPLED
                        };
                        let native = if asked.is_some_and(|entry| entry.encoding == F32) {
                            F32
                        } else {
                            Role::NATIVE
                        };
                        settle(native, [0; 4], reason)
                    }
                }
                // **The code the cut cache holds, asked or not** (2026-11-19, the Apple GPU's
                // 5af0436fe worded for this backend): the host prices a pool block from these two
                // roles at the seal, and `NATIVE` for a cache asked FP8 that runs half precision was
                // read as the FP8 pair. FP8 E4M3 where the cut holds the FP8 cache, FP16 where it holds
                // half precision; `NATIVE` only for the int4 pairs, which no plan names (a plan's cache
                // roles name FP16 or FP8 E4M3 alone, `cache_name`) and no engine cuts from a plan. The
                // reason is the one `set_precision_plan` gave: honoured where the plan asked this code
                // or did not name the role (or asked `NATIVE`, the half-precision cache, of a half
                // cache); `NOT_IN_MODEL` where it asked FP8 of a pair the shape could not hold; else
                // `NOT_COMPUTED`.
                role::KV_CACHE_KEY | role::KV_CACHE_VALUE => {
                    let code = if report.cache == CacheStreams::FP8 {
                        FP8_E4M3
                    } else if report.cache == CacheStreams::HALF {
                        FP16
                    } else {
                        Role::NATIVE
                    };
                    let native_half =
                        code == FP16 && asked.is_some_and(|entry| entry.encoding == Role::NATIVE);
                    let reason = if native_half {
                        Role::REASON_HONOURED
                    } else if asked.is_some_and(|entry| entry.encoding == FP8_E4M3)
                        && cache_pair_asked(plan) == Some(CacheStreams::FP8)
                    {
                        Role::REASON_NOT_IN_MODEL
                    } else {
                        Role::REASON_NOT_COMPUTED
                    };
                    settle(code, [0; 4], reason)
                }
                role::PROMPT_PASS => {
                    let rows = [report.pass as u64, 0, 0, 0];
                    let asked_rows = asked.map_or(0, |entry| entry.parameters[0]);
                    let reason = if asked_rows == 0 || asked_rows == report.pass as u64 {
                        Role::REASON_HONOURED
                    } else {
                        Role::REASON_NOT_COMPUTED
                    };
                    Role::answer(&base, Role::NATIVE, rows, reason)
                }
                role::VERIFY_LANES => settle(
                    Role::NATIVE,
                    [report.verify_lanes.unwrap_or(0), 0, 0, 0],
                    Role::REASON_NOT_COMPUTED,
                ),
                role::DRAFTER_SPLIT => settle(
                    Role::NATIVE,
                    [u64::from(report.drafter_split), 0, 0, 0],
                    Role::REASON_NOT_COMPUTED,
                ),
                role::POOL_ACCOUNTING => settle(
                    Role::NATIVE,
                    [u64::from(report.one_budget), report.account_cap, 0, 0],
                    Role::REASON_NOT_COMPUTED,
                ),
                role::KV_HOST_STORE => settle(
                    Role::NATIVE,
                    [report.kv_host_store, 0, 0, 0],
                    Role::REASON_NOT_COMPUTED,
                ),
                role::MOVE_POOL => settle(
                    Role::NATIVE,
                    [report.move_pool, 0, 0, 0],
                    Role::REASON_NOT_COMPUTED,
                ),
                role::KV_DISK_STORE => {
                    let (bytes, sealed) = report.kv_disk_store.unwrap_or((0, false));
                    settle(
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
                        Role::REASON_NOT_COMPUTED,
                    )
                }
                role::RECURRENT_STATE => {
                    let code = if asked.is_some_and(|entry| entry.encoding == F32) {
                        F32
                    } else {
                        Role::NATIVE
                    };
                    settle(code, [0; 4], Role::REASON_NOT_COMPUTED)
                }
                _ => settle(Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(id: u32, requirement: u32, encoding: u32) -> Role {
        Role::request(id, requirement, encoding, [0; 4])
    }

    /// **A Gemma 4 tensor group answers its attention exact** (ADR-0016 amendment of 2026-12-10, review H1): the 31B's
    /// FP8 prompt over the FP8 cache answers the eight-bit walk on one card, and native, coupled, on a group whose
    /// ranks run the exact shared walk; a required FP8 attention row is refused on the group alone.
    #[test]
    fn a_gemma4_group_answers_its_attention_exact() {
        let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .into_iter()
            .find(|(shape, _)| crate::kernels::gemma4::gemma4_fp8_cache_runs(shape))
            .expect("a shape with the FP8 cache");
        let plan = |attention: u32| {
            vec![
                request(role::PROMPT_ACTIVATION, Role::PREFERRED, FP8_E4M3),
                request(role::KV_CACHE_KEY, Role::PREFERRED, FP8_E4M3),
                request(role::KV_CACHE_VALUE, Role::PREFERRED, FP8_E4M3),
                request(role::ATTENTION_QK, attention, FP8_E4M3),
                request(role::ATTENTION_PV, attention, FP8_E4M3),
            ]
        };
        let attention = |answers: &[Role]| {
            answers
                .iter()
                .filter(|answer| matches!(answer.role, role::ATTENTION_QK | role::ATTENTION_PV))
                .map(|answer| (answer.encoding, answer.reason))
                .collect::<Vec<_>>()
        };
        for ranks in [1, 2] {
            let plan = plan(Role::PREFERRED);
            let (_, mut answers) = resolve_plan(&plan, Some(&shape)).expect("resolved");
            group_attention_answers(&plan, &shape, ranks, &mut answers).expect("preferred");
            let want = if ranks == 1 {
                (FP8_E4M3, Role::REASON_HONOURED)
            } else {
                (Role::NATIVE, Role::REASON_COUPLED)
            };
            assert_eq!(attention(&answers), vec![want; 2], "{ranks} ranks");
        }
        let required = plan(Role::REQUIRED);
        let (_, mut answers) = resolve_plan(&required, Some(&shape)).expect("one card computes it");
        group_attention_answers(&required, &shape, 1, &mut answers).expect("one card");
        assert!(group_attention_answers(&required, &shape, 2, &mut answers).is_err());
    }

    /// The host refuses a composed exchange the exchange row does not advertise: the three wires the AMD group composes
    /// (`f32`, BF16, E4M3) are in its row.
    #[test]
    fn the_composable_exchange_wires_are_advertised() {
        let rows = capability_rows();
        let row = rows
            .iter()
            .find(|row| row.role == role::TENSOR_PARALLEL_EXCHANGE)
            .expect("the exchange row");
        assert!(row.computes(F32) && row.computes(BF16) && row.computes(FP8_E4M3));
    }

    /// **A pair's exchange is BF16 unless the plan asks for `f32`** (TF-P02-104, owner decision of
    /// 2026-11-08): no entry, a native entry and a BF16 entry plan the BF16 wire, an `f32` entry
    /// (`--exchange-precision f32`) the exact one, honoured; the E4M3 exchange's mode keeps `f32`
    /// rows for the passes it does not compress; the frozen identities' exact path is `f32`. A pair
    /// runs the wire, a group past a pair and a pair under the E4M3 exchange do not.
    ///
    /// **Mutation caught:** the default left `f32`, an `f32` entry answered BF16, or BF16 run on a
    /// group of three (whose rank tree sums `f32` rows) or beside the E4M3 exchange.
    #[test]
    fn the_exchange_is_bf16_unless_a_plan_asks_for_f32() {
        let ask = |requirement, encoding| {
            vec![request(
                role::TENSOR_PARALLEL_EXCHANGE,
                requirement,
                encoding,
            )]
        };
        let wire = |plan: &[Role]| resolve_plan(plan, None).expect("resolved").0.exchange;
        assert_eq!(wire(&[]), GroupExchange::Bf16);
        assert_eq!(
            wire(&ask(Role::PREFERRED, Role::NATIVE)),
            GroupExchange::Bf16
        );
        assert_eq!(wire(&ask(Role::REQUIRED, BF16)), GroupExchange::Bf16);
        assert_eq!(wire(&ask(Role::REQUIRED, F32)), GroupExchange::F32);
        for (plan, encoding) in [
            (ask(Role::REQUIRED, F32), F32),
            (ask(Role::REQUIRED, BF16), BF16),
        ] {
            let (_, answers) = resolve_plan(&plan, None).expect("resolved");
            assert!(answers[0].honoured(), "{encoding} is honoured");
            assert_eq!(answers[0].encoding, encoding);
        }
        assert_eq!(Planned::NATIVE.exchange, GroupExchange::Bf16);
        assert_eq!(ModelPrecision::EXACT.exchange, GroupExchange::F32);
        let bf16 = ModelPrecision {
            exchange: GroupExchange::Bf16,
            ..ModelPrecision::EXACT
        };
        assert!(bf16.exchange_bf16_runs_on(2));
        assert!(bf16.exchange_bf16_runs_on(3));
        assert!(bf16.exchange_bf16_runs_on(8));
        assert!(!ModelPrecision::EXACT.exchange_bf16_runs_on(2));
        let beside_e4m3 = ModelPrecision {
            decode: DecodePrecision::Fp8Exchange,
            ..bf16
        };
        assert!(!beside_e4m3.exchange_bf16_runs_on(2));
        // the E4M3 entry plans E4M3 and keeps `f32` for the rest, beside the MXFP4 head
        let e4m3 = vec![
            request(role::VOCABULARY_HEAD, Role::REQUIRED, MXFP4),
            request(role::TENSOR_PARALLEL_EXCHANGE, Role::REQUIRED, FP8_E4M3),
        ];
        let (planned, _) = resolve_plan(&e4m3, None).expect("resolved");
        assert_eq!(planned.decode, DecodePrecision::Fp8Exchange);
        assert_eq!(planned.exchange, GroupExchange::F32);
    }

    /// **The effective plan answers the BF16 wire a group runs** (TF-P02-104): code 1 for a BF16
    /// group, honoured when the plan named it or nothing, and the `f32` answer where it does not run.
    ///
    /// **Mutation caught:** a BF16 group reported native, as the exact exchange.
    #[test]
    fn the_effective_plan_answers_the_bf16_wire() {
        let precision = ModelPrecision {
            exchange: GroupExchange::Bf16,
            ..ModelPrecision::EXACT
        };
        let mut report = ModelReport::of(precision, &[(None, None); 2], CacheStreams::HALF, 256);
        report.tensor_group = true;
        report.bf16_exchange = true;
        let entry = |report: &ModelReport, plan: &[Role]| {
            effective_plan(report, plan)
                .into_iter()
                .find(|entry| entry.role == role::TENSOR_PARALLEL_EXCHANGE)
                .expect("the exchange entry")
        };
        let unnamed = entry(&report, &[]);
        assert_eq!(unnamed.encoding, BF16);
        assert_eq!(unnamed.reason, Role::REASON_HONOURED);
        let named = entry(
            &report,
            &[request(
                role::TENSOR_PARALLEL_EXCHANGE,
                Role::REQUIRED,
                BF16,
            )],
        );
        assert_eq!(named.encoding, BF16);
        assert!(named.honoured());
        report.bf16_exchange = false;
        let exact = entry(
            &report,
            &[request(role::TENSOR_PARALLEL_EXCHANGE, Role::REQUIRED, F32)],
        );
        assert_eq!(exact.encoding, F32);
        assert!(exact.honoured());
    }

    /// **A split drafter is decided where the drafter attaches** (TF-P02-104 S4, role 14): asked before it, the
    /// answer waits for the drafter (allowed even required); the effective plan answers what the model holds.
    ///
    /// **Mutation caught:** a split answered honoured before any drafter attached, or the effective plan answering the
    /// asked value instead of the model's.
    #[test]
    fn a_drafter_split_waits_for_the_drafter_and_answers_what_attached() {
        let split = |asked: u64| Role {
            parameters: [asked, 0, 0, 0],
            ..request(role::DRAFTER_SPLIT, Role::REQUIRED, Role::NATIVE)
        };
        let (_, answers) = resolve_plan(&[split(1)], None).expect("resolved");
        assert_eq!(answers[0].reason, Role::REASON_AWAITING_DRAFTER);
        let (_, answers) = resolve_plan(&[split(0)], None).expect("resolved");
        assert!(answers[0].honoured());
        assert!(resolve_plan(&[split(2)], None).is_err());
        let mut report = ModelReport::of(
            ModelPrecision::EXACT,
            &[(None, None); 2],
            CacheStreams::HALF,
            256,
        );
        let entry = |report: &ModelReport| {
            effective_plan(report, &[split(1)])
                .into_iter()
                .find(|entry| entry.role == role::DRAFTER_SPLIT)
                .expect("the entry")
        };
        assert_eq!(entry(&report).parameters[0], 0);
        assert!(!entry(&report).honoured());
        report.drafter_split = true;
        assert_eq!(entry(&report).parameters[0], 1);
        assert!(entry(&report).honoured());
    }

    /// **The host KV store is one spelling** (ABI 50 role `kv-host-store`): a non-zero byte count is
    /// echoed as asked, the store's bytes are what [`kv_host_store_of`] reads, and the effective plan
    /// names the role only where the pool is the one byte budget, with the bytes the plan granted.
    ///
    /// **Mutation caught:** a zero store honoured, the effective plan naming the role for a pool of
    /// seats, or answering another figure than the one granted.
    #[test]
    fn the_kv_host_store_is_echoed_and_answered_only_under_the_one_budget() {
        let store = |bytes: u64| Role {
            parameters: [bytes, 0, 0, 0],
            ..request(role::KV_HOST_STORE, Role::REQUIRED, Role::NATIVE)
        };
        let (_, answers) = resolve_plan(&[store(3 << 30)], None).expect("resolved");
        assert!(answers[0].honoured());
        assert_eq!(answers[0].parameters, [3 << 30, 0, 0, 0]);
        assert!(resolve_plan(&[store(0)], None).is_err());
        assert_eq!(kv_host_store_of(&[store(3 << 30)]), 3 << 30);
        assert_eq!(kv_host_store_of(&[]), 0);
        let mut report = ModelReport::of(
            ModelPrecision::EXACT,
            &[(None, None)],
            CacheStreams::FP8,
            2_048,
        );
        let entry = |report: &ModelReport| {
            effective_plan(report, &[store(3 << 30)])
                .into_iter()
                .find(|entry| entry.role == role::KV_HOST_STORE)
        };
        assert!(entry(&report).is_none(), "no store under a pool of seats");
        report.one_budget = true;
        report.kv_host_store = 3 << 30;
        let answered = entry(&report).expect("the entry");
        assert_eq!(answered.parameters, [3 << 30, 0, 0, 0]);
        assert!(answered.honoured());
    }

    /// **The key/value disk tier is listed, one spelling and echoed with its seal** (ABI 66
    /// role `kv-disk-store`): a non-zero byte count under a named seal is honoured as asked, a tier
    /// of no byte, an unnamed seal or a third parameter is not computed (so a REQUIRED one is
    /// refused), and the effective plan names the role only where the model's pool opened the tier.
    ///
    /// **Mutation caught:** the role not listed, the seal dropped from the echo or from what the load
    /// reads, a zero tier or an unnamed seal honoured, or the effective plan naming a tier the pool
    /// did not open.
    #[test]
    fn the_kv_disk_store_is_listed_and_echoed_with_its_seal() {
        assert!(
            capability_rows()
                .iter()
                .any(|row| row.role == role::KV_DISK_STORE)
        );
        let tier = |bytes: u64, seal: u64, third: u64| Role {
            parameters: [bytes, seal, third, 0],
            ..request(role::KV_DISK_STORE, Role::REQUIRED, Role::NATIVE)
        };
        let sealed = role::KV_DISK_SEAL_AES_256_GCM;
        for (asked, seal) in [
            (tier(64 << 30, 0, 0), false),
            (tier(64 << 30, sealed, 0), true),
        ] {
            let (_, answers) = resolve_plan(&[asked], None).expect("resolved");
            assert!(answers[0].honoured());
            assert_eq!(answers[0].parameters, asked.parameters);
            assert_eq!(kv_disk_store_of(&[asked]), Some((64 << 30, seal)));
        }
        for malformed in [tier(0, 0, 0), tier(64 << 30, 2, 0), tier(64 << 30, 0, 1)] {
            assert!(resolve_plan(&[malformed], None).is_err(), "{malformed:?}");
            assert_eq!(kv_disk_store_of(&[malformed]), None);
        }
        assert_eq!(kv_disk_store_of(&[]), None);
        let mut report = ModelReport::of(
            ModelPrecision::EXACT,
            &[(None, None)],
            CacheStreams::FP8,
            2_048,
        );
        let entry = |report: &ModelReport| {
            effective_plan(report, &[tier(64 << 30, sealed, 0)])
                .into_iter()
                .find(|entry| entry.role == role::KV_DISK_STORE)
        };
        assert!(
            entry(&report).is_none(),
            "no tier where the pool opened none"
        );
        report.kv_disk_store = Some((64 << 30, true));
        let answered = entry(&report).expect("the entry");
        assert_eq!(answered.parameters, [64 << 30, sealed, 0, 0]);
        assert!(answered.honoured());
        // a tier opened unsealed under a plan that asked the seal is not the plan's
        report.kv_disk_store = Some((64 << 30, false));
        assert!(!entry(&report).expect("the entry").honoured());
    }

    /// **A lone decode row's order is listed, honoured where named and echoed only then** (role 23, ADR-0050 amendment
    /// of 2026-12-07): the plan's entry reaches the model's precision, which the dense engine reads at its cut.
    ///
    /// **Mutation caught:** the row left out (a REQUIRED entry refused), the flag not set from the entry, the effective
    /// plan naming the role for a plan without it.
    #[test]
    fn the_lone_decode_row_is_listed_honoured_and_echoed_where_named() {
        let lone = request(role::LONE_DECODE_ROW, Role::REQUIRED, Role::NATIVE);
        let (planned, answers) = resolve_plan(&[lone], None).expect("resolved");
        assert!(planned.lone_decode_row);
        assert!(answers[0].honoured());
        let (unnamed, _) = resolve_plan(&[], None).expect("resolved");
        assert!(!unnamed.lone_decode_row);
        let precision = ModelPrecision::resolve(planned).expect("the precision");
        assert!(precision.lone_decode_row);
        let entry = |precision: ModelPrecision, plan: &[Role]| {
            let report = ModelReport::of(precision, &[(None, None)], CacheStreams::HALF, 256);
            effective_plan(&report, plan)
                .into_iter()
                .find(|entry| entry.role == role::LONE_DECODE_ROW)
        };
        assert!(entry(ModelPrecision::EXACT, &[]).is_none());
        let answered = entry(precision, &[lone]).expect("the entry");
        assert_eq!(answered.reason, Role::REASON_HONOURED);
        assert_eq!(answered.encoding, Role::NATIVE);
        // only the dense engine of a model whole on its card runs it (ADR-0050 amendment of 2026-12-07)
        assert!(lone_decode_row_runs(0, false, false, false));
        for (class, spanned, emulated, member) in [
            (
                tenta_execution_artifact::GEMMA4_SCHEDULE_CLASS,
                false,
                false,
                false,
            ),
            (2, false, false, false),
            (0, true, false, false),
            (0, false, true, false),
            (0, false, false, true),
        ] {
            assert!(!lone_decode_row_runs(class, spanned, emulated, member));
        }
        // a load that runs it keeps the entry; one that does not refuses REQUIRED and drops PREFERRED, unechoed
        let mut kept = precision;
        assert_eq!(answer_lone_decode_row(&[lone], true, &mut kept), Ok(()));
        assert!(kept.lone_decode_row);
        let mut refused = precision;
        assert!(answer_lone_decode_row(&[lone], false, &mut refused).is_err());
        let preferred = request(role::LONE_DECODE_ROW, Role::PREFERRED, Role::NATIVE);
        let (planned, answers) = resolve_plan(&[preferred], None).expect("resolved");
        assert!(answers[0].honoured());
        let mut dropped = ModelPrecision::resolve(planned).expect("the precision");
        assert_eq!(
            answer_lone_decode_row(&[preferred], false, &mut dropped),
            Ok(())
        );
        assert!(!dropped.lone_decode_row);
        assert!(entry(dropped, &[preferred]).is_none());
    }

    /// **The split delta rule is listed, honoured and echoed where named and run** (role 25, ADR-0050 amendment of
    /// 2026-12-10): the plan's entry reaches the model's precision, which the mixed engine reads at its cut; a load whose
    /// engine walks no recurrence refuses a REQUIRED entry and drops a PREFERRED one, unechoed.
    ///
    /// **Mutation caught:** the row left out, the flag not set from the entry, the class rule widened to the dense or the
    /// routed engine.
    #[test]
    fn the_split_delta_rule_is_listed_honoured_and_echoed_where_run() {
        let split = request(role::DELTA_RULE_PRODUCT, Role::REQUIRED, Role::NATIVE);
        let (planned, answers) = resolve_plan(&[split], None).expect("resolved");
        assert!(planned.delta_split);
        assert!(answers[0].honoured());
        assert!(!resolve_plan(&[], None).expect("resolved").0.delta_split);
        let precision = ModelPrecision::resolve(planned).expect("the precision");
        assert!(precision.delta_split);
        let entry = |precision: ModelPrecision, plan: &[Role]| {
            let report = ModelReport::of(precision, &[(None, None)], CacheStreams::HALF, 256);
            effective_plan(&report, plan)
                .into_iter()
                .find(|entry| entry.role == role::DELTA_RULE_PRODUCT)
        };
        assert!(entry(ModelPrecision::EXACT, &[]).is_none());
        assert_eq!(
            entry(precision, &[split]).expect("the entry").reason,
            Role::REASON_HONOURED
        );
        assert!(delta_split_runs(1, true) && delta_split_runs(5, true));
        // Gemma 4 is the mixed engine's too, and walks no recurrence
        assert!(!delta_split_runs(
            tenta_execution_artifact::GEMMA4_SCHEDULE_CLASS,
            false
        ));
        for class in [0, 2, 3, 4] {
            assert!(!delta_split_runs(class, true), "class {class}");
        }
        let mut kept = precision;
        assert_eq!(answer_delta_split(&[split], true, &mut kept), Ok(()));
        assert!(kept.delta_split);
        assert!(answer_delta_split(&[split], false, &mut precision.clone()).is_err());
        let preferred = request(role::DELTA_RULE_PRODUCT, Role::PREFERRED, Role::NATIVE);
        let mut dropped =
            ModelPrecision::resolve(resolve_plan(&[preferred], None).expect("resolved").0)
                .expect("the precision");
        assert_eq!(
            answer_delta_split(&[preferred], false, &mut dropped),
            Ok(())
        );
        assert!(!dropped.delta_split);
        assert!(entry(dropped, &[preferred]).is_none());
    }

    /// **The move pool is listed, echoed as asked and refused malformed** (ADR-0050 role 20
    /// `move-pool`): the row is in the capabilities, a non-zero pool is honoured with its bytes, a zero
    /// pool, another encoding or a second parameter is not computed (so a REQUIRED one is refused), the
    /// effective plan names it only where the plan did, and a pool past KFD's bound is refused by name.
    ///
    /// **Mutation caught:** the row left out, a zero pool honoured, the effective plan naming the role
    /// for a plan without it, or the bound's refusal dropped.
    #[test]
    fn the_move_pool_is_listed_echoed_and_refused_malformed() {
        assert!(
            capability_rows()
                .iter()
                .any(|row| row.role == role::MOVE_POOL),
            "the role is listed"
        );
        let pool = |bytes: u64| Role {
            parameters: [bytes, 0, 0, 0],
            ..request(role::MOVE_POOL, Role::REQUIRED, Role::NATIVE)
        };
        let (_, answers) = resolve_plan(&[pool(4 << 30)], None).expect("resolved");
        assert!(answers[0].honoured());
        assert_eq!(answers[0].parameters, [4 << 30, 0, 0, 0]);
        assert!(resolve_plan(&[pool(0)], None).is_err(), "a pool of no byte");
        let two = Role {
            parameters: [4 << 30, 1, 0, 0],
            ..pool(0)
        };
        assert!(resolve_plan(&[two], None).is_err(), "a second parameter");
        assert_eq!(move_pool_of(&[pool(4 << 30)]), Some(4 << 30));
        assert_eq!(move_pool_of(&[pool(0)]), None);
        assert_eq!(move_pool_of(&[]), None);
        let mut report = ModelReport::of(
            ModelPrecision::EXACT,
            &[(None, None)],
            CacheStreams::FP8,
            2_048,
        );
        let entry = |report: &ModelReport, plan: &[Role]| {
            effective_plan(report, plan)
                .into_iter()
                .find(|entry| entry.role == role::MOVE_POOL)
        };
        assert!(
            entry(&report, &[]).is_none(),
            "no pool named, none answered"
        );
        report.move_pool = 4 << 30;
        let answered = entry(&report, &[pool(4 << 30)]).expect("the entry");
        assert_eq!(answered.parameters, [4 << 30, 0, 0, 0]);
        assert_eq!(answered.requirement, Role::REQUIRED);
        assert!(answered.honoured());
        // a pool past the bound (where the machine's bound can be read) is refused by name
        if crate::memory::system_bound::bound().is_some() {
            let refusal = move_pool_refusal(&[pool(u64::MAX / 2)]).expect("refused");
            assert!(refusal.contains("move-pool"), "{refusal}");
            // the pool is one allocation, charged once whatever cards it is mapped into
            let bound = crate::memory::system_bound::bound().unwrap_or(0);
            assert!(move_pool_refusal(&[pool(bound / 2 + 1)]).is_none());
            assert!(move_pool_refusal(&[pool(bound + 1)]).is_some());
        }
        assert!(move_pool_refusal(&[pool(1 << 20)]).is_none());
        assert!(move_pool_refusal(&[]).is_none());
    }

    /// **A model's `@budget` caps its own account and is echoed** (ABI 52 `pool-accounting`'s
    /// `parameters[1]`): `[1, cap, 0, 0]` still names the one byte budget, the cap is what
    /// [`account_cap_of`] reads (zero for none), the answer to the plan and the effective plan echo
    /// `[1, cap, 0, 0]`, and a plan of seats or a malformed accounting carries no cap.
    ///
    /// **Mutation caught:** `[1, cap, 0, 0]` read as a pool of seats (the exact `[1, 0, 0, 0]`
    /// match), the cap dropped from the answer or the effective plan, or a zero cap read as one.
    #[test]
    fn a_models_budget_caps_its_account_and_is_echoed() {
        let accounting = |cap: u64| Role {
            parameters: [1, cap, 0, 0],
            ..request(role::POOL_ACCOUNTING, Role::REQUIRED, Role::NATIVE)
        };
        let capped = [accounting(6 << 30)];
        assert_eq!(
            pool_mode_of(&capped),
            tenta_cache::one_budget::PoolMode::OneBudget
        );
        assert_eq!(account_cap_of(&capped), Some(6 << 30));
        assert_eq!(account_cap_of(&[accounting(0)]), None);
        assert_eq!(account_cap_of(&[]), None);
        let malformed = Role {
            parameters: [1, 6 << 30, 1, 0],
            ..accounting(0)
        };
        assert_eq!(
            pool_mode_of(&[malformed]),
            tenta_cache::one_budget::PoolMode::Seats
        );
        assert_eq!(account_cap_of(&[malformed]), None);
        let (_, answers) = resolve_plan(&capped, None).expect("resolved");
        assert!(answers[0].honoured());
        assert_eq!(answers[0].parameters, [1, 6 << 30, 0, 0]);
        let mut report = ModelReport::of(
            ModelPrecision::EXACT,
            &[(None, None)],
            CacheStreams::FP8,
            2_048,
        );
        report.one_budget = true;
        report.account_cap = 6 << 30;
        let answered = effective_plan(&report, &capped)
            .into_iter()
            .find(|entry| entry.role == role::POOL_ACCOUNTING)
            .expect("the entry");
        assert_eq!(answered.parameters, [1, 6 << 30, 0, 0]);
        assert!(answered.honoured());
    }

    /// **The rows are admitted and name only what the engines compute.**
    #[test]
    fn the_capability_rows_are_admitted() {
        let rows = capability_rows();
        tenta_device::plugin::repr::admit_precision_capabilities(&rows).expect("admitted");
        let row = |id: u32| rows.iter().find(|row| row.role == id).expect("a row");
        assert!(row(role::PROMPT_ACTIVATION).computes(FP8_E4M3));
        assert!(!row(role::PROMPT_ACTIVATION).computes(92));
        assert!(row(role::VOCABULARY_HEAD).computes(MXFP4));
        assert!(row(role::DECODE_ACTIVATION).computes(FP8_E4M3));
        assert!(!row(role::DECODE_ACTIVATION).computes(MXFP4));
        assert!(row(role::KV_CACHE_KEY).computes(FP16) && row(role::KV_CACHE_KEY).computes(72));
        assert!(row(role::TENSOR_PARALLEL_EXCHANGE).computes(FP8_E4M3));
    }

    /// **The verify lanes are answered only where the engine holds them** (ADR-0050 amendment of 2026-10-28): the effective
    /// plan names `verify-lanes` with the engine's shadows in `parameters[0]`, and no entry where it holds none (every model
    /// but a routed stream whole on one card, which then verifies as it did); a plan sizes no lanes, so an entry asked is
    /// not computed and a REQUIRED one refused.
    ///
    /// **Mutation caught:** the row filtered out (a Qwen4 seat never verifies), answered for a model of no lanes (the host
    /// would limit a hybrid's rounds), or the lanes left out of the answer.
    #[test]
    fn the_verify_lanes_are_answered_where_the_engine_holds_them() {
        let lanes = |verify_lanes: Option<u64>| {
            let mut report = ModelReport::of(
                ModelPrecision::EXACT,
                &[(None, None)],
                CacheStreams::HALF,
                256,
            );
            report.verify_lanes = verify_lanes;
            effective_plan(&report, &[])
                .into_iter()
                .find(|entry| entry.role == role::VERIFY_LANES)
        };
        assert!(lanes(None).is_none());
        let nano = lanes(Some(0)).expect("an explicit refusal to verify");
        assert_eq!(nano.parameters, [0; 4]);
        assert_eq!(nano.encoding, Role::NATIVE);
        let answered = lanes(Some(32)).expect("the entry");
        assert_eq!(answered.parameters, [32, 0, 0, 0]);
        assert_eq!(answered.encoding, Role::NATIVE);
        assert_eq!(answered.requirement, Role::UNNAMED);
        let asked = |requirement| Role {
            parameters: [8, 0, 0, 0],
            ..request(role::VERIFY_LANES, requirement, Role::NATIVE)
        };
        let (_, answers) = resolve_plan(&[asked(Role::PREFERRED)], None).expect("resolved");
        assert!(!answers[0].honoured());
        assert!(resolve_plan(&[asked(Role::REQUIRED)], None).is_err());
    }

    /// **The W4A4 model's declared default resolves to the S21 modes**: FP8 products, the MXFP4
    /// head (awaiting its drafter), the FP8 cache, a 2,048-row pass; the attention roles coupled.
    #[test]
    fn the_declared_default_resolves_to_the_s21_modes() {
        let plan = [
            request(role::PROMPT_ACTIVATION, Role::PREFERRED, FP8_E4M3),
            request(role::VOCABULARY_HEAD, Role::PREFERRED, MXFP4),
            request(role::ATTENTION_QK, Role::PREFERRED, FP8_E4M3),
            request(role::ATTENTION_PV, Role::PREFERRED, FP8_E4M3),
            request(role::KV_CACHE_KEY, Role::PREFERRED, FP8_E4M3),
            request(role::KV_CACHE_VALUE, Role::PREFERRED, FP8_E4M3),
            Role::request(
                role::PROMPT_PASS,
                Role::PREFERRED,
                Role::NATIVE,
                [2_048, 0, 0, 0],
            ),
        ];
        let (planned, answers) = resolve_plan(&plan, None).expect("resolved");
        assert_eq!(planned.prompt, PromptPrecision::Fp8);
        assert_eq!(planned.decode, DecodePrecision::Fp8);
        assert_eq!(planned.cache, CacheStreams::FP8);
        assert_eq!(planned.pass, Some(2_048));
        assert!(!planned.demands.prompt && !planned.demands.decode);
        assert_eq!(answers[0].reason, Role::REASON_HONOURED);
        assert_eq!(answers[1].reason, Role::REASON_AWAITING_DRAFTER);
        assert_eq!(answers[2].encoding, FP8_E4M3);
        assert_eq!(answers[6].parameters[0], 2_048);
    }

    /// **The decode-activation FP8 option** (TF-P02-104): E4M3 with one scale a token is computed and
    /// honoured, required or preferred; native answers native; a scale group other than a token's is
    /// refused when required and answered native when preferred.
    #[test]
    fn the_decode_activation_option_is_honoured_per_token_only() {
        for requirement in [Role::REQUIRED, Role::PREFERRED] {
            let (planned, answers) = resolve_plan(
                &[request(role::DECODE_ACTIVATION, requirement, FP8_E4M3)],
                None,
            )
            .expect("per token");
            assert_eq!(planned.decode_activation, DecodeActivation::Fp8);
            assert_eq!(answers[0].encoding, FP8_E4M3);
            assert_eq!(answers[0].reason, Role::REASON_HONOURED);
        }
        let (planned, answers) = resolve_plan(
            &[request(
                role::DECODE_ACTIVATION,
                Role::REQUIRED,
                Role::NATIVE,
            )],
            None,
        )
        .expect("native");
        assert_eq!(planned.decode_activation, DecodeActivation::Exact);
        assert!(answers[0].honoured());
        let blocks = Role::request(
            role::DECODE_ACTIVATION,
            Role::REQUIRED,
            FP8_E4M3,
            [32, 0, 0, 0],
        );
        assert!(resolve_plan(&[blocks], None).is_err());
        let (planned, answers) = resolve_plan(
            &[Role::request(
                role::DECODE_ACTIVATION,
                Role::PREFERRED,
                FP8_E4M3,
                [32, 0, 0, 0],
            )],
            None,
        )
        .expect("preferred");
        assert_eq!(planned.decode_activation, DecodeActivation::Exact);
        assert_eq!(answers[0].encoding, Role::NATIVE);
        assert!(!answers[0].honoured());
        // nothing named is the exact path
        let (planned, _) = resolve_plan(&[], None).expect("empty");
        assert_eq!(planned.decode_activation, DecodeActivation::Exact);
    }

    /// **A required entry this backend does not compute refuses the plan**; the same entry
    /// preferred is answered native; an unknown role is answered, or refused when required.
    #[test]
    fn a_required_entry_is_computed_or_refused() {
        for (id, code) in [
            (role::PROMPT_ACTIVATION, 92),
            (role::DECODE_ACTIVATION, 92),
            (role::RECURRENT_STATE, FP8_E4M3),
            (role::KV_CACHE_KEY, 92),
        ] {
            assert!(
                resolve_plan(&[request(id, Role::REQUIRED, code)], None).is_err(),
                "{id}"
            );
            let (_, answers) =
                resolve_plan(&[request(id, Role::PREFERRED, code)], None).expect("preferred");
            assert_eq!(answers[0].encoding, Role::NATIVE, "{id}");
            assert_ne!(answers[0].reason, Role::REASON_HONOURED, "{id}");
        }
        let (_, answers) =
            resolve_plan(&[request(900, Role::PREFERRED, 92)], None).expect("unknown");
        assert_eq!(answers[0].reason, Role::REASON_UNKNOWN_ROLE);
        assert!(resolve_plan(&[request(900, Role::REQUIRED, Role::NATIVE)], None).is_err());
        // an E4M3 exchange without the MXFP4 head is coupled away, and refused when required
        let exchange = Role::request(
            role::TENSOR_PARALLEL_EXCHANGE,
            Role::REQUIRED,
            FP8_E4M3,
            [1, 2, 16, 0],
        );
        assert!(resolve_plan(&[exchange], None).is_err());
        let head = request(role::VOCABULARY_HEAD, Role::REQUIRED, MXFP4);
        let (planned, _) = resolve_plan(&[head, exchange], None).expect("level two");
        assert_eq!(planned.decode, DecodePrecision::Fp8Exchange);
        assert!(planned.demands.decode);
        // a required FP8 key beside an FP16 value is a pair the catalogue does not run
        assert!(
            resolve_plan(
                &[
                    request(role::KV_CACHE_KEY, Role::REQUIRED, FP8_E4M3),
                    request(role::KV_CACHE_VALUE, Role::PREFERRED, FP16),
                ],
                None,
            )
            .is_err()
        );
    }

    /// **The effective plan reports what the engines computed**, with the reason a part fell back.
    #[test]
    fn the_effective_plan_reports_the_engines() {
        let precision = ModelPrecision {
            prompt: PromptPrecision::Fp8,
            decode: DecodePrecision::Fp8,
            cache: CacheStreams::FP8,
            pass: 2_048,
            ..ModelPrecision::EXACT
        };
        let plan = [
            request(role::PROMPT_ACTIVATION, Role::PREFERRED, FP8_E4M3),
            request(role::VOCABULARY_HEAD, Role::REQUIRED, MXFP4),
        ];
        let report = ModelReport::of(
            precision,
            &[(
                Some(Outcome::FellBack("weights-stream")),
                Some(Outcome::AwaitingDrafter),
            )],
            CacheStreams::FP8,
            2_048,
        );
        let effective = effective_plan(&report, &plan);
        tenta_device::plugin::repr::admit_effective_plan(
            &effective,
            tenta_device::plugin::groups::GroupFunction::GetPrecisionPlan,
        )
        .expect("admitted");
        let of = |id: u32| {
            *effective
                .iter()
                .find(|entry| entry.role == id)
                .expect("entry")
        };
        assert_eq!(
            (
                of(role::PROMPT_ACTIVATION).encoding,
                of(role::PROMPT_ACTIVATION).reason
            ),
            (Role::NATIVE, Role::REASON_WEIGHTS_STREAM)
        );
        assert_eq!(
            (
                of(role::VOCABULARY_HEAD).requirement,
                of(role::VOCABULARY_HEAD).reason
            ),
            (Role::REQUIRED, Role::REASON_AWAITING_DRAFTER)
        );
        assert_eq!(of(role::KV_CACHE_KEY).encoding, FP8_E4M3);
        assert_eq!(of(role::KV_CACHE_KEY).requirement, Role::UNNAMED);
        assert_eq!(of(role::PROMPT_PASS).parameters[0], 2_048);
        let attached = ModelReport::of(
            precision,
            &[(Some(Outcome::Fp8), Some(Outcome::Fp8))],
            CacheStreams::FP8,
            2_048,
        );
        let effective = effective_plan(&attached, &plan);
        let head = *effective
            .iter()
            .find(|entry| entry.role == role::VOCABULARY_HEAD)
            .expect("head");
        assert_eq!((head.encoding, head.reason), (MXFP4, Role::REASON_HONOURED));
    }

    /// **A Nano prompt that keeps the exact chain says that its asked codes are not computed**, never that the model has no
    /// such part: the file holds a matrix that no unit product reads.
    ///
    /// **Mutation caught:** the exact chain answered by the arm of a model without the part.
    #[test]
    fn a_nano_prompt_or_step_without_the_units_is_not_computed() {
        let kinds = [
            (role::PROMPT_ACTIVATION, Q8_BLOCKS),
            (role::DECODE_ACTIVATION, INT16),
        ];
        let plan = kinds.map(|(id, encoding)| request(id, Role::PREFERRED, encoding));
        let mut report = ModelReport::of(ModelPrecision::EXACT, &[], CacheStreams::FP8, 256);
        for coded in [Some(true), Some(false)] {
            (report.coded_prompt, report.coded_decode) = (coded, coded);
            let effective = effective_plan(&report, &plan);
            for (id, encoding) in kinds {
                let want = if coded == Some(true) {
                    (encoding, Role::REASON_HONOURED)
                } else {
                    (Role::NATIVE, Role::REASON_NOT_COMPUTED)
                };
                let entry = effective.iter().find(|entry| entry.role == id);
                let entry = entry.expect("entry");
                assert_eq!((entry.encoding, entry.reason), want, "{id}: {coded:?}");
            }
        }
        report.coded_prompt = None;
        let effective = effective_plan(&report, &plan);
        let entry = effective
            .iter()
            .find(|entry| entry.role == role::PROMPT_ACTIVATION);
        let entry = entry.expect("entry");
        assert_eq!(
            (entry.encoding, entry.reason),
            (Role::NATIVE, Role::REASON_NOT_IN_MODEL)
        );
    }

    /// **A prompt on one BF16 term is the original Nano release's alone.** The row all models share lists the code, so the plan of
    /// every other model refuses it where it is required and answers the exact prompt, with a reason, where it is preferred. The
    /// effective plan names it with its one term where the engine runs it, and never because a plan asked.
    ///
    /// **Mutation caught:** the code taken for another model's prompt, the answer without its term, which is the identity of the
    /// answers a cache keeps, or the request echoed for a file that runs the exact prompt.
    #[test]
    fn a_one_term_prompt_is_the_original_nanos_alone() {
        let row = capability_rows();
        let row = row.iter().find(|row| row.role == role::PROMPT_ACTIVATION);
        assert!(row.is_some_and(|row| row.computes(BF16)));
        let asked = |requirement, parameters| {
            [Role::request(
                role::PROMPT_ACTIVATION,
                requirement,
                BF16,
                parameters,
            )]
        };
        let muse = tenta_execution_artifact::muse_glimmer_30b_block().model_shape();
        let twelve = tenta_execution_artifact::gemma4_12b_block()
            .and_then(|block| block.model_shape())
            .expect("the 12B's shape");
        for shape in [None, Some(&muse.expect("the 30B's shape")), Some(&twelve)] {
            for parameters in [[0; 4], SINGLE_TERM, [2, 0, 0, 0]] {
                let required = asked(Role::REQUIRED, parameters);
                assert_eq!(
                    voxcpm2_plan_refusal(&required),
                    voxcpm2_plan_refusal(&[]),
                    "VoxCPM2's own rules say nothing of it, so the rule of all models is the one that refuses"
                );
                let why = resolve_plan(&required, shape).expect_err("refused");
                assert!(why.contains("requires prompt-activation"), "{why}");
                assert!(why.contains("does not compute"), "{why}");
                let preferred = asked(Role::PREFERRED, parameters);
                let (planned, answers) = resolve_plan(&preferred, shape).expect("preferred");
                assert_eq!(planned.prompt, PromptPrecision::Exact);
                assert_eq!(
                    (
                        answers[0].encoding,
                        answers[0].parameters,
                        answers[0].reason
                    ),
                    (Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED)
                );
            }
        }
        let prompt = |report: &ModelReport, plan: &[Role]| {
            let effective = effective_plan(report, plan);
            let entry = effective
                .iter()
                .find(|entry| entry.role == role::PROMPT_ACTIVATION)
                .expect("entry");
            (entry.encoding, entry.parameters, entry.reason)
        };
        let report = ModelReport::of(ModelPrecision::EXACT, &[], CacheStreams::FP8, 256);
        for requirement in [Role::REQUIRED, Role::PREFERRED] {
            let plan = asked(requirement, SINGLE_TERM);
            let nano = ModelReport {
                coded_prompt: Some(false),
                ..report
            };
            let single = ModelReport {
                single_prompt: true,
                ..nano
            };
            assert_eq!(
                prompt(&single, &plan),
                (BF16, SINGLE_TERM, Role::REASON_HONOURED)
            );
            assert_eq!(
                prompt(&nano, &plan),
                (Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED)
            );
            assert_eq!(
                prompt(&report, &plan),
                (Role::NATIVE, [0; 4], Role::REASON_NOT_IN_MODEL)
            );
        }
    }

    /// **The E4M3 exchange runs past a pair only for the group size its row names** (ADR-0049
    /// S24-9): a row for any number of cards (`parameters[1]` zero, what `--precision auto` asks)
    /// is the pair's profile alone, so a group of three exchanges `f32` and its effective row
    /// answers why; a row naming three runs it on three, and the effective row names the group's
    /// size. A developer variable runs it on any group.
    ///
    /// **Mutation caught:** a group past a pair made lossy by the default row, the effective row's
    /// participants left at two, or the variable ignored past a pair.
    #[test]
    fn the_e4m3_exchange_runs_past_a_pair_only_for_the_size_its_row_names() {
        let row = |participants: u64| {
            Role::request(
                role::TENSOR_PARALLEL_EXCHANGE,
                Role::PREFERRED,
                FP8_E4M3,
                [
                    role::EXCHANGE_VERIFY_PARTIALS,
                    participants,
                    role::E4M3_BLOCK16_FEATURES,
                    0,
                ],
            )
        };
        let head = request(role::VOCABULARY_HEAD, Role::PREFERRED, MXFP4);
        for (participants, runs) in [
            (0, [true, false, false]),
            (3, [false, true, false]),
            (4, [false, false, true]),
        ] {
            let (planned, _) = resolve_plan(&[head, row(participants)], None).expect("resolved");
            assert_eq!(planned.decode, DecodePrecision::Fp8Exchange);
            let precision = ModelPrecision {
                decode: planned.decode,
                exchange_participants: planned.exchange_participants,
                ..ModelPrecision::EXACT
            };
            assert_eq!(
                [2, 3, 4].map(|ranks| precision.exchange_runs_on(ranks)),
                runs,
                "{participants}"
            );
        }
        let exact = ModelPrecision::EXACT;
        assert!(!exact.exchange_runs_on(2));
        // the effective row of three cards that ran it names three; of three that did not, why
        let precision = ModelPrecision {
            decode: DecodePrecision::Fp8Exchange,
            exchange_participants: 3,
            ..ModelPrecision::EXACT
        };
        let ran = ModelReport::of(
            precision,
            &[(None, Some(Outcome::Fp8Exchange)); 3],
            CacheStreams::HALF,
            256,
        );
        let effective = effective_plan(&ran, &[head, row(3)]);
        let exchange = effective
            .iter()
            .find(|entry| entry.role == role::TENSOR_PARALLEL_EXCHANGE)
            .copied()
            .expect("the exchange row");
        assert_eq!((exchange.encoding, exchange.parameters[1]), (FP8_E4M3, 3));
        assert!(exchange.honoured());
        let mut not_run = ModelReport::of(
            ModelPrecision {
                exchange_participants: 0,
                ..precision
            },
            &[(None, Some(Outcome::Fp8)); 3],
            CacheStreams::HALF,
            256,
        );
        not_run.tensor_group = true;
        let exchange = effective_plan(&not_run, &[head, row(0)])
            .into_iter()
            .find(|entry| entry.role == role::TENSOR_PARALLEL_EXCHANGE)
            .expect("the exchange row");
        assert_eq!(
            (exchange.encoding, exchange.reason),
            (Role::NATIVE, Role::REASON_NOT_COMPUTED)
        );
    }

    /// **A required exchange row for another group is refused before the load moves** (ADR-0049
    /// S24-9 review L3), and a row's participants outside zero and two to eight are refused when
    /// required and fall back to the exact exchange when preferred. The pair: a row naming two or
    /// any number runs its E4M3 exchange; a preferred row naming another size runs it exact
    /// (`NOT_COMPUTED`), a required one is refused at `set_precision_plan`.
    ///
    /// **Mutation caught:** the size check dropped (a required row for three cards accepted on a
    /// pair), or a row for any number refused on the pair.
    #[test]
    fn a_required_exchange_row_for_another_group_is_refused_before_the_load() {
        let row = |requirement: u32, participants: u64| {
            Role::request(
                role::TENSOR_PARALLEL_EXCHANGE,
                requirement,
                FP8_E4M3,
                [role::EXCHANGE_VERIFY_PARTIALS, participants, 0, 0],
            )
        };
        let head = request(role::VOCABULARY_HEAD, Role::PREFERRED, MXFP4);
        // the pair
        assert!(exchange_group_refusal(&[head, row(Role::REQUIRED, 0)], 2).is_none());
        assert!(exchange_group_refusal(&[head, row(Role::REQUIRED, 2)], 2).is_none());
        let refused = exchange_group_refusal(&[head, row(Role::REQUIRED, 3)], 2).expect("refused");
        assert!(
            refused.contains("group of 3") && refused.contains("2 card"),
            "{refused}"
        );
        assert!(exchange_group_refusal(&[head, row(Role::PREFERRED, 3)], 2).is_none());
        // a group of three
        assert!(exchange_group_refusal(&[head, row(Role::REQUIRED, 3)], 3).is_none());
        assert!(exchange_group_refusal(&[head, row(Role::REQUIRED, 0)], 3).is_some());
        // participants outside the range
        assert!(resolve_plan(&[head, row(Role::REQUIRED, 1)], None).is_err());
        // ABI 24: a row for nine to thirty-two participants is a group the span admits
        assert!(resolve_plan(&[head, row(Role::REQUIRED, 9)], None).is_ok());
        assert!(resolve_plan(&[head, row(Role::REQUIRED, 32)], None).is_ok());
        assert!(resolve_plan(&[head, row(Role::REQUIRED, 33)], None).is_err());
        let (planned, _) =
            resolve_plan(&[head, row(Role::PREFERRED, 33)], None).expect("preferred");
        assert_eq!(planned.decode, DecodePrecision::Fp8);
        let (planned, _) = resolve_plan(&[head, row(Role::PREFERRED, 3)], None).expect("preferred");
        let pair = ModelPrecision {
            decode: planned.decode,
            exchange_participants: planned.exchange_participants,
            ..ModelPrecision::EXACT
        };
        assert!(!pair.exchange_runs_on(2) && pair.exchange_runs_on(3));
    }

    /// **A span of stages answers as one card did** (S24-9 review L4): a model of several engines
    /// that are not one tensor group exchanges nothing, so its exchange row answers
    /// `SINGLE_DEVICE`; a tensor group that does not exchange as E4M3 answers `NOT_COMPUTED`.
    #[test]
    fn a_span_of_stages_answers_its_exchange_as_one_card() {
        let precision = ModelPrecision {
            decode: DecodePrecision::Fp8Exchange,
            ..ModelPrecision::EXACT
        };
        let plan = [Role::request(
            role::TENSOR_PARALLEL_EXCHANGE,
            Role::PREFERRED,
            FP8_E4M3,
            [0; 4],
        )];
        let reason = |tensor_group: bool| {
            let mut report = ModelReport::of(
                precision,
                &[(None, Some(Outcome::Fp8)); 2],
                CacheStreams::HALF,
                256,
            );
            report.tensor_group = tensor_group;
            effective_plan(&report, &plan)
                .into_iter()
                .find(|entry| entry.role == role::TENSOR_PARALLEL_EXCHANGE)
                .expect("the row")
                .reason
        };
        assert_eq!(reason(false), Role::REASON_SINGLE_DEVICE);
        assert_eq!(reason(true), Role::REASON_NOT_COMPUTED);
    }

    /// **`INT8` on an activation role is Muse Glimmer's per-token eight-bit activations, its pass's alone** (ADR-0050
    /// amendment of 2026-12-19): on the 30B's shape each role's word sets its pass alone, answered `INT8` and honoured; on
    /// Gemma 4's 12B (and on a shape the caller does not know) a required one is refused by name (`--prompt-precision
    /// w8a8`, the Apple GPU's W8A8 prompt, among them) and a preferred one answered native, not in the model.
    ///
    /// **Mutation caught:** one role's word setting both passes, `INT8` run on another model's shape, or a required
    /// uncomputed prompt activation run as the exact one.
    #[test]
    fn int8_activations_are_muse_glimmers_alone_each_pass_its_own() {
        let int8 = tenta_core_types::encoding_code::PLAN_INT8;
        for which in [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION] {
            assert!(
                capability_rows()
                    .iter()
                    .any(|row| row.role == which && row.computes(int8))
            );
        }
        let muse = tenta_execution_artifact::muse_glimmer_30b_block()
            .model_shape()
            .expect("the 30B's shape");
        let twelve = tenta_execution_artifact::gemma4_12b_block()
            .and_then(|block| block.model_shape())
            .expect("the 12B's shape");
        for (which, want) in [
            (
                role::PROMPT_ACTIVATION,
                TokenInt8 {
                    prompt: true,
                    decode: false,
                },
            ),
            (
                role::DECODE_ACTIVATION,
                TokenInt8 {
                    prompt: false,
                    decode: true,
                },
            ),
        ] {
            let (planned, answers) =
                resolve_plan(&[request(which, Role::PREFERRED, int8)], Some(&muse))
                    .expect("the 30B");
            assert_eq!(planned.token_int8, want);
            assert_eq!(planned.prompt, PromptPrecision::Exact);
            assert_eq!(planned.decode_activation, DecodeActivation::Exact);
            assert_eq!(
                (answers[0].encoding, answers[0].reason),
                (int8, Role::REASON_HONOURED)
            );
            for shape in [Some(&twelve), None] {
                let why = resolve_plan(&[request(which, Role::REQUIRED, int8)], shape)
                    .expect_err("refused");
                assert!(why.contains(role::name(which).expect("a name")), "{why}");
                let (planned, answers) =
                    resolve_plan(&[request(which, Role::PREFERRED, int8)], shape)
                        .expect("preferred");
                assert_eq!(planned.token_int8, TokenInt8::NONE);
                assert_eq!(
                    (answers[0].encoding, answers[0].reason),
                    (Role::NATIVE, Role::REASON_NOT_IN_MODEL)
                );
            }
        }
    }

    /// **A graph's half storage from a Conv is refused by name here** (the ADR-0050 amendment of 2026-12-04): AMD computes no
    /// `FP16` activation, so a required activation role with the storage word and the Conv it starts at (`[0, 1, 34, 0]`) is refused,
    /// naming the role, and a preferred one answered native.
    ///
    /// **Mutation caught:** a required uncomputed prompt activation run as the exact one.
    #[test]
    fn a_required_half_storage_from_a_conv_is_refused() {
        let fp16 = tenta_core_types::encoding_code::PLAN_FP16;
        let plan = |requirement| {
            [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION]
                .map(|which| Role::request(which, requirement, fp16, [0, 1, 34, 0]))
        };
        let why = resolve_plan(&plan(Role::REQUIRED), None).expect_err("refused");
        assert!(why.contains("prompt-activation"), "{why}");
        let (_, answers) = resolve_plan(&plan(Role::PREFERRED), None).expect("preferred");
        assert!(answers.iter().all(|answer| answer.encoding == Role::NATIVE));
    }
}
