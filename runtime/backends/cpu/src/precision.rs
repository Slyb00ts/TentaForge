// =============================================================================
// File: precision.rs
// Description: The CPU backend's side of ABI 22 group 24 (ADR-0050): what the encoder's matrix products compute (the exact f32 product or Q8-quantised activations against the weights' own codes), a requested plan resolved into one load's choice, and the effective plan of a sealed model.
// Example: let chosen = precision::resolve_plan(&plan)?;
// =============================================================================

//! **What the CPU computes, as plan roles** (ADR-0050 and its amendment of 2026-11-03):
//!
//! - `prompt-activation` and `decode-activation`: the dense encoders (Qwen3, Llama and Gemma
//!   embedders and rerankers) multiply either the exact `f32` activations (`f32`, fixed code 0) or `Q8` blocks (fixed code 9: 256 values to a block for the K-quants, 32 for `Q8_0`) against
//!   the weights' own integer codes. **`NATIVE` is the integer path** where the format has one;
//!   a load's plan alone names the mode (no environment variable is a setting). **The `qwen35-hybrid` decoder takes the integer product for its prompt tokens by default** (owner decision of 2026-11-06; `prompt-activation` `f32` is the opt-out, `--prompt-precision exact`) and its decode tokens and its vocabulary head in the product `decode-activation` names (owner decision of 2026-11-25: `Q8` blocks the integer product, `f32`, `NATIVE` or no entry the exact one; no backend default, the host's plan decides): a token is a prompt token or a decode token by the word that carries it (`prefill_rows` or the other step words; no CPU word carries both), the two modes are independent, and the effective plan states both. The Whisper decoder and the vision tower compute
//!   their own `f32` arithmetic whatever is asked, and say so (the effective plan reports `f32`);
//! - `weight-storage`, `vocabulary-head`, `attention-qk`, `attention-pv`, `kv-cache-key`,
//!   `kv-cache-value` and `recurrent-state`: native only;
//! - `tensor-parallel-exchange`: not a row; one memory has no second device, so a plan naming it is
//!   answered `NATIVE` with reason `SINGLE_DEVICE` (a required one is refused);
//! - `prompt-pass`: not a row;
//! - `pool-accounting` (ABI 50): native with `parameters[0] = 1`, the one-budget accounting
//!   ([`PoolMode::OneBudget`]): a sequence's records are drawn from the workspace's one budget `P`
//!   and the working set prices no slope in the seats. Absent is the accounting of every other pool
//!   kind; any other spelling is refused. A load's plan names it exactly when its workspace's pool
//!   kind is `POOL_ONE_BUDGET` (`encoder_load::set_precision_plan` and the seal refuse either
//!   mismatch, `placement::accounting_is_the_workspaces`). **Since ABI 52 its `parameters[1]` is the
//!   cap on the model's own account of the device's budget** (a model's `@budget`, zero for none;
//!   ADR-0050 amendment of 2026-11-16): echoed as `[1, cap, 0, 0]`, held at the plan and the seal to
//!   the records the model needs to serve one request (`seat_lifecycle::admit_account_cap`) and put
//!   on the account at the seal (`seat_lifecycle::cap_account`). **Since ABI 64 its `parameters[2]` is the room the device
//!   ceiling leaves the load outside `P`** (zero for none stated; ADR-0050 amendment of 2026-11-21): the prepared Q8 tiles,
//!   which the begin sizes at the device's measured room, are cut to it (`encoder_load::cut_prepared_to_the_device_room`),
//!   and it is echoed as `[1, cap, room, 0]`.
//! - `kv-disk-store` (ABI 66, role 21): native with `parameters[0]` the disk bytes, never zero (absent is no tier),
//!   echoed as `[bytes, 0, 0, 0]`. The seal gives the load's key/value pool a store of `bytes / (one block of every
//!   arena)` disk slots and makes the tier's file in the directory group 46 named (`kv_tier`; refused by name without
//!   one). Its stream window is priced at zero: a fill copies a disk slot straight into a card block of the arenas, and
//!   the kernels read card blocks only until their streaming (ADR-0069 B3 step 3).

use crate::encoder_int::Compute;
use crate::placement::PoolMode;
use tenta_core_types::encoding_code::PLAN_FP16 as FP16;
use tenta_device::plugin::repr::{
    PrecisionCapabilityRepr as Row, PrecisionRoleRepr as Role, precision_role as role,
};

/// `f32` (fixed code 0, which the registry spells 66): the exact product.
pub(crate) const F32_ROW_MAJOR: u32 = 0;
/// `gguf-q8-0`, row-major (fixed code 9, which the registry spells 112): `Q8` activation blocks.
pub(crate) use tenta_core_types::encoding_code::PLAN_Q8_BLOCKS as Q8_BLOCKS;

/// `pool-accounting`'s one value (ABI 50): the one-budget accounting.
const ONE_BUDGET: u64 = 1;

/// The rows this backend computes.
#[must_use]
pub(crate) fn capability_rows() -> Vec<Row> {
    vec![
        Row::native(role::WEIGHT_STORAGE),
        Row::native(role::PROMPT_ACTIVATION)
            .with(Q8_BLOCKS)
            .with(F32_ROW_MAJOR),
        Row::native(role::DECODE_ACTIVATION)
            .with(Q8_BLOCKS)
            .with(F32_ROW_MAJOR),
        Row::native(role::VOCABULARY_HEAD),
        Row::native(role::ATTENTION_QK),
        Row::native(role::ATTENTION_PV),
        Row::native(role::KV_CACHE_KEY).with(FP16),
        Row::native(role::KV_CACHE_VALUE).with(FP16),
        Row::native(role::RECURRENT_STATE).with(F32_ROW_MAJOR),
        Row::native(role::POOL_ACCOUNTING).with_parameter(ONE_BUDGET, ONE_BUDGET),
        // the key/value disk tier's bytes (ABI 66, ADR-0069 B3 step 2): any non-zero count; listed since the serving
        // road writes the tier (the served cell of 2026-11-24)
        Row::native(role::KV_DISK_STORE).with_parameter(1, u64::MAX),
    ]
}

/// What a load's plan chose.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EncoderPrecision {
    /// The mode the plan asks the encoder products for (`None`: the backend's own).
    pub(crate) compute: Option<Compute>,
    /// **The mode a hybrid decoder's decode tokens and its vocabulary head run in** (`decode-activation`: `Q8` blocks the
    /// integer product, `f32` or `NATIVE` the exact one; `None` where the plan does not name it, the exact one: no
    /// backend default, the host's plan decides). Only [`resolve_plan_hybrid`] with an integer decode sets it.
    pub(crate) decode_compute: Option<Compute>,
    /// **Whether the plan names the one-budget accounting** (`pool-accounting`, ABI 50).
    pub(crate) one_budget: bool,
    /// **The most bytes the model's own account of the device's budget may hold** (`pool-accounting`'s
    /// `parameters[1]`, ABI 52: the model's `@budget`), zero for none.
    pub(crate) account_cap: u64,
    /// **The most bytes the load may hold on the device outside `P`** (`pool-accounting`'s `parameters[2]`, ABI 64: what the
    /// host's device ceiling leaves it), zero for none stated.
    pub(crate) device_room: u64,
    /// **The bytes the load may keep its key/value blocks in on disk** (`kv-disk-store`, role 21, ABI 66: the tier below
    /// the device, `kv_tier`, made at the seal in the directory group 46 named), zero for no tier.
    pub(crate) disk_bytes: u64,
    /// **Whether the tier's file is sealed** (`kv-disk-store`'s `parameters[1]`, the ADR-0050 amendment of 2026-11-23:
    /// AES-256-GCM under `--nvme-seal on`, none by default).
    pub(crate) disk_sealed: bool,
    /// The answer to each requested entry, in request order.
    pub(crate) answers: Vec<Role>,
}

impl EncoderPrecision {
    /// The accounting the plan prices a working set under: one budget where it names
    /// `pool-accounting`, every other pool kind's where it does not.
    #[must_use]
    pub(crate) const fn pool_mode(&self) -> PoolMode {
        if self.one_budget {
            PoolMode::OneBudget
        } else {
            PoolMode::Seats
        }
    }
}

/// The accounting of a load's plan, `None` (no plan) being every other pool kind's.
#[must_use]
pub(crate) fn pool_mode_of(load: Option<&EncoderPrecision>) -> PoolMode {
    load.map_or(PoolMode::Seats, EncoderPrecision::pool_mode)
}

fn refuse(entry: &Role, why: &str) -> Result<EncoderPrecision, String> {
    Err(format!(
        "the plan requires {} in encoding {} with parameters {:?}, which this backend {why}",
        role::name(entry.role).unwrap_or("an unknown role"),
        entry.encoding,
        entry.parameters
    ))
}

/// **Resolves a plan** (admitted by the host's reader already) into the load's choice and the
/// answer per entry.
///
/// # Errors
///
/// A required entry this backend does not compute.
pub(crate) fn resolve_plan(plan: &[Role]) -> Result<EncoderPrecision, String> {
    let rows = capability_rows();
    let mut asked: Option<Compute> = None;
    let mut one_budget = false;
    let mut account_cap = 0;
    let mut device_room = 0;
    let mut disk_bytes = 0;
    let mut disk_sealed = false;
    let mut answers = Vec::with_capacity(plan.len());
    for entry in plan {
        let answer = match rows.iter().find(|row| row.role == entry.role) {
            // **The accounting** (`pool-accounting`): its one spelling is `NATIVE` with
            // `parameters[0] = 1` and, since ABI 52, `parameters[1]` the cap on the model's own
            // account (zero for none; both sides' `admit_entry` refuse any other before it comes
            // here); any other is refused, whatever the requirement.
            Some(_) if entry.role == role::POOL_ACCOUNTING => {
                if entry.encoding != Role::NATIVE
                    || entry.parameters[0] != ONE_BUDGET
                    || entry.parameters[3] != 0
                {
                    return refuse(
                        entry,
                        "does not compute (the one-budget accounting is NATIVE with parameters [1, cap, room, 0])",
                    );
                }
                one_budget = true;
                account_cap = entry.parameters[1];
                device_room = entry.parameters[2];
                Role::answer(entry, Role::NATIVE, entry.parameters, Role::REASON_HONOURED)
            }
            // **The key/value disk tier** (`kv-disk-store`, ABI 66): its one spelling is `NATIVE` with the disk bytes in
            // `parameters[0]`, never zero, and the seal in `parameters[1]` (none, or AES-256-GCM under `--nvme-seal on`;
            // the ADR-0050 amendment of 2026-11-23). Both sides' `admit_entry` refuse a zero, another encoding, another
            // seal or a third parameter before it comes here; refused here again, whatever the requirement
            Some(_) if entry.role == role::KV_DISK_STORE => {
                if entry.encoding != Role::NATIVE
                    || entry.parameters[0] == 0
                    || !matches!(
                        entry.parameters[1],
                        role::KV_DISK_SEAL_NONE | role::KV_DISK_SEAL_AES_256_GCM
                    )
                    || entry.parameters[2..] != [0; 2]
                {
                    return refuse(
                        entry,
                        "does not keep (the key/value disk store is NATIVE with parameters [bytes, seal, 0, 0], bytes never zero, the seal none or AES-256-GCM)",
                    );
                }
                disk_bytes = entry.parameters[0];
                disk_sealed = entry.parameters[1] == role::KV_DISK_SEAL_AES_256_GCM;
                Role::answer(entry, Role::NATIVE, entry.parameters, Role::REASON_HONOURED)
            }
            None if entry.role == role::TENSOR_PARALLEL_EXCHANGE => {
                if entry.requirement == Role::REQUIRED {
                    return refuse(entry, "does not compute on one device");
                }
                Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_SINGLE_DEVICE)
            }
            None => {
                if entry.requirement == Role::REQUIRED {
                    return refuse(entry, "does not know");
                }
                Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_UNKNOWN_ROLE)
            }
            Some(row) if entry.parameters == [0; 4] && row.computes(entry.encoding) => {
                if matches!(
                    entry.role,
                    role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION
                ) {
                    let mode = match entry.encoding {
                        Q8_BLOCKS => Some(Compute::Int),
                        F32_ROW_MAJOR => Some(Compute::Exact),
                        _ => None,
                    };
                    if let Some(mode) = mode {
                        if asked.is_some_and(|before| before != mode) {
                            return refuse(
                                entry,
                                "computes in one activation format for the prompt and the decode",
                            );
                        }
                        asked = Some(mode);
                    }
                }
                Role::answer(entry, entry.encoding, [0; 4], Role::REASON_HONOURED)
            }
            Some(_) => {
                if entry.requirement == Role::REQUIRED {
                    return refuse(entry, "does not compute");
                }
                Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED)
            }
        };
        answers.push(answer);
    }
    Ok(EncoderPrecision {
        compute: asked,
        decode_compute: None,
        one_budget,
        account_cap,
        device_room,
        disk_bytes,
        disk_sealed,
        answers,
    })
}

/// **How a model family resolves a plan**: one function for the load's word (`set_precision_plan`) and the pricing
/// word (`plan_working_set_bytes`), so a plan the load takes is never refused, or read as another product, while its
/// working set is priced.
///
/// - [`PlanFamily::TwoModes`]: a decoder whose decode is a mode of its own ([`resolve_plan_hybrid`]): the
///   `qwen35-hybrid` decoder (`integer_decode`: either product) and the Whisper decoder (the exact product only). Its
///   `compute` is the prompt's alone.
/// - [`PlanFamily::OneProduct`]: every other load ([`resolve_plan`]): one product for the prompt and the decode;
///   its mode is the plan's alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlanFamily {
    OneProduct,
    TwoModes { integer_decode: bool },
}

impl PlanFamily {
    /// The family of a registered profile kind.
    #[must_use]
    pub(crate) const fn of_kind(kind: tenta_execution_artifact::ResidentProfileKind) -> Self {
        if crate::hybrid_resident::is_hybrid(kind) {
            Self::TwoModes {
                integer_decode: true,
            }
        } else if crate::whisper_resident::is_whisper(kind) {
            Self::TwoModes {
                integer_decode: false,
            }
        } else {
            Self::OneProduct
        }
    }

    /// The family the pricing word reads: the manifest's profile kind where it has one, else the shape's recurrence
    /// (a shape that declares one is the hybrid decoder's; any other is priced as one product, as before).
    #[must_use]
    pub(crate) const fn priced(
        kind: Option<tenta_execution_artifact::ResidentProfileKind>,
        recurrent: bool,
    ) -> Self {
        match kind {
            Some(kind) => Self::of_kind(kind),
            None if recurrent => Self::TwoModes {
                integer_decode: true,
            },
            None => Self::OneProduct,
        }
    }

    /// The family's resolution of `plan`.
    ///
    /// # Errors
    ///
    /// A required entry the family does not compute.
    pub(crate) fn resolve(self, plan: &[Role]) -> Result<EncoderPrecision, String> {
        match self {
            Self::OneProduct => resolve_plan(plan),
            Self::TwoModes { integer_decode } => resolve_plan_hybrid(plan, integer_decode),
        }
    }
}

/// **Resolves a hybrid decoder's plan**: its prompt tokens are computed in either product (the entry of the `prompt-activation` role) and so, where `integer_decode`
/// (the `qwen35-hybrid` decoder; owner decision of 2026-11-25), are its decode tokens and its vocabulary head (the entry of the `decode-activation` role, resolved on
/// its own: the two modes are independent); without it (the Whisper decoder) a decode token is the exact `f32` product only, so a `decode-activation` entry naming
/// `Q8` blocks is refused when required and answered `NATIVE` (not computed) when preferred.
pub(crate) fn resolve_plan_hybrid(
    plan: &[Role],
    integer_decode: bool,
) -> Result<EncoderPrecision, String> {
    let is_decode = |entry: &Role| entry.role == role::DECODE_ACTIVATION;
    let rest: Vec<Role> = plan
        .iter()
        .filter(|entry| !is_decode(entry))
        .copied()
        .collect();
    let mut decode_compute = None;
    let mut decode_answers = Vec::new();
    for entry in plan.iter().filter(|entry| is_decode(entry)) {
        let mode = match entry.encoding {
            Q8_BLOCKS if integer_decode => Some(Compute::Int),
            F32_ROW_MAJOR | Role::NATIVE => Some(Compute::Exact),
            _ => None,
        };
        match mode {
            Some(mode) if entry.parameters == [0; 4] => {
                if decode_compute.is_some_and(|before| before != mode) {
                    return refuse(entry, "computes a decode token in one product");
                }
                decode_compute = Some(mode);
                decode_answers.push(Role::answer(
                    entry,
                    entry.encoding,
                    [0; 4],
                    Role::REASON_HONOURED,
                ));
            }
            _ if entry.requirement == Role::REQUIRED => {
                return refuse(
                    entry,
                    if integer_decode {
                        "computes a decode token in Q8 blocks or the exact f32 product only"
                    } else {
                        "computes a decode token in the exact f32 product only"
                    },
                );
            }
            _ => decode_answers.push(Role::answer(
                entry,
                Role::NATIVE,
                [0; 4],
                Role::REASON_NOT_COMPUTED,
            )),
        }
    }
    let mut chosen = resolve_plan(&rest)?;
    let mut answers = Vec::with_capacity(plan.len());
    let mut resolved = chosen.answers.drain(..);
    let mut decoded = decode_answers.into_iter();
    for entry in plan {
        let next = if is_decode(entry) {
            decoded.next()
        } else {
            resolved.next()
        };
        if let Some(answer) = next {
            answers.push(answer);
        }
    }
    drop(resolved);
    chosen.answers = answers;
    chosen.decode_compute = if integer_decode { decode_compute } else { None };
    Ok(chosen)
}

/// **The effective plan of a sealed hybrid decoder**: the prompt activation in the product its prompt tokens run and the decode activation in the product its decode
/// tokens and its vocabulary head run (`Q8` blocks or `f32`; the Whisper decoder's decode is always `f32`).
#[must_use]
pub(crate) fn effective_hybrid(
    load: Option<&EncoderPrecision>,
    prompt: Compute,
    decode: Compute,
) -> Vec<Role> {
    let encoding = |mode: Compute| {
        if mode == Compute::Int {
            Q8_BLOCKS
        } else {
            F32_ROW_MAJOR
        }
    };
    let mut plan = effective(load, false, Compute::Exact);
    for entry in &mut plan {
        if entry.role == role::PROMPT_ACTIVATION {
            entry.encoding = encoding(prompt);
        } else if entry.role == role::DECODE_ACTIVATION {
            entry.encoding = encoding(decode);
        }
    }
    plan
}

/// **The effective plan of a sealed model**: one entry per capability row, in role order, what the
/// load really computes. `integer` is whether the load's family has an integer product (the dense
/// encoders and the dense decoder); `compute` is the mode it runs in.
#[must_use]
pub(crate) fn effective(
    load: Option<&EncoderPrecision>,
    integer: bool,
    compute: Compute,
) -> Vec<Role> {
    let one_budget = load.is_some_and(|load| load.one_budget);
    let account_cap = load.map_or(0, |load| load.account_cap);
    let device_room = load.map_or(0, |load| load.device_room);
    let disk_bytes = load.map_or(0, |load| load.disk_bytes);
    let disk_seal = if load.is_some_and(|load| load.disk_sealed) {
        role::KV_DISK_SEAL_AES_256_GCM
    } else {
        role::KV_DISK_SEAL_NONE
    };
    capability_rows()
        .iter()
        // `pool-accounting` has no zero (absent is the other accounting): a plan that did not name
        // it has no entry for it
        .filter(|row| row.role != role::POOL_ACCOUNTING || one_budget)
        // nor has `kv-disk-store` (absent is no disk tier)
        .filter(|row| row.role != role::KV_DISK_STORE || disk_bytes > 0)
        .map(|row| {
            let asked = load.and_then(|load| load.answers.iter().find(|a| a.role == row.role));
            let mut entry = Role::request(
                row.role,
                asked.map_or(Role::PREFERRED, |answer| answer.requirement),
                asked.map_or(Role::NATIVE, |answer| answer.encoding),
                // the accounting, the cap the plan put on the model's account (ABI 52) and the device ceiling's room (ABI 64)
                if row.role == role::POOL_ACCOUNTING {
                    [ONE_BUDGET, account_cap, device_room, 0]
                } else if row.role == role::KV_DISK_STORE {
                    [disk_bytes, disk_seal, 0, 0]
                } else {
                    [0; 4]
                },
            );
            entry.reason = asked.map_or(Role::REASON_HONOURED, |answer| answer.reason);
            if matches!(row.role, role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION) {
                entry.encoding = if integer && compute == Compute::Int {
                    Q8_BLOCKS
                } else {
                    // the exact product: a dense encoder in the exact mode, and every other family (their arithmetic is `f32`)
                    F32_ROW_MAJOR
                };
            }
            entry
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(role: u32, requirement: u32, encoding: u32) -> Role {
        Role::request(role, requirement, encoding, [0; 4])
    }

    /// **`kv-disk-store` (role 21, ABI 66) is listed, admitted `NATIVE` with its bytes and its seal and echoed with
    /// both; a zero, another encoding, another seal or a third parameter is refused whatever the requirement**, both at
    /// the host's admission and here.
    ///
    /// **Mutation caught:** the role not listed (the host plans no store under `--nvme`), a zero taken as a store,
    /// the bytes or the seal dropped from the echo (a sealed tier answered as unsealed), a plan without the role
    /// echoing it.
    #[test]
    fn the_kv_disk_store_role_is_its_bytes_and_never_zero() {
        use tenta_device::plugin::groups::GroupFunction;
        use tenta_device::plugin::repr::{admit_effective_plan, admit_precision_plan};
        assert!(
            capability_rows()
                .iter()
                .any(|row| row.role == role::KV_DISK_STORE && row.computes(Role::NATIVE))
        );
        let bytes = 3 << 30;
        let plan = [Role::request(
            role::KV_DISK_STORE,
            Role::REQUIRED,
            Role::NATIVE,
            [bytes, 0, 0, 0],
        )];
        admit_precision_plan(&plan, GroupFunction::SetPrecisionPlan).expect("the host admits it");
        let chosen = resolve_plan_hybrid(&plan, true).expect("a store of bytes");
        assert_eq!(chosen.disk_bytes, bytes);
        assert!(chosen.answers.iter().all(Role::honoured));
        let echoed = effective_hybrid(Some(&chosen), Compute::Int, Compute::Exact);
        admit_effective_plan(&echoed, GroupFunction::GetPrecisionPlan)
            .expect("an echo the host admits");
        let entry = echoed
            .iter()
            .find(|entry| entry.role == role::KV_DISK_STORE)
            .expect("echoed");
        assert_eq!(entry.parameters, [bytes, 0, 0, 0]);
        // the seal (`--nvme-seal on`) is the second parameter, taken and echoed
        let sealed = [Role::request(
            role::KV_DISK_STORE,
            Role::REQUIRED,
            Role::NATIVE,
            [bytes, role::KV_DISK_SEAL_AES_256_GCM, 0, 0],
        )];
        admit_precision_plan(&sealed, GroupFunction::SetPrecisionPlan).expect("the host admits it");
        let chosen = resolve_plan_hybrid(&sealed, true).expect("a sealed store of bytes");
        assert!(chosen.disk_sealed && chosen.disk_bytes == bytes);
        let echoed = effective_hybrid(Some(&chosen), Compute::Int, Compute::Exact);
        admit_effective_plan(&echoed, GroupFunction::GetPrecisionPlan)
            .expect("an echo the host admits");
        assert!(echoed.iter().any(|entry| {
            entry.role == role::KV_DISK_STORE
                && entry.parameters == [bytes, role::KV_DISK_SEAL_AES_256_GCM, 0, 0]
        }));
        for requirement in [Role::REQUIRED, Role::PREFERRED] {
            for (encoding, parameters) in [
                (Role::NATIVE, [0, 0, 0, 0]),
                (Role::NATIVE, [bytes, 2, 0, 0]),
                (Role::NATIVE, [bytes, 0, 1, 0]),
                (F32_ROW_MAJOR, [bytes, 0, 0, 0]),
            ] {
                let plan = [Role::request(
                    role::KV_DISK_STORE,
                    requirement,
                    encoding,
                    parameters,
                )];
                assert!(
                    admit_precision_plan(&plan, GroupFunction::SetPrecisionPlan).is_err()
                        || resolve_plan_hybrid(&plan, true).is_err(),
                    "{encoding} {parameters:?} admitted"
                );
                assert!(
                    resolve_plan_hybrid(&plan, true).is_err(),
                    "{encoding} {parameters:?} resolved"
                );
            }
        }
    }

    #[test]
    fn the_rows_advertise_the_activation_formats() {
        let rows = capability_rows();
        let activation = rows
            .iter()
            .find(|row| row.role == role::PROMPT_ACTIVATION)
            .unwrap();
        assert!(activation.computes(Role::NATIVE));
        assert!(activation.computes(Q8_BLOCKS));
        assert!(activation.computes(F32_ROW_MAJOR));
        for row in &rows {
            row.admit().expect("a row the host admits");
        }
    }

    /// **No environment variable is a setting** (CLAUDE.md, "Naming and settings"): the CPU backend's code outside its
    /// tests reads no environment variable at all (the diagnostic `graph-tuning` build's four, the graph engine's cut
    /// thresholds and its run-time line, are deleted: a threshold is a constant, measured by a build with another
    /// value). Read: every source
    /// file under `src`, its sub-directories too, but the test files (`tests.rs`, `*_tests.rs`); inside a file, every
    /// line outside its test modules (a top-level `mod ...tests... {` to its closing brace). The compute mode's
    /// developer variable is gone (a plan's `prompt-activation` names the mode: `--prompt-precision exact|q8`).
    ///
    /// **Mutations caught (2026-11-26):** an `env::var` read put back in `encoder_int.rs` outside its tests; one put
    /// after a file's test module (`encoder_kernels.rs`); one in a sub-directory (`encoder_int/mm.rs`).
    #[test]
    fn the_backend_reads_no_environment_variable_as_a_setting() {
        fn sources(directory: &std::path::Path, found: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(directory).expect("a source directory") {
                let path = entry.expect("an entry").path();
                if path.is_dir() {
                    sources(&path, found);
                } else if path.extension().is_some_and(|extension| extension == "rs") {
                    found.push(path);
                }
            }
        }
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        sources(&source, &mut files);
        assert!(
            files.iter().any(|path| path.ends_with("encoder_int/mm.rs")),
            "the sub-directories are read"
        );
        let mut reads = Vec::new();
        for path in files {
            let name = path
                .strip_prefix(&source)
                .expect("under src")
                .to_string_lossy()
                .into_owned();
            if name == "tests.rs" || name.ends_with("_tests.rs") || name.ends_with("/tests.rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("a source");
            let mut in_tests = false;
            for line in text.lines() {
                if in_tests {
                    // a top-level module closes at a brace in the first column
                    in_tests = line != "}";
                    continue;
                }
                if (line.starts_with("mod ") || line.starts_with("pub(crate) mod "))
                    && line.contains("tests")
                    && line.ends_with('{')
                {
                    in_tests = true;
                    continue;
                }
                if line.contains("env::var") {
                    let variable = line
                        .split('"')
                        .nth(1)
                        .unwrap_or("(a name that is no literal)")
                        .to_owned();
                    reads.push((name.clone(), variable));
                }
            }
            assert!(!in_tests, "{name}: a test module that does not close");
        }
        reads.sort();
        assert_eq!(reads, Vec::<(String, String)>::new());
    }

    #[test]
    fn a_plan_names_the_activation_format_and_the_answer_is_held_to_it() {
        let plan = [
            ask(role::PROMPT_ACTIVATION, Role::REQUIRED, F32_ROW_MAJOR),
            ask(role::DECODE_ACTIVATION, Role::PREFERRED, F32_ROW_MAJOR),
        ];
        let chosen = resolve_plan(&plan).expect("the exact product is computed");
        assert_eq!(chosen.compute, Some(Compute::Exact));
        assert!(
            chosen
                .answers
                .iter()
                .all(|answer| answer.reason == Role::REASON_HONOURED)
        );
        let mixed = [
            ask(role::PROMPT_ACTIVATION, Role::REQUIRED, F32_ROW_MAJOR),
            ask(role::DECODE_ACTIVATION, Role::REQUIRED, Q8_BLOCKS),
        ];
        assert!(resolve_plan(&mixed).is_err());
    }

    /// **A family resolves a plan one way, for its load and for its pricing** ([`PlanFamily`]): the `qwen35-hybrid`
    /// decoder takes a decode in the other product than its prompt's, either way round, and names its prompt's product
    /// as the load's (what the pricing word charges by); the Whisper decoder takes an exact decode beside its integer
    /// encoder planes and refuses a required integer one; a decoder or an encoder with one product refuses two. The
    /// pricing word reads the family of the manifest's profile, or of a recurrent shape where it is handed none, and
    /// both words resolve through the family.
    ///
    /// **Mutations (run 2026-11-26).** The pricing word back on the one-product resolver; the hybrid's family read as
    /// one product; `compute` taken from the decode entry of a two-mode family: each fails.
    #[test]
    fn a_family_resolves_its_plan_one_way_for_the_load_and_the_pricing() {
        use tenta_execution_artifact::ResidentProfileKind as Kind;
        let hybrid = PlanFamily::of_kind(Kind::Qwen35Hybrid);
        let whisper = PlanFamily::of_kind(Kind::WhisperEncoderDecoder);
        let dense = PlanFamily::of_kind(Kind::DenseNative);
        let encoder = PlanFamily::of_kind(Kind::GemmaEmbedding2);
        assert_eq!(
            hybrid,
            PlanFamily::TwoModes {
                integer_decode: true
            }
        );
        assert_eq!(
            whisper,
            PlanFamily::TwoModes {
                integer_decode: false
            }
        );
        assert_eq!(dense, PlanFamily::OneProduct);
        assert_eq!(encoder, PlanFamily::OneProduct);
        // the pricing word's reading: the manifest's kind, else the shape's recurrence
        assert_eq!(PlanFamily::priced(Some(Kind::Qwen35Hybrid), false), hybrid);
        assert_eq!(PlanFamily::priced(Some(Kind::DenseNative), true), dense);
        assert_eq!(PlanFamily::priced(None, true), hybrid);
        assert_eq!(PlanFamily::priced(None, false), encoder);
        // two modes: a decode in the other product is taken, and the load's product is the prompt's
        let exact_prompt_integer_decode = [
            ask(role::PROMPT_ACTIVATION, Role::REQUIRED, F32_ROW_MAJOR),
            ask(role::DECODE_ACTIVATION, Role::REQUIRED, Q8_BLOCKS),
        ];
        let integer_prompt_exact_decode = [
            ask(role::PROMPT_ACTIVATION, Role::REQUIRED, Q8_BLOCKS),
            ask(role::DECODE_ACTIVATION, Role::REQUIRED, F32_ROW_MAJOR),
        ];
        let chosen = hybrid
            .resolve(&exact_prompt_integer_decode)
            .expect("two modes");
        assert_eq!(
            (chosen.compute, chosen.decode_compute),
            (Some(Compute::Exact), Some(Compute::Int))
        );
        let chosen = hybrid
            .resolve(&integer_prompt_exact_decode)
            .expect("two modes");
        assert_eq!(
            (chosen.compute, chosen.decode_compute),
            (Some(Compute::Int), Some(Compute::Exact))
        );
        // the default plan with an integer decode asked: the prompt's product stays the backend's own
        let default_integer_decode = [
            ask(role::PROMPT_ACTIVATION, Role::PREFERRED, Role::NATIVE),
            ask(role::DECODE_ACTIVATION, Role::REQUIRED, Q8_BLOCKS),
        ];
        let chosen = hybrid
            .resolve(&default_integer_decode)
            .expect("the integer decode");
        assert_eq!(
            (chosen.compute, chosen.decode_compute),
            (None, Some(Compute::Int))
        );
        // Whisper: its encoder's product is the prompt's, whatever its exact decode is named
        let chosen = whisper
            .resolve(&integer_prompt_exact_decode)
            .expect("Whisper");
        assert_eq!(
            (chosen.compute, chosen.decode_compute),
            (Some(Compute::Int), None)
        );
        assert!(whisper.resolve(&exact_prompt_integer_decode).is_err());
        // one product: two required modes are refused
        for family in [dense, encoder] {
            assert!(family.resolve(&exact_prompt_integer_decode).is_err());
            assert!(family.resolve(&integer_prompt_exact_decode).is_err());
        }
        // both words go through the family
        let squeeze = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ");
        let pricing = squeeze(include_str!("plugin.rs"));
        assert!(pricing.contains(
            "let family = crate::precision::PlanFamily::priced( manifest .as_ref() \
             .and_then(crate::encoder_load::manifest_profile_kind), shape.recurrence_present == 1, ); let (mode, \
             compute, disk_bytes) = match family.resolve(&plan) {"
        ));
        assert!(!pricing.contains("precision::resolve_plan("));
        let load = squeeze(include_str!("encoder_load.rs"));
        assert!(load.contains(
            "let family = family.map_or( crate::precision::PlanFamily::OneProduct, \
             crate::precision::PlanFamily::of_kind, );"
        ));
        assert!(!load.contains("precision::resolve_plan("));
        assert!(load.contains(
            "let chosen = family .resolve(plan) .map_err(CpuResidentError::unsupported)?;"
        ));
        assert!(!load.contains("precision::resolve_plan_hybrid("));
    }

    #[test]
    fn a_required_role_the_backend_does_not_compute_is_refused_and_a_preferred_one_is_answered() {
        let required = [ask(role::KV_CACHE_KEY, Role::REQUIRED, 72)];
        assert!(resolve_plan(&required).is_err());
        let preferred = [ask(role::KV_CACHE_KEY, Role::PREFERRED, 72)];
        let chosen = resolve_plan(&preferred).expect("a preference is not a requirement");
        assert_eq!(chosen.answers[0].encoding, Role::NATIVE);
        assert_eq!(chosen.answers[0].reason, Role::REASON_NOT_COMPUTED);
        let exchange = [ask(role::TENSOR_PARALLEL_EXCHANGE, Role::PREFERRED, 72)];
        let chosen = resolve_plan(&exchange).unwrap();
        assert_eq!(chosen.answers[0].reason, Role::REASON_SINGLE_DEVICE);
    }

    #[test]
    fn the_effective_plan_reports_what_the_load_computes() {
        let int = effective(None, true, Compute::Int);
        let activation = int
            .iter()
            .find(|e| e.role == role::PROMPT_ACTIVATION)
            .unwrap();
        assert_eq!(activation.encoding, Q8_BLOCKS);
        let exact = effective(None, true, Compute::Exact);
        let activation = exact
            .iter()
            .find(|e| e.role == role::DECODE_ACTIVATION)
            .unwrap();
        assert_eq!(activation.encoding, F32_ROW_MAJOR);
        let hybrid = effective(None, false, Compute::Int);
        assert!(
            hybrid
                .iter()
                .filter(|e| matches!(e.role, role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION))
                .all(|e| e.encoding == F32_ROW_MAJOR),
            "a model without an integer product computes in f32"
        );
    }

    /// The dense decoder's mode is its plan's alone, and its effective plan states Q8 or `f32` as the load computes.
    #[test]
    fn the_decoders_mode_is_its_plans_alone() {
        let q8 = [ask(role::DECODE_ACTIVATION, Role::PREFERRED, Q8_BLOCKS)];
        let chosen = resolve_plan(&q8).expect("Q8 is computed");
        assert_eq!(chosen.compute, Some(Compute::Int));
        assert_eq!(chosen.answers[0].reason, Role::REASON_HONOURED);
        let none = resolve_plan(&[]).expect("no entry");
        assert_eq!(none.compute, None);
        for (compute, expected) in [(Compute::Int, Q8_BLOCKS), (Compute::Exact, F32_ROW_MAJOR)] {
            let plan = effective(Some(&chosen), true, compute);
            let activation = plan
                .iter()
                .find(|entry| entry.role == role::DECODE_ACTIVATION)
                .unwrap();
            assert_eq!(activation.encoding, expected);
        }
    }

    /// **A hybrid decoder's plan** (owner decisions of 2026-11-06 and 2026-11-25): the prompt entry picks the product of its prompt tokens (`Q8` blocks or `f32`; no
    /// entry leaves the load's default) and the decode entry, resolved on its own, the product of its decode tokens and its head (`Q8` blocks, `f32` or `NATIVE`, the
    /// last two the exact one; no entry is the exact one: `None`, no backend default); the two are independent, both orders. The Whisper decoder (`integer_decode`
    /// false) refuses a required integer decode and answers a preferred one `NATIVE`, not computed. The effective plan states each road's product.
    ///
    /// **Mutation caught:** the decode entry folded into the prompt's (a prompt `Q8` with a decode `f32` refused, or one turning the other), `NATIVE` read as the
    /// integer product, the Whisper decoder given the integer decode, the decode's echo left `f32`.
    #[test]
    fn a_hybrids_prompt_and_decode_pick_their_products_independently() {
        let q8 = [ask(role::PROMPT_ACTIVATION, Role::REQUIRED, Q8_BLOCKS)];
        let chosen = resolve_plan_hybrid(&q8, true).expect("Q8");
        assert_eq!(
            (chosen.compute, chosen.decode_compute),
            (Some(Compute::Int), None)
        );
        let f32_plan = [ask(role::PROMPT_ACTIVATION, Role::REQUIRED, F32_ROW_MAJOR)];
        assert_eq!(
            resolve_plan_hybrid(&f32_plan, true).expect("f32").compute,
            Some(Compute::Exact)
        );
        let none = resolve_plan_hybrid(&[], true).expect("none");
        assert_eq!((none.compute, none.decode_compute), (None, None));
        // every pair of the two entries, each honoured as asked and neither reaching the other
        for (prompt, prompt_mode) in [(Q8_BLOCKS, Compute::Int), (F32_ROW_MAJOR, Compute::Exact)] {
            for (decode, decode_mode) in [
                (Q8_BLOCKS, Compute::Int),
                (F32_ROW_MAJOR, Compute::Exact),
                (Role::NATIVE, Compute::Exact),
            ] {
                for requirement in [Role::REQUIRED, Role::PREFERRED] {
                    let plan = [
                        ask(role::DECODE_ACTIVATION, requirement, decode),
                        ask(role::PROMPT_ACTIVATION, requirement, prompt),
                    ];
                    let chosen = resolve_plan_hybrid(&plan, true).expect("both");
                    assert_eq!(chosen.compute, Some(prompt_mode), "{prompt} {decode}");
                    assert_eq!(
                        chosen.decode_compute,
                        Some(decode_mode),
                        "{prompt} {decode}"
                    );
                    assert_eq!(chosen.answers.len(), 2);
                    assert_eq!(chosen.answers[0].role, role::DECODE_ACTIVATION);
                    assert_eq!(chosen.answers[0].encoding, decode);
                    assert_eq!(chosen.answers[0].reason, Role::REASON_HONOURED);
                    assert_eq!(chosen.answers[1].encoding, prompt);
                }
            }
        }
        // a decode entry alone does not turn the prompt integer, nor a prompt entry the decode
        let alone = [ask(role::DECODE_ACTIVATION, Role::PREFERRED, Q8_BLOCKS)];
        let chosen = resolve_plan_hybrid(&alone, true).expect("alone");
        assert_eq!(
            (chosen.compute, chosen.decode_compute),
            (None, Some(Compute::Int))
        );
        // an encoding the decode does not compute: refused when required, not computed when preferred
        let fp16 = [ask(role::DECODE_ACTIVATION, Role::REQUIRED, FP16)];
        assert!(resolve_plan_hybrid(&fp16, true).is_err());
        let fp16 = [ask(role::DECODE_ACTIVATION, Role::PREFERRED, FP16)];
        let chosen = resolve_plan_hybrid(&fp16, true).expect("preferred");
        assert_eq!(chosen.decode_compute, None);
        assert_eq!(chosen.answers[0].reason, Role::REASON_NOT_COMPUTED);
        // the Whisper decoder: an integer decode is not computed
        let both = [
            ask(role::PROMPT_ACTIVATION, Role::PREFERRED, Q8_BLOCKS),
            ask(role::DECODE_ACTIVATION, Role::PREFERRED, Q8_BLOCKS),
        ];
        let chosen = resolve_plan_hybrid(&both, false).expect("a preference");
        assert_eq!(
            (chosen.compute, chosen.decode_compute),
            (Some(Compute::Int), None)
        );
        assert_eq!(chosen.answers[0].reason, Role::REASON_HONOURED);
        assert_eq!(chosen.answers[1].encoding, Role::NATIVE);
        assert_eq!(chosen.answers[1].reason, Role::REASON_NOT_COMPUTED);
        let required = [ask(role::DECODE_ACTIVATION, Role::REQUIRED, Q8_BLOCKS)];
        assert!(resolve_plan_hybrid(&required, false).is_err());
        // the echo: each road's product
        for prompt in [Compute::Int, Compute::Exact] {
            for decode in [Compute::Int, Compute::Exact] {
                let plan = effective_hybrid(None, prompt, decode);
                let of = |wanted| plan.iter().find(|entry| entry.role == wanted).unwrap();
                let encoding = |mode| {
                    if mode == Compute::Int {
                        Q8_BLOCKS
                    } else {
                        F32_ROW_MAJOR
                    }
                };
                assert_eq!(of(role::PROMPT_ACTIVATION).encoding, encoding(prompt));
                assert_eq!(of(role::DECODE_ACTIVATION).encoding, encoding(decode));
            }
        }
    }

    /// **The `pool-accounting` role names the one-budget accounting** (ABI 50, ADR-0050 amendment of
    /// 2026-11-14): its row is native with parameter 1..1 and the host admits every row; the one
    /// spelling (REQUIRED, `NATIVE`, `[1, 0, 0, 0]`) is honoured and echoed by every resolution and
    /// makes the load's accounting one budget; any other spelling is refused, even a preferred one;
    /// the effective plan names the role exactly where the plan did, every answer and plan admitted
    /// by the host's own readers.
    ///
    /// **Mutation caught:** the row dropped or given another range, the echo answered `[0; 4]`, a
    /// wrong spelling answered native, or the effective plan naming the role for a plan without it
    /// (the host's `admit_effective_plan` refuses a zero).
    #[test]
    fn the_pool_accounting_role_names_the_one_budget_accounting() {
        use tenta_device::plugin::GroupFunction;
        use tenta_device::plugin::repr::{
            admit_effective_plan, admit_precision_answer, admit_precision_capabilities,
            admit_precision_plan,
        };
        let rows = capability_rows();
        admit_precision_capabilities(&rows).expect("rows the host admits");
        let row = rows
            .iter()
            .find(|row| row.role == role::POOL_ACCOUNTING)
            .expect("the accounting's row");
        assert!(row.computes(Role::NATIVE));
        assert_eq!((row.parameter_min, row.parameter_max), (1, 1));
        let accounting = Role::request(
            role::POOL_ACCOUNTING,
            Role::REQUIRED,
            Role::NATIVE,
            [1, 0, 0, 0],
        );
        let plan = [
            ask(role::PROMPT_ACTIVATION, Role::PREFERRED, F32_ROW_MAJOR),
            accounting,
        ];
        admit_precision_plan(&plan, GroupFunction::SetPrecisionPlan).expect("the host's plan");
        for planned in [
            resolve_plan(&plan),
            resolve_plan(&plan),
            resolve_plan_hybrid(&plan, true),
        ] {
            let planned = planned.expect("the one-budget accounting");
            assert!(planned.one_budget);
            assert_eq!(planned.pool_mode(), PoolMode::OneBudget);
            admit_precision_answer(&plan, &planned.answers, GroupFunction::SetPrecisionPlan)
                .expect("an answer the host admits");
            assert_eq!(
                (
                    planned.answers[1].encoding,
                    planned.answers[1].parameters,
                    planned.answers[1].reason
                ),
                (Role::NATIVE, [1, 0, 0, 0], Role::REASON_HONOURED)
            );
            for effective in [
                effective(Some(&planned), true, Compute::Int),
                effective_hybrid(Some(&planned), Compute::Int, Compute::Exact),
            ] {
                admit_effective_plan(&effective, GroupFunction::GetPrecisionPlan)
                    .expect("an effective plan the host admits");
                let entry = effective
                    .iter()
                    .find(|entry| entry.role == role::POOL_ACCOUNTING)
                    .expect("the accounting's entry");
                assert_eq!(
                    (entry.requirement, entry.encoding, entry.parameters),
                    (Role::REQUIRED, Role::NATIVE, [1, 0, 0, 0])
                );
            }
        }
        let other = resolve_plan(&plan[..1]).expect("no accounting");
        assert!(!other.one_budget);
        assert_eq!(other.pool_mode(), PoolMode::Seats);
        assert_eq!(pool_mode_of(None), PoolMode::Seats);
        assert_eq!(pool_mode_of(Some(&other)), PoolMode::Seats);
        for effective in [
            effective(Some(&other), true, Compute::Int),
            effective(None, false, Compute::Exact),
            effective_hybrid(None, Compute::Int, Compute::Exact),
        ] {
            admit_effective_plan(&effective, GroupFunction::GetPrecisionPlan)
                .expect("an effective plan the host admits");
            assert!(
                effective
                    .iter()
                    .all(|entry| entry.role != role::POOL_ACCOUNTING),
                "no entry for an accounting the plan did not name"
            );
            // nor for a disk store it did not name
            assert!(
                effective
                    .iter()
                    .all(|entry| entry.role != role::KV_DISK_STORE)
            );
            assert_eq!(effective.len(), capability_rows().len() - 2);
        }
        // every other spelling is refused, whatever the requirement
        for (requirement, encoding, parameters) in [
            (Role::REQUIRED, Role::NATIVE, [0, 0, 0, 0]),
            (Role::REQUIRED, Role::NATIVE, [2, 0, 0, 0]),
            (Role::REQUIRED, Role::NATIVE, [1, 0, 7, 1]),
            (Role::REQUIRED, Role::NATIVE, [1, 1 << 30, 0, 1]),
            (Role::REQUIRED, F32_ROW_MAJOR, [1, 0, 0, 0]),
            (Role::PREFERRED, Role::NATIVE, [0, 0, 0, 0]),
        ] {
            let wrong = [Role::request(
                role::POOL_ACCOUNTING,
                requirement,
                encoding,
                parameters,
            )];
            assert!(resolve_plan(&wrong).is_err(), "{parameters:?} {encoding}");
            assert!(resolve_plan_hybrid(&wrong, true).is_err(), "{parameters:?}");
        }
    }

    /// **The accounting takes the device ceiling's room and echoes it** (ABI 64, `parameters[2]`, ADR-0050 amendment of
    /// 2026-11-21), on every resolution; a fourth parameter is refused; and the prepared tiles' room is what that room leaves
    /// beside the rest of the load, unbounded where it states none.
    ///
    /// **Mutation (run).** Leave the room untaken, echo `[1, cap, 0, 0]`, or bound the tiles with no room stated: a row moves.
    #[test]
    fn the_accounting_takes_the_device_room_and_echoes_it() {
        let (cap, room) = (6_u64 << 30, 8_u64 << 30);
        let plan = [Role::request(
            role::POOL_ACCOUNTING,
            Role::REQUIRED,
            Role::NATIVE,
            [1, cap, room, 0],
        )];
        for planned in [
            resolve_plan(&plan),
            resolve_plan(&plan),
            resolve_plan_hybrid(&plan, true),
        ] {
            let planned = planned.expect("the plan resolves");
            assert_eq!((planned.account_cap, planned.device_room), (cap, room));
            let effective = effective(Some(&planned), true, Compute::Exact);
            let entry = effective
                .iter()
                .find(|entry| entry.role == role::POOL_ACCOUNTING)
                .expect("the accounting's entry");
            assert_eq!(entry.parameters, [1, cap, room, 0]);
        }
        let past = [Role::request(
            role::POOL_ACCOUNTING,
            Role::REQUIRED,
            Role::NATIVE,
            [1, cap, room, 1],
        )];
        assert!(
            resolve_plan(&past).is_err(),
            "a fourth parameter is refused"
        );
        assert_eq!(
            crate::encoder_load::prepared_room_beside(0, 1 << 30),
            u64::MAX
        );
        assert_eq!(
            crate::encoder_load::prepared_room_beside(room, 3 << 30),
            5 << 30
        );
        assert_eq!(crate::encoder_load::prepared_room_beside(room, 9 << 30), 0);
    }

    /// **A model's `@budget` caps its own account** (ABI 52, ADR-0050 amendment of 2026-11-16): `pool-accounting`'s
    /// `parameters[1]` is taken by every resolution as the load's cap and echoed as `[1, cap, 0, 0]` in its answer and in
    /// every effective plan, each admitted by the host's own readers; `[1, 0, 0, 0]` is no cap (zero) and echoes zero; a
    /// word past the cap is refused, whatever the requirement.
    ///
    /// **Mutation caught:** the cap not taken (zero), the echo answered without it (`[1, 0, 0, 0]`), or a parameter past
    /// the cap admitted.
    #[test]
    fn the_accounting_takes_a_models_cap_and_echoes_it() {
        use tenta_device::plugin::GroupFunction;
        use tenta_device::plugin::repr::{
            admit_effective_plan, admit_precision_answer, admit_precision_plan,
        };
        let cap = 6_u64 << 30;
        for (asked, expected) in [(cap, cap), (0, 0)] {
            let plan = [Role::request(
                role::POOL_ACCOUNTING,
                Role::REQUIRED,
                Role::NATIVE,
                [1, asked, 0, 0],
            )];
            admit_precision_plan(&plan, GroupFunction::SetPrecisionPlan).expect("the host's plan");
            for planned in [
                resolve_plan(&plan),
                resolve_plan(&plan),
                resolve_plan_hybrid(&plan, true),
            ] {
                let planned = planned.expect("a capped account");
                assert!(planned.one_budget);
                assert_eq!(planned.account_cap, expected);
                admit_precision_answer(&plan, &planned.answers, GroupFunction::SetPrecisionPlan)
                    .expect("an answer the host admits");
                assert_eq!(planned.answers[0].parameters, [1, expected, 0, 0]);
                for effective in [
                    effective(Some(&planned), true, Compute::Int),
                    effective(Some(&planned), true, Compute::Exact),
                    effective_hybrid(Some(&planned), Compute::Int, Compute::Exact),
                ] {
                    admit_effective_plan(&effective, GroupFunction::GetPrecisionPlan)
                        .expect("an effective plan the host admits");
                    let entry = effective
                        .iter()
                        .find(|entry| entry.role == role::POOL_ACCOUNTING)
                        .expect("the accounting's entry");
                    assert_eq!(entry.parameters, [1, expected, 0, 0]);
                }
            }
        }
        for parameters in [[1, cap, 1, 1], [1, cap, 0, 1]] {
            let wrong = [Role::request(
                role::POOL_ACCOUNTING,
                Role::PREFERRED,
                Role::NATIVE,
                parameters,
            )];
            assert!(resolve_plan(&wrong).is_err(), "{parameters:?}");
            assert!(resolve_plan_hybrid(&wrong, true).is_err(), "{parameters:?}");
        }
    }

    /// **`--prompt-precision w8a8` is refused by name here** (the Apple GPU's W8A8 prompt product, a required `int8` prompt
    /// activation): the CPU's prompt-activation row does not advertise `int8`, so every resolution refuses the required entry.
    ///
    /// **Mutation caught:** `int8` added to the row, or a required uncomputed activation answered native.
    #[test]
    fn a_required_int8_prompt_activation_is_refused() {
        let int8 = tenta_core_types::encoding_code::PLAN_INT8;
        let rows = capability_rows();
        assert!(rows.iter().all(|row| !row.computes(int8)));
        let plan = [ask(role::PROMPT_ACTIVATION, Role::REQUIRED, int8)];
        for refused in [
            resolve_plan(&plan),
            resolve_plan(&plan),
            resolve_plan_hybrid(&plan, true),
        ] {
            let why = refused.expect_err("refused");
            assert!(why.contains("prompt-activation"), "{why}");
        }
    }

    /// **A graph's half storage from a Conv is refused by name here** (the ADR-0050 amendment of 2026-12-04): the CPU computes no
    /// `FP16` activation, so a required activation role with the storage word and the Conv it starts at (`[0, 1, 34, 0]`) is refused
    /// on every resolution, naming an activation role and the parameters.
    ///
    /// **Mutation caught:** an activation role's parameters ignored, or a required uncomputed activation answered native.
    #[test]
    fn a_required_half_storage_from_a_conv_is_refused() {
        let fp16 = tenta_core_types::encoding_code::PLAN_FP16;
        let plan = [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION]
            .map(|which| Role::request(which, Role::REQUIRED, fp16, [0, 1, 34, 0]));
        for refused in [resolve_plan(&plan), resolve_plan_hybrid(&plan, true)] {
            let why = refused.expect_err("refused");
            assert!(
                (why.contains("prompt-activation") || why.contains("decode-activation"))
                    && why.contains("[0, 1, 34, 0]"),
                "{why}"
            );
        }
    }
}
