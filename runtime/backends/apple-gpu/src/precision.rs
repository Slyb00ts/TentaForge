// =============================================================================
// File: precision.rs
// Description: This backend's side of ABI 22 group 24 (ADR-0050): the precision roles the Metal
//              engines compute, a requested plan resolved into one model's cache format and
//              prompt pass, and the effective plan of a sealed model.
// Example: let (planned, answers) = precision::resolve_plan(&plan, Some(&shape))?;
// =============================================================================

//! **What the Metal engines compute, as plan roles** (ADR-0050, "Backends"):
//!
//! - `kv-cache-key` and `kv-cache-value`: native, FP16 or FP8 E4M3, **as a pair** (fp16 beside
//!   fp16, or fp8-e4m3 beside fp8-e4m3: one byte a value under an `f32` scale a position and key
//!   head, [`crate::shape::KvCacheFormat::Fp8`]). The dense and the hybrid engine hold both;
//! - `prompt-pass`: the rows one prompt pass is cut for, a whole number of blocks from one block to
//!   [`METAL_PROMPT_PASS`];
//! - `recurrent-state`: native (the state is `f32`);
//! - `prompt-activation`: native, or `int8` (registry row-major code [`INT8`]) **as an operator's
//!   required entry** (`--prompt-precision w8a8`, owner decision of 2026-11-09): the W8A8 prompt
//!   product of `hybrid::i8` — a prompt chunk's Q4_0, Q4_K, Q6_K and MLX affine products (the feed-forward's down
//!   projection excepted) on activations quantised to int8 a 32-column block at a time against the weights' own
//!   codes under their own block scales, on the matrix units (ADR-0050 amendment of 2026-12-07). Not exact: an
//!   opt-in, and a model's default only where the host's table lists its layout (none does). The
//!   hybrid and the dense decoders compute it, Gemma 4's program of the dense engine too; an encoder is refused here,
//!   and a model whose
//!   engine finds no plane to take it, a device whose probe found no matrix units, or a dense
//!   run whose layers stream is refused by name when its engine is cut. A preferred `int8` entry
//!   is honoured on a Gemma 4 decoder (the host sends one only for a layout its table lists); the cut computes the
//!   half product where the engine cannot run it, says so on stderr, and the effective plan answers it `not-computed`.
//!   Elsewhere a preferred entry is answered native (`not-computed`);
//!   **Within Muse Glimmer (profile kind 18) `int8` is the per-token INT8 road** (`tenta_quant::token_int8`, the owner's
//!   default of 2026-12-19, ADR-0050 amendment of 2026-12-19), never the W8A8 product: every product of the layers and
//!   the head on each token's int8 codes under one `f16` scale, beside a preferred `int8` `decode-activation` entry. The
//!   dense engine runs it for every pass or none: one of the two asked alone runs the exact products, says so on stderr
//!   and is answered `not-computed`;
//!   **`q8` is NemoChonk Nano's prompt on the matrix units** (`crate::nano::on_device`, ADR-0050 amendment of 2026-12-27
//!   for the Apple GPU): its `Q8_0` trunk over INT8 rows of one scale each, every other matrix on FP16 rows, where the
//!   units read every matrix of the file it names; a file they do not read, and every other model, answers a preferred
//!   entry `not-computed` and refuses a required one;
//!   **`fp16` with `parameters[0] = 1` is the same prompt over NemoChonk Nano's original safetensors release** (ADR-0050
//!   amendment of 2027-01-01): every matrix on FP16 rows, the BF16 and MXFP4 weights as released. Of a GGUF, and of every
//!   other model, a preferred entry is answered `not-computed` and a required one refused, and so is `q8` of the release;
//! - `decode-activation`: native, or `int8` preferred on a Muse Glimmer load (the per-token road above); a required one
//!   is refused; **`int16` is NemoChonk Nano's** (`crate::nano::coded`, ADR-0050 amendment of 2026-12-23 on its 16-bit
//!   decode), in the passes its prompt on the matrix units is cut with, over the matrices of the types they are faster in
//!   (`crate::nano_price::coded_type`); for a file with none, and anywhere else, a preferred entry is answered
//!   `not-computed` and a required one refused;
//! - `weight-storage`, `vocabulary-head`, `attention-qk` and `attention-pv`:
//!   native only. The Metal kernels read the quantized weights in the manifest's own formats
//!   against `f32` or half activations; there is no W4A8 product, no MXFP4 head and no FP8 prompt
//!   attention to ask for;
//! - `pool-accounting` (ABI 50): native with `parameters[0] = 1`, the one-budget accounting
//!   ([`PoolMode::OneBudget`]): a sequence's records are drawn from the pool's one budget and the
//!   working set prices no slope in the seats but the tables an id holds. Absent is the accounting of
//!   every other pool kind. A load's plan names it exactly when its workspace's pool kind is
//!   `POOL_ONE_BUDGET` (`executor::AppleBackend::set_precision_plan` refuses either mismatch);
//! - `kv-disk-store` (ABI 66, ADR-0050 amendment of 2026-11-22): native with `parameters[0]` the disk bytes the load
//!   may keep a sequence's key/value blocks in below the device, never zero (absent is no disk tier), echoed as asked
//!   in the answer and the effective plan; the files are made in the directory group 46 set on the load. Any other
//!   spelling is refused. The tier itself is not built yet (ADR-0069 B3, commits 2 and 3);
//! - `lone-decode-row` (role 23, the owner's exception of 2026-12-05, ADR-0050 amendment of 2026-12-05): native, no
//!   parameter. Where the plan names it, a pass of one decode row runs its `Q4_0` products in that row's own `f32` order
//!   (`vec_decode_q40_lone_row`) on the dense engine (Gemma 4 and the Llama-family program); a pass of two or more rows,
//!   a verify and a prompt chunk keep the tile every row of a batch shares. Absent (`--decode-precision exact`) is the
//!   tile for every row. The hybrid engine, an encoder and a side model answer it honoured and run no `Q4_0` decode
//!   product it would change;
//! - `tensor-parallel-exchange`: not a row. One memory has no second device to exchange with, so a
//!   plan naming it is answered `NATIVE` with reason `SINGLE_DEVICE` (a required one is refused).
//!
//! The plan is the only road to the cache pair: INT4 keys are not computed (the developer road
//! was deleted 2026-11-09).

use crate::nano_price::{NanoSource, UnitRows};
use crate::placement::{CacheKind, METAL_BLOCK_POSITIONS, METAL_PROMPT_PASS, PoolMode};
use tenta_core_types::encoding_code::{
    PLAN_BF16 as BF16, PLAN_FP8_E4M3 as FP8_E4M3, PLAN_FP16 as FP16, PLAN_INT8 as INT8,
    PLAN_INT16 as INT16, PLAN_Q8_BLOCKS,
};
use tenta_device::plugin::repr::{
    ModelShapeRepr, PrecisionCapabilityRepr as Row, PrecisionRoleRepr as Role,
    precision_role as role,
};

/// Fixed code 0: `f32`.
const STATE_F32: u32 = 0;

/// `pool-accounting`'s one value (ABI 50): the one-budget accounting.
const ONE_BUDGET: u64 = 1;

/// **The capability rows this backend answers** (ADR-0050 decision 2), roles in increasing order.
#[must_use]
pub(crate) fn capability_rows() -> Vec<Row> {
    vec![
        Row::native(role::WEIGHT_STORAGE),
        Row::native(role::PROMPT_ACTIVATION)
            .with(INT8)
            .with(BF16)
            .with(FP16)
            .with(PLAN_Q8_BLOCKS),
        // Muse Glimmer's per-token INT8 road in its steps and verifies (ADR-0050 amendment of 2026-12-19), and NemoChonk
        // Nano's 16-bit codes (amendment of 2026-12-23)
        Row::native(role::DECODE_ACTIVATION).with(INT8).with(INT16),
        Row::native(role::VOCABULARY_HEAD),
        Row::native(role::ATTENTION_QK),
        Row::native(role::ATTENTION_PV),
        Row::native(role::KV_CACHE_KEY).with(FP16).with(FP8_E4M3),
        Row::native(role::KV_CACHE_VALUE).with(FP16).with(FP8_E4M3),
        Row::native(role::RECURRENT_STATE).with(STATE_F32),
        Row::native(role::PROMPT_PASS).with_parameter(METAL_BLOCK_POSITIONS, METAL_PROMPT_PASS),
        // `verify-lanes` (ADR-0050 amendment of 2026-10-28): the seats a Metal Stream program engine verifies at once (each
        // verify's checkpoint and replay rows records of the pool, TF-P02-140), answered in the effective plan alone, so
        // the host verifies a side-reading model's seats there; no plan sizes them
        Row::native(role::VERIFY_LANES),
        Row::native(role::POOL_ACCOUNTING).with_parameter(ONE_BUDGET, ONE_BUDGET),
        // `kv-disk-store` (role 21, ADR-0069 B3): every step family that binds the pool's blocks reads a seat on disk
        // through the stream window (the dense and hybrid passes: step, prompt, verify_batch); a model whose seats rewind
        // holds it too, its steps asking the shared write word first (ADR-0069's amendment of 2026-11-25)
        Row::native(role::KV_DISK_STORE),
        // `lone-decode-row` (role 23): a pass of one decode row in its own order, the dense engine's `Q4_0` products
        Row::native(role::LONE_DECODE_ROW),
    ]
}

/// **The prompt product a cut engine runs**, as its effective plan answers `prompt-activation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(all(target_os = "macos", feature = "apple-gpu")), allow(dead_code))]
pub(crate) enum PromptProduct {
    /// The engine's native product (exact for every engine but the Stream program's bf16 default).
    Native,
    /// The W8A8 product (`--prompt-precision w8a8`, or a Gemma 4 decoder's default).
    Int8,
    /// The Stream program's prompt expert tiles on bf16 operands (its default; `--prompt-precision exact` is `Native`).
    Bf16,
    /// NemoChonk Nano's prompt on the matrix units, its rows what the plan's word says ([`UnitRows`]), and whether its decode
    /// rows are 16-bit codes.
    Units { codes: bool },
}

impl UnitRows {
    /// The word `entry` asks, where it asks one in its one spelling.
    fn asked(entry: &Role) -> Option<Self> {
        match (entry.encoding, entry.parameters) {
            (PLAN_Q8_BLOCKS, [0, 0, 0, 0]) => Some(Self::Q8),
            // one binary16 term an operand
            (FP16, [1, 0, 0, 0]) => Some(Self::Half),
            _ => None,
        }
    }

    const fn encoding(self) -> u32 {
        match self {
            Self::Q8 => PLAN_Q8_BLOCKS,
            Self::Half => FP16,
        }
    }
}

/// **What a plan chose for one model**: the cache its engine is cut in and the rows of a prompt
/// pass, and the answer to each entry the host named, in the host's order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LoadPrecision {
    /// The format the plan asked the pool's caches be cut in, the one the engine's pool is cut in.
    pub(crate) cache: CacheKind,
    /// The rows of a prompt pass the plan named; `None` is the workspace policy's own cut.
    pub(crate) pass: Option<u64>,
    /// **The widest prompt word a seat is offered** (`prompt-pass` `parameters[2]`, ADR-0050 amendment of 2026-12-08):
    /// a word of [`crate::stream_program::STREAM_WIDE_PASS_WORDS`] wider than the pass, the Stream program's alone (the
    /// load refuses it for every other schedule class); `None` where the plan named none.
    pub(crate) offered: Option<u64>,
    /// **Whether the plan asks for the W8A8 prompt product** (`int8` prompt activations): an operator's required entry
    /// (`--prompt-precision w8a8`) on a decoder, or a model's preferred one on a Gemma 4 decoder (the host's table of
    /// layouts whose default it is, ADR-0050 amendment of 2026-12-07). Handed to the engine when it is cut.
    pub(crate) prompt_int8: bool,
    /// **Whether that ask is required**: the engine then refuses the seal by name where it cannot compute the product;
    /// a preferred one computes the half product instead and says so on stderr.
    pub(crate) prompt_int8_required: bool,
    /// **Whether the plan asks Muse Glimmer's per-token INT8 road in its steps and verifies** (a preferred `int8`
    /// `decode-activation` entry on a Muse Glimmer load, ADR-0050 amendment of 2026-12-19): with [`Self::prompt_int8`]
    /// the engine is cut on the road (`engine::DenseEngine::set_token_int8`).
    pub(crate) decode_int8: bool,
    /// **Whether the plan names the one-budget accounting** (`pool-accounting`, ABI 50): the working
    /// set it prices is [`PoolMode::OneBudget`]'s.
    pub(crate) one_budget: bool,
    /// **The cap on the model's own account of the device's budget** (ABI 52, `pool-accounting`'s `parameters[1]`, the
    /// model's `@budget`); zero for none.
    pub(crate) account_cap: u64,
    /// **The disk bytes of the key/value disk tier** (`kv-disk-store`, ABI 66, `parameters[0]`); `None` where the plan
    /// named no disk tier.
    pub(crate) kv_disk_bytes: Option<u64>,
    /// **Whether the key/value disk tier is sealed** (`kv-disk-store`'s `parameters[1]`, ADR-0050 amendment of
    /// 2026-11-23: [`role::KV_DISK_SEAL_NONE`], the default, or [`role::KV_DISK_SEAL_AES_256_GCM`]).
    pub(crate) kv_disk_seal: u64,
    /// **Whether a pass of one decode row runs its own order** (`lone-decode-row`, role 23): handed to the engine when it
    /// is cut.
    pub(crate) lone_decode_row: bool,
    /// **Whether the operator asked the exact prompt** (`--prompt-precision exact`, `--precision exact`: a required native
    /// `prompt-activation` entry): the Stream program's prompt expert products then take `f32` operands, where its default
    /// is bf16 (`kernels::ExpertOperands`, ADR-0050 amendment of 2026-12-10). Handed to the engine.
    pub(crate) prompt_exact: bool,
    /// **Whether the bf16 activation road runs** (a `BF16` `prompt-activation` entry, ADR-0050 amendment of 2026-12-13:
    /// the operator's required `--prompt-precision bf16`, or the host table's preferred default for a listed layout): the
    /// Stream program's prompt passes keep every activation in bf16 and its recurrent state in `f32`, as oMLX does. Off
    /// any other schedule, beside the FP8 cache, and once the load's metadata is read for a model the road does not run
    /// ([`Self::decide_stream_road`]): there a preferred entry is answered not computed and a required one refused.
    pub(crate) prompt_bf16: bool,
    /// **Whether the plan asks NemoChonk Nano's prompt on the matrix units**, and by which `prompt-activation` word, until
    /// the file's own source and tensors say otherwise ([`Self::decide_nano`]).
    pub(crate) prompt_units: Option<UnitRows>,
    /// **Whether the plan asks NemoChonk Nano's decode rows over 16-bit codes** (an `INT16` `decode-activation` entry beside
    /// that prompt), until the file's own tensors say otherwise.
    pub(crate) decode_int16: bool,
    /// The answers to the plan's entries, in the plan's order; empty for a load with no plan.
    pub(crate) answers: Vec<Role>,
}

impl LoadPrecision {
    /// **Whether a Stream program's recurrent state is kept in `f32`** (`placement::SeatPlan::recurrent_state_f32`, ADR-0050
    /// amendment of 2026-12-13): on its bf16 road, the operator's `--prompt-precision bf16`, the Gated DeltaNet state is
    /// oMLX's `f32`, and the engine takes the road only over that state; the cut engine and the priced records of `P`
    /// read this one answer.
    #[must_use]
    pub(crate) const fn stream_state_f32(&self) -> bool {
        self.prompt_bf16
    }

    /// **Whether the bf16 road runs for a model whose metadata `serves` it** (`crate::hybrid::stream::bf16_road_serves`):
    /// the road as the plan asked it, where the metadata runs it. The one decision of the road and of the seats' `f32`
    /// recurrent state, read before anything is priced ([`crate::executor`]'s working set) or cut.
    ///
    /// # Errors
    ///
    /// A required entry the metadata does not run, naming it.
    pub(crate) fn stream_road_runs(&self, serves: bool) -> Result<bool, String> {
        if !self.prompt_bf16 || serves {
            return Ok(self.prompt_bf16);
        }
        let required = self.answers.iter().any(|answer| {
            answer.role == role::PROMPT_ACTIVATION && answer.requirement == Role::REQUIRED
        });
        if required {
            return Err(format!(
                "the plan requires {} in encoding {BF16}, which this backend does not compute for this model (the bf16 \
                 activation road reads an MLX affine embedding, Gated DeltaNet heads of 128, a router of whole 64-wide \
                 tiles, affine products whose reads fold and affine expert stacks)",
                role::name(role::PROMPT_ACTIVATION).unwrap_or("prompt-activation")
            ));
        }
        Ok(false)
    }

    /// **The road decided once the load's metadata is read** ([`Self::stream_road_runs`]): a preferred entry the metadata
    /// does not run turns the road and its `f32` state off and is answered `NATIVE`, not computed, as a preferred entry
    /// off the Stream program is at plan time.
    ///
    /// # Errors
    ///
    /// A required entry the metadata does not run, naming it.
    pub(crate) fn decide_stream_road(&mut self, serves: bool) -> Result<(), String> {
        if self.stream_road_runs(serves)? == self.prompt_bf16 {
            return Ok(());
        }
        self.prompt_bf16 = false;
        for answer in &mut self.answers {
            if answer.role == role::PROMPT_ACTIVATION && answer.encoding == BF16 {
                *answer = Role::answer(answer, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED);
            }
        }
        Ok(())
    }

    /// **What NemoChonk Nano's plan asks, decided by the file's source and the types of its tensors**
    /// (`crate::nano_price::units_read`, `codes_read`): where the kernels read them not, or the word is the other source's, a
    /// preferred entry is answered not computed, before anything is priced or cut. A plan that asks the units of a file whose
    /// source nothing says is refused, required or not: no word is guessed for it.
    ///
    /// # Errors
    ///
    /// A required entry, naming it.
    pub(crate) fn decide_nano(
        &mut self,
        manifest: &tenta_execution_artifact::ExecutionManifest,
        source: Option<NanoSource>,
    ) -> Result<(), String> {
        if self.prompt_units.is_some() && source.is_none() {
            return Err(
                "the prompt-activation entry asks NemoChonk Nano's prompt on the matrix units, and neither a GGUF nor the \
                 original safetensors release is named as the source of its weights"
                    .to_owned(),
            );
        }
        let released = source == Some(NanoSource::Release);
        let refused = self.prompt_units.and_then(|rows| {
            let why = if !crate::nano_price::units_read(manifest) {
                "the matrix units read NemoChonk Nano's block matrices in Q8_0, BF16, Q4_K, Q5_K, Q6_K and the IQ types, \
                 its experts in MXFP4 and those but BF16, and its rates in Q8_0 and BF16"
            } else if rows == UnitRows::Q8 && released {
                "NemoChonk Nano's original safetensors release has no Q8_0 matrix; its prompt on the matrix units is fp16"
            } else if rows == UnitRows::Half
                && !(released && crate::nano_price::stores_the_release(manifest))
            {
                "FP16 prompt rows are the plan of NemoChonk Nano's original safetensors release; a GGUF's is q8"
            } else {
                return None;
            };
            Some((rows.encoding(), why))
        });
        if let Some((encoding, why)) = refused {
            self.prompt_units = None;
            // the exact passes hold a seat's own chunk, so the wide word goes with the units
            if self.offered.take().is_some() {
                let pass = self.answers.iter_mut();
                for answer in pass.filter(|answer| answer.role == role::PROMPT_PASS) {
                    answer.parameters[2] = 0;
                    answer.reason = Role::REASON_NOT_COMPUTED;
                }
            }
            self.decline((role::PROMPT_ACTIVATION, encoding), why)?;
        }
        if self.decode_int16
            && !(self.prompt_units.is_some() && crate::nano_price::codes_read(manifest))
        {
            self.decode_int16 = false;
            self.decline(
                (role::DECODE_ACTIVATION, INT16),
                "its 16-bit decode rows read NemoChonk Nano's matrices in Q8_0 and its experts in Q8_0, MXFP4 and the IQ \
                 types but IQ4_XS, beside a prompt on the matrix units",
            )?;
        }
        Ok(())
    }

    /// Answers the entry of `id` native, not computed.
    ///
    /// # Errors
    ///
    /// A required one, naming it and `why`.
    fn decline(&mut self, (id, encoding): (u32, u32), why: &str) -> Result<(), String> {
        for answer in self.answers.iter_mut().filter(|answer| answer.role == id) {
            if answer.requirement == Role::REQUIRED {
                return Err(format!(
                    "the plan requires {} in encoding {encoding}, which this backend does not compute for this file ({why})",
                    role::name(id).unwrap_or("a role")
                ));
            }
            *answer = Role::answer(answer, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED);
        }
        Ok(())
    }

    /// **Whether a load of `schedule_class` runs the word this plan offers a seat**, where it offers one: the Stream program
    /// any of its words, NemoChonk Nano the longest pass of its prompt on the units.
    #[must_use]
    pub(crate) fn runs_offered(&self, schedule_class: u32) -> bool {
        let nano =
            schedule_class == crate::model_load::NANO_SCHEDULE_CLASS && self.prompt_units.is_some();
        self.offered.is_none_or(|word| {
            schedule_class == tenta_execution_artifact::STREAM_SCHEDULE_CLASS
                || (nano && word == crate::nano_price::PROMPT_ROWS as u64)
        })
    }

    /// What the plan asks of NemoChonk Nano, and whether it requires it.
    #[must_use]
    pub(crate) fn nano_asked(&self) -> crate::nano_price::NanoAsked {
        let required = |id: u32| {
            let mut answers = self.answers.iter();
            answers.any(|answer| answer.role == id && answer.requirement == Role::REQUIRED)
        };
        crate::nano_price::NanoAsked {
            units: (self.prompt_units).map(|_| required(role::PROMPT_ACTIVATION)),
            codes: (self.decode_int16).then(|| required(role::DECODE_ACTIVATION)),
        }
    }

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

    /// **The effective plan** (`get_precision_plan`): one entry for each row of
    /// [`capability_rows`] (`pool-accounting` and `kv-disk-store` only where the plan named them, `verify-lanes` where
    /// the engine declares lanes, including an explicit zero for Nano), in increasing role order, with the requirement the plan asked (zero for
    /// a role it did not name) and the format that runs. `policy_pass` is the workspace policy's cut,
    /// the pass of a load that named none; `prompt` the prompt product the cut engine runs (a preferred W8A8 ask its
    /// engine could not compute runs the half product, answered `not-computed`; the Stream program's bf16 expert operands
    /// answered `BF16`, ADR-0050 amendment of 2026-12-10, so the start line names them).
    #[must_use]
    pub(crate) fn effective(
        &self,
        policy_pass: u64,
        prompt: PromptProduct,
        verify_lanes: Option<u64>,
    ) -> Vec<Role> {
        let int8_runs = prompt == PromptProduct::Int8;
        // the per-token road runs every pass of a Muse Glimmer engine or none
        let decode_int8_runs = self.decode_int8 && int8_runs;
        capability_rows()
            .iter()
            // `pool-accounting` has no zero (absent is the other accounting): a plan that did not
            // name it has no entry for it
            .filter(|row| row.role != role::POOL_ACCOUNTING || self.one_budget)
            // nor has `kv-disk-store` (absent is no disk tier)
            .filter(|row| row.role != role::KV_DISK_STORE || self.kv_disk_bytes.is_some())
            // zero lanes explicitly decline verification, absence leaves group 22 in force
            .filter(|row| row.role != role::VERIFY_LANES || verify_lanes.is_some())
            .map(|row| {
                let asked = self.answers.iter().find(|answer| answer.role == row.role);
                let mut entry = Role::request(
                    row.role,
                    asked.map_or(Role::UNNAMED, |answer| answer.requirement),
                    asked.map_or(Role::NATIVE, |answer| answer.encoding),
                    asked.map_or([0; 4], |answer| answer.parameters),
                );
                entry.reason = asked.map_or(Role::REASON_HONOURED, |answer| answer.reason);
                match row.role {
                    role::PROMPT_ACTIVATION => {
                        entry.encoding = match prompt {
                            PromptProduct::Int8 => INT8,
                            PromptProduct::Bf16 => BF16,
                            PromptProduct::Units { .. } => {
                                self.prompt_units.map_or(Role::NATIVE, UnitRows::encoding)
                            }
                            PromptProduct::Native => Role::NATIVE,
                        };
                        if self.prompt_units.is_some()
                            && !matches!(prompt, PromptProduct::Units { .. })
                        {
                            entry.parameters = [0; 4];
                            entry.reason = Role::REASON_NOT_COMPUTED;
                        }
                        if self.prompt_int8 && !int8_runs {
                            entry.reason = Role::REASON_NOT_COMPUTED;
                        }
                    }
                    role::DECODE_ACTIVATION if self.decode_int8 => {
                        entry.encoding = if decode_int8_runs { INT8 } else { Role::NATIVE };
                        if !decode_int8_runs {
                            entry.reason = Role::REASON_NOT_COMPUTED;
                        }
                    }
                    role::DECODE_ACTIVATION
                        if self.decode_int16
                            && prompt != (PromptProduct::Units { codes: true }) =>
                    {
                        entry.encoding = Role::NATIVE;
                        entry.reason = Role::REASON_NOT_COMPUTED;
                    }
                    // **The code the cache runs, asked or not** (2026-11-19): FP8 E4M3 where the plan turned it
                    // on, else half precision by its registry code, never `NATIVE`. The host prices a pool block
                    // from this answer at the seal, and `NATIVE` for a cache that was asked FP8 and runs half
                    // precision would be priced as the FP8 pair. The answer at plan time
                    // ([`planned_answer`]) is unchanged: there an answer that says honoured computes what was asked.
                    role::KV_CACHE_KEY | role::KV_CACHE_VALUE => {
                        entry.encoding = if self.cache == CacheKind::Fp8 {
                            FP8_E4M3
                        } else {
                            FP16
                        };
                    }
                    role::PROMPT_PASS => {
                        entry.encoding = Role::NATIVE;
                        entry.parameters = [
                            self.pass(policy_pass),
                            crate::placement::METAL_REUSE_GRID,
                            self.offered.unwrap_or(0),
                            0,
                        ];
                    }
                    role::KV_DISK_STORE => {
                        entry.encoding = Role::NATIVE;
                        entry.parameters =
                            [self.kv_disk_bytes.unwrap_or(0), self.kv_disk_seal, 0, 0];
                    }
                    role::VERIFY_LANES => {
                        entry.encoding = Role::NATIVE;
                        entry.parameters = [verify_lanes.unwrap_or(0), 0, 0, 0];
                        if asked.is_some() {
                            entry.reason = Role::REASON_NOT_COMPUTED;
                        }
                    }
                    _ => {}
                }
                entry
            })
            .collect()
    }

    /// The rows a prompt pass is cut for under a workspace policy that cuts `policy_pass`.
    #[must_use]
    pub(crate) fn pass(&self, policy_pass: u64) -> u64 {
        self.pass.unwrap_or(policy_pass)
    }
}

/// Whether `rows` is a pass this backend cuts: a whole number of blocks, one block to its longest.
const fn is_pass(rows: u64) -> bool {
    rows >= METAL_BLOCK_POSITIONS
        && rows <= METAL_PROMPT_PASS
        && rows.is_multiple_of(METAL_BLOCK_POSITIONS)
}

/// The cache kind a plan code names: native and `fp16` half precision, FP8 E4M3 the eight-bit one;
/// `None` for any other code.
const fn cache_code(code: u32) -> Option<CacheKind> {
    match code {
        Role::NATIVE | FP16 => Some(CacheKind::Half),
        FP8_E4M3 => Some(CacheKind::Fp8),
        _ => None,
    }
}

/// **A requested plan resolved** (ADR-0050 decision 3): what the plan asks of this backend and the
/// answer to each entry. A required entry this backend does not compute is the `Err`, naming it.
///
/// `shape`, where the caller knows it (a load's snapshot, a working-set question), holds the FP8
/// cache to the shapes that can hold it ([`CacheKind::holds`]): a preferred FP8 cache a shape cannot
/// hold falls back to half precision with `NOT_IN_MODEL`; a required one is refused here.
///
/// # Errors
///
/// The first required entry that is not computed or of an unknown role.
#[cfg(test)]
pub(crate) fn resolve_plan(
    plan: &[Role],
    shape: Option<&ModelShapeRepr>,
) -> Result<LoadPrecision, String> {
    resolve_plan_of(plan, shape, None)
}

/// **The operand terms a graph load's Convs, ConvTransposes and MatMuls multiply in** (ADR-0050 amendment of 2026-12-01): `0` each
/// operand as it is, `f32`; [`ONE_OPERAND_TERM`] each operand one binary16 term with `f32` sums in the kernel's own order (the
/// library compiled with `graph.metal`'s `ONE_TERM`, `graph_engine::GraphEngine::new`).
pub(crate) const ONE_OPERAND_TERM: u32 = 1;

/// **Whether a graph plan asks for one binary16 term an operand** in an activation role (the device then compiles its
/// one-term library before the plan is answered).
pub(crate) fn asks_one_term(plan: &[Role]) -> bool {
    plan.iter().any(|entry| {
        matches!(
            entry.role,
            role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION
        ) && entry.encoding == FP16
            && entry.parameters[0] == u64::from(ONE_OPERAND_TERM)
    })
}

/// **A graph load's plan resolved**: the operand terms its Convs and MatMuls multiply in and the answer to each entry. The two
/// activation roles name one format (a graph has one pass): `NATIVE`, `f32` or nothing is each operand as it is; `FP16` with
/// `parameters[0]` = 1 is one binary16 term an operand. `FP16` with `parameters[0]` = 0 (the operand pairs of 2026-11-04) and
/// every other format are not computed, and so is one term where `one_term_computes` is false (the device's one-term library
/// did not compile). A preferred activation entry not computed takes the format the other entries choose and decides none: where
/// that is `f32` (or nothing) it is answered `f32`, not computed, so the pin, which hashes the answered encodings, is
/// `--precision exact`'s, as the bits are (an answer may say honoured only for the encoding asked); beside one term it is answered
/// `NATIVE`, not computed. `NATIVE` and `f32` are one format for the coupling. Any other role is honoured only as `NATIVE`: a graph
/// has no such part. A required entry not computed is the `Err`, naming it.
///
/// # Errors
/// The first required entry that is not computed or of an unknown role.
pub(crate) fn resolve_graph_plan(
    plan: &[Role],
    one_term_computes: bool,
) -> Result<(u32, Vec<Role>), String> {
    let mut terms = 0;
    let mut chosen: Option<(u32, u64)> = None;
    let mut answers = Vec::with_capacity(plan.len());
    let mut uncomputed = Vec::new();
    for entry in plan {
        let refuse = |why: &str| {
            Err(format!(
                "the plan requires {} in encoding {} with parameters {:?}, which a graph load {why}",
                role::name(entry.role).unwrap_or("an unknown role"),
                entry.encoding,
                entry.parameters
            ))
        };
        if role::name(entry.role).is_none() {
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
        // one term with the arena stored as `f32`: the storage word's binary16 (ADR-0050 amendment of 2026-12-02) is not computed here
        let one_term = entry.encoding == FP16
            && entry.parameters[0] == u64::from(ONE_OPERAND_TERM)
            && entry.parameters[1] == 0;
        let as_it_is = matches!(entry.encoding, Role::NATIVE | STATE_F32);
        let computed = if activation {
            as_it_is || (one_term && one_term_computes)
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
            if !activation {
                answers.push(Role::answer(
                    entry,
                    Role::NATIVE,
                    [0; 4],
                    Role::REASON_NOT_IN_MODEL,
                ));
                continue;
            }
            // a preferred activation format not computed decides nothing: its answer waits for the pass's format
            uncomputed.push(answers.len());
            answers.push(Role::answer(
                entry,
                Role::NATIVE,
                [0; 4],
                Role::REASON_NOT_COMPUTED,
            ));
            continue;
        }
        if activation {
            // NATIVE and f32 are one format: each operand as it is
            let format = if as_it_is {
                (STATE_F32, 0)
            } else {
                (entry.encoding, entry.parameters[0])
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
            terms = if one_term { ONE_OPERAND_TERM } else { 0 };
        }
        answers.push(Role::answer(
            entry,
            entry.encoding,
            entry.parameters,
            Role::REASON_HONOURED,
        ));
    }
    // the exact kernels run where no entry chose one term: an entry not computed is answered `f32` there
    if terms == 0 {
        for at in uncomputed {
            answers[at].encoding = STATE_F32;
        }
    }
    Ok((terms, answers))
}

/// **Whether a model is an encoder**, whose engine cuts a half-precision cache whatever a plan asks: its shape is an
/// encoder family's (`crate::encoder_layout::EncoderFamily`) and its schedule class, where the caller knows it, is the
/// mixed one (the class the encoder engine is cut for; a dense decoder of such a shape would cut the FP8 cache).
fn is_encoder(shape: Option<&ModelShapeRepr>, schedule_class: Option<u32>) -> bool {
    shape.is_some_and(|shape| crate::encoder_layout::EncoderFamily::of(shape).is_some())
        && schedule_class.is_none_or(|class| class == tenta_schedule::mixed::SCHEDULE_MIXED)
}

/// **Whether a model is a speech model or a vision tower (schedule class 2), a voice (class 3) or VoxCPM2 (class 6)**,
/// whose engines cut a half-precision cache too (VoxCPM2's paged keys and values are half, `vox_rope_kv_paged`).
fn is_side_model(schedule_class: Option<u32>) -> bool {
    schedule_class.is_some_and(|class| {
        class == crate::model_load::SPEECH_SCHEDULE_CLASS
            || class == crate::model_load::VOICE_SCHEDULE_CLASS
            || class == tenta_execution_artifact::VOX_SCHEDULE_CLASS
    })
}

/// [`resolve_plan`] for a model whose manifest's schedule class the caller knows (a load; a working-set question
/// asked beside the manifest): the FP8 cache is then also held to the engines that cut it, so the load-time answer
/// and the effective plan agree with what the engine holds.
///
/// On an encoder ([`is_encoder`]), a speech model, a vision tower and a voice ([`is_side_model`]) a preferred FP8
/// cache answers half precision and a required one is refused here, by name, instead of run in half precision. (The
/// host sends a tower and a voice no cache roles since its `1e4fa0446`; a speech model served alone gets the
/// operator's own `--kv-cache`, required.)
///
/// # Errors
///
/// As [`resolve_plan`].
pub(crate) fn resolve_plan_of(
    plan: &[Role],
    shape: Option<&ModelShapeRepr>,
    schedule_class: Option<u32>,
) -> Result<LoadPrecision, String> {
    let named = |id: u32| plan.iter().find(|entry| entry.role == id);
    let refuse = |entry: &Role, why: &str| {
        Err(format!(
            "the plan requires {} in encoding {} with parameters {:?}, which this backend {why}",
            role::name(entry.role).unwrap_or("an unknown role"),
            entry.encoding,
            entry.parameters
        ))
    };
    // **The cache pair**: what the pool can be cut in, or half precision.
    let key = named(role::KV_CACHE_KEY);
    let value = named(role::KV_CACHE_VALUE);
    let pair = match (
        key.map_or(Some(CacheKind::Half), |entry| cache_code(entry.encoding)),
        value.map_or(Some(CacheKind::Half), |entry| cache_code(entry.encoding)),
    ) {
        (Some(keys), Some(values)) if keys == values => Some(keys),
        _ => None,
    };
    let kind = match pair {
        Some(kind) => kind,
        None => {
            for entry in [key, value].into_iter().flatten() {
                if entry.requirement == Role::REQUIRED && entry.encoding != Role::NATIVE {
                    return refuse(entry, "does not compute as a key and value pair");
                }
            }
            CacheKind::Half
        }
    };
    // **The FP8 cache only where the shape's heads can hold it, and only on an engine that cuts it.**
    let half_only = is_encoder(shape, schedule_class) || is_side_model(schedule_class);
    let not_in_model =
        kind == CacheKind::Fp8 && (half_only || shape.is_some_and(|shape| !kind.holds(shape)));
    if not_in_model {
        for entry in [key, value].into_iter().flatten() {
            if entry.requirement == Role::REQUIRED && entry.encoding == FP8_E4M3 {
                return refuse(
                    entry,
                    if half_only {
                        "does not compute for this model (an encoder, a speech model, a vision tower \
                         and a voice cut a half-precision cache; the FP8 cache is the dense and hybrid \
                         decoders')"
                    } else {
                        "does not compute for this model's shape (an FP8 cache keeps a scale for \
                         every key head, read as eight codes at a time: a head of a multiple of eight \
                         elements, at most 256)"
                    },
                );
            }
        }
    }
    let cache = if not_in_model { CacheKind::Half } else { kind };
    // **The W8A8 prompt product**: an operator's required `int8` entry, on a decoder; or a preferred one on a Gemma 4
    // decoder (the model's default where the host's table lists its layout), which the cut may still answer with the
    // half product
    let preferred_on_gemma4 = |entry: &Role| {
        entry.encoding == INT8
            && entry.requirement == Role::PREFERRED
            && entry.parameters == [0; 4]
            && shape.is_some_and(|shape| {
                matches!(crate::placement::program_block_of(shape), Ok(Some(_)))
            })
    };
    let prompt_int8_required = named(role::PROMPT_ACTIVATION).is_some_and(|entry| {
        entry.encoding == INT8 && entry.requirement == Role::REQUIRED && entry.parameters == [0; 4]
    });
    // **Muse Glimmer's per-token INT8 road in its steps** (a preferred `int8` `decode-activation` entry, the host's row of
    // the kind); a required one is no host's word and is refused, any other format of the role is native
    let decode_int8 = match named(role::DECODE_ACTIVATION) {
        Some(entry) if entry.encoding == INT8 && entry.parameters == [0; 4] => {
            if entry.requirement == Role::REQUIRED {
                return refuse(
                    entry,
                    "does not compute as a required entry (the per-token INT8 road is Muse Glimmer's preferred default)",
                );
            }
            shape.is_some_and(crate::placement::takes_token_int8)
        }
        _ => false,
    };
    let prompt_int8 = match named(role::PROMPT_ACTIVATION) {
        Some(entry) if preferred_on_gemma4(entry) => true,
        Some(entry)
            if entry.encoding == INT8
                && entry.requirement == Role::REQUIRED
                && entry.parameters == [0; 4] =>
        {
            if shape.is_some_and(|shape| crate::encoder_layout::EncoderFamily::of(shape).is_some())
            {
                return refuse(
                    entry,
                    "does not compute for an encoder (the W8A8 prompt product is the dense and \
                     hybrid decoders' prompt pass)",
                );
            }
            if let Some(Err(why)) = shape.map(crate::placement::program_block_of) {
                return refuse(entry, why);
            }
            true
        }
        _ => false,
    };
    // **The prompt pass.**
    let pass = match named(role::PROMPT_PASS) {
        Some(entry) if entry.parameters[0] == 0 => None,
        Some(entry) if is_pass(entry.parameters[0]) => Some(entry.parameters[0]),
        Some(entry) if entry.requirement == Role::REQUIRED => {
            return refuse(
                entry,
                &format!(
                    "does not cut (a whole number of blocks of {METAL_BLOCK_POSITIONS} \
                     positions, up to its longest pass of {METAL_PROMPT_PASS})"
                ),
            );
        }
        _ => None,
    };
    // **The widest word a seat is offered** (`prompt-pass` `parameters[2]`): zero none; a word of the Stream program's
    // table wider than the pass; anything else refused by name, whatever the entry's requirement (the host offers a word
    // only from the table)
    let offered = match named(role::PROMPT_PASS) {
        None => None,
        Some(entry) if entry.parameters[2] == 0 => None,
        Some(entry)
            if crate::stream_program::STREAM_WIDE_PASS_WORDS.contains(&entry.parameters[2])
                && entry.parameters[2] > pass.unwrap_or(METAL_PROMPT_PASS) =>
        {
            Some(entry.parameters[2])
        }
        Some(entry) => {
            return refuse(
                entry,
                &format!(
                    "does not run as a seat's widest word (the Metal Stream program's words are {:?}, each wider \
                     than the pass)",
                    crate::stream_program::STREAM_WIDE_PASS_WORDS
                ),
            );
        }
    };
    // **The accounting** (`pool-accounting`): its one spelling is `NATIVE` with `parameters[0] = 1` and, since ABI 52,
    // `parameters[1]` the cap on the model's own account (zero for none); any other is refused.
    let (one_budget, account_cap) = match named(role::POOL_ACCOUNTING) {
        None => (false, 0),
        Some(entry)
            if entry.encoding == Role::NATIVE
                && entry.parameters[0] == ONE_BUDGET
                && entry.parameters[2..] == [0, 0] =>
        {
            (true, entry.parameters[1])
        }
        Some(entry) => {
            return refuse(
                entry,
                "does not compute (the one-budget accounting is NATIVE with parameters [1, cap, 0, 0])",
            );
        }
    };
    // **The key/value disk tier** (`kv-disk-store`, ABI 66): its one spelling is `NATIVE` with a non-zero byte count in
    // `parameters[0]`, the seal in `parameters[1]` (none or AES-256-GCM, ADR-0050 amendment of 2026-11-23) and no other
    // parameter, the crate's `admit_precision_plan` rule; any other is refused.
    let (kv_disk_bytes, kv_disk_seal) = match named(role::KV_DISK_STORE) {
        None => (None, role::KV_DISK_SEAL_NONE),
        Some(entry)
            if entry.encoding == Role::NATIVE
                && entry.parameters[0] > 0
                && matches!(
                    entry.parameters[1],
                    role::KV_DISK_SEAL_NONE | role::KV_DISK_SEAL_AES_256_GCM
                )
                && entry.parameters[2..] == [0, 0] =>
        {
            (Some(entry.parameters[0]), entry.parameters[1])
        }
        Some(entry) => {
            return refuse(
                entry,
                "does not compute (the key/value disk tier is NATIVE with parameters [bytes, seal, 0, 0], bytes \
                 never zero, the seal 0 or 1)",
            );
        }
    };
    // **A lone decode row's order** (`lone-decode-row`): its one spelling, `NATIVE` with no parameter, is the crate's
    // admission rule, so naming it is asking it.
    let lone_decode_row = named(role::LONE_DECODE_ROW).is_some();
    let prompt_exact = named(role::PROMPT_ACTIVATION).is_some_and(|entry| {
        entry.encoding == Role::NATIVE
            && entry.requirement == Role::REQUIRED
            && entry.parameters == [0; 4]
    });
    // **The bf16 activation road** (ADR-0050 amendment of 2026-12-13): a `BF16` entry, the Metal Stream program's alone:
    // the operator's required one, or the host table's preferred default for a listed layout (a preferred one off the
    // Stream program decides nothing)
    let prompt_bf16 = match named(role::PROMPT_ACTIVATION) {
        Some(entry) if entry.encoding == BF16 => {
            if entry.parameters != [0; 4] {
                return refuse(entry, "does not compute (the bf16 road takes no parameter)");
            }
            let off_stream = schedule_class
                .is_some_and(|class| class != tenta_execution_artifact::STREAM_SCHEDULE_CLASS);
            if off_stream && entry.requirement == Role::REQUIRED {
                return refuse(
                    entry,
                    "does not compute for this model (the bf16 activation road is the Metal Stream program's, \
                     schedule class 5)",
                );
            }
            // the road reads a half pool: beside the FP8 cache a required entry is refused, a preferred one declined
            if !off_stream && cache != CacheKind::Half && entry.requirement == Role::REQUIRED {
                return refuse(
                    entry,
                    "does not compute beside the FP8 cache (the bf16 activation road reads a half pool)",
                );
            }
            !off_stream && cache == CacheKind::Half
        }
        _ => false,
    };
    // **NemoChonk Nano's prompt on the matrix units** (ADR-0050 amendment of 2026-12-23 for the Apple GPU), and the word of
    // its original release (amendment of 2027-01-01)
    let prompt_units = named(role::PROMPT_ACTIVATION)
        .filter(|_| shape.is_some_and(crate::nano_price::is_nano))
        .and_then(UnitRows::asked);
    // **Its decode rows over 16-bit codes** (ADR-0050 amendment of 2026-12-23 on the 16-bit decode), in the same passes of a
    // GGUF: the release's decode rows keep the exact products
    let decode_int16 = prompt_units == Some(UnitRows::Q8)
        && named(role::DECODE_ACTIVATION)
            .is_some_and(|entry| entry.encoding == INT16 && entry.parameters == [0; 4]);
    // **The answer to each entry.**
    let rows = capability_rows();
    let mut answers = Vec::with_capacity(plan.len());
    for entry in plan {
        let answer = match rows.iter().find(|row| row.role == entry.role) {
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
            Some(row) => planned_answer(
                entry,
                row,
                cache,
                (pass, offered),
                not_in_model,
                (prompt_int8, prompt_bf16, prompt_units.is_some()),
                (decode_int8, decode_int16),
            ),
        };
        if entry.requirement == Role::REQUIRED && !answer.honoured() {
            return refuse(entry, "does not compute beside the rest of the plan");
        }
        answers.push(answer);
    }
    Ok(LoadPrecision {
        cache,
        pass,
        offered,
        prompt_int8,
        prompt_int8_required,
        decode_int8,
        one_budget,
        account_cap,
        kv_disk_bytes,
        kv_disk_seal,
        lone_decode_row,
        prompt_exact,
        prompt_bf16,
        prompt_units,
        decode_int16,
        answers,
    })
}

/// The answer to one known role at plan time.
fn planned_answer(
    entry: &Role,
    row: &Row,
    cache: CacheKind,
    (pass, offered): (Option<u64>, Option<u64>),
    not_in_model: bool,
    (prompt_int8, prompt_bf16, prompt_units): (bool, bool, bool),
    (decode_int8, decode_int16): (bool, bool),
) -> Role {
    match entry.role {
        // Muse Glimmer's per-token INT8 road in its steps and NemoChonk Nano's 16-bit codes ([`resolve_plan`])
        role::DECODE_ACTIVATION if matches!(entry.encoding, INT8 | INT16) => {
            if (decode_int8 && entry.encoding == INT8) || (decode_int16 && entry.encoding == INT16)
            {
                Role::answer(entry, entry.encoding, [0; 4], Role::REASON_HONOURED)
            } else {
                Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED)
            }
        }
        // the bf16 activation road where it runs; a preferred entry it declined (off the Stream program, beside the FP8
        // cache) runs no part of it ([`resolve_plan_of`] refused a required one)
        role::PROMPT_ACTIVATION if entry.encoding == BF16 => {
            if prompt_bf16 {
                Role::answer(entry, BF16, [0; 4], Role::REASON_HONOURED)
            } else {
                Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED)
            }
        }
        role::PROMPT_ACTIVATION if matches!(entry.encoding, PLAN_Q8_BLOCKS | FP16) => {
            if prompt_units {
                Role::answer(
                    entry,
                    entry.encoding,
                    entry.parameters,
                    Role::REASON_HONOURED,
                )
            } else {
                Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED)
            }
        }
        // an operator's required entry, or a Gemma 4 decoder's preferred one, turns the W8A8 product on
        // ([`resolve_plan`])
        role::PROMPT_ACTIVATION if entry.encoding == INT8 => {
            if prompt_int8 {
                Role::answer(entry, INT8, [0; 4], Role::REASON_HONOURED)
            } else {
                Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED)
            }
        }
        role::KV_CACHE_KEY | role::KV_CACHE_VALUE => {
            let (code, reason) = if cache == CacheKind::Fp8 {
                (FP8_E4M3, Role::REASON_HONOURED)
            } else if not_in_model && entry.encoding == FP8_E4M3 {
                // a downgrade names the code that runs (half precision), as the effective plan does
                (FP16, Role::REASON_NOT_IN_MODEL)
            } else if entry.encoding == FP16 {
                (FP16, Role::REASON_HONOURED)
            } else if entry.encoding == Role::NATIVE {
                // an answer that says honoured answers what was asked (the host holds it so)
                (Role::NATIVE, Role::REASON_HONOURED)
            } else {
                (FP16, Role::REASON_NOT_COMPUTED)
            };
            Role::answer(entry, code, [0; 4], reason)
        }
        // the offered word echoed where it was named ([`resolve_plan_of`] refused any other)
        role::PROMPT_PASS => match (entry.parameters[0], pass) {
            (0, _) => Role::answer(
                entry,
                Role::NATIVE,
                [0, 0, offered.unwrap_or(0), 0],
                Role::REASON_HONOURED,
            ),
            (asked, Some(rows)) if asked == rows => Role::answer(
                entry,
                Role::NATIVE,
                [rows, 0, offered.unwrap_or(0), 0],
                Role::REASON_HONOURED,
            ),
            _ => Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED),
        },
        // [`resolve_plan`] refused every other spelling
        // the lanes are the Stream program engine's seats, answered in the effective plan: a plan sizes none (a REQUIRED
        // entry is refused)
        role::VERIFY_LANES => Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED),
        role::POOL_ACCOUNTING | role::KV_DISK_STORE => {
            Role::answer(entry, Role::NATIVE, entry.parameters, Role::REASON_HONOURED)
        }
        _ => {
            if row.computes(entry.encoding) && entry.parameters == [0; 4] {
                Role::answer(entry, entry.encoding, [0; 4], Role::REASON_HONOURED)
            } else {
                Role::answer(entry, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED)
            }
        }
    }
}
