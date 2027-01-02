// =============================================================================
// File: capability.rs
// Description: What the opened Metal device truthfully is, as a capability declaration, and the
//              presence predicates the ABI's own rule reads off it.
// Example: let predicates = capability::declared_predicates(facts.as_ref());
// =============================================================================

//! **The declaration is read off the device, never off the function tables.** A declaration
//! derived from the tables agrees with them by construction, and the registry's check — "is every
//! offered group admitted by the declaration?" — could then never fail. Here the source is
//! [`DeviceFacts`], read from the Metal device itself, and [`crate::plugin::tables`] is a fixed
//! list: a process with no qualifying device declares nothing, and the registry refuses the
//! tables it offers (`GROUP_WITHOUT_CAPABILITY`). That refusal is the fail-closed answer on Linux,
//! on an Intel Mac and on an Apple GPU older than family 7.
//!
//! **What is declared, and what makes each claim true:**
//!
//! | claim | made true by |
//! | --- | --- |
//! | `MemoryAndCopy` scope | `executor::AppleBackend::{alloc, free, copy, copy_from_host, copy_to_host, residency}` over Metal shared-storage buffers, and the queue group's `submit`, which commits a command buffer to the device and waits for it |
//! | `limits.total_memory_bytes` | the device's `recommendedMaxWorkingSetSize`; `alloc` refuses past it, counted by the device's own `currentAllocatedSize` |
//! | `limits.max_allocation_bytes` | the device's `maxBufferLength`; `alloc` refuses past it |
//! | `placement_capabilities` | `executor::AppleBackend::placement_capabilities`: one tier of unified memory, from the device and the kernel (`crate::placement`) |
//! | `model_artifact_load` | `executor::AppleBackend::{begin_model_load, write_model_chunk, seal_model, ..}`: a manifest's arena charged against the working set and allocated as one Metal buffer, every chunk verified against the manifest's leaves (`crate::model_load`); only the profiles whose every destination a Metal kernel reads |
//!
//! **Model execution** confirms `CoreInference(llm-decoder:1)`: group 4 steps the dense and
//! Qwen3.5 hybrid engines, group 15 owns their seats over a paged fp16 pool, group 16 reports their
//! serving figures, and group 19 streams dense weights from disk. Prefix operations answer misses
//! while there is no Metal prefix store.
//!
//! **What is not declared.** No step-row group (17) or tensor graph (21). No state
//! binding, encoding or tiering, attempt recovery, interop, or opened-device PCI identity.
//! `async_copy` stays `false`: every copy finishes inside its own call.
//! Group 20 runs the closed verified Nemotron, EmbeddingGemma 2 and Qwen3/Jina encoder shapes.

pub use crate::placement::{ApplePricing, AppleQuery, one_budget_seat_record_buffers};
pub use crate::stream_program::STREAM_WIDE_PASS_WORDS;
use tenta_device::compliance::{ComplianceScope, ConfirmedScopes, OperatorProfileRef};
use tenta_device::descriptor::AdapterClass;
use tenta_device::interop::InteropCapability;
use tenta_device::plugin::registry::{PredicateSet, predicates_of};
use tenta_device::{DeviceCapabilities, DeviceLimits};

/// What one Metal device says about itself, as the declaration needs it.
///
/// Read from the device when it is opened (`MTLDevice` properties); nothing here is a constant of
/// this crate. Plain data, so the declaration and its refusals are tested on every platform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceFacts {
    /// `registryID`: the stable identifier this backend names the physical device by.
    pub registry_id: u64,
    /// The highest `MTLGPUFamilyAppleN` the device supports.
    pub apple_family: u32,
    /// `hasUnifiedMemory`.
    pub unified_memory: bool,
    /// `recommendedMaxWorkingSetSize`: the working set Metal recommends for this device.
    pub recommended_working_set_bytes: u64,
    /// `maxBufferLength`.
    pub max_buffer_bytes: u64,
}

/// **Whether this backend declares the tensor graph group (ABI group 21)**, answered before any
/// device is opened: every Apple silicon GPU has unified memory, which is all the group asks of the
/// device ([`apple_capabilities`] sets it from `unified_memory`), so the build target decides.
#[must_use]
pub const fn serves_tensor_graphs() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
}

/// **The host memory the operating system has room for**, in bytes, from the kernel's page
/// counters ([`crate::placement::reclaimable_room`]), or `None` where the kernel does not publish
/// them or this is not an Apple silicon build. The host's graph account reads it where there is
/// no `/proc/meminfo`.
#[must_use]
pub fn host_available_memory() -> Option<u64> {
    let page = crate::platform::page_bytes()?;
    let counts = crate::platform::os_page_counts()?;
    crate::placement::reclaimable_room(&counts, page).ok()
}

/// **What the whole system has wired**, in bytes, or `None` where the kernel does not answer it or this is not an Apple silicon
/// build. A Metal buffer in use is wired, and that of a process that has ended stays so until the system has taken it back.
#[must_use]
pub fn wired_memory() -> Option<u64> {
    crate::platform::wired_bytes()
}

/// **This process's physical footprint**, in bytes (`task_info(TASK_VM_INFO)`'s `phys_footprint`), or `None` where
/// the kernel does not answer it or this is not an Apple silicon build. Measured on the M5 Max (2026-11-20,
/// `evidence/TF-P02-104/apple-ram-other-20261120.md`): every Metal buffer of the process is inside it (`footprint`
/// shows 8,136 MB of them beside `MTLDevice.currentAllocatedSize`'s 8,532,918,272 B, 8,137.6 MiB), no weight file
/// is ever
/// mapped, and once passes have run it also holds the driver's unmapped graphics memory (152 to 200 MB), which no
/// reading taken at a plan contains. The host reads what a server holds in host memory beyond its named parts as
/// this figure less the device's holdings, less [`host_bytes_priced_on_device`] and less a drafter image in flight.
#[must_use]
pub fn process_footprint_bytes() -> Option<u64> {
    crate::platform::process_footprint_bytes()
}

/// **What this process has allocated through the Metal device now** (`MTLDevice.currentAllocatedSize`), or `None`
/// where there is no device or this is not an Apple silicon build: the part of [`process_footprint_bytes`] that is
/// the device's, read at the same instant as the footprint it comes off.
#[must_use]
pub fn device_allocated_bytes() -> Option<u64> {
    crate::platform::device_allocated_bytes()
}

/// What the open-time probes of the device this process opened answered ([`note_opened_probe`]): zero before a device
/// with matrix units is opened, else bit 0 set, bit 1 the hand-mapped operand layout, bit 2 an ordered accumulation.
static OPENED_PROBE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The working set the opened device recommends (`recommendedMaxWorkingSetSize`), noted with [`OPENED_PROBE`].
static OPENED_WORKING_SET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Records the probe answers and the recommended working set of the device whose kernels were just built and
/// self-tested.
// called only where the Metal kernels are built
#[cfg_attr(
    not(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
pub(crate) fn note_opened_probe(hand_layout: bool, ordered: bool, working_set: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    OPENED_WORKING_SET.store(working_set, Relaxed);
    OPENED_PROBE.store(
        1 | u8::from(hand_layout) << 1 | u8::from(ordered) << 2,
        Relaxed,
    );
}

/// **The class of the device this process opened, by what its open-time probes answered** (tests: the key of a golden
/// file, as NVIDIA's goldens are keyed by architecture): the matrix unit's operand layout (`hand` mapped, or `plain`)
/// and its accumulation (`ordered`, or `unordered`), or `None` before a device with matrix units is opened.
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub(crate) fn opened_device_class() -> Option<&'static str> {
    let probe = OPENED_PROBE.load(std::sync::atomic::Ordering::Relaxed);
    if probe & 1 == 0 {
        return None;
    }
    Some(match (probe & 2 != 0, probe & 4 != 0) {
        (true, true) => "hand-ordered",
        (true, false) => "hand-unordered",
        (false, true) => "plain-ordered",
        (false, false) => "plain-unordered",
    })
}

/// **The read rates measured on one device, by what it answers at its open** (`(hand-mapped layout, ordered
/// accumulation, the working set it recommends, drive bytes a second, device bytes a second)`), never by a family
/// name. The two probes name the matrix unit's class and the working set the memory the device was built with, so a
/// row is the measured machine's configuration and nothing else's: another device of the class, with other memory,
/// answers no row and the host's plan takes its safe order (`reason=no-estimate`). A row is added with the
/// measurement that states it (`evidence/TF-P02-104/apple-stream-rates-20261121.md`):
///
/// - hand-mapped, unordered, 115,448,725,504 B (the M5 Max this project measures on). Drive: Bielik 7B's 3.33 GB of
///   streamed layers read in about 0.42 s a step with the leaf check and the file cache off (`F_NOCACHE`, since
///   withdrawn), the step's whole time, so at least 7.9 GB/s. Device: the weight bytes a plain decode pass reads over
///   the pass's time, Bielik 7B Q4_K_M whole (4,500,914,176 B) at 81.0 tok/s rested, one client, speculation off:
///   3.645e11 B/s, an effective figure that carries the pass's whole compute (the host's estimate divides weight
///   bytes by it), measured on one Q4_K model and applied to every model on this device.
///
/// No probe reads the drive: a machine of this exact configuration with another drive gets this row, an estimate's
/// error and never a refusal.
const STREAM_READ_RATES: &[(bool, bool, u64, f64, f64)] =
    &[(true, false, 115_448_725_504, 7.9e9, 3.645e11)];

/// **The read rates this backend states for the device it opened** (`(drive, device)`, bytes a second), `None`
/// before a device is opened and for a device no row of [`STREAM_READ_RATES`] names: the host's plan estimates a
/// streamed order's decode rate from them (the owner's "measure and choose" of 2026-11-21) and takes the order that
/// streams less where none is stated.
#[must_use]
pub fn stream_read_rates() -> Option<(f64, f64)> {
    use std::sync::atomic::Ordering::Relaxed;
    rates_of(OPENED_PROBE.load(Relaxed), OPENED_WORKING_SET.load(Relaxed))
}

/// **The prompt attention kernels a bound is stated for**: each is cut at its own row of [`PROMPT_ATTENTION_BOUNDS`],
/// since a figure fitted on one kernel's walk says nothing of another's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PromptAttentionKernel {
    /// The paged prompt attention of the dense, hybrid and streamed passes (`attention_prefill_paged`).
    Paged,
    /// Gemma 4's own prompt walk (`gemma4_attention_prompt`).
    Gemma4Walk,
}

/// **The bound on one dispatch of a prompt attention, by what the device answered at its open and by the kernel**
/// (`(hand-mapped layout, ordered accumulation, the working set it recommends, kernel, query heads x 64-row groups x head
/// width)`), as [`STREAM_READ_RATES`] is keyed: a dispatch past it is cut into pieces
/// (`kv_stream::prompt_attention_pieces`), no row cuts none. **The figures are fitted, not derived.**
///
/// - [`PromptAttentionKernel::Paged`], 32,768 (`evidence/TF-P02-104/apple-prompt-attention-pieces-20261125.md`): on the
///   M5 Max a 512-row pass's f16 attention at head width 256 ran 61 % slower for the 27B's 24 heads (192 groups) and not
///   for the 4B's 16 (128 groups), and at width 128 the 11B's 256 groups ran whole fastest; 32,768 is where those three
///   files fall on the right side. Its exact place between 128 and 192 groups at width 256 is not measured. It cuts every
///   cache format's attention: the MXFP4's FP8 cache, measured not slower cut.
/// - [`PromptAttentionKernel::Gemma4Walk`], 131,072: the 31B's full layers (32 heads of 512) walk a 512-row pass whole.
///   Under the paged kernel's figure they walked pieces of 128 rows. On the M5 Max (2026-12-16, diagnostic, a 512-row
///   pass of the full layer, two row groups, serial) one piece of 512 took 60.9 ms at the 64K end where four of 128 took
///   68.0 (29.6 against 33.6 ms at the 32K end) (`evidence/TF-P02-104/apple-gemma4-prompt-by-kind-20261216.md`).
#[cfg_attr(
    not(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
const PROMPT_ATTENTION_BOUNDS: &[(bool, bool, u64, PromptAttentionKernel, u32)] = &[
    (
        true,
        false,
        115_448_725_504,
        PromptAttentionKernel::Paged,
        32_768,
    ),
    (
        true,
        false,
        115_448_725_504,
        PromptAttentionKernel::Gemma4Walk,
        131_072,
    ),
];

/// **The bound the opened device states for one dispatch of `kernel`'s prompt attention** ([`PROMPT_ATTENTION_BOUNDS`]),
/// `None` before a device is opened and for a device or kernel no row names (its dispatches are not cut).
#[cfg_attr(
    not(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
#[must_use]
pub(crate) fn prompt_attention_bound(kernel: PromptAttentionKernel) -> Option<u32> {
    use std::sync::atomic::Ordering::Relaxed;
    bound_of(
        OPENED_PROBE.load(Relaxed),
        OPENED_WORKING_SET.load(Relaxed),
        kernel,
    )
}

/// The row of [`PROMPT_ATTENTION_BOUNDS`] the recorded answers name.
#[cfg_attr(
    not(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
fn bound_of(probe: u8, working_set: u64, kernel: PromptAttentionKernel) -> Option<u32> {
    if probe & 1 == 0 {
        return None;
    }
    let (hand_layout, ordered) = (probe & 2 != 0, probe & 4 != 0);
    PROMPT_ATTENTION_BOUNDS
        .iter()
        .find(|row| {
            row.0 == hand_layout && row.1 == ordered && row.2 == working_set && row.3 == kernel
        })
        .map(|row| row.4)
}

/// The row of [`STREAM_READ_RATES`] the recorded answers name.
fn rates_of(probe: u8, working_set: u64) -> Option<(f64, f64)> {
    if probe & 1 == 0 {
        return None;
    }
    let (hand_layout, ordered) = (probe & 2 != 0, probe & 4 != 0);
    STREAM_READ_RATES
        .iter()
        .find(|row| row.0 == hand_layout && row.1 == ordered && row.2 == working_set)
        .map(|row| (row.3, row.4))
}

#[cfg(test)]
mod prompt_attention_bound_tests {
    use super::PromptAttentionKernel::{Gemma4Walk, Paged};

    /// **A device's bound is found by what it answered at its open and by the kernel, and no device, another class or
    /// another memory states one.** Mutation: answer the row for any opened device, any device of the class, before one
    /// is opened, or one kernel's row for the other.
    #[test]
    fn only_the_measured_device_states_a_bound() {
        for (kernel, bound) in [(Paged, 32_768), (Gemma4Walk, 131_072)] {
            assert_eq!(super::bound_of(0, 115_448_725_504, kernel), None);
            assert_eq!(super::bound_of(1 | 2, 115_448_725_504, kernel), Some(bound));
            assert_eq!(super::bound_of(1 | 2 | 4, 115_448_725_504, kernel), None);
            assert_eq!(super::bound_of(1, 115_448_725_504, kernel), None);
            assert_eq!(super::bound_of(1 | 2, 34_359_738_368, kernel), None);
        }
    }
}

#[cfg(test)]
mod stream_rate_tests {
    /// **A device's rates are found by what it answered at its open, and no device, another class or another
    /// memory states none.** Mutation: answer the row for any opened device, for any device of the class, or before
    /// one is opened: this fails.
    #[test]
    fn the_rates_are_the_row_the_opened_device_names() {
        const MEASURED: u64 = 115_448_725_504;
        assert_eq!(super::rates_of(0, MEASURED), None, "no device opened");
        assert_eq!(
            super::rates_of(1 | 2, MEASURED),
            Some((7.9e9, 3.645e11)),
            "hand-mapped, unordered, the measured memory"
        );
        assert_eq!(
            super::rates_of(1 | 2, MEASURED / 4),
            None,
            "the class with other memory: not measured"
        );
        assert_eq!(super::rates_of(1 | 4, MEASURED), None, "ordered: no row");
        assert_eq!(super::rates_of(1 | 2 | 4, MEASURED), None);
        assert_eq!(super::rates_of(1, MEASURED), None);
    }
}

/// The host memory this backend holds for parts the device's price already charges
/// ([`host_bytes_priced_on_device`]).
static HOST_PRICED_ON_DEVICE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// **The host memory this backend holds now for parts the device's price already charges**: the walk tables of
/// every attached DSpine drafter (762,839,040 B for the published drafter of the Qwen 3.8 27B), host heap the
/// engine reads in place and `crate::dspine::dspine_fixed_bytes` charges with the drafter's device part (on a Mac
/// that memory is the device's too). It is inside the process's footprint and outside the device's counter, so a
/// reader of [`process_footprint_bytes`] takes it off, or the tables are charged twice.
#[must_use]
pub fn host_bytes_priced_on_device() -> u64 {
    HOST_PRICED_ON_DEVICE.load(std::sync::atomic::Ordering::Relaxed)
}

/// **Host memory held for a part the device's price charges**, counted in [`host_bytes_priced_on_device`] from its
/// making to its drop.
#[derive(Debug)]
pub(crate) struct HostPricedOnDevice(u64);

impl HostPricedOnDevice {
    #[cfg_attr(
        not(all(
            feature = "apple-gpu",
            any(target_os = "macos", target_os = "ios"),
            target_arch = "aarch64"
        )),
        allow(dead_code)
    )]
    pub(crate) fn holding(bytes: u64) -> Self {
        HOST_PRICED_ON_DEVICE.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        Self(bytes)
    }
}

impl Drop for HostPricedOnDevice {
    fn drop(&mut self) {
        HOST_PRICED_ON_DEVICE.fetch_sub(self.0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Everything this backend declares for a device with these facts, or for no device at all.
///
/// Built from [`DeviceCapabilities::minimal`], which states every field at its refusing value, and
/// widened only by what the device's facts make true. With no facts — no Metal device in this
/// build or on this machine — it stays minimal.
#[must_use]
pub fn apple_capabilities(facts: Option<&DeviceFacts>) -> DeviceCapabilities {
    let mut capabilities = DeviceCapabilities::minimal();
    let Some(facts) = facts else {
        return capabilities;
    };
    // ABI 42 group 39: the reason of the last refusal of the device (`crate::reason`).
    capabilities.refusal_reason = true;
    // ABI 41 group 38: seats taken and given back (`crate::executor::AppleBackend::acquire_seat`).
    capabilities.seat_lifecycle = true;
    // ABI 50: the one-budget pool (`WorkspacePolicyRepr::POOL_ONE_BUDGET`, `placement::pool_mode`):
    // the dense and hybrid engines cut their pool under one byte budget `P` and draw every record
    // a sequence holds from it.
    capabilities.one_budget_pool = true;
    capabilities.limits = DeviceLimits {
        total_memory_bytes: facts.recommended_working_set_bytes,
        // A single buffer can never be larger than the working set `alloc` enforces.
        max_allocation_bytes: facts
            .max_buffer_bytes
            .min(facts.recommended_working_set_bytes),
        // Dispatches finish inside each call; the backend exposes no asynchronous queue depth.
        max_workgroup_size: 0,
        max_queue_depth: 0,
    };
    // One tier: the report describes memory the CPU and the GPU share. A Metal device without
    // unified memory would need a second tier and a bus this report does not describe, so it is
    // not declared — such a device (an AMD GPU in an Intel Mac) is below family 7 and refused at
    // open in any case.
    capabilities.placement_capabilities = facts.unified_memory;
    // ABI group 13: a sealed model's manifest and chunks accepted into one Metal buffer, verified
    // leaf by leaf (`crate::model_load`). Declared with the device, because the arena is that
    // device's memory; the profiles and encodings it admits are the ones its kernels compute.
    capabilities.model_artifact_load = facts.unified_memory;
    // ABI 10 group 14 (ADR-0031, report format 2 since ABI 29): the device's Metal registry ID.
    capabilities.opened_device_identity = facts.unified_memory;
    // ABI 15 group 19 (ADR-0040 and its amendment of 2026-10-06): a model past the one memory
    // streams its top layers from an unnamed spill file through two staging slots, every leaf
    // compared with the manifest before the GPU reads it (`crate::tiers`). Only one memory streams
    // here: its window and tail are charged against the same memory as the resident layers.
    capabilities.weight_streaming = facts.unified_memory;
    // ABI groups 15 and 16 (TF-P02-077 slice S2): the seats of a workspace over one shared paged
    // pool (`crate::seats`), a batched decode over named seats, and the serving-support words.
    // The prefix store of group 16 is kept (`crate::executor::park_words`, ADR-0055 swap); only
    // `graft_prefix_bytes` answers a miss, as on AMD.
    capabilities.model_execution_state = facts.unified_memory;
    capabilities.serving_support = facts.unified_memory;
    // ABI 13 group 17 (ADR-0038): `step_rows`, the batched decode of group 15 with each row written
    // into the caller's own storage (`AppleBackend::step_rows`).
    capabilities.model_step_rows = facts.unified_memory;
    // ADR-0043 whole-input encoding and ABI 19 mean pooling on verified resident encoder profiles.
    capabilities.model_encode = facts.unified_memory;
    capabilities.model_encode_mean = facts.unified_memory;
    // ABI 68 (ADR-0013 amendment of 2026-12-01 on the first position): the post-norm cross-encoder (profile kind 15,
    // `crate::post_norm`) answers the first position's hidden row; the declaration is the device's, so any other
    // engine refuses the code `UNSUPPORTED` before any work (`plugin::encode`).
    capabilities.model_encode_first = facts.unified_memory;
    // ADR-0045: the ABI 18 tensor graph group. `crate::graph_host` and `executor::graph_words` load
    // an `onnx-graph` head admitted by the shared GPU table at f32 and `crate::graph_engine` runs
    // its program, one dispatch a node; `plugin::tensor_graph_table` offers `begin_graph_load`
    // and `run_graph`.
    capabilities.tensor_graph = facts.unified_memory;
    // ABI 67 group 47 (ADR-0013 amendment of 2026-12-01 on graph calls in flight): a graph call committed and kept
    // under its ticket on the seats `slot` to `slot + n`, collected later (`executor::graph_words::enqueue_graph`), at
    // most two on the backend. The bridge declares the group absent for a worker-hosted plugin.
    capabilities.tensor_graph_async = facts.unified_memory;
    // ABI 20 group 22 speculative verification: every row of the verify pass is the row a single
    // step answers (the multi-row vector products and the decode attention, TF-P02-096). The
    // drafter words run the model's own MTP head beside the hybrid engine (S4a).
    capabilities.speculative_verify = facts.unified_memory;
    capabilities.speculative_draft = facts.unified_memory;
    // ABI 30 group 31 (ADR-0058 section 7): `prefill_rows` runs the chunks one after another through
    // the engine's own prompt passes; no pass packs several chunks.
    capabilities.batched_prefill = facts.unified_memory;
    // ABI 72 group 48 (ADR-0013 amendment of 2026-12-04): one seat's consecutive prompt chunks in one word, joined into
    // one call of the engine's prompt passes where the chunks are whole passes (Gemma 4's passes then run behind one
    // another on the device), else one chunk after another; bit for bit the chunks one a word either way.
    capabilities.prompt_chunk_run = capabilities.batched_prefill;
    // ABI 78 group 50 (ADR-0013 amendment of 2026-12-08): the host's side rows of a step, the n-gram table's rows of a
    // routed-stream model's next step word (schedule class 5, the Metal Stream program, TF-P02-140); every other model's
    // engine refuses them, and the host stages them only for a model that reads them.
    capabilities.step_side_rows = facts.unified_memory;
    // ABI 32/33 group 33 (ADR-0063): a flagged step, chunk or verify run answers the pick of its row
    // (`GreedyPickRepr::of_row`), computed on the device by `pick_rows_f32` in the pass's command
    // buffer on the dense and the hybrid engine, so the row never reaches the host (the Whisper
    // decoder picks its rows on the host by the same rule).
    capabilities.greedy_rows = facts.unified_memory;
    capabilities.greedy_verify = facts.unified_memory;
    // ABI 45 group 42 (ADR-0013 amendment of 2026-11-10): a step or a verify run of kind `2` answers
    // the sampled pick of its row (`SampledPickRepr::of_row` under the entry's parameters), drawn on
    // the device by `sample_rows_f32` in the pass's command buffer on the dense and the hybrid
    // engine, so the row never reaches the host (the Whisper decoder draws its rows on the host by
    // the same definition).
    capabilities.sampled_rows = facts.unified_memory;
    // ABI 46: a verify run of kind `3` judges its drafted tokens by rejection sampling (`SpeculativePickRepr::of_row`) on
    // the device by `judge_rows_f32` in the pass's command buffer, and a selecting drafter answers drawn drafts.
    capabilities.speculative_sampling = facts.unified_memory;
    // ABI 71 (ADR-0013 amendment of 2026-12-04): a record's soft-cap (Gemma 4's 30) is applied to its row before the
    // draw, on the device by `soft_cap_rows_f32` ahead of `sample_rows_f32` (`tenta-soft-cap` v2, bit for bit, the
    // subnormals rounded in integers where the GPU flushes them), and on the host by `SampledPickRepr::of_row` where a
    // decoder draws its rows there.
    capabilities.sampled_soft_cap = facts.unified_memory;
    // ABI 21 group 23 device span is declared absent: one model runs on one Metal device.
    capabilities.device_span = false;
    // ABI 22 group 24 compute-precision plan (ADR-0050): the FP8 E4M3 key-value cache pair and the
    // prompt pass are real choices (`crate::precision`); every other role computes the model's own
    // arithmetic, so a host that requires a lossy one is refused before the load.
    capabilities.compute_precision = true;
    // ABI 23 group 25: this backend runs no tensor-parallel group, so it offers no tensor span.
    capabilities.tensor_span = false;
    // ABI 24 group 26: with no group, every model is one device's; no composition word.
    capabilities.tensor_composition = false;
    // ABI 25 group 27: with no group of its own, this backend joins none across instances.
    capabilities.tensor_exchange = false;
    // ABI 26 group 28 (ADR-0052): the dense engine shares prompt-prefix blocks of its paged pool
    // between seats with no copy (`crate::executor::share_words`); the hybrid engine and the
    // encoder answer every publish 0, so declaring the group is true for the backend and a miss for
    // those models.
    capabilities.cache_sharing = facts.unified_memory;
    // ABI 73 (ADR-0013 amendment of 2026-12-05 on handles at their own end): a Gemma 4 seat of ring lanes shares each
    // lane from its head, so its handle attaches only at its end, as AMD's and NVIDIA's. It means something only beside
    // `cache_sharing`, and the host takes the end rule only for a model whose layers name a window: on this backend
    // Gemma 4 alone, so every other model keeps its tree of blocks.
    capabilities.prefix_at_own_end = capabilities.cache_sharing;
    // ABI 27 group 29 (ADR-0053): the hybrid engine keeps one snapshot page of recurrent state in
    // host memory with each prefix handle (`crate::executor::snapshot_words`); declared with the
    // group it extends, and a miss for a model whose seats rewind.
    capabilities.recurrent_snapshots = facts.unified_memory;
    // ABI 28 group 30 (ADR-0054): the dense and hybrid engines read a published handle's blocks (and
    // snapshot page) out of the shared-storage caches and write them back into an empty seat; a
    // model whose seats share nothing answers a miss.
    capabilities.prefix_transfer = facts.unified_memory;
    // ABI 49 group 43: a seat's context moved out and back in windows, straight from the seat with
    // nothing staged (`crate::executor::seat_image_words`): the dense engine by block-aligned
    // ranges, the hybrid engine whole; a model whose seats hold no paged blocks answers a miss.
    capabilities.seat_image = facts.unified_memory;
    // ABI 54 group 44 (ADR-0069 step 3): groups 30's and 43's images moved between the shared-storage
    // caches and host regions the host registered, over the shared book and job table
    // (`crate::executor::transfer_async_words`); a copy is a `memcpy` done in the word that enqueues it. The
    // bridge declares the group absent for a worker-hosted plugin.
    capabilities.prefix_transfer_async = facts.unified_memory;
    // ABI 66 group 46 (ADR-0013 amendment of 2026-11-22): the directory a load's own unnamed disk files are made in,
    // set before its first write (`crate::executor::AppleBackend::set_disk_directory`), declared with the model
    // artifact load it extends; the key/value disk tier that makes its file there is plan role `kv-disk-store`.
    capabilities.disk_directory = facts.unified_memory;
    // ABI 31 group 32 (ADR-0060): the speech encoder keeps a window's cross keys and values in the
    // seat, and the decoder's steps attend to them (`crate::whisper`,
    // `crate::executor::speech_words`).
    capabilities.speech_window = facts.unified_memory;
    // ABI 35 group 34 (ADR-0013 amendment of 2026-11-01): a Piper voice sealed as a `piper-vits`
    // model speaks through `get_voice` and `synthesize` (TF-P02-082).
    capabilities.speech_synthesis = facts.unified_memory;
    // ABI 87 group 51 (ADR-0013 amendment of 2026-12-17, ADR-0071): a sealed VoxCPM2 speaks a patch a row through
    // `get_speech_patches`, `encode_reference`, `prefill_speech` and `step_speech_rows`, its seats' keys, values and
    // stream state records of `P` (`crate::voxcpm2`, `executor::patch_words`).
    capabilities.speech_patches = facts.unified_memory;
    // ABI 36 group 35 (ADR-0064): tickets for the batched step and the encoder, one in flight per
    // executable (`executor::async_words`).
    capabilities.async_step = true;
    // ABI 44 group 41: `enqueue_step_greedy` leaves a greedy decode round of Gemma 4's dense engine or of the hybrid
    // engine's Stream program on the device behind the one before it, the second reading its tokens from the first's
    // picks there (`executor::chained_words`, `max_in_flight` 2); every other model, and a pool with a store below it or
    // short of backed blocks, answers `BUSY`.
    capabilities.chained_greedy = true;
    // ABI 79 group 50 (ADR-0013 amendment of 2026-12-10): a routed-stream model's chained round reads its tokens from the
    // previous picks on the device, its pass waiting on a shared event before the first n-gram layer until the host
    // stages the side rows behind it (`hybrid::chained`); declared beside `step-side-rows` and `chained-greedy` alone.
    capabilities.side_rows_behind = capabilities.step_side_rows && capabilities.chained_greedy;
    // ABI 38 group 36 (ADR-0065, ADR-0013 amendment of 2026-11-01 on tower attachment): a Qwen3-VL
    // tower (`crate::vision`) leaves image rows in its seats and `attach_tower` lets the hybrid
    // text model take them (`crate::executor::tower_words`). Declared with `tower_attachment_table`
    // in `plugin::tables`.
    capabilities.tower_attachment = facts.unified_memory;
    // ABI 39 group 37 (ADR-0013 amendment of 2026-11-01): `share_graph_weights` lets a graph file
    // served at several sizes hold one weights span (`executor::graph_words`).
    capabilities.shared_graph_weights = facts.unified_memory;
    capabilities
}

/// The scopes this backend confirms for a device with these facts: `MemoryAndCopy`, or nothing
/// without a device.
/// The versioned operator profile this backend confirms `CoreInference` for: the AMD backend's.
pub const APPLE_OPERATOR_PROFILE: &str = "llm-decoder";

/// The version of [`APPLE_OPERATOR_PROFILE`] this backend confirms.
pub const APPLE_OPERATOR_PROFILE_VERSION: u32 = 1;

#[must_use]
pub fn apple_scopes(facts: Option<&DeviceFacts>) -> ConfirmedScopes {
    let mut scopes = ConfirmedScopes::new();
    if let Some(facts) = facts {
        scopes.confirm(ComplianceScope::MemoryAndCopy);
        // PM answer Q4 (2026-10-06): the executable group as the AMD backend implements it — the
        // region is the resident model's step, compiled from no artifact — confirmed under the same
        // operator profile. Only a unified-memory device loads a model here, so only it runs one.
        if facts.unified_memory
            && let Ok(profile) =
                OperatorProfileRef::new(APPLE_OPERATOR_PROFILE, APPLE_OPERATOR_PROFILE_VERSION)
        {
            scopes.confirm(ComplianceScope::CoreInference(profile));
        }
    }
    scopes
}

/// `Programmable`: the queues and memory are this backend's own, not a vendor graph compiler's.
#[must_use]
pub const fn apple_adapter_class() -> AdapterClass {
    AdapterClass::Programmable
}

/// What this backend can do with another path's memory and fences: nothing.
/// `import_external_memory` refuses, and no peer is named.
pub const APPLE_INTEROP: &[InteropCapability] = &[];

/// The presence predicates a device with these facts satisfies, through the ABI's own rule.
#[must_use]
pub fn declared_predicates(facts: Option<&DeviceFacts>) -> PredicateSet {
    predicates_of(
        &apple_capabilities(facts),
        &apple_scopes(facts),
        &apple_adapter_class(),
        APPLE_INTEROP,
    )
}

#[cfg(all(
    test,
    feature = "apple-gpu",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod footprint_tests {
    /// **The process's footprint is the kernel's figure for this process**: 64 MiB of fresh anonymous pages written word
    /// by word with values that do not compress raise it by that, within 8 MiB (other threads of the test binary allocate
    /// meanwhile).
    ///
    /// **Mutation.** Read the virtual size of `task_vm_info`: the mapping is counted before the first reading and the
    /// rise is not the pages' write, so this fails. The resident size and the internal size rise by the same pages
    /// here, so this test does not tell them from the footprint.
    #[test]
    fn the_footprint_rises_by_what_the_process_touches() {
        const TOUCHED: usize = 64 << 20;
        // other tests of this binary allocate and free meanwhile (its host tests all run in a few hundredths of a
        // second): one quiet attempt is the proof, the attempts 10 ms apart for up to a second
        let mut rises = Vec::new();
        for _ in 0..100 {
            let rise = {
                // pages of the test's own, mapped fresh: the heap may hand back pages another test dirtied and freed,
                // which the footprint already counts
                let mut pages = crate::ffi::AnonymousPages::map(TOUCHED / 8)
                    .expect("the system maps the pages");
                let before =
                    super::process_footprint_bytes().expect("the kernel answers the footprint");
                // every word written with a different value: a page of one value compresses to nearly nothing under
                // the system's memory pressure, and the footprint counts a compressed page at its compressed size
                let mut state = 0x9e37_79b9_7f4a_7c15_u64;
                for word in pages.words_mut() {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    *word = state;
                }
                let after =
                    super::process_footprint_bytes().expect("the kernel answers the footprint");
                drop(pages);
                after.saturating_sub(before)
            };
            rises.push(rise);
            if rise.abs_diff(TOUCHED as u64) < 8 << 20 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(
            rises
                .last()
                .is_some_and(|rise| rise.abs_diff(TOUCHED as u64) < 8 << 20),
            "the footprint rose by {rises:?} B across {TOUCHED} B touched"
        );
    }

    /// **Host memory a device's price charges is counted while it is held and no longer.**
    #[test]
    fn host_memory_the_device_prices_is_counted_while_held() {
        let before = super::host_bytes_priced_on_device();
        let held = super::HostPricedOnDevice::holding(762_839_040);
        assert_eq!(super::host_bytes_priced_on_device() - before, 762_839_040);
        drop(held);
        assert_eq!(super::host_bytes_priced_on_device(), before);
    }
}

/// **The rows of NemoChonk Nano's longest prompt pass on the matrix units.** The chunks of several seats share one, and a
/// row's bits do not depend on the pass that holds it.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub const NANO_PROMPT_ROWS: usize = crate::nano_price::PROMPT_ROWS;

/// **The most prompt chunks of NemoChonk Nano one pass holds that can stop at a block's end** (ABI 80 and 82): each walks a
/// copy of its seat's state. A pass of more runs whole.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub const NANO_CUT_CHUNKS: usize = crate::nano_price::CUT_SEATS;

/// **The most rows a verify of one seat of NemoChonk Nano holds**: its last token's and three drafts'.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub const NANO_VERIFY_ROWS: usize = crate::nano_price::WAITING_ROWS;

/// **What a drafting seat of NemoChonk Nano takes of the one budget** beside its state and its extents: the room the rows of a
/// verify wait in, in whole pages of an Apple GPU. What the prediction head keeps lies in the extents.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub const NANO_DRAFTING_BYTES: u64 = crate::nano_price::drafting_record_bytes(16_384);

/// One verification record and one mixer's ring, paid when a seat drafts.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub const NANO_MIXER_SEAT_BYTES: u64 =
    NANO_DRAFTING_BYTES + crate::nano_price::mixer_record_bytes(16_384);

/// The complete fixed device allocation for a BF16 Nano mixer besides its target.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub const NANO_MIXER_FIXED_BYTES: u64 = crate::nano::mixer_fixed_bytes(16_384, false);

/// The complete fixed device allocation for a four-bit Nano mixer besides its target.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub const NANO_MIXER_AFFINE_BYTES: u64 = crate::nano::mixer_fixed_bytes(16_384, true);

/// The mixer's ring replaces the position-wise embedded head cache.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
#[must_use]
pub const fn nano_mixer_budget(positions: usize) -> u64 {
    use crate::nano_price::{extent_record_bytes, extents, state_record_bytes};
    state_record_bytes(16_384)
        + extents(positions) as u64 * extent_record_bytes(16_384, false)
        + NANO_MIXER_SEAT_BYTES
}

/// **The least of the one budget a lone request of `positions` positions drafts in** on NemoChonk Nano, in whole pages of an Apple GPU:
/// a pool that holds less serves it only without the prediction head, whose rows lie in the same extents.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
#[must_use]
pub const fn nano_drafting_budget(positions: usize) -> u64 {
    crate::nano_price::drafting_budget(positions, 16_384)
}

/// **What NemoChonk Nano's prediction head takes once beside its image**: the coarse copy of the output matrix its tokens are
/// chosen by, and the buffers of a draft, in whole pages of an Apple GPU.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub const NANO_HEAD_BESIDE_BYTES: u64 = crate::nano_price::head_beside_bytes(16_384, false);

/// Additional buffers for the original Nano release's prediction head, in device pages.
/// The vocabulary uses the target's BF16 matrix directly.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub const NANO_EMBEDDED_HEAD_BESIDE_BYTES: u64 = crate::nano_price::head_beside_bytes(16_384, true);

/// Device pages holding the embedded prediction image and its metadata. The 152 bytes
/// of version 2 take one alignment unit in the same arena, after the image.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
#[must_use]
pub const fn nano_embedded_head_arena_bytes(image_bytes: u64) -> u64 {
    image_bytes
        .saturating_add(tenta_execution_artifact::NANO_MTP_ALIGN)
        .div_ceil(16_384)
        .saturating_mul(16_384)
}

/// **The packed prompt calls the Stream program cuts at its layers' ends** (ABI 82, the ADR-0013 amendment of 2026-12-11
/// on a packed call's cut): `(runs, least)`, at most `runs` chunks, the records its cut pass walks
/// (`stream_program::cut_walked_records` of the prompt pass `chunk` and the widest pass the load runs, `widest`, never
/// past the packed pass's own runs), none shorter than `least` rows (a shorter chunk takes the decode tile and a pass of
/// its own). `None` where the cut walks one record: a packed call is never cut there.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
#[must_use]
pub fn packed_cut_runs(chunk: u64, widest: u64) -> Option<(usize, usize)> {
    let runs = crate::stream_program::cut_walked_records(chunk, widest.max(chunk))
        .min(crate::hybrid::stream::PACKED_PROMPT_RUNS_MOST);
    (runs > 1).then_some((runs, crate::kernels::MPP_MIN_TOKENS as usize))
}
