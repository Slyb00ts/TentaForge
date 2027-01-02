// =============================================================================
// File: backend.rs
// Description: The one file of this binary that names a backend crate. Everything else reaches the
//              device through here, so a second backend is one file to write rather than a search.
// Example: use crate::backend::{WINDOW_SHAPE, open_primary_context};
// =============================================================================

//! **The binary's whole view of a backend, written down in one place.**
//!
//! `ADR-0005` §4a, in the wording the PM corrected on 2026-08-25: a measured number enters the gate
//! matrix when its label is stamped by the serving entry over an attested device **and** when no
//! file of the binary outside the adapter names a `tenta_backend_*` element. The second half was
//! false — thirty-eight lines across four files — and this module is what makes it true.
//!
//! **What this is.** A list. Every type, constant and function this binary needs from a device
//! backend, in one file, so that the surface a second backend must provide can be read rather than
//! discovered. `PLAYBOOK-HARDWARE.md` names nine capabilities; this is the same list expressed as
//! Rust, and the two are meant to be compared.
//!
//! **And since ADR-0034 Stage 3 S8 the list is short, because the interesting half became the
//! plugin ABI.** The model is admitted, placed, sealed, prefilled and decoded through
//! `tenta-serving`'s adapter over that ABI; no prefill, decode, batched step, seat, prefix, pool,
//! placement or weight call is left in this binary. What stays here is registration — the one
//! place that must name a backend, because naming one is what registration *is* — which card to
//! open, the attestation `ADR-0005` requires the backend to stamp, the cache-encoding catalogue,
//! the wrong-answer probe report, the shape constants the workspace plan is written in, and — until
//! group 18 can size a model by its profile — the device and host bytes of a pinned drafter
//! ([`drafter_device_bytes`], [`drafter_host_bytes`], from the registration's capability module).
//!
//! **What this is not, said plainly so nobody reads more into it.** These are still the AMD
//! backend's concrete types, re-exported. The binary is not backend-agnostic because this file
//! exists — it is backend-*single-sited*, which is a smaller and different claim. What makes a
//! second backend a plugin rather than a second binary is the ABI, not this file.
//! `INVENTORY.md` §2.2 has the measurement this replaces; `PLAN.md` has the order.
//!
//! **Why a re-export and not a trait, for what is left.** A trait written before the second
//! backend exists is a guess at what the second backend needs, and the surface below is now small
//! enough that the guess would cost more than it buys: four of the eight functions read a card
//! reading or an identity, and two shape constants would be an ABI field each.
//!
//! **The rule that keeps it one file** is `the_binary_names_its_backend_in_one_place` at the bottom
//! of this file. It is a source census, and that is the right instrument here for once: the
//! invariant *is* a property of the source text, not a behaviour a census is standing in for.

/// **Large host blocks are mapped pages, given back at their free, on macOS**
/// ([`tenta_backend_apple_gpu::host_alloc`]): the system allocator there kept a freed drafter's
/// source and image (3.2 GB on the M4) as the server's dirty pages until memory pressure, and the
/// key and value pool was cut as if they were held for good.
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
#[global_allocator]
static HOST_ALLOCATOR: HostAllocator = HostAllocator;
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
use tenta_backend_apple_gpu::HostAllocator;

// ---------------------------------------------------------------------------
// Placement, pools and the cache — what `TF-P02-068` decides at start-up.
// ---------------------------------------------------------------------------

/// **The shape the served-window rule is written in, from this backend's two constants.**
///
/// `KV_BLOCK_POSITIONS` is how many positions one block of the key and value pool holds — the
/// conversion the rule makes from the `blocks` the backend reports, and a figure
/// `PlacementReportRepr` does not carry — and `CHUNK_TOKENS` is one prefill chunk: the padding
/// admission charges an engine that declares no minimum, and the shortest window a server answers
/// in. Neither crosses the ABI yet (TF-P02-068 slice S5), so this is where the binary hands the
/// backend's figures to the rule.
///
/// **The asks are not here any more.** `KvPoolSize` and `WeightsOnCard` — what
/// `--vram-budget`/`--kv-positions` and `--weights-on-card` become — were re-exported from the
/// backend on this line until TF-P02-068 phase C, slice S4. They are the host half of placement's
/// (`tenta-placement-host`) and this binary takes them, with the window rule and the per-model
/// division, from `tenta_serving::placement`; they cross the ABI inside `WorkspacePolicyRepr`
/// as two words the backend resolves. `the_binary_names_its_backend_in_one_place` refuses them
/// here, so a backend's own copy of the vocabulary cannot come back by this road.
///
/// **The window shape of the selected backend** (ADR-0039 amendment of 2026-10-06): the block and
/// the prompt pass its own group-18 placement report answers (`block_positions`, and ABI 19's
/// `prefill_chunk_positions`).
///
/// # Errors
///
/// A block or a pass of no positions: a backend that cuts no pool runs no model a window is sized
/// for.
pub(crate) fn window_shape(
    block_positions: u64,
    prefill_chunk_positions: u64,
) -> std::io::Result<tenta_serving::placement::WindowShape> {
    use std::num::NonZeroUsize;
    let whole = |positions: u64, what: &str| {
        usize::try_from(positions)
            .ok()
            .and_then(NonZeroUsize::new)
            .ok_or_else(|| {
                std::io::Error::other(format!(
                    "the backend reports a {what} of {positions} positions: it runs no model this \
                     binary can size a window for"
                ))
            })
    };
    Ok(tenta_serving::placement::WindowShape::new(
        whole(block_positions, "pool block")?,
        whole(prefill_chunk_positions, "prompt pass")?,
    ))
}

/// **The window shape a report answered, as a type a caller carries it in** (ADR-0061
/// prerequisite P1: a replica group plans every replica's card before it seals any, so it keeps
/// each card's shape until that replica's seal). A name for the type and never a road to a value:
/// the only shapes are [`window_shape`]'s, and no caller writes `ReportedWindow::` (held by
/// `the_binary_names_its_backend_in_one_place`).
pub(crate) type ReportedWindow = tenta_serving::placement::WindowShape;

impl crate::plugin_session::PlacementReports {
    /// The window shape: the backend's own block, and the pass this host cuts ([`window_shape`]).
    pub(crate) fn window(&self) -> std::io::Result<tenta_serving::placement::WindowShape> {
        window_shape(self.capabilities.block_positions, self.serving_pass())
    }

    /// **The blocks a whole pool of `seats` seats over `positions` positions is**: each seat's positions and one
    /// prefill chunk of padding, in whole blocks a seat ([`tenta_serving::placement::pool_bytes_of_reports`]'s own
    /// count).
    ///
    /// # Errors
    ///
    /// What [`Self::window`] refuses.
    pub(crate) fn whole_pool_blocks(&self, seats: usize, positions: usize) -> std::io::Result<u64> {
        let window = self.window()?;
        let per_seat = positions
            .saturating_add(window.prefill_chunk())
            .div_ceil(window.block_positions().max(1));
        Ok(u64::try_from(per_seat.saturating_mul(seats.max(1))).unwrap_or(u64::MAX))
    }

    /// The prompt pass the workspace policy asks for: the one the serving composition cuts, which
    /// the backend's report (ABI 19's `prefill_chunk_positions`, its longest pass) admitted
    /// before any load (`plugin_session::admit_backend_pass`). AMD's pass equals it; Metal's is
    /// longer and runs it (TF-P02-077 slice S1).
    pub(crate) fn prefill_chunk(&self) -> u64 {
        self.serving_pass()
    }

    /// See [`Self::prefill_chunk`].
    pub(crate) fn serving_pass(&self) -> u64 {
        crate::serve::chunk_tokens_per_prefill_chunk()
    }
}

/// **The window shape this binary's tests size windows in**: the AMD backend's block and chunk, the
/// figures its placement report answers. Production reads the block from the selected backend's own
/// report ([`window_shape`]).
#[cfg(test)]
pub(crate) const WINDOW_SHAPE: tenta_serving::placement::WindowShape = {
    use std::num::NonZeroUsize;
    use tenta_backend_amd::kernels::chunk::KV_BLOCK_POSITIONS;
    let (Some(block_positions), Some(prefill_chunk)) = (
        NonZeroUsize::new(KV_BLOCK_POSITIONS),
        NonZeroUsize::new(CHUNK_TOKENS),
    ) else {
        panic!("this backend's block and prefill chunk are whole numbers of positions");
    };
    tenta_serving::placement::WindowShape::new(block_positions, prefill_chunk)
};

/// **The prompt pass this process's models are planned with** (ABI 22): the start-up plan's
/// `prompt-pass` — 2,048 rows for the FP8 prompt products, 256 for the exact path, or a
/// composition's wider exact pass — which the serving composition cuts and every load's plan asks
/// the backend for.
pub(crate) fn prefill_chunk_tokens() -> usize {
    crate::precision::serving_pass()
}

/// **The shape the start-up `--positions` check reads, before any backend is open**: only its
/// prefill chunk is read (`admit_declared_window`), so the block given is the chunk itself and is
/// read by nothing. No backend is open yet, so the chunk is the AMD engine's — the one backend
/// `run` and `serve` load today; the window rule after the backend's reports holds the window to the
/// backend's own pass.
pub(crate) fn chunk_shape() -> tenta_serving::placement::WindowShape {
    use std::num::NonZeroUsize;
    let chunk = NonZeroUsize::new(prefill_chunk_tokens()).unwrap_or(NonZeroUsize::MIN);
    tenta_serving::placement::WindowShape::new(chunk, chunk)
}

// ---------------------------------------------------------------------------
// The direct path's own vocabulary — **deleted by ADR-0034 Stage 3 S8.**
// ---------------------------------------------------------------------------
//
// The two engines, their plans, their pools, their layouts and their weight formats were named
// here because `session.rs` and `qwen.rs` drove them from this binary. Both files and every one of
// those names are gone: the model is loaded, placed and stepped by the backend behind the plugin
// ABI, and what crosses is the ABI's own reprs. What is left below the line above is the workspace
// plan, the device this process serves on, and registration.
//
// Three re-exports survive only for this binary's own tests, which build a pool and a plan nobody
// cut and format the lines off them; they are `cfg(test)` at the bottom of this file.

// ---------------------------------------------------------------------------
// The device itself, and the numbers a host has to know about it.
// ---------------------------------------------------------------------------

pub(crate) use tenta_backend_amd::discovery::Device;
#[cfg(test)]
pub(crate) use tenta_backend_amd::kernels::working::CHUNK_TOKENS;
#[cfg(test)]
pub(crate) use tenta_backend_amd::memory::PAGE_BYTES;
#[cfg(test)]
pub(crate) use tenta_backend_amd::submit::NativeContext;

// ---------------------------------------------------------------------------
// What the card's retention owner holds — ADR-0032, printed with the placement plan.
// ---------------------------------------------------------------------------
//
// The line is formatted from `PlacementLedgerRepr` since ADR-0034 Stage 3 S4, and the backend's
// own `placement_ledger_of` is the one conversion into it. Production reads the ledger off the
// ABI; these names are what this binary's own tests build a report out of.
#[cfg(test)]
pub(crate) use tenta_backend_amd::memory::{
    FreezeCause, QueuePhase, QueueQuarantine, RetentionReport,
};

/// **A pool and a plan no engine cut, and the conversions that turn them into the two lines.**
///
/// `placement_ledger_of` and `placement_report_of` are the backend's own conversions — the same
/// ones it answers `get_placement_ledger` and `get_placement_report` with — so `placement_line`
/// and `pool_line` are checked against the exact structures the ABI carries rather than against a
/// second conversion written here. `HEAD_TOKENS` is the dense engine's declared prefill minimum,
/// which `admission_padding`'s test names as the case where an engine declares one.
///
/// **The pool and the plan are `tenta-placement`'s since TF-P02-068 slice S2**, and this binary
/// reaches that crate through a development edge only; the backend re-exports neither type
/// publicly any more. They stay listed here beside the conversions they feed, so this block is
/// still the whole of what the tests take from the placement side.
///
/// Production reaches none of these: since ADR-0034 Stage 3 S8 the ledger and the report cross the
/// ABI already built.
#[cfg(test)]
pub(crate) use tenta_backend_amd::kernels::chunk::HEAD_TOKENS;
#[cfg(test)]
pub(crate) use tenta_backend_amd::plugin::resident::{placement_ledger_of, placement_report_of};
#[cfg(test)]
pub(crate) use tenta_placement::{KvPool, Placement};

/// **The part of the surface only this binary's tests reach**, marked so rather than left to warn.
///
/// A card reading is a fixture in three tests of `main.rs`; the catalogue is walked by one; the
/// crate name is what a forged attestation is checked against. They are backend surface all the
/// same — a second backend has to answer them — so they live here and not at the call site.
#[cfg(test)]
pub(crate) use tenta_backend_amd::submit::DeviceMemory;

/// **The provenance string a configuration line prints for the prefill chunk width.**
///
/// It was a literal at the call site naming the backend, which made `serve.rs` one of the four
/// files this module exists to empty. The number and the name of the number travel together now.
pub(crate) const CHUNK_TOKENS_SYMBOL: &str = "tenta_backend_amd::kernels::working::CHUNK_TOKENS";

/// The name a device attestation is stamped with.
#[cfg(test)]
pub(crate) const BACKEND_CRATE: &str = "tenta_backend_amd";

/// Opens the device this process serves on, or refuses — **for this binary's tests only**, which
/// read the card's retention report after a run. Production reaches the native context through
/// [`host_stamp`] alone since TF-P02-068 slice S5: a context handed out whole is a context whose
/// memory readings (`device_memory`, `opened_with`) are one method call away from the placement ABI
/// that reports them (ADR-0039), and a census of method names cannot list every synonym.
#[cfg(test)]
pub(crate) fn open_primary_context() -> std::io::Result<NativeContext> {
    NativeContext::open_primary()
}

/// **The three software versions this machine reported**, as a measurement is stamped with them:
/// the kernel release, the KFD ioctl minor and the GPU firmware — provenance only (ADR-0030). The
/// one production road from this binary to the native context, and it hands back three values and
/// not the context.
///
/// **Per backend** (TF-P02-077 slice S1): the Metal device's machine reports its Darwin kernel
/// release and has no KFD and no firmware figure to give, so those two are absent rather than zero.
pub(crate) fn host_stamp(
    backend: Backend,
) -> std::io::Result<(Option<String>, Option<u32>, Option<u32>)> {
    match backend {
        Backend::Amd => {
            let context = tenta_backend_amd::submit::NativeContext::open_primary()?;
            let stamp = context.host_stamp();
            Ok((
                stamp.kernel_release().map(str::to_owned),
                Some(stamp.kfd_ioctl_minor()),
                stamp.gpu_firmware(),
            ))
        }
        Backend::Cpu => Ok((
            Some(tenta_backend_cpu::attest::kernel_release()?),
            None,
            None,
        )),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => Ok((
            tenta_backend_apple_gpu::attest::kernel_release(),
            None,
            None,
        )),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => Ok((
            tenta_backend_nvidia::attest::kernel_release().ok(),
            None,
            None,
        )),
    }
}

// **How much of this card is free before any load is not read here any more.** `card_free_bytes`
// called `NativeContext::open_primary()` and read `device_memory()` off it directly — the one
// placement figure this binary took from its backend around the ABI — until TF-P02-068 phase C,
// slice S5 put it on the plugin ABI (ABI 14 group 18, ADR-0039). `plugin_session::PluginHost::
// placement_reports` reads it now, with the granule, the headroom, what a pool block costs and the
// working set each engine opens, and `the_binary_names_its_backend_in_one_place` refuses the
// context's reading here.

/// **Hands the CPU kernels the operator's settings** (`--cpu-simd-level <level>`,
/// `--cpu-participants <n>`, `--cpu-load <system|ignore>`), each refused by name where the kernels
/// do not read its value, before any pool starts or a SIMD level is read.
pub(crate) fn apply_cpu_settings(settings: &[(String, String)]) -> Result<(), String> {
    for (flag, value) in settings {
        match flag.as_str() {
            "--cpu-simd-level" => tenta_serving::cpu_settings::cap_level(value),
            "--cpu-participants" => tenta_serving::cpu_settings::cap_participants(value),
            "--cpu-load" => tenta_serving::cpu_settings::load_signal(value),
            other => Err(format!("{other} is not a CPU setting")),
        }
        .map_err(|why| format!("{flag} {value}: {why}"))?;
    }
    Ok(())
}

/// **The ranks an emulated member runs on its one card** (`--diagnostics tp-emulate=k`, ADR-0049
/// slice S24-13b), as the AMD backend reads the same setting; `None` when nothing is emulated.
pub(crate) fn tp_emulated_ranks() -> Option<usize> {
    tenta_backend_amd::diagnostics::tp_emulated_ranks()
}

/// **The AMD card this process runs on**: the one [`select_card`] named, the first until then.
pub(crate) fn selected_device() -> Device {
    Device::selected()
}

/// **The selected card's name** as a start line prints it: `first` or `second`.
pub(crate) fn selected_card_name() -> &'static str {
    match selected_device() {
        Device::First => "first",
        Device::Second => "second",
    }
}

/// **Whether the NVIDIA driver is installed and lists a card**: its library loads and counts at
/// least one device. No card is opened.
#[cfg(all(
    not(test),
    feature = "nvidia",
    any(target_os = "linux", target_os = "windows")
))]
fn nvidia_card_present() -> bool {
    tenta_backend_nvidia::driver::Driver::load()
        .and_then(|driver| driver.device_count())
        .is_ok_and(|cards| cards > 0)
}

/// [`nvidia_card_present`] on a build or platform without the NVIDIA backend: never.
#[cfg(all(
    not(test),
    not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))
))]
fn nvidia_card_present() -> bool {
    false
}

/// **Whether this machine has a card the AMD backend runs on**: its KFD topology lists an RDNA4
/// card. Read where the binary runs; a system without KFD lists none.
#[cfg(not(test))]
fn rdna4_card_present() -> bool {
    !Device::present().is_empty()
}

/// **The card `--devices <index>` names**: a position among the RDNA4 cards this machine has, in
/// the order of their PCI addresses. A machine with none is told so, whatever index was asked (the
/// default is card 0, which the operator never wrote).
fn present_card(index: usize) -> Result<Device, String> {
    let present = Device::present();
    present.get(index).copied().ok_or_else(|| {
        if present.is_empty() {
            "the amd backend found no RDNA4 card on this machine (its KFD topology lists no AMD \
             card of target gfx1200 or gfx1201)"
                .to_owned()
        } else {
            format!(
                "--devices names card {index} and this machine has {} RDNA4 card(s)",
                present.len()
            )
        }
    })
}

/// **Names the card a model is loaded on** (`--devices <card>`, or the first card of a span),
/// before any device opens: the AMD backend opens it as its primary card. Another backend runs on
/// its one device, so a single card other than the first is refused by name; a span is judged by
/// [`device_ordinals`].
pub(crate) fn select_card(backend: Backend, card: usize, spanned: bool) -> Result<(), String> {
    if backend != Backend::Amd {
        if card == 0 || spanned {
            return Ok(());
        }
        return Err(format!(
            "--devices {card} names an AMD card; this backend runs on one device"
        ));
    }
    let device = present_card(card)?;
    device.select();
    Ok(())
}

/// The `gpu_id` the KFD topology reports for a card's PCI address now, or a refusal a caller can
/// print. Discovered, not remembered (ADR-0030 point 6).
pub(crate) fn discovered_gpu_id(device: Device) -> Result<u32, String> {
    tenta_backend_amd::discovery::locate(device)
        .map(|node| node.gpu_id)
        .map_err(|error| error.to_string())
}

/// **This backend registered in a registry the caller owns, and hosted in this process behind the
/// typed fronts of its registration** (ADR-0034 Stage 3, S3): the one door the binary's ABI load
/// (`plugin_session.rs`) comes in by. The registry is the caller's because it owns the generation
/// sequence; the registration must outlive every front the host hands out.
pub(crate) fn hosted_plugin(
    registry: &mut tenta_serving::plugin::AdapterRegistry,
    retention: tenta_serving::plugin::EventRetentionPolicy,
    original: &mut tenta_serving::plugin::HostedBackendConstruction,
) {
    tenta_backend_amd::plugin::hosting::hosted(registry, retention, original)
}

// ---------------------------------------------------------------------------
// Which backend a device probe registers — TF-P02-068 phase C, slice S6.
// ---------------------------------------------------------------------------

/// **The backends this binary can register, by the word `tenta placement --backend` takes.**
///
/// With no `--backend`, [`detect`] chooses (`apple-gpu` on an Apple build, else `amd` where the
/// machine has an RDNA4 card, else `nvidia` where the driver lists a card, `cpu` for a line of
/// ONNX graphs and voices on a machine with no card); a flag overrides it. The bounded native CPU consumer supports placement
/// and encoder serving; commands requiring decoder generation refuse that CPU profile.
///
/// **`apple-gpu` exists in one build only**: a macOS `aarch64` build with the `apple-gpu` feature
/// (TF-P02-077; on by default, and inert elsewhere). Elsewhere the word is refused by name rather than registered as a backend with no
/// Metal device behind it, whose registration the registry would refuse in any case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Backend {
    Amd,
    Cpu,
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    AppleGpu,
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    Nvidia,
}

/// **The longest window `backend` serves a model whose sparse attention pools `sparse_block` positions a block key**
/// (`None`: no sparse attention, or no bound of the backend's own): AMD's `qsa_index_select` selects among the mask words
/// of one workgroup ([`tenta_backend_amd::kernels::schedule::SPARSE_ATTENTION_MOST_BLOCKS`], 32,768 blocks: 131,072
/// positions at blocks of four), and its load refuses a window past them by name. The host serves an unwritten `--positions` no longer
/// than this (Qwen4-35B-A3B declares 1,048,576 positions, and its default start was refused at the load,
/// `evidence/TF-P02-140/qwen4-default-window-20261210.md`); a written one keeps the load's refusal. NVIDIA's `Stream`
/// engine and the Apple GPU's select over any reach, so their rows name none.
pub(crate) fn longest_selected_window(
    backend: Backend,
    sparse_block: Option<usize>,
) -> Option<usize> {
    let block = sparse_block?;
    match backend {
        Backend::Amd => {
            Some(tenta_backend_amd::kernels::schedule::SPARSE_ATTENTION_MOST_BLOCKS * block)
        }
        _ => None,
    }
}

/// **Which of `backend`'s words answer an ordinary `BUSY` that moves nothing a retry would see** for a model on `cards`
/// cards whose tensor group has `ranks` ranks (one for none), whose seats rewind or not, served as a member across
/// processes or not (ADR-0023; the audits of 2026-11-18 and the Mac's of 2026-11-21): the step words (a decode step, a
/// verify, a step after a verified row) and a prefill chunk.
/// - NVIDIA answers every such word's `BUSY` from admission, on one card and on the in-process group (2a92ecbde).
/// - AMD on one card, on an in-process group of its mixed engine (7dd5cc06a) and on an in-process group of Gemma 4 (its
///   ranks rehearse every pass that maps a new block before any rank meets), not yet on a span by layers or another
///   dense engine's group, which do not rehearse.
/// - The Apple GPU (ea8c461f5, the Mac's list): its verify words (`verify_rows`, `verify_greedy`, `verify_sampled`,
///   `verify_speculative`) on both engines, resident and streamed, refuse every ordinary `BUSY` before the pass opens its
///   first command buffer; its step words (`step_rows`, `step_greedy`, `step_sampled`, and the asynchronous enqueue that
///   runs them) the same **for a step at the position its seat holds**: the dense engine sets a seat's held positions to a
///   step's first before the pass, so a step below them (a rewind) moves the seat even when refused. Every road of this
///   host steps a seat where it stands, held in a debug build (`ExecutorBackend::with_executor_step`). **Its prefill is
///   not**: only a call's first pass refused before it encodes moves nothing, which the status does not tell apart.
/// - A member across processes and the CPU were not audited. Where `false` a word's `BUSY` stays uncertain and its request
///   ends.
pub(crate) fn busy_has_no_effect(
    backend: Backend,
    (cards, ranks): (usize, u32),
    (seats_rewind, gemma4): (bool, bool),
    member: bool,
) -> tenta_serving::BusyWithoutEffect {
    let both = |no_effect: bool| tenta_serving::BusyWithoutEffect {
        steps: no_effect,
        prefill: no_effect,
    };
    if member {
        return tenta_serving::BusyWithoutEffect::NONE;
    }
    if backend.is_nvidia() {
        return both(true);
    }
    if backend.is_apple_gpu() {
        return tenta_serving::BusyWithoutEffect {
            steps: cards <= 1,
            prefill: false,
        };
    }
    match backend {
        Backend::Amd => both(cards <= 1 || (ranks as usize == cards && (!seats_rewind || gemma4))),
        _ => tenta_serving::BusyWithoutEffect::NONE,
    }
}

/// **The read rates a backend states for the device it opened** (the owner's ruling of 2026-11-21, "measure and
/// choose"): `drive_read` the bytes a second the spill drive answers a streamed layer at, with the leaf check, the
/// system's file cache off (a warm cache only makes a streaming order faster than estimated); `device_read` the bytes a
/// second the device reads its own memory at in a decode pass. A row of a Rust table keyed by what the backend's
/// open-time identity or probe answers, never by a family name; [`stream_rates`] answers `None` where no row is stated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StreamRates {
    pub(crate) drive_read: f64,
    pub(crate) device_read: f64,
}

/// **The rates `backend` states for the device it opened** ([`StreamRates`]), `None` where it states none: the Apple
/// GPU backend answers the row its open-time probes name (its own table, measured on the device), `None` for a
/// device of a class nobody measured; every other backend states none yet, and a plan with none takes the order that
/// streams less (`reason=no-estimate`).
pub(crate) fn stream_rates(backend: Backend) -> Option<StreamRates> {
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if backend.is_apple_gpu() {
        return tenta_backend_apple_gpu::capability::stream_read_rates().map(
            |(drive_read, device_read)| StreamRates {
                drive_read,
                device_read,
            },
        );
    }
    let _ = backend;
    None
}

/// **A drafter's round on a backend, as measured**: its tokens a round at T=0 (what a verify round answers, the accepted
/// proposals and the target's own token) and **its round's cost** (the measured time of a verify round over what the
/// plan's estimate prices it at: one target pass and the drafter's own pass at the device's read rate; a verify pass of
/// up to sixteen rows costs more than a one-row pass, and the drafter's real pass is not its bytes over that rate).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DrafterRound {
    pub(crate) tokens: f64,
    pub(crate) cost: f64,
}

/// **The measured rounds** (`(backend word, drafter id, round)`): a row is added with the measurement that states it; a
/// pair with none takes [`DEFAULT_ROUND`], printed as its source.
const DRAFTER_ROUNDS: &[(&str, &str, DrafterRound)] = &[
    // Bielik 7B Q4_K_M whole on the M5 Max, one client over HTTP, T=0, rested: 761 tokens in 222 verify rounds over
    // two Polish prompts (3.22 and 3.62 a round, 164.3 and 183.6 tok/s), `evidence/TF-P02-104/apple-stream-rates-20261121.md`;
    // the cost: a round took 3.22 / 164.3 = 19.6 ms and 3.62 / 183.6 = 19.7 ms, against 15.8 ms priced (one pass of
    // 4,500,914,176 B and the drafter's 1,248,007,168 B at 3.645e11 B/s): 1.25 both
    (
        "apple-gpu",
        "speakleash-bielik-minitron-7b-v3.0-dflash",
        DrafterRound {
            tokens: 3.4,
            cost: 1.25,
        },
    ),
];

/// **A drafter's round where no row states it**: two tokens a round, below every drafter measured on this project's
/// targets, at the one round cost measured so far (so the estimate never errs toward keeping a drafter nobody measured).
pub(crate) const DEFAULT_ROUND: DrafterRound = DrafterRound {
    tokens: 2.0,
    cost: 1.25,
};

/// The word a drafter table keys `backend` by.
fn drafter_backend_word(backend: Backend) -> &'static str {
    if backend.is_apple_gpu() {
        "apple-gpu"
    } else if backend.is_nvidia() {
        "nvidia"
    } else if backend == Backend::Amd {
        "amd"
    } else {
        "cpu"
    }
}

/// **Drafter `id`'s round on `backend`** ([`DRAFTER_ROUNDS`]), `None` where no row states it.
pub(crate) fn drafter_round(backend: Backend, id: &str) -> Option<DrafterRound> {
    let word = drafter_backend_word(backend);
    DRAFTER_ROUNDS
        .iter()
        .find(|(on, drafter, _)| *on == word && *drafter == id)
        .map(|(_, _, round)| *round)
}

/// **Drafters a backend attaches only under a written `--drafter on` or `--drafter-id`** (`(backend word, drafter
/// id)`, the coordinator's rule of 2026-12-16: a default start never gets slower): a row is added with the served cell
/// that shows the drafter a loss against speculation off, and deleted with the one that shows it a gain.
///
/// - `nvidia`, z-lab's Gemma 4 12B drafter (over the 12B QAT `Q4_0` file, the class it drafts for): 1.46 to 1.54 tokens
///   a round; over HTTP on sm_86 at 250 W its decode 52 to 67 against 81 to 86 tokens a second on one card and 69 to 82
///   against 99 to 102 on the sequence-sliced pair, its first token 1 to 5 % and 7 to 10 % later
///   (`evidence/TF-P02-104/nvidia-gemma4-12b-drafter-sm86-20261216.md`). The lone gate holds such a request plain only
///   after its judging rounds and probes, and no gate takes back the drafter's capture in the prompt pass.
///
/// The Apple GPU's row was deleted on 2026-12-17 (the coordinator's decision): with every follow behind its pass, the
/// same drafter over the same file drafts one client's 1K decode at 83.4 against 63.5 tokens a second over HTTP on the
/// M5 Max, eight clients level (147.3 against 147.5 in aggregate), the prompts 1.1 % (10K) and 1.8 % (1K) behind
/// (`evidence/TF-P02-104/apple-gemma4-12b-drafter-20261217.md`, section 3).
const DRAFTERS_WRITTEN_ONLY: &[(&str, &str)] =
    &[("nvidia", tenta_serving::dflash::SERVING_GEMMA4_12B_DFLASH)];

/// Whether drafter `id` attaches on `backend` only where the operator writes it ([`DRAFTERS_WRITTEN_ONLY`]).
pub(crate) fn drafter_written_only(backend: Backend, id: &str) -> bool {
    let word = drafter_backend_word(backend);
    DRAFTERS_WRITTEN_ONLY
        .iter()
        .any(|(on, drafter)| *on == word && *drafter == id)
}

/// **A serving list without the drafters [`DRAFTERS_WRITTEN_ONLY`] keeps out of a default start**: `list` itself where
/// it names none of them, else the same order less those, one list a distinct answer for the process's life.
pub(crate) fn unwritten_serving_drafters(
    backend: Backend,
    list: &'static [&'static str],
) -> &'static [&'static str] {
    if !list.iter().any(|id| drafter_written_only(backend, id)) {
        return list;
    }
    static KEPT: std::sync::Mutex<Vec<&'static [&'static str]>> = std::sync::Mutex::new(Vec::new());
    let kept: Vec<&'static str> = list
        .iter()
        .copied()
        .filter(|id| !drafter_written_only(backend, id))
        .collect();
    let mut lists = KEPT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(found) = lists.iter().find(|known| ***known == kept[..]) {
        return found;
    }
    let leaked: &'static [&'static str] = Box::leak(kept.into_boxed_slice());
    lists.push(leaked);
    leaked
}

/// **Where the integer decode is a CPU decoder's default, a table keyed by target architecture and system**: for a
/// decoder whose decode is a mode of its own (the `qwen35-hybrid` decoder), the integer product is the default decode
/// only where a served cell measured it faster than the exact `f32` one. (The dense decoder has one product for a
/// whole program, the integer one unless its plan names `f32`; no row moves it.) The system is in the key because it
/// parts the core families the project serves on: one kernel set runs on every `aarch64` core, and a row is turned on
/// by its own family's figures alone.
///
/// - `x86_64`: off. On the Ryzen 9 7950X (Zen 4, AVX-512 with VNNI) the integer decode is the slower one in every
///   served cell, also with a few-row product's tiles cut by its plane (d35929fcb): Qwen3.5 0.8B 88.7 -> 78.9 tokens a
///   second at 2.1K tokens and 71.6 -> 65.7 at 8.3K, the 4B 19.25 -> 17.05
///   (`evidence/TF-P02-104/cpu-integer-decode-default-x86-20261126.md`).
/// - `aarch64` on Linux: on. On the GB10 (Cortex-X925 and A725, all 20 cores of the step's lease) with those tiles
///   the integer decode is the faster one in every served cell: Qwen3.5 0.8B 54.5 -> 62.5 tokens a second at 2K and
///   43.3 -> 48.0 at 8K, the 4B 14.6 -> 18.3 (`evidence/TF-P02-104/cpu-one-row-direct-tiles-gb10-20261126.md`). A
///   Linux `aarch64` host of another core family takes this row unmeasured.
/// - `aarch64` on macOS: off until an Apple M-series CPU's served cell is in.
///
/// `--decode-activation-precision q8` asks the integer decode on any of them, and `--decode-precision exact` is the
/// way back where a row is on.
const INTEGER_DECODE_BY_TARGET: &[(&str, &str, bool)] = &[
    ("x86_64", "linux", false),
    ("x86_64", "windows", false),
    ("aarch64", "linux", true),
    ("aarch64", "macos", false),
];

/// The row of [`INTEGER_DECODE_BY_TARGET`] for architecture `arch` on system `os` (the names of
/// `std::env::consts`); off for a target it does not list.
pub(crate) fn integer_decode_on(arch: &str, os: &str) -> bool {
    target_row(INTEGER_DECODE_BY_TARGET, arch, os)
}

/// **What the host's kernel holds for every byte a one-memory device maps, a table keyed by backend and target**: the
/// bytes charged for each [`MAPPED_HOST_COST_PAGE`] bytes the device maps (its weights, its working set, `P` and any store
/// it maps), inside the one budget beside the process's own memory (the owner's "charge it to the budget" of 2026-12-06,
/// `decisions/ADR-0067-amendment-2026-12-06-one-memory-charges-the-process.md`). Read only where the loading card's memory
/// is the host's own ([`crate::memory_ceiling::mapped_host_charge`]); a discrete card is charged nothing whatever its row.
///
/// - `("nvidia", "sm121a")`: 75 bytes a 4,096-byte page (1.831 %). On the GB10 the 31B Gemma 4 started at four ceilings
///   (38.16, 60.31, 82.45 and 111.98 GB mapped) grew the kernel's `SecPageTables` by 0.1948 % of what was mapped (8 B a
///   4 KiB page) and its `SUnreclaim` by 1.609 % (about 66 B a page), 1.804 % (73.9 B a page) together, through zero
///   (intercepts −1.4 and −80.8 MB, worst residuals 1.5 and 15.7 MB); the row is that figure rounded up to the next whole
///   byte a page and one more (`evidence/TF-P02-104/gb10-mapped-host-cost-20261206.md`).
///
/// The Apple GPU and the CPU have no row until a start of theirs measures one; sm_86 and sm_89 are discrete cards.
// Read by NVIDIA's row alone (and the tests).
#[cfg_attr(
    not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))),
    allow(dead_code)
)]
const MAPPED_HOST_COST_BY_TARGET: &[(&str, &str, u64)] = &[("nvidia", "sm121a", 75)];

/// The mapped bytes a row of [`MAPPED_HOST_COST_BY_TARGET`] charges its bytes for: a 4 KiB page.
pub(crate) const MAPPED_HOST_COST_PAGE: u64 = 4096;

/// The row of [`MAPPED_HOST_COST_BY_TARGET`] for `backend` (its table word: `nvidia`, `amd`, `apple-gpu`, `cpu`) on
/// `target` (NVIDIA's `Target::key`), in bytes a [`MAPPED_HOST_COST_PAGE`]; zero for a pair it does not list.
// Read by NVIDIA's row alone (and the tests).
#[cfg_attr(
    not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))),
    allow(dead_code)
)]
pub(crate) fn mapped_host_cost_of(backend: &str, target: Option<&str>) -> u64 {
    MAPPED_HOST_COST_BY_TARGET
        .iter()
        .find(|(word, listed, _)| *word == backend && Some(*listed) == target)
        .map_or(0, |(.., bytes)| *bytes)
}

/// **The row of [`MAPPED_HOST_COST_BY_TARGET`] for `card`** (its physical id; NVIDIA's from the driver's compute capability
/// of that card's CUDA ordinal, [`nvidia_driver_ordinal`], read as [`graph_target`] reads it), zero on every backend with
/// no row and where the capability cannot be read.
pub(crate) fn mapped_host_cost(backend: Backend, card: u64) -> u64 {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend.is_nvidia() {
        return mapped_host_cost_of(
            "nvidia",
            nvidia_driver_ordinal(card)
                .and_then(|ordinal| {
                    tenta_backend_nvidia::driver::Driver::load()
                        .and_then(|driver| driver.compute_capability(ordinal))
                        .ok()
                })
                .and_then(tenta_backend_nvidia::kernel::Target::of_capability)
                .map(tenta_backend_nvidia::kernel::Target::key),
        );
    }
    let _ = (backend, card);
    0
}

/// **The share of a card's free memory a start takes where no `--vram` is written, by backend and target**: discrete cards that
/// drive no display alone (the owner, 2026-12-28; `decisions/ADR-0067-amendment-2026-12-28-a-card-without-a-monitor.md`).
/// Every other device takes [`crate::memory_ceiling::DEVICE_DEFAULT_PERCENT`]: a card with a monitor or one whose outputs
/// cannot be read, a target without a row, and a device whose memory is the host's own.
///
/// A row is written once its target's starts have held it by `--vram` with a full pool, long answers, a 200K prompt, the
/// drafter, a client that leaves and a second start, at least 256 MiB free on every card at the worst moment.
/// Four RTX 3090s, Nano with MTP, at least 318 MiB free per card at the highest share.
/// See `evidence/TF-P02-142/nano-rtx-headless-budget-20261229.md`.
const DEVICE_DEFAULT_PERCENT_BY_TARGET: &[(&str, &str, u64)] =
    &[("amd", "gfx1201", 98), ("nvidia", "sm86", 99)];

/// The row of `table` for `backend` on `target`.
pub(crate) fn default_percent_in(
    table: &[(&str, &str, u64)],
    backend: &str,
    target: &str,
) -> Option<u64> {
    table
        .iter()
        .find(|(word, listed, _)| *word == backend && *listed == target)
        .map(|(.., percent)| *percent)
}

/// **What a discrete card is to its default share**: the target its row is keyed by, the row, and its PCI address.
pub(crate) struct DiscreteCard {
    pub(crate) target: String,
    pub(crate) row: Option<u64>,
    pub(crate) address: String,
}

/// [`DiscreteCard`] of the host's card number `card`: an AMD card by the `gpu_id` its KFD topology reports, an NVIDIA card by the
/// driver ([`nvidia_driver_ordinal`]), before a load opens either. `None` on every other backend, and where one of them cannot be read.
pub(crate) fn discrete_card(backend: Backend, card: u64) -> Option<DiscreteCard> {
    let (word, target, address) = match backend {
        Backend::Amd => {
            let device = Device::present()
                .into_iter()
                .find(|device| discovered_gpu_id(*device).is_ok_and(|id| u64::from(id) == card))?;
            let profile = tenta_backend_amd::discovery::probe(device).ok()?;
            let target = gfx_target_name(profile.gfx_target_version);
            ("amd", target, device.bdf().to_owned())
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => {
            let ordinal = nvidia_driver_ordinal(card)?;
            let driver = tenta_backend_nvidia::driver::Driver::load().ok()?;
            let capability = driver.compute_capability(ordinal).ok()?;
            let target = tenta_backend_nvidia::kernel::Target::of_capability(capability)?;
            let address = driver.pci_address(ordinal).ok()?;
            ("nvidia", target.key().to_owned(), address)
        }
        _ => return None,
    };
    let row = default_percent_in(DEVICE_DEFAULT_PERCENT_BY_TARGET, word, &target);
    Some(DiscreteCard {
        target,
        row,
        address,
    })
}

/// Whether `table` lists `arch` on `os` as on: a row is its architecture's on its own system alone.
fn target_row(table: &[(&str, &str, bool)], arch: &str, os: &str) -> bool {
    table
        .iter()
        .any(|(listed, system, on)| *listed == arch && *system == os && *on)
}

impl Backend {
    /// Whether this is the NVIDIA backend (false in a build that has none).
    pub(crate) const fn is_nvidia(self) -> bool {
        match self {
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            Self::Nvidia => true,
            _ => false,
        }
    }

    /// Whether this is the Apple GPU backend (false in a build that has none).
    pub(crate) const fn is_apple_gpu(self) -> bool {
        match self {
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            Self::AppleGpu => true,
            _ => false,
        }
    }

    /// Whether this backend offers ABI 22's precision plan (group 24): AMD, and the Apple GPU for
    /// the cache pair and the prompt pass (ADR-0050), and the CPU for the dense encoders' activation format
    /// (`--precision exact` is the exact `f32` product, the default the backend's own integer one).
    pub(crate) const fn takes_precision(self) -> bool {
        match self {
            Self::Amd => true,
            Self::Cpu => true,
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            Self::AppleGpu => true,
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            Self::Nvidia => true,
        }
    }

    /// Whether `--precision exact` asks this backend for `f32` activations in its products (the CPU encoders: the
    /// default is `Q8` activation blocks against the weights' own codes, ADR-0050 amendment of 2026-11-03).
    pub(crate) const fn exact_means_f32_activations(self) -> bool {
        matches!(self, Self::Cpu)
    }

    /// Whether the host's plan asks this backend's decoders for the integer decode (`Q8` activation blocks against the
    /// weights' own codes for a decode token and the vocabulary head) where nothing is written about the decode: the
    /// CPU, on a target whose row of [`INTEGER_DECODE_BY_TARGET`] says so (owner decision of 2026-11-25, ADR-0050
    /// amendment of 2026-11-26). The plan carries the default (`precision::integer_decode_entry`): a decoder whose
    /// decode is a mode of its own has no default of its own for it.
    pub(crate) fn decodes_in_integers_by_default(self) -> bool {
        matches!(self, Self::Cpu) && integer_decode_on(std::env::consts::ARCH, std::env::consts::OS)
    }

    /// **Whether the host's plan asks this backend's decoders to run a lone decode row in its own one-row order**
    /// (`lone-decode-row`, role 23; the owner's exception of 2026-12-05, ADR-0050 amendment of 2026-12-05): the Apple GPU,
    /// whose `Q4_0` products of a pass of one decode row run a fixed `f32` order of that row alone instead of the
    /// matrix tile every row of a batch shares. The plan carries it (`precision::lone_decode_row_entry`), and
    /// `--decode-precision exact` or `--precision exact` writes none.
    pub(crate) const fn orders_a_lone_decode_row(self) -> bool {
        match self {
            Self::Amd | Self::Cpu => false,
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            Self::AppleGpu => true,
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            Self::Nvidia => false,
        }
    }

    /// **Whether the host's plan asks this backend's recurrent decoders to walk a prompt's delta rule over split bfloat16
    /// halves by default** (`delta-rule-product`, role 25; ADR-0050 amendment of 2026-12-10): AMD, whose mixed engine
    /// runs it on the matrix unit as llama.cpp does, past llama.cpp's prompt rate at 8K where the exact form trailed it.
    /// The plan carries it (`precision::delta_split_entry`), and `--delta-precision exact`, `--prompt-precision exact`
    /// or `--precision exact` writes none.
    pub(crate) const fn splits_the_delta_rule_by_default(self) -> bool {
        match self {
            Self::Amd => true,
            Self::Cpu => false,
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            Self::AppleGpu => false,
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            Self::Nvidia => false,
        }
    }

    /// Whether `--precision exact` asks this backend's encoders for the `f32` attention kernels (the NVIDIA encoders'
    /// attention runs in half precision on the matrix unit by default, ADR-0050 amendment of 2026-11-04).
    pub(crate) const fn exact_means_f32_encoder_attention(self) -> bool {
        match self {
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            Self::Nvidia => true,
            _ => false,
        }
    }

    /// **Whether this backend computes the FP8 prompt products a model class declares of its own** (ADR-0070,
    /// `ModelClass::class_precision`): AMD's Gemma 4 engine (the owner's word of 2026-12-07, ADR-0016 amendment of
    /// 2026-12-07). Every other backend serves such a class exact by default and refuses a written FP8 prompt for it.
    pub(crate) const fn computes_class_prompt_fp8(self) -> bool {
        matches!(self, Self::Amd)
    }

    /// **Whether a tensor group's ranks cut a model's FP8 key/value cache where their layers have its programs**
    /// (Gemma 4 31B's pair on AMD, ADR-0049 amendment of 2026-12-07, the group's FP8 cache): there the model's own FP8
    /// cache default is asked of a group as of one card; on any other backend a group's ranks keep the half-precision
    /// cache, so that default is not asked and the pool is priced as it is cut.
    pub(crate) const fn group_reads_a_models_fp8_cache(self) -> bool {
        matches!(self, Self::Amd)
    }

    /// **Whether a release's own FP8 cache declaration is this backend's default cache** (ADR-0050 amendment of
    /// 2026-12-15; `kv_cache_scheme` / `kv_cache_quant_algo`, [`tenta_serving::ModelClass::release_cache_fp8`]): asked as
    /// a preferred plan entry where nothing is written, which a load whose card does not build the release's cache answers
    /// with the half-precision one (NVIDIA's Gemma 4 off sm_121a, `gemma4_cache_falls_back`). The owner's bar
    /// (2026-12-15, prefill first): a backend takes it for a family whose prompt pass over the codes holds 1 % of the half
    /// cache's lone TTFT at 2K to 122K on one binary over HTTP, and whose road holds the guard. **NVIDIA's Gemma 4 takes it**
    /// since its heads-of-512 ring widens its codes inside the tile's value product (ADR-0050 amendment of 2026-12-16,
    /// `evidence/TF-P02-104/gb10-gemma4-31b-nvfp4-fp8-ring-20261216.md`): a row of [`RELEASE_CACHE_ROWS`], keyed by the
    /// backend and the model's family, measured on its target (a card that does not build the codes answers the half
    /// cache). Asked of each model alone (a server of several resolves each model alone), so a Gemma 4 beside a Qwen
    /// takes its own FP8 cache and the Qwen keeps half precision; a model no row lists (the hybrid Qwen 3.8 27B NVFP4
    /// release declares the cache too, and its reader over the codes is slower at long prompts) keeps the half cache, and
    /// `--kv-cache fp8` stays the operator's word there. AMD and the Apple GPU read a class's own declaration instead.
    pub(crate) fn takes_a_releases_declared_cache(
        self,
        models: &[tenta_serving::ModelClass],
    ) -> bool {
        backend_target(self).is_some_and(|target| {
            release_cache_listed_in(self.as_str(), target, models, RELEASE_CACHE_ROWS)
        })
    }

    /// Whether `--precision fp8` means the FP8 (E4M3) key/value cache alone on this backend: the NVIDIA backend
    /// computes the cache pair (dense models) and no FP8 prompt or decode products, so its prompt and decode parts stay
    /// exact and its model-declared defaults do not apply.
    pub(crate) const fn fp8_is_the_cache_alone(self) -> bool {
        match self {
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            Self::Nvidia => true,
            _ => false,
        }
    }

    /// Whether this backend sizes its verification lanes from the plan's `verify-lanes` role (ADR-0050 amendment of
    /// 2026-10-28): the NVIDIA backend charges a verification copy of the recurrent state for each lane. A backend
    /// that does not know the role would answer it `UNKNOWN_ROLE` (its prices unchanged), but the plan the others
    /// are sent stays what it was. **AMD's NemoChonk Nano pair reads it too** (`nano`): its cards keep room for a verify's
    /// rows only where some seat is to draft.
    pub(crate) const fn plans_verify_lanes(self, nano: bool) -> bool {
        match self {
            Self::Amd => nano,
            Self::Cpu => false,
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            Self::AppleGpu => false,
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            Self::Nvidia => true,
        }
    }

    /// The backend a word names, or the refusal that lists the words there are.
    pub(crate) fn named(word: &str) -> Result<Self, String> {
        match word {
            "amd" => Ok(Self::Amd),
            "cpu" => Ok(Self::Cpu),
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            "apple-gpu" => Ok(Self::AppleGpu),
            #[cfg(not(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")))]
            "apple-gpu" => Err(
                "--backend apple-gpu needs a macOS aarch64 build with the `apple-gpu` feature; \
                 this build registers no Metal device"
                    .to_owned(),
            ),
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            "nvidia" => Ok(Self::Nvidia),
            #[cfg(not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))))]
            "nvidia" => Err(
                "--backend nvidia needs a Linux or Windows build with the `nvidia` feature"
                    .to_owned(),
            ),
            other => Err(format!(
                "--backend names `amd`, `cpu`, `apple-gpu` or `nvidia`; `{other}` is not a backend \
                 this binary registers"
            )),
        }
    }

    /// The word this backend is named by, for the line that reports on it.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Amd => "amd",
            Self::Cpu => "cpu",
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            Self::AppleGpu => "apple-gpu",
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            Self::Nvidia => "nvidia",
        }
    }

    /// **The id this backend's ONNX operation realizations are registered under** (S4-3; S4d E6),
    /// which `GraphSession::open` checks every head operation against. Each is the IR registry's
    /// own constant: the CPU's since S3, the two GPU ids since TF-P02-080 S6-A (packet §7).
    pub(crate) const fn realization_id(self) -> &'static str {
        match self {
            Self::Amd => tenta_serving::graph::AMD_REALIZATION_ID,
            Self::Cpu => tenta_serving::graph::CPU_REALIZATION_ID,
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            Self::AppleGpu => tenta_serving::graph::APPLE_GPU_REALIZATION_ID,
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            Self::Nvidia => tenta_serving::graph::NVIDIA_REALIZATION_ID,
        }
    }
}

/// **The temporary bridges `backend` crosses until its kernels land** (owner rule of 2026-11-13:
/// a release keeps its own quantization resident, and a backend without its product takes the
/// nearest it has, by name, only until the product lands). The NVFP4 profile's FP8 channel matrices
/// (`fp8-e4m3-channel`) run AMD's FP8 W8A8 products (TF-P02-139, `kernels::fp8_channel`), and take
/// the `Q8_0` bridge on the Apple GPU and on the NVIDIA architectures without the E4M3 matrix unit (sm_89 and sm_121a run
/// `fp8_gemm_tiled_stages` on them as released, TF-P02-104); its BF16 matrices
/// (the embedding, the recurrence gates) run AMD's BF16 products and gather (the MXFP4 profile's),
/// while NVIDIA's resident reader and the Apple GPU's planes read them as `Q8_0`. A backend drops a
/// bridge in the slice that lands the kernel. The CPU serves no NVFP4 profile.
pub(crate) fn weight_bridges(backend: Backend) -> tenta_serving::producer::WeightBridges {
    use tenta_serving::producer::WeightBridges;
    match backend {
        Backend::Amd => WeightBridges::NONE,
        Backend::Cpu => WeightBridges::NONE,
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => WeightBridges {
            fp8_channel_to_q8_0: true,
            bf16_to_q8_0: true,
        },
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => WeightBridges {
            // the architectures with the E4M3 matrix unit (`Target::supports_fp8_mma`) run `fp8_gemm_tiled_stages`; the others keep the bridge
            fp8_channel_to_q8_0: !nvidia_compute_capability()
                .and_then(tenta_backend_nvidia::kernel::Target::of_capability)
                .is_some_and(tenta_backend_nvidia::kernel::Target::supports_fp8_mma),
            bf16_to_q8_0: nvidia_compute_capability().is_none_or(|(major, _)| major != 12),
        },
    }
}

/// **Whether `backend`'s engine for a model whose seats rewind takes the key/value stores below its device** (the host
/// store, role 19, and the disk store, role 21; ADR-0069 amendment of 2026-11-25, decision 6 and its order of work):
/// the host offers a store to a shape with no recurrence only where this answers yes, so no host memory is planned
/// for a store no pool cuts. An engine is listed in the commit that makes it ask `SeatPool::write_ready_before_step`
/// and checks it on its device:
/// - AMD: the mixed engine's routed schedule (class 4, OLMoE) on one whole card, the first engine that asks the word
///   (`evidence/TF-P02-104/amd-rewinding-store-first-card-check-20261125.md`); and the dense engine (Bielik, Gemma,
///   Nemo: every shape the host does not run on the mixed schedule), whose pool cuts the host store
///   (`evidence/TF-P02-104/amd-dense-store-first-card-check-20261125.md`) and the disk tier below it
///   (`evidence/TF-P02-104/amd-dense-disk-tier-20261125.md`); as a tensor group in one process each rank cuts its
///   share of the host store and fills a write's block inside the word
///   (`evidence/TF-P02-104/amd-dense-group-store-20261126.md`). Not yet: the mixed engine's other shapes with no
///   recurrence (encoders, which hold no position between encodes, and the `amd-qwen3-dense` decoders, which no
///   local model has run with a store).
/// - The Apple GPU: the dense engine (schedule class 0, the shapes the host does not run on the mixed schedule), one
///   depth on its one memory (`evidence/TF-P02-104/apple-dense-disk-tier-device-check-20261125.md`). Not the mixed
///   schedule's shapes with no recurrence: they reach the encoder engine or the hybrid engine, which asks no such word.
/// - The CPU: the dense decoder (the shapes the host does not run on the mixed schedule), one depth on its one
///   memory: before a step the blocks from the seat's base are made the card's
///   (`tenta_backend_cpu`'s `seat_lifecycle::make_writes_ready`). Not the mixed schedule's shapes with no recurrence:
///   they reach the encoders, which hold no pool.
/// - NVIDIA: the dense engine (the shapes the host does not run on the mixed schedule) under one byte budget on one
///   whole card: the host store alone on a discrete card ([`rewinding_seats_take_the_disk_store`] says no there: its
///   pool opens no disk tier below a host store and cuts no stage sets), and the disk tier as its one-depth store on a
///   card whose memory is the host's. Its pass asks the word on the job road (`b2d410f3d`) and its pool cuts the store
///   (`a43ac011d`, card check on sm_86: `a_dense_seat_reused_inside_a_spilled_block_answers_the_resident_rows`, 149
///   rows equal to a resident run's over three reuses below what the seat holds). Outside the one budget (replicas
///   or several models without it) its pool leaves the grant untaken and the host gives it back; a span by layers
///   and a tensor group are offered none there. Not the mixed schedule's shapes with no recurrence (the encoders).
pub(crate) const fn rewinding_seats_take_stores(
    backend: Backend,
    mixed: bool,
    shape: &tenta_serving::plugin::ModelShapeRepr,
) -> bool {
    match backend {
        Backend::Amd if mixed => shape.moe.moe_present != 0,
        Backend::Amd => true,
        Backend::Cpu => !mixed,
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => !mixed,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => !mixed,
    }
}

/// **Whether `backend`'s dense engine takes the key/value stores below its device for Gemma 4's text block** (roles 19
/// and 21; ADR-0016 amendment of 2026-12-02, the owner's order that kind 16 is a dense model like the others): its own
/// row, read before [`rewinding_seats_take_stores`] for a Gemma 4 shape, because the engines that take them for the
/// other dense models do not yet for it.
/// - AMD: yes (2026-12-03). Its Gemma 4 program asks the dense engine's write word and room road before its first
///   row (`NativePrefillEngine::gemma4_step` through `ready_rows`); an idle seat spilled to the host store or sunk to
///   the disk tier and reused below what it holds answers a resident pool's rows bit for bit
///   (`dense_store_card_tests::a_gemma4_seat_reused_inside_a_spilled_block_answers_the_resident_rows` and its sunk
///   twin); a request past the card and the store is staged from the tier, each wave of the program published as a
///   staged pass by the one rule over the rows its dispatches read (`kv_stage::stage_marks`), every row a resident
///   pool's (`dense_disk_tier_card_tests::a_gemma4_seat_past_the_card_and_the_store_steps_staged_with_the_resident_rows`);
///   and the served requests from the host store and staged from the tier answer a resident start's texts
///   (`evidence/TF-P02-104/gemma4-amd-stores-20261203.md`). One card only: Gemma 4 forms no tensor group.
/// - The Apple GPU: yes (2026-12-09). A unified device plans no host store (role 19), so its store is the disk tier
///   alone, one depth, under a written `--nvme` (`BlockTable::hold_the_store_for_one_region`). Its pool is laid out by
///   ring lanes (ADR-0069 amendment of 2026-12-05): a ring stays on the device while its request lives, and a seat whose
///   whole need passes the device's blocks has its largest full lane promised the tier (`BlockTable::reserve_together`,
///   ADR-0069 amendment of 2026-12-08, decision 2 on the one-depth tier). Its program reads a full lane's tiered blocks
///   through the stream window by lane (`kv_stream::encode_gemma4_attention`), every row a resident pool's
///   (`real_model_tests::gemma4_e2b_a_ring_seat_past_the_device_answers_the_resident_rows`). One region is tiered at a
///   time, so a seat of two full lanes (E4B) is served past the device only while its second full lane fits the device
///   beside its rings (a known limit).
/// - The CPU: no. Its Gemma 4 program is the oracle (the dense decoder's, not served to users) and reads no tier.
/// - NVIDIA: the host store, yes (2026-12-08), on one whole card under the one byte budget. A seat whose whole need
///   passes the card is promised the store for its full lanes (`BlockTable::promise_the_store_past_the_card`, ADR-0069
///   amendment of 2026-12-08), the room road spills their oldest blocks into it, and its program's attention reads a
///   stored block where it lies, over the store's one chunk mapped into the card's address space
///   (`paged_flash_split::flash_order::a_block_read_from_the_store_answers_the_pools_bits`;
///   `evidence/TF-P02-104/nvidia-gemma4-host-store-20261208.md`). The disk tier, no ([`gemma4_text_takes_the_disk_store`]).
pub(crate) const fn gemma4_text_takes_stores(backend: Backend) -> bool {
    match backend {
        Backend::Amd => true,
        Backend::Cpu => false,
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => true,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => true,
    }
}

/// **Whether `backend`'s dense engine takes the key/value disk store below its device for Gemma 4's text block** (role
/// 21), of the backends [`gemma4_text_takes_stores`] lists: AMD's, which steps a staged seat through its stream window,
/// and the Apple GPU's, whose one store is the tier and whose program reads a full lane's tiered blocks through its
/// stream window. Not NVIDIA's: its program runs no pass staged from the disk and reads no tier
/// block, so the backend refuses the role by name (`placement::GEMMA4_NO_DISK_TIER`), on a discrete card and on the
/// GB10, whose dense store would be the tier itself.
pub(crate) const fn gemma4_text_takes_the_disk_store(backend: Backend) -> bool {
    match backend {
        Backend::Amd => true,
        Backend::Cpu => false,
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => true,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => false,
    }
}

pub(crate) const fn rewinding_seats_take_the_disk_store(
    backend: Backend,
    mixed: bool,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    one_memory: bool,
) -> bool {
    let only_as_its_one_depth_store = match backend {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => true,
        _ => false,
    };
    rewinding_seats_take_stores(backend, mixed, shape)
        && (one_memory || !only_as_its_one_depth_store)
}

/// **`backend`'s product table on this card** (ADR-0070, item 7 of the decision): which encodings its kernels compute
/// for each role of each resident kind (`tenta_serving::products`), and the bridges of [`weight_bridges`] its card
/// crosses. The production checks every tensor of a file against it before any is read, and a type no kernel of the
/// backend computes is refused by the tensor's name, its type and the types computed there.
pub(crate) fn product_table(backend: Backend) -> tenta_serving::products::ProductTable {
    tenta_serving::products::ProductTable::of_backend(
        backend.realization_id(),
        weight_bridges(backend),
    )
}

/// **Whether `backend` runs the routed-experts engine** (schedule class 4, ADR-0066 amendment of
/// 2026-11-05, Q3): the host refuses a routed identity by name on every backend that does not, so
/// no routed shape reaches it. AMD alone declares it; a backend that gains the engine changes its
/// arm here in the slice that declares the class.
pub(crate) const fn routed_engine(backend: Backend) -> tenta_serving::moe_artifact::RoutedEngine {
    use tenta_serving::moe_artifact::RoutedEngine;
    match backend {
        Backend::Amd => RoutedEngine::Declared,
        Backend::Cpu => RoutedEngine::Absent { backend: "cpu" },
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => RoutedEngine::Absent {
            backend: "apple-gpu",
        },
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => RoutedEngine::Absent { backend: "nvidia" },
    }
}

/// **A GPU's graphs have no class cap of their own** (ADR-0047 amendment of 2026-12-01, which
/// retires decision S6-3's 1 GiB): what they hold on a card is bounded by the card's room under
/// `--vram` and on the host by `--ram`, as everything else is (ADR-0067), on AMD, NVIDIA and the
/// Apple GPU alike.
const GPU_GRAPH_CLASS_UNCAPPED: u64 = u64::MAX;

/// Largest number of seat IDs addressable by a CPU workspace.
pub(crate) const CPU_WORKSPACE_SEATS: usize = tenta_backend_cpu::MAX_WORKSPACE_SEATS as usize;

/// **The graph class quota a backend's own memory policy sets for tensor graphs** (ADR-0047 §4;
/// S4d E1; S6 packet §8): the CPU's graph memory, or the GPU class cap. The graph account's limits
/// are never above it. Whether the backend serves graphs at all is [`serves_tensor_graphs`].
pub(crate) const fn graph_class_quota(backend: Backend) -> u64 {
    match backend {
        Backend::Cpu => tenta_backend_cpu::graph::CPU_GRAPH_MEMORY_BYTES,
        Backend::Amd => GPU_GRAPH_CLASS_UNCAPPED,
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => GPU_GRAPH_CLASS_UNCAPPED,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => GPU_GRAPH_CLASS_UNCAPPED,
    }
}

/// **Switches the instruments `--diagnostics` named on, by a plain call into each backend** (owner
/// order of 2026-11-07: no environment variable, no ABI word). Called once, right after the command
/// line is parsed and before any device opens; every instrument it does not switch on stays off.
///
/// # Errors
///
/// A name whose backend this binary was not built with, or a backend that refuses its switches, by
/// name.
pub(crate) fn enable_diagnostics(list: &crate::diagnostics::Diagnostics) -> Result<(), String> {
    use crate::diagnostics::Instrumented;
    crate::diagnostics::keep(list);
    for known in list.rows() {
        match known.backend {
            // the AMD instruments, switched on by name below
            Instrumented::Amd => {}
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            Instrumented::Nvidia => match known.name {
                "nvidia-kernel-profile" => tenta_backend_nvidia::diagnostics::kernel_profile(),
                "nvidia-launch-trace" => tenta_backend_nvidia::diagnostics::launch_trace(),
                "nvidia-graph-profile" => tenta_backend_nvidia::diagnostics::graph_profile(),
                "nvidia-memory-audit" => tenta_backend_nvidia::diagnostics::memory_audit(),
                "nvidia-encoder-timing" => tenta_backend_nvidia::diagnostics::encoder_timing(),
                "nvidia-snapshot-pool-trace" => {
                    tenta_backend_nvidia::diagnostics::snapshot_pool_trace();
                }
                "nvidia-encode-trace" => tenta_backend_nvidia::diagnostics::encode_trace(),
                "nvidia-whisper-timing" => tenta_backend_nvidia::diagnostics::whisper_timing(),
                "nvidia-copy-clock" => tenta_backend_nvidia::diagnostics::copy_clock(),
                "nvidia-drafter-trace" => tenta_backend_nvidia::diagnostics::drafter_trace(),
                "nvidia-tp-overlap-probe" => tenta_backend_nvidia::diagnostics::tp_overlap_probe(),
                "nvidia-skip-kernels" => {
                    let list = list.text(known.name).unwrap_or_default();
                    tenta_backend_nvidia::diagnostics::skip_kernels(list)
                        .map_err(|why| format!("--diagnostics nvidia-skip-kernels: {why}"))?;
                }
                "nvidia-tp-fault" => {
                    let fault = list.text(known.name).unwrap_or_default();
                    tenta_backend_nvidia::diagnostics::tp_fault(fault)
                        .map_err(|why| format!("--diagnostics nvidia-tp-fault: {why}"))?;
                }
                other => return Err(format!("--diagnostics {other}: no NVIDIA instrument")),
            },
            #[cfg(not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))))]
            Instrumented::Nvidia => {
                return Err(format!(
                    "--diagnostics {}: an NVIDIA instrument, and this binary has no NVIDIA backend",
                    known.name
                ));
            }
            // the CPU's switch here; the Apple GPU's is read with its others below
            Instrumented::CpuAndAppleGpu => match known.name {
                "stage-times" => tenta_backend_cpu::diagnostics::stage_times(),
                // one switch for the CPU's engine, the Apple GPU's and AMD's, which write through the same module
                "gemma4-layers" => tenta_backend_cpu::gemma4_layers::enable(
                    list.text(known.name)
                        .map(std::path::PathBuf::from)
                        .unwrap_or_default(),
                    list.text("gemma4-layers-against")
                        .map(std::path::PathBuf::from),
                ),
                "gemma4-layers-against" if list.text("gemma4-layers").is_none() => {
                    return Err(
                        "--diagnostics gemma4-layers-against: needs gemma4-layers=<dir>".to_owned(),
                    );
                }
                "gemma4-layers-against" => {}
                other => return Err(format!("--diagnostics {other}: no CPU instrument")),
            },
            // this binary's own, read where its commands run
            Instrumented::Host => {}
            Instrumented::Serving => match (known.name, list.get(known.name).flatten()) {
                ("verify-width", Some(rows)) => {
                    // a row count: an integer from 2 to 16, refused otherwise
                    if rows.fract() != 0.0 || !(2.0..=16.0).contains(&rows) {
                        return Err(format!(
                            "--diagnostics verify-width={rows}: a whole number of rows from 2 to 16"
                        ));
                    }
                    tenta_serving::execute::fix_verify_width(rows as usize)?;
                }
                ("hot-trace", None) => tenta_serving::hot_trace::ask(),
                ("round-trace", None) => tenta_serving::hot_trace::ask_rounds(),
                ("speculation-gate-trace", None) => {
                    tenta_serving::execute::trace_speculation_gate();
                }
                ("whisper-timing", None) => tenta_serving::speech_model::whisper_timing(),
                (other, _) => return Err(format!("--diagnostics {other}: no serving instrument")),
            },
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            Instrumented::AppleGpu => {}
            #[cfg(not(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")))]
            Instrumented::AppleGpu => {
                return Err(format!(
                    "--diagnostics {}: an Apple GPU instrument, and this binary has no Apple GPU backend",
                    known.name
                ));
            }
        }
    }
    if list.is_on("spec-accept") {
        tenta_backend_amd::diagnostics::speculative_acceptance();
    }
    if list.is_on("round-clock") {
        tenta_backend_amd::diagnostics::round_clock();
    }
    if list.is_on("dispatch-timing") {
        tenta_backend_amd::diagnostics::dispatch_timing();
    }
    if list.is_on("gpu-stamps") {
        tenta_backend_amd::diagnostics::gpu_stamps();
    }
    if list.is_on("timing-grid") {
        tenta_backend_amd::diagnostics::timing_grid();
    }
    for (name, ask) in [
        ("tp-trace", tenta_backend_amd::diagnostics::tp_trace as fn()),
        ("tp-segments", tenta_backend_amd::diagnostics::tp_segments),
        ("tp-census", tenta_backend_amd::diagnostics::tp_census),
        ("plan-dump", tenta_backend_amd::diagnostics::plan_dump),
        (
            "pass-histogram",
            tenta_backend_amd::diagnostics::pass_histogram,
        ),
        ("logit-margin", tenta_backend_amd::diagnostics::logit_margin),
        (
            "staging-timing",
            tenta_backend_amd::diagnostics::staging_timing,
        ),
        ("memory-trace", tenta_backend_amd::diagnostics::memory_trace),
        ("seat-trace", tenta_backend_amd::diagnostics::seat_trace),
    ] {
        if list.is_on(name) {
            ask();
        }
    }
    if let Some(Some(ranks)) = list.get("tp-emulate") {
        if ranks.fract() != 0.0 || ranks < 0.0 {
            return Err(format!(
                "--diagnostics tp-emulate={ranks}: a whole number of rank engines"
            ));
        }
        tenta_backend_amd::diagnostics::tp_emulate(ranks as usize)
            .map_err(|why| format!("--diagnostics tp-emulate: {why}"))?;
    }
    if let Some(links) = list.text("tp-host-links") {
        tenta_backend_amd::diagnostics::tp_host_links(links)
            .map_err(|why| format!("--diagnostics tp-host-links: {why}"))?;
    }
    if let Some(fault) = list.text("tp-fault") {
        tenta_backend_amd::diagnostics::tp_fault(fault)
            .map_err(|why| format!("--diagnostics tp-fault: {why}"))?;
    }
    if let Some(Some(first)) = list.get("gpu-timeline") {
        // a harvest's number, read beside the stamps
        if first.fract() != 0.0 || first < 0.0 || !list.is_on("gpu-stamps") {
            return Err(format!(
                "--diagnostics gpu-timeline={first}: a whole harvest number, beside gpu-stamps"
            ));
        }
        tenta_backend_amd::diagnostics::gpu_timeline(first as u64);
    }
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    {
        use tenta_backend_apple_gpu::diagnostics::{AppleDiagnostics, set};
        if list.is_on("apple-profile") && list.is_on("apple-segments") {
            return Err(
                "--diagnostics apple-profile and apple-segments cut a batch two ways: name one"
                    .to_owned(),
            );
        }
        set(AppleDiagnostics {
            profile: list.get("apple-profile"),
            segments: list.is_on("apple-segments"),
            graph_profile: list.is_on("apple-graph-profile"),
            stage_times: list.is_on("stage-times"),
            step_clock: list.is_on("step-clock"),
            keep_warm: list.is_on("apple-keep-warm"),
            dump_features: list.text("dump-features").map(std::path::PathBuf::from),
        })?;
    }
    Ok(())
}

/// **Whether a backend declares the ABI 18 tensor graph group** (ADR-0045; S6 packet §10): read
/// from the capabilities the backend's registration declares, without registering it or opening a
/// device. A backend that declares the group absent is refused at startup by name, before
/// anything is opened; each GPU backend flips it in its own slice once its YuNet closure passes on
/// its hardware (decision S6-13).
pub(crate) fn serves_tensor_graphs(backend: Backend) -> bool {
    match backend {
        Backend::Amd => tenta_backend_amd::plugin::capability::amd_capabilities().tensor_graph,
        Backend::Cpu => tenta_backend_cpu::capability::cpu_capabilities().tensor_graph,
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => tenta_backend_apple_gpu::capability::serves_tensor_graphs(),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => tenta_backend_nvidia::plugin::capability::serves_tensor_graphs(),
    }
}

/// **The largest single allocation a backend's registration admits** (`limits.max_allocation_bytes`),
/// or `None` where it is not known before a device is opened (an Apple GPU's is its Metal device's
/// `maxBufferLength`). The serve composition's logits buffer holds as many vocabulary rows as it fits
/// (`plugin_session::logits_rows_in_flight`): the CPU backend's 4 MiB holds four rows of a
/// 262,144-entry vocabulary and no more, and the slot count is not bounded by it (ADR-0067).
pub(crate) fn largest_allocation(backend: Backend) -> Option<u64> {
    let bytes = match backend {
        Backend::Amd => {
            tenta_backend_amd::plugin::capability::amd_capabilities()
                .limits
                .max_allocation_bytes
        }
        Backend::Cpu => {
            tenta_backend_cpu::capability::cpu_capabilities()
                .limits
                .max_allocation_bytes
        }
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => 0,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => 0,
    };
    (bytes > 0).then_some(bytes)
}

/// **What a pinned drafter is, for the backend's sizing**: a DFlash drafter by its shape, a MTP head
/// by its shape, its image and the positions each seat's head cache holds.
// The MTP fields are read by the Apple GPU row alone.
#[cfg_attr(
    not(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
pub(crate) enum DrafterSizing<'a> {
    /// A DFlash drafter's shape and what its products keep ([`DFlashProducts`]).
    DFlash(&'a tenta_serving::dflash::DFlashShape, DFlashProducts),
    DSpine(&'a tenta_serving::dspine::DSpineShape),
    Mtp {
        shape: &'a tenta_serving::mtp::MtpShape,
        /// The image's bytes ([`tenta_serving::mtp::MtpPlan::image_bytes`]).
        image_bytes: u64,
        /// The positions of one seat's context, which the head's own key/value cache holds.
        window: u64,
    },
    /// One pinned Nano DFlash2 image and a fixed-size sliding ring a seat.
    NanoMixer {
        affine: bool,
    },
    /// One Nano prediction image, from a sidecar or the target itself.
    NanoMtp {
        /// An embedded head uses the full vocabulary and keeps no coarse weights.
        embedded: bool,
        /// The image's bytes (`NanoMtpHead::image_bytes`).
        image_bytes: u64,
        /// The positions of one seat's context, which the head's own sparse attention keeps.
        window: u64,
        /// The head itself, whose tensors a tensor group cuts into shares.
        #[cfg_attr(
            not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))),
            expect(dead_code, reason = "an NVIDIA group alone cuts it")
        )]
        head: Option<&'a tenta_serving::mtp::NanoMtpHead>,
    },
}

/// **What a DFlash drafter's products keep beside its shape**, read from its catalogue entry before anything is loaded:
/// the encoding its image keeps its projections in ([`tenta_serving::dflash::pinned_projections`]: a GGUF drafter's
/// `Q4_K` blocks, priced as the image holds them) and whether it drafts for Muse Glimmer, whose program runs the
/// drafter's head (the target's) and, on NVIDIA, its `Q4_K` products on per-token codes it keeps
/// (`tenta_backend_nvidia::dense::DrafterProducts::muse_glimmer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DFlashProducts {
    pub(crate) projections: tenta_serving::dflash::DFlashEncoding,
    pub(crate) muse_glimmer: bool,
}

impl DFlashProducts {
    /// A published drafter's interleaved `Q8_0` projections for any target but Muse Glimmer.
    #[cfg(test)]
    pub(crate) const Q8: Self = Self {
        projections: tenta_serving::dflash::DFlashEncoding::Q8_0,
        muse_glimmer: false,
    };

    /// **The products of `entry`'s drafter**: its pinned files' encoding and its target's architecture.
    pub(crate) fn of(entry: &tenta_serving::dflash::DrafterEntry) -> Self {
        Self {
            projections: tenta_serving::dflash::pinned_projections(entry),
            muse_glimmer: entry.target.architecture
                == tenta_serving::ModelFamily::MuseGlimmerText.architecture(),
        }
    }
}

/// **The target a drafter is planned beside**: the served window (each seat's row of positions) and the target's shape,
/// which a backend cuts the drafter's buffers by (the NVIDIA drafter's rotary tables over the window, its work over the
/// target engine's pass rows).
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))),
    allow(dead_code)
)]
pub(crate) struct DrafterTarget<'a> {
    pub(crate) window: u64,
    pub(crate) shape: &'a tenta_serving::plugin::ModelShapeRepr,
    /// **Whether the drafter's card shares the host's memory** ([`card_shares_host_memory`] of the drafter's card): the
    /// NVIDIA drafter's allocations are priced at that card's granule. A card nothing could be read of answers `false`
    /// and keeps the discrete card's price, over what an integrated card takes, never under.
    pub(crate) unified: bool,
}

/// **The rows one batched prefill call may carry on `backend`** (ABI 30 group 31, ADR-0058), or zero for one chunk's
/// width (the narrower chunks of other seats ride beside it). The NVIDIA plugin packs chunks of several seats into one
/// pass of up to 1,024 rows on an sm_86 card (`plugin::prefill_call_rows`: on an RTX 3090 prefill +5 % to +21 %, decode
/// +2.5 % to +6.6 %, time to first token lower, `evidence/TF-P02-104/scale-32-clients-sm86-20261106.md`) and keeps one
/// chunk's width a call elsewhere, the pass itself for the hybrid engine on one card, whose calls stop at a layer's end
/// ([`NVIDIA_HYBRID_CUT`]): on the GB10, 32 simultaneous ~700-token prompts raised the median first-token time from
/// 11.3 s to 14.1 s with calls of 512 rows and 16.0 s with 1,024 (`evidence/TF-P02-105/spark-baselines.md`). The other
/// backends are bound by their matrix units at a chunk's width (ADR-0058 section 1: two full chunks gain about 2 %) and
/// keep one chunk a call. Only a model whose seats cannot rewind (the hybrid engines, the ones measured) packs; a dense
/// model's engine keeps one chunk a call, but for Muse Glimmer's dense program on one NVIDIA card, whose calls carry a
/// chunk of each of eight seats (`plugin::packs_rewinding_prompts`, `plugin::prefill_call_rows`; TF-P02-141, eight own 1K
/// clients on the GB10, `evidence/TF-P02-141/gb10-muse-glimmer-c8-packing-20261219.md`). AMD's mixed engine packs a routed-stream model's whole chunks (Qwen4-35B-A3B
/// on one card, and on every rank of an in-process tensor group, each its share of the same pass) into one pass of
/// `PACKED_PROMPT_ROWS`, and a call carries that many rows (`evidence/TF-P02-140/amd-qwen4-packed-prompts-20261211.md`);
/// a rank that packs nothing (a grid, a remote rank, a compressed exchange) runs the call's chunks one a pass.
pub(crate) fn packed_prefill_rows(
    backend: Backend,
    seats_rewind: bool,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    cards: u32,
) -> usize {
    let _ = (seats_rewind, shape, cards);
    match backend {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia
            if !seats_rewind || tenta_backend_nvidia::plugin::packs_rewinding_prompts(shape) =>
        {
            let rows = usize::try_from(tenta_backend_nvidia::plugin::prefill_call_rows(
                shape,
                nvidia_card_total(),
                nvidia_compute_capability(),
                u64::from(cards),
            ))
            .unwrap_or(0);
            if cards <= 1 && nvidia_hybrid(shape) {
                rows.max(prefill_chunk_tokens())
            } else {
                rows
            }
        }
        Backend::Amd if !seats_rewind && shape.stream.stream_present == 1 => {
            tenta_backend_amd::kernels::schedule::PACKED_PROMPT_ROWS
        }
        Backend::Amd if shape.gdp[0] != 0 => tenta_backend_amd::plugin::NANO_BLOCK_ROWS,
        _ => 0,
    }
}

/// **Whether NVIDIA's hybrid engine serves a model of `shape`** (Qwen3.5 and Qwen3.8): a recurrence beside attention
/// layers, with no routed stream and no GDP schedule, each of which has an engine of its own.
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
fn nvidia_hybrid(shape: &tenta_serving::plugin::ModelShapeRepr) -> bool {
    shape.recurrence_present != 0 && shape.stream.stream_present == 0 && shape.gdp[0] == 0
}

/// **The start line's words for the packed-call rule of this model** (`pass_rule=`): which table entry, the working set
/// the shape adds and the card's budget; empty where the backend has no such rule.
pub(crate) fn packed_prefill_rule(
    backend: Backend,
    seats_rewind: bool,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    cards: u32,
) -> String {
    let _ = (seats_rewind, shape, cards);
    match backend {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia
            if seats_rewind && !tenta_backend_nvidia::plugin::packs_rewinding_prompts(shape) =>
        {
            "pass_rule=one-chunk-a-call-dense".to_owned()
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => tenta_backend_nvidia::plugin::prefill_call_rule(
            shape,
            nvidia_card_total(),
            nvidia_compute_capability(),
            u64::from(cards),
        ),
        _ => String::new(),
    }
}

/// **What a backend states about mixed rounds for one model** (TF-P02-128, ADR-0062 slice S2,
/// option C1): whether a one-token deciding chunk of its `prefill_rows` answers, bit for bit, the
/// row its ordinary decode step answers, through the same head, so the serving round may let every
/// decode row ride the round's prefill call ([`tenta_serving::concurrent::MixedRounds`]).
///
/// No ABI word carries it: it is this binary's per-backend statement, next to the shape constants
/// above, and a backend starts **off**. A backend moves to [`Self::Declared`] only after its
/// row differential of ADR-0062 ("The bit-for-bit proof each backend must pass") holds on its
/// hardware.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MixedRoundsDeclaration {
    /// Proven: rounds mix.
    // Constructed on the NVIDIA build only.
    #[allow(dead_code)]
    Declared(tenta_serving::concurrent::MixedRounds),
    /// The engine is expected to answer the bits but has not been shown to: off.
    Unproven { pending: &'static str },
    /// Never, whatever is asked: the reason the one-token chunk is not the step.
    Refused(&'static str),
}

/// **The machine's available physical memory where the host cannot read `/proc/meminfo`** (Windows, from `GlobalMemoryStatusEx`
/// through the NVIDIA backend's driver layer), `None` everywhere else. Consumed by [`system_memory_or_os`].
#[cfg(all(feature = "nvidia", windows))]
fn os_available_memory() -> Option<u64> {
    tenta_backend_nvidia::driver::windows_host_memory().map(|(available, _)| available)
}

#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
fn os_available_memory() -> Option<u64> {
    tenta_backend_apple_gpu::capability::host_available_memory()
}

#[cfg(not(any(
    all(feature = "nvidia", windows),
    all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")
)))]
fn os_available_memory() -> Option<u64> {
    None
}

/// **What a unified device had available for its ceiling** (owner rule of 2026-11-12, the Mac
/// session's proposal): on the Apple GPU the smaller of the device's own free figure
/// (`recommendedMaxWorkingSetSize` less `currentAllocatedSize`) and the host's reclaimable available
/// memory (free, file-backed pageable and unwired purgeable pages less the free target, the ADR-0039
/// amendment of 2026-10-09); on every other backend the device's own free figure (a GB10's CUDA free
/// already reflects host use).
///
/// **The host's figure is the one `serve` read at its start** (the RAM ceiling's reading, taken
/// before anything else of the server) wherever there is one, and the reading now only without it:
/// the device's first reading comes at the first placement report, after the server has already
/// read a drafter's source into its own memory (Bielik 7B's DFlash drafter, 1.97 GB on the 16 GB M4),
/// and a share of what was left after that cut the ceiling by 90 % of the drafter's bytes, which
/// the split then charged again as the drafter's part.
pub(crate) fn unified_available(backend: Backend, device_free: u64) -> u64 {
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if matches!(backend, Backend::AppleGpu) {
        // serve's RAM ceiling reading where there is one, else a one-shot command's own reading at its start
        let at_start = crate::memory_ceiling::ram()
            .map(|ram| ram.figures().0)
            .filter(|&available| available > 0)
            .or_else(crate::memory_ceiling::host_available_at_start);
        return unified_share_base(device_free, at_start, os_available_memory);
    }
    let _ = backend;
    device_free
}

/// [`unified_available`] over its readings: the device's free figure, held to the host's reading
/// at the server's start, else to the host's reading `now`, else the device's figure alone.
#[cfg(any(
    test,
    all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")
))]
fn unified_share_base(
    device_free: u64,
    at_start: Option<u64>,
    now: impl FnOnce() -> Option<u64>,
) -> u64 {
    at_start
        .or_else(now)
        .map_or(device_free, |host| device_free.min(host))
}

/// **Whether `backend`'s card is a discrete device whatever its size beside the host's memory**: an NVIDIA card whose
/// architecture does not share the host's memory (the RTX 4090's 24 GB beside a 32 GB host is not a unified device, which
/// the size heuristic of `memory_ceiling::is_unified` took it for). Every other backend leaves the heuristic to decide.
pub(crate) fn discrete_by_architecture(backend: Backend) -> bool {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend.is_nvidia() {
        return nvidia_compute_capability()
            .and_then(tenta_backend_nvidia::kernel::Target::of_capability)
            .is_some_and(|target| !target.shares_host_memory());
    }
    let _ = backend;
    false
}

/// **Whether `backend` is NVIDIA and its card's architecture could not be read or is not one this build knows** (the
/// capability query failed, or `Target::of_capability` names no target: sm_80, sm_120): [`may_share_host_memory`]
/// then answers `true` and the device's first reading decides by its tiers and size, which a one-shot command says
/// on a line.
pub(crate) fn architecture_unread(backend: Backend) -> bool {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend.is_nvidia() {
        return nvidia_compute_capability()
            .and_then(tenta_backend_nvidia::kernel::Target::of_capability)
            .is_none();
    }
    let _ = backend;
    false
}

/// **Whether `backend`'s device can be one whose memory is the host's own**, known before any device is opened: never
/// an AMD card (the backend drives discrete Radeon cards alone) and never an NVIDIA card whose architecture has memory
/// of its own; the CPU, the Apple GPU and an NVIDIA device that shares the host's memory (the GB10) can. What a
/// one-shot command asks before it holds its conditional ceiling: where the answer is `false` it holds none and
/// reads nothing for it, so its road is what it was before the ceiling existed (the review of 4e69c087d: on a
/// discrete card with no flag the ceiling's own reading was one more backend create, open, report and close, and
/// every later reading asked the NVIDIA driver for the card's architecture again).
///
/// **What the NVIDIA answer costs and which card it asks** (the coordinator's two conditions of 2026-11-20, read off
/// the driver layer): `nvidia_compute_capability` loads the driver library, calls `cuInit(0)`, `cuDeviceGet` and two
/// `cuDeviceGetAttribute`s; it creates NO context and holds nothing open (a context is `Driver::open`'s, a GPU
/// process's footprint), and the same call is already made on every NVIDIA load's road for the weight bridges. It
/// asks CUDA ordinal 0, which IS the card an NVIDIA model loads on: the backend begins every load on the primary
/// card, the first of `CUDA_VISIBLE_DEVICES`, and `--devices` is refused unless it begins there
/// ([`device_ordinals`]), so no other card's architecture can be the loading card's.
pub(crate) fn may_share_host_memory(backend: Backend) -> bool {
    !matches!(backend, Backend::Amd) && !discrete_by_architecture(backend)
}

/// **Whether an ended process's memory comes back behind its end** on `backend`'s device, so that a start right behind a
/// server that was stopped waits for it (`main::wait_for_an_ended_server`). Measured on the Apple GPU: 0.66 s behind the
/// end of a server of 57 GB.
pub(crate) const fn memory_comes_back_late(backend: Backend) -> bool {
    match backend {
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => true,
        _ => false,
    }
}

/// What the whole system has wired, on a device of [`memory_comes_back_late`]; nothing elsewhere.
pub(crate) fn wired_memory(backend: Backend) -> u64 {
    match backend {
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => tenta_backend_apple_gpu::capability::wired_memory().unwrap_or(0),
        _ => 0,
    }
}

/// **The system memory reading where `/proc/meminfo` may be absent**: `MemAvailable` where it is read, else the operating
/// system's own call (Windows, the NVIDIA backend's driver layer), else the unread reading. Read by the consumers whose answer
/// moves no pool: a graph server's account (TF-P02-080 NV-2, an unread reading refuses it by name), the drafter's pageable room
/// (the NVIDIA report carries no host tier) and the cut of the optional host stores' defaults under `--ram` (the 4090: an unread
/// host left the defaults whole and the RAM line refused a `--ram 12GiB` start over a store nobody wrote) and the prefix
/// cache's memory tier's default (`cache_tier_ram_bytes_now`: an eighth of the host on every system). The pool plan and
/// every other division read [`tenta_serving::placement::SystemMemory::read`], unread on Windows (the 4090's pool plan regressed
/// from 980 to 68 MB when its host tier was fed from the OS).
pub(crate) fn system_memory_or_os() -> tenta_serving::placement::SystemMemory {
    let read = tenta_serving::placement::SystemMemory::read();
    match available_or_os(read.available(), os_available_memory()) {
        Some(available) if read.available().is_none() => {
            tenta_serving::placement::SystemMemory::from_os_available(available)
        }
        _ => read,
    }
}

/// **[`system_memory_or_os`]'s rule over its two readings**: `MemAvailable` where `/proc/meminfo` answers it, else the
/// operating system's own call, else unread.
pub(crate) const fn available_or_os(meminfo: Option<u64>, os: Option<u64>) -> Option<u64> {
    match meminfo {
        Some(available) => Some(available),
        None => os,
    }
}

/// **The host's available memory, as a load's peak is held to it and read around it** ([`crate::memory_ceiling::LoadPeak`],
/// `PluginHost::admit_load_peak`): [`system_memory_or_os`]'s figure, since this reading moves no pool either (it refuses a
/// start whose staging host memory cannot hold, and prints what a load left); `None` where the host cannot be read.
pub(crate) fn host_available_for_a_load() -> Option<u64> {
    system_memory_or_os().available()
}

/// **The system memory reading a CPU decoder's resident budget is held to**: `MemAvailable` where `/proc/meminfo` is read, else the CPU backend's own reading of the operating
/// system's counters (Windows), else the unread reading, which refuses the load by name.
pub(crate) fn cpu_system_memory() -> tenta_serving::placement::SystemMemory {
    let read = tenta_serving::placement::SystemMemory::read();
    match (
        read.available(),
        tenta_backend_cpu::attest::available_memory(),
    ) {
        (None, Some(available)) => {
            tenta_serving::placement::SystemMemory::from_os_available(available)
        }
        _ => read,
    }
}

/// **The rows one prompt pass of the NVIDIA hybrid engine holds for a model of `shape`**: the plugin's own rule
/// (`plugin::packed_pass_rows`: 1,024 rows for a shape the sm_86 table admits, else 256, 512 on a card of 64 GiB or more), the
/// one rule the plugin's sizing words read too, so the host's pass and the backend's agree. A mixed call larger than it is split by the
/// plugin into one pass a chunk length (measured on the GB10: 220 ms against 132 ms), so the host
/// never sends one (TF-P02-128b). With 256 rows a full 256-token chunk leaves no room for decode
/// rows; 512 rows take a chunk and up to 256 riders in one pass.
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
fn nvidia_mixed_pass_rows(shape: &tenta_serving::plugin::ModelShapeRepr, cards: u32) -> usize {
    // a Gemma 4 program on one card holds the decode rows a mixed pass carries past a whole chunk (ADR-0062's riders)
    cut_to_the_offered_word(
        usize::try_from(tenta_backend_nvidia::plugin::packed_pass_rows(
            shape,
            nvidia_card_total(),
            nvidia_compute_capability(),
            u64::from(cards),
        ))
        .unwrap_or(256),
    ) + usize::try_from(tenta_backend_nvidia::plugin::rider_rows(
        shape,
        u64::from(cards),
    ))
    .unwrap_or(0)
}

/// **`rows` of a pass no wider than the widest prompt word the selected model offers a seat** (`precision::offered_word`,
/// the plan's `prompt-pass` `parameters[2]`, ADR-0050 amendment of 2026-12-08), never narrower than the served chunk: the
/// plugin cuts its passes so (`plugin::offered_pass_rows`), and the host's rounds and a drafter's buffers follow it.
/// `rows` itself where no word is offered.
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
fn cut_to_the_offered_word(rows: usize) -> usize {
    crate::precision::offered_word().map_or(rows, |offered| {
        rows.min(offered.max(prefill_chunk_tokens()))
    })
}

/// **The rows of the prompt pass of the engine serving a model of `shape` on `backend`**, for the mixed-round declaration:
/// the NVIDIA plugin's rule, and a chunk's width on every other backend (which states its own pass).
pub(crate) fn engine_pass_rows(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    cards: u32,
) -> usize {
    let _ = (shape, cards);
    match backend {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => nvidia_mixed_pass_rows(shape, cards),
        _ => 256,
    }
}

/// The memory of the card the NVIDIA backend serves on, read without opening it (the serving process holds the card's lock).
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
fn nvidia_card_total() -> Option<u64> {
    tenta_backend_nvidia::driver::Driver::load()
        .and_then(|driver| driver.total_memory(0))
        .ok()
}

/// **What a served model is made of, for the mixed-round proof scope** ([`nvidia_mixed_proven`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MixedScope {
    /// The compute capability of the card the model is served on, `None` where it cannot be read.
    pub(crate) compute_capability: Option<(u32, u32)>,
    /// The key/value cache encoding of the effective plan (`"f16"`, `"fp8"`).
    pub(crate) kv_cache: &'static str,
    /// The cards of the model's tensor group (1 for one card), `0` where the composition cannot be read.
    pub(crate) cards: u32,
    /// The rows of the model's prompt pass (`nvidia_mixed_pass_rows`).
    pub(crate) pass_rows: usize,
    /// A drafter is attached.
    pub(crate) drafter: bool,
    /// A vision tower is attached (`--mmproj`).
    pub(crate) tower: bool,
    /// The dense engine runs a mixed pass for the model (`tenta_backend_nvidia::plugin::dense_mixed_pass`: Gemma 4 with
    /// no per-layer inputs).
    pub(crate) dense_mixes: bool,
}

use tenta_serving::concurrent::{DELTA_GROUP_TOKENS, Piece};

/// The piece of a GB10's rounds: a pass of 225 to 256 rows takes 151 ms on Qwen3.8 27B NVFP4, one of 257 to 288 takes 188 and one
/// of 449 to 480 takes 229. With at least 448 rows a burst of 32 ends its prompts as early as with whole chunks (15.2 s); with 224
/// it takes 24.4 s and waits 0.04 s less.
#[cfg_attr(
    not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))),
    allow(dead_code)
)]
const GB10_PIECE: Piece = Piece {
    least: 448,
    tile: 256,
    group: DELTA_GROUP_TOKENS,
    floor: true,
};

/// The piece of a GB10's rounds of Gemma 4: the dense program's pass costs nearly by its rows. A 31.5K prompt of the 31B
/// `Q4_0` beside eight decoders has its first token after 47.8 s with 224 rows and 47.4 with 448, the longest wait 0.41
/// against 0.86 s.
#[cfg_attr(
    not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))),
    allow(dead_code)
)]
const GB10_DENSE_PIECE: Piece = Piece {
    least: 224,
    ..GB10_PIECE
};

/// The piece of an RTX 3090's rounds: a pass of 64 to 127 rows takes 120 ms on Qwen3.8 27B Q4_K_M and one of 128 to 191 takes 190.
#[cfg_attr(
    not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))),
    allow(dead_code)
)]
const SM86_PIECE: Piece = Piece {
    least: 64,
    tile: 64,
    group: DELTA_GROUP_TOKENS,
    floor: true,
};

/// One proven entry of an NVIDIA engine's mixed rounds ([`NVIDIA_MIXED_PROVEN`], [`NVIDIA_DENSE_MIXED_PROVEN`]).
#[cfg_attr(
    not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))),
    allow(dead_code)
)]
struct MixedProof {
    compute_capability: (u32, u32),
    kv_cache: &'static str,
    /// Whether the entry's proof ran with a vision tower attached.
    tower: bool,
    /// The cards of the tensor group the proof ran on (1: one card).
    cards: u32,
    /// Whether the proof also ran with the model's drafter attached; it always ran without one.
    drafter: bool,
    /// How a mixed round cuts a chunk (`MixedRounds::piece`), measured on that architecture; `None` where a round carries
    /// whole chunks.
    piece: Option<Piece>,
    evidence: &'static str,
}

impl MixedProof {
    /// Whether the proof covers what a model is served on, its drafter aside.
    fn covers(&self, scope: MixedScope) -> bool {
        Some(self.compute_capability) == scope.compute_capability
            && self.kv_cache == scope.kv_cache
            && self.tower == scope.tower
            && self.cards == scope.cards
            && !self.evidence.is_empty()
    }
}

/// **The proven entries of the NVIDIA hybrid mixed-round proof.** An entry is a card architecture with a cache encoding (and a
/// vision tower or not), one card, no drafter, the exact compute plan, proven bit for bit by solo-against-batch equality over
/// HTTP (`scripts/solo_vs_batch_cell.sh`, `scripts/image_solo_vs_batch_cell.py`): staggered clients, three bursts, speculation
/// off and default (the sm_89 entries at 512-row passes, then set by the developer switch `TENTA_NVIDIA_PACKED_ROWS`, now deleted:
/// a wider pass for an architecture is a row of the plugin's table). Widening the scope is adding an entry with the path of its
/// evidence.
#[cfg_attr(
    not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))),
    allow(dead_code)
)]
const NVIDIA_MIXED_PROVEN: &[MixedProof] = &[
    // Qwen3.8 27B NVFP4 on a GB10
    MixedProof {
        compute_capability: (12, 1),
        kv_cache: "f16",
        tower: false,
        cards: 1,
        drafter: true,
        piece: Some(GB10_PIECE),
        evidence: "evidence/TF-P02-104/nvidia-hybrid-prompt-cut-20261225.md",
    },
    // Qwen3.5 0.8B and 4B, Qwen3.8 27B Q4_K_M and MXFP4 on an RTX 3090, 32 clients. The 3090's default pass is 1,024 rows
    // (`plugin::prefill_call_rows`): answers equal across 8 and 32 simultaneous clients (`evidence/TF-P02-104/scale-32-clients-sm86-20261106.md`) and
    // the engine test `hybrid_chunks_packed_into_one_pass_answer_their_solo_bits_at_every_pass_width`.
    MixedProof {
        compute_capability: (8, 6),
        kv_cache: "f16",
        tower: false,
        cards: 1,
        drafter: false,
        piece: Some(SM86_PIECE),
        evidence: "evidence/TF-P02-104/hybrid-decode-sm86-20261103.md",
    },
    // The same on an RTX 3090 with the key/value cache in E4M3 (`--kv-cache fp8`): Qwen3.5 0.8B and 4B, Qwen3.8 27B Q4_K_M.
    MixedProof {
        compute_capability: (8, 6),
        kv_cache: "fp8",
        tower: false,
        cards: 1,
        drafter: false,
        piece: None,
        evidence: "evidence/TF-P02-104/hybrid-decode-sm86-20261103.md",
    },
    // Qwen3.8 27B MXFP4 on a tensor group of two RTX 3090s (`--devices a,b --span tensor`); the K-quant 27B is refused by name on a group.
    MixedProof {
        compute_capability: (8, 6),
        kv_cache: "f16",
        tower: false,
        cards: 2,
        drafter: false,
        piece: None,
        evidence: "evidence/TF-P02-104/hybrid-decode-sm86-20261103.md",
    },
    // Qwen3.5 0.8B and 4B on an RTX 4090 (Ada, sm_89), 512-row passes, 32 staggered clients, 3 bursts, speculation default and off:
    // the f16 cache and the key/value cache in E4M3. The 27B ran there with its DFlash drafter attached, which this table does not cover.
    MixedProof {
        compute_capability: (8, 9),
        kv_cache: "f16",
        tower: false,
        cards: 1,
        drafter: false,
        piece: None,
        evidence: "evidence/TF-P02-104/mixed-rounds-ada-sm89-20261103.md",
    },
    MixedProof {
        compute_capability: (8, 9),
        kv_cache: "fp8",
        tower: false,
        cards: 1,
        drafter: false,
        piece: None,
        evidence: "evidence/TF-P02-104/mixed-rounds-ada-sm89-20261103.md",
    },
    // Qwen3.8 27B Q4_K_M with its vision tower on an RTX 3090: 8 image chats and 8 long text chats, mixed rounds engaged.
    MixedProof {
        compute_capability: (8, 6),
        kv_cache: "f16",
        tower: true,
        cards: 1,
        drafter: false,
        piece: None,
        evidence: "evidence/TF-P02-104/hybrid-decode-sm86-20261103.md",
    },
];

/// **The one rule of where the NVIDIA hybrid mixed-round proof holds**: the piece a round carries inside the proven scope
/// ([`NVIDIA_MIXED_PROVEN`]), else the name of what is outside it.
#[cfg_attr(
    not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))),
    allow(dead_code)
)]
pub(crate) fn nvidia_mixed_proven(scope: MixedScope) -> Result<Option<Piece>, &'static str> {
    if scope.compute_capability.is_none() {
        return Err("the card's compute capability could not be read");
    }
    let Some(proof) = NVIDIA_MIXED_PROVEN.iter().find(|proof| proof.covers(scope)) else {
        return Err(
            "this card architecture, cache encoding, tower and number of cards have no solo-equality proof yet (TF-P02-104)",
        );
    };
    if scope.drafter && !proof.drafter {
        return Err("a drafter has no solo-equality proof yet (TF-P02-104)");
    }
    Ok(proof.piece)
}

/// **The proven entries of the NVIDIA dense engine's mixed rounds** (Gemma 4 with no per-layer inputs on one card): a card
/// architecture with a cache encoding, its drafter attached or not, proven by the engine's permanent mixed-pass test
/// (`gemma4_step::a_mixed_passs_runs_answer_their_own_passes_bits`: every run the bits of its own pass), the served
/// burst's texts and its tokens a verify round (the drafter appends a mixed pass's rows as it appends any pass wider than
/// its narrow capture, from half-precision taps: a context the target never reads, its quality seen in acceptance).
#[cfg_attr(
    not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))),
    allow(dead_code)
)]
const NVIDIA_DENSE_MIXED_PROVEN: &[MixedProof] = &[
    MixedProof {
        compute_capability: (12, 1),
        kv_cache: "f16",
        tower: false,
        cards: 1,
        drafter: true,
        piece: Some(GB10_DENSE_PIECE),
        evidence: "evidence/TF-P02-104/gb10-gemma4-31b-nvfp4-riders-20261213.md",
    },
    // the pool of E4M3 codes (ADR-0050 amendment of 2026-12-15): the mixed-pass test's second road
    MixedProof {
        compute_capability: (12, 1),
        kv_cache: "fp8",
        tower: false,
        cards: 1,
        drafter: true,
        piece: Some(GB10_DENSE_PIECE),
        evidence: "evidence/TF-P02-104/gb10-gemma4-31b-nvfp4-fp8-cache-20261215.md",
    },
];

/// [`NVIDIA_DENSE_MIXED_PROVEN`]'s scope: the piece a round carries where an entry covers it (a drafter attached or not),
/// else the name of what is outside it.
#[cfg_attr(
    not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))),
    allow(dead_code)
)]
pub(crate) fn nvidia_dense_mixed_proven(scope: MixedScope) -> Result<Option<Piece>, &'static str> {
    if scope.compute_capability.is_none() {
        return Err("the card's compute capability could not be read");
    }
    NVIDIA_DENSE_MIXED_PROVEN
        .iter()
        .find(|proof| proof.covers(scope) && (proof.drafter || !scope.drafter))
        .map(|proof| proof.piece)
        .ok_or("the dense engine's mixed pass has no proof on this card architecture and cache encoding yet (TF-P02-104)")
}

/// Whether `backend`'s mixed-round declaration decides on the cache encoding itself ([`nvidia_mixed_proven`]) instead of
/// requiring an f16 cache.
const fn backend_names_cache_encodings(backend: Backend) -> bool {
    backend.is_nvidia()
}

/// The compute capability of the card the NVIDIA backend serves on, read without opening it.
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
pub(crate) fn nvidia_compute_capability() -> Option<(u32, u32)> {
    tenta_backend_nvidia::driver::Driver::load()
        .and_then(|driver| driver.compute_capability(0))
        .ok()
}

#[cfg(not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn nvidia_compute_capability() -> Option<(u32, u32)> {
    None
}

/// **The target a graph load under `realization` runs on `card`, as the host's per-target graph tables key it**
/// (`precision::HALF_ACTIVATION_CLASSES`): on the NVIDIA backend the profile its kernels are built for, the driver's compute
/// capability of the card the graph device opened on (`card`, its physical id, CUDA ordinal `card - 1`,
/// [`nvidia_driver_ordinal`]) mapped by the backend's own [`tenta_backend_nvidia::kernel::Target::of_capability`] (the one
/// function the plugin's graph load keys every kernel table by, `plugin::graph::card_target`), named by `Target::key` as the
/// golden files name it. `None` on every other backend (no row keys them yet), where the capability cannot be read, and on a
/// card the backend has no kernels for. The opened device's identity (group 14) is descriptive and never read for it.
pub(crate) fn graph_target(realization: &str, card: u64) -> Option<&'static str> {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if realization == tenta_serving::graph::NVIDIA_REALIZATION_ID {
        let ordinal = nvidia_driver_ordinal(card)?;
        return tenta_backend_nvidia::driver::Driver::load()
            .and_then(|driver| driver.compute_capability(ordinal))
            .ok()
            .and_then(tenta_backend_nvidia::kernel::Target::of_capability)
            .map(tenta_backend_nvidia::kernel::Target::key);
    }
    let _ = (realization, card);
    None
}

/// **The architecture that a model's single-term BF16 prompts are pinned to on `card`**
/// ([`tenta_serving::composition::activation_versions`]): an NVIDIA card's [`graph_target`], `None` on every other backend.
///
/// # Errors
///
/// An NVIDIA card whose target cannot be read, by its number.
pub(crate) fn prompt_architecture(
    backend: Backend,
    card: u64,
) -> std::io::Result<Option<&'static str>> {
    if !backend.is_nvidia() {
        return Ok(None);
    }
    graph_target(backend.realization_id(), card)
        .map(Some)
        .ok_or_else(|| {
            std::io::Error::other(format!(
                "the architecture of card {card} cannot be read, and a single-term BF16 prompt is not cached without it"
            ))
        })
}

/// **Every NVIDIA kernel profile's key** (`Target::key` of `Target::ALL`), the keys a row of a per-target graph table may name.
#[cfg(all(
    test,
    feature = "nvidia",
    any(target_os = "linux", target_os = "windows")
))]
pub(crate) fn nvidia_target_keys() -> Vec<&'static str> {
    tenta_backend_nvidia::kernel::Target::ALL
        .iter()
        .map(|target| target.key())
        .collect()
}

/// **Whether what this server holds in host memory beyond its named parts is read from the PROCESS's own resident
/// figure on `backend`'s unified device, and not from the fall of the machine's available memory** (design B of
/// 2026-11-20). The machine's fall carries everything else that moved on the machine in those seconds: on the GB10
/// 0.1 to 0.9 GB of physical pages that were simply not free yet for seconds after the drafter's conversion gave
/// 2 GB back, wandering start to start, so the pool cut from it was not byte-stable (Spark's samples of
/// `/proc/<pid>/status` and `/proc/meminfo`). What is inside the process's figure is a per-platform fact, stated
/// here only with a measurement:
///
/// - **NVIDIA on a unified card (the GB10)**: nothing of the device is in `VmRSS` (the driver's count rose by
///   39.8 GB across a load while `VmRSS` fell: the weights, the pool and the context are the driver's kernel-side
///   pages) and the weight file is read, not mapped (`RssFile` 31 to 53 MiB). So the remainder is
///   the process's own memory ([`process_resident_bytes`]) less the image in flight: 291 MiB at the plan with DFlash 2 (read
///   as `VmRSS` then), within about 10 MiB across three starts.
/// - **The Apple GPU**: the whole device IS inside `phys_footprint` (Metal's buffers, to the megabyte: Bielik 7B's
///   8,136 MB beside the device's 8,532,918,272 B) and no weight file is ever mapped (the weights are read into
///   Metal buffers; "mapped file" 0 B through a whole load), so the remainder is `phys_footprint - device held -
///   the host tables a drafter's device price charges - image in flight`
///   ([`device_is_inside_the_process_figure`], [`host_bytes_priced_on_device`]): 157 to 165 MB at Bielik's plan
///   across six starts where the machine's fall read 119 to 318 MB
///   (`evidence/TF-P02-104/apple-ram-other-20261120.md`). A plan-time figure does not contain the driver's unmapped
///   graphics memory (152 to 200 MB), which appears only once passes run.
/// - Every other backend: the machine's fall, as before.
pub(crate) const fn other_is_the_processes(backend: Backend) -> bool {
    backend.is_nvidia() || backend.is_apple_gpu()
}

/// **Whether `backend`'s unified device is inside its process's resident figure** ([`process_resident_bytes`]), so
/// that what the device holds comes off the figure before the remainder is read: true on the Apple GPU (Metal's
/// shared-storage buffers are the process's own pages), false on the GB10 (the driver's kernel-side pages) and
/// wherever the figure is not read.
pub(crate) const fn device_is_inside_the_process_figure(backend: Backend) -> bool {
    backend.is_apple_gpu()
}

/// **The host memory the backends hold now for parts a device's price already charges** (the Apple GPU's DSpine
/// walk tables, 762,839,040 B on the Qwen 3.8 27B: host heap the engine reads in place, charged with the drafter's
/// device part): inside the process's figure and outside the device's counter, so it comes off with the device
/// where the device is inside the figure. Zero on every other backend and before a drafter attaches.
pub(crate) fn host_bytes_priced_on_device() -> u64 {
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    {
        tenta_backend_apple_gpu::capability::host_bytes_priced_on_device()
    }
    #[cfg(not(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")))]
    {
        0
    }
}

/// **This process's own memory**, where the platform gives it with no setting: `RssAnon` and `VmSwap` of
/// `/proc/self/status` on Linux, the physical footprint of `task_info` on an Apple silicon Mac (the Apple GPU backend's
/// reader); unread elsewhere (the caller then keeps the machine's fall, the larger and conservative figure, so an unread
/// figure never raises a pool). Not `VmRSS` (the AMD coordinator's ruling of 2026-12-06): its file-backed and shared
/// pages (the binary, mapped files) are the page cache's, which the host takes back under pressure and its available
/// figure already counts; and a page the kernel swaps out is still the process's own, charged on purpose though it holds
/// no RAM until it faults back (the conservative side). On the GB10's 31B default start the plan reads nothing swapped
/// (`RssAnon` 239 MiB against `VmRSS` 266 MiB, one 64 MiB granule less charged); the load then lifts `RssAnon` to about
/// 36 GB for a while, and at ready the kernel has swapped 1.41 GB of the process out (`RssAnon` 157,720 kB, `VmSwap`
/// 1,380,492 kB; `evidence/TF-P02-104/raw/gb10-one-memory-charge-20261206/sizes/default/`). No reader on the GB10 takes
/// the figure after the plan, so that later growth stays uncharged by it
/// (`decisions/ADR-0067-amendment-2026-12-06-one-memory-charges-the-process.md`).
pub(crate) fn process_resident_bytes() -> Option<u64> {
    apple_process_footprint().or_else(|| {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .as_deref()
            .and_then(process_memory_of)
            .filter(|bytes| *bytes > 0)
    })
}

/// **Bring back what the kernel swapped out of this process while it loaded, and keep it in memory**, on a device whose
/// memory is the host's. The weights and the pool take the memory there faster than the kernel gives up file cache, and it
/// swaps the server's own memory out beside them, for seconds behind the load too. The first prompts then wait for it page
/// by page while the card has nothing to do: 0.3 to 0.6 s each on one GB10
/// (`evidence/TF-P02-142/nvidia-own-memory-in-swap-20261227.md`). `--vram` and `--ram` charge this memory already. Not on
/// the CPU backend, whose pool and copied weights are the process's own memory: locking those was not measured. Answers the
/// line of the start, `None` for the CPU, for a device with memory of its own or where the platform does not say.
pub(crate) fn keep_own_memory(backend: Backend) -> Option<String> {
    let now = |key: &str| {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        status_bytes(&status, key)?
    };
    let before = now("VmSwap:")?;
    if matches!(backend, Backend::Cpu) || !crate::memory_ceiling::unified_device_read() {
        return None;
    }
    let started = std::time::Instant::now();
    tenta_serving::plugin::keep_own_pages();
    Some(format!(
        "own_memory swapped_out={before} still_out={} locked={} secs={:.3}",
        now("VmSwap:").unwrap_or(0),
        now("VmLck:").unwrap_or(0),
        started.elapsed().as_secs_f64()
    ))
}

/// **What this process has allocated on the device that is inside its figure, by the device's own counter**
/// ([`device_is_inside_the_process_figure`]): the Apple GPU's `MTLDevice.currentAllocatedSize`, read beside the
/// footprint it comes off. `None` in a build without that backend: the caller then takes what the host tracks the
/// device as holding since its first reading.
pub(crate) fn device_allocated_now() -> Option<u64> {
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    {
        tenta_backend_apple_gpu::capability::device_allocated_bytes()
    }
    #[cfg(not(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")))]
    {
        None
    }
}

/// The physical footprint of this process as the Apple GPU backend reads it; `None` in a build without it.
fn apple_process_footprint() -> Option<u64> {
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    {
        tenta_backend_apple_gpu::capability::process_footprint_bytes()
    }
    #[cfg(not(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")))]
    {
        None
    }
}

/// **The process's own memory of a `/proc/<pid>/status` text**, in bytes: its `RssAnon` line plus its `VmSwap` line (a
/// text without `VmSwap` swaps nothing), `None` without a readable `RssAnon`, with an unreadable `VmSwap`, or past `u64`.
fn process_memory_of(status: &str) -> Option<u64> {
    let resident = status_bytes(status, "RssAnon:")??;
    let swapped = status_bytes(status, "VmSwap:")?.unwrap_or(0);
    resident.checked_add(swapped)
}

/// The line `key` of a `/proc/<pid>/status` text in bytes: `Some(None)` for a text without it, `None` where it cannot be read.
fn status_bytes(status: &str, key: &str) -> Option<Option<u64>> {
    match status.lines().find_map(|line| line.strip_prefix(key)) {
        None => Some(None),
        Some(line) => line
            .trim()
            .strip_suffix("kB")
            .and_then(|number| number.trim().parse::<u64>().ok())
            .and_then(|kib| kib.checked_mul(1024))
            .map(Some),
    }
}

/// **Whether `backend` runs a drafter beside a target whose weights stream from disk**, for a target of `shape`: the Apple
/// GPU on both its engines (the dense engine's DFlash drafter since 4b29927ba; the hybrid engine's DFlash drafter and MTP
/// head since d52495709, `qwen35_4b_drafters_beside_the_streamed_model_draft_as_beside_the_whole`, and its DSpine drafter,
/// `dspine_serve::qwen38_27b_dspine_beside_the_streamed_model_drafts_as_beside_the_whole`: the 27B with 6.7 GB streamed,
/// eight drafts and six rows equal to the whole model's); no other backend streams beside a drafter. Where it does, the
/// weights that may stream are not the drafter room's to keep on the device ([`crate::plugin_session::drafter_room`]'s
/// arena is then what must stay). The shape is the question's, read by no row today.
pub(crate) const fn drafts_beside_streamed_weights(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
) -> bool {
    let _ = shape;
    backend.is_apple_gpu()
}

/// **The weights a drafter room must leave on a device for a target of `arena` bytes** (the Mac's runs at 4b29927ba:
/// the host left the drafter out before the load at 3 GiB, 4,000 and 5,000 MiB, `the-target-fills-the-card`, while the
/// backend runs it beside the streamed dense engine): on a device with one memory whose backend states a streaming
/// `window` and runs a drafter beside a streamed target ([`drafts_beside_streamed_weights`]), only the streaming window and
/// the bytes that never stream must stay (`window_bytes + resident_bytes`, the least the weights hold there); every other
/// road the whole arena. The measure-and-choose then decides between the drafter beside streamed weights and every weight
/// on the device without it.
pub(crate) fn weights_a_drafter_room_keeps(
    (backend, shape): (Backend, &tenta_serving::plugin::ModelShapeRepr),
    one_memory: bool,
    window: Option<&tenta_serving::plugin::StreamingWindowRepr>,
    arena: u64,
) -> u64 {
    match window {
        Some(window) if one_memory && drafts_beside_streamed_weights(backend, shape) => {
            arena.min(window.window_bytes.saturating_add(window.resident_bytes))
        }
        _ => arena,
    }
}

/// **How `backend` lays a seat's state record out in its one byte budget**, so the host rounds it as the backend maps it
/// (the review of 00ff86663, its Medium: AMD's record was rounded per buffer to its 2 MiB granule, 96 buffers on the 27B,
/// 301,989,888 B where AMD maps 157,286,400 B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StateRecordLayout {
    /// Every buffer (each recurrent layer's state and window) its own allocation in whole granules: the Apple GPU's
    /// hybrid engine, and NVIDIA's and the CPU's at their pages.
    PerBuffer,
    /// One record over every recurrent layer's state, then every layer's window, then a tail of `tail` bytes, rounded
    /// once: AMD's (`kernels::schedule::record_layout::RecordLayout::new`, its `STATE_TAIL_BYTES` the chunked delta
    /// rule's second load in flight).
    OneRecord { tail: u64 },
}

/// **The state record layout of `backend`** ([`StateRecordLayout`]).
pub(crate) const fn state_record_layout(backend: Backend) -> StateRecordLayout {
    if matches!(backend, Backend::Amd) {
        StateRecordLayout::OneRecord { tail: 4_096 }
    } else {
        StateRecordLayout::PerBuffer
    }
}

/// **The rows a seat's verify pass carries at most, as the Apple GPU's hybrid engine prices its replay rows**
/// (`placement::VERIFY_MAX_ROWS`, ABI 20's `SPECULATIVE_VERIFY_MAX_TOKENS`).
pub(crate) const APPLE_VERIFY_MAX_ROWS: u64 = 32;

/// **The records one seat takes from the one byte budget `P` as `backend` states them**, in place of the host's estimate (the
/// coordinator's ruling of 2026-11-21: the host charges a backend's figures wherever it states them, as group 25's placement
/// and the working sets are): the seat's state record and, where the model `verifies`, its verify records, in whole
/// `granule`s as the backend maps them. A row a backend, each held by a test against the backend's own function:
/// - AMD: its state record and verify shadow through its pricing (`tenta_backend_amd::plugin::capability::AmdPricing`, the
///   step 7 trait's `seat_records`: the engine's `RecordLayout` at the card's granule; one card's whole heads, a tensor
///   group's rank holding less);
/// - the Apple GPU: the hybrid engine's state set, checkpoint and replay rows
///   (`tenta_backend_apple_gpu::capability::one_budget_seat_record_buffers`), each buffer in whole granules, a Stream
///   program's with its rings and n-gram history and its state at the width the plan asks (`f32` on the bf16 road,
///   [`crate::precision::planned_prompt_bf16`]);
/// - NVIDIA: its state page through its pricing (`tenta_backend_nvidia::plugin::seat_record_bytes`, the step 7 trait's
///   `seat_records`: every delta layer's window of all `taps` and its state at `f32`, the engine's own page; its verify
///   lane only once the lanes are records of `P`, `engine::VERIFY_LANES_ARE_RECORDS`). Against the estimate below it had
///   stood on it is one window tap more a delta layer (the estimate keeps `conv_kernel - 1`, the engine all `taps`):
///   +1,966,080 B on the 27B (158,859,264 against 156,893,184), +442,368 B on the 0.8B shape;
/// - the CPU states none: `None`, and the host's conservative estimate stands.
pub(crate) fn stated_seat_records(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    verifies: bool,
    granule: u64,
) -> Option<u64> {
    let _ = granule;
    match backend {
        Backend::Amd => {
            tenta_backend_amd::plugin::capability::AmdPricing.seat_record_bytes(shape, verifies)
        }
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        // a Stream program's state is `f32` where the plan asks its bf16 road (ADR-0050 amendment of 2026-12-13): a load
        // whose metadata declines the road keeps the half state, so this figure is then the larger, never the smaller
        Backend::AppleGpu => ApplePricing {
            page: granule,
            stream_state_f32: crate::precision::planned_prompt_bf16(),
        }
        .seat_record_bytes(shape, verifies),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => tenta_backend_nvidia::plugin::seat_record_bytes(shape, verifies),
        _ => None,
    }
}

/// **Whether a tensor group's ranks each take the byte budget of their own card** (ABI 94): a GDP model's on AMD, whose engine
/// keeps different parts of a block on its two cards. Every other engine cuts all ranks by the least.
pub(crate) fn a_rank_takes_its_own_pool(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
) -> bool {
    backend == Backend::Amd && shape.gdp != [0; 4]
}

/// **Whether a tensor group of `backend` runs under the one byte budget**: every backend's but NVIDIA's, and there NemoChonk
/// Nano's (`gdp`, a GDP model), whose cards each map the same blocks and the same slots of the recurrent states.
pub(crate) fn a_group_takes_one_budget(backend: Backend, gdp: bool) -> bool {
    !backend.is_nvidia() || gdp
}

/// **Whether `backend` takes a snapshot of a GDP model's seat** (NemoChonk Nano: groups 28 and 29 for it), so the host keeps
/// its prompts' prefixes and a store for the pages. A backend joins with the words that take one and give it back.
pub(crate) const fn gives_gdp_snapshots(backend: Backend) -> bool {
    backend.is_nvidia() || backend.is_apple_gpu() || matches!(backend, Backend::Amd)
}

/// **Whether `backend` moves a GDP model's cached prefixes to host memory and back** (groups 30 and 44 on their handles), so the
/// tiers below the prefix cache and their move pool are opened for it. A backend joins with the words that carry them: AMD
/// gives every card's part of the image to that card (`tenta_pool_runtime::transfer::ranks`), and NVIDIA's cards do where
/// they run the model `by_tensors`, each with its share of the positions and its heads' part of a record. A span by layers and a
/// card that shares the host's memory keep the prefixes where they are.
pub(crate) fn moves_gdp_prefixes(backend: Backend, by_tensors: bool) -> bool {
    match backend {
        Backend::Amd => true,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => by_tensors && !nvidia_unified(),
        _ => {
            let _ = by_tensors;
            false
        }
    }
}

/// **Whether `backend` parks a GDP model's seat whole in host memory** (group 16 on such a seat, ADR-0055), so the host has a
/// swap store for its requests and one that grows past the pool waits for blocks instead of ending. A backend joins with the
/// words that park a seat and bring it back. No backend gives an image of such a seat (group 43). A card that shares
/// the host's memory (a GB10) plans no such store: a seat there would leave one part of the budget for another of the same
/// memory. A written `--swap-ram` stands there too.
pub(crate) fn parks_gdp_seats(backend: Backend) -> bool {
    match backend {
        Backend::Amd => true,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => !nvidia_unified(),
        _ => false,
    }
}

/// **Whether `backend` draws a model's recurrent snapshot pages from the one byte budget `P`** (the coordinator's ruling of
/// 2026-11-22 on the page kept where weights stream on one memory): where it does, a kept page is a record of `P` and stands
/// in the pool's floor; where it does not, the page is held beside `P` and charged there.
/// - The Apple GPU's hybrid engine: its snapshot store's pages are records of `P` (`prefix_snapshots budget=.. page_bytes=..`).
/// - The CPU keeps host copies under the budget the host sets; NVIDIA's pages are its own kinds (the GB10's, the open
///   question 8 of its group 44 note); AMD's store is host memory: each beside `P`.
pub(crate) const fn snapshot_pages_in_p(backend: Backend) -> bool {
    backend.is_apple_gpu()
}

/// **The requests a CPU encoder runs at once under one byte budget**, each with its own cache in `P` (the CPU's
/// `capability::ENCODER_REQUESTS_AT_ONCE`, held to it by a test).
pub(crate) const CPU_ENCODER_REQUESTS_AT_ONCE: u64 = 2;

/// **The window a CPU encoder serves at most** (the CPU's `capability::ENCODER_WINDOW`, held to it by a test): a served
/// window past it is sized at it.
pub(crate) const CPU_ENCODER_WINDOW: usize = 8_192;

/// **What a seat's verify takes from the one byte budget `P` on `backend`, beside its state record** (the Mac's runs of
/// 2026-11-21: Qwen3.5 4B served streamed at 2 GiB with speculation on had every verify refused for its checkpoint, `a
/// record of 27525120 bytes does not fit the 16384 bytes the pool's budget has free`): `(checkpoint, replay rows)`.
/// - The Apple GPU's hybrid engine takes two records at a seat's first verify: its replay rows (per recurrent layer the
///   convolution input and the two gates, [`APPLE_VERIFY_MAX_ROWS`] rows each at most, each buffer in whole granules) and
///   its checkpoint, a copy of the seat's state record kept until its retire.
/// - AMD's verify shadow is a copy of the seat's state page, a record of `P` (`state_pool_for`), so a checkpoint and no
///   replay rows.
/// - NVIDIA's verify lanes are allocated at the seal beside the pool, not records of `P`, until its switch makes each a
///   record (`engine::VERIFY_LANES_ARE_RECORDS`, off): a lane then, a copy of the state, and no replay rows; the CPU
///   declares no verify.
pub(crate) const fn verify_records_of_the_budget(backend: Backend) -> (bool, bool) {
    if backend.is_apple_gpu() {
        return (true, true);
    }
    if matches!(backend, Backend::Amd) {
        return (true, false);
    }
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if matches!(backend, Backend::Nvidia) {
        return (
            tenta_backend_nvidia::engine::VERIFY_LANES_ARE_RECORDS,
            false,
        );
    }
    (false, false)
}

/// **What `backend`'s resident arena holds on the device beside the weights span the host splits** (the memory contract's
/// C6): the Apple GPU cuts one arena of the manifest's whole extent, its weights span and its constants span (the norms,
/// scales and metadata an engine reads at its cut), in whole `granule`s as Metal allocates it, so it holds
/// [`span_past_the_arena`] past the manifest's weight arena (10,825,728 B on the 27B Q4_K_M, 2,093,056 B on the 0.8B); zero
/// on every other backend, whose arena is the weights span.
///
/// The span is the model's arena's alone, so it takes the model and no figure a backend answers: the weights the split reads
/// (`weights_the_split_reads`) may hold more than the arena (the Apple GPU's `int8` plane copies under `--prompt-precision
/// w8a8`, about 35 GB on the 27B), and a span computed against them was zero (the review of 2722a5b91, its Medium).
pub(crate) fn arena_beside_the_weights(
    backend: Backend,
    artifact: &impl crate::plugin_session::PlanModel,
    granule: u64,
) -> u64 {
    let span = span_past_the_arena(
        artifact.resident_weight_bytes(),
        artifact.weight_arena_bytes(),
        granule,
    );
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if matches!(backend, Backend::AppleGpu) {
        return span;
    }
    let _ = (backend, span);
    0
}

/// **What an arena of `resident_bytes`, cut in whole `granule`s, holds past a weight arena of `weight_arena_bytes`**: the
/// constants span and the rounding ([`arena_beside_the_weights`]).
pub(crate) const fn span_past_the_arena(
    resident_bytes: u64,
    weight_arena_bytes: u64,
    granule: u64,
) -> u64 {
    let granule = if granule == 0 { 1 } else { granule };
    resident_bytes
        .div_ceil(granule)
        .saturating_mul(granule)
        .saturating_sub(weight_arena_bytes)
}

/// **The executor's buffers `backend` holds on its unified device**, its step payload of `payload_bytes` and its one answer
/// row of `output_bytes`, each in whole `granule`s (the memory contract's C1.4, argument buffers): the Apple GPU allocates
/// both as Metal buffers, so they are a part of its card's line and off its `P` (1,064,960 B for a 248,320-entry
/// vocabulary); `None` on every other backend, which keeps [`executor_output_on_card`]'s road.
pub(crate) const fn executor_buffers_on_card(
    backend: Backend,
    payload_bytes: u64,
    output_bytes: u64,
    granule: u64,
) -> Option<u64> {
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if matches!(backend, Backend::AppleGpu) {
        let granule = if granule == 0 { 1 } else { granule };
        return Some(
            payload_bytes
                .div_ceil(granule)
                .saturating_mul(granule)
                .saturating_add(output_bytes.div_ceil(granule).saturating_mul(granule)),
        );
    }
    let _ = (backend, payload_bytes, output_bytes, granule);
    None
}

/// **What `backend`'s working-set answer already prices of the runtime overhead its process holds on
/// a card outside every allocation** (the CUDA context, the loaded modules, the captured graphs): the
/// NVIDIA backend's per-architecture table (`runtime_overhead_bytes`, 1 GiB on sm_121a, 225 MiB on
/// sm_86 since 51789be3f, whose live Linux reading already leaves the context out, zero where not measured), zero on every
/// other backend. The first reading's device probe
/// charges only what it saw past this ([`crate::memory_ceiling::unpriced_overhead`]), so the
/// context is counted once.
pub(crate) fn priced_runtime_overhead(backend: Backend) -> u64 {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend.is_nvidia() {
        return tenta_backend_nvidia::plugin::runtime_overhead_bytes(nvidia_compute_capability());
    }
    let _ = backend;
    0
}

/// **[`MixedRoundsDeclaration`] of `backend` for a model whose seats rewind or not** (a dense
/// model's seats rewind; a hybrid one's recurrent state does not), `scope` holding what the
/// model is served on.
pub(crate) fn mixed_rounds_declared(
    backend: Backend,
    seats_rewind: bool,
    scope: MixedScope,
) -> MixedRoundsDeclaration {
    let _ = (seats_rewind, scope);
    match backend {
        Backend::Amd => MixedRoundsDeclaration::Refused(
            "a one-token chunk runs the prompt road's attention, recurrence and head, not the \
             step's, and prefill_packed refuses one-token chunks (ADR-0062)",
        ),
        // The CPU qwen35-hybrid packs a call's chunks into passes of 256 rows whose rows are each
        // seat's solo bits, a one-token deciding chunk the step's (TF-P02-104 slice 3,
        // `seats_stepped_side_by_side_answer_their_solo_bits`); no serving digest run has proven
        // the mixed round yet, so it stays off.
        Backend::Cpu => MixedRoundsDeclaration::Unproven {
            pending: "a serving run of the CPU qwen35-hybrid whose digests equal the separate words",
        },
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        // Gemma 4's dense program (`DenseEngine::step_prompts`): prompt chunks of several seats and the decode rows riding
        // them in one pass, each row its own pass's bits and an attached drafter fed run by run
        // (`gemma4_engine_tests::a_31b_packed_pass_answers_each_seats_own_rows`, `a_drafted_packed_pass_feeds_each_seats_drafter`)
        Backend::AppleGpu => match crate::precision::startup()
            .and_then(|startup| apple_mixed_piece(&startup.models))
        {
            Some(piece) if scope.cards == 1 => {
                MixedRoundsDeclaration::Declared(tenta_serving::concurrent::MixedRounds {
                    pass_rows: crate::precision::serving_pass(),
                    piece: Some(piece),
                })
            }
            _ => MixedRoundsDeclaration::Refused(APPLE_MIXES_ELSEWHERE_NOT),
        },
        // The dense engine's mixed pass (`DenseEngine::step_runs`): Gemma 4 with no per-layer inputs on one card, each run
        // the bits of its own pass alone (a decode row its lone step's, a chunk its plain pass's), its drafter fed by the
        // pass's rows; proven per entry of `NVIDIA_DENSE_MIXED_PROVEN`.
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia if seats_rewind && scope.dense_mixes && scope.cards == 1 => {
            match nvidia_dense_mixed_proven(scope) {
                Ok(piece) => {
                    MixedRoundsDeclaration::Declared(tenta_serving::concurrent::MixedRounds {
                        pass_rows: scope.pass_rows,
                        piece,
                    })
                }
                Err(pending) => MixedRoundsDeclaration::Unproven { pending },
            }
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia if seats_rewind => MixedRoundsDeclaration::Refused(
            "the dense engine runs a mixed pass for Gemma 4 without per-layer inputs on one card only: \
             a tensor group, E2B and E4B, and every other dense program refuse it (ADR-0062 S4)",
        ),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        // Proven bit for bit against the solo answers once the attention order is one (TF-P02-104,
        // evidence/TF-P02-104/hybrid-decode-sm86-20261103.md): Qwen3.5 0.8B and 4B, Qwen3.8 27B Q4_K_M and MXFP4, 32 staggered
        // clients, speculation off and default, three bursts each, with 512-row passes (a decode row that rides a
        // `prefill_rows` pass takes the decode attention order). Earlier TF-P02-126 proof on the GB10: Qwen3.8 MXFP4.
        // Where the pass holds 256 rows a chunk plus its riders does not fit and the round runs as before.
        Backend::Nvidia => match nvidia_mixed_proven(scope) {
            Ok(piece) => MixedRoundsDeclaration::Declared(tenta_serving::concurrent::MixedRounds {
                pass_rows: scope.pass_rows,
                piece,
            }),
            Err(pending) => MixedRoundsDeclaration::Unproven { pending },
        },
    }
}

/// Whether `backend`'s tensor group runs the mixed pass on every rank, its decode rows beside a prompt chunk in one
/// pass (the NVIDIA group).
pub(crate) fn mixed_pass_spans_cards(backend: Backend) -> bool {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    {
        backend.is_nvidia()
    }
    #[cfg(not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))))]
    {
        let _ = backend;
        false
    }
}

/// **Whether `backend`'s prompt chunk run feeds an attached drafter as its words would** (ABI 72, group 48): AMD's run
/// is its chunks' own `prefill_rows` calls, a joined pair one wave, and its drafter captures and appends every wave on
/// the card, so a run leaves the drafter's context as the words would (2026-12-08,
/// `evidence/TF-P02-104/gemma4-31b-amd-drafter-cells-20261208.md`). NVIDIA's `Stream` engine, which serves every routed
/// stream shape there, captures its drafter's taps inside the pass, its 2,048-row wide passes whole, so a draft after a
/// run is the draft after the words, bit for bit (`stream_dflash_card_tests`, TF-P02-140; a drafted Qwen4 prompt off the
/// run fell from 2,578 to 1,354 t/s at 2K, `evidence/TF-P02-140/gb10-tenta-qwen4-dflash2-cells-20261210.md`). Elsewhere a
/// drafter keeps a lone prompt off the run (NVIDIA's dense engine among them). The Apple GPU's Metal Stream program feeds
/// it too (TF-P02-140): its taps are captured inside each pass of the run, a wide pass's followed in windows of the
/// prompt pass; and so does its dense engine, a shape with no recurrence (2026-12-17): a joined run's passes are its
/// words' passes, each followed from its own capture, Gemma 4's behind its pipelined passes
/// (`a_drafted_gemma4_prompt_on_the_pipelined_road_follows_as_pass_by_pass`; off the run a drafted 10K prompt of Gemma 4
/// 12B was 2 % slower than one with no drafter, every chunk its own word).
pub(crate) const fn chunk_run_feeds_drafter(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
) -> bool {
    match backend {
        Backend::Amd => true,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => shape.stream.stream_present == 1 || shape.gdp[0] != 0,
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => {
            shape.stream.stream_present == 1 || shape.recurrence_present == 0 || shape.gdp[0] != 0
        }
        _ => {
            let _ = shape;
            false
        }
    }
}

/// Whether `backend`'s mixed pass extends an attached drafter's context: the NVIDIA hybrid engine's does, and the Apple
/// GPU's dense engine follows each run of a pass from its own rows (`a_drafted_packed_pass_feeds_each_seats_drafter`).
pub(crate) const fn mixed_pass_feeds_drafter(backend: Backend) -> bool {
    match backend {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => true,
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => true,
        _ => false,
    }
}

/// Whether the NVIDIA dense engine runs a mixed pass for the model of `shape` (`plugin::dense_mixed_pass`).
fn dense_mixes(shape: &tenta_serving::plugin::ModelShapeRepr) -> bool {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    {
        tenta_backend_nvidia::plugin::dense_mixed_pass(shape)
    }
    #[cfg(not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))))]
    {
        let _ = shape;
        false
    }
}

/// **Whether this server's rounds mix, and the start-up line's words for why** (TF-P02-128).
///
/// The backend's declaration ([`mixed_rounds_declared`]), held to the model's effective plan: a
/// plan that is not exact in every part (an FP8 or W4A8 prompt pass, a lossy decode head, a
/// compressed exchange, an FP8 cache) never mixes, because a backend's proof holds for the exact
/// plan and a prompt chunk's row reads the exact head (ADR-0058 §2); an engine whose mixed pass is
/// not proven bit for bit never mixes either. A model that spans cards mixes only where its group
/// runs the mixed pass on every rank.
fn mixed_rounds(
    backend: Backend,
    facts: &PassFacts<'_>,
    engine_pass_rows: usize,
    compute_capability: Option<(u32, u32)>,
) -> (Option<tenta_serving::concurrent::MixedRounds>, String) {
    let PassFacts {
        seats_rewind,
        plan,
        drafter_attached,
        cards,
        tower,
        ..
    } = *facts;
    // **One card**: the proofs are one card's, except where a tensor group's engine runs the mixed pass on every
    // rank (the NVIDIA group); any other group's engine has no mixed pass and the backend would split the call
    // (TF-P02-128b review).
    if cards != 1 && !mixed_pass_spans_cards(backend) {
        return (
            None,
            "mixed_rounds=off reason=\"the model spans cards; a group's engine runs no mixed pass \
             and the backend would split the call (ADR-0062 S2)\""
                .to_owned(),
        );
    }
    // **No drafter attached unless the engine's mixed pass feeds it** (the NVIDIA engine's `step_runs` follows its
    // runs into the drafter's context; others refuse), and no verify run rides in this slice.
    if drafter_attached && !mixed_pass_feeds_drafter(backend) {
        return (
            None,
            "mixed_rounds=off reason=\"a drafter is attached; a mixed pass captures no drafter \
             context and no verify run rides (ADR-0062 S2)\""
                .to_owned(),
        );
    }
    // the compute parts are exact — or NVIDIA's one-card dense Gemma 4 BF16 intermediate activation road (ADR-0050
    // amendment of 2026-12-13, proven bit-invariant for mixed riders in `gemma4_step::the_bf16_activations_road_is_bit_invariant`)
    // — and the cache is f16 unless the backend's proof names cache encodings itself
    let dense = dense_mixes(facts.shape);
    let dense_bf16_proven =
        backend.is_nvidia() && seats_rewind && dense && cards == 1 && plan.prompt_bf16;
    let exact_plan = (plan.exact_compute || dense_bf16_proven)
        && (backend_names_cache_encodings(backend) || plan.kv_cache == "f16");
    let (mixed, line) = decide_mixed_rounds(
        mixed_rounds_declared(
            backend,
            seats_rewind,
            MixedScope {
                compute_capability,
                kv_cache: plan.kv_cache,
                cards,
                drafter: drafter_attached,
                tower,
                pass_rows: engine_pass_rows,
                dense_mixes: dense,
            },
        ),
        exact_plan,
    );
    // **A pass that cannot hold a whole chunk beside decode rows never rides** (4090, 27B, 32
    // clients: pass_rows 256 = the 256-row chunk, every one of 23 rounds declined as narrow):
    // the start-up line says so instead of `on`.
    let chunk = crate::precision::serving_pass();
    match mixed {
        Some(mixed)
            if mixed.piece.is_none()
                && let Some(line) = pass_under_chunk(mixed.pass_rows, chunk) =>
        {
            (None, line)
        }
        other => (other, line),
    }
}

/// The start-up line that turns mixed rounds off where the declared pass `pass_rows` cannot hold a
/// whole prompt `chunk` beside [`MIXED_RIDERS_MIN`] decode rows, else `None`.
fn pass_under_chunk(pass_rows: usize, chunk: usize) -> Option<String> {
    (pass_rows < chunk.saturating_add(MIXED_RIDERS_MIN)).then(|| {
        format!(
            "mixed_rounds=off reason=\"pass_rows {pass_rows} is under the prompt chunk {chunk} \
             plus {MIXED_RIDERS_MIN} decode rows; a chunk never fits beside the riders\""
        )
    })
}

/// The decode rows a mixed pass must hold beside a whole prompt chunk to be of any use.
const MIXED_RIDERS_MIN: usize = 32;

/// [`mixed_rounds`]'s rule over its inputs, for the tests.
pub(crate) fn decide_mixed_rounds(
    declared: MixedRoundsDeclaration,
    exact_plan: bool,
) -> (Option<tenta_serving::concurrent::MixedRounds>, String) {
    let off = |reason: &str| (None, format!("mixed_rounds=off reason=\"{reason}\""));
    match declared {
        MixedRoundsDeclaration::Refused(reason) => off(reason),
        _ if !exact_plan => off(
            "the effective plan is not exact in every part (prompt pass, decode head, exchange, \
             cache); the mixed-round proof holds for the exact plan (ADR-0058 section 2)",
        ),
        MixedRoundsDeclaration::Declared(mixed) => (
            Some(mixed),
            format!(
                "mixed_rounds=on pass_rows={} piece={} source=\"declared\"",
                mixed.pass_rows,
                mixed.piece.map_or_else(
                    || "none".to_owned(),
                    |piece| {
                        let short = if piece.floor { "" } else { "-or-cut" };
                        format!("{}/{}{short}", piece.least, piece.tile)
                    }
                )
            ),
        ),
        MixedRoundsDeclaration::Unproven { pending, .. } => {
            off(&format!("not proven bit for bit yet: {pending}"))
        }
    }
}

// the seat records' buffers are read by the test that holds the pricing to them
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
#[cfg_attr(not(test), allow(unused_imports))]
use tenta_backend_apple_gpu::capability::{
    ApplePricing, one_budget_seat_record_buffers as apple_seat_record_buffers,
};
/// **The Apple GPU's DSpine drafter sizing** (TF-P02-104 Apple port): its device charge, its ring pool and its
/// verify widths, named through this one import.
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
use tenta_backend_apple_gpu::dspine as apple_dspine;

// The arena and workspace charges for both Nano sources share the same device contract.
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
use tenta_backend_apple_gpu::capability::{
    NANO_EMBEDDED_HEAD_BESIDE_BYTES, NANO_HEAD_BESIDE_BYTES, NANO_MIXER_AFFINE_BYTES,
    NANO_MIXER_FIXED_BYTES, NANO_MIXER_SEAT_BYTES, nano_embedded_head_arena_bytes,
    nano_mixer_budget,
};

/// **The verify rows a DSpine drafter's run carries, by live requests, on `backend`'s card** over a
/// group of `ranks` cards (TF-P02-104 S4: the backend's measured table,
/// `tenta_backend_amd::kernels::dspine::dspine_verify_rows`; on the Apple GPU its table from
/// its own sweep, `apple_dspine::dspine_verify_rows`); `None` where no backend has one.
pub(crate) fn dspine_verify_rows(
    backend: Backend,
    ranks: usize,
) -> Option<[usize; tenta_serving::concurrent::DRAFTER_VERIFY_TABLE]> {
    match backend {
        Backend::Amd => Some(tenta_backend_amd::kernels::dspine::dspine_verify_rows(
            ranks,
        )),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => Some(apple_dspine::dspine_verify_rows()),
        _ => None,
    }
}

/// **What each kind of pass costs on `backend`'s card over a tensor group of `ranks` cards** (ADR-0069 step 6, slice
/// S6-1d, the design note's D2; [`tenta_serving::execute::PassCostRow`]), read by the planner's hold
/// ([`tenta_serving::concurrent::BackendRules::pass_cost`]), each part stated where the backend fitted it and absent
/// otherwise: AMD's `tenta_backend_amd::kernels::dspine::pass_cost` (the gfx1201 pair's DSpine verify part; AMD's agent
/// fits the prompt and step parts), the Apple GPU's `apple_dspine::pass_cost` (its DSpine verify part), NVIDIA's
/// `tenta_backend_nvidia::plugin::pass_cost_of` by the card's architecture (the GB10's sm_121a in the end-run window,
/// sm_86 and sm_89 by the 3090 and 4090). **No backend states a prompt part today**, so the hold prices by what ran,
/// exactly as before; the CPU states no row.
pub(crate) fn pass_cost(
    backend: Backend,
    ranks: usize,
    compute_capability: Option<(u32, u32)>,
) -> Option<tenta_serving::execute::PassCostRow> {
    let _ = compute_capability;
    match backend {
        Backend::Amd => tenta_backend_amd::kernels::dspine::pass_cost(ranks),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => apple_dspine::pass_cost(),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => compute_capability
            .and_then(tenta_backend_nvidia::kernel::Target::of_capability)
            .and_then(|target| tenta_backend_nvidia::plugin::pass_cost_of(target, ranks)),
        _ => None,
    }
}

/// **The verify rows a DFlash 2 drafter's run carries, by live requests, on `backend`'s card** over a
/// group of `ranks` cards (`tenta_backend_amd::kernels::dflash::dflash_verify_rows`); `None` where no
/// backend has a table (the serving policy shapes the run there). AMD's table was measured on the hybrid Qwen 3.8 27B
/// (the 2026-11-11 depth sweep); a routed-stream target (Qwen4-35B-A3B) has none, so its round gate prices every round
/// (8 clients drafted 410 t/s against 435 off under the hybrid's forced row). NVIDIA's is Muse Glimmer's on one card of
/// a measured target (`tenta_backend_nvidia::plugin::MUSE_GLIMMER_DFLASH_VERIFY`, the GB10's of 2026-12-19), beside its
/// round cost ([`dflash_verify_cost`]). The Apple GPU's is Muse Glimmer's lone request alone
/// (`tenta_backend_apple_gpu::dspine::muse_glimmer_dflash_verify_rows`).
pub(crate) fn dflash_verify_rows(
    backend: Backend,
    ranks: usize,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    compute_capability: Option<(u32, u32)>,
) -> Option<[usize; tenta_serving::concurrent::DRAFTER_VERIFY_TABLE]> {
    let _ = compute_capability;
    match backend {
        Backend::Amd if shape.stream.stream_present == 0 => Some(
            tenta_backend_amd::kernels::dflash::muse_glimmer_dflash_verify(shape, ranks)
                .unwrap_or_else(|| tenta_backend_amd::kernels::dflash::dflash_verify_rows(ranks)),
        ),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => {
            nvidia_dflash_verify(shape, compute_capability, ranks).map(|(rows, _)| rows)
        }
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => apple_dspine::muse_glimmer_dflash_verify_rows(shape),
        _ => None,
    }
}

/// **The verify round's cost of a DFlash 2 drafter on `backend`'s card** over a group of `ranks` cards (the
/// coordinator's ruling of 2026-12-19: a kind of its own, never the DSpine slot of [`pass_cost`]): a [`PassCost`] in
/// units of the round's own fixed part, which a drafting request's adaptive width reads under the table's entry
/// ([`dflash_verify_rows`]). NVIDIA states Muse Glimmer's on one GB10 card. AMD states none: a lone seat's cost it fitted
/// for Muse Glimmer lost eight clients on the pair and moved nothing on one card
/// (`tenta_backend_amd::kernels::dflash::MUSE_GLIMMER_DFLASH_VERIFY`, 2026-12-20); the Apple GPU states none yet (a row
/// it can add, `evidence/PERF-EXCHANGE/README.md`), and their tables' widths stand at every length, as before.
///
/// [`PassCost`]: tenta_serving::execute::PassCost
pub(crate) fn dflash_verify_cost(
    backend: Backend,
    ranks: usize,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    compute_capability: Option<(u32, u32)>,
) -> Option<tenta_serving::execute::PassCost> {
    let _ = (ranks, shape, compute_capability);
    match backend {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => {
            nvidia_dflash_verify(shape, compute_capability, ranks).map(|(_, cost)| cost)
        }
        _ => None,
    }
}

/// NVIDIA's DFlash 2 row for `shape` on the card of `compute_capability` over `ranks` cards
/// (`tenta_backend_nvidia::plugin::muse_glimmer_dflash_verify`).
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
fn nvidia_dflash_verify(
    shape: &tenta_serving::plugin::ModelShapeRepr,
    compute_capability: Option<(u32, u32)>,
    ranks: usize,
) -> Option<(
    [usize; tenta_serving::concurrent::DRAFTER_VERIFY_TABLE],
    tenta_serving::execute::PassCost,
)> {
    compute_capability
        .and_then(tenta_backend_nvidia::kernel::Target::of_capability)
        .and_then(|target| {
            tenta_backend_nvidia::plugin::muse_glimmer_dflash_verify(shape, target, ranks)
        })
}

/// **Whether `backend` is NVIDIA and the model is whole on one card or a tensor group of them** (`hosted`): NVIDIA's dense
/// engine hosts Gemma 4's DFlash drafter (ADR-0016 amendment of 2026-12-07) on one card and, split over the ranks as
/// vLLM shards a drafter, on a tensor group (`evidence/TF-P02-104/nvidia-gemma4-pair-drafter-split-sm86-20261210.md`); a
/// span by layers or a member attaches none, so such a composition is offered none and plans no room for it. The `Stream` engine hosts
/// Qwen4 35B-A3B's DFlash 2 drafter (TF-P02-140, ADR-0016 amendment of 2026-12-09); a Stream model is whole on one card.
/// **Whether `backend`'s DFlash drafter head masks the words its shape names as never proposed** (ADR-0016 amendment of
/// 2026-12-16; drafter profile version 4): NVIDIA's Gemma 4 drafter writes them out of every head window before its
/// pick, the Apple GPU's drafter head out of its rows' logits before any pick (`dflash_mask_words_f32`, the same
/// negative infinity), and AMD's out of every whole-vocabulary row of its draft pass (`F32MaskWords`) before the row's
/// pick. The host names the words only where this answers yes.
pub(crate) const fn drafter_masks_never_proposed(backend: Backend) -> bool {
    match backend {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => true,
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => true,
        #[cfg(all(feature = "amd", target_os = "linux"))]
        Backend::Amd => true,
        _ => false,
    }
}

const fn nvidia_hosts_gemma4_drafter(backend: Backend, hosted: bool) -> bool {
    match backend {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => hosted,
        _ => {
            let _ = hosted;
            false
        }
    }
}

/// **The verify rows a plain DFlash drafter's request carries beside `n` live requests** (entry `n - 1`), where the
/// backend measured a table for the target's shape: the Apple GPU's for a target of layer kinds (Gemma 4 31B,
/// `tenta_backend_apple_gpu::dspine::dflash_block_verify_rows`), so the table road's price gate
/// (ADR-0006 amendment of 2026-12-07) holds a seat whose drafts do not pay; `None` elsewhere, where the adaptive length
/// and the round gate decide as before.
pub(crate) fn dflash_block_verify_rows(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    compute_capability: Option<(u32, u32)>,
) -> Option<[usize; tenta_serving::concurrent::DRAFTER_VERIFY_TABLE]> {
    let _ = compute_capability;
    match backend {
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu if shape.kv_layout != tenta_serving::plugin::KvLayoutRepr::NONE => {
            Some(apple_dspine::dflash_block_verify_rows())
        }
        Backend::Amd if shape.kv_layout != tenta_serving::plugin::KvLayoutRepr::NONE => Some(
            tenta_serving::dflash::gemma4_dflash_block_verify_rows(Some("rdna4")),
        ),
        // the card's own row by its target (the GB10's `sm121a`), else AMD's measured row
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia if shape.kv_layout != tenta_serving::plugin::KvLayoutRepr::NONE => {
            Some(tenta_serving::dflash::gemma4_dflash_block_verify_rows(
                compute_capability
                    .and_then(tenta_backend_nvidia::kernel::Target::of_capability)
                    .map(tenta_backend_nvidia::kernel::Target::key),
            ))
        }
        _ => {
            let _ = shape;
            None
        }
    }
}

/// **Which verify width table an attached drafter reads** ([`pass_rules`]), over the `devices` of its session (the
/// loading card and its peers): a DSpine drafter's, which drafts its block whole (TF-P02-104 S4), a DFlash 2 drafter's
/// (its candidate selector, the 2026-11-11 depth sweep), or none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrafterTable {
    None,
    DSpine {
        devices: usize,
    },
    DFlash {
        devices: usize,
    },
    /// A plain DFlash drafter (no candidate selector): a table only where the backend measured one
    /// ([`dflash_block_verify_rows`]).
    DFlashBlock,
    /// A prediction head: no table, its rounds priced as they are measured, each token of a draft a pass of the head
    /// ([`tenta_serving::dflash::DrafterKind::pays_a_pass_a_token`]).
    PassAToken,
}

/// **What [`pass_rules`] reads of one served model**: what it is composed as and what is attached to it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PassFacts<'a> {
    /// The model's seats rewind (a dense model; a hybrid one's recurrent state does not).
    pub(crate) seats_rewind: bool,
    pub(crate) shape: &'a tenta_serving::plugin::ModelShapeRepr,
    /// The cards of the model's tensor group (1 for one card), `0` where the composition cannot be read.
    pub(crate) cards: u32,
    /// The stages of the model's span by layers (group 23), 1 for one card and for a tensor group.
    pub(crate) stages: usize,
    /// What the sealed model's effective plan says for the mixed declaration.
    pub(crate) plan: crate::precision::ServedMixedPlan,
    /// The executor drafts (a drafter is attached).
    pub(crate) drafter_attached: bool,
    /// Which verify width table the attached drafter reads.
    pub(crate) drafter_table: DrafterTable,
    /// A vision tower is attached (`--mmproj`).
    pub(crate) tower: bool,
    /// The plugin declares ABI 72's group 48 `PromptChunkRun` for this model's executor.
    pub(crate) chunk_run: bool,
}

/// **`backend`'s pass rules for one served model, and the start-up line's words for its mixed rounds** (ADR-0069
/// step 6, slice S6-1a: the one place the row is built, behaviour-neutral). The row
/// ([`tenta_serving::concurrent::BackendRules`]) carries:
/// - the engine's prompt pass rows ([`engine_pass_rows`]);
/// - the rows one batched prefill call may carry ([`packed_prefill_rows`]);
/// - the mixed rounds this backend declares for this model and plan ([`mixed_rounds`], whose reasons and line stay
///   here, with the packed-call rule's `pass_rule=` words appended where the backend has one, [`packed_prefill_rule`]);
/// - whether the backend's mixed pass feeds an attached drafter ([`mixed_pass_feeds_drafter`]);
/// - the attached drafter's verify width table ([`dspine_verify_rows`], [`dflash_verify_rows`]);
/// - what each kind of pass costs on the card, where the backend states a part ([`pass_cost`], S6-1d): its prompt and
///   step parts and its call over the model's tensor group, and its verify part (the DSpine round's cost) over the
///   attached DSpine drafter's devices and only beside one ([`card_pass_cost`]).
pub(crate) fn pass_rules(
    backend: Backend,
    facts: PassFacts<'_>,
) -> (tenta_serving::concurrent::BackendRules, String) {
    let PassFacts {
        seats_rewind,
        shape,
        cards,
        ..
    } = facts;
    compose_pass_rules(
        backend,
        facts,
        DeviceFigures {
            pass_rows: engine_pass_rows(backend, shape, cards),
            // the Apple GPU packs prompt chunks up to the word it took ([`apple_wide_pass_word`]); NVIDIA's ring words ride
            // the same parameter (ABI 77) and pack nothing (the review of the packing series, its High)
            prefill_call_rows: match (backend, facts.plan.offered_word) {
                #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
                (Backend::AppleGpu, word) if word > 0 => word,
                _ => packed_prefill_rows(backend, seats_rewind, shape, cards),
            },
            pass_rule: packed_prefill_rule(backend, seats_rewind, shape, cards),
            compute_capability: nvidia_compute_capability(),
        },
    )
}

/// **What [`pass_rules`] reads off the device for one model** (the NVIDIA plugin's rules over the card's memory and
/// architecture; fixed figures everywhere else), apart from the row it composes, so a host test composes the row of
/// any backend without asking a driver.
#[derive(Clone, Debug)]
pub(crate) struct DeviceFigures {
    /// [`engine_pass_rows`].
    pub(crate) pass_rows: usize,
    /// [`packed_prefill_rows`].
    pub(crate) prefill_call_rows: usize,
    /// [`packed_prefill_rule`]'s start-line words, empty for none.
    pub(crate) pass_rule: String,
    /// The compute capability of the card the NVIDIA backend serves on, `None` where it cannot be read.
    pub(crate) compute_capability: Option<(u32, u32)>,
}

/// [`pass_rules`] over the figures it read.
pub(crate) fn compose_pass_rules(
    backend: Backend,
    facts: PassFacts<'_>,
    figures: DeviceFigures,
) -> (tenta_serving::concurrent::BackendRules, String) {
    let DeviceFigures {
        pass_rows,
        prefill_call_rows,
        pass_rule,
        compute_capability,
    } = figures;
    let (mixed, mut line) = mixed_rounds(backend, &facts, pass_rows, compute_capability);
    if !pass_rule.is_empty() {
        line = format!("{line} {pass_rule}");
    }
    let drafter_verify_rows = match facts.drafter_table {
        DrafterTable::DSpine { devices } => dspine_verify_rows(backend, devices),
        DrafterTable::DFlash { devices } => {
            dflash_verify_rows(backend, devices, facts.shape, compute_capability)
        }
        DrafterTable::DFlashBlock => {
            dflash_block_verify_rows(backend, facts.shape, compute_capability)
        }
        DrafterTable::PassAToken | DrafterTable::None => None,
    };
    // (a call of several chunks only where calls pack; on AMD a drafter attached is fed too: the shared DFlash 2 drafter
    // captures a cut pass's taps on its own lane and appends them at the last segment, `schedule::shared_drafter`)
    let packed_cut = packed_cut(
        backend,
        facts.shape,
        (prefill_chunk_tokens(), facts.plan.offered_word),
        facts.cards,
    )
    .filter(|cut| cut.runs == 1 || prefill_call_rows > 0);
    // (a run stands between segments only where the start had room to offer it a word)
    let run_segment = run_segment(backend, facts.shape, facts.cards, compute_capability)
        .filter(|(words, _)| words.contains(&facts.plan.offered_word));
    let rules = tenta_serving::concurrent::BackendRules {
        pass_rows,
        prefill_call_rows,
        mixed,
        mixed_feeds_drafter: mixed_pass_feeds_drafter(backend),
        drafter_verify_rows,
        pass_cost: card_pass_cost(backend, &facts, compute_capability),
        // one seat's chunks in one word (ABI 72): where the plugin declares it, with no drafter attached unless the
        // backend's run feeds it as the words would (`chunk_run_feeds_drafter`); a handle at its own end (a ring's,
        // ABI 73, or a recurrent seat's snapshot) ends the run whose last chunk lands there (`FlowBackend::publishes_at`,
        // ADR-0013 amendments of 2026-12-08 and 2026-12-09: a recurrent seat runs too)
        chunk_run: facts.chunk_run
            && (!facts.drafter_attached || chunk_run_feeds_drafter(backend, facts.shape)),
        run_word: run_word(backend, facts.plan.offered_word, facts.shape)
            .max(run_segment.map_or(0, |_| facts.plan.offered_word)),
        run_segment: run_segment.map(|(_, segment)| segment),
        decode_gap: served_gap(backend, facts.shape),
        // (a call is offered the gap only where calls pack)
        prompt_cut: prompt_cut(backend).filter(|_| {
            !packed_cut.is_some_and(|cut| a_long_prompt_takes_the_gap(backend, facts.shape, &cut))
        }),
        packed_cut,
        packed_runs: packed_runs(backend, facts.shape, facts.cards),
        cut_share_percent: cut_share_percent(backend, facts.shape, facts.cards, compute_capability),
        share_outlasts_hold: share_outlasts_hold(backend),
        leaves_room_for_rows: leaves_room_for_rows(
            backend,
            facts.shape,
            facts.cards,
            compute_capability,
        ),
        draft_break_even: draft_break_even(backend, &facts, compute_capability),
        first_probe_after: first_probe_after(backend, &facts, compute_capability),
        verify_run_rows: verify_run_rows(backend, facts.shape, compute_capability),
        verify_pass_rows: verify_pass_rows(backend, facts.shape, compute_capability),
        drafts_end_at_gap: drafts_end_at_gap(backend, &facts, compute_capability),
        first_texts_lead: first_texts_lead(backend, &facts),
        late_rounds_keep_price: late_rounds_keep_price(backend, &facts, compute_capability),
        drafts_give_room: drafts_give_room(backend),
        draft_pass_a_token: facts.drafter_table == DrafterTable::PassAToken,
        drafter_ends_drafts: drafter_ends_drafts(backend, &facts, compute_capability),
        draft_verify_share: draft_verify_share(backend, &facts),
        draft_rounds: draft_rounds(backend, &facts, compute_capability),
        late_probes: late_probes(backend, facts.shape),
        drafts_by_lookup: drafts_by_lookup(backend, facts.shape.gdp[0] != 0),
        draws_drafts: draws_drafts(backend, facts.shape),
        tail_balance: tail_balance(backend, &facts, compute_capability),
    };
    (rules, line)
}

/// **Up to how many requests of NemoChonk Nano's a check ends its drafts at the decode gap**
/// ([`tenta_serving::concurrent::BackendRules::drafts_end_at_gap`]), by backend, compute capability and cards: every round of two
/// R9700s, up to eight requests on one GB10 (`evidence/TF-P02-142/drafts-end-at-the-gap-20261227.md`). Elsewhere not measured.
#[allow(clippy::type_complexity)]
const NANO_DRAFTS_END_AT_GAP: &[(&str, Option<(u32, u32)>, u32, usize)] = &[
    ("amd", None, 2, usize::MAX),
    ("nvidia", Some((12, 1)), 1, 8),
];

fn drafts_end_at_gap(
    backend: Backend,
    facts: &PassFacts<'_>,
    compute_capability: Option<(u32, u32)>,
) -> usize {
    let mut rows = NANO_DRAFTS_END_AT_GAP.iter();
    rows.find(|row| {
        facts.shape.gdp != [0; 4]
            && (row.0, row.2) == (backend.as_str(), facts.cards)
            && row.1.is_none_or(|own| Some(own) == compute_capability)
    })
    .map_or(0, |row| row.3)
}

/// **Where NemoChonk Nano's rounds behind a prompt are led by its first texts**
/// ([`tenta_serving::concurrent::BackendRules::first_texts_lead`]), by backend and cards. Elsewhere not measured
/// (`evidence/TF-P02-142/the-rounds-behind-a-prompt-20261227.md`).
const NANO_FIRST_TEXTS_LEAD: &[(&str, u32)] = &[("amd", 2)];

fn first_texts_lead(backend: Backend, facts: &PassFacts<'_>) -> bool {
    facts.shape.gdp != [0; 4] && NANO_FIRST_TEXTS_LEAD.contains(&(backend.as_str(), facts.cards))
}

/// The decode rounds beside which a call of NemoChonk Nano that carries a prompt longer than a whole call may stand on several
/// NVIDIA cards; a call of shorter prompts is full, as a limit on every call cost 32 prompts of 5K 15 to 19 % of the rate on
/// four RTX 3090s. Calculated for four RTX 3090s with
/// prompts of 1K beside one of 200K: a full call of the long one holds a newcomer 1.1 s in the median, one of four rounds 0.45 s
/// and one chunk a prompt 0.48 s; the long prompt has its first text after 35, 36 and 43 s
/// (`evidence/TF-P02-142/order-in-a-packed-call-20261228.md`).
const NVIDIA_NANO_CALL_ROUNDS: u32 = 4;

/// **Where a packed call of NemoChonk Nano carries whole prompts, one behind the other**
/// ([`tenta_serving::concurrent::BackendRules::packed_runs`]): on a tensor group of `cards` NVIDIA cards, whose call holds
/// several of the prompts' chunks and runs an entry as one pass. Cards joined by layers overlap their passes and are not
/// measured with whole prompts. One GB10 and AMD fill a call with one chunk. The Apple GPU's passes end at multiples of
/// 2,048 positions; its row serves the later turns of a chat, whose chunks are of 256
/// (`evidence/TF-P02-142/order-in-a-packed-call-20261228.md`).
fn packed_runs(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    cards: u32,
) -> Option<tenta_serving::concurrent::PackedRuns> {
    let runs = tenta_serving::concurrent::PackedRuns {
        entry: tenta_serving::execute::PREFILL_ENTRY_MOST_TOKENS,
        pass_ends: 0,
        rounds: NVIDIA_NANO_CALL_ROUNDS,
    };
    if shape.gdp == [0; 4] {
        return None;
    }
    match backend.as_str() {
        "nvidia" if cards >= 2 => Some(runs),
        "apple-gpu" => Some(tenta_serving::concurrent::PackedRuns {
            pass_ends: 2_048,
            rounds: 0,
            ..runs
        }),
        _ => None,
    }
}

/// **Which backend gives a live seat's verify records to a request that waits for room**
/// ([`tenta_serving::concurrent::BackendRules::drafts_give_room`], ABI 92): NVIDIA. AMD, the Apple GPU and the CPU answer zero
/// for every seat, and were asked for each of them at every retry of a refused request.
fn drafts_give_room(backend: Backend) -> bool {
    backend.as_str() == "nvidia"
}

/// **Where rounds of NemoChonk Nano the driver came late to keep their price**
/// ([`tenta_serving::concurrent::BackendRules::late_rounds_keep_price`]): the RTX 3090s (sm_86), whose rounds are queued ahead
/// while the driver seats prompts. Elsewhere not measured (the same note).
fn late_rounds_keep_price(
    backend: Backend,
    facts: &PassFacts<'_>,
    compute_capability: Option<(u32, u32)>,
) -> bool {
    facts.shape.gdp != [0; 4] && backend.as_str() == "nvidia" && compute_capability == Some((8, 6))
}

/// **The rows one pass of a verify holds** ([`tenta_serving::concurrent::BackendRules::verify_pass_rows`]): one GB10 (sm_121a) checks
/// NemoChonk Nano's rows in as many passes as its decode groups.
fn verify_pass_rows(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    compute_capability: Option<(u32, u32)>,
) -> usize {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend == Backend::Nvidia && shape.gdp[0] != 0 && compute_capability == Some((12, 1)) {
        return tenta_backend_nvidia::nano_arena::GROUP_ROWS;
    }
    let _ = (backend, shape, compute_capability);
    0
}

/// **What the verify of a drafted token costs beside other seats, in passes of the head for it**
/// ([`tenta_serving::concurrent::BackendRules::draft_verify_share`]): a measured row for NemoChonk Nano's head on two R9700s.
/// A token more a seat takes the head 0.44, 0.31 and 0.31 ms a seat at two, four and eight seats and the verify 0.46, 0.36 and
/// 0.29 (`evidence/TF-P02-142/amd-mtp-20261225.md`). Without it eight clients drafted three tokens where one pays most.
fn draft_verify_share(backend: Backend, facts: &PassFacts<'_>) -> f64 {
    let nano_head = facts.drafter_table == DrafterTable::PassAToken && facts.shape.gdp[0] != 0;
    if backend == Backend::Amd && nano_head && facts.cards == 2 {
        0.9
    } else {
        0.0
    }
}

/// **What a lone client's round takes with one to five drafts of NemoChonk Nano's prediction head**, in ms, by target
/// ([`tenta_serving::concurrent::BackendRules::draft_rounds`]): the verify of the drafts and the last token, a pass of the
/// head for each draft and the host's part. A target has a row once longer drafts were served on it and gained: two R9700s
/// (the medians of their served rounds) and one GB10 (sm_121a, its kernels' rounds), both with MXFP4
/// (`evidence/TF-P02-142/nano-head-depth-20261225.md`), and a span of RTX 3090s (sm_86, UD-Q3_K_XL), served on three cards with
/// the head ending its drafts; four take the same row, since their layers run one after the other as well
/// (`evidence/TF-P02-142/nano-head-certainty-20261225.md`), and the Apple GPU (one M5 Max, MXFP4, the least times of its own
/// verifies and drafts, `evidence/TF-P02-142/apple-one-client-20261225.md`). Everywhere else a request drafts at most three
/// tokens at one mean price.
fn draft_rounds(
    backend: Backend,
    facts: &PassFacts<'_>,
    compute_capability: Option<(u32, u32)>,
) -> Option<[f64; tenta_serving::concurrent::PRICED_DRAFTS]> {
    if facts.drafter_table != DrafterTable::PassAToken || facts.shape.gdp[0] == 0 {
        return None;
    }
    match (backend, compute_capability, facts.cards, facts.stages) {
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (Backend::AppleGpu, _, 1, 1) => Some([15.2, 17.4, 21.4, 21.8, 23.2]),
        (Backend::Amd, _, 2, _) => Some([9.9, 10.9, 12.1, 13.3, 14.5]),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (Backend::Nvidia, Some((12, 1)), 1, 1) => Some([31.7, 35.7, 39.9, 43.7, 47.6]),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (Backend::Nvidia, Some((8, 6)), 1, 3 | 4) | (Backend::Nvidia, Some((8, 6)), 2 | 4, 1) => {
            Some([10.8, 12.8, 15.0, 16.5, 18.1])
        }
        _ => None,
    }
}

/// **Whether the drafter ends a draft by itself where it is unsure**
/// ([`tenta_serving::concurrent::BackendRules::drafter_ends_drafts`]): NemoChonk Nano's prediction head on AMD's pair, where a
/// pass behind the end is never sent, on the targets that NVIDIA's own table names (`nano_head_ends_drafts`) and on the Apple
/// GPU, whose device ends the draft inside its one command buffer, and nowhere else.
fn drafter_ends_drafts(
    backend: Backend,
    facts: &PassFacts<'_>,
    compute_capability: Option<(u32, u32)>,
) -> bool {
    if facts.drafter_table != DrafterTable::PassAToken || facts.shape.gdp[0] == 0 {
        return false;
    }
    match backend {
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => true,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => tenta_backend_nvidia::plugin::nano_head_ends_drafts(compute_capability),
        Backend::Amd => true,
        _ => {
            let _ = compute_capability;
            false
        }
    }
}

/// **Whether a model without an attached drafter drafts by prompt lookup on `backend`**
/// ([`tenta_serving::concurrent::BackendRules::drafts_by_lookup`]): everywhere but NemoChonk Nano (`nano`) on NVIDIA and AMD.
/// Its plain rounds are queued one behind the other, and a round in which a seat may draft is not. On two R9700s without the
/// head, lookup served 32 clients 657 to 705 tokens a second and plain rounds 709 to 728, for a lone client's 132 to 164
/// against 126 (`evidence/TF-P02-142/amd-mtp-20261225.md`).
pub(crate) const fn drafts_by_lookup(backend: Backend, nano: bool) -> bool {
    match backend {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => !nano,
        Backend::Amd => !nano,
        _ => true,
    }
}

/// **Whether a sampled request's drafts are drawn and judged by rejection sampling on `backend`**
/// ([`tenta_serving::concurrent::BackendRules::draws_drafts`]): AMD's every model (the owner, 2026-11-11), and Muse Glimmer
/// elsewhere. Counted at T = 0.7 on one M5 Max against the walk by equality
/// (`evidence/TF-P02-142/a-tree-of-drafts-on-paper-20261226.md`), a round of Muse Glimmer keeps 11 to 20 % more tokens;
/// Qwen4-35B-A3B gains 3 %, Nano 2 % and Gemma 4 1 %, so they keep that walk.
fn draws_drafts(backend: Backend, shape: &tenta_serving::plugin::ModelShapeRepr) -> bool {
    backend == Backend::Amd || tenta_serving::execute::is_muse_glimmer(shape)
}

/// **Whether a lone request held plain probes again late** ([`tenta_serving::concurrent::BackendRules::late_probes`]):
/// AMD's mixed engine for a routed-stream model (Qwen4-35B-A3B), whose shared DFlash 2 drafter parks a held seat's rows
/// and catches them up before a draft (`tenta_pool_runtime::draft_contexts::ParkedLane`; the pair's 128K answer 136.5
/// to 138.1 t/s against 119.4 with the drafter off, `evidence/TF-P02-140/amd-qwen4-parked-drafter-20261215.md`).
/// And NemoChonk Nano's prediction head on every GPU backend, which stores the last rows of every seat until a draft reads
/// them.
/// Nowhere else: the Apple GPU's hybrid engine and NVIDIA's Stream engine let a held seat's context go at its idle
/// passes, so a late probe would draft from none.
pub(crate) const fn late_probes(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
) -> bool {
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if matches!(backend, Backend::AppleGpu) && shape.gdp[0] != 0 {
        return true;
    }
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if matches!(backend, Backend::Nvidia) && shape.gdp[0] != 0 {
        return true;
    }
    matches!(backend, Backend::Amd) && (shape.stream.stream_present == 1 || shape.gdp[0] != 0)
}

/// **The rows a lone prompt's chunk run fills before the hold may stop it**
/// ([`tenta_serving::concurrent::BackendRules::run_word`]): the Apple GPU's offered wide word (the Stream program runs a
/// joined run in passes of it, [`apple_wide_pass_word`]); AMD's joined prompt pass for a routed-stream model
/// ([`AMD_ROUTED_STREAM_RUN_WORD`]); the widest block of NemoChonk Nano on NVIDIA and AMD, which reads each picked expert once
/// whatever its rows (an 8K prompt on the GB10 in blocks of 2,048 rows 2,608 tokens a second, of 1,024 2,335); zero on every
/// other backend and model and where no word was offered. A run cut by
/// the hold at 2,048 rows ran an 8K prompt of Qwen4-35B-A3B as four passes of 2,048 where the word is 4,096: in runs of
/// the word it answers its first token 1.384 to 1.397 s against 1.400 to 1.414 s (HTTP, rested, alternated; series 1 of
/// 2026-12-14, `evidence/TF-P02-140/apple-qwen4-prompt-series1-20261214.md`), each routed expert's tile fuller.
pub(crate) const fn run_word(
    backend: Backend,
    offered: usize,
    shape: &tenta_serving::plugin::ModelShapeRepr,
) -> usize {
    match backend {
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu if shape.gdp[0] != 0 => {
            offered * tenta_backend_apple_gpu::plugin::NANO_JOINED_BLOCKS
        }
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => offered,
        Backend::Amd if shape.stream.stream_present == 1 => {
            let _ = offered;
            AMD_ROUTED_STREAM_RUN_WORD
        }
        Backend::Amd if shape.gdp[0] != 0 => tenta_backend_amd::plugin::NANO_LONE_ROWS,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia if shape.gdp[0] != 0 => {
            let _ = offered;
            tenta_backend_nvidia::plugin::NANO_BLOCK_ROWS
        }
        _ => {
            let _ = (offered, shape);
            0
        }
    }
}

/// **The rows a lone prompt's chunk run fills on a span by layers** ([`run_word`]'s rule for a pipeline): NVIDIA's routed
/// stream engine runs a run's wide passes as a wavefront over its stages (`tenta_schedule::pipeline::wavefront`), its
/// fill and drain a stage's pass less than a pass a stage, so a run cut by the hold at two passes runs half its stages
/// idle. Four wide passes of 2,048 rows a stage: a run of `stages · 4 · 2,048` tokens, held to the ABI's run bound.
/// NemoChonk Nano's engine runs its passes the same way, and its run is [`NVIDIA_NANO_SPAN_RUN`]. Zero on one card, a
/// tensor group and every other backend.
pub(crate) const fn span_run_word(
    backend: Backend,
    stages: usize,
    shape: &tenta_serving::plugin::ModelShapeRepr,
) -> usize {
    if backend.is_nvidia() && stages >= 2 && shape.gdp[0] != 0 {
        NVIDIA_NANO_SPAN_RUN
    } else if backend.is_nvidia() && stages >= 2 {
        let word = stages * NVIDIA_SPAN_PASSES_A_STAGE * NVIDIA_SPAN_PASS_ROWS;
        if word < tenta_serving::concurrent::CHUNK_RUN_MOST_TOKENS {
            word
        } else {
            tenta_serving::concurrent::CHUNK_RUN_MOST_TOKENS
        }
    } else {
        0
    }
}

/// **What several cards change in the rules of one**, a span by layers of `stages` cards or a tensor group of `cards` that
/// serves NemoChonk Nano, whose prompts stop at a layer's end as a span's do, and the words that say so in the start
/// line: the chunk run of a lone prompt ([`span_run_word`]) and, for NemoChonk Nano on NVIDIA, larger packed calls
/// (`plugin::nano_prompt_call`) and a shorter decode gap ([`NVIDIA_NANO_SPAN_GAP`]).
pub(crate) fn span_rules(
    backend: Backend,
    (stages, cards): (usize, u32),
    shape: &tenta_serving::plugin::ModelShapeRepr,
    rules: &mut tenta_serving::concurrent::BackendRules,
) -> String {
    let group = backend.is_nvidia() && shape.gdp != [0; 4];
    let stages = if group {
        stages.max(cards as usize)
    } else {
        stages
    };
    rules.run_word = rules.run_word.max(span_run_word(backend, stages, shape));
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend.is_nvidia() && stages >= 2 && shape.gdp != [0; 4] {
        let (seats, rows) = tenta_backend_nvidia::plugin::nano_prompt_call(stages);
        let split = cards >= 2;
        let rows = if split {
            rows.min(NVIDIA_NANO_SPLIT_CALL_ROWS)
        } else {
            rows
        };
        rules.prefill_call_rows = rows;
        rules.packed_cut = Some(tenta_serving::concurrent::PackedCut {
            runs: seats,
            seats,
            ..NVIDIA_NANO_CUT
        });
        rules.decode_gap = Some(NVIDIA_NANO_SPAN_GAP);
        rules.cut_share_percent = tenta_serving::concurrent::CUT_SHARE_PERCENT;
        let gap = NVIDIA_NANO_SPAN_GAP.as_millis();
        return format!(
            " span_stages={stages} span_call_rows={rows} span_call_seats={seats} span_gap_ms={gap}"
        );
    }
    String::new()
}

/// **The decode gap of NemoChonk Nano over several NVIDIA cards**, in place of [`decode_gap`]'s. The gap runs from offer to
/// offer, so a reader waits longer by what the round behind a prompt call takes past the round before it: up to 20 ms,
/// where rows join or a stage is still inside a layer. The owner's bar of 2026-12-23 is 125 ms as the client sees it
/// (`evidence/TF-P02-142/nvidia-span-seats-20261224.md`).
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
const NVIDIA_NANO_SPAN_GAP: std::time::Duration = std::time::Duration::from_millis(105);

/// **The rows of a packed prompt call of NemoChonk Nano on a tensor group of NVIDIA cards**, half of a span's by layers. Every
/// card computes the whole call, so a longer one keeps no stage busy, and the first text of a short prompt waits for its end:
/// 1.4 s at the median with 16,384 rows against 0.7 at 32 prompts of 1K (calculated,
/// `evidence/TF-P02-142/order-in-a-packed-call-20261228.md`).
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
const NVIDIA_NANO_SPLIT_CALL_ROWS: usize = 8_192;

/// The rows of NemoChonk Nano's chunk run on an NVIDIA span by layers. Cut at 24,576 rows on three RTX 3090s, a 32K
/// prompt drained the stages once more, 0.4 of its 5.1 s (`evidence/TF-P02-142/nvidia-span-20261223.md`). A request that
/// arrives behind a lone prompt waits for the end of a run, so the run holds that prompt and no more, about five seconds
/// on those cards.
const NVIDIA_NANO_SPAN_RUN: usize = 32_768;

/// The wide passes a stage of an NVIDIA span by layers runs in one chunk run ([`span_run_word`]).
const NVIDIA_SPAN_PASSES_A_STAGE: usize = 4;

/// The rows of the NVIDIA routed stream engine's widest pass (`stream::STREAM_WIDE_ROWS`).
const NVIDIA_SPAN_PASS_ROWS: usize = 2_048;

/// **AMD's run word for a routed-stream model** (Qwen4-35B-A3B, schedule class 5): the mixed engine runs a lone
/// prompt's chunk run in joined passes of eight 256-row words (`kernels::schedule::JOINED_PROMPT_PASS`, on one card and on
/// every rank of an in-process tensor group; four until 2026-12-19), so a run of three words pays a pass of three and a
/// run of nine two passes.
/// Cut by the 500 ms hold, a 32K prompt on the pair ran in runs of 8, 3, 4 and 5 words, its odd runs 160 ms for 768 rows
/// where 1,024 rows take 162, and its first token moved by ~0.1 s with the number of odd runs the hold happened to cut
/// (the drafter's 0.5 % slower chunks cut more of them).
const AMD_ROUTED_STREAM_RUN_WORD: usize = 2_048;

/// **Gemma 4 31B's DFlash drafter on a tensor group of two sm_86 cards**: a measured row
/// ([`tenta_serving::concurrent::DraftBreakEven`]; RTX 3090 pair, HTTP, speculation on against off, T = 0,
/// `evidence/TF-P02-104/speculation-gate-break-even-sm86-20261210.md`). At 8 clients the drafter's rounds (three tokens
/// drafted, 3.27 committed a seat-round) served 1.29 to 1.30 times off, so a verify round costs 2.5 plain steps and a
/// three-token draft ties at a per-token acceptance of 0.70; at 12 clients they (2.94 drafted, 3.15 committed) served
/// 0.85 times off, a verify round 3.7 plain steps, a tie at 0.95. Past 12 the line through the two passes one: no
/// acceptance pays (12, 16, 24 and 32 clients lost 1 to 15 % under the gate alone).
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
const NVIDIA_SM86_PAIR_GEMMA4_DFLASH: tenta_serving::concurrent::DraftBreakEven =
    tenta_serving::concurrent::DraftBreakEven {
        points: &[(8, 0.70), (12, 0.95)],
        most_drafts: &[],
    };

/// **Gemma 4 31B's DFlash drafter on one R9700**: a measured row ([`tenta_serving::concurrent::DraftBreakEven`]; HTTP,
/// speculation on against off, T = 0, `evidence/TF-P02-104/amd-speculation-break-even-20261210.md`). MXFP4 release,
/// drafting at both loads: at 8 clients the drafter's rounds (3.24 drafted, 2.58 committed a seat-round) served 1.39
/// times off, so a verify round costs 1.86 plain steps and a draft ties at a per-token acceptance of 0.49; at 12
/// clients (2.41 drafted, 2.25 committed) they served 0.87 times off, a verify round 2.58 plain steps, a tie at 0.78.
/// The `Q4_0` release ties at 0.41 at 8 clients (1.20 times off, 2.98 drafted, 1.98 committed); past eight seats its
/// drafter proposes nothing (`gemma4_draft_seats_at_most`), so the row moves little there: its cells past 12 clients
/// are bound by the drafter's own memory (off with its pool cut to the drafter-planned pool serves the same rates).
/// Past 12 the line passes one at 16.
const AMD_ONE_CARD_GEMMA4_DFLASH: tenta_serving::concurrent::DraftBreakEven =
    tenta_serving::concurrent::DraftBreakEven {
        points: &[(8, 0.49), (12, 0.78)],
        most_drafts: &[],
    };

/// **Gemma 4 31B's DFlash drafter on a tensor group of two R9700s** (`Q4_0`): a measured row (the same note). At 8
/// clients the drafter's rounds (4.35 drafted, 2.15 committed a seat-round) served 1.13 times off, a verify round 1.90
/// plain steps, a tie at 0.49; at 12 clients (2.44 drafted, 1.97 committed) they served 1.00 times off, a verify round
/// 1.97 plain steps, a tie at 0.57: the break-even. Past 12 the line passes one at 34.
const AMD_PAIR_GEMMA4_DFLASH: tenta_serving::concurrent::DraftBreakEven =
    tenta_serving::concurrent::DraftBreakEven {
        points: &[(8, 0.49), (12, 0.57)],
        most_drafts: &[],
    };

/// **Gemma 4 12B's DFlash drafter on one R9700** (`Q4_0`): a measured row ([`tenta_serving::concurrent::DraftBreakEven`];
/// HTTP, T = 0, speculation on against off, `evidence/TF-P02-104/amd-gemma4-12b-break-even-20261217.md`). The drafter's
/// rounds that drafted through served 1.19 (code and essay prompts) and 1.29 (2K prompts of the repository's code) times off
/// at 4 clients and 1.13 and 1.17 times at 8, committing 1 + 0.99 and 1 + 1.32 tokens a verify at 4 and 1 + 0.95 and
/// 1 + 1.20 at 8, so a draft ties at a per-token acceptance of 0.40 at 4 and 0.45 at 8 on the short prompts (0.46 and 0.52
/// on the long ones, whose measured acceptance, 0.57 and 0.55, clears them both). Past 8 the row's line stands: no 12
/// client cell drafted through, and the gate's own prices there read a tie between 0.31 and 0.41 from a plain step of
/// 21.0 to 23.8 ms and a verify of 28 drafted rows at 33.3 ms.
const AMD_ONE_CARD_GEMMA4_12B_DFLASH: tenta_serving::concurrent::DraftBreakEven =
    tenta_serving::concurrent::DraftBreakEven {
        points: &[(4, 0.40), (8, 0.45)],
        most_drafts: &[],
    };

/// **Gemma 4 12B's DFlash drafter on a tensor group of two R9700s** (`Q4_0`): a measured row (the same note). At 4 clients
/// the drafter's rounds served 1.02 (code and essay prompts, an acceptance of 0.49) and 1.16 (2K prompts, 0.55) times off,
/// a tie near 0.50; at 8 they served 0.97 to 0.98 times off on the short prompts at an acceptance of 0.48, a tie at 0.62,
/// and 1.06 times on the 2K prompts at 0.55.
const AMD_PAIR_GEMMA4_12B_DFLASH: tenta_serving::concurrent::DraftBreakEven =
    tenta_serving::concurrent::DraftBreakEven {
        points: &[(4, 0.50), (8, 0.62)],
        most_drafts: &[],
    };

/// **Whether `shape` is Gemma 4 12B's** (48 layers of a 3,840-wide residual, its own `gemma4.*` keys): its drafter's rows
/// are its own ([`AMD_ONE_CARD_GEMMA4_12B_DFLASH`], [`AMD_PAIR_GEMMA4_12B_DFLASH`]), not the 31B's.
const fn gemma4_12b(shape: &tenta_serving::plugin::ModelShapeRepr) -> bool {
    shape.layers == 48 && shape.hidden == 3_840
}

/// **Qwen4-35B-A3B's DFlash 2 drafter on one R9700**: a measured row ([`tenta_serving::concurrent::DraftBreakEven`];
/// HTTP, T = 0, measured 2026-12-11 on the served gate's own prices, alternated drafter-on and off servers). The gate's
/// prices: at two seats a plain step 13.5 ms and a verify round of 13 drafted rows 27.9 ms, 2.07 plain steps, so a
/// draft of six tokens a seat ties at a per-token acceptance of 0.52; at eight seats a plain step 18.0 ms and a warm
/// verify round of three drafts a seat 43.3 ms, 2.41 plain steps, a tie at 0.67. Without the row 4, 6 and 8 clients of
/// summaries (a pooled acceptance of 0.34) drafted their seats' opening rounds, fed the drafter until let go and served
/// 0.96 to 0.98 times off, the gate choosing a plain step in every priced round.
const AMD_ONE_CARD_QWEN4_DFLASH: tenta_serving::concurrent::DraftBreakEven =
    tenta_serving::concurrent::DraftBreakEven {
        points: &[(2, 0.52), (8, 0.67)],
        most_drafts: &[],
    };

/// **Qwen4-35B-A3B's DFlash 2 drafter on a tensor group of two R9700s**: a measured row
/// ([`tenta_serving::concurrent::DraftBreakEven`]; HTTP, T = 0, measured 2026-12-15 on the served gate's own prices,
/// `evidence/TF-P02-140/amd-qwen4-pair-dflash-20261215.md`). At two seats a plain step 12.4 ms and a verify round of
/// three drafts a seat 20.5 ms, 1.66 plain steps, so a three-token draft ties at a per-token acceptance of 0.42; at
/// eight seats a plain step 16.6 ms and a verify round of three drafts a seat 29.3 ms, 1.77 plain steps, a tie at 0.46.
const AMD_PAIR_QWEN4_DFLASH: tenta_serving::concurrent::DraftBreakEven =
    tenta_serving::concurrent::DraftBreakEven {
        points: &[(2, 0.42), (8, 0.46)],
        most_drafts: &[],
    };

/// **NemoChonk Nano's own prediction head on a tensor group of two R9700s**: a measured row
/// ([`tenta_serving::concurrent::DraftBreakEven`]; HTTP, T = 0, MXFP4, measured 2026-12-25,
/// `evidence/TF-P02-142/amd-mtp-20261225.md`). A plain round, which has the next one queued behind it, takes 10.6 ms for
/// four seats and 13.9 for eight; a round of one draft a seat takes 16 and 22 with what the host does between its passes: ties
/// at a per-token acceptance of 0.52 and 0.57. Past eight seats a load begins plain and finds its side by itself
/// (`tenta_speculative::DraftedLoads`).
///
/// **From sixteen seats on a request drafts one token at most**: only a round of one draft a seat has the next one made behind it
/// (measured 2026-12-27). Such a round takes 23.3 ms for sixteen seats and 36.6 for 32, a plain one 16.0 and 24.4.
const AMD_PAIR_NANO_HEAD: tenta_serving::concurrent::DraftBreakEven =
    tenta_serving::concurrent::DraftBreakEven {
        points: &[(4, 0.52), (8, 0.57)],
        most_drafts: &[(16, 1)],
    };

/// **NemoChonk Nano's own prediction head on the Apple GPU**: a measured row
/// ([`tenta_serving::concurrent::DraftBreakEven`]; HTTP, T = 0, MXFP4 on an M5 Max, measured 2026-12-24,
/// `evidence/TF-P02-142/apple-matrix-units-20261223.md`). A round of three drafts a seat ties with plain steps at a
/// per-token acceptance of 0.36 at two seats, 0.57 at four and 0.60 at eight; the point at eight is 0.56, under which the
/// served cells of two, four and eight clients ran 53, 37 and 13 % faster than plain steps. **From nine seats on none
/// drafts**: at sixteen a verify takes 46 ms and a plain step 32.
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
const APPLE_NANO_HEAD: tenta_serving::concurrent::DraftBreakEven =
    tenta_serving::concurrent::DraftBreakEven {
        points: &[(8, 0.56), (9, 1.01)],
        most_drafts: &[],
    };

/// **NemoChonk Nano's own prediction head on three RTX 3090s**: a measured row
/// ([`tenta_serving::concurrent::DraftBreakEven`]; HTTP, T = 0, UD-Q3_K_XL, speculation on against off, measured 2026-12-24,
/// `evidence/TF-P02-142/nvidia-prediction-head-20261224.md`). A plain round behind another takes 7.9 ms for one seat, 8.9 for
/// two, 10.9 for four and 15.4 for eight: its groups keep the cards busy. A round of three drafts a seat and their verify
/// crosses the cards alone: 15.0, 20.2, 28.7 and 45.1 ms, which tie at a per-token acceptance of 0.51, 0.63, 0.72 and 0.80.
///
/// **From seven seats on none drafts** (measured 2026-12-27, four cards, MXFP4): weighed by their own rounds, loads of 8, 16 and
/// 32 clients served up to 7 % less than without drafts and 0.6 % more at best
/// (`evidence/TF-P02-142/a-busy-load-never-drafted-20261227.md`). Seven, because a load of eight is seven while a prompt is written.
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
const NVIDIA_SM86_NANO_HEAD: tenta_serving::concurrent::DraftBreakEven =
    tenta_serving::concurrent::DraftBreakEven {
        points: &[(1, 0.51), (2, 0.63), (4, 0.72), (8, 0.80)],
        most_drafts: &[(7, 0)],
    };

/// **NemoChonk Nano's own prediction head on one GB10**: a measured row
/// ([`tenta_serving::concurrent::DraftBreakEven`]; HTTP, T = 0, MXFP4, the same note). A plain step takes 24.5 ms for one seat,
/// 30.6 for two, 38.9 for four and 50.8 for eight, and a round of three drafts a seat and their verify 40.9, 54.6, 77.2 and
/// 128.9 ms: ties at a per-token acceptance of 0.42, 0.47, 0.54 and 0.70. Up to four seats the gate decides alone, and the
/// line passes one at sixteen.
///
/// **From nine seats on one draft a request, from thirteen none** (measured 2026-12-27, sixteen clients,
/// `evidence/TF-P02-142/a-busy-load-never-drafted-20261227.md`). This card checks 32 rows a pass. A check that fits one serves
/// 253 to 261 tokens a second there and plain rounds behind one another 255; one of two passes stands for 150 to 200 ms, where a
/// running answer may wait 125. Without this row, the drafts ended at the gap instead, 12 to 32 clients served up to 4.5 % less
/// (`evidence/TF-P02-142/drafts-end-at-the-gap-20261227.md`).
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
const NVIDIA_SM121A_NANO_HEAD: tenta_serving::concurrent::DraftBreakEven =
    tenta_serving::concurrent::DraftBreakEven {
        points: &[(4, 0.54), (8, 0.70)],
        most_drafts: &[(9, 1), (13, 0)],
    };

/// **Where `backend`'s attached drafter stops paying, by card, drafter, target and cards**
/// ([`tenta_serving::concurrent::BackendRules::draft_break_even`], the shared gate's break-even rule of 2026-12-10, as
/// vLLM 0.34's batch-size schedule of speculative tokens): a measured row where one is measured, `None` elsewhere, where
/// the gate decides as before. NVIDIA's are Gemma 4 31B's DFlash drafter (a plain DFlash drafter over a target of
/// layer kinds) on a pair of sm_86 cards ([`NVIDIA_SM86_PAIR_GEMMA4_DFLASH`]) and NemoChonk Nano's prediction head on
/// a span of them ([`NVIDIA_SM86_NANO_HEAD`]) and on one GB10 ([`NVIDIA_SM121A_NANO_HEAD`]); AMD's is the same drafter on one R9700
/// ([`AMD_ONE_CARD_GEMMA4_DFLASH`]) and on a tensor group of two ([`AMD_PAIR_GEMMA4_DFLASH`]), the 12B's rows of its own
/// ([`AMD_ONE_CARD_GEMMA4_12B_DFLASH`], [`AMD_PAIR_GEMMA4_12B_DFLASH`]), and Qwen4-35B-A3B's DFlash 2
/// drafter on one R9700 ([`AMD_ONE_CARD_QWEN4_DFLASH`]) and on a tensor group of two ([`AMD_PAIR_QWEN4_DFLASH`]);
/// NemoChonk Nano's prediction head has one on a tensor group of two R9700s ([`AMD_PAIR_NANO_HEAD`]) and on the Apple GPU
/// ([`APPLE_NANO_HEAD`]).
fn draft_break_even(
    backend: Backend,
    facts: &PassFacts<'_>,
    compute_capability: Option<(u32, u32)>,
) -> Option<tenta_serving::concurrent::DraftBreakEven> {
    let gemma4_dflash = facts.drafter_table == DrafterTable::DFlashBlock
        && facts.shape.kv_layout != tenta_serving::plugin::KvLayoutRepr::NONE;
    let nano_head = facts.drafter_table == DrafterTable::PassAToken && facts.shape.gdp[0] != 0;
    // (read only where NVIDIA is built)
    let _ = facts.stages;
    match (backend, compute_capability, facts.cards) {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (Backend::Nvidia, Some((8, 6)), 2) if gemma4_dflash => Some(NVIDIA_SM86_PAIR_GEMMA4_DFLASH),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (Backend::Nvidia, Some((8, 6)), 1) if nano_head && matches!(facts.stages, 3 | 4) => {
            Some(NVIDIA_SM86_NANO_HEAD)
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (Backend::Nvidia, Some((8, 6)), 2 | 4) if nano_head => Some(NVIDIA_SM86_NANO_HEAD),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (Backend::Nvidia, Some((12, 1)), 1) if nano_head && facts.stages == 1 => {
            Some(NVIDIA_SM121A_NANO_HEAD)
        }
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (Backend::AppleGpu, _, 1) if nano_head => Some(APPLE_NANO_HEAD),
        (Backend::Amd, _, 2) if nano_head => Some(AMD_PAIR_NANO_HEAD),
        (Backend::Amd, _, 1) if gemma4_dflash && gemma4_12b(facts.shape) => {
            Some(AMD_ONE_CARD_GEMMA4_12B_DFLASH)
        }
        (Backend::Amd, _, 2) if gemma4_dflash && gemma4_12b(facts.shape) => {
            Some(AMD_PAIR_GEMMA4_12B_DFLASH)
        }
        (Backend::Amd, _, 1) if gemma4_dflash => Some(AMD_ONE_CARD_GEMMA4_DFLASH),
        (Backend::Amd, _, 2) if gemma4_dflash => Some(AMD_PAIR_GEMMA4_DFLASH),
        (Backend::Amd, _, 1)
            if facts.drafter_attached && facts.shape.stream.stream_present != 0 =>
        {
            Some(AMD_ONE_CARD_QWEN4_DFLASH)
        }
        // (the pair's row is the DFlash 2 drafter's split over both cards, never another drafter's beside the stream)
        (Backend::Amd, _, 2)
            if facts.drafter_attached
                && facts.drafter_table == DrafterTable::DFlash { devices: 2 }
                && facts.shape.stream.stream_present != 0 =>
        {
            Some(AMD_PAIR_QWEN4_DFLASH)
        }
        _ => None,
    }
}

/// **The plain rounds `backend`'s first coordinated probe waits before the gate has a price**
/// ([`tenta_serving::concurrent::BackendRules::first_probe_after`]): a measured row where one is measured, `None`
/// elsewhere, where the probe waits its ordinary sixteen rounds. NVIDIA's row is Gemma 4 31B's DFlash drafter on one
/// GB10 (sm_121a): eight clients of a burst stepped the sixteen unpriced rounds plain (about 1.6 s of the burst at
/// 100 ms a round) before the probe priced a verify round the gate then drafted in every round; one plain round
/// measures the plain price at the burst's seats, and the probe after it the verify price
/// (`evidence/TF-P02-104/gb10-gemma4-31b-nvfp4-burst-levers-20261214.md`).
fn first_probe_after(
    backend: Backend,
    facts: &PassFacts<'_>,
    compute_capability: Option<(u32, u32)>,
) -> Option<usize> {
    // (the one row is NVIDIA's, so the predicate is read only where that backend is built)
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend == Backend::Nvidia
        && compute_capability == Some((12, 1))
        && facts.cards == 1
        && facts.drafter_table == DrafterTable::DFlashBlock
        && facts.shape.kv_layout != tenta_serving::plugin::KvLayoutRepr::NONE
    {
        return Some(1);
    }
    let _ = (backend, facts, compute_capability);
    None
}

/// **The most rows a verify of one seat holds on `backend`** ([`tenta_serving::concurrent::BackendRules::verify_run_rows`]):
/// NemoChonk Nano on every GPU backend, whose state takes no row back, so a verify's rows wait beside it in a record that has
/// room for a few of them (ADR-0016 amendment of 2026-12-24). `None` elsewhere.
fn verify_run_rows(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    compute_capability: Option<(u32, u32)>,
) -> Option<usize> {
    // (the one limit by target is NVIDIA's)
    let _ = compute_capability;
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if backend == Backend::AppleGpu && shape.gdp[0] != 0 {
        return Some(tenta_backend_apple_gpu::capability::NANO_VERIFY_ROWS);
    }
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend == Backend::Nvidia && shape.gdp[0] != 0 {
        return Some(tenta_backend_nvidia::plugin::nano_verify_rows(
            compute_capability,
        ));
    }
    (backend == Backend::Amd && shape.gdp[0] != 0)
        .then_some(tenta_backend_amd::plugin::capability::NANO_VERIFY_ROWS)
}

/// **Whether the driver offers `backend`'s prompt calls a cut budget while decoders wait** (ABI 80, ADR-0013 amendment
/// of 2026-12-10 on a prompt pass cut by its layers; [`tenta_serving::concurrent::BackendRules::prompt_cut`], the line past
/// which a prompt is cut): AMD, whose
/// Gemma 4 engine and whose mixed engine (Qwen4-35B-A3B's routed stream, and Qwen3.8's schedule, drafter or not) cut a
/// lone seat's pass at a layer's end for a decode round and run every other pass whole (Gemma 4 31B on one R9700, eight
/// own 64K prompts: `evidence/TF-P02-104/amd-gemma4-prompt-pass-cut-20261210.md`; Qwen4-35B-A3B:
/// `evidence/TF-P02-140/amd-qwen4-prompt-pass-cut-20261210.md`); and the Apple GPU, whose every text decoder cuts one
/// the same way (`evidence/TF-P02-142/apple-waits-20261225.md`); and NVIDIA, whose `Stream` engine (Qwen4-35B-A3B) cuts a
/// lone prompt pass with no drafter attached (`evidence/TF-P02-140/gb10-qwen4-prompt-pass-cut-20261211.md`) and whose
/// dense engine's Gemma 4 program cuts one on one card whose pool streams no host store and on a dense tensor group, every
/// rank at the same layer, its drafter's capture held across the segments (the 3090 pair, eight own 64K prompts:
/// `evidence/TF-P02-104/nvidia-gemma4-prompt-pass-cut-sm86-20261210.md`); every other engine runs the pass whole.
/// Elsewhere every pass runs whole, as before.
pub(crate) const fn prompt_cut(backend: Backend) -> Option<usize> {
    match backend {
        Backend::Amd => Some(tenta_serving::concurrent::CUT_PROMPT_PAST),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => Some(tenta_serving::concurrent::CUT_PROMPT_PAST),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => Some(tenta_serving::concurrent::CUT_PROMPT_PAST),
        _ => None,
    }
}

/// **Whether a long prompt's lone chunk beside decoders is offered what the gap leaves, as every call of the row `cut` is, and
/// not a share of the last round** ([`prompt_cut`]): under a row of one chunk a call ([`LONE_CHUNK_CUT`]; a share of 60 % of a
/// round of eight wrote a prompt of 28.6K tokens on the Apple GPU's Gemma 4 31B in 183 s where the gap left four times as much,
/// `evidence/TF-P02-142/apple-waits-20261225.md`), under every row of the Apple GPU, and for NemoChonk Nano, whose every
/// prompt pass stops at a block's end on the Apple GPU (`evidence/TF-P02-142/apple-matrix-units-20261223.md`, section 5) and at
/// a layer's end on NVIDIA ([`NVIDIA_NANO_CUT`]; `evidence/TF-P02-142/nvidia-seats-20261223.md`, section 3) and AMD's pair
/// ([`AMD_NANO_CUT`]), and for NVIDIA's hybrid engine ([`NVIDIA_HYBRID_CUT`]).
pub(crate) fn a_long_prompt_takes_the_gap(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    cut: &tenta_serving::concurrent::PackedCut,
) -> bool {
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if backend == Backend::AppleGpu {
        return true;
    }
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend == Backend::Nvidia && nvidia_hybrid(shape) {
        return true;
    }
    let _ = backend;
    cut.runs == 1 || shape.gdp[0] != 0
}

/// **The most seats one packed call beside decoders carries on AMD's mixed engine** (ABI 82,
/// [`tenta_serving::concurrent::PackedCut::seats`]): its packed pass of Qwen4-35B-A3B costs a 256-row chunk about what a
/// pass of eight does from two seats on (R9700, no decoder waiting: 110 ms for two chunks, 374 ms for seven, 395 ms for
/// eight), so the host's first two seats reach their first tokens before the next two start, where a call of every
/// waiting seat answered them all at the last one's time: seven 1.1K arrivals beside a decoder answer first at 0.61 to
/// 0.65 s where every seat answered at 2.28 s, the last 0.1 to 0.2 s later
/// (`evidence/TF-P02-140/amd-qwen4-drafted-packed-cut-20261211.md`).
pub(crate) const AMD_PACKED_CUT_SEATS: usize = 2;

/// **The longest head AMD's mixed engine writes ahead of a burst** ([`tenta_serving::concurrent::PackedCut::burst_lead`]):
/// any. A lone prompt's pass there runs no slower a token than a packed call's (Qwen4-35B-A3B on one R9700: one 64K
/// prompt at 5,044 t/s, eight at once at about 3,900 t/s over the wall), so the head crossing first, alone, costs the
/// burst nothing; a row of the call's 2,048 rows led no 2K client, whose prompt and template passed it
/// (`evidence/TF-P02-140/raw/amd-scoreboard-20261215/qwen4-35b-a3b/`).
pub(crate) const AMD_BURST_LEAD_TOKENS: usize = usize::MAX;

/// **Whether `backend` cuts a packed prompt call's pass at its layers' ends for this model** (ABI 82, ADR-0013 amendment of
/// 2026-12-11 on a packed call's cut; [`tenta_serving::concurrent::BackendRules::packed_cut`]): the Apple GPU's Stream
/// program (a routed-stream model, Qwen4-35B-A3B), which walks a copy of every run's record through the segments of a
/// packed pass, so while decoders wait a packed call carries one chunk of every waiting seat the cut takes: at most the
/// records it walks, one a run of the widest pass (`offered`, the wide word, over the prompt pass `chunk`), none shorter
/// than the prompt product's floor (`capability::packed_cut_runs`); none where it walks one. **AMD's mixed engine** for a
/// routed-stream model (Qwen4-35B-A3B) on one card walks one record a whole chunk of its packed pass
/// (`capability::packed_cut_runs`: the pass its engine cuts for the smallest card present over the word, eight at 2,048
/// over 256 on an R9700), and packs a chunk of two tokens or more
/// (`ScheduleEngine::prefill_packed_answers`), its drafter attached or not; it cuts a packed call on one whole card only
/// (`cards`), so a tensor group, whose packed calls run whole, states no cut and its call stays capped at what the
/// budget writes (the review of the pair's wide passes, its first Medium; the row of one chunk a call shortened no wait of
/// its bursts, whose calls of 256 rows take 47 ms, and took the eight writers beside a prompt of 12.3K tokens from 187 to
/// 75 tokens a second, `evidence/TF-P02-142/amd-waits-20261225.md`). The dense programs of Gemma 4's sizes and Muse Glimmer
/// and the mixed engine's schedule of Qwen3.8 have that row ([`LONE_CHUNK_CUT`]) on one AMD card. NVIDIA cuts a lone chunk's pass only and runs a packed call whole (its `prefill_rows_cut` cuts a call of one chunk alone), so its call stays capped at what the
/// budget writes, **but for NemoChonk Nano** ([`NVIDIA_NANO_CUT`]) and the hybrid engine on one card
/// ([`NVIDIA_HYBRID_CUT`]), whose calls are cut, **and for Muse Glimmer's dense
/// program on one card** ([`NVIDIA_MUSE_GLIMMER_CUT`]): that row cuts
/// nothing either, it keeps the burst whole beside decoders, so eight clients seated together answer together and the
/// eight-client median client is not stretched by prompts written one after another. Every other decoder of the Apple
/// GPU but NemoChonk Nano has the row of one chunk a call. A call carries at most the backend's seats
/// ([`AMD_PACKED_CUT_SEATS`] on AMD; every run's seat on the Apple GPU). **The Apple GPU's row for the routed stream leads a burst with its shortest prompt** ([`tenta_serving::concurrent::PackedCut::burst_lead`]): under the
/// 4,096-row word eight 1K clients seated at once filled both of the first two calls with eight chunks, so the first
/// answered at 1.29 s against 0.70 s under 2,048 and the median 1.50 s
/// (`evidence/TF-P02-140/apple-qwen4-omlx-series-20261214.md`); the head's prompt now crosses first, alone, and the seven
/// pack as before, a head the word holds ([`tenta_serving::concurrent::PackedCut::burst_lead`] is the word). **AMD's
/// row leads a burst of any length** ([`AMD_BURST_LEAD_TOKENS`]): its two-seat calls carry its first seats to their first
/// tokens only beside decoders, so eight 2K clients seated at once on one R9700, no decoder waiting, rode one call of
/// every seat's chunks and all eight answered at 3.09 s where llama.cpp answered its first at 2.03 s (the scoreboard of
/// 2026-12-15, `evidence/TF-P02-140/raw/amd-scoreboard-20261215/qwen4-35b-a3b/`); the head now crosses first, alone.
/// **NVIDIA's row for Muse Glimmer's dense program on one card** ([`packed_cut`], TF-P02-141): it cuts no packed pass (the
/// row is no cut: the program runs a packed call whole, in passes of the rows its buffers hold); it states one so that
/// beside decoders the host still carries a chunk of every waiting seat (`runs` 8, `seats` 8: the call's eight chunks of
/// 256 rows, `plugin::prefill_call_rows`), none shorter than a whole chunk (`least` 256: a tail chunk takes a pass of
/// its own, the program packs equal chunks alone), and no burst is led (`burst_lead` 0, so `led_whole` is never read).
/// Eight own 1K clients on the GB10: `evidence/TF-P02-141/gb10-muse-glimmer-c8-packing-20261219.md`.
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
pub(crate) const NVIDIA_MUSE_GLIMMER_CUT: tenta_serving::concurrent::PackedCut =
    tenta_serving::concurrent::PackedCut {
        runs: 8,
        least: 256,
        seats: 8,
        burst_lead: 0,
        led_whole: 0,
    };

/// **NVIDIA's row for NemoChonk Nano** on one card ([`span_rules`] has a span's calls): a pass takes rows of any seats and lengths,
/// and a call beside decoders stops at a layer's end. Every seat of a call that may stop walks a copy of its recurrent
/// state, and four copies are kept, 32 MB each. A burst is led by its shortest prompt, and its calls are cut beside the
/// lead, so no reader waits for one (the owner's bar of 2026-12-23; the served cells:
/// `evidence/TF-P02-142/nvidia-seats-20261223.md`).
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
pub(crate) const NVIDIA_NANO_CUT: tenta_serving::concurrent::PackedCut =
    tenta_serving::concurrent::PackedCut {
        runs: 4,
        least: 1,
        seats: 4,
        burst_lead: tenta_backend_nvidia::plugin::NANO_BLOCK_ROWS,
        led_whole: 0,
    };

/// **NVIDIA's row for its hybrid engine** (Qwen3.5 and Qwen3.8) on one card: a call beside decoders stops at a layer's end,
/// every seat of it walking a copy of its recurrent record, and the engine keeps four of them. A burst is led by a prompt
/// of one chunk, its calls cut beside the lead.
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
pub(crate) const NVIDIA_HYBRID_CUT: tenta_serving::concurrent::PackedCut =
    tenta_serving::concurrent::PackedCut {
        runs: 4,
        least: 1,
        seats: 4,
        burst_lead: 1_024,
        led_whole: 0,
    };

/// **AMD's row for NemoChonk Nano's pair**: a pass takes the rows of any seats and lengths, and a call beside decoders
/// stops at a layer's end. Every seat of such a call walks a copy of its recurrent state, and the engine keeps
/// `NANO_CUT_RUNS` of them, 32 MB each, so a call beside decoders carries that many seats. A burst is led by its shortest
/// prompt where one pass holds it. So served, the clients that decoded beside a prompt of 29,217 tokens waited 99 ms at
/// the longest when they were 8, and 122 when they were 31 (`evidence/TF-P02-142/amd-seats-20261224.md`).
pub(crate) const AMD_NANO_CUT: tenta_serving::concurrent::PackedCut =
    tenta_serving::concurrent::PackedCut {
        runs: tenta_backend_amd::plugin::NANO_CUT_RUNS,
        least: 1,
        seats: tenta_backend_amd::plugin::NANO_CUT_RUNS,
        burst_lead: tenta_backend_amd::plugin::NANO_BLOCK_ROWS,
        led_whole: 0,
    };

/// **The row of an engine that stops a pass of one chunk at a layer's end and no packed pass** ([`packed_cut`]): a call beside
/// decoders carries one chunk, of a prompt of any length, and is offered what the gap leaves. Every decoder of the Apple GPU
/// but the routed stream and NemoChonk Nano; and on one AMD card the dense programs of Gemma 4's sizes and Muse Glimmer and
/// the mixed engine's schedule of Qwen3.8. Without it a prompt under
/// [`tenta_serving::concurrent::CUT_PROMPT_PAST`] was never cut: eight readers of the 31B waited 780 ms on the Apple GPU in a
/// burst of 1K prompts (`evidence/TF-P02-142/apple-waits-20261225.md`).
pub(crate) const LONE_CHUNK_CUT: tenta_serving::concurrent::PackedCut =
    tenta_serving::concurrent::PackedCut {
        runs: 1,
        least: 1,
        seats: 1,
        burst_lead: 0,
        led_whole: 0,
    };

pub(crate) fn packed_cut(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    (chunk, offered): (usize, usize),
    cards: u32,
) -> Option<tenta_serving::concurrent::PackedCut> {
    match backend {
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu if shape.stream.stream_present == 1 => {
            tenta_backend_apple_gpu::capability::packed_cut_runs(chunk as u64, offered as u64).map(
                |(runs, least)| tenta_serving::concurrent::PackedCut {
                    runs,
                    least,
                    seats: runs,
                    // the head the call's rows hold (the word)
                    burst_lead: offered,
                    // the burst's calls stop beside the lead as beside any reader: whole, they kept it waiting 877 ms
                    led_whole: 0,
                },
            )
        }
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu if shape.gdp[0] == 0 => Some(LONE_CHUNK_CUT),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu if shape.gdp[0] != 0 && offered > 0 => {
            let chunks = tenta_backend_apple_gpu::capability::NANO_CUT_CHUNKS;
            Some(tenta_serving::concurrent::PackedCut {
                runs: chunks,
                least: 1,
                seats: chunks,
                burst_lead: 0,
                led_whole: 0,
            })
        }
        Backend::Amd if shape.gdp[0] != 0 => Some(AMD_NANO_CUT),
        Backend::Amd
            if cards <= 1
                && (shape.kv_layout.layout_present == 1
                    || (shape.recurrence_present == 1 && shape.stream.stream_present == 0)) =>
        {
            Some(LONE_CHUNK_CUT)
        }
        Backend::Amd if shape.stream.stream_present == 1 && chunk > 0 && cards <= 1 => {
            // (the smallest card present: the engine's pass is halved with its card)
            let card_total = tenta_backend_amd::discovery::Device::present()
                .into_iter()
                .filter_map(tenta_backend_amd::discovery::card_memory_bytes)
                .min();
            tenta_backend_amd::plugin::capability::packed_cut_runs(
                shape,
                (chunk, offered),
                card_total,
            )
            .map(|runs| tenta_serving::concurrent::PackedCut {
                runs,
                least: 2,
                seats: AMD_PACKED_CUT_SEATS.min(runs),
                burst_lead: AMD_BURST_LEAD_TOKENS,
                // (whole, a burst's calls kept its lead waiting 792 ms)
                led_whole: 0,
            })
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia if shape.gdp != [0; 4] => Some(NVIDIA_NANO_CUT),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia if cards <= 1 && nvidia_hybrid(shape) => Some(NVIDIA_HYBRID_CUT),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia
            if cards <= 1 && tenta_backend_nvidia::plugin::packs_rewinding_prompts(shape) =>
        {
            Some(NVIDIA_MUSE_GLIMMER_CUT)
        }
        _ => {
            let _ = (shape, chunk, offered, cards);
            None
        }
    }
}

/// **What a prompt of NemoChonk Nano gets of a decode round beside decoders, in percent, by target**
/// ([`tenta_serving::concurrent::BackendRules::cut_share_percent`]), on one card. The owner chose 85 for the GB10 on
/// 2026-12-24: its memory binds a round of 32 rows to 95 ms and more, so the gap of 125 ms leaves a prompt nothing but its
/// share, and at 60 a prompt of 30K beside 31 decoders ended 8 s behind llama-server's
/// (`evidence/TF-P02-142/nvidia-seats-20261223.md`).
const NANO_CUT_SHARE_BY_TARGET: &[(&str, &str, u32)] = &[("nvidia", "sm121a", 85)];

/// The row of [`NANO_CUT_SHARE_BY_TARGET`] for this card, and [`tenta_serving::concurrent::CUT_SHARE_PERCENT`] for every
/// other card, model and span.
fn cut_share_percent(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    cards: u32,
    compute_capability: Option<(u32, u32)>,
) -> u32 {
    let target = nano_card(backend, shape, cards, compute_capability);
    let row = NANO_CUT_SHARE_BY_TARGET
        .iter()
        .find(|(word, listed, _)| target == Some((*word, *listed)));
    row.map_or(tenta_serving::concurrent::CUT_SHARE_PERCENT, |row| row.2)
}

/// The words that a run may be offered, widest first, and how long its segment is while nobody decodes.
type RunRow = (&'static [usize], std::time::Duration);

/// **The words of a lone prompt's run of NemoChonk Nano that stands between its segments, and how long a segment is while
/// nobody decodes, by target** ([`tenta_serving::concurrent::BackendRules::run_segment`]), on one card. A pass reads nearly
/// every expert whatever its rows, so the GB10 runs the blocks of a run side by side (`plugin::NANO_RUN_WORDS`, widest first;
/// the start offers the widest whose scratch leaves the pool a whole window), and so does the Apple GPU, which borrows that scratch
/// from the pool for the run and offers no word for it (`plugin::NANO_JOINED_BLOCKS`). A prompt
/// that arrives behind the run waits for one segment, where it waited for a pass of 2,048 rows, about 0.6 s
/// (ADR-0013 amendment of 2026-12-25 on a run held between its layers).
const NANO_RUN_BY_TARGET: &[(&str, &str, RunRow)] = &[
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    (
        "nvidia",
        "sm121a",
        (
            &tenta_backend_nvidia::plugin::NANO_RUN_WORDS,
            std::time::Duration::from_millis(250),
        ),
    ),
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    (
        "apple-gpu",
        "metal",
        (
            &tenta_backend_apple_gpu::plugin::NANO_PROMPT_WORDS,
            std::time::Duration::from_millis(250),
        ),
    ),
];

/// **The cards that hold a second copy of NemoChonk Nano's dense `Q8_0` projections for its prompts**, one scale for 128
/// columns, by backend and target (ADR-0050 amendment of 2026-12-26 on one scale a span): the products that a prompt block of
/// the GB10 is bound by arithmetic in. A row lands with its kernels, after they held the amendment's guard.
const NANO_SPAN_COPY_TARGETS: &[(&str, &str)] = &[("nvidia", "sm121a")];

/// Whether a load of NemoChonk Nano alone on one card of `backend` holds the copy of [`NANO_SPAN_COPY_TARGETS`].
pub(crate) fn nano_copies_spans(backend: Backend, classes: &[tenta_serving::ModelClass]) -> bool {
    let one = classes.len() == 1 && nano_alone(classes);
    let target = one.then(|| backend_target(backend)).flatten();
    target.is_some_and(|target| NANO_SPAN_COPY_TARGETS.contains(&(backend.as_str(), target)))
}

/// The row of [`NANO_RUN_BY_TARGET`] for this card; `None` for every other card, model and span, whose runs are written
/// whole.
fn run_segment(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    cards: u32,
    compute_capability: Option<(u32, u32)>,
) -> Option<RunRow> {
    let target = nano_card(backend, shape, cards, compute_capability)?;
    let mut rows = NANO_RUN_BY_TARGET.iter();
    rows.find(|(word, listed, _)| target == (*word, *listed))
        .map(|row| row.2)
}

/// The words that a lone prompt's run of a model of `shape` may be offered on this machine's one card, widest first, where it
/// may stand between segments ([`run_segment`]); none elsewhere.
pub(crate) fn run_words(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
) -> &'static [usize] {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend.is_nvidia() && shape.gdp != [0; 4] {
        return run_segment(backend, shape, 1, nvidia_compute_capability())
            .map_or(&[], |(words, _)| words);
    }
    let _ = (backend, shape);
    &[]
}

/// **The one card that serves NemoChonk Nano**, an NVIDIA one or the Apple GPU, as the tables by target name it; `None` for
/// a span, another backend or another model.
fn nano_card(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    cards: u32,
    compute_capability: Option<(u32, u32)>,
) -> Option<(&'static str, &'static str)> {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend.is_nvidia() && cards <= 1 && shape.gdp != [0; 4] {
        return compute_capability
            .and_then(tenta_backend_nvidia::kernel::Target::of_capability)
            .map(|target| ("nvidia", target.key()));
    }
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if backend.is_apple_gpu() && shape.gdp != [0; 4] {
        return Some(("apple-gpu", "metal"));
    }
    let _ = (backend, shape, cards, compute_capability);
    None
}

/// **Where the prompts of NemoChonk Nano leave the next decode round the time of its new rows**
/// ([`tenta_serving::concurrent::BackendRules::leaves_room_for_rows`]): on one GB10, where a round of 17 rows takes 16 ms longer
/// than one of 13 and clients waited past the gap of 125 ms for it (`evidence/TF-P02-142/rounds-that-grow-20261224.md`), and on the Apple
/// GPU, where every row takes 1.6 ms more (43 ms with 17, 61 with 32) and a pass can end several prompts
/// (`evidence/TF-P02-142/apple-client-wait-20261227.md`). On two R9700s a round grows by 2 ms at most, and a span over several NVIDIA cards has a gap of its own.
fn leaves_room_for_rows(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    cards: u32,
    compute_capability: Option<(u32, u32)>,
) -> bool {
    let one_card = nano_card(backend, shape, cards, compute_capability);
    one_card == Some(("nvidia", "sm121a")) || backend.is_apple_gpu() && shape.gdp != [0; 4]
}

/// **Whether a prompt's calls go on in a gap past their slice's hold** ([`tenta_serving::concurrent::BackendRules::share_outlasts_hold`]):
/// everywhere but on the Apple GPU. One GB10 needs it, whose passes run longer than the hold. On the M5 Max rounds are short against a
/// gap of 250 ms: there it ended a prompt of 29,217 tokens 1 to 2 % sooner beside 8 and 31 writers of NemoChonk Nano, who
/// decoded 9 and 6 % slower (2026-12-24, `evidence/TF-P02-142/nvidia-seats-20261223.md`, section 8).
const fn share_outlasts_hold(backend: Backend) -> bool {
    !backend.is_apple_gpu()
}

/// **The longest a decode round waits behind prompt calls while decoders wait, by backend** (ADR-0062 amendment of
/// 2026-12-05; [`tenta_serving::concurrent::BackendRules::decode_gap`]): the smallest gap that holds a 120K prompt's
/// first token within 5 % of a whole-slice start beside eight decoders. NVIDIA's row is measured: Gemma 4 E2B on one
/// RTX 3090 over HTTP, +3.8 to +4.4 % at 125 ms where 100 ms crossed 5 % (`evidence/TF-P02-104/nvidia-decode-gap-20261205.md`).
/// **The Apple GPU's row is 250 ms, the owner's ruling of 2026-12-06 over a cell no row holds**: Gemma 4 E4B on the M5 Max
/// over HTTP, where a pause costs the prompt 23 to 47 ms (no mixed rounds there, and the prompt passes' pipeline drains
/// around the round), so 250 ms holds the decoders' gap median under 0.26 s and its longest under 0.5 s at +12.5 to
/// +19.2 % of the prompt's first token (`evidence/TF-P02-104/apple-decode-gap-20261206.md`); it is sized again once a pause costs
/// less. AMD's and the CPU's rows take the same 125 ms and are not yet measured: each is measured by that backend's own
/// session in its own cell.
pub(crate) const fn decode_gap(backend: Backend) -> Option<std::time::Duration> {
    match backend {
        Backend::Amd => Some(std::time::Duration::from_millis(125)),
        Backend::Cpu => Some(std::time::Duration::from_millis(125)),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => Some(std::time::Duration::from_millis(250)),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => Some(std::time::Duration::from_millis(125)),
    }
}

/// **The gap of NemoChonk Nano, by backend**, where it is shorter than the backend's own. On two R9700s a prompt that stops at a
/// layer's end loses next to nothing, so a shorter gap costs it the decode rounds it lets through and no more. Beside 31 writers
/// a prompt of 29,217 tokens was read in 3.68 s at 125 ms, 4.04 at 90 and 4.15 at 85, and the writers got 299, 388 and 422 tok/s
/// meanwhile (`evidence/TF-P02-142/amd-nano-wide-chunk-20261225.md`). On the Apple GPU the 250 ms limit includes the end of
/// the round and delivery to the client. A 246 ms budget exceeded that limit at both 16 and 32 clients. The shorter budget
/// leaves room for both costs (`evidence/TF-P02-142/apple-stream-pauses-20261229.md`).
const NANO_GAPS: &[(&str, std::time::Duration)] = &[
    ("amd", std::time::Duration::from_millis(90)),
    ("apple-gpu", std::time::Duration::from_millis(222)),
];

/// The gap a model of `shape` is served with: its row of [`NANO_GAPS`], or its backend's ([`decode_gap`]).
fn served_gap(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
) -> Option<std::time::Duration> {
    let mut rows = NANO_GAPS.iter().filter(|_| shape.gdp != [0; 4]);
    let own = rows.find(|row| row.0 == backend.as_str());
    own.map(|row| row.1).or_else(|| decode_gap(backend))
}

/// **How a lone prompt's short last chunk is balanced, by backend and engine**
/// ([`tenta_serving::concurrent::BackendRules::tail_balance`], ADR-0055 amendment of 2026-12-15). One row, measured:
/// NVIDIA's hybrid engine on one GB10 (sm_121a), no routed stream, whose 1,024-row prompt pass costs 0.37 ms a row and
/// whose pass of 1 to 40 rows costs about 0.09 s, the weights' read: 243 rows, written 240 (Qwen3.8 27B NVFP4 over
/// HTTP, a 2,086-token prompt's first token 0.87 s where 2,041 to 2,046 answer 0.77 s;
/// `evidence/TF-P02-104/gb10-qwen38-27b-nvfp4-prompt-levers-20261215.md`, section 7). Its rows hold the same bits under
/// any cut on the 256-position grid, a seat restored at any grid point included (the card test
/// `a_hybrid_prompt_balanced_at_its_tail_answers_every_grid_cut_and_restore_alike`). Every other backend and engine:
/// none until its own lone-tail sweep and cut test (the 3090, AMD and the Apple GPU owe them,
/// `evidence/PERF-EXCHANGE/README.md`).
pub(crate) fn tail_balance(
    backend: Backend,
    facts: &PassFacts<'_>,
    compute_capability: Option<(u32, u32)>,
) -> Option<tenta_serving::concurrent::TailBalance> {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    let nvidia = matches!(backend, Backend::Nvidia);
    #[cfg(not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))))]
    let nvidia = {
        let _ = backend;
        false
    };
    (nvidia
        && !facts.seats_rewind
        && facts.cards == 1
        && facts.shape.stream.stream_present == 0
        && compute_capability == Some((12, 1)))
    .then_some(tenta_serving::concurrent::TailBalance {
        floor_rows: 240,
        grid: 256,
    })
}

/// **The pass cost row [`compose_pass_rules`] hands the planner** (the coordinator's ruling after S6-1d: one source, no
/// twins): the backend's [`pass_cost`] over the model's tensor group for its prompt and step parts and its call, and its
/// verify part read over the attached drafter's devices by the drafter's kind: beside a DSpine drafter the DSpine round's
/// cost of [`pass_cost`] (its fixed part holds the drafter's work), beside a DFlash 2 drafter its own
/// ([`dflash_verify_cost`], 2026-12-19; where a backend states none the table's width stands at every length), and a
/// plain DFlash drafter or a model with no drafter reads none, as before. `None` where no part is left.
fn card_pass_cost(
    backend: Backend,
    facts: &PassFacts<'_>,
    compute_capability: Option<(u32, u32)>,
) -> Option<tenta_serving::execute::PassCostRow> {
    let ranks = usize::try_from(facts.cards).unwrap_or(1).max(1);
    let verify = match facts.drafter_table {
        DrafterTable::DSpine { devices } => {
            pass_cost(backend, devices, compute_capability).and_then(|row| row.verify)
        }
        DrafterTable::DFlash { devices } => {
            dflash_verify_cost(backend, devices, facts.shape, compute_capability)
        }
        DrafterTable::DFlashBlock | DrafterTable::PassAToken | DrafterTable::None => None,
    };
    let row = tenta_serving::execute::PassCostRow {
        verify,
        ..pass_cost(backend, ranks, compute_capability)
            .unwrap_or(tenta_serving::execute::PassCostRow::NOTHING)
    };
    row.states_anything().then_some(row)
}

/// **Whether `backend` runs a drafter of `kind`**, answered before anything is fetched or read:
/// AMD runs DFlash and DSpine drafters, the Apple GPU backend runs MTP heads, DFlash drafters (DFlash 2's
/// candidate selector included) and, since TF-P02-104 slice A4, DSpine drafters, the CPU backend none.
pub(crate) const fn runs_drafter_kind(
    backend: Backend,
    kind: tenta_serving::dflash::DrafterKind,
) -> bool {
    use tenta_serving::dflash::DrafterKind;
    match (backend, kind) {
        (Backend::Amd, DrafterKind::DFlash) => true,
        (Backend::Amd, DrafterKind::DSpine) => true,
        // NemoChonk Nano's own head alone ([`drafts_for_target`])
        (Backend::Amd, DrafterKind::Mtp) => true,
        (Backend::Cpu, _) => false,
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (Backend::AppleGpu, DrafterKind::Mtp | DrafterKind::DFlash | DrafterKind::DSpine) => true,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (Backend::Nvidia, DrafterKind::DFlash | DrafterKind::Mtp) => true,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (Backend::Nvidia, DrafterKind::DSpine) => false,
    }
}

/// **Whether `backend`'s drafter of `kind` drafts for a file of the resident kind `target`**: it runs the kind
/// ([`runs_drafter_kind`]), and AMD's DSpine drafter reads the target's head rows through a rerank
/// program of the head's encoding, so only a target whose resident profile keeps its head in one of
/// those encodings takes it (`tenta_backend_amd::plugin::capability::dspine_drafts_over`: the MXFP4
/// W4A4 export's resident BF16 head and the frozen Q4_K_M's `Q6_K` head; before `Q6Rerank` the
/// Q4_K_M's attach was refused, window a49-dsone). **NemoChonk Nano's own head drafts on every GPU backend** (ADR-0016
/// amendment of 2026-12-24), and it is the only head AMD and NVIDIA run: until a backend's engine runs it a start
/// fetches and plans nothing for it. Every other backend and kind drafts for every file its catalogue entry names.
pub(crate) fn drafts_for_target(
    backend: Backend,
    kind: tenta_serving::dflash::DrafterKind,
    target: tenta_serving::ResidentProfileKind,
) -> bool {
    use tenta_serving::dflash::DrafterKind;
    runs_drafter_kind(backend, kind)
        && match (backend, kind) {
            (Backend::Amd, DrafterKind::DSpine) => {
                tenta_backend_amd::plugin::capability::dspine_drafts_over(target)
            }
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            (Backend::AppleGpu, DrafterKind::Mtp) => true,
            // (the Nano engine's head alone: no NVIDIA engine runs the head Qwen 3.8's release carries)
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            (Backend::Nvidia, DrafterKind::Mtp) => {
                target == tenta_serving::ResidentProfileKind::NemoChonkNano
            }
            (Backend::Amd, DrafterKind::Mtp) => {
                target == tenta_serving::ResidentProfileKind::NemoChonkNano
            }
            (_, DrafterKind::Mtp) => target != tenta_serving::ResidentProfileKind::NemoChonkNano,
            _ => true,
        }
}

/// **Why `backend` drafts with no DSpine drafter for the served file `targets` holds**, where it runs DSpine
/// and the catalogue's DSpine entry drafts for the file but the drafter cannot read its head
/// ([`drafts_for_target`]); `None` otherwise. The start line prints it, so the choice of DFlash 2 is named.
pub(crate) fn dspine_passed_over(
    backend: Backend,
    targets: &[tenta_serving::dflash::DraftTarget],
) -> Option<&'static str> {
    use tenta_serving::dflash::{CATALOGUE, DrafterKind, SERVING_DSPINE, drafter_by_id};
    let named = drafter_by_id(CATALOGUE, SERVING_DSPINE)
        .is_some_and(|entry| targets.iter().any(|target| entry.drafts_for(target)));
    (named
        && runs_drafter_kind(backend, DrafterKind::DSpine)
        && !targets
            .iter()
            .all(|target| drafts_for_target(backend, DrafterKind::DSpine, target.class.kind)))
    .then_some(
        "the-dspine-drafter-reads-a-bf16-or-q6_k-head-and-this-file-keeps-its-head-otherwise",
    )
}

/// **The exact prompt pass a composition of `backend` cuts wider than 256 rows**, or `None`. Two
/// compositions of NVIDIA cut the backend's longest pass (1,024 rows, the same bits as 256):
///
/// - a **tensor group with its prefix cache off, or whose ranks keep the snapshots inside a pass and no drafter attaches**
///   ([`group_interior_snapshots`]: a hit stays on the cache's 256 grid): the pass reads every rank's weights once (four
///   3090s, 32 clients of 512-token prompts: 522.2 -> 564.1 output tok/s, first token p50 4.43 ->
///   3.84 s). With the cache on and no snapshots inside the pass the chunk grid is the cache's: at 1,024 a prompt shorter
///   than 1,024 tokens never hits (32 clients sharing a 600-token prefix: 32 of 33 hits and 835.4 tok/s at 256,
///   none and 488.3 at 1,024), so a group without them keeps 256.
/// - **one big card serving hybrid models alone** (`single_wide_hybrid`), cache on or off: the
///   hybrid engine snapshots its recurrent state at every 256-row boundary inside a 1,024-row single-seat pass (ABI 34 in-pass flag), so the cache
///   keeps its 256 grid and its hits (GB10, Qwen 27B MXFP4: prefill 8k 2,071 -> 2,813 tok/s, 32k
///   1,792 -> 2,313; 32 clients sharing 75 % of a 4,096-token prompt 198.9 -> 206.7 output tok/s,
///   23 of 32 hits and 47,104 reused tokens both ways).
///
/// AMD, Metal, the CPU, a small card and a dense model keep 256 here; Gemma 4 on one card cuts its own
/// ([`nvidia_gemma4_pass`]).
pub(crate) const fn wide_exact_pass(
    backend: Backend,
    tensor_group: bool,
    prefix_cache: bool,
    single_wide_hybrid: bool,
    group_interior: bool,
) -> Option<usize> {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if matches!(backend, Backend::Nvidia)
        && ((tensor_group && (!prefix_cache || group_interior))
            || (!tensor_group && single_wide_hybrid))
    {
        return Some(tenta_backend_nvidia::plugin::NVIDIA_LONGEST_PROMPT_PASS as usize);
    }
    let _ = (
        backend,
        tensor_group,
        prefix_cache,
        single_wide_hybrid,
        group_interior,
    );
    None
}

/// **Whether a tensor group's ranks keep the snapshots inside a wide prompt pass** (`Engine`'s interior staging, one share a rank), so a
/// 1,024-row chunk keeps the prefix cache's 256 grid: the NVIDIA backend, and no drafter that would attach whose context a
/// snapshot carries (`drafter`; a hybrid group with a drafter answers a miss for a boundary inside a pass). Gemma 4's
/// drafter is not one: a dense model keeps no snapshot, and its drafter's context starts where a hit leaves its seat.
pub(crate) fn group_interior_snapshots(backend: Backend, drafter: bool) -> bool {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if matches!(backend, Backend::Nvidia) {
        return !drafter;
    }
    let _ = (backend, drafter);
    false
}

/// **The exact prompt pass a process that serves only dense `qwen3` encoders cuts on AMD**: 1,024 rows
/// (TF-P02-104). An embedding or rerank request is one input read whole; at 256 rows a 565-token jina
/// request ran as three passes that each read every weight, and at 1,024 it is one (21.1 -> 15.4 ms on the
/// R9700, 8 input sizes from 13 to 1,605 tokens bit-identical to the 256-row pass). No prefix cache is
/// involved (an encoder publishes none), so the pass does not move a cache grid.
pub(crate) fn wide_encoder_pass(
    backend: Backend,
    classes: &[tenta_serving::ModelClass],
) -> Option<usize> {
    (matches!(backend, Backend::Amd)
        && !classes.is_empty()
        && classes
            .iter()
            .all(|class| class.family == tenta_serving::ModelFamily::Qwen3Dense))
    .then_some(1_024)
}

/// **The exact prompt pass an Apple GPU process cuts for the classes whose pass width is shown not to change a
/// bit** (printed `pass_rule=apple-tested-pass`): 512 rows (the backend's longest pass) where every served model is of a
/// class the permanent equality test covers (`APPLE_512_PASS_TESTED`, listed below on an Apple build; a class is its
/// family, kind, bulk encoding and shape, ADR-0070, so a fine-tune or a renamed copy of a tested release is tested). A prompt of 503
/// tokens is one pass instead of two and each pass reads every weight once: Bielik 7B on the M5 Max, 503
/// tokens 189 -> 176 ms to the first token, 1,883 tokens 762 -> 696 ms, 32 clients 2,338 -> 2,475 prompt tok/s
/// (`evidence/TF-P02-104/apple-prompt-pass-512-20261106.md`). The prefix cache does not move the rule: the
/// backend declares its own reuse grid (128 rows, whole blocks dividing the pass), so a prefix shorter than 512
/// tokens still hits, and a hit answers the bytes of a cold run (`c1776af8b`). The 11B Bielik joined on its own
/// tests (`real_model_tests::bielik_11b_*`: the pass cuts, the chunk widths, two seats against alone) and its
/// served prefill, rested, 8K 5.54 -> 5.18 s and 32K 33.9 -> 31.5 s to the first token
/// (`evidence/TF-P02-104/apple-prompt-pass-512-20261124.md`). A family without its permanent equality test
/// (`real_model_tests::bielik_7b_a_prompt_gives_the_same_rows_cut_in_passes_of_256_or_512` and its 11B twin) keeps
/// 256: the FP8 prompt mode and every other quantization mix until their own test passes. A hybrid identity needs
/// more: its pass cuts (`*_a_prompt_cut_in_passes_of_256_or_512_gives_the_same_rows`, rows and the recurrent state
/// the continuations read) and its standing cut held at 512 (`hybrid::STANDING_CUT_TESTED`'s row), so a repeat still
/// attaches at its last 16 point. The Qwen3.5 4B joined on both, 8K 2.24 -> 2.09 s and 32K 10.99 -> 9.91 s to the
/// first token (`evidence/TF-P02-104/apple-hybrid-prompt-pass-512-20261124.md`), and the Qwen3.8 27B MXFP4 on both,
/// 8K -3.0 % and 32K -2.4 %. The stock Qwen3.8 27B joined once its prompt attention was cut at the device's bound
/// (`kv_stream::prompt_attention_pieces`; a streamed run's prompt attention is not cut): its tests passed, rested 2K
/// -0.7 %, 8K -1.7 %, 32K -0.9 % against 256
/// (`evidence/TF-P02-104/apple-prompt-attention-pieces-20261125.md`). The Qwen 3.6 NVFP4, which lost its cells uncut
/// (+12.2 % at 32K), joined on its own tests and the cut: 2K -2.0 %, 8K -2.6 %, 32K -4.0 % against 256. Gemma 4 E2B
/// joined on its engine's tests (`gemma4_engine_tests::a_gemma4_rows_bits_do_not_depend_on_where_the_passes_are_cut`:
/// passes of 512, of 64, and 320 then 512; `a_gemma4_rows_bits_do_not_depend_on_the_pass`), its attention walked in pieces of 256 rows
/// (`GEMMA4_PROMPT_ATTENTION_ROWS`): served cold, sustained, 2K 0.121-0.126 -> 0.105-0.108 s, 8K 0.463-0.564 -> 0.401-0.408 s,
/// 32K 2.74-3.48 -> 2.50 s, 120K level within the rounds' spread (`evidence/TF-P02-104/apple-gemma4-prompt-pass-512-20261204.md`).
/// Gemma 4 31B joined on its own tests (`a_31b_rows_bits_do_not_depend_on_where_the_passes_are_cut`,
/// `a_31b_rows_bits_do_not_depend_on_the_pass`): served cold, rested, 2K 2.938 -> 2.895 s, 8K 14.332 -> 14.170 s, 32K
/// 65.045 -> 64.256 s (`evidence/TF-P02-104/apple-gemma4-31b-prefill-20261206.md`). Its MLX 4-bit and 8-bit releases
/// joined on the same tests over their affine products (`a_31b_4bit_release_rows_bits_do_not_depend_on_the_pass` and
/// `..._on_where_the_passes_are_cut`, and the 8-bit's; `evidence/TF-P02-104/apple-gemma4-mlx-decode-20261207.md`).
/// Qwen4-35B-A3B's MLX release joined on its Stream program's test (`qwen4_35b_a3b_a_prompt_cut_in_passes_of_256_or_512_*`):
/// served cold, rested, 2K 1.11 -> 0.95 s, 8K 3.42 -> 2.75 s, 32K 16.58 -> 13.33 s with its decode attention's 32 walkers
/// (`evidence/TF-P02-140/apple-served-gap-20261210.md`).
pub(crate) fn apple_tested_pass(
    backend: Backend,
    classes: &[tenta_serving::ModelClass],
) -> Option<usize> {
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if matches!(backend, Backend::AppleGpu)
        && !classes.is_empty()
        && classes
            .iter()
            .all(|class| APPLE_512_PASS_TESTED.contains(&class.layout))
    {
        return Some(APPLE_WIDE_PASS);
    }
    let _ = (backend, classes);
    None
}

/// **The widest prompt word an Apple GPU process offers a seat of a class whose wide and packed passes are shown not to
/// change a bit** (`prompt-pass` `parameters[2]`, ADR-0050 amendment of 2026-12-08; the coordinator's series of
/// 2026-12-10): the Stream program's scratch is cut at the word, a lone prompt's chunk run is walked in passes of it and
/// several waiting seats' prompt chunks are packed into one pass of up to it, each row the bits of its seat's own
/// 512-row passes (`stream_engine_tests::qwen4_35b_a3b_rows_bits_do_not_depend_on_the_wide_pass` and
/// `qwen4_35b_a3b_packed_prompt_rows_are_each_seats_own`). One model on one card under the 512-row pass only: the packed
/// call's rows are the Apple GPU's echo of the word ([`crate::precision::ServedMixedPlan::offered_word`]), so an Apple
/// engine that does not take it packs nothing, and another backend's word in the same parameter (NVIDIA's ring words)
/// packs nothing either.
pub(crate) fn apple_wide_pass_word(
    backend: Backend,
    one_card: bool,
    classes: &[tenta_serving::ModelClass],
    pass: usize,
) -> Option<usize> {
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if matches!(backend, Backend::AppleGpu)
        && one_card
        && pass == APPLE_WIDE_PASS
        && let [class] = classes
    {
        return APPLE_WIDE_PASS_WORDS
            .iter()
            .find(|(layout, _)| *layout == class.layout)
            .map(|(_, word)| *word);
    }
    let _ = (backend, one_card, classes, pass);
    None
}

/// **The layouts [`apple_wide_pass_word`] offers a word, and the word**: 4,096 rows for Qwen4-35B-A3B since the
/// series of 2026-12-13 (ADR-0050 amendment of 2026-12-13): eight clients' own 1K prompts pack into two passes where
/// they took four, 268.6 against 255 t/s over the wall and the last first token 1.54 against 1.78 s, a lone prompt
/// level from 2K to 64K (HTTP, rested, alternated; `evidence/TF-P02-140/apple-qwen4-omlx-series-20261214.md`). The
/// first of the eight leads the burst (the row's `burst_lead`, 0.22 s where it waited 1.29 s for the pass the others
/// ride). Its rows' bits are
/// those of passes of 512 (`stream_engine_tests::qwen4_35b_a3b_rows_bits_do_not_depend_on_the_wide_pass`, the packed
/// tests under `SERVED_WORD`).
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
const APPLE_WIDE_PASS_WORDS: &[([u8; 32], usize)] = &[
    // Qwen4-35B-A3B, the MLX release `oQ4e-mtp` on the Stream program
    (
        layout("7718c3496ae14456a78ccf59b42641c28a38b437cb29f31ecb9ad7782564af55"),
        4_096,
    ),
];

/// **The exact prompt pass of Gemma 4's program on one NVIDIA card** (printed `pass_rule=gemma4-wide-pass`): the
/// backend's longest pass (1,024 rows) for a model of Gemma 4's text family, served on one card
/// (`one_card`: no span, no member). `classes` is the one model's own (a server of several models resolves each
/// model's precision and pass over its own class, `configure_precision`), so the pass is the model's whatever it is
/// served beside. A row's bits do not depend on the pass that holds it or where in the pass it lies (`gemma4_step`:
/// `a_rows_bits_do_not_depend_on_the_pass`, `a_rows_bits_do_not_depend_on_where_the_passes_are_cut`), so each pass
/// reads every weight once for four times the rows and the products run on taller tiles: on the 3090, served cold, 2K
/// 0.1126 -> 0.0960 s, 8K 0.4504 -> 0.3853 s, 32K 2.1402 -> 1.8677 s to the first token, the texts the same and the
/// decode unchanged (`evidence/TF-P02-104/nvidia-gemma4-prompt-pass-20261203.md`). The backend states the engine's cut
/// grid (256 rows) as this model's reuse grid and least chunk, so a shared prefix still ends on 256, a prompt shorter
/// than 1,024 tokens still hits, and a request is promised its prompt and 256 positions of padding as before.
pub(crate) fn nvidia_gemma4_pass(
    backend: Backend,
    one_card: bool,
    classes: &[tenta_serving::ModelClass],
) -> Option<usize> {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if matches!(backend, Backend::Nvidia)
        && one_card
        && matches!(classes, [class] if class.family == tenta_serving::ModelFamily::Gemma4Text)
    {
        return Some(tenta_backend_nvidia::plugin::NVIDIA_LONGEST_PROMPT_PASS as usize);
    }
    let _ = (backend, one_card, classes);
    None
}

/// **How a prompt of NemoChonk Nano is cut on a backend** ([`nano_cut`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NanoCut {
    /// The rows of a chunk (printed `pass_rule=nano-wide-pass`), or none where the exact path's stand.
    pub(crate) chunk: Option<usize>,
    /// The widest word a seat is offered over that chunk, or none.
    pub(crate) word: Option<usize>,
}

/// **The one rule of how a prompt of NemoChonk Nano is cut**, for a process that serves the model alone, on one card
/// (`one_card`) or several. A lone prompt fills the engine's blocks with a run of chunks. Beside decoders a call takes one
/// chunk of a seat, so a narrow chunk is a narrow block there: 1,024 rows cost 14 % more a token than 2,048 on the GB10
/// (`evidence/TF-P02-142/nvidia-seats-20261223.md`), and 256 cost 80 % more on two R9700s
/// (`evidence/TF-P02-142/amd-nano-wide-chunk-20261225.md`). Beside decoders a pass stops at a layer's end, no cached prefix
/// ends a chunk, and a row's bits do not depend on the block that holds it.
///
/// - NVIDIA: the engine's whole block on one card, and 1,024 rows on a span, whose calls carry several blocks.
/// - AMD: the pair's whole block where the prompt runs on the matrix units. The exact products have no wide block, and no
///   pass of theirs stops at a layer's end.
/// - The Apple GPU: a word of the longest pass for GGUF's Q8 or the original release's FP16
///   matrix products. Admission checks that the requested plan matches the source
///   (`real_model_tests::nemochonk_nano_mxfp4_prompts_on_the_matrix_units_have_one_rows_bits`).
pub(crate) fn nano_cut(
    backend: Backend,
    one_card: bool,
    prompt: crate::precision::Prompt,
    classes: &[tenta_serving::ModelClass],
) -> NanoCut {
    use crate::precision::Prompt;

    let _ = one_card;
    if !matches!(classes, [class] if class.family == tenta_serving::ModelFamily::NemoChonkNano) {
        return NanoCut::default();
    }
    match backend {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => NanoCut {
            chunk: Some(if one_card {
                tenta_backend_nvidia::plugin::NANO_BLOCK_ROWS
            } else {
                tenta_backend_nvidia::plugin::NVIDIA_LONGEST_PROMPT_PASS as usize
            }),
            word: None,
        },
        Backend::Amd if prompt == Prompt::Q8 => NanoCut {
            chunk: Some(tenta_backend_amd::plugin::NANO_BLOCK_ROWS),
            word: None,
        },
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu if matches!(prompt, Prompt::Q8 | Prompt::Fp16) => NanoCut {
            chunk: None,
            word: Some(tenta_backend_apple_gpu::capability::NANO_PROMPT_ROWS),
        },
        _ => NanoCut::default(),
    }
}

/// **The least prompt chunk `backend`'s engine states for a model, read before its load** (the seat capacity's
/// `minimum_prefill_chunk` the load answers, by the backend's own rule): NVIDIA's Gemma 4 program cuts a prompt on its
/// 256-row grid with the same bits whatever its pass (`tenta_backend_nvidia::plugin::prompt_cut_grid`), one card or a
/// tensor group alike; zero for every other backend and model, whose chunk is the shape's. The slot count of a counted
/// exception weighs a seat's smallest promise by it, as admission pads an opening by it
/// (`tenta_serving::placement::smallest_promise_blocks`).
pub(crate) fn least_prompt_chunk(backend: Backend, gemma4_text: bool) -> usize {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if matches!(backend, Backend::Nvidia) {
        return tenta_backend_nvidia::plugin::prompt_cut_grid(gemma4_text) as usize;
    }
    let _ = (backend, gemma4_text);
    0
}

/// **The prompt words a one-card Gemma 4 server weighs against its room**, widest first: where [`nvidia_gemma4_pass`]
/// cut this model's pass and the start-up kept it (`pass`), every word of [`tenta_serving::slots::RING_PROMPT_WORDS`] up
/// to it, each a pass whose rows and pool are the widest's bits (`gemma4_step`:
/// `a_rows_bits_and_the_pool_do_not_depend_on_the_prompt_word`, E2B, E4B, the 12B and the 31B on sm_86); the main loop
/// keeps the widest whose pool holds one request of the whole served window beside one seat's rings
/// (`tenta_serving::slots::ring_prompt_word`). Empty wherever the pass is another rule's (AMD's Gemma 4 seats keep their
/// own pass of 256, the Apple GPU its tested 512, a tensor group its wide exact pass), so nothing is weighed there.
pub(crate) fn ring_prompt_words(
    backend: Backend,
    one_card: bool,
    classes: &[tenta_serving::ModelClass],
    pass: usize,
) -> Vec<usize> {
    match nvidia_gemma4_pass(backend, one_card, classes) {
        Some(widest) if widest == pass => tenta_serving::slots::RING_PROMPT_WORDS
            .into_iter()
            .filter(|word| *word <= widest)
            .collect(),
        _ => Vec::new(),
    }
}

/// **The blocks one extent of a pool under one byte budget holds on `backend`'s card**, for blocks of `block_bytes` a row
/// half over a granule of `granule` bytes: NVIDIA backs its pools in whole extents (its own function,
/// `tenta_backend_nvidia::plugin::pool_extent_blocks`), so the host rounds the smallest pool of a model laid out by lanes
/// up to them; one for a backend that backs no extents the host must round to.
pub(crate) fn pool_extent_blocks(backend: Backend, block_bytes: u64, granule: u64) -> u64 {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if matches!(backend, Backend::Nvidia) {
        return tenta_backend_nvidia::plugin::pool_extent_blocks(block_bytes, granule);
    }
    let _ = (backend, block_bytes, granule);
    1
}

/// **The layouts whose default prompt on the Apple GPU is the W8A8 product**: a load of a layout this table lists computes
/// its prompt's products from activations quantised to int8 a 32-column block at a time against the weights' own codes
/// (`i8_block_gemm`, ADR-0050 amendment of 2026-12-07), where nothing was written; a written `--prompt-precision`
/// (`exact` keeps the half product) or `--precision` wins. The row is preferred, never required: a device without the
/// matrix units computes the half product and says so. Lossy to the activations: a row stands beside its oracle report,
/// its texts against exact at 8K and 32K and a served gain.
///
/// **No layout is listed** (the coordinator, 2026-12-07): Gemma 4 31B `Q4_0` holds the oracle bar (worst ratio 0.98 of
/// 2) but serves at parity with the exact prompt (sustained TTFT 13.20 against 13.27 s at 8K, 62.81 against 62.90 s at
/// 32K; `evidence/TF-P02-104/apple-w8a8-block-prompt-20261207.md`), so it stays the operator's `--prompt-precision w8a8`.
pub(crate) fn apple_w8a8_prompt(backend: Backend, classes: &[tenta_serving::ModelClass]) -> bool {
    apple_w8a8_prompt_in(backend, classes, APPLE_W8A8_PROMPT)
}

/// [`apple_w8a8_prompt`] over `table`.
fn apple_w8a8_prompt_in(
    backend: Backend,
    classes: &[tenta_serving::ModelClass],
    table: &[[u8; 32]],
) -> bool {
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if matches!(backend, Backend::AppleGpu)
        && !classes.is_empty()
        && classes.iter().all(|class| table.contains(&class.layout))
    {
        return true;
    }
    let _ = (backend, classes, table);
    false
}

/// **The layouts whose default prompt on the Apple GPU is the bf16 activation road** (ADR-0050 amendment of 2026-12-13,
/// the owner's envelope bar): a load of a layout this table lists asks a PREFERRED `BF16` prompt-activation entry where
/// nothing was written, so the Stream program keeps its prompt pass's activations in bf16 and its recurrent state in
/// `f32`, as oMLX does; a written `--prompt-precision` (`exact` keeps `f32` activations and the half state) or
/// `--precision` wins. A row is listed once its served-cut oracle test holds oMLX's envelope
/// (`stream_engine_tests::qwen4_35b_a3b_answers_the_oracles_tokens_on_the_stream_program`: the most KL, most worst |d| and mean worst |d| over
/// the steps no larger than oMLX's, a pick off the oracle only within a quarter logit of its top), its texts at 8K and
/// 32K and the needle hold, and a served gain is measured.
pub(crate) fn apple_bf16_prompt(backend: Backend, classes: &[tenta_serving::ModelClass]) -> bool {
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if matches!(backend, Backend::AppleGpu)
        && !classes.is_empty()
        && classes
            .iter()
            .all(|class| APPLE_BF16_PROMPT.contains(&class.layout))
    {
        return true;
    }
    let _ = (backend, classes);
    false
}

/// **The layouts [`apple_bf16_prompt`] lists**, a row each, keyed on the whole layout as [`APPLE_512_PASS_TESTED`] is.
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
const APPLE_BF16_PROMPT: &[[u8; 32]] = &[
    // Qwen4-35B-A3B, the MLX release `oQ4e-mtp` on the Stream program
    layout("7718c3496ae14456a78ccf59b42641c28a38b437cb29f31ecb9ad7782564af55"),
];

/// **The layouts [`apple_w8a8_prompt`] lists**, a row each, keyed on the whole layout as [`APPLE_512_PASS_TESTED`] is.
const APPLE_W8A8_PROMPT: &[[u8; 32]] = &[];

/// **The profile kinds whose products run the release's per-token INT8 activations by default** (`token_int8`, the
/// owner's decision of 2026-12-19, ADR-0050 amendment of 2026-12-19): a load whose every model is of a listed kind asks
/// a PREFERRED `INT8` `prompt-activation` and `decode-activation` entry where nothing was written, on every backend: a
/// backend that computes the product (`tenta_quant::token_int8`, admitted plane by plane through
/// `tenta_quant::q4_k_plane_runs`) honours it, any other answers exact. Within a listed kind `INT8` is that road, never the
/// W8A8 prompt product. `--prompt-precision exact` keeps the prompt pass's products exact, `--decode-precision exact` the
/// step's and verify's, `--precision exact` both. The guard (the same amendment): on one device the road's teacher-forced
/// mean NLL over `tenta_reference::muse_glimmer::QUALITY_TEXTS` is at most the exact road's times 1.03, and the exact
/// road's within 0.1 % of the oracle's.
///
/// | kind | release |
/// |---|---|
/// | 18 `muse-glimmer-text` | Meta's INT4 `Q4_K` GGUF (one-run blocks, its trained grid); unsloth's `UD-Q4_K_XL` too (one-run blocks, some scales re-rounded) |
pub(crate) const INT8_ACTIVATION_ROWS: &[tenta_serving::ResidentProfileKind] =
    &[tenta_serving::ResidentProfileKind::MuseGlimmerText];

/// **Whether every model of a load is of a kind [`INT8_ACTIVATION_ROWS`] lists** (none for no model).
pub(crate) fn int8_activation_listed(classes: &[tenta_serving::ModelClass]) -> bool {
    !classes.is_empty()
        && classes
            .iter()
            .all(|class| INT8_ACTIVATION_ROWS.contains(&class.kind))
}

/// **What a GGUF NemoChonk Nano prompt runs on each backend where nothing was written** (the owner's order of 2026-12-23,
/// ADR-0050 amendment of 2026-12-23): the fastest product of the device's matrix units for the encodings the file stores.
/// Asked preferred, so an engine without the product answers exact; `--prompt-precision exact` keeps the ordered `f32`
/// chain. A row lands with the kernels it names, after they held the amendment's guard; a backend without one is asked the
/// exact products.
///
/// | backend | activations |
/// |---|---|
/// | NVIDIA | `q8`, INT8 codes with a scale a block of 32 |
/// | AMD | `q8`, INT8 codes with a scale a block of 32 |
/// | Apple GPU | `q8`, INT8 codes with a scale a block of 32 for the `Q8_0` trunk, FP16 rows for the experts and the router |
pub(crate) const NANO_PROMPT_ROWS: &[(&str, crate::precision::Prompt)] = &[
    ("nvidia", crate::precision::Prompt::Q8),
    ("amd", crate::precision::Prompt::Q8),
    ("apple-gpu", crate::precision::Prompt::Q8),
];

/// Defaults verified on the original release, with its own weight formats and quality checks.
/// ADR-0050 amendment of 2027-01-01. Exact prompt products remain available on request.
pub(crate) const NANO_RELEASE_PROMPT_ROWS: &[(&str, crate::precision::Prompt)] =
    &[("apple-gpu", crate::precision::Prompt::Fp16)];

/// Select a row only for a single Nano target on the given backend.
pub(crate) fn nano_prompt(
    rows: &[(&str, crate::precision::Prompt)],
    backend: &str,
    classes: &[tenta_serving::ModelClass],
) -> Option<crate::precision::Prompt> {
    if !nano_alone(classes) {
        return None;
    }
    rows.iter().find(|row| row.0 == backend).map(|row| row.1)
}

/// **The backends whose NemoChonk Nano decodes over 16-bit codes where nothing was written**, by their CLI names (ADR-0050
/// amendment of 2026-12-23 on Nano's 16-bit decode): every decode row's products read `Q16B32` activations
/// (`tenta_quant::block_int16`), which the INT8 matrix unit takes as two signed bytes. Asked preferred, so an engine without
/// the products answers exact; `--decode-precision exact` keeps the exact ones, and `--decode-activation-precision int16`
/// requires the codes where no row stands. A row lands with its kernels, after they held the amendment's guard, and stands
/// for every row count: a row has the same bits alone and in a crowd.
///
/// The Apple GPU takes the matrices stored in `Q8_0` over the codes, and the expert banks in MXFP4 and the IQ types too; the
/// K types and IQ4_XS it answers exact, matrix by matrix, because their exact products are the faster ones there.
pub(crate) const NANO_DECODE_ROWS: &[&str] = &["amd", "apple-gpu", "nvidia"];

/// The decode a load of NemoChonk Nano alone takes on `backend`, named by its CLI name, where one of `rows`
/// ([`NANO_DECODE_ROWS`]) names it.
pub(crate) fn nano_decode(
    rows: &[&str],
    backend: &str,
    classes: &[tenta_serving::ModelClass],
) -> Option<crate::precision::Decode> {
    (nano_alone(classes) && rows.contains(&backend)).then_some(crate::precision::Decode::Int16)
}

/// Whether a load is of NemoChonk Nano alone.
fn nano_alone(classes: &[tenta_serving::ModelClass]) -> bool {
    let nano = tenta_serving::ModelFamily::NemoChonkNano;
    !classes.is_empty() && classes.iter().all(|class| class.family == nano)
}

/// **The rows of the load-time `Q8_0` copy of a release's 16-bit matrices** (`weight-copy`, plan role 26; the owner's decision
/// of 2026-12-12, ADR-0050 amendment of 2026-12-12): a load of a layout a row lists, on the backend and target the row
/// names, reads the scopes the row names from a `Q8_0` copy made at load (`tenta_quant::encode_q8_0_block`), where nothing
/// was written; `--decode-precision exact` or `--precision exact` keeps the release's own matrices. A row is listed only
/// after its guard held (the oracle's bound, and texts at 8K and 32K beside the exact ones) and a served gain was
/// measured; it is keyed on the whole layout, as [`APPLE_512_PASS_TESTED`] is. A backend and target not listed are asked
/// nothing, and AMD and the Apple GPU take a row where they compute the copy.
///
/// | backend, target | layout | scope |
/// |---|---|---|
/// | NVIDIA `sm121a` | Gemma 4 31B it, NVIDIA's ModelOpt NVFP4 release (its `BF16` attention and tied `BF16` head) | the head |
pub(crate) const WEIGHT_COPY_ROWS: &[WeightCopyRow] = &[WeightCopyRow {
    backend: "nvidia",
    target: "sm121a",
    layout: layout("c7f9271d6bfda4ee111c1dfa6495b2fa4a38ba9fd17b5a83358fb18c86fb18fc"),
    // the head alone: the layers' copy moves the logits past the guard's bar (0.33 to 0.84), as any 8-bit perturbation of
    // this release's attention does (ADR-0050 amendment of 2026-12-12)
    scope: tenta_serving::plugin::precision_role::WEIGHT_COPY_HEAD,
}];

/// **The rows where a release's declared FP8 key/value cache is the default** ([`Backend::takes_a_releases_declared_cache`],
/// ADR-0050 amendment of 2026-12-16): a model of the family a row names, on the backend and target it names, whose release
/// declares the cache and where nothing was written, takes it. A row is listed only after its prompt pass over the codes
/// held 1 % of the half cache's lone TTFT at 2K to 122K on one binary over HTTP and its road held the guard; it is keyed on
/// the family, since the codes' readers are the family's program, whatever the release's quantization.
///
/// | backend, target | family |
/// |---|---|
/// | NVIDIA `sm121a` | Gemma 4 (text) |
pub(crate) const RELEASE_CACHE_ROWS: &[ReleaseCacheRow] = &[ReleaseCacheRow {
    backend: "nvidia",
    target: "sm121a",
    family: tenta_serving::ModelFamily::Gemma4Text,
}];

/// **What a stage of a span by layers pays a prompt pass, measured per engine and target** (the coordinator's order of
/// 2026-12-16): a row's figures feed `tenta_serving::stages::balanced_stage_split`, which splits the layers so the
/// slowest stage costs least within the pool the cards fit. A span no row names keeps the pool's split.
///
/// - `nvidia`, `sm86`, the routed stream engine (Qwen4-35B-A3B): microseconds of a 2,048-row prompt pass at 8K on four
///   3090s at 250 W (Nsight Systems over a served 8K prompt, `raw/sm86-four-card-20261215/prof-span4-8k`, split
///   11/10/11/8): a QSA layer 14,800 (its index, attention and combine beside the shared products), a GDN layer 9,400
///   (the delta rule and its convolution beside them), and the first stage 24,700 beside its layers (the host's
///   embedding and the 67 MB upload of the stream before each pass, 19 to 31 ms on card 0, and the n-gram layer's
///   1.7 ms); the head of the last stage runs on the last chunk alone. Card 2's 11 layers (3 QSA) ran a pass in 109 to
///   130 ms, card 0's 11 (2 QSA) in 114 to 119 ms after a 19 to 31 ms wait for its rows
///   (`evidence/TF-P02-104/nvidia-qwen4-span-balance-sm86-20261216.md`).
/// - `nvidia`, `sm86`, NemoChonk Nano: microseconds of a 2,048-row prompt pass in the second half of an 8K prompt on three
///   3090s at 250 W (the host's clock around each layer of a stage's thread, split 13/13/14): a GDP layer 5,100 and a
///   sparse layer 18,500 beside what a GiB of the layer's weights adds, 8,200 (its experts; a layer without them holds
///   0.06 GiB, one with them 1.69), the first stage 12,900 (5,700 to embed and upload the pass, and 3,600 more than its
///   weights say for each of its two dense feed-forwards) and the last 7,900 (its two dense feed-forwards and the
///   streams' last read). Its stages ran an 8K prompt's passes of 1,024 rows in 133 to 138, 134 to 139 and 126 to
///   129 ms (`evidence/TF-P02-142/nvidia-span-20261223.md`).
const SPAN_STAGE_COSTS: &[SpanCostRow] = &[
    SpanCostRow {
        backend: "nvidia",
        target: "sm86",
        engine: SpanEngine::RoutedStream,
        costs: tenta_serving::stages::StageCosts {
            recurrent: 9_400,
            cached: 14_800,
            per_gib: 0,
            first: 24_700,
            last: 0,
        },
    },
    SpanCostRow {
        backend: "nvidia",
        target: "sm86",
        engine: SpanEngine::Nano,
        costs: tenta_serving::stages::StageCosts {
            recurrent: 5_100,
            cached: 18_500,
            per_gib: 8_200,
            first: 12_900,
            last: 7_900,
        },
    },
];

/// The engine a row of [`SPAN_STAGE_COSTS`] names, as the model's shape tells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpanEngine {
    /// A routed stream (`ModelShapeRepr::stream`, Qwen4-35B-A3B).
    RoutedStream,
    /// NemoChonk Nano (`ModelShapeRepr::gdp`).
    Nano,
}

/// One row of [`SPAN_STAGE_COSTS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpanCostRow {
    /// The backend's CLI name.
    pub(crate) backend: &'static str,
    /// The target as the backend's golden files name it (NVIDIA: `Target::key`).
    pub(crate) target: &'static str,
    /// The engine the model runs on.
    pub(crate) engine: SpanEngine,
    /// What a stage pays a pass.
    pub(crate) costs: tenta_serving::stages::StageCosts,
}

/// **The row of `rows` for `backend` on `target` running a model of `shape`**, `None` where no row names it.
pub(crate) fn span_costs_in(
    backend: &str,
    target: &str,
    shape: &tenta_serving::plugin::ModelShapeRepr,
    rows: &[SpanCostRow],
) -> Option<tenta_serving::stages::StageCosts> {
    let engine = if shape.stream.stream_present != 0 {
        SpanEngine::RoutedStream
    } else if shape.gdp != [0; 4] {
        SpanEngine::Nano
    } else {
        return None;
    };
    rows.iter()
        .find(|row| row.backend == backend && row.target == target && row.engine == engine)
        .map(|row| row.costs)
}

/// **What a stage of `backend`'s span of a model of `shape` pays a pass** ([`SPAN_STAGE_COSTS`]), on the target the
/// load runs on; `None` where no row names it.
pub(crate) fn span_stage_costs(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
) -> Option<tenta_serving::stages::StageCosts> {
    backend_target(backend)
        .and_then(|target| span_costs_in(backend.as_str(), target, shape, SPAN_STAGE_COSTS))
}

/// One row of [`RELEASE_CACHE_ROWS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReleaseCacheRow {
    /// The backend's CLI name.
    pub(crate) backend: &'static str,
    /// The target as the backend's golden files name it (NVIDIA: `Target::key`).
    pub(crate) target: &'static str,
    /// The model's family.
    pub(crate) family: tenta_serving::ModelFamily,
}

/// **Whether every model of `models` has a row of `rows` on `backend` and `target`** (none: false).
pub(crate) fn release_cache_listed_in(
    backend: &str,
    target: &str,
    models: &[tenta_serving::ModelClass],
    rows: &[ReleaseCacheRow],
) -> bool {
    !models.is_empty()
        && models.iter().all(|model| {
            rows.iter().any(|row| {
                row.backend == backend && row.target == target && row.family == model.family
            })
        })
}

/// One row of [`WEIGHT_COPY_ROWS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WeightCopyRow {
    /// The backend's CLI name.
    pub(crate) backend: &'static str,
    /// The target as the backend's golden files name it (NVIDIA: `Target::key`).
    pub(crate) target: &'static str,
    /// The release's whole layout (`tenta_model_formats::layout_digest`).
    pub(crate) layout: [u8; 32],
    /// The scope bits of `weight-copy` the row asks.
    pub(crate) scope: u64,
}

/// **The scope of the `Q8_0` weight copy a load of `classes` on `backend` asks by default** ([`WEIGHT_COPY_ROWS`]): the
/// scope every class's row on this backend's target names, `None` where any class has none or the target is not read.
pub(crate) fn weight_copy_scope(
    backend: Backend,
    classes: &[tenta_serving::ModelClass],
) -> Option<u64> {
    weight_copy_scope_in(
        backend.as_str(),
        backend_target(backend)?,
        classes,
        WEIGHT_COPY_ROWS,
    )
}

/// **Whether a row of [`WEIGHT_COPY_ROWS`] names `backend` on the target its load runs on**: where the operator's
/// `--decode-precision q8-copy` is computed (the owner's word of 2026-12-12), whatever layout the row names.
pub(crate) fn weight_copy_listed(backend: Backend) -> bool {
    backend_target(backend)
        .is_some_and(|target| weight_copy_listed_in(backend.as_str(), target, WEIGHT_COPY_ROWS))
}

/// [`weight_copy_listed`] over `rows`.
fn weight_copy_listed_in(backend: &str, target: &str, rows: &[WeightCopyRow]) -> bool {
    rows.iter()
        .any(|row| row.backend == backend && row.target == target)
}

/// [`weight_copy_scope`] over `rows`, for `backend` on `target`.
fn weight_copy_scope_in(
    backend: &str,
    target: &str,
    classes: &[tenta_serving::ModelClass],
    rows: &[WeightCopyRow],
) -> Option<u64> {
    let mut scope = None;
    for class in classes {
        let row = rows.iter().find(|row| {
            row.backend == backend && row.target == target && row.layout == class.layout
        })?;
        scope = Some(scope.map_or(row.scope, |both: u64| both & row.scope));
    }
    scope.filter(|scope| *scope != 0)
}

/// One row of [`GROUP_SPAN_ROWS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GroupSpanRow {
    /// The backend's CLI name.
    pub(crate) backend: &'static str,
    /// The target of every card, as [`device_targets`] names it.
    pub(crate) target: &'static str,
    /// How many cards `--devices` names.
    pub(crate) cards: usize,
    /// The model's family and the encoding of most of its weights.
    pub(crate) family: tenta_serving::ModelFamily,
    pub(crate) bulk: tenta_serving::QuantizationType,
}

/// **The spans that run as a tensor group where no `--span` was written** (ADR-0049 amendment of 2026-12-27 on Nano over N
/// cards). A row lands once the group is ahead of the span by layers for one user, 8 and 16 clients and holds it at 32 on that
/// row's cards (`evidence/TF-P02-142/nvidia-tensor-split-20261227.md`); `--span layers` keeps the span.
pub(crate) const GROUP_SPAN_ROWS: &[GroupSpanRow] = &[GroupSpanRow {
    backend: "nvidia",
    target: "sm_86",
    cards: 4,
    family: tenta_serving::ModelFamily::NemoChonkNano,
    bulk: tenta_serving::QuantizationType::Mxfp4,
}];

/// Whether a row of `rows` names a load of `class` over cards of these targets. A group reads no picture and masks no token, so
/// a start with a vision `tower` and a file that names suppressed tokens keep the span by layers, which has both.
fn a_group_is_the_default(
    rows: &[GroupSpanRow],
    backend: &str,
    targets: &[String],
    class: &tenta_serving::ModelClass,
    tower: bool,
) -> bool {
    !tower
        && !class.suppresses
        && rows.iter().any(|row| {
            row.backend == backend
                && (row.family, row.bulk) == (class.family, class.bulk)
                && row.cards == targets.len()
                && targets.iter().all(|target| target == row.target)
        })
}

/// **Whether the model at `path`, beside a vision `tower` or alone, runs as a tensor group over `cards` where no `--span` was
/// written** ([`GROUP_SPAN_ROWS`]). The file's header and the cards' targets are read only for a backend and a number of cards that
/// a row names; a file or a card that does not answer keeps the span, whose load refuses it by name.
pub(crate) fn spans_as_a_group(
    backend: Backend,
    cards: &[usize],
    path: &std::path::Path,
    tower: bool,
) -> bool {
    let named = |row: &GroupSpanRow| row.backend == backend.as_str() && row.cards == cards.len();
    GROUP_SPAN_ROWS.iter().any(named)
        && tenta_serving::ModelClass::read(path).is_ok_and(|class| {
            device_targets(backend, cards).is_ok_and(|targets| {
                a_group_is_the_default(GROUP_SPAN_ROWS, backend.as_str(), &targets, &class, tower)
            })
        })
}

/// **The target a model load on `backend` runs on, as the host's per-target tables key it**: NVIDIA's first card's
/// compute capability mapped by the backend's own `Target::of_capability` and named by `Target::key`; `None` on every
/// other backend (no row keys them yet) and where the capability cannot be read.
fn backend_target(backend: Backend) -> Option<&'static str> {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if matches!(backend, Backend::Nvidia) {
        return nvidia_compute_capability()
            .and_then(tenta_backend_nvidia::kernel::Target::of_capability)
            .map(tenta_backend_nvidia::kernel::Target::key);
    }
    let _ = backend;
    None
}

/// The Apple GPU backend's longest prompt pass.
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
const APPLE_WIDE_PASS: usize = 512;

/// **The layouts whose 512-row pass is asserted bit-equal to the 256-row pass by a permanent test**, a row each
/// (ADR-0070: a row that chooses a kernel path whose bits a permanent test held keys on the whole layout,
/// `tenta_model_formats::layout_digest`, every geometry key and every tensor's dimensions and encoding; a fine-tune
/// quantized by the same recipe has the same layout, another recipe of the same base does not). The release each test
/// ran is named beside its row.
#[cfg(any(
    test,
    all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")
))]
const APPLE_512_PASS_TESTED: &[[u8; 32]] = &[
    // Bielik 7B Q4_K_M
    layout("247edd5858432682ce1457535cd055b2e073ccb5b1ab61f09ce74dabdde33e2e"),
    // Bielik 11B Q4_K_M
    layout("87598b7bb1f11706fad122e694cec1ca54ef8031db976e525f4296a9e1b66884"),
    // Qwen3.5 4B Q4_K_M
    layout("6e0b6b4a97056ab4e55b210af3bb9900c3a2e504a2ca94c2b7128ac9c4a39a8a"),
    // Qwen3.8 27B, the Quark W4A4 export
    layout("4cca87c8b6af976ed8de2f78eca53cd14f6b994a81ea83ad37c051547c70d4ec"),
    // Qwen3.8 27B, the stock Q4_K_M
    layout("4618bc753558c311fde1293c5b66fd56c23f0deff10e9879cd1286d7bd0bdef7"),
    // Qwen 3.6 27B NVFP4
    layout("b2b7f65eb7dae32d2feaa128dad0bc54043ddd9b816c594d55f020a904c14bfd"),
    // Gemma 4 E2B QAT Q4_0
    layout("11310876d0e842cd5abd809850d9104b17516a7608e7f0d504f52913dac1260d"),
    // Gemma 4 31B Q4_0
    layout("fbdf69e330c38c14f6e963bdcff54bc8bd2a8356e0f7d5f435f28708fd5b5832"),
    // Gemma 4 31B, the MLX 4-bit release (affine group 64), through the release door
    layout("62a22b83812a42f6893967bf87a1c104c22cd460b1ec6eeb29db0dca4303027c"),
    // Gemma 4 31B, the MLX 8-bit release (affine group 64), through the release door
    layout("cdba25485ee75fa78bfee50c02844538040f282cca13dd19ee47c0aee1de5905"),
    // Qwen4-35B-A3B, the MLX release `oQ4e-mtp` on the Stream program
    // (`stream_engine_tests::qwen4_35b_a3b_a_prompt_cut_in_passes_of_256_or_512_gives_the_same_rows`)
    layout("7718c3496ae14456a78ccf59b42641c28a38b437cb29f31ecb9ad7782564af55"),
];

/// **The layouts whose rounds mix on the Apple GPU and how each cuts a prompt beside its decode rows**, a row each: keyed on
/// the whole layout as [`APPLE_512_PASS_TESTED`] is, because a row is one release's measured prices. A pass's price climbs by
/// the matrix units' 64-row tile whatever the rows in it, and the decode rows need no walk of the weights of their own
/// (`evidence/TF-P02-142/apple-mixed-rounds-20261225.md`).
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
const APPLE_MIXED_ROUNDS: &[([u8; 32], Piece)] = &[
    // Gemma 4 31B Q4_0: a round of two tiles takes 199 ms with one decode row in it, 232 with 8 and 250 with 15; past some 16
    // the gap holds one tile alone, which writes fewer prompt rows a second than a call stopped at a layer, so that one runs
    (
        layout("fbdf69e330c38c14f6e963bdcff54bc8bd2a8356e0f7d5f435f28708fd5b5832"),
        Piece {
            least: 96,
            tile: 64,
            group: 1,
            floor: false,
        },
    ),
];

/// Why no other model's rounds mix on the Apple GPU.
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
const APPLE_MIXES_ELSEWHERE_NOT: &str = "no measured row for this model on the Apple GPU (APPLE_MIXED_ROUNDS); its decode rows step in a pass of their own";

/// The [`APPLE_MIXED_ROUNDS`] row of a process that serves models of one listed layout alone.
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
fn apple_mixed_piece(classes: &[tenta_serving::ModelClass]) -> Option<Piece> {
    let (first, others) = classes.split_first()?;
    let row = APPLE_MIXED_ROUNDS
        .iter()
        .find(|(layout, _)| *layout == first.layout)?;
    others
        .iter()
        .all(|class| class.layout == row.0)
        .then_some(row.1)
}

/// **A layout digest written as 64 lowercase hexadecimal digits**, decoded at compile time (a malformed row fails the
/// build).
pub(crate) const fn layout(hex: &str) -> [u8; 32] {
    const fn digit(byte: u8) -> u8 {
        match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            _ => panic!("a layout row is lowercase hexadecimal"),
        }
    }
    let bytes = hex.as_bytes();
    assert!(bytes.len() == 64, "a layout row is 64 digits");
    let mut digest = [0; 32];
    let mut at = 0;
    while at < 32 {
        digest[at] = digit(bytes[2 * at]) << 4 | digit(bytes[2 * at + 1]);
        at += 1;
    }
    digest
}

/// **Whether every served model is of a family whose split delta rule was measured** (ADR-0050 amendment of 2026-12-10): the
/// bars of the default (oracle picks, 8K/32K/128K texts, the needle, prefill against llama.cpp) were held on Qwen4 alone;
/// another hybrid keeps its exact walk until it is measured.
#[must_use]
pub(crate) fn delta_split_family(classes: &[tenta_serving::ModelClass]) -> bool {
    !classes.is_empty()
        && classes
            .iter()
            .all(|class| class.family == tenta_serving::ModelFamily::Qwen4Exp)
}

/// **Whether the wide exact pass is safe for one NVIDIA card of this process** (the second
/// composition of [`wide_exact_pass`]): the card has at least the hybrid engine's wide-card memory
/// (64 GiB, `HYBRID_WIDE_MIN_CARD`; a 24 GB card lost a slot at 512 rows), every served model is a
/// hybrid Qwen of the 27B shape, 64 layers of 5,120 (a dense engine's cache grid is its pass, so short prompts would
/// lose their hits; the small hybrids were never measured there). A DFlash drafter does not matter: the engine's in-pass staging also copies the drafter's
/// context rows of each boundary, so a restored seat drafts as a cold one, and a drafter that later
/// yields its room leaves the 1,024-row pass already fixed with the staging unchanged.
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
pub(crate) fn single_wide_hybrid(backend: Backend, classes: &[tenta_serving::ModelClass]) -> bool {
    if !matches!(backend, Backend::Nvidia) || classes.is_empty() {
        return false;
    }
    let hybrid = classes.iter().all(|class| {
        class.family == tenta_serving::ModelFamily::Qwen35Hybrid
            && (class.decoder_layers, class.hidden) == (64, 5120)
    });
    // read without opening: the serving process holds the card's lock
    hybrid
        && tenta_backend_nvidia::driver::Driver::load()
            .and_then(|driver| driver.total_memory(0))
            .is_ok_and(|total| total >= tenta_backend_nvidia::plugin::HYBRID_WIDE_MIN_CARD)
}

/// [`single_wide_hybrid`] on a build or platform without the NVIDIA backend: never.
#[cfg(not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))))]
pub(crate) fn single_wide_hybrid(
    _backend: Backend,
    _classes: &[tenta_serving::ModelClass],
) -> bool {
    false
}

/// **The bytes of host memory a MTP head holds** (one 1 MiB staging allowance): the draft pass reads
/// the target's last hidden row and writes a few token ids through host-visible buffers; there are
/// no host tables as DFlash 2's selector has. Charged to the host tier like
/// [`drafter_host_bytes`]'s other rows.
#[cfg(any(
    test,
    all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")
))]
const MTP_HOST_BYTES: u64 = 0;

/// **The device bytes a MTP head takes** beside a target with `seats` seats: its image rounded up to
/// the image's 64-byte alignment, and per seat one layer's key and value cache over `window`
/// positions in `f32` (`window × kv_heads × head_dim × 4 × 2`). Saturating: a size no card holds
/// is a size placement refuses.
#[cfg(any(
    test,
    all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")
))]
fn mtp_device_bytes(
    shape: &tenta_serving::mtp::MtpShape,
    image_bytes: u64,
    window: u64,
    seats: usize,
) -> u64 {
    let align = tenta_serving::mtp::MTP_ALIGN as u64;
    let per_seat = window
        .saturating_mul(u64::from(shape.kv_heads))
        .saturating_mul(u64::from(shape.head_dim))
        .saturating_mul(4 * 2);
    image_bytes
        .div_ceil(align)
        .saturating_mul(align)
        .saturating_add(per_seat.saturating_mul(seats as u64))
}

/// **The device bytes NemoChonk Nano's head takes** beside a target with `seats` seats: its image and, a seat, what its
/// one sparse attention keeps of `window` positions (`NANO_MTP_POSITION_BYTES`), which under the one byte budget is a
/// record of `P` and no part of this (`seats` zero). What a backend's engine holds past the two is its own row.
fn nano_mtp_device_bytes(image_bytes: u64, window: u64, seats: usize) -> u64 {
    let seat = window.saturating_mul(tenta_serving::mtp::NANO_MTP_POSITION_BYTES);
    image_bytes.saturating_add(seat.saturating_mul(seats as u64))
}

/// **Whether an Apple GPU target plans its short passes' drafter follows in the drafter's stash**: the hybrid engine
/// (a recurrent target) and Gemma 4's program of the dense engine (a shape of layer kinds, whose chained rounds leave
/// their captures there); the Llama-family program follows each pass at once and cuts none.
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
fn apple_drafter_stashes(shape: &tenta_serving::plugin::ModelShapeRepr) -> bool {
    shape.recurrence_present != 0 || shape.kv_layout != tenta_serving::plugin::KvLayoutRepr::NONE
}

/// **Whether an Apple GPU target's drafter follows go behind its passes**, a second capture made at the attach for them:
/// the dense engine's (a target with no recurrence: Gemma 4's program and the Llama family's alike,
/// `DrafterHost::drafter_follows_behind`), whatever its seats and whether its rings are records of `P`.
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
fn apple_drafter_follows_behind(shape: &tenta_serving::plugin::ModelShapeRepr) -> bool {
    shape.recurrence_present == 0
}

/// **The widest pass whose DFlash drafter's taps a target captures** (ABI 80: every text decoder of the Apple GPU cuts its
/// prompt passes by their layers, and the segments capture into a second capture made at the attach): a Metal Stream
/// program target's (TF-P02-140, a shape that states a stream) the wide word the start `offered` its seats (`prompt-pass`
/// `parameters[2]`, [`crate::precision::planned_prompt_word`]; the engine's scratch and its captures are cut at it), every
/// other's zero, the ordinary pass rows ([`apple_dspine::dflash_cut_capture_bytes`] takes the wider of the two).
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
fn apple_cut_capture_rows(
    shape: &tenta_serving::plugin::ModelShapeRepr,
    offered: Option<usize>,
) -> usize {
    match shape.stream.stream_present {
        0 => 0,
        _ => offered.unwrap_or(0),
    }
}

/// **The device bytes a DFlash drafter takes on the Apple GPU beside a target with `seats` seats**,
/// as the card holds them once it is attached (measured against the placement ledger to the page,
/// 2026-10-27): the drafter model's own image as loaded (the card part and the host tables, which the
/// engine reads in place), the pool's `apple_dspine::dflash_pool_rings(seats)` rings (at most eight),
/// each a layer's half keys and values over 4,096 positions, the one slide stage (2,560 positions of one layer's row), the planned
/// follows' stash (256 rows of every target layer), and an allowance
/// for the draft pass's working buffers and the head's proposal logits (a pass of eight blocks of
/// sixteen rows). Without `rings_charged` (the one byte budget, where each ring is a record of `P` the engine
/// maps when a seat follows) no ring is counted: the fixed part alone. Saturating.
#[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
fn dflash_apple_device_bytes(
    (shape, products): (&tenta_serving::dflash::DFlashShape, DFlashProducts),
    seats: usize,
    rings_charged: bool,
    (stashes, behind, cut_rows): (bool, bool, usize),
) -> std::io::Result<u64> {
    // the image as it keeps its projections: a GGUF drafter's `Q4_K` blocks (its passes' buffers are a `Q8_0` drafter's:
    // the Apple GPU's products read the activations' half copy either way, and its head the target's on the exact road)
    let card_part = tenta_serving::dflash::device_image_bytes(shape, products.projections)
        .map_err(|error| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, error.to_string())
        })?;
    let tables = tenta_backend_amd::plugin::capability::dflash_drafter_host_bytes(shape)?;
    // The drafter's pool of rings (`apple_dspine::dflash_pool_rings`): no cost a seat past eight; none
    // under the one byte budget, where every ring is a record of `P` the engine maps when a seat follows.
    let rings = if rings_charged {
        apple_dspine::dflash_pool_rings(seats) as u64
    } else {
        0
    };
    // The loaded image only: the engine reads the card part of it in place (the drafter model's
    // arena is shared with the engine, not copied). Past it the backend's own list: the slide stage, the
    // planned follows' stash (the hybrid engine's: a dense target's follows run at once) and its passes' buffers at
    // their widest (`dflash_fixed_past_image_bytes`, held to what the engine makes by the backend's card tests).
    Ok(apple_dspine::image_held_bytes(card_part)
        .saturating_add(tables)
        .saturating_add(apple_dspine::dflash_ring_bytes(shape).saturating_mul(rings))
        .saturating_add(apple_dspine::dflash_fixed_past_image_bytes(
            shape,
            seats,
            prefill_chunk_tokens(),
            stashes,
            // the dense engine's follows go behind its passes, a second capture held for them
            behind,
        ))
        // the capture at the widest pass (a Stream program's wide word, TF-P02-140) and the one a pass cut by its layers
        // writes (ABI 80)
        .saturating_add(apple_dspine::dflash_cut_capture_bytes(
            shape,
            prefill_chunk_tokens(),
            cut_rows,
        )))
}

/// Whether the NVIDIA card the process serves from shares the host's memory (a GB10): keeping the target's embedding in
/// host memory frees nothing of the card there ([`host_resident_offer`]), and the drafter's sealed image is the card's
/// memory until its attach ([`drafter_load_peak_bytes`]). A card that cannot be queried is taken as unified: no such
/// offer is made, and the image is planned as the card's (held to the room past the card's ceiling, else charged to
/// it), not as host memory under `--ram`.
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
pub(crate) fn nvidia_unified() -> bool {
    static UNIFIED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *UNIFIED.get_or_init(|| {
        tenta_backend_nvidia::driver::Driver::load()
            .and_then(|driver| driver.integrated(0))
            .unwrap_or(true)
    })
}

/// **The rows the NVIDIA engine serving `target` steps at most, and so the rows a drafter's buffers are cut for**: the
/// plugin's own rule (`plugin::engine_pass_rows`: the prefill chunk, the target's packed prompt pass on this card and the
/// logit rows), `ranks` the target's group (1 on one card). The seats never widen it.
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
fn nvidia_drafter_rows(target: DrafterTarget<'_>, ranks: u64) -> usize {
    nvidia_engine_pass_rows(target.shape, ranks)
}

/// **The rows the NVIDIA engine serving a model of `shape` steps at most** (`plugin::engine_pass_rows` on this card, at the
/// start-up prompt pass), `ranks` its group.
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
fn nvidia_engine_pass_rows(shape: &tenta_serving::plugin::ModelShapeRepr, ranks: u64) -> usize {
    cut_to_the_offered_word(
        usize::try_from(tenta_backend_nvidia::plugin::engine_pass_rows(
            shape,
            prefill_chunk_tokens() as u64,
            nvidia_card_total(),
            nvidia_compute_capability(),
            ranks,
        ))
        .unwrap_or(256),
    )
}

/// **The device bytes the NVIDIA DFlash drafter takes beside a target with `seats` seats**, for passes of `rows` rows:
/// with `rings_charged` (a pool of seats) the drafter and its pool of `dflash_pool_rings(seats)` rings, allocated at
/// attach; without it (the one byte budget, where each ring is a record of `P` the engine maps while a seat holds it)
/// its fixed part alone.
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
fn nvidia_dflash_device_bytes(
    (shape, products): (&tenta_serving::dflash::DFlashShape, DFlashProducts),
    (seats, window): (usize, u64),
    rows: usize,
    rings_charged: bool,
    unified: bool,
) -> u64 {
    // **Qwen4 35B-A3B's DFlash 2 drafter** (a selector shape whose layers attend under their own windows, TF-P02-140): the
    // shared plan's tables, its context arenas beside a pool of seats only (under the one byte budget a seat's context is a
    // record of the card's `P`, [`drafter_seat_record_bytes`])
    if shape.has_layer_windows() && shape.selector.is_some() {
        return tenta_backend_nvidia::engine::shared_dflash_device_bytes(
            shape,
            (seats, rows, usize::try_from(window).unwrap_or(usize::MAX)),
            unified,
            !rings_charged,
        )
        .unwrap_or(u64::MAX);
    }
    // **Muse Glimmer's drafter** (Muse's program of the dense engine hosts it): the layered drafter priced by its products,
    // its image as it keeps its projections (Meta's GGUF's `Q4_K` blocks, the BF16 assistant's `Q8_0`) and the per-token
    // codes its products and Muse's head keep (`DrafterProducts::muse_glimmer`, 4c2748e3a)
    if products.muse_glimmer {
        return tenta_backend_nvidia::dense::drafter_device_bytes(
            shape,
            tenta_backend_nvidia::dense::DrafterProducts::muse_glimmer(products.projections),
            (seats, rows, usize::try_from(window).unwrap_or(usize::MAX)),
            (0, 1),
            unified,
            !rings_charged,
        )
        .unwrap_or(u64::MAX);
    }
    // **Gemma 4's drafter** (a shape whose layers attend under their own windows): its image and every buffer its attach
    // cuts; its context pool beside a pool of seats only, since under the one byte budget every extent of it is a record of
    // the card's `P` (the one-pool rule of 2026-12-08, AMD's)
    if shape.has_layer_windows() {
        return tenta_backend_nvidia::dense::drafter_device_bytes(
            shape,
            tenta_backend_nvidia::dense::DrafterProducts::Q8,
            (seats, rows, usize::try_from(window).unwrap_or(usize::MAX)),
            (0, 1),
            unified,
            !rings_charged,
        )
        .unwrap_or(u64::MAX);
    }
    if rings_charged {
        tenta_backend_nvidia::engine::dflash_device_bytes(
            shape,
            tenta_backend_nvidia::engine::dflash_pool_rings(seats),
            rows,
            window,
            unified,
        )
    } else {
        tenta_backend_nvidia::engine::dflash_fixed_device_bytes(shape, rows, window, unified)
    }
}

/// **The drafter context positions a recurrent snapshot carries** (the ADR-0053 amendment of 2026-10-25: the newest 2,048
/// drafter positions, a fixed section at the page's end on the card that holds a DFlash drafter, so a hit drafts warm).
pub(crate) const DRAFTER_SNAPSHOT_POSITIONS: u64 = 2_048;

/// **The bytes a recurrent snapshot page carries for a planned drafter's context**, sized as `backend` stores it: its
/// positions of the key and value rows, half precision, every layer. AMD stores every DFlash cache row at its compiled
/// width (`tenta_backend_amd::kernels::dflash::CACHE_ROW`, over `RING_SNAPSHOT_POSITIONS`), whatever the drafter's own
/// key width, so its row is that width (the review of ec72e8111, its Low: a narrower drafter would be under-estimated);
/// every other backend stores the drafter's own key width ([`DRAFTER_SNAPSHOT_POSITIONS`] of it). 40 MiB for DFlash 2 on
/// Qwen 3.8 (five layers of a 1,024-wide key and value) everywhere; zero for a drafter whose context no snapshot carries
/// (DSpine: AMD's page carries none, on one card and on every rank of a split pair; MTP).
pub(crate) fn drafter_snapshot_section_bytes(backend: Backend, sizing: &DrafterSizing<'_>) -> u64 {
    let DrafterSizing::DFlash(shape, _) = sizing else {
        return 0;
    };
    // AMD's page carries the hybrid engine's drafter context alone: Gemma 4's drafter drafts beside a model of no
    // snapshot, and the mixed engine's shared DFlash 2 drafter (Qwen4's) puts none in a routed stream's page
    if backend == Backend::Amd && shape.has_layer_windows() {
        return 0;
    }
    let (positions, row) = if backend == Backend::Amd {
        (
            u64::try_from(tenta_backend_amd::kernels::dflash::RING_SNAPSHOT_POSITIONS)
                .unwrap_or(u64::MAX),
            u64::try_from(tenta_backend_amd::kernels::dflash::CACHE_ROW).unwrap_or(u64::MAX),
        )
    } else {
        (
            DRAFTER_SNAPSHOT_POSITIONS,
            u64::try_from(shape.kv_width()).unwrap_or(u64::MAX),
        )
    };
    positions
        .saturating_mul(u64::try_from(shape.layers).unwrap_or(u64::MAX))
        .saturating_mul(2)
        .saturating_mul(row)
        .saturating_mul(2)
}

/// **The device bytes a pinned drafter takes beside a target with `seats` seats on `backend`**
/// (TF-P02-021): its image and every buffer the backend allocates for it, counted by the
/// backend's own sizing so placement holds them before anything is loaded. `None` for a backend
/// that runs no drafter of this kind ([`runs_drafter_kind`]).
pub(crate) fn drafter_device_bytes(
    backend: Backend,
    drafter: &DrafterSizing<'_>,
    seats: usize,
    target: DrafterTarget<'_>,
) -> Option<std::io::Result<u64>> {
    // the NVIDIA DFlash drafter is cut for its target (its rotary tables over the window, its work over the target's pass
    // rows), AMD's Gemma 4 drafter its block table over the window, and the Apple GPU's DFlash drafter reads whether its
    // target is recurrent (the stash); every other drafter's charge reads neither
    let _ = target;
    // **The Apple GPU's engine keeps a verify's partials at the window where a drafter is attached** (the coordinator's
    // ruling of 2026-12-04): the growth past the target's own kept partials is the drafter's charge
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    let apple = |bytes: std::io::Result<u64>| {
        Ok(
            bytes?.saturating_add(apple_dspine::verify_partials_growth_bytes(
                target.shape,
                target.window,
            )?),
        )
    };
    if matches!(drafter, DrafterSizing::NanoMixer { .. }) {
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        if backend == Backend::AppleGpu {
            let beside = if crate::precision::names_pool_accounting() {
                0
            } else {
                seats as u64
            };
            let fixed = if matches!(drafter, DrafterSizing::NanoMixer { affine: true }) {
                NANO_MIXER_AFFINE_BYTES
            } else {
                NANO_MIXER_FIXED_BYTES
            };
            return Some(Ok(
                fixed.saturating_add(NANO_MIXER_SEAT_BYTES.saturating_mul(beside))
            ));
        }
        return Some(Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "the Nano mixer draft needs the Apple GPU",
        )));
    }
    if let DrafterSizing::NanoMtp {
        image_bytes,
        window,
        embedded,
        ..
    } = drafter
    {
        if *embedded && !backend.is_apple_gpu() {
            return Some(Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "the selected backend cannot run Nano's embedded prediction head",
            )));
        }
        // the NVIDIA engine's rings are its own whatever the seats, beside the rest of its fixed work
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        if backend == Backend::Nvidia {
            let work = tenta_backend_nvidia::plugin::nano_head_bytes();
            let bytes = work.map(|work| image_bytes.saturating_add(work));
            return Some(bytes.map_err(|error| std::io::Error::other(error.to_string())));
        }
        // AMD cuts a ring and the readouts' places for every seat when it takes the head in
        if backend == Backend::Amd {
            let bytes = tenta_backend_amd::plugin::capability::nano_head_bytes(*image_bytes, seats);
            return Some(bytes.map(|[card, _host]| card));
        }
        let beside = if crate::precision::names_pool_accounting() {
            0
        } else {
            seats
        };
        // what its engine holds past the two
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        let held = if matches!(backend, Backend::AppleGpu) {
            if *embedded {
                let arena = nano_embedded_head_arena_bytes(*image_bytes);
                return Some(Ok(nano_mtp_device_bytes(arena, *window, beside)
                    .saturating_add(NANO_EMBEDDED_HEAD_BESIDE_BYTES)));
            } else {
                NANO_HEAD_BESIDE_BYTES
            }
        } else {
            0
        };
        #[cfg(not(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")))]
        let held = 0;
        return (!matches!(backend, Backend::Cpu)).then(|| {
            let bytes = nano_mtp_device_bytes(*image_bytes, *window, beside);
            Ok(bytes.saturating_add(held))
        });
    }
    // **Under the one byte budget a drafter's rings are records of `P`** (the memory plan's S4b): only its fixed part, every
    // buffer but the rings, is charged here, and the backend maps a ring from the budget when a seat's drafting takes one
    if crate::precision::names_pool_accounting() {
        match (backend, drafter) {
            (Backend::Amd, DrafterSizing::DFlash(shape, products)) => {
                return Some(
                    tenta_backend_amd::plugin::capability::dflash_drafter_one_budget_bytes(
                        shape,
                        products.projections,
                        seats,
                        prefill_chunk_tokens(),
                        usize::try_from(target.window).unwrap_or(usize::MAX),
                    )
                    .map(|(fixed, _record)| fixed),
                );
            }
            (Backend::Amd, DrafterSizing::DSpine(shape)) => {
                return Some(
                    tenta_backend_amd::plugin::capability::dspine_drafter_one_budget_bytes(
                        shape,
                        seats,
                        prefill_chunk_tokens(),
                    )
                    .map(|(fixed, _record)| fixed),
                );
            }
            // The Apple GPU's hybrid engine maps every ring of either drafter, the one cut at attach
            // included, as a record of `P` (`ring_charge`); 8 rings charged here had left the 27B's DSpine
            // drafter planned at 5.17 GB against the 3.16 GB it holds.
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            (Backend::AppleGpu, DrafterSizing::DFlash(shape, products)) => {
                return Some(apple(dflash_apple_device_bytes(
                    (shape, *products),
                    seats,
                    false,
                    (
                        apple_drafter_stashes(target.shape),
                        apple_drafter_follows_behind(target.shape),
                        apple_cut_capture_rows(
                            target.shape,
                            crate::precision::planned_prompt_word(),
                        ),
                    ),
                )));
            }
            // the MTP head's per-seat key and value caches are records of `P` cut for the rows a seat reaches
            // (`crate::hybrid` `mtp_cache_room`): its image alone
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            (
                Backend::AppleGpu,
                DrafterSizing::Mtp {
                    shape,
                    image_bytes,
                    window,
                },
            ) => {
                return Some(apple(Ok(mtp_device_bytes(shape, *image_bytes, *window, 0))));
            }
            // the attach cuts the draft pass's buffers for the pool's rings at the id bound (eight beside the default), so a
            // probe of one sequence (the host-embedding question) prices them as the plan does; an id bound below eight
            // is priced at eight, an over-count of at most seven rings' buffers
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            (Backend::AppleGpu, DrafterSizing::DSpine(shape)) => {
                return Some(apple(apple_dspine::dspine_fixed_bytes(
                    shape,
                    seats.max(apple_dspine::DSPINE_POOL_RINGS),
                    prefill_chunk_tokens(),
                )));
            }
            // The NVIDIA engine maps a seat's ring as one record of the card's `P` while the seat holds it
            // (`tenta_backend_nvidia::engine::dflash_ring_record_bytes`) and its attach allocates none: the fixed part
            // alone, so `P` is larger by the pool's rings.
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            (Backend::Nvidia, DrafterSizing::DFlash(shape, products)) => {
                return Some(Ok(nvidia_dflash_device_bytes(
                    (shape, *products),
                    (seats, target.window),
                    nvidia_drafter_rows(target, 1),
                    false,
                    target.unified,
                )));
            }
            _ => {}
        }
    }
    match (backend, drafter) {
        (Backend::Amd, DrafterSizing::DFlash(shape, products)) => Some(
            tenta_backend_amd::plugin::capability::dflash_drafter_device_bytes(
                shape,
                products.projections,
                seats,
                prefill_chunk_tokens(),
                usize::try_from(target.window).unwrap_or(usize::MAX),
            ),
        ),
        (Backend::Amd, DrafterSizing::DSpine(shape)) => Some(
            tenta_backend_amd::plugin::capability::dspine_drafter_device_bytes(
                shape,
                seats,
                prefill_chunk_tokens(),
            ),
        ),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (Backend::AppleGpu, DrafterSizing::DFlash(shape, products)) => {
            Some(apple(dflash_apple_device_bytes(
                (shape, *products),
                seats,
                true,
                (
                    apple_drafter_stashes(target.shape),
                    apple_drafter_follows_behind(target.shape),
                    apple_cut_capture_rows(target.shape, crate::precision::planned_prompt_word()),
                ),
            )))
        }
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (Backend::AppleGpu, DrafterSizing::DSpine(shape)) => Some(apple(
            apple_dspine::dspine_device_bytes(shape, seats, prefill_chunk_tokens()),
        )),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        // The NVIDIA drafter's rings are one pool allocated at attach, a ring an active draft, of
        // `dflash_pool_rings(seats)` rings: a dry pool drafts nothing for that seat (owner decision of
        // 2026-11-02), so the drafter has no cost a slot past the pool.
        (Backend::Nvidia, DrafterSizing::DFlash(shape, products)) => {
            Some(Ok(nvidia_dflash_device_bytes(
                (shape, *products),
                (seats, target.window),
                nvidia_drafter_rows(target, 1),
                true,
                target.unified,
            )))
        }
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (
            Backend::AppleGpu,
            DrafterSizing::Mtp {
                shape,
                image_bytes,
                window,
            },
        ) => Some(apple(Ok(mtp_device_bytes(
            shape,
            *image_bytes,
            *window,
            seats,
        )))),
        _ => None,
    }
}

/// **The device bytes a pinned drafter takes on each rank of an in-process tensor group of `ranks` cards**, in rank
/// order, where the backend does not give every rank the whole drafter (NVIDIA: every rank its share of the drafter split
/// over the group, `tenta_backend_nvidia::engine::dflash_group_device_bytes`). `None` for every other backend
/// and drafter, and for a head the group cannot cut: the drafter is then charged whole to the card its rule names
/// ([`drafter_device_bytes`]).
/// **What each card of a tensor group of `ranks` holds of a drafter split over the group's cards**
/// (TF-P02-104 S4, `--drafter-split group`), in rank order: the AMD DSpine drafter's rank shares, the last
/// rank also the whole drafter it is lent. `None` for a backend or drafter that is never split.
/// **Where a served model's drafter would attach** ([`serving_drafters`]): the model whole on one card, an in-process
/// tensor group of cards, or neither (a span by layers, a member).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrafterPlace {
    OneCard,
    TensorGroup,
    Elsewhere,
}

impl DrafterPlace {
    /// Whether the model is whole on one card or a tensor group of cards (no span by layers, no member).
    pub(crate) const fn hosted(self) -> bool {
        !matches!(self, Self::Elsewhere)
    }
}

/// **The drafters a serving command prefers on `backend`, best first** (TF-P02-104 S4, the owner's strategy
/// of choosing the best matching drafter): DSpine ([`tenta_serving::dflash::SERVING_DSPINE`]) where the backend
/// runs it ([`runs_drafter_kind`]: the Apple GPU since its port's slice A4; AMD runs it but prefers DFlash 2 since
/// 2026-12-09, DSpine there being the operator's `--drafter-id`), then the serving default, DFlash 2
/// ([`tenta_serving::dflash::SERVING_DEFAULT`]), which every file DSpine does not name keeps. The Apple GPU also
/// takes DSpine's stock twin for the stock Q4_K_M file ([`tenta_serving::dflash::SERVING_DSPINE_STOCK`], measured in A5) and the SpeakLeash DFlash drafters of the two Bielik files
/// ([`tenta_serving::dflash::SERVING_BIELIK_DFLASH`], slice B1). `targets` holds what the served file's header says of
/// it (none: a command of several models or a file whose header does not read): where the backend's DSpine drafter
/// cannot draft for it
/// ([`drafts_for_target`], AMD and the frozen Q4_K_M's `Q6_K` head) the list is DFlash 2 alone, so the plan, the slot count
/// and the start line count the drafter that attaches. `host` says where the drafter would attach ([`DrafterPlace`]): NVIDIA
/// lists Gemma 4's drafter only on one card or a tensor group ([`nvidia_hosts_gemma4_drafter`]), AMD Qwen4's on one card
/// or a tensor group (split by key heads over a pair).
pub(crate) fn serving_drafters(
    backend: Backend,
    targets: &[tenta_serving::dflash::DraftTarget],
    host: DrafterPlace,
) -> &'static [&'static str] {
    let hosted = host.hosted();
    use tenta_serving::dflash::{DrafterKind, SERVING_DEFAULT, SERVING_DSPINE};
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    use tenta_serving::dflash::{SERVING_BIELIK_DFLASH, SERVING_DSPINE_STOCK};
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if backend == Backend::AppleGpu && runs_drafter_kind(backend, DrafterKind::DSpine) {
        // measured on the stock Q4_K_M file too (slice A5), so its twin comes first
        // Gemma 4 31B drafts by default here too, inside Gemma's program of the dense engine (ADR-0016 amendment of
        // 2026-12-07); the catalogue matches it to the 31B's classes alone. **Qwen4 35B-A3B drafts with its DFlash 2
        // drafter beside the Metal Stream program** (TF-P02-140), its taps captured inside every pass; the catalogue
        // matches it to its own classes alone. **Gemma 4 12B drafts with z-lab's drafter** here too, its head masking the
        // words a draft never proposes (ADR-0016 amendment of 2026-12-16). **Muse Glimmer drafts with Meta's INT4 drafter**
        // inside the same program, its `Q4_K` projections as the file stores them (ADR-0012 amendment of 2026-12-19); the
        // BF16 assistant is the operator's `--drafter-id`. **NemoChonk Nano drafts with its own prediction head** inside the
        // Nano engine (ADR-0016 amendment of 2026-12-24); the catalogue matches it to Nano's files alone
        return &[
            SERVING_DSPINE_STOCK,
            SERVING_DSPINE,
            SERVING_BIELIK_DFLASH[0],
            SERVING_BIELIK_DFLASH[1],
            tenta_serving::dflash::SERVING_GEMMA4_DFLASH,
            tenta_serving::dflash::SERVING_GEMMA4_12B_DFLASH,
            tenta_serving::dflash::SERVING_QWEN4_DFLASH,
            tenta_serving::dflash::SERVING_MUSE_GLIMMER_DFLASH,
            tenta_serving::dflash::SERVING_NEMOCHONK_MTP,
            SERVING_DEFAULT,
        ];
    }
    // **AMD drafts Qwen 3.8 27B with DFlash 2 by default** (owner, 2026-12-09, once the round gate's adaptive verify
    // landed): on one R9700 it is level with DSpine at 32 clients and 25 % and 23 % faster at 8 and 1
    // (`evidence/TF-P02-104/adaptive-verification-amd-20261209.md`); DSpine stays the operator's `--drafter-id`.
    // **Qwen4 35B-A3B drafts with its DFlash 2 drafter beside the mixed engine's routed stream** (TF-P02-140), which
    // hosts it whole on one card or split by key heads over an in-process tensor pair (a span by layers or a member
    // attaches none; a group past its two key heads leaves it out, `drafter_key_heads_short`); the catalogue matches each
    // drafter to its own classes alone
    // **Gemma 4 12B drafts with its own z-lab drafter on AMD by default** (ADR-0016 amendment of 2026-12-16, decision 8):
    // whole on one card and split by key heads over its sequence-sliced pair, the words it never proposes masked out of
    // its head; texts equal to speculation off, eight clients 27 % and 17 % faster
    // **Muse Glimmer drafts with Meta's INT4 drafter in Gemma 4's program on AMD** (ADR-0016 amendment of 2026-12-19):
    // its `Q4_K` projections as the GGUF stores them, on one card; the BF16 assistant is the operator's `--drafter-id`
    // **NemoChonk Nano drafts with its own prediction head on AMD's pair** (ADR-0016 amendment of 2026-12-24)
    if backend == Backend::Amd {
        return if host.hosted() {
            &[
                tenta_serving::dflash::SERVING_GEMMA4_DFLASH,
                tenta_serving::dflash::SERVING_GEMMA4_12B_DFLASH,
                tenta_serving::dflash::SERVING_QWEN4_DFLASH,
                tenta_serving::dflash::SERVING_MUSE_GLIMMER_DFLASH,
                tenta_serving::dflash::SERVING_NEMOCHONK_MTP,
                SERVING_DEFAULT,
            ]
        } else {
            &[
                tenta_serving::dflash::SERVING_GEMMA4_DFLASH,
                tenta_serving::dflash::SERVING_GEMMA4_12B_DFLASH,
                SERVING_DEFAULT,
            ]
        };
    }
    // a file whose head the backend's DSpine drafter cannot read keeps DFlash 2 ([`drafts_for_target`])
    if runs_drafter_kind(backend, DrafterKind::DSpine)
        && targets
            .iter()
            .all(|target| drafts_for_target(backend, DrafterKind::DSpine, target.class.kind))
    {
        &[SERVING_DSPINE, SERVING_DEFAULT]
    } else if nvidia_hosts_gemma4_drafter(backend, hosted) {
        // **Gemma 4 31B drafts by default on AMD (above), on one NVIDIA card and on an NVIDIA tensor group** (ADR-0016
        // amendment of 2026-12-07): its DFlash
        // drafter inside Gemma's program of the dense engine; **so does Qwen4 35B-A3B**, its DFlash 2 drafter a child of the
        // `Stream` program (ADR-0016 amendment of 2026-12-09); the catalogue matches each to its own classes alone, and the
        // serving default stays last, where its stock twin is found
        // **Gemma 4 12B drafts with its own z-lab drafter on NVIDIA alone** (ADR-0016 amendment of 2026-12-16), on one
        // card and on a pair of sequence slices
        // **NemoChonk Nano drafts with its own prediction head** on one card or on the last of a span by layers (ADR-0016
        // amendment of 2026-12-24)
        &[
            tenta_serving::dflash::SERVING_GEMMA4_DFLASH,
            tenta_serving::dflash::SERVING_GEMMA4_12B_DFLASH,
            tenta_serving::dflash::SERVING_QWEN4_DFLASH,
            tenta_serving::dflash::SERVING_NEMOCHONK_MTP,
            SERVING_DEFAULT,
        ]
    } else if backend.is_nvidia() {
        &[
            tenta_serving::dflash::SERVING_NEMOCHONK_MTP,
            SERVING_DEFAULT,
        ]
    } else {
        &[SERVING_DEFAULT]
    }
}

/// **What each card of a group holds of a drafter split over it while it serves, and the drafter
/// card's load-time peak past its share** (`(charges, peak)`): AMD's DSpine split
/// (`capability::dspine_split_device_bytes`); `None` for every other backend and kind.
pub(crate) fn drafter_split_device_bytes(
    backend: Backend,
    drafter: &DrafterSizing<'_>,
    seats: usize,
    ranks: usize,
) -> Option<std::io::Result<(Vec<u64>, u64)>> {
    match (backend, drafter) {
        (Backend::Amd, DrafterSizing::DSpine(shape)) => {
            Some(if crate::precision::names_pool_accounting() {
                tenta_backend_amd::plugin::capability::dspine_split_one_budget_bytes(
                    shape,
                    seats,
                    prefill_chunk_tokens(),
                    ranks,
                )
            } else {
                tenta_backend_amd::plugin::capability::dspine_split_device_bytes(
                    shape,
                    seats,
                    prefill_chunk_tokens(),
                    ranks,
                )
            })
        }
        _ => {
            let _ = (drafter, seats, ranks);
            None
        }
    }
}

/// **Whether `backend` splits a DFlash drafter over a tensor group of `ranks` by key heads, each rank's share holding its
/// contexts** (AMD's Gemma 4 drafter and its routed stream's shared DFlash 2 drafter over a pair,
/// `capability::dflash_splits_by_key_heads`).
pub(crate) fn drafter_splits_by_key_heads(
    backend: Backend,
    shape: &tenta_serving::dflash::DFlashShape,
    ranks: usize,
) -> bool {
    backend == Backend::Amd
        && tenta_backend_amd::plugin::capability::dflash_splits_by_key_heads(shape, ranks)
}

/// **The load-time peak a DFlash drafter split by key heads holds on its card past its share** (AMD's Gemma 4 drafter over
/// a pair: the whole drafter from its load to the attach that cuts it), zero where `backend` does not split it.
pub(crate) fn drafter_split_load_peak(
    backend: Backend,
    (shape, projections): (
        &tenta_serving::dflash::DFlashShape,
        tenta_serving::dflash::DFlashEncoding,
    ),
    seats: usize,
    ranks: usize,
    window: usize,
) -> u64 {
    if !drafter_splits_by_key_heads(backend, shape, ranks) {
        return 0;
    }
    tenta_backend_amd::plugin::capability::dflash_key_head_split_peak(
        (shape, projections),
        seats,
        prefill_chunk_tokens(),
        ranks,
        window,
    )
    .unwrap_or(0)
}

/// **Whether a DFlash drafter is left out of a tensor group of `ranks` on `backend`** because its key heads do not cover
/// the group (the coordinator's rule of 2026-12-12: no rank's share past its key heads, no slice program for a drafter
/// nothing runs): AMD's Gemma 4 drafter (a shape whose layers attend under their own windows) over more cards than it
/// has key heads.
pub(crate) fn drafter_key_heads_short(
    backend: Backend,
    shape: &tenta_serving::dflash::DFlashShape,
    ranks: usize,
) -> bool {
    backend == Backend::Amd && ranks > 1 && shape.has_layer_windows() && shape.kv_heads < ranks
}

/// **Why `backend`'s in-process tensor group of a model of `shape` attaches no DFlash drafter yet**, `None` where it
/// attaches one: NVIDIA's routed stream group builds no drafter (`tenta_backend_nvidia::tp::tensor_group_drafter_gap`,
/// a missing feature, never a refusal), so the plan takes no drafter for it and no rank is charged a share. AMD's groups
/// and every other backend answer `None` (AMD leaves a drafter out by its key heads instead,
/// [`drafter_key_heads_short`]).
pub(crate) fn group_drafter_gap(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
) -> Option<String> {
    match backend {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => tenta_backend_nvidia::tp::tensor_group_drafter_gap(shape),
        _ => {
            let _ = shape;
            None
        }
    }
}

pub(crate) fn drafter_group_device_bytes(
    backend: Backend,
    drafter: &DrafterSizing<'_>,
    seats: usize,
    ranks: usize,
    target: DrafterTarget<'_>,
) -> Option<Vec<u64>> {
    let _ = target;
    match (backend, drafter) {
        // the drafter on the last card, the halves of its feed-forwards on rank zero (the pair's
        // first card held 710,246,400 bytes of them that no part counted, 2026-11-13)
        (Backend::Amd, DrafterSizing::DFlash(shape, products)) if ranks > 1 => {
            // under the one byte budget a ring is a record of a card's `P`: the fixed part alone is charged
            if crate::precision::names_pool_accounting() {
                tenta_backend_amd::plugin::capability::dflash_group_one_budget_bytes(
                    shape,
                    products.projections,
                    seats,
                    prefill_chunk_tokens(),
                    ranks,
                    usize::try_from(target.window).unwrap_or(usize::MAX),
                )
                .ok()
            } else {
                tenta_backend_amd::plugin::capability::dflash_group_device_bytes(
                    shape,
                    products.projections,
                    seats,
                    prefill_chunk_tokens(),
                    ranks,
                    usize::try_from(target.window).unwrap_or(usize::MAX),
                )
                .ok()
            }
        }
        // **Gemma 4's or Muse Glimmer's drafter split over an NVIDIA group** (vLLM's layout): each rank's share, the head's buffers on rank
        // zero; a group's ranks are never one budget, so each share holds its contexts and rings whole at the attach
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (Backend::Nvidia, DrafterSizing::DFlash(shape, products))
            if shape.has_layer_windows() || products.muse_glimmer =>
        {
            (0..ranks)
                .map(|rank| {
                    tenta_backend_nvidia::dense::drafter_device_bytes(
                        shape,
                        if products.muse_glimmer {
                            tenta_backend_nvidia::dense::DrafterProducts::muse_glimmer(
                                products.projections,
                            )
                        } else {
                            tenta_backend_nvidia::dense::DrafterProducts::Q8
                        },
                        (
                            seats,
                            nvidia_drafter_rows(target, ranks as u64),
                            usize::try_from(target.window).unwrap_or(usize::MAX),
                        ),
                        (rank, ranks),
                        target.unified,
                        false,
                    )
                    .ok()
                })
                .collect()
        }
        // **NemoChonk Nano's own head over an NVIDIA group**: every card its share of the matrices, the rings and the readouts
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (
            Backend::Nvidia,
            DrafterSizing::NanoMtp {
                head: Some(head),
                embedded: false,
                ..
            },
        ) if ranks > 1 => tenta_backend_nvidia::plugin::nano_group_head_bytes(head, ranks)
            .ok()
            .map(|own| vec![own; ranks]),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (Backend::Nvidia, DrafterSizing::DFlash(shape, _)) => {
            tenta_backend_nvidia::engine::dflash_group_device_bytes(
                shape,
                tenta_backend_nvidia::engine::dflash_pool_rings(seats),
                nvidia_drafter_rows(target, ranks as u64),
                ranks,
                target.window,
            )
        }
        _ => {
            let _ = (drafter, seats, ranks);
            None
        }
    }
}

/// **How much prefill padding the slot derivation counts a slot for on `backend`**
/// (`slots::reference_blocks`' `padding_cap`). Admission promises a request the whole prefill padding
/// where its backend's snapshot store does not snapshot inside a pass (`execute.rs::opening_padding`),
/// and the AMD pair is the backend where that was measured to matter: counting 256 of a 2,048-token
/// padding derived 79 slots for 49-block requests while admission promised each 128-160 blocks, and the
/// drafter's rings left a pool of 3,973 blocks (TF-P02-104, 2026-11-06). **Every other backend keeps the
/// derivation it had** ([`slots::REFERENCE_CHUNK`]): the CPU, the Apple GPU and NVIDIA are not changed
/// by it and have not been measured with it.
pub(crate) fn reference_padding_cap(backend: Backend) -> usize {
    match backend {
        Backend::Amd => usize::MAX,
        _ => tenta_serving::slots::REFERENCE_CHUNK,
    }
}

/// **The bytes of the device's one byte budget one drafting seat's records take on `backend`** (the ring rule of
/// 2026-11-19: what a request that may draft asks room for beside its promise), each backend's own figure: NVIDIA's
/// DFlash ring record in whole map granules (`dflash_ring_record_bytes`, 83,886,080 B for the 27B's DFlash 2), AMD's
/// DFlash ring record for appends of the serving pass and its DSpine ring record (`ring_record_bytes`), the Apple GPU's
/// DFlash ring (`dflash_ring_bytes`; its DSpine drafter beside a streamed hybrid is refused by name, and its MTP head's
/// caches are not yet stated) and what a drafting seat of NemoChonk Nano keeps (`capability::NANO_DRAFTING_BYTES`). `None` for
/// a backend or a kind whose rings are no records of the budget.
///
/// **Not counted yet, said:** NVIDIA's verify lane of a drafting seat (100,663,296 B mapped on the 27B, the 3090's
/// figure): the backend states no per-seat figure for it that the host can ask before a load, so the ask is the ring
/// alone there until its session adds the row.
///
/// **A figure a card** (AMD's helper of 1f078b9a2, `drafter_ring_record_bytes_by_rank`): one figure is the record on
/// the drafter's own card (one card, or a group's last: a DFlash drafter, a DSpine drafter the group did not split);
/// `split_ranks` is the group's size where the group REALLY split a DSpine drafter (its plan carries a share a rank,
/// never the flag alone), and the answer is then one figure a rank, in rank order. A split the shares cannot cut is
/// the helper's refusal and answers no figure, never a wrong one.
pub(crate) fn drafter_seat_record_bytes(
    backend: Backend,
    drafter: &DrafterSizing<'_>,
    split_ranks: Option<usize>,
) -> Option<Vec<u64>> {
    use tenta_backend_amd::plugin::capability::{
        DrafterRingKind, drafter_ring_record_bytes_by_rank,
    };
    match (backend, drafter) {
        // Muse Glimmer's drafter, laid by the dense engine as five non-causal sliding layers whose rings pack its arenas'
        // extents, asks what that drafter charges a seat (62,914,560 B; the review of 4c2748e3a, its H4: priced as the
        // hybrid ring before, 83,886,080); a shared drafter whose every layer slides maps a ring a seat (Qwen4's DFlash
        // 2: 11,141,120 B packed, six granules); every other DFlash drafter its ring
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (Backend::Nvidia, DrafterSizing::DFlash(shape, products)) => Some(vec![
            products
                .muse_glimmer
                .then(|| tenta_backend_nvidia::dense::layered_seat_ring_record_bytes(shape))
                .flatten()
                .or_else(|| {
                    tenta_backend_nvidia::engine::shared_dflash_seat_record_bytes(
                        shape,
                        NVIDIA_MAP_GRANULE_BYTES,
                    )
                })
                .unwrap_or_else(|| {
                    tenta_backend_nvidia::engine::dflash_ring_record_bytes(
                        shape,
                        NVIDIA_MAP_GRANULE_BYTES,
                    )
                }),
        ]),
        // the mixed engine's shared DFlash 2 drafter (every layer sliding, Qwen4's) maps a ring a seat in a piece of its
        // own over every layer; every other DFlash drafter its ring
        // (split over a pair by key heads: every rank maps its share's ring)
        (Backend::Amd, DrafterSizing::DFlash(shape, _))
            if split_ranks.is_some_and(|ranks| {
                tenta_backend_amd::plugin::capability::stream_dflash_splits(shape, ranks)
            }) =>
        {
            tenta_backend_amd::plugin::capability::stream_split_seat_record_bytes(
                shape,
                split_ranks.unwrap_or(1),
            )
        }
        (Backend::Amd, DrafterSizing::DFlash(shape, _)) => {
            tenta_backend_amd::plugin::capability::shared_drafter_seat_record_bytes(shape)
                .map_or_else(
                    || {
                        drafter_ring_record_bytes_by_rank(
                            DrafterRingKind::DFlash {
                                shape,
                                append_rows: prefill_chunk_tokens(),
                            },
                            1,
                        )
                        .ok()
                    },
                    |record| Some(vec![record]),
                )
        }
        (Backend::Amd, DrafterSizing::DSpine(shape)) => drafter_ring_record_bytes_by_rank(
            DrafterRingKind::DSpine {
                shape,
                split: split_ranks.is_some(),
            },
            split_ranks.unwrap_or(1),
        )
        .ok(),
        // the Apple GPU's DFlash ring a seat, a record of `P` under one budget (the Mac's figures of 2026-11-21: every
        // layer's key and value ring buffers grow by one ring's positions a seat, `layers x 2 x 4,096 x kv_width x 2`)
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (Backend::AppleGpu, DrafterSizing::DFlash(shape, _)) => {
            Some(vec![apple_dspine::dflash_ring_bytes(shape)])
        }
        // **and its DSpine ring a seat, a record of `P` too** (the Mac's 27B at --vram 12GiB, 2026-11-21: the floor carried
        // the seat's records and no ring, the ring took 251,658,240 B of `P` and every verify was refused for its
        // checkpoint's room): every drafter layer's keys and values over its ring's positions at f16
        // (`apple_dspine::dspine_ring_bytes`: 5 x 2 x 12,288 x 1,024 x 2 on the 27B)
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (Backend::AppleGpu, DrafterSizing::DSpine(shape)) => {
            Some(vec![apple_dspine::dspine_ring_bytes(shape)])
        }
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (Backend::AppleGpu, DrafterSizing::NanoMixer { .. }) => Some(vec![NANO_MIXER_SEAT_BYTES]),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (Backend::AppleGpu, DrafterSizing::NanoMtp { .. }) => Some(vec![
            tenta_backend_apple_gpu::capability::NANO_DRAFTING_BYTES,
        ]),
        _ => None,
    }
}

/// **The pool blocks whose room one drafter ring's records take, counted card by card**: `records` is
/// [`drafter_seat_record_bytes`]'s answer and `block_bytes` what one block of the model's pool costs on each card
/// that holds it, in the same order (a group's ranks, a span's stages, or the one card). A block given back frees on
/// a card only that card's share, so each card needs its record over its own block bytes, rounded up, and the ask is
/// the most any card needs. One figure is the record on the LAST card (the drafter's). `None` where the two do not
/// line up or a card that holds a record holds no part of a block: the ask is then not made, never guessed.
pub(crate) fn ring_blocks_by_card(records: &[u64], block_bytes: &[u64]) -> Option<usize> {
    let on_card = |record: u64, block: u64| -> Option<u64> {
        match (record, block) {
            (0, _) => Some(0),
            (_, 0) => None,
            (record, block) => Some(record.div_ceil(block)),
        }
    };
    let most = match records {
        [] => None,
        [record] => on_card(*record, *block_bytes.last()?),
        records if records.len() == block_bytes.len() => records
            .iter()
            .zip(block_bytes)
            .map(|(record, block)| on_card(*record, *block))
            .try_fold(0_u64, |most, blocks| Some(most.max(blocks?))),
        _ => None,
    }?;
    usize::try_from(most).ok().filter(|blocks| *blocks > 0)
}

/// The granule the NVIDIA engine maps its one-budget records in (its `ALLOCATION_GRANULE`, 2 MiB).
#[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
const NVIDIA_MAP_GRANULE_BYTES: u64 = 2 << 20;

/// **The drafter rings `backend` is charged for beside `seats` seats for a drafter of `kind`**, as the start line
/// states them: the NVIDIA pool and the AMD pool (`dflash_pool_rings`, each backend's own count), a DSpine drafter's
/// pool of eight on AMD and on the Apple GPU (`dspine_pool_rings`, each backend's own); every other backend and kind
/// still sizes a drafter a seat.
pub(crate) fn drafter_rings(
    backend: Backend,
    kind: Option<tenta_serving::dflash::DrafterKind>,
    seats: usize,
) -> usize {
    use tenta_serving::dflash::DrafterKind;
    match (backend, kind) {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (Backend::Nvidia, _) => tenta_backend_nvidia::engine::dflash_pool_rings(seats),
        (Backend::Amd, Some(DrafterKind::DSpine)) => {
            tenta_backend_amd::kernels::dspine::dspine_pool_rings(seats)
        }
        (Backend::Amd, _) => tenta_backend_amd::plugin::capability::dflash_pool_rings(seats),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (Backend::AppleGpu, Some(DrafterKind::DSpine)) => apple_dspine::dspine_pool_rings(seats),
        _ => seats,
    }
}

/// Rings kept after attachment, separately from the seat count used to plan a drafter.
pub(crate) fn attached_drafter_rings(
    backend: Backend,
    kind: Option<tenta_serving::dflash::DrafterKind>,
    seats: usize,
    tensor_group: bool,
) -> usize {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend.is_nvidia() && kind == Some(tenta_serving::dflash::DrafterKind::Mtp) {
        return if tensor_group {
            tenta_backend_nvidia::nano_group::NANO_GROUP_HEAD_RINGS
        } else {
            0
        };
    }
    #[cfg(not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))))]
    let _ = tensor_group;
    drafter_rings(backend, kind, seats)
}

/// **The device bytes a pinned drafter's attach adds on its card on `backend`** (TF-P02-026, owner decision of
/// 2026-11-13), after the target's pool is cut: on AMD, a DFlash or DSpine drafter's
/// - **append rows** where its target lends it none (`own_rows`: a tensor group, a pipeline stage, a member;
///   a drafter split over a group carries them in its rank shares instead): the tile, part, key and value
///   rows and the stash of a prompt pass ([`prefill_chunk_tokens`]), which one whole card lends from its
///   target's feed-forward rows;
/// - **MXFP4 copy of the card's share of the head** (`vocabulary` rows of `hidden` over `ranks` cards) under the
///   lossy decode head alone ([`crate::precision::plan_lossy_head`]), whose verify passes read it; every other
///   draft reads the target's own head.
///
/// Nothing for any other drafter or backend (the Apple GPU DSpine attach builds its walk tables into the host
/// memory its device charge already counts, its chunk scratch inside that charge's allowance).
pub(crate) fn drafter_attach_bytes(
    backend: Backend,
    drafter: &DrafterSizing<'_>,
    (vocabulary, hidden, ranks): (u64, u64, u64),
    own_rows: bool,
) -> u64 {
    let copy = || {
        if crate::precision::plan_lossy_head() {
            tenta_backend_amd::plugin::capability::lossy_head_copy_device_bytes(
                vocabulary, hidden, ranks,
            )
        } else {
            0
        }
    };
    match (backend, drafter) {
        (Backend::Amd, DrafterSizing::DFlash(shape, _)) => {
            let rows = if own_rows {
                tenta_backend_amd::plugin::capability::dflash_unlent_device_bytes(
                    shape,
                    prefill_chunk_tokens(),
                )
                .unwrap_or(0)
            } else {
                0
            };
            copy().saturating_add(rows)
        }
        (Backend::Amd, DrafterSizing::DSpine(shape)) => {
            let rows = if own_rows {
                tenta_backend_amd::plugin::capability::dspine_unlent_device_bytes(
                    shape,
                    prefill_chunk_tokens(),
                )
            } else {
                0
            };
            copy().saturating_add(rows)
        }
        _ => 0,
    }
}

/// **The least pool a card of a model keeps beside an unwritten `drafter`** where one request is `positions` positions long,
/// zero where a backend states none. NemoChonk Nano's head on two R9700s stays only where the pool beside it has the records
/// of sixteen seats and the blocks of that request: beside the `UD-Q3_K_XL` file and the vision tower the head leaves 271 MB,
/// and 2.6 GB without it (`evidence/TF-P02-142/amd-mtp-20261225.md`).
pub(crate) fn pool_a_drafter_drafts_in(
    backend: Backend,
    drafter: &DrafterSizing<'_>,
    positions: usize,
) -> std::io::Result<u64> {
    match (backend, drafter) {
        (Backend::Amd, DrafterSizing::NanoMtp { .. }) => {
            tenta_backend_amd::plugin::capability::nano_drafting_budget(positions)
        }
        // the pool is cut before the head's rows are in its extents
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (Backend::AppleGpu, DrafterSizing::NanoMixer { .. }) => Ok(nano_mixer_budget(positions)),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (Backend::AppleGpu, DrafterSizing::NanoMtp { .. }) => Ok(
            tenta_backend_apple_gpu::capability::nano_drafting_budget(positions),
        ),
        _ => Ok(0),
    }
}

/// **The host bytes a pinned drafter holds on `backend`** (TF-P02-095): its host tables — a DFlash 2
/// drafter's two selector codebooks — which placement charges to the host tier as
/// [`drafter_device_bytes`] is charged to the card; a MTP head holds [`MTP_HOST_BYTES`], NemoChonk Nano's none but on AMD,
/// where the rows the target leaves for it beside `seats` seats lie in host memory. `None` for a backend that runs no
/// drafter of this kind.
pub(crate) fn drafter_host_bytes(
    backend: Backend,
    drafter: &DrafterSizing<'_>,
    seats: usize,
) -> Option<std::io::Result<u64>> {
    match (backend, drafter) {
        (Backend::Amd, DrafterSizing::DFlash(shape, _)) => {
            Some(tenta_backend_amd::plugin::capability::dflash_drafter_host_bytes(shape))
        }
        (Backend::Amd, DrafterSizing::DSpine(shape)) => {
            Some(tenta_backend_amd::plugin::capability::dspine_drafter_host_bytes(shape))
        }
        (Backend::Cpu, _) => None,
        (Backend::Amd, DrafterSizing::NanoMtp { image_bytes, .. }) => Some(
            tenta_backend_amd::plugin::capability::nano_head_bytes(*image_bytes, seats)
                .map(|[_card, host]| host),
        ),
        #[cfg(any(
            all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"),
            all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))
        ))]
        (_, DrafterSizing::NanoMtp { .. }) => Some(Ok(0)),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (Backend::AppleGpu, DrafterSizing::NanoMixer { .. }) => Some(Ok(0)),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        (Backend::AppleGpu, DrafterSizing::Mtp { .. }) => Some(Ok(MTP_HOST_BYTES)),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        // The codebooks (and DSpine's walk tables) sit in unified memory beside the card's part and are
        // charged with it ([`dflash_apple_device_bytes`], `apple_dspine::dspine_device_bytes`);
        // the host tier has no room on this backend.
        (Backend::AppleGpu, DrafterSizing::DFlash(..) | DrafterSizing::DSpine(_)) => Some(Ok(0)),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        // The engine's copies of the selector's codebooks, on any card: the sealed image the load reads out is given
        // back once the attach wrote it to the card, so no host copy of it is held while the drafter serves.
        (Backend::Nvidia, DrafterSizing::DFlash(shape, _)) => {
            Some(Ok(tenta_backend_nvidia::engine::dflash_host_bytes(shape)))
        }
        _ => None,
    }
}

/// **The page-locked host bytes a drafter's tables take that the card reads in place, at a window of `window` positions**,
/// on each card that holds a share of it: NVIDIA's DFlash drafters whose layers attend under their own windows keep their
/// two rotary tables there (`tenta_backend_nvidia::dense::drafter_table_bytes`, the target's angle tables' road), and so
/// does Muse Glimmer's drafter, the same layered drafter cut by its one radius;
/// zero for every other drafter and backend. Registered memory, so a placement counts it on the host tier.
pub(crate) fn drafter_mapped_host_bytes(
    backend: Backend,
    drafter: &DrafterSizing<'_>,
    window: u64,
) -> u64 {
    match (backend, drafter) {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (Backend::Nvidia, DrafterSizing::DFlash(shape, products))
            if shape.has_layer_windows() || products.muse_glimmer =>
        {
            tenta_backend_nvidia::dense::drafter_table_bytes(
                shape,
                usize::try_from(window).unwrap_or(usize::MAX),
            )
        }
        _ => {
            let _ = window;
            0
        }
    }
}

/// **The weight bytes the weight split reads for `artifact`** (`tenta_serving::placement::weights_split_of_reports`'s
/// `arena`, of which it keeps `working.host_resident_weight_bytes` off the card): the weights a backend answers it
/// uploads (ABI 57, `WorkingSetRepr::device_weight_bytes` above zero, priced beside the model's manifest), the
/// host-resident part added back for the split to take off; the manifest's weight arena for a backend or a model that
/// answers none.
pub(crate) fn weights_the_split_reads(
    artifact: &impl crate::plugin_session::PlanModel,
    working: &tenta_serving::plugin::WorkingSetRepr,
) -> u64 {
    weights_the_backend_answered(working).unwrap_or_else(|| artifact.weight_arena_bytes())
}

/// **The weights a backend answered it uploads, as the split reads them** (ABI 57): `device_weight_bytes` with the
/// host-resident part added back for the split to take off; `None` for zero, the manifest's arena, so the host keeps its
/// own figure.
pub(crate) const fn weights_the_backend_answered(
    working: &tenta_serving::plugin::WorkingSetRepr,
) -> Option<u64> {
    if working.device_weight_bytes == 0 {
        return None;
    }
    Some(
        working
            .device_weight_bytes
            .saturating_add(working.host_resident_weight_bytes),
    )
}

/// **The weights a model holds on its card, as a server of several models places them** (the 3090's two-model check of
/// 2026-11-18: the several-model road priced NVIDIA's weights from the manifest arena, a 27B 475 MB over and a 0.8B
/// 268 MB under what it holds, its tied head in no arena): the weights any backend answers it uploads (ABI 57
/// `device_weight_bytes` above zero; NVIDIA since its pricing word, AMD for every model since 2117c5968), the one figure
/// the one-model road splits by ([`weights_the_split_reads`]), less the embedding rows the working set keeps in host
/// memory (the 27B beside the 0.8B priced its 715 MB embedding on the card while its load kept it in host memory, the
/// card's gap -799 MB and `P` 132 MB, too small to seat either model); the manifest's resident arena where a backend
/// answers zero.
pub(crate) fn weights_held_on_card(
    artifact: &crate::plugin_session::PreparedModel,
    working: &tenta_serving::plugin::WorkingSetRepr,
) -> u64 {
    weights_on_card_beside(artifact.resident_weight_bytes(), working)
}

/// [`weights_held_on_card`] over the manifest's resident arena `resident`: the backend's answer
/// ([`weights_the_backend_answered`]) less the host-resident part, else `resident`. The speech road's fit reads it too.
pub(crate) const fn weights_on_card_beside(
    resident: u64,
    working: &tenta_serving::plugin::WorkingSetRepr,
) -> u64 {
    match weights_the_backend_answered(working) {
        Some(weights) => weights.saturating_sub(working.host_resident_weight_bytes),
        None => resident,
    }
}

/// **Whether the executor's logits allocation (the composition's ABI output buffer) is the card's memory** (AMD's H5 of
/// 2026-11-16): AMD allocates it in host memory, charged under `--ram`; every other backend's is taken off `P`.
pub(crate) const fn executor_output_on_card(backend: Backend) -> bool {
    !matches!(backend, Backend::Amd)
}

/// **Whether a group 30 export stages its whole image in host memory beside the tier's copy** (TF-P02-125's staging
/// charge): AMD reads windows straight from the card through its SDMA staging banks since e8e275151 and stages none (its
/// banks are host memory it answers in `host_held_bytes`); every other backend stages the image it exports.
pub(crate) const fn stages_transfer_images(backend: Backend) -> bool {
    !matches!(backend, Backend::Amd)
}

/// **Whether host card `card` of `backend` shares the host's memory, by one rule** (the load stage's row,
/// [`target_load_stage_bytes`], and the NVIDIA drafter's granule, [`DrafterTarget::unified`]): on NVIDIA the driver's
/// `integrated` attribute of the card's ordinal ([`nvidia_driver_ordinal`]), else the architecture's
/// `Target::shares_host_memory`, else discrete, so a card nothing could be read of is priced as a discrete card (over
/// what an integrated card takes, never under) and never refused a start. Read before any reading of the card's memory,
/// so the start's order does not change. A query that fails, or that disagrees with the architecture, is said on stderr
/// once a card. `false` on every other backend.
pub(crate) fn card_shares_host_memory(backend: Backend, card: u64) -> bool {
    match backend {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => {
            let asked = || -> Result<(std::sync::Arc<tenta_backend_nvidia::driver::Driver>, u32), String> {
                let ordinal = nvidia_driver_ordinal(card)
                    .ok_or_else(|| format!("card {card} has no driver ordinal"))?;
                let driver = tenta_backend_nvidia::driver::Driver::load()
                    .map_err(|error| error.to_string())?;
                Ok((driver, ordinal))
            };
            let capability = asked().and_then(|(driver, ordinal)| {
                driver
                    .compute_capability(ordinal)
                    .map_err(|error| error.to_string())
            });
            let by_architecture = capability.as_ref().ok().map(|capability| {
                tenta_backend_nvidia::kernel::Target::of_capability(*capability)
                    .is_some_and(tenta_backend_nvidia::kernel::Target::shares_host_memory)
            });
            let integrated = asked().and_then(|(driver, ordinal)| {
                driver
                    .integrated(ordinal)
                    .map_err(|error| error.to_string())
            });
            let unified = memory_shared_by(integrated.as_ref().ok().copied(), by_architecture);
            if capability.is_err() || integrated.is_err() || by_architecture != Some(unified) {
                static SAID: std::sync::Mutex<std::collections::BTreeSet<u64>> =
                    std::sync::Mutex::new(std::collections::BTreeSet::new());
                if SAID.lock().is_ok_and(|mut said| said.insert(card)) {
                    let ordinal = nvidia_driver_ordinal(card)
                        .map_or_else(|| "none".to_owned(), |ordinal| ordinal.to_string());
                    let architecture = match &capability {
                        Ok((major, minor)) => format!("sm_{major}{minor} {by_architecture:?}"),
                        Err(error) => format!("unread, {error}"),
                    };
                    let attribute = match &integrated {
                        Ok(answer) => answer.to_string(),
                        Err(error) => format!("error, {error}"),
                    };
                    eprintln!(
                        "tenta card_memory: card={card} ordinal={ordinal} taken as {} (driver integrated: {attribute}; \
                         architecture: {architecture})",
                        if unified { "unified" } else { "discrete" },
                    );
                }
            }
            unified
        }
        _ => {
            let _ = card;
            false
        }
    }
}

/// [`card_shares_host_memory`]'s rule over what was read: the driver's `integrated` attribute where it was read, else the
/// architecture's answer, else discrete.
#[cfg_attr(
    not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))),
    allow(dead_code)
)]
const fn memory_shared_by(integrated: Option<bool>, by_architecture: Option<bool>) -> bool {
    match (integrated, by_architecture) {
        (Some(integrated), _) => integrated,
        (None, Some(by_architecture)) => by_architecture,
        (None, None) => false,
    }
}

/// **What a target model's load holds past its steady charge from its first chunk to the end of its seal**, `(card,
/// host)` bytes for a model whose manifest's resident arena is `resident` bytes: a backend that stages group 13's chunks
/// in an arena of that whole length and builds its weights from it at the seal holds both together until the seal ends
/// (NVIDIA, by Spark's reading of 2026-11-19 on the GB10: about 38 GB against 19.4 GB of weights for the 27B Q4_K_M); on
/// a card that shares the host's memory the arena is the card's memory, on a discrete card host memory. **NVIDIA stages
/// only where `whole_arena`** (a load spanned over several cards): every load of one card places each weights write in
/// its engine's buffers as it arrives and holds its constants alone (Spark, 2026-12-07: the 27B Q4_K_M's start held
/// 4.5 GB of host memory at its peak where it held 22.3 GB; Gemma 4's program since the same series). **A row a
/// backend, each stated by its own session from its code**: `(0, 0)` for AMD, the Apple GPU and the CPU until theirs
/// answer. The host holds the instant to the device's room before the load
/// ([`crate::memory_ceiling::LoadPeak`]). **Whether the card's memory is the host's** is, for this row, the driver's
/// `integrated` attribute where it is read (the backend keys its arena's side on it; the ceiling's own unified flag
/// stays on the architecture, [`discrete_by_architecture`]), asked of the card the load begins on at the driver's
/// ordinal for it ([`nvidia_driver_ordinal`]); the architecture's `Target::shares_host_memory` where the attribute
/// cannot be read; and **discrete where neither can** (a stage in host memory is printed and never refused, so a card
/// nothing could be read of is never refused a start: the review of 95572f781, the first reading's size heuristic
/// calls a 24 GB card on a host of 48 GB or less unified). The first version asked the attribute with the host's own
/// card number, which on NVIDIA is the ordinal plus one: on the GB10 (card 1, ordinal 0) the query failed as an
/// invalid device, the failure was read as "discrete", and its five starts of 2026-11-19 ran the discrete row. **A
/// query that fails, or that disagrees with the architecture, is said on stderr once a card, with the card and the
/// ordinal asked, never mapped silently to an answer.**
pub(crate) fn target_load_stage_bytes(
    backend: Backend,
    resident: u64,
    card: u64,
    whole_arena: bool,
) -> (u64, u64) {
    match backend {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia if whole_arena => {
            let unified = card_shares_host_memory(backend, card);
            if unified {
                (resident, 0)
            } else {
                (0, resident)
            }
        }
        _ => {
            let _ = (resident, card, whole_arena);
            (0, 0)
        }
    }
}

/// **The NVIDIA driver's ordinal of the host's card number `card`**: the backend lists its cards by a physical id that
/// is the CUDA ordinal plus one (`plugin::executor::physical_of`, private to the backend), and the host's card numbers
/// are those ids; `None` for a card numbered zero, which that backend never lists. A driver call asked the host's
/// number asks the next card, or an invalid device on the last.
#[cfg_attr(
    not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))),
    allow(dead_code)
)]
pub(crate) fn nvidia_driver_ordinal(card: u64) -> Option<u32> {
    card.checked_sub(1)
        .and_then(|ordinal| u32::try_from(ordinal).ok())
}

/// **What a vision tower's load holds past its steady charge until its seal ends**, `(card, host)` bytes for a tower
/// whose weights span is `span` bytes: AMD's tower stages the whole BF16 span in a host vector from its first chunk and
/// converts every plane into a second source of about the span at the seal while the staged copy still lives (AMD's
/// reading of 2026-11-19, `VisionCut::new` and `source_of`), so its host peak is twice the span, in no placement
/// report; `(0, 0)` for every other backend until its session says otherwise. To go with AMD's own slice that
/// converts plane by plane as chunks land.
pub(crate) const fn tower_load_stage_bytes(backend: Backend, span: u64) -> (u64, u64) {
    match backend {
        Backend::Amd => (0, span.saturating_mul(2)),
        _ => (0, 0),
    }
}

/// Unified bytes present together while uploading a Nano release drafter. The host image
/// is released before sealing, so neither the workspace nor the target is present yet.
pub(crate) fn drafter_upload_bytes(backend: Backend, drafter: &DrafterSizing<'_>) -> u64 {
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if let (Backend::AppleGpu, DrafterSizing::NanoMixer { affine }) = (backend, drafter) {
        return tenta_serving::dflash::NanoMixerImage::upload_bytes(16_384, *affine);
    }
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    if let (
        Backend::AppleGpu,
        DrafterSizing::NanoMtp {
            embedded: true,
            image_bytes,
            ..
        },
    ) = (backend, drafter)
    {
        return nano_embedded_head_arena_bytes(*image_bytes).saturating_add(*image_bytes);
    }
    let _ = (backend, drafter);
    0
}

/// **What a pinned drafter's load holds past its steady charge until it attaches**, `(card, host)` bytes: the NVIDIA
/// DFlash drafter's sealed image (`tenta_backend_nvidia::engine::dflash_sealed_image_bytes`), read out of its arena at
/// the seal and given back once the attach wrote it to the card, so for the target's whole load and at the attach it
/// stands beside everything the drafter holds; on a card that shares the host's memory it is the card's memory, on a
/// discrete card host memory. The Apple upload ends before the target loads. It is
/// priced separately by [`drafter_upload_bytes`].
/// Zero for every other backend and drafter (AMD's split DSpine states its own peak,
/// [`drafter_split_device_bytes`]).
pub(crate) fn drafter_load_peak_bytes(backend: Backend, drafter: &DrafterSizing<'_>) -> (u64, u64) {
    match (backend, drafter) {
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        (Backend::Nvidia, DrafterSizing::DFlash(shape, products)) => {
            // the sealed image as it keeps its projections (a GGUF drafter's `Q4_K` blocks)
            let image =
                tenta_serving::dflash::image_bytes(shape, products.projections).unwrap_or(u64::MAX);
            if nvidia_unified() {
                (image, 0)
            } else {
                (0, image)
            }
        }
        _ => {
            let _ = drafter;
            (0, 0)
        }
    }
}

/// **What a vision tower will hold, planned before it is loaded** (TF-P02-136, ADR-0065 §7): what
/// every placement reading of the server counts as held beside the text model, so the slot count
/// and the pool leave the tower its room. Bytes on the device whatever the seats, a seat's bytes on
/// the device, bytes in the (pinned) host tier whatever the seats, and a seat's bytes there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TowerSizing {
    pub(crate) device_fixed: u64,
    pub(crate) device_per_seat: u64,
    pub(crate) host_fixed: u64,
    pub(crate) host_per_seat: u64,
    /// Rows of the one pool the tower's seats draw their image rows from (the encoder cache of
    /// vLLM: one budget, none a seat); zero where the backend still keeps a region a seat.
    pub(crate) pool_rows: u64,
    /// The bytes of `device_fixed` a load does not take: the rows' pool of a backend of [`ROWS_AS_PICTURES_COME`]. They
    /// are planned for, and are no part of what the card holds behind the load.
    pub(crate) not_at_the_load: u64,
    /// The most bytes of decoded pictures the process keeps for requests on their way to the tower
    /// ([`tenta_serving::pictures::MAX_PICTURE_BYTES`]): its own heap, so the device's bytes where the device is the host's
    /// memory and pageable host bytes beside a card.
    pub(crate) pictures: u64,
}

impl TowerSizing {
    /// `(device, host)` bytes the tower holds with `seats` seats.
    pub(crate) const fn at(self, seats: u64) -> (u64, u64) {
        (
            self.device_fixed
                .saturating_add(self.device_per_seat.saturating_mul(seats)),
            self.host_fixed
                .saturating_add(self.host_per_seat.saturating_mul(seats)),
        )
    }
}

/// **The backends whose engine runs NemoChonk Nano's vision tower**, by their CLI names (profile
/// `nemochonk-vision-tower`, ADR-0016 amendment of 2026-12-23). A backend is written here with the engine that computes
/// the graph and its run against the CPU oracle. The load capability is not enough to ask: a backend may answer a
/// profile it does not know with its decoders' row.
const NANO_TOWER_BACKENDS: &[&str] = &["apple-gpu", "nvidia", "amd"];

/// **The backends that pair Nano's tower with a text model cut by its layers over several cards**, by their CLI names: the
/// first card of the span reads the image rows with its embeddings, so the tower stands on that card.
const NANO_TOWER_SPAN_BACKENDS: &[&str] = &["nvidia"];

/// **The backends whose host writes the image rows into NemoChonk Nano's prompt**, by their CLI names, so that its tower may
/// stand on any card of the model: it stands on the last. AMD's first card leads the pair and is the fuller one.
const NANO_TOWER_ON_THE_LAST_CARD: &[&str] = &["amd"];

/// **The backends that take the room of a picture's rows as the picture comes**, by their CLI names: the Apple GPU makes a
/// seat's region with its first window. Every other backend holds its pool of rows from the load on.
const ROWS_AS_PICTURES_COME: &[&str] = &["apple-gpu"];

/// Whether an engine of `backend` runs the vision tower of `profile`. Qwen3-VL's runs wherever a tower attaches.
pub(crate) fn runs_tower(backend: Backend, profile: &str) -> bool {
    profile != tenta_serving::vision_artifact::NEMOCHONK_VISION_PROFILE_NAME
        || NANO_TOWER_BACKENDS.contains(&backend.as_str())
}

/// Whether a text model that `backend` cuts by its layers over several cards takes the image rows of a tower of
/// `profile`.
pub(crate) fn pairs_a_tower_with_a_span(backend: Backend, profile: &str) -> bool {
    profile == tenta_serving::vision_artifact::NEMOCHONK_VISION_PROFILE_NAME
        && NANO_TOWER_SPAN_BACKENDS.contains(&backend.as_str())
}

/// Whether a tower of `profile` beside a model of `backend` over several cards stands on the last of them, not the first.
pub(crate) fn tower_on_the_last_card(backend: Backend, profile: &str) -> bool {
    profile == tenta_serving::vision_artifact::NEMOCHONK_VISION_PROFILE_NAME
        && NANO_TOWER_ON_THE_LAST_CARD.contains(&backend.as_str())
}

/// **The working set a backend answered for a vision tower's largest window** ([`tower_sizing`]'s `window`): the bytes on
/// the device (`WorkingSetRepr::bytes`) and the bytes it holds in host memory for it (`host_held_bytes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TowerWindow {
    pub(crate) device: u64,
    pub(crate) host: u64,
}

impl TowerWindow {
    /// The answer of the pricing word (group 24) as a window.
    pub(crate) const fn of(working: &tenta_serving::plugin::WorkingSetRepr) -> Self {
        Self {
            device: working.bytes,
            host: working.host_held_bytes,
        }
    }
}

/// **How many images of the most rows the row pool of a tower on the device holds.** Two in flight are room enough for a
/// tower whose seat holds one of them (Qwen3-VL's). A request to NemoChonk Nano may carry several pictures, each read at
/// its own size, and all of them are read before its prompt is: five of the largest, 95 MB.
pub(crate) fn tower_pool_images(profile: &str) -> u64 {
    if profile == tenta_serving::vision_artifact::NEMOCHONK_VISION_PROFILE_NAME {
        5
    } else {
        2
    }
}

/// **A vision tower's planned bytes on `backend`** (TF-P02-136), from the weights the backend answered it holds (the CPU's
/// sealed model charge, NVIDIA's half-precision tiles whatever the file stores; the manifest's arena where it answered
/// zero) and its working set for the tower (`window`, read before the load by `PluginHost::plan_tower`), which every
/// backend answers from the tower's manifest and metadata (group 24, ABI 57 and 58):
///
/// - the working set of the largest window (`max_rows x merge²` patches): NVIDIA's and the Apple GPU's window buffers; the
///   CPU's whole workspace, its one pool of two maximal `f32` images among it; AMD's runner and window on the card, its
///   patches and rows in host memory beside its row pool;
/// - an image's rows: `max_rows` rows of `projection` values in the text model's activation type (half, `f32` on the CPU).
///
/// `images` is how many of the largest a pool on the device holds ([`tower_pool_images`]).
///
/// Where each lives is the backends' own rule: AMD keeps one row pool of `images` regions in host memory
/// (`MemoryKind::HostData`) whatever the seats, each seat's region a range of it, and the engine on
/// the card; the CPU one pool and one window, a seat paying nothing; every other backend one pool
/// on the device beside one working set.
pub(crate) fn tower_sizing(
    backend: Backend,
    weights: u64,
    (max_rows, projection): (u64, u64),
    window: TowerWindow,
    images: u64,
) -> TowerSizing {
    let row_bytes = if matches!(backend, Backend::Cpu) {
        4
    } else {
        2
    };
    let region = max_rows
        .saturating_mul(projection)
        .saturating_mul(row_bytes);
    let pictures = tenta_serving::pictures::MAX_PICTURE_BYTES;
    match backend {
        Backend::Amd => TowerSizing {
            device_fixed: weights.saturating_add(window.device),
            device_per_seat: 0,
            host_fixed: region.saturating_mul(images).saturating_add(window.host),
            host_per_seat: 0,
            pool_rows: 0,
            not_at_the_load: 0,
            pictures,
        },
        // The CPU draws its rows from one pool of two maximal images and keeps one window, a seat
        // paying nothing; its answer is the two together, as its begin reserves them.
        Backend::Cpu => TowerSizing {
            device_fixed: weights.saturating_add(window.device),
            device_per_seat: 0,
            host_fixed: 0,
            host_per_seat: 0,
            pool_rows: max_rows.saturating_mul(2),
            not_at_the_load: 0,
            pictures,
        },
        // One pool of `images` maximal images, shared by every seat, and nothing a seat: a seat's rows
        // go back when the text prompt has read them.
        #[allow(unreachable_patterns)]
        _ => {
            let pool = region.saturating_mul(images);
            TowerSizing {
                device_fixed: weights.saturating_add(window.device).saturating_add(pool),
                device_per_seat: 0,
                host_fixed: 0,
                host_per_seat: 0,
                pool_rows: max_rows.saturating_mul(images),
                not_at_the_load: if ROWS_AS_PICTURES_COME.contains(&backend.as_str()) {
                    pool
                } else {
                    0
                },
                pictures,
            }
        }
    }
}

/// **Whether the host bytes a pinned drafter holds on `backend` are ordinary process memory**
/// ([`drafter_host_bytes`]): the NVIDIA backend keeps a discrete card's drafter image in its heap
/// (an `Arc<Vec<u8>>`, never pinned) and reports no host tier, so the image is held against the
/// system's reading, not the reported tier.
pub(crate) const fn drafter_host_is_pageable(backend: Backend) -> bool {
    match backend {
        Backend::Amd | Backend::Cpu => false,
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => false,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => true,
    }
}

/// **One of this binary's backends, registered and hosted in this process** — [`hosted_plugin`]'s
/// door for the device probe, which may name either.
pub(crate) fn hosted_backend(
    backend: Backend,
    registry: &mut tenta_serving::plugin::AdapterRegistry,
    retention: tenta_serving::plugin::EventRetentionPolicy,
    original: &mut tenta_serving::plugin::HostedBackendConstruction,
) {
    match backend {
        Backend::Amd => hosted_plugin(registry, retention, original),
        Backend::Cpu => tenta_backend_cpu::hosted(registry, retention, original),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => tenta_backend_apple_gpu::hosted(registry, retention, original),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => {
            tenta_backend_nvidia::plugin::hosting::hosted(registry, retention, original)
        }
    }
}

/// **The physical device a backend is asked to open**: the card the environment selected, by the
/// `gpu_id` its KFD topology reports now, the one device the CPU backend has — the machine — or
/// the system default Metal device, by the `registryID` it reports now.
pub(crate) fn device_ordinal(backend: Backend) -> Result<u64, String> {
    match backend {
        Backend::Amd => discovered_gpu_id(selected_device()).map(u64::from),
        Backend::Cpu => Ok(tenta_backend_cpu::executor::CPU_PHYSICAL_DEVICE),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => tenta_backend_apple_gpu::default_physical_device(),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => Ok(tenta_backend_nvidia::attest::PRIMARY_PHYSICAL_DEVICE),
    }
}

/// **Whether a backend other than AMD runs a model as a tensor group of its cards** (`--devices .. --span tensor`):
/// the NVIDIA backend, whose span is a group of 2 or 4 cards and never a span of layers (it refuses `span_model`).
pub(crate) fn runs_tensor_groups(backend: Backend) -> bool {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend == Backend::Nvidia {
        return true;
    }
    let _ = backend;
    false
}

/// **The physical devices `--devices` names**, by index into this machine's cards in PCI order
/// (ABI 21 group 23): the `gpu_id` each card's KFD topology reports now. Only the AMD backend
/// spans a model across devices.
pub(crate) fn device_ordinals(backend: Backend, indexes: &[usize]) -> std::io::Result<Vec<u64>> {
    // **An NVIDIA group's cards are CUDA ordinals** as the visible devices number them, physical id `ordinal + 1`;
    // the load begins on the primary card, ordinal zero, so a span begins there.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend == Backend::Nvidia {
        if indexes.first() != Some(&0) {
            return Err(std::io::Error::other(
                "--devices begins with the card a model is loaded on, CUDA ordinal 0 (the first of \
                 CUDA_VISIBLE_DEVICES); write it first",
            ));
        }
        return Ok(indexes.iter().map(|index| *index as u64 + 1).collect());
    }
    if backend != Backend::Amd {
        return Err(std::io::Error::other(
            "--devices names AMD cards; this backend runs on one device",
        ));
    }
    // **A span begins on the card it lists first**: `select_card` made it the card the backend
    // begins every load on (ADR-0034 D-4), and a span's first stage is its loading card.
    indexes
        .iter()
        .map(|index| {
            let device = present_card(*index).map_err(std::io::Error::other)?;
            discovered_gpu_id(device)
                .map(u64::from)
                .map_err(std::io::Error::other)
        })
        .collect()
}

/// **The GPU target each card `--devices` names reports**, read off its KFD topology node
/// (`gfx_target_version`, major·10000 + minor·100 + stepping, spelt `gfx<major><minor><stepping
/// in hex>`: 120001 is `gfx1201`), for the span's plan (ADR-0049 slice S24-11), which refuses mixed
/// targets. Only the AMD backend spans a model across devices.
pub(crate) fn device_targets(backend: Backend, indexes: &[usize]) -> std::io::Result<Vec<String>> {
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    if backend == Backend::Nvidia {
        return indexes
            .iter()
            .map(|index| {
                let ordinal = u32::try_from(*index)
                    .map_err(|_| std::io::Error::other("--devices names a card past u32"))?;
                tenta_backend_nvidia::attest::card_target(ordinal)
            })
            .collect();
    }
    if backend != Backend::Amd {
        return Err(std::io::Error::other(
            "--devices names AMD cards; this backend runs on one device",
        ));
    }
    indexes
        .iter()
        .map(|index| {
            let device = present_card(*index).map_err(std::io::Error::other)?;
            tenta_backend_amd::discovery::probe(device)
                .map(|profile| gfx_target_name(profile.gfx_target_version))
                .map_err(|error| std::io::Error::other(error.to_string()))
        })
        .collect()
}

/// `gfx_target_version` as the target's name: `gfx<major><minor><stepping in hex>`.
fn gfx_target_name(version: u32) -> String {
    format!(
        "gfx{}{}{:x}",
        version / 10_000,
        version / 100 % 100,
        version % 100
    )
}

/// The attested primary device, for a measurement that must name the silicon it ran on.
///
/// **The chosen backend's own attestation** (TF-P02-077 slice S1): the KFD card for AMD, the system
/// default Metal device for Apple, or the actual opened host CPU adapter and kernel for CPU.
pub(crate) fn attested_primary_device(
    backend: Backend,
) -> std::io::Result<tenta_serving::DeviceAttestation> {
    match backend {
        Backend::Amd => tenta_backend_amd::attest::attested_primary_device(),
        Backend::Cpu => tenta_backend_cpu::attest::attested_primary_device(),
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => tenta_backend_apple_gpu::attest::attested_primary_device(),
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => tenta_backend_nvidia::attest::attested_primary_device(),
    }
}

/// **The attestation of a replica loaded on card `ordinal`** (ADR-0061 prerequisite P1): the AMD
/// card that `gpu_id` names is resolved once, here, and every call of the answer reads that card's
/// own context and holds its `gpu_id` to `ordinal`. Only the AMD backend serves replicas, so every
/// other backend refuses.
pub(crate) fn attested_device_on(
    backend: Backend,
    ordinal: u64,
) -> std::io::Result<Box<dyn Fn() -> std::io::Result<tenta_serving::DeviceAttestation>>> {
    match backend {
        Backend::Amd => {
            let card = tenta_backend_amd::attest::card_of(ordinal)?;
            Ok(Box::new(move || {
                tenta_backend_amd::attest::attested_card(card, ordinal)
            }))
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => {
            tenta_backend_nvidia::attest::attested_card(ordinal)?;
            Ok(Box::new(move || {
                tenta_backend_nvidia::attest::attested_card(ordinal)
            }))
        }
        _ => Err(std::io::Error::other(
            "a replica's card is attested by the AMD backend alone",
        )),
    }
}

// ---------------------------------------------------------------------------
// Probes that change what the engine computes, and the gate over them.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The precision this process computes in (TF-P02-095 S21).
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The key and value cache encodings this board can compute.
// ---------------------------------------------------------------------------

/// The key and value encodings the plan declares, or the refusal.
///
/// The Metal cache holds fp16 keys beside fp16 values or fp8-e4m3 beside fp8-e4m3 (TF-P02-077
/// slice S1), and no other pair — any other pair declared for a Metal run is refused by name,
/// never quietly ignored.
pub(crate) fn declared_cache_pair(
    backend: Backend,
) -> std::io::Result<(&'static str, &'static str)> {
    // **The plan names the pair** (ABI 22): its FP8 cache is the catalogue's `fp8-e4m3/fp8-e4m3`.
    let declared = match crate::precision::startup().map(|startup| startup.resolved.kv_cache.0) {
        Some(crate::precision::KvCache::Fp8) => ("fp8-e4m3", "fp8-e4m3"),
        _ => ("fp16", "fp16"),
    };
    match backend {
        Backend::Amd => Ok(declared),
        Backend::Cpu => match declared {
            ("fp16", "fp16") => Ok(declared),
            (keys, values) => Err(std::io::Error::other(format!(
                "the cpu backend's cache holds FP16/FP16; the environment declares {keys}/{values}"
            ))),
        },
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => match declared {
            ("fp16", "fp16")
            | ("fp8-e4m3", "fp8-e4m3")
            | ("int4", "fp16")
            | ("int4", "fp8-e4m3") => Ok(declared),
            (keys, values) => Err(std::io::Error::other(format!(
                "the apple-gpu backend's cache holds fp16/fp16, fp8-e4m3/fp8-e4m3, int4/fp16 or \
                 int4/fp8-e4m3 and no other pair; the environment declares {keys}/{values}"
            ))),
        },
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => match declared {
            ("fp16", "fp16") | ("fp8-e4m3", "fp8-e4m3") => Ok(declared),
            (keys, values) => Err(std::io::Error::other(format!(
                "the nvidia backend's cache holds fp16/fp16 or fp8-e4m3/fp8-e4m3 (a dense model) and no other pair; the environment declares {keys}/{values}"
            ))),
        },
    }
}

/// **The declared pair, as the two explicit tags a pool block's cost is asked for in** (ABI 14,
/// ADR-0039): the catalogue's names are the numeric registry's, and the tags are the ABI's.
///
/// A name this map does not know is refused rather than asked as some other encoding: the backend
/// would size a pool block the run is not going to cut.
pub(crate) fn declared_cache_encodings(backend: Backend) -> std::io::Result<(u32, u32)> {
    let (keys, values) = declared_cache_pair(backend)?;
    Ok((encoding_tag(keys)?, encoding_tag(values)?))
}

/// One catalogue name as the ABI's tag, or the refusal.
fn encoding_tag(name: &str) -> std::io::Result<u32> {
    use tenta_serving::plugin::KvBlockBytesRepr as Kv;
    match name {
        "fp16" => Ok(Kv::ENCODING_FP16),
        "int4" => Ok(Kv::ENCODING_INT4),
        "fp8-e4m3" => Ok(Kv::ENCODING_FP8_E4M3),
        other => Err(std::io::Error::other(format!(
            "the cache encoding `{other}` has no tag in the placement ABI"
        ))),
    }
}

/// Every encoding pair the catalogue names, and whether this board runs it.
#[cfg(test)]
pub(crate) fn cache_catalogue() -> &'static [tenta_backend_amd::kernels::catalogue::CatalogueEntry]
{
    &tenta_backend_amd::kernels::catalogue::CATALOGUE
}

#[cfg(test)]
mod tests {
    use super::{
        Backend, GB10_PIECE, MixedRoundsDeclaration, MixedScope, SM86_PIECE, busy_has_no_effect,
        decide_mixed_rounds, mixed_rounds_declared, nvidia_mixed_proven,
        weights_the_backend_answered,
    };
    use tenta_serving::concurrent::MixedRounds;

    /// **NVIDIA's seat records are its pricing's, the step 7 trait's `seat_records`** (the coordinator's order of
    /// 2026-11-22: one road for every backend that states them): on the 27B at the placement report's 4,096-byte page
    /// the host charges NVIDIA's state page, 158,859,264 B, where the estimate it had stood on (the CPU's road here, the
    /// same per-buffer layout and no verify record) charged 156,893,184 B: one window tap more a delta layer (the engine
    /// keeps all `conv_kernel` taps, the estimate `conv_kernel - 1`), 48 x 10,240 channels x 4 B = 1,966,080 B; on the
    /// 0.8B shape 18 x 6,144 x 4 = 442,368 B. The verify lanes are no record of `P` while NVIDIA's switch is off, so a
    /// verifying seat's records are the state alone; with no one byte budget nothing.
    ///
    /// **Mutation (run).** Drop the NVIDIA arm of `stated_seat_records`: the 27B's figure falls back to the estimate and
    /// the first assert fails.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn nvidias_seat_records_are_its_pricings() {
        use crate::one_budget_seat_records;
        let granule = 4_096;
        let big = crate::backend::drafter_sizing_tests::qwen38_27b();
        let mut small = big;
        small.layers = 24;
        small.recurrence_value_heads = 16;
        for (name, shape, stated, estimate) in [
            ("27B", big, 158_859_264_u64, 156_893_184_u64),
            (
                "0.8B",
                small,
                18 * (16 * 128 * 128 * 4 + 4 * 6_144 * 4),
                18 * (16 * 128 * 128 * 4 + 3 * 6_144 * 4),
            ),
        ] {
            assert_eq!(
                one_budget_seat_records(true, false, Backend::Nvidia, &shape, granule)
                    .expect("periodic seat plan"),
                stated,
                "{name}: NVIDIA's state page"
            );
            assert_eq!(
                crate::backend::stated_seat_records(Backend::Nvidia, &shape, false, granule),
                tenta_backend_nvidia::plugin::seat_record_bytes(&shape, false),
                "{name}: through the backend's pricing"
            );
            assert_eq!(
                one_budget_seat_records(true, false, Backend::Cpu, &shape, granule)
                    .expect("periodic seat plan"),
                estimate,
                "{name}: the estimate NVIDIA's figure had stood on"
            );
            let lane = if tenta_backend_nvidia::engine::VERIFY_LANES_ARE_RECORDS {
                tenta_backend_nvidia::plugin::seat_record_bytes(&shape, true).unwrap() - stated
            } else {
                0
            };
            assert_eq!(
                one_budget_seat_records(true, true, Backend::Nvidia, &shape, granule)
                    .expect("periodic seat plan"),
                stated + lane,
                "{name}: a verifying seat's records (the lanes beside the pool while the switch is off)"
            );
            assert_eq!(
                one_budget_seat_records(false, true, Backend::Nvidia, &shape, granule)
                    .expect("periodic seat plan"),
                0,
                "{name}: no one byte budget"
            );
        }
    }

    #[test]
    fn each_backend_names_its_realization_quota_and_graph_group() {
        use crate::backend;
        assert_eq!(backend::Backend::Cpu.realization_id(), "cpu");
        assert_eq!(backend::Backend::Amd.realization_id(), "amd-gfx1201");
        assert_eq!(backend::graph_class_quota(backend::Backend::Amd), u64::MAX);
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        assert_eq!(
            backend::graph_class_quota(backend::Backend::Nvidia),
            u64::MAX
        );
        assert_eq!(
            backend::graph_class_quota(backend::Backend::Cpu),
            tenta_backend_cpu::graph::CPU_GRAPH_MEMORY_BYTES
        );
        assert!(backend::serves_tensor_graphs(backend::Backend::Cpu));
        assert!(backend::serves_tensor_graphs(backend::Backend::Amd));
    }

    /// **AMD's ordinary `BUSY` has no effect on one card, on an in-process group of seats that do not rewind and on an
    /// in-process Gemma 4 group** (its ranks rehearse every pass that maps a new block before any rank meets, so a room
    /// shortfall moves nothing on any rank), and stays uncertain on a span by layers, another dense group whose seats
    /// rewind, and a member across processes.
    ///
    /// **Mutation.** Drop the Gemma 4 arm (a group of rewinding seats answers uncertain again, the 400 and fence of
    /// `evidence/TF-P02-104/amd-group-room-road-20261208.md`), or let it reach a span by layers: this fails.
    #[test]
    fn amds_busy_has_no_effect_on_a_gemma4_group_and_nowhere_new() {
        let none = tenta_serving::BusyWithoutEffect::NONE;
        let both = tenta_serving::BusyWithoutEffect {
            steps: true,
            prefill: true,
        };
        // one card, whatever the model
        assert_eq!(
            busy_has_no_effect(Backend::Amd, (1, 1), (true, false), false),
            both
        );
        assert_eq!(
            busy_has_no_effect(Backend::Amd, (1, 1), (true, true), false),
            both
        );
        // an in-process group: a recurrent (mixed) model's, and a Gemma 4 group whose seats rewind
        assert_eq!(
            busy_has_no_effect(Backend::Amd, (2, 2), (false, false), false),
            both
        );
        assert_eq!(
            busy_has_no_effect(Backend::Amd, (2, 2), (true, true), false),
            both
        );
        // another dense group whose seats rewind, and a span by layers (one rank over two cards), Gemma 4's too
        assert_eq!(
            busy_has_no_effect(Backend::Amd, (2, 2), (true, false), false),
            none
        );
        assert_eq!(
            busy_has_no_effect(Backend::Amd, (2, 1), (true, true), false),
            none
        );
        assert_eq!(
            busy_has_no_effect(Backend::Amd, (2, 1), (true, false), false),
            none
        );
        // a member across processes, Gemma 4's too
        assert_eq!(
            busy_has_no_effect(Backend::Amd, (2, 2), (true, true), true),
            none
        );
    }

    /// **A backend's answer of the weights it uploads replaces the host's figure** (ABI 57): zero is the manifest's arena
    /// (no answer, the host's own figure stands), a figure above zero is taken with the host-resident part added back.
    ///
    /// **Mutation.** Take a zero answer, or drop the host-resident part: this fails.
    #[test]
    fn a_backends_device_weights_replace_the_hosts_figure() {
        let working = tenta_serving::plugin::WorkingSetRepr {
            struct_size: std::mem::size_of::<tenta_serving::plugin::WorkingSetRepr>(),
            allocations: 1,
            bytes: 4096,
            budgeted: 4096,
            host_resident_weight_bytes: 24,
            ..tenta_serving::plugin::WorkingSetRepr::UNWRITTEN
        };
        assert_eq!(weights_the_backend_answered(&working), None);
        let answered = tenta_serving::plugin::WorkingSetRepr {
            device_weight_bytes: 1000,
            ..working
        };
        assert_eq!(weights_the_backend_answered(&answered), Some(1024));
    }

    /// **A server of several models places any backend's answered weights** (AMD answers `device_weight_bytes` for every
    /// model since 2117c5968, NVIDIA since its pricing word): no backend is singled out, an answer above zero is the weights
    /// on the card (the host-resident part off), and zero keeps the manifest's resident arena.
    ///
    /// **Mutation.** Read the answer for one backend alone again, or keep the host-resident part on the card: a row moves.
    #[test]
    fn several_models_place_any_backends_answered_weights() {
        let working = tenta_serving::plugin::WorkingSetRepr {
            struct_size: std::mem::size_of::<tenta_serving::plugin::WorkingSetRepr>(),
            allocations: 1,
            bytes: 4096,
            budgeted: 4096,
            host_resident_weight_bytes: 24,
            ..tenta_serving::plugin::WorkingSetRepr::UNWRITTEN
        };
        assert_eq!(super::weights_on_card_beside(5000, &working), 5000);
        let answered = tenta_serving::plugin::WorkingSetRepr {
            device_weight_bytes: 1000,
            ..working
        };
        assert_eq!(super::weights_on_card_beside(5000, &answered), 1000);
    }

    /// **A unified device's ceiling is a share of the host memory the server started with**: a
    /// host reading that fell after the start (the server's own drafter source, read before the
    /// device's first reading) does not lower it; without a start reading the reading now holds, and
    /// the device's own free figure bounds both.
    #[test]
    fn a_unified_devices_base_is_the_host_memory_at_the_servers_start() {
        const GB: u64 = 1_000_000_000;
        // the M4 of 2026-11-13: 11.29 GB at the start, 9.16 GB once the drafter's 1.97 GB were read
        assert_eq!(
            super::unified_share_base(12_713_115_648, Some(11_285_069_824), || Some(9_158_098_944)),
            11_285_069_824
        );
        assert_eq!(
            super::unified_share_base(12 * GB, None, || Some(9 * GB)),
            9 * GB
        );
        assert_eq!(
            super::unified_share_base(8 * GB, Some(11 * GB), || None),
            8 * GB
        );
        assert_eq!(super::unified_share_base(8 * GB, None, || None), 8 * GB);
    }

    /// **The host admits OLMoE on AMD alone and refuses it by name on every other backend**
    /// (ADR-0066 amendment of 2026-11-05, Q3), before anything is produced; every other identity
    /// is admitted on every backend as before.
    #[test]
    fn the_routed_family_is_admitted_on_amd_and_refused_by_name_elsewhere() {
        use tenta_serving::ModelFamily;
        use tenta_serving::moe_artifact::{RoutedEngine, routed_admission};
        let olmoe = ModelFamily::OlmoeRouted;
        assert_eq!(super::routed_engine(Backend::Amd), RoutedEngine::Declared);
        assert_eq!(
            routed_admission(olmoe, super::routed_engine(Backend::Amd)),
            Ok(true)
        );
        #[cfg_attr(
            not(any(
                all(feature = "nvidia", any(target_os = "linux", target_os = "windows")),
                all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64")
            )),
            expect(unused_mut)
        )]
        let mut others = vec![(Backend::Cpu, "cpu")];
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        others.push((Backend::Nvidia, "nvidia"));
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        others.push((Backend::AppleGpu, "apple-gpu"));
        for (backend, name) in others {
            let engine = super::routed_engine(backend);
            assert_eq!(engine, RoutedEngine::Absent { backend: name });
            let refusal = routed_admission(olmoe, engine).expect_err("refused at the host");
            let text = refusal.to_string();
            assert!(text.contains(&format!("the {name} backend")), "{text}");
            assert!(text.contains("routed-experts"), "{text}");
            for family in ModelFamily::ALL {
                if family != olmoe {
                    assert_eq!(routed_admission(family, engine), Ok(false), "{family:?}");
                }
            }
        }
    }

    /// **A row of a table keyed by target is its architecture's on its own system alone** (`target_row`, the lookup of
    /// `INTEGER_DECODE_BY_TARGET`): the GB10's figures turn on Linux `aarch64` and say nothing of an Apple CPU, which
    /// runs the same kernel set on other cores.
    ///
    /// **Mutations caught (2026-11-26):** the system not compared; the architecture not compared; a row's `on` not read.
    #[test]
    fn a_target_row_is_its_architectures_on_its_own_system() {
        use super::target_row;
        let table = [
            ("aarch64", "linux", true),
            ("aarch64", "macos", false),
            ("x86_64", "linux", false),
        ];
        assert!(target_row(&table, "aarch64", "linux"));
        assert!(!target_row(&table, "aarch64", "macos"));
        assert!(!target_row(&table, "aarch64", "windows"), "no row");
        assert!(!target_row(&table, "x86_64", "linux"));
        assert!(!target_row(&table, "riscv64", "linux"), "no row");
        let apple = [("aarch64", "macos", true)];
        assert!(!target_row(&apple, "aarch64", "linux"));
        assert!(!target_row(&apple, "x86_64", "macos"));
        assert!(target_row(&apple, "aarch64", "macos"));
    }

    /// **A default share is its own backend's and target's** (`default_percent_in`), and every row of the build's table is a
    /// share past the 90 % of every other card, of a target the discrete backends name.
    ///
    /// **Mutations caught:** the backend or the target not compared.
    #[test]
    fn a_default_share_is_its_own_targets() {
        use super::default_percent_in;
        let table = [("amd", "gfx1201", 98), ("nvidia", "sm86", 97)];
        assert_eq!(default_percent_in(&table, "amd", "gfx1201"), Some(98));
        assert_eq!(default_percent_in(&table, "nvidia", "sm86"), Some(97));
        for (backend, target) in [
            ("nvidia", "gfx1201"),
            ("amd", "gfx1200"),
            ("nvidia", "sm89"),
        ] {
            assert_eq!(default_percent_in(&table, backend, target), None);
        }
        assert_eq!(
            default_percent_in(super::DEVICE_DEFAULT_PERCENT_BY_TARGET, "nvidia", "sm86"),
            Some(99)
        );
        for (backend, target, percent) in super::DEVICE_DEFAULT_PERCENT_BY_TARGET {
            assert!(matches!(
                (*backend, *target),
                ("amd", "gfx1200" | "gfx1201") | ("nvidia", "sm86" | "sm89")
            ));
            assert!((crate::memory_ceiling::DEVICE_DEFAULT_PERCENT + 1..100).contains(percent));
        }
    }

    /// **The mapped host cost is sm_121a's alone, at 75 bytes a 4 KiB page** (`MAPPED_HOST_COST_BY_TARGET`, the coordinator's
    /// ruling of 2026-12-06 on the GB10's four sizes, which measured 73.9 bytes a page): no other NVIDIA target, no unread
    /// target, no other backend has a row, and the row is at least the measured rate.
    ///
    /// **Mutations caught:** the target not compared (sm_86 answers 75); the backend not compared (`amd` on `sm121a`
    /// answers 75); a row below the measured 1.804 %.
    #[test]
    fn the_mapped_host_cost_is_sm121as_alone() {
        use super::{MAPPED_HOST_COST_PAGE, mapped_host_cost_of};
        assert_eq!(mapped_host_cost_of("nvidia", Some("sm121a")), 75);
        for target in [Some("sm86"), Some("sm89"), None] {
            assert_eq!(mapped_host_cost_of("nvidia", target), 0, "{target:?}");
        }
        for backend in ["amd", "apple-gpu", "cpu"] {
            assert_eq!(mapped_host_cost_of(backend, Some("sm121a")), 0, "{backend}");
            assert_eq!(mapped_host_cost_of(backend, None), 0, "{backend}");
        }
        // the measured slope, 1.8036 % (SecPageTables 0.1948 % and SUnreclaim 1.609 %), is under the row
        assert!(
            mapped_host_cost_of("nvidia", Some("sm121a")) * 1_000_000
                >= 18_036 * MAPPED_HOST_COST_PAGE
        );
        // and a build's own backend reads no row but where the driver names sm_121a (the CPU never does)
        assert_eq!(super::mapped_host_cost(super::Backend::Cpu, 1), 0);
        assert_eq!(super::mapped_host_cost(super::Backend::Amd, 1), 0);
    }

    /// **A graph's target is NVIDIA's alone**: no other realization reads a target (nor the driver), whatever card it names.
    /// The keys themselves are `Target::key`'s, held by the NVIDIA crate's own test.
    ///
    /// **Mutation.** Answer a target for the AMD, CPU or Apple realization: a row fails.
    #[test]
    fn a_graph_target_is_the_nvidia_cards_alone() {
        use tenta_serving::graph::{
            AMD_REALIZATION_ID, APPLE_GPU_REALIZATION_ID, CPU_REALIZATION_ID,
        };
        for other in [
            AMD_REALIZATION_ID,
            APPLE_GPU_REALIZATION_ID,
            CPU_REALIZATION_ID,
        ] {
            for card in [0, 1, 2] {
                assert_eq!(super::graph_target(other, card), None, "{other} {card}");
            }
        }
    }

    /// **Each NVIDIA card of this host names an architecture of ours, and a number behind the last is refused.** Opens no card.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    #[ignore = "needs an NVIDIA driver"]
    fn every_nvidia_card_names_the_architecture_of_its_bf16_prompts() {
        let driver = tenta_backend_nvidia::driver::Driver::load().expect("the driver");
        let cards = u64::from(driver.device_count().expect("the cards"));
        assert!(cards > 0);
        for card in 1..=cards {
            let name = super::prompt_architecture(super::Backend::Nvidia, card).expect("a target");
            println!("card {card}: {name:?}");
            assert!(name.is_some_and(|name| name.starts_with("sm")));
        }
        for card in [0, cards + 1] {
            assert!(super::prompt_architecture(super::Backend::Nvidia, card).is_err());
        }
    }

    /// **A shape whose seats rewind takes the stores below its device on AMD's routed engine and on the dense engines
    /// of AMD, the Apple GPU, the CPU and NVIDIA** (ADR-0069 amendment of 2026-11-25): AMD's mixed engine's routed
    /// schedule, not a shape with no routed block there; AMD's dense engine; the Apple GPU's, the CPU's and NVIDIA's
    /// dense engines, not their mixed schedule's engines. NVIDIA's dense engine takes the host store alone: the disk
    /// store is every listed engine's but its.
    ///
    /// **Mutations (run).** `Backend::Amd if mixed => true`: the unrouted shape on the mixed engine is offered a store
    /// and this fails. `Backend::Amd => false`: the dense engine is offered no store. `Backend::Cpu => true`: the
    /// CPU's encoders are offered one; `=> false`: its dense decoder is offered none.
    /// On the Apple GPU, `Backend::AppleGpu => false`: its dense engine is offered nothing; `=> true`: its mixed
    /// schedule's engines are offered a store. On NVIDIA (built with its feature), `Backend::Nvidia => false`: its
    /// dense engine is offered nothing; `=> true`: its encoders are offered a store; the disk arm `Backend::Nvidia =>
    /// true` (or the arm deleted): its dense engine is planned a disk tier it opens none of.
    #[test]
    fn seats_that_rewind_take_stores_on_amds_routed_engine_and_the_dense_engines() {
        let mut routed = super::drafter_sizing_tests::qwen38_27b();
        routed.recurrence_present = 0;
        routed.moe.moe_present = 1;
        let mut unrouted = routed;
        unrouted.moe.moe_present = 0;
        assert!(super::rewinding_seats_take_stores(
            Backend::Amd,
            true,
            &routed
        ));
        assert!(
            !super::rewinding_seats_take_stores(Backend::Amd, true, &unrouted),
            "an encoder or an unrouted decoder on the mixed engine"
        );
        for shape in [&routed, &unrouted] {
            assert!(
                super::rewinding_seats_take_stores(Backend::Amd, false, shape),
                "the dense engine cuts the host store and the disk tier below it"
            );
        }
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        for shape in [&routed, &unrouted] {
            assert!(
                super::rewinding_seats_take_stores(Backend::AppleGpu, false, shape),
                "the Apple GPU's dense engine takes the stores"
            );
            assert!(
                !super::rewinding_seats_take_stores(Backend::AppleGpu, true, shape),
                "the Apple GPU's encoder and hybrid engines take none for a shape whose seats rewind"
            );
        }
        for shape in [&routed, &unrouted] {
            assert!(
                super::rewinding_seats_take_stores(Backend::Cpu, false, shape),
                "the CPU's dense decoder takes the disk store"
            );
            assert!(
                !super::rewinding_seats_take_stores(Backend::Cpu, true, shape),
                "the CPU's encoders hold no pool"
            );
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        for shape in [&routed, &unrouted] {
            assert!(
                super::rewinding_seats_take_stores(Backend::Nvidia, false, shape),
                "NVIDIA's dense engine takes the host store"
            );
            assert!(
                !super::rewinding_seats_take_stores(Backend::Nvidia, true, shape),
                "NVIDIA's encoders hold no pool that streams"
            );
            for mixed in [false, true] {
                assert!(
                    !super::rewinding_seats_take_the_disk_store(
                        Backend::Nvidia,
                        mixed,
                        shape,
                        false
                    ),
                    "NVIDIA's dense engine opens no disk tier below a host store (mixed={mixed})"
                );
            }
            assert!(
                super::rewinding_seats_take_the_disk_store(Backend::Nvidia, false, shape, true),
                "NVIDIA's dense engine opens the tier as its one-depth store where the card's memory is the host's"
            );
            assert!(
                !super::rewinding_seats_take_the_disk_store(Backend::Nvidia, true, shape, true),
                "NVIDIA's encoders hold no pool, on one memory either"
            );
        }
        // NVIDIA's arms are held here too, for a build without its feature (the gate's): the table's words themselves
        // (this test's own literals are escaped, so they are no match)
        let table: String = include_str!("backend.rs")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            table.contains(
                "Backend::AppleGpu => !mixed, #[cfg(all(feature = \"nvidia\", any(target_os = \"linux\", target_os \
                 = \"windows\")))] Backend::Nvidia => !mixed, } }"
            ),
            "NVIDIA's dense engine is not listed for the host store"
        );
        assert!(
            table.contains(
                "let only_as_its_one_depth_store = match backend { #[cfg(all(feature = \"nvidia\", any(target_os = \
                 \"linux\", target_os = \"windows\")))] Backend::Nvidia => true, _ => false, }; \
                 rewinding_seats_take_stores(backend, mixed, shape) && (one_memory || !only_as_its_one_depth_store) }"
            ),
            "NVIDIA's dense engine is planned a disk store on a discrete card, where it opens none"
        );
        // the disk store is every other listed engine's
        for (backend, mixed, shape) in [
            (Backend::Amd, true, &routed),
            (Backend::Amd, true, &unrouted),
            (Backend::Amd, false, &unrouted),
            (Backend::Cpu, false, &unrouted),
            (Backend::Cpu, true, &unrouted),
        ] {
            for one_memory in [false, true] {
                assert_eq!(
                    super::rewinding_seats_take_the_disk_store(backend, mixed, shape, one_memory),
                    super::rewinding_seats_take_stores(backend, mixed, shape),
                    "{backend:?} mixed={mixed} one_memory={one_memory}"
                );
            }
        }
    }

    const OUTSIDE: MixedScope = MixedScope {
        compute_capability: None,
        kv_cache: "f16",
        cards: 0,
        drafter: false,
        tower: false,
        pass_rows: 256,
        dense_mixes: false,
    };

    const PROVEN: MixedScope = MixedScope {
        compute_capability: Some((8, 6)),
        kv_cache: "f16",
        cards: 1,
        drafter: false,
        tower: false,
        pass_rows: 1024,
        dense_mixes: false,
    };

    /// **The NVIDIA hybrid mixed-round proof covers the entries of `NVIDIA_MIXED_PROVEN` and every other scope is unproven by
    /// name**: a 3090 with an f16 or fp8 cache, one card, no drafter, with or without its tower, a 4090 (Ada) with either
    /// cache, one card, no tower, and a GB10 with the f16 cache, its drafter attached or not; a group of four, a drafter or
    /// a tower elsewhere, a Hopper capability and an unreadable one each answer a reason, never `Ok`.
    #[test]
    fn the_nvidia_hybrid_proof_scope_is_its_table() {
        assert_eq!(nvidia_mixed_proven(PROVEN), Ok(Some(SM86_PIECE)));
        // the GB10 carries its piece with the drafter attached and without
        for drafter in [false, true] {
            let gb10 = MixedScope {
                compute_capability: Some((12, 1)),
                drafter,
                ..PROVEN
            };
            assert_eq!(nvidia_mixed_proven(gb10), Ok(Some(GB10_PIECE)));
        }
        for proven in [
            MixedScope {
                kv_cache: "fp8",
                ..PROVEN
            },
            MixedScope { cards: 2, ..PROVEN },
            // an RTX 4090, f16 and E4M3 caches, one card, no tower
            MixedScope {
                compute_capability: Some((8, 9)),
                ..PROVEN
            },
            MixedScope {
                compute_capability: Some((8, 9)),
                kv_cache: "fp8",
                ..PROVEN
            },
        ] {
            assert_eq!(nvidia_mixed_proven(proven), Ok(None));
        }
        assert_eq!(
            nvidia_mixed_proven(MixedScope {
                tower: true,
                ..PROVEN
            }),
            Ok(None)
        );
        for (name, scope) in [
            ("tensor group", MixedScope { cards: 4, ..PROVEN }),
            (
                "tower on Ada",
                MixedScope {
                    tower: true,
                    compute_capability: Some((8, 9)),
                    ..PROVEN
                },
            ),
            (
                "drafter",
                MixedScope {
                    drafter: true,
                    ..PROVEN
                },
            ),
            (
                "Hopper",
                MixedScope {
                    compute_capability: Some((9, 0)),
                    ..PROVEN
                },
            ),
            (
                "fp8 cache on a GB10",
                MixedScope {
                    kv_cache: "fp8",
                    compute_capability: Some((12, 1)),
                    ..PROVEN
                },
            ),
            (
                "A100",
                MixedScope {
                    compute_capability: Some((8, 0)),
                    ..PROVEN
                },
            ),
            (
                "unreadable",
                MixedScope {
                    compute_capability: None,
                    ..PROVEN
                },
            ),
            (
                "fp8 cache on Hopper",
                MixedScope {
                    kv_cache: "fp8",
                    compute_capability: Some((9, 0)),
                    ..PROVEN
                },
            ),
            ("a group of four", MixedScope { cards: 4, ..PROVEN }),
            (
                "an unreadable composition",
                MixedScope { cards: 0, ..PROVEN },
            ),
        ] {
            let outside = nvidia_mixed_proven(scope);
            assert!(outside.is_err(), "{name} is outside the proven scope");
            let (mixed, line) = decide_mixed_rounds(
                MixedRoundsDeclaration::Unproven {
                    pending: outside.err().unwrap_or(""),
                },
                true,
            );
            assert_eq!(mixed, None, "{name}: {line}");
            assert!(
                line.starts_with("mixed_rounds=off reason=\"not proven bit for bit yet"),
                "{line}"
            );
        }
    }

    /// **Mixed rounds are off unless a backend is proven** (TF-P02-128): AMD refuses, the CPU is
    /// unproven and stays off; a lossy decode head refuses even a declared backend.
    ///
    /// **Mutation.** Let an unproven declaration mix: the CPU mixes and this fails.
    #[test]
    fn mixed_rounds_are_off_unless_declared_and_never_through_a_refusal() {
        for rewinds in [false, true] {
            assert!(matches!(
                mixed_rounds_declared(Backend::Cpu, rewinds, OUTSIDE),
                MixedRoundsDeclaration::Unproven { .. }
            ));
        }
        for backend in [Backend::Amd] {
            for rewinds in [false, true] {
                let declared = mixed_rounds_declared(backend, rewinds, OUTSIDE);
                assert!(matches!(declared, MixedRoundsDeclaration::Refused(_)));
                let (mixed, line) = decide_mixed_rounds(declared, true);
                assert_eq!(mixed, None, "{line}");
                assert!(line.starts_with("mixed_rounds=off reason="), "{line}");
            }
        }
        let proven = MixedRoundsDeclaration::Declared(MixedRounds::whole(512));
        let unproven = MixedRoundsDeclaration::Unproven { pending: "a proof" };
        assert_eq!(
            decide_mixed_rounds(proven, true).0,
            Some(MixedRounds::whole(512))
        );
        assert_eq!(decide_mixed_rounds(proven, false).0, None);
        assert_eq!(decide_mixed_rounds(unproven, true).0, None);
        assert_eq!(decide_mixed_rounds(unproven, false).0, None);
    }

    /// **This binary names its backend crate in one file, and this is that file.**
    ///
    /// `ADR-0005` §4a as the PM corrected it on 2026-08-25: a measured number enters the gate matrix
    /// when its label is stamped by the serving entry over an attested device **and** when no file
    /// of the binary outside the adapter names a `tenta_backend_*` element. The second half was
    /// false — thirty-eight lines of code across four files — and this rule is what keeps it true
    /// now that it is not.
    ///
    /// **A source census, and here that is the right instrument rather than the usual mistake.**
    /// This tree has been bitten repeatedly by censuses standing in for behaviour: a needle says a
    /// line is written, never that it does anything, and `INVENTORY.md` §5.1 counts forty recorded
    /// occasions where that let a defect back in. The invariant here is not a behaviour. It *is* a
    /// property of the source text — which files may name a crate — so text is what it reads, and
    /// there is nothing it could be standing in for.
    ///
    /// **Comments are stripped**, because prose about the backend is not a dependency on it. Four
    /// doc comments in `main.rs`, `serve.rs` and `qwen.rs` name the crate while telling the history
    /// of a road that no longer runs through them, and deleting that history to satisfy a grep
    /// would be the wrong trade.
    ///
    /// **And since TF-P02-068 phase C, slice S4, the binary takes no placement from its backend.**
    /// The pool and weight asks were re-exported from `tenta_backend_amd::kernels::chunk` in this
    /// file, and the served-window rule and the per-model division of one card were written in
    /// `main.rs`. All of it is the host half of placement's now (`tenta-placement-host`), reached
    /// through `tenta_serving::placement`. So this census also holds three things a later edit could
    /// quietly undo, each of them a property of the text again:
    ///
    /// 1. This file names no placement vocabulary — not the two asks, not the device share, not the
    ///    headroom — so none of it comes from the backend by the one road the backend has.
    /// 2. No file of the binary declares the host rules again (`mod window`, a `ServedWindow`, a
    ///    `ModelDemand`, `divided_budgets`, a window rule or a padding of its own). A copy here
    ///    would be a second rule nobody keeps in step with the first, and a `ServedWindow` of the
    ///    binary's own would have a constructor this binary can reach.
    /// 3. `tenta_placement`, the device-side half, is named in this file alone and only on a
    ///    `#[cfg(test)]` line: the binary's edge to it is a development one, for its tests' reports,
    ///    and a shipped build has no road to a reading, a placer, a decision, a baseline, a plan or a
    ///    device share (`the_reports_are_minted_by_this_backend_alone` in `backends/amd` refuses a
    ///    normal edge).
    ///
    /// 4. And since slice S5 no file reads the card's memory off the native context: the reading
    ///    before any load is group 18's (ADR-0039), and the headroom and granule the backend reports
    ///    there are not taken from it as constants either.
    ///
    /// **Mutation.** Reach the backend crate from any other file of this binary, or delete the
    /// stripper so a comment satisfies the count; re-export an ask from the backend again; declare
    /// the window rule, the window, the demand or the division in any file of the binary; name
    /// `tenta_placement` outside a test line of this file; or read `device_memory` anywhere: this
    /// fails.
    #[test]
    fn the_binary_names_its_backend_in_one_place() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        // **Every `.rs` under `src`, however deep, named by its path from `src`.** This read the
        // top level only, and slice S4's review put a window shape of its own in `src/shape/mod.rs`
        // with every suite green. `serve::tests::this_binary_has_one_road_to_an_attestation` holds
        // the other half: every source rustc compiles into this binary is under `src`, reached
        // through no `#[path]` and no `include!`, and read by the same kind of walk.
        let mut sources = Vec::new();
        let mut pending = vec![root.clone()];
        while let Some(directory) = pending.pop() {
            for entry in std::fs::read_dir(&directory).expect("a source directory of the binary") {
                let path = entry.expect("a readable directory entry").path();
                if path.is_dir() {
                    pending.push(path);
                } else if path.extension().and_then(|extension| extension.to_str()) == Some("rs") {
                    sources.push(path);
                }
            }
        }
        let mut checked = 0;
        let sources_read = sources.clone();
        for path in sources {
            let name = path
                .strip_prefix(&root)
                .expect("under the source directory")
                .to_string_lossy()
                .replace('\\', "/");
            let text = std::fs::read_to_string(&path).expect("a readable source file");
            let code = crate::serve::tests::source_without_comments(&text, true);
            checked += 1;
            let mentions = code.matches("tenta_backend_").count();
            // Literals too, for these three: this test's own sentences name what they refuse.
            let bare = crate::serve::tests::stripped_of_comments_and_literals(&text);
            let words: Vec<&str> = bare
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .collect();
            let word_count = |name: &str| words.iter().filter(|word| **word == name).count();
            let flat = bare.split_whitespace().collect::<Vec<_>>().join(" ");
            for declaration in [
                "mod window",
                "struct ServedWindow",
                "struct ModelDemand",
                "fn divided_budgets",
                "fn served_window",
                "fn served_window_of",
                "fn served_window_of_report",
                "fn admission_padding",
            ] {
                assert!(
                    !flat.contains(declaration),
                    "`{name}` declares `{declaration}`: the host rules of placement are \
                     `tenta-placement-host`'s and this binary reaches them through \
                     `tenta_serving::placement` (TF-P02-068 slice S4); a copy here is a second rule"
                );
            }
            // **4. No file reads the card's memory around the ABI** (TF-P02-068 slice S5). The
            // pre-load reading was `open_primary_context()?.device_memory()?.available()` in this
            // file; it is group 18's `get_placement_capabilities` now, reached through
            // `plugin_session`. The two readings a context offers are refused by name in every
            // file, and — because slice S5's review read `opened_with()`, a synonym, the moment
            // `device_memory` was banned — the context itself is test-only in this file and named
            // by no other: production reaches it through `host_stamp`, which answers three values.
            for reading in ["device_memory", "opened_with", "memory_totals"] {
                assert_eq!(
                    word_count(reading),
                    0,
                    "`{name}` reads the card's memory off the native context (`{reading}`), around \
                     the placement ABI that reports it (ADR-0039)"
                );
            }
            if name != "backend.rs" {
                assert_eq!(
                    word_count("NativeContext"),
                    0,
                    "`{name}` names the native context; the binary reaches it through the adapter's \
                     `host_stamp` alone"
                );
            }
            let device_side = word_count("tenta_placement");
            if name == "backend.rs" {
                for vocabulary in [
                    "KvPoolSize",
                    "WeightsOnCard",
                    "CardBlocks",
                    "FIT_HEADROOM_BYTES",
                    "DRIVER_HEADROOM_BYTES",
                    "DEVICE_ALLOCATION_GRANULE_BYTES",
                ] {
                    assert_eq!(
                        word_count(vocabulary),
                        0,
                        "the adapter names `{vocabulary}` again, which is placement vocabulary taken \
                         from the backend; the binary takes it from `tenta_serving::placement`"
                    );
                }
                assert_eq!(
                    device_side, 1,
                    "the adapter names the device-side half of placement {device_side} time(s); \
                     once is the test-only re-export of the two reports"
                );
                // **And the shapes, counted.** The ban below exempted this file whole, and the
                // review once added a second constant here — a plausible "mixed" shape — and
                // pointed a call site at it, every suite green. Since the ADR-0039 amendment of
                // 2026-10-06 production has two roads, each named twice (its type and its
                // constructor): `window_shape`, the selected backend's block from its own report
                // (and once more as the return type of `PlacementReports::window`, its one
                // caller), and `chunk_shape`, the start-up check that reads the chunk alone; the
                // test-only `WINDOW_SHAPE` is the third.
                assert_eq!(
                    word_count("WindowShape"),
                    8,
                    "the adapter names `WindowShape` more than its three shapes need, which is \
                     another shape the window rule can be handed"
                );
                assert!(
                    flat.contains(
                        "#[cfg(test)] pub(crate) const WINDOW_SHAPE: \
                         tenta_serving::placement::WindowShape = {"
                    ) && flat.contains(
                        "pub(crate) fn window_shape( block_positions: u64, prefill_chunk_positions: \
                         u64, )"
                    ),
                    "the adapter's shapes are no longer the backend's report and the tests' constant"
                );
                // The context: re-exported for the tests only, opened in production by
                // `host_stamp` alone, and never handed out.
                assert!(
                    flat.contains(
                        "#[cfg(test)] pub(crate) use tenta_backend_amd::submit::NativeContext;"
                    ) && flat.contains(
                        "#[cfg(test)] pub(crate) fn open_primary_context() -> std::io::Result<NativeContext> {"
                    ),
                    "the adapter hands the native context to production code again"
                );
                assert_eq!(
                    flat.matches("open_primary()").count(),
                    2,
                    "the context is opened by the test-only road and by `host_stamp`, and nowhere else"
                );
                // Every mention of the type, counted: the test-only re-export, the test-only
                // function's return type and its open, and `host_stamp`'s one open. Round 2 of the
                // review opened the card with `NativeContext::open(device)` — no `open_primary` —
                // and read its sysfs counters with every suite green.
                assert_eq!(
                    word_count("NativeContext"),
                    4,
                    "the adapter names the native context outside the four places it may"
                );
                assert!(
                    flat.contains(
                        "let context = tenta_backend_amd::submit::NativeContext::open_primary()?; \
                         let stamp = context.host_stamp(); Ok(( stamp.kernel_release().map(str::to_owned), \
                         Some(stamp.kfd_ioctl_minor()), stamp.gpu_firmware(), ))"
                    ),
                    "`host_stamp` reads something of the context besides the stamp"
                );
                assert!(
                    flat.contains(
                        "#[cfg(test)] pub(crate) use tenta_placement::{KvPool, Placement};"
                    ),
                    "the one mention of `tenta_placement` is no longer the test-only re-export of \
                     the two reports, so a shipped build of this binary names the device-side half"
                );
            } else {
                // **And the window shape is the adapter's alone.** The rule takes the backend's
                // block and chunk as a value since slice S4; a call site that built its own — the
                // review wrote `WindowShape::new(64, 256)` in the one-model road with every suite
                // green — would size the window against a card that is not this one. `WINDOW_SHAPE`
                // is the only shape the binary may pass, and naming the type is the only way to
                // write another.
                assert_eq!(
                    word_count("WindowShape"),
                    0,
                    "`{name}` names `WindowShape`, so it can hand the window rule a shape other than \
                     this backend's `WINDOW_SHAPE`"
                );
                assert!(
                    !flat.contains("ReportedWindow::"),
                    "`{name}` reaches a window shape through `ReportedWindow::`, which is a name \
                     for a reported shape and never a road to another"
                );
                assert_eq!(
                    device_side, 0,
                    "`{name}` names `tenta_placement` {device_side} time(s); the binary's edge to \
                     the device-side half of placement is for its tests' reports, through this file"
                );
            }
            // **The second backend is named for two things and nothing else** (TF-P02-068 slice
            // S6; the review's R1-6): its registration and the one physical device it has. Its
            // executor's process-wide state, its placement arithmetic and its conformance matrix
            // are all public items a line here could reach around the plugin ABI.
            let cpu = bare.matches("tenta_backend_cpu").count();
            if name == "backend.rs" {
                let flat_code = &flat;
                assert_eq!(
                    bare.matches("tenta_backend_cpu::MAX_WORKSPACE_SEATS")
                        .count(),
                    1
                );
                assert_eq!(
                    bare.matches("tenta_backend_cpu::graph::CPU_GRAPH_MEMORY_BYTES")
                        .count(),
                    2
                );
                assert_eq!(
                    cpu, 14,
                    "the adapter names `tenta_backend_cpu` {cpu} time(s); fourteen times cover the CPU workspace seat limit, the graph quota cross-check, the test that holds the encoder rows to the CPU's own constants (twice), registration, device, measured provenance, the graph class quota (S4d E1), the graph group it declares (TF-P02-080 S6-A), its registration's largest allocation (TF-P02-026), the operating system's available-memory reading where `/proc/meminfo` does not exist (Windows; the CPU decoder's resident budget, TF-P02-104) the hybrid engine's `--diagnostics stage-times` switch and Gemma 4's `--diagnostics gemma4-layers` switch"
                );
                assert!(
                    flat_code.contains("=> tenta_backend_cpu::diagnostics::stage_times(),"),
                    "the CPU's diagnostic is its switch, called by name"
                );
                assert!(
                    flat_code.contains(
                        "Backend::Cpu => { tenta_backend_cpu::capability::cpu_capabilities() .limits .max_allocation_bytes }"
                    ),
                    "the slot bound reads the CPU registration's largest allocation"
                );
                assert!(
                    flat_code.contains(
                        "Backend::Cpu => tenta_backend_cpu::hosted(registry, retention, original),"
                    ) && flat_code.contains(
                        "Backend::Cpu => Ok(tenta_backend_cpu::executor::CPU_PHYSICAL_DEVICE),"
                    ) && flat_code.contains("Some(tenta_backend_cpu::attest::kernel_release()?),")
                        && flat_code.contains("tenta_backend_cpu::attest::available_memory()")
                        && flat_code.contains(
                            "Backend::Cpu => tenta_backend_cpu::attest::attested_primary_device(),"
                        )
                        && flat_code.contains(
                            "Backend::Cpu => tenta_backend_cpu::graph::CPU_GRAPH_MEMORY_BYTES,"
                        )
                        && flat_code.contains(
                            "Backend::Cpu => tenta_backend_cpu::capability::cpu_capabilities().tensor_graph,"
                        ),
                    "the adapter names the CPU backend for something other than its registration, \
                     its device, its provenance, its graph class quota and its graph group"
                );
            }
            // **The third backend likewise** (TF-P02-077): the Apple GPU backend is named for its
            // registration and the device it opens, behind the one `cfg` that builds it, and for
            // nothing else — not its executor, its placement arithmetic or its Metal device.
            // Since slice S1 of TF-P02-077 it also loads models, so two more: the device it
            // attests (`attest::attested_primary_device`, the twin of AMD's) and the kernel
            // release a measurement on it is stamped with.
            let apple = bare.matches("tenta_backend_apple_gpu").count();
            if name == "backend.rs" {
                assert_eq!(
                    apple, 24,
                    "the adapter names `tenta_backend_apple_gpu` {apple} time(s); twenty-four is its \
                     one import of the hybrid engine's seat records and its pricing (the floor of one budget, 2026-11-21), its \
                     registration, its device, its attestation, its kernel release, the graph \
                     group it declares (TF-P02-080 S6-A), the host memory a graph account \
                     reads where there is no `/proc/meminfo`, what the whole system has wired, the instruments \
                     `--diagnostics` switches on, the one import of its DSpine drafter's \
                     sizing (TF-P02-104), the process allocator of a macOS server, the process's \
                     physical footprint, what the device has allocated and the host memory its \
                     device price charges (the RAM \
                     line's remainder), the runs its Stream program's cut of a packed prompt call walks \
                     (ABI 82), the chunks of NemoChonk Nano's cut pass and the rows of its longest \
                     one, the rows of its verify, the bytes of a seat its head drafts for and those its \
                     head keeps beside its file, the budget of its head's rows, the words of its prompt and the blocks a lone one runs side by side, and the read rates it states for the device it opened (the \
                     plan's estimate of a streamed order); a voice \
                     is a model, not a name"
                );
                assert!(
                    flat.contains("use tenta_backend_apple_gpu::HostAllocator;"),
                    "the adapter names the macOS process allocator through its one import"
                );
                assert!(
                    flat.contains("use tenta_backend_apple_gpu::dspine as apple_dspine;"),
                    "the adapter names the Apple GPU's DSpine sizing through its one import"
                );
                assert!(
                    flat.contains(
                        "use tenta_backend_apple_gpu::diagnostics::{AppleDiagnostics, set};"
                    ),
                    "the adapter names the Apple GPU backend's instruments in `enable_diagnostics`"
                );
                assert!(
                    flat.contains(
                        "Backend::AppleGpu => tenta_backend_apple_gpu::hosted(registry, \
                         retention, original),"
                    ) && flat.contains(
                        "Backend::AppleGpu => tenta_backend_apple_gpu::default_physical_device(),"
                    ) && flat.contains(
                        "Backend::AppleGpu => tenta_backend_apple_gpu::attest::attested_primary_device(),"
                    ) && flat.contains(
                        "Backend::AppleGpu => Ok(( \
                         tenta_backend_apple_gpu::attest::kernel_release(), None, None, )),"
                    ) && flat.contains(
                        "Backend::AppleGpu => tenta_backend_apple_gpu::capability::serves_tensor_graphs(),"
                    ),
                    "the adapter names the Apple GPU backend for something other than its \
                     registration, its device, its attestation, its kernel release and its graph \
                     group"
                );
            }
            if name == "backend.rs" {
                assert!(
                    mentions > 0,
                    "the adapter stopped naming a backend at all, so either it is not the adapter \
                     any more or this rule is guarding an empty file"
                );
                continue;
            }
            assert_eq!(
                mentions, 0,
                "`{name}` names a backend crate {mentions} time(s) in code. This binary reaches a \
                 device through `crate::backend` and nothing else, so that a second backend is one \
                 file to write instead of a search (ADR-0005 §4a, TF-P02-029)"
            );
        }
        assert!(
            checked >= 5,
            "the sweep read {checked} files, which is fewer than this binary has: it is not \
             looking where it thinks it is"
        );

        // **And the shipped build compiles nothing this walk did not read** (TF-P02-068 slice S5).
        // `serve::tests::this_binary_has_one_road_to_an_attestation` holds the test binary's
        // dep-info to `src`, and slice S5's review walked around it with a module the test build
        // does not compile: `#[cfg(not(test))]` on a module a `macro_rules!` `meta` fragment gives a
        // `path` — the file sits outside `src`, only the shipped binary compiles it, and every test
        // stayed green. So the dep-info of the shipped build is read too, from rustc itself.
        let walked = std::collections::BTreeSet::from_iter(
            sources_read
                .iter()
                .map(|path| path.canonicalize().unwrap_or_else(|_| path.clone())),
        );
        let src = root.canonicalize().unwrap_or_else(|_| root.clone());
        // **Both profiles**: round 2 of the review moved the module behind
        // `#[cfg(not(debug_assertions))]`, which only the release build compiles.
        let mut shipped = shipped_sources(&["-p", "tenta", "--bin", "tenta", "--features", "amd"]);
        shipped.extend(shipped_sources(&[
            "-p",
            "tenta",
            "--bin",
            "tenta",
            "--features",
            "amd",
            "--release",
        ]));
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let manifest = manifest.canonicalize().unwrap_or(manifest);
        let stray: Vec<_> = shipped
            .iter()
            .filter(|path| {
                **path != manifest && (!path.starts_with(&src) || !walked.contains(*path))
            })
            .collect();
        assert!(
            stray.is_empty(),
            "the shipped binary compiles sources this census does not read: {stray:#?}"
        );
    }

    /// **Every source rustc compiles into a shipped build of one target**, from the dep-info it
    /// writes when asked: `cargo rustc <args> -- --emit=dep-info=<file>`, run from the workspace
    /// with the environment's target directory, so the build is the one a release would make and
    /// not the test build's. Shared with `tenta-serving`'s census, which asks the same of its lib.
    pub(crate) fn shipped_sources(
        target: &[&str],
    ) -> std::collections::BTreeSet<std::path::PathBuf> {
        let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let runtime = runtime.canonicalize().unwrap_or(runtime);
        let scratch = std::env::temp_dir().join(format!(
            "tentaforge-shipped-sources-{}-{}",
            std::process::id(),
            target.join("-").replace(['/', ' '], "_")
        ));
        std::fs::create_dir_all(&scratch).expect("a private scratch directory");
        let dep_info = scratch.join("shipped.d");
        let output = std::process::Command::new(
            std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned()),
        )
        .current_dir(&runtime)
        .arg("rustc")
        .args(target)
        .arg("--")
        .arg(format!("--emit=dep-info={}", dep_info.display()))
        .output()
        .expect("cargo rustc starts");
        let recorded = std::fs::read_to_string(&dep_info);
        let _ = std::fs::remove_dir_all(&scratch);
        assert!(
            output.status.success(),
            "cargo rustc for the shipped build failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let recorded = recorded.expect("rustc wrote the shipped build's dep-info");
        let sources: std::collections::BTreeSet<_> = recorded
            .lines()
            .next()
            .and_then(|line| line.split_once(": "))
            .map(|(_, rest)| rest)
            .expect("dep-info names the sources after the target")
            .split_whitespace()
            .map(|name| runtime.join(name))
            .map(|path| path.canonicalize().unwrap_or(path))
            // The staged companion UI executable `build.rs` embeds: build output, not source.
            .filter(|path| {
                path.file_name()
                    .is_none_or(|name| name != "embedded-ui.bin")
            })
            .collect();
        assert!(
            sources.len() >= 5,
            "rustc recorded {} sources for the shipped build, so the comparison is vacuous",
            sources.len()
        );
        sources
    }

    /// **The shape the window rule is handed is this backend's, and the chunk is the one the
    /// composition configures.** Admission charges an engine that declares no minimum the
    /// configured prefill chunk (`CHUNK_TOKENS_PER_PREFILL_CHUNK`), so the shape's chunk has to be
    /// that number, and its block the positions one block of the pool holds.
    ///
    /// **Mutation.** Build the shape from any other two numbers: this fails.
    #[test]
    fn the_window_shape_is_this_backends_block_and_the_configured_chunk() {
        assert_eq!(
            super::WINDOW_SHAPE.block_positions(),
            tenta_backend_amd::kernels::chunk::KV_BLOCK_POSITIONS
        );
        assert_eq!(
            super::WINDOW_SHAPE.prefill_chunk() as u64,
            crate::serve::chunk_tokens_per_prefill_chunk()
        );
    }

    /// **Every pair this board runs has a tag for each half, and each name its own** (ADR-0039):
    /// the catalogue's names are the numeric registry's, the tags are the ABI's, and a name mapped
    /// to another half's tag would size a pool block this run is not going to cut.
    ///
    /// **Mutation.** Map `int4` or `fp8-e4m3` to another tag, or answer a tag for a name the
    /// catalogue lists and this board does not run: this fails.
    #[test]
    fn the_declared_encodings_cross_as_the_abi_tags_of_their_names() {
        use tenta_serving::plugin::KvBlockBytesRepr as Kv;
        let mut runs = 0;
        for entry in super::cache_catalogue() {
            if entry.runs.is_none() {
                continue;
            }
            runs += 1;
            let keys = super::encoding_tag(entry.keys).expect("a key tag");
            let values = super::encoding_tag(entry.values).expect("a value tag");
            let expected = |name: &str| match name {
                "fp16" => Kv::ENCODING_FP16,
                "int4" => Kv::ENCODING_INT4,
                _ => Kv::ENCODING_FP8_E4M3,
            };
            assert_eq!(
                (keys, values),
                (expected(entry.keys), expected(entry.values))
            );
            assert!(Kv::defines(keys) && Kv::defines(values));
        }
        assert!(
            runs >= 2,
            "the board runs at least half precision and the narrow pair"
        );
        assert_eq!(
            super::encoding_tag("fp16").expect("fp16"),
            Kv::ENCODING_FP16
        );
        assert_eq!(
            super::encoding_tag("int4").expect("int4"),
            Kv::ENCODING_INT4
        );
        assert_eq!(
            super::encoding_tag("fp8-e4m3").expect("fp8"),
            Kv::ENCODING_FP8_E4M3
        );
        for untagged in ["int8", "nvfp4", "mxfp4", ""] {
            assert!(super::encoding_tag(untagged).is_err(), "{untagged}");
        }
    }

    #[test]
    fn an_http_wildcard_in_a_string_cannot_hide_backend_calls() {
        let source = r##"let raw = r#"Accept: */*"#; let plain = "/*";
            /* ignored /* nested */ */ backend_call(); // ignored"##;
        let kept = crate::serve::tests::source_without_comments(source, true);
        let bare = crate::serve::tests::stripped_of_comments_and_literals(source);
        assert!(kept.contains("Accept: */*"));
        assert!(!bare.contains("Accept:"));
        for code in [kept, bare] {
            assert!(code.contains("backend_call();"));
            assert!(!code.contains("ignored"));
        }
    }
}

#[cfg(test)]
pub(crate) mod drafter_sizing_tests {
    use super::*;
    use tenta_serving::dflash::DrafterKind;

    /// The Qwen 3.8 27B's shape, the target the drafters here are planned beside.
    pub(crate) fn qwen38_27b() -> tenta_serving::plugin::ModelShapeRepr {
        tenta_serving::plugin::ModelShapeRepr {
            struct_size: std::mem::size_of::<tenta_serving::plugin::ModelShapeRepr>(),
            layers: 64,
            hidden: 5120,
            feed_forward: 17408,
            query_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            kv_elements: 1024,
            rotary_dim: 64,
            rope_base_bits: 10_000_000.0_f32.to_bits(),
            epsilon_bits: 1.0e-6_f32.to_bits(),
            context: 262_144,
            vocabulary: 248_320,
            recurrence_present: 1,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 128,
            recurrence_key_heads: 16,
            recurrence_value_heads: 48,
            recurrence_conv_kernel: 4,
            recurrence_full_attention_interval: 4,
            moe: tenta_serving::plugin::MoeShapeRepr::NONE,
            stream: tenta_serving::plugin::StreamShapeRepr::NONE,
            kv_layout: tenta_serving::plugin::KvLayoutRepr::NONE,
            suppressed: tenta_serving::plugin::SuppressedTokensRepr::NONE,
        }
    }

    /// Qwen4-35B-A3B's shape as its GGUF states it (a routed stream over a hybrid of 40 layers of 2,048).
    pub(crate) fn qwen4_35b_a3b() -> tenta_serving::plugin::ModelShapeRepr {
        let mut shape = qwen38_27b();
        shape.layers = 40;
        shape.hidden = 2_048;
        shape.feed_forward = 512;
        shape.query_heads = 16;
        shape.kv_heads = 2;
        shape.kv_elements = 512;
        shape.recurrence_value_heads = 32;
        shape.moe = tenta_serving::plugin::MoeShapeRepr {
            moe_present: 1,
            expert_count: 256,
            top_k: 8,
            expert_width: 512,
            shared_experts: 1,
            shared_width: 512,
            moe_layers: 40,
            shared_gate: 1,
        };
        shape.stream = tenta_serving::plugin::StreamShapeRepr {
            stream_present: 1,
            branches: 4,
            branch_rank: 256,
            index_heads: 4,
            index_kv_heads: 1,
            index_head_dim: 128,
            index_budget: 2_048,
            index_block: 4,
            table_layer: 1,
            table_rows: 160_003_584 / 128,
            table_width: 128,
            table_heads: 16,
            table_conv_kernel: 4,
            table_conv_dilation: 3,
            draft_layers: 0,
            reserved: 0,
        };
        shape
    }

    /// **A backend's stated seat records are its own function's** (the coordinator's ruling of 2026-11-21): AMD's row is
    /// `one_budget_seat_record_bytes` (the 27B's record 157,286,400 B, its shadow as much again), NVIDIA and the CPU state
    /// none, so the host's estimate stands for them.
    ///
    /// **Mutation (run).** Drop AMD's row: it answers `None` and this fails.
    #[test]
    fn a_backends_stated_seat_records_are_its_own() {
        let shape = qwen38_27b();
        assert_eq!(
            stated_seat_records(Backend::Amd, &shape, true, 2 << 20),
            Some(2 * 157_286_400)
        );
        assert_eq!(
            stated_seat_records(Backend::Amd, &shape, false, 2 << 20),
            tenta_backend_amd::plugin::capability::one_budget_seat_record_bytes(&shape, false)
        );
        assert_eq!(stated_seat_records(Backend::Cpu, &shape, true, 4096), None);
    }

    /// **Only the Apple GPU draws its snapshot pages from `P`** (the coordinator's ruling of 2026-11-22): the CPU's host
    /// copies, AMD's host store and NVIDIA's own kinds stand beside it.
    ///
    /// **Mutation (by reading).** Answer true for every backend: the CPU and AMD rows fail.
    #[test]
    fn only_the_apple_gpu_draws_its_snapshot_pages_from_p() {
        assert!(!snapshot_pages_in_p(Backend::Cpu));
        assert!(!snapshot_pages_in_p(Backend::Amd));
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        assert!(!snapshot_pages_in_p(Backend::Nvidia));
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        assert!(snapshot_pages_in_p(Backend::AppleGpu));
    }

    /// **The CPU encoder rows are the CPU's own constants**: the requests it runs at once and the window it serves at most.
    ///
    /// **Mutation (by reading).** Move either row or either constant: an equality fails.
    #[test]
    fn the_cpu_encoder_rows_are_the_cpus_own() {
        assert_eq!(
            CPU_ENCODER_REQUESTS_AT_ONCE,
            u64::from(tenta_backend_cpu::capability::ENCODER_REQUESTS_AT_ONCE)
        );
        assert_eq!(
            CPU_ENCODER_WINDOW as u64,
            tenta_backend_cpu::capability::ENCODER_WINDOW
        );
    }

    /// **The Apple GPU's stated seat records are the hybrid engine's buffers in whole granules**: the 27B's state set, its
    /// checkpoint and its replay rows (226,295,808 B before rounding), in place of the host's 379 MB estimate.
    ///
    /// **Mutation (by reading on Windows, run on the Mac).** Drop the row, or sum without rounding: a figure moves.
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn the_apple_gpus_stated_seat_records_are_its_engines() {
        let shape = qwen38_27b();
        let stated = stated_seat_records(Backend::AppleGpu, &shape, true, 16_384).expect("a row");
        let buffers = apple_seat_record_buffers(&shape, true, false).expect("buffers");
        assert_eq!(
            stated,
            buffers
                .iter()
                .map(|bytes| bytes.div_ceil(16_384) * 16_384)
                .sum::<u64>()
        );
        assert!((226_295_808..379_060_224).contains(&stated), "{stated}");
    }

    /// **The rows the host cuts an NVIDIA drafter for are the engine's** (`plugin::engine_pass_rows`, the seal's rule):
    /// the 27B's prompt pass at a 256-token chunk on a 24 GB sm_86 card, a chunk wider than the pass at the chunk, and
    /// never the seats.
    ///
    /// **Mutation.** Widen the rows by the seats, or read the card's pass ceiling in place of the target's pass: this
    /// fails.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn the_drafters_rows_are_the_target_engines() {
        let target = qwen38_27b();
        let rows = |chunk| {
            tenta_backend_nvidia::plugin::engine_pass_rows(
                &target,
                chunk,
                Some(24 << 30),
                Some((8, 6)),
                1,
            )
        };
        assert_eq!(rows(256), 256);
        assert_eq!(rows(1024), 1024);
        assert_eq!(
            nvidia_drafter_rows(
                DrafterTarget {
                    window: 262_144,
                    shape: &target,
                    unified: false,
                },
                1,
            ),
            nvidia_engine_pass_rows(&target, 1)
        );
    }

    /// **Which backend runs which drafter kind** is decided before anything is fetched: AMD runs
    /// each kind (of the MTP heads NemoChonk Nano's alone), the CPU backend none, and the Apple GPU backend (where built) both.
    #[test]
    fn a_backend_is_asked_for_a_kind_before_a_drafter_is_fetched() {
        assert!(runs_drafter_kind(Backend::Amd, DrafterKind::DFlash));
        assert!(runs_drafter_kind(Backend::Amd, DrafterKind::Mtp));
        assert!(!runs_drafter_kind(Backend::Cpu, DrafterKind::DFlash));
        assert!(!runs_drafter_kind(Backend::Cpu, DrafterKind::Mtp));
        assert!(runs_drafter_kind(Backend::Amd, DrafterKind::DSpine));
        assert!(!runs_drafter_kind(Backend::Cpu, DrafterKind::DSpine));
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        {
            assert!(runs_drafter_kind(Backend::AppleGpu, DrafterKind::Mtp));
            assert!(runs_drafter_kind(Backend::AppleGpu, DrafterKind::DFlash));
            // the Apple DSpine head and walk serve since TF-P02-104 slice A4
            assert!(runs_drafter_kind(Backend::AppleGpu, DrafterKind::DSpine));
        }
    }

    /// **Only an NVIDIA tensor group with its prefix cache off, or one big card serving hybrid
    /// models without a drafter, cuts a wider exact pass**: 1,024 rows there; AMD, the CPU, a
    /// small card, a group whose cache is on and any other single card keep 256.
    #[test]
    fn only_a_process_of_dense_qwen3_encoders_on_amd_cuts_the_wide_encoder_pass() {
        use super::release_classes as C;
        let encoders = [
            C::JINA_V5_SMALL,
            C::QWEN3_RERANKER_06B_Q8,
            C::QWEN3_RERANKER_4B_Q8,
        ];
        assert_eq!(wide_encoder_pass(Backend::Amd, &encoders), Some(1_024));
        assert_eq!(wide_encoder_pass(Backend::Amd, &encoders[..1]), Some(1_024));
        // a generator beside them, nothing served, another backend: 256
        assert_eq!(
            wide_encoder_pass(Backend::Amd, &[C::JINA_V5_SMALL, C::QWEN38_MIXED]),
            None
        );
        assert_eq!(wide_encoder_pass(Backend::Amd, &[]), None);
        assert_eq!(wide_encoder_pass(Backend::Cpu, &encoders), None);
        // the bidirectional encoders cut their own pass
        assert_eq!(wide_encoder_pass(Backend::Amd, &[C::NEMOTRON_EMBED]), None);
    }

    #[test]
    fn only_an_nvidia_group_without_its_cache_or_a_wide_hybrid_card_cuts_the_wide_exact_pass() {
        for backend in [Backend::Amd, Backend::Cpu] {
            for (group, cache, wide) in [
                (true, false, false),
                (true, true, false),
                (false, false, false),
                (false, true, true),
            ] {
                assert_eq!(wide_exact_pass(backend, group, cache, wide, true), None);
            }
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        {
            assert_eq!(
                wide_exact_pass(Backend::Nvidia, true, false, false, false),
                Some(1_024)
            );
            assert_eq!(
                wide_exact_pass(Backend::Nvidia, true, true, false, false),
                None
            );
            assert_eq!(
                wide_exact_pass(Backend::Nvidia, true, true, true, false),
                None
            );
            assert_eq!(
                wide_exact_pass(Backend::Nvidia, true, true, false, true),
                Some(1_024)
            );
            assert_eq!(
                wide_exact_pass(Backend::Nvidia, false, false, false, false),
                None
            );
            assert_eq!(
                wide_exact_pass(Backend::Nvidia, false, true, true, false),
                Some(1_024)
            );
            assert_eq!(
                wide_exact_pass(Backend::Nvidia, false, false, true, false),
                Some(1_024)
            );
            // no profile or a dense one: never wide (a drafter does not matter)
            assert!(!single_wide_hybrid(Backend::Nvidia, &[]));
            assert!(!single_wide_hybrid(
                Backend::Nvidia,
                &[super::release_classes::BIELIK_11B]
            ));
            assert!(!single_wide_hybrid(
                Backend::Nvidia,
                &[super::release_classes::QWEN35_4B]
            ));
        }
    }

    /// No layout is listed today; a table that lists one takes it on the Apple GPU alone, for a process all of whose
    /// models it lists.
    #[test]
    fn only_an_apple_process_of_listed_layouts_takes_the_w8a8_prompt() {
        use super::release_classes as C;
        assert!(super::APPLE_W8A8_PROMPT.is_empty());
        let table = [C::GEMMA4_31B_Q40.layout];
        for backend in [Backend::Amd, Backend::Cpu] {
            assert!(!super::apple_w8a8_prompt_in(
                backend,
                &[C::GEMMA4_31B_Q40],
                &table
            ));
        }
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        {
            let apple = Backend::AppleGpu;
            assert!(super::apple_w8a8_prompt_in(
                apple,
                &[C::GEMMA4_31B_Q40],
                &table
            ));
            assert!(!apple_w8a8_prompt(apple, &[C::GEMMA4_31B_Q40]));
            assert!(!super::apple_w8a8_prompt_in(
                apple,
                &[C::GEMMA4_E2B],
                &table
            ));
            assert!(!super::apple_w8a8_prompt_in(
                apple,
                &[C::GEMMA4_31B_Q40, C::GEMMA4_E2B],
                &table
            ));
            assert!(!super::apple_w8a8_prompt_in(apple, &[], &table));
        }
    }

    #[test]
    fn only_an_apple_process_of_tested_classes_cuts_the_512_pass() {
        use super::release_classes as C;
        for backend in [Backend::Amd, Backend::Cpu] {
            for class in [C::BIELIK_7B, C::QWEN35_08B, C::QWEN38_STOCK] {
                assert_eq!(apple_tested_pass(backend, &[class]), None);
            }
        }
        // the table's rows are the tested releases' layouts, and no untested release's
        for tested in [
            C::BIELIK_7B,
            C::BIELIK_11B,
            C::QWEN35_4B,
            C::QWEN38_MXFP4,
            C::QWEN38_STOCK,
            C::QWEN36_NVFP4,
            C::GEMMA4_E2B,
        ] {
            assert!(
                super::APPLE_512_PASS_TESTED.contains(&tested.layout),
                "{tested:?}"
            );
        }
        for untested in [C::QWEN35_08B, C::QWEN38_MIXED, C::JINA_V5_SMALL] {
            assert!(
                !super::APPLE_512_PASS_TESTED.contains(&untested.layout),
                "{untested:?}"
            );
        }
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        {
            let apple = Backend::AppleGpu;
            assert_eq!(apple_tested_pass(apple, &[C::BIELIK_7B]), Some(512));
            assert_eq!(apple_tested_pass(apple, &[C::BIELIK_11B]), Some(512));
            assert_eq!(apple_tested_pass(apple, &[C::QWEN35_4B]), Some(512));
            assert_eq!(apple_tested_pass(apple, &[C::QWEN35_08B]), None);
            assert_eq!(apple_tested_pass(apple, &[C::QWEN38_MXFP4]), Some(512));
            assert_eq!(apple_tested_pass(apple, &[C::QWEN36_NVFP4]), Some(512));
            assert_eq!(apple_tested_pass(apple, &[C::GEMMA4_E2B]), Some(512));
            assert_eq!(
                apple_tested_pass(apple, &[C::GEMMA4_E2B, C::QWEN35_08B]),
                None
            );
            assert_eq!(
                apple_tested_pass(apple, &[C::BIELIK_7B, C::BIELIK_11B]),
                Some(512)
            );
            // no class, a class without its test, or one served beside a tested one: 256
            assert_eq!(apple_tested_pass(apple, &[]), None);
            assert_eq!(apple_tested_pass(apple, &[C::QWEN38_STOCK]), Some(512));
            assert_eq!(
                apple_tested_pass(apple, &[C::QWEN38_STOCK, C::QWEN35_08B]),
                None
            );
            // another quantization recipe of a tested base (its bulk the same, one role's encoding not) is another
            // layout, and keeps 256
            let recipe = tenta_serving::ModelClass {
                layout: [1; 32],
                ..C::BIELIK_7B
            };
            assert_eq!(apple_tested_pass(apple, &[recipe]), None);
        }
    }

    /// **Mutation.** Drop the one-card condition, or take any Gemma 4 among the classes, and an assertion below fails.
    #[test]
    fn only_gemma4_on_one_nvidia_card_cuts_the_wide_pass() {
        use super::release_classes as C;
        for backend in [Backend::Amd, Backend::Cpu] {
            assert_eq!(nvidia_gemma4_pass(backend, true, &[C::GEMMA4_E2B]), None);
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        {
            let nvidia = Backend::Nvidia;
            assert_eq!(
                nvidia_gemma4_pass(nvidia, true, &[C::GEMMA4_E2B]),
                Some(1_024)
            );
            // across cards, another model's class or no class: 256; the rule is asked one model's own class, never a
            // list of several
            assert_eq!(nvidia_gemma4_pass(nvidia, false, &[C::GEMMA4_E2B]), None);
            assert_eq!(
                nvidia_gemma4_pass(nvidia, true, &[C::BIELIK_11B, C::GEMMA4_E2B]),
                None
            );
            assert_eq!(nvidia_gemma4_pass(nvidia, true, &[C::BIELIK_11B]), None);
            assert_eq!(nvidia_gemma4_pass(nvidia, true, &[]), None);
        }
    }

    /// **How NemoChonk Nano's prompts are cut on each backend**: alone, and on AMD and the Apple GPU only on the matrix units.
    ///
    /// **Mutation.** Drop the card count: a span's seats are cut to 2,048 rows, which its cells were not measured with. Drop
    /// AMD's prompt mode: an exact chunk of 2,048 rows, which no layer's end stops, holds the decoders beside it.
    #[test]
    fn nanos_prompts_are_cut_by_one_rule() {
        use super::release_classes as C;
        use crate::precision::Prompt;
        let nano = tenta_serving::ModelClass {
            family: tenta_serving::ModelFamily::NemoChonkNano,
            ..C::GEMMA4_E2B
        };
        let chunk = |rows| NanoCut {
            chunk: Some(rows),
            word: None,
        };
        for one_card in [true, false] {
            let cut = |backend, prompt, classes: &[_]| nano_cut(backend, one_card, prompt, classes);
            assert_eq!(cut(Backend::Amd, Prompt::Q8, &[nano]), chunk(2_048));
            let none = NanoCut::default();
            assert_eq!(cut(Backend::Amd, Prompt::Exact, &[nano]), none);
            assert_eq!(cut(Backend::Amd, Prompt::Q8, &[nano, C::GEMMA4_E2B]), none);
            assert_eq!(cut(Backend::Cpu, Prompt::Q8, &[nano]), none);
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            {
                let rows = if one_card { 2_048 } else { 1_024 };
                assert_eq!(cut(Backend::Nvidia, Prompt::Q8, &[nano]), chunk(rows));
                assert_eq!(cut(Backend::Nvidia, Prompt::Exact, &[nano]), chunk(rows));
                assert_eq!(cut(Backend::Nvidia, Prompt::Q8, &[C::GEMMA4_E2B]), none);
            }
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            {
                let word = NanoCut {
                    chunk: None,
                    word: Some(2_048),
                };
                assert_eq!(cut(Backend::AppleGpu, Prompt::Q8, &[nano]), word);
                assert_eq!(cut(Backend::AppleGpu, Prompt::Fp16, &[nano]), word);
                assert_eq!(cut(Backend::AppleGpu, Prompt::Bf16, &[nano]), none);
                assert_eq!(cut(Backend::AppleGpu, Prompt::Fp16, &[C::GEMMA4_E2B]), none);
                assert_eq!(cut(Backend::AppleGpu, Prompt::Fp16, &[nano, nano]), none);
                assert_eq!(cut(Backend::Cpu, Prompt::Fp16, &[nano]), none);
                assert_eq!(cut(Backend::Amd, Prompt::Fp16, &[nano]), none);
                assert_eq!(cut(Backend::AppleGpu, Prompt::Exact, &[nano]), none);
            }
        }
    }

    /// **Only the pass of Gemma 4 on one NVIDIA card is weighed against its room** ([`ring_prompt_words`]): the words of
    /// `RING_PROMPT_WORDS` up to the widest pass where the start-up kept it; none for another backend, across cards, for
    /// another class or where the start-up's pass is another rule's (the FP8 prompt's).
    ///
    /// **Mutation caught:** the words offered on AMD or the Apple GPU, across cards, or past a pass another rule cut.
    #[test]
    fn only_gemma4_on_one_nvidia_card_weighs_its_prompt_word() {
        use super::release_classes as C;
        for backend in [Backend::Amd, Backend::Cpu] {
            assert!(ring_prompt_words(backend, true, &[C::GEMMA4_E2B], 256).is_empty());
            assert!(ring_prompt_words(backend, true, &[C::GEMMA4_E2B], 1_024).is_empty());
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        {
            let nvidia = Backend::Nvidia;
            assert_eq!(
                ring_prompt_words(nvidia, true, &[C::GEMMA4_E2B], 1_024),
                [1_024, 512, 256]
            );
            assert!(ring_prompt_words(nvidia, false, &[C::GEMMA4_E2B], 1_024).is_empty());
            assert!(ring_prompt_words(nvidia, true, &[C::BIELIK_11B], 1_024).is_empty());
            assert!(ring_prompt_words(nvidia, true, &[C::GEMMA4_E2B], 2_048).is_empty());
        }
    }

    /// **A drafter ring's ask is counted card by card** (AMD's per-rank figures, 1f078b9a2): a block given back frees
    /// on a card only that card's share of its bytes, so the ask is the most any card needs. The pair's DFlash 2 ring
    /// (96,468,992 B, all on the last card) over a block that costs 1 MiB a card needs 92 blocks, where the ring over
    /// the block's 2 MiB summed asked 46; a split DSpine ring (127,926,272 B a card) needs 122; unequal cards take
    /// the larger count; a card that holds no record needs nothing even with no block figure; and figures that do
    /// not line up, or a record on a card with no block figure, ask nothing rather than guess.
    ///
    /// **Mutation.** Divide the records' sum by the blocks' sum: the first row answers 46. Take the first card for
    /// one figure: the unequal one-figure row fails.
    #[test]
    fn a_ring_is_asked_card_by_card() {
        const MIB: u64 = 1 << 20;
        // one figure: the drafter's own card, the last
        assert_eq!(ring_blocks_by_card(&[96_468_992], &[MIB, MIB]), Some(92));
        assert_eq!(ring_blocks_by_card(&[96_468_992], &[2 * MIB]), Some(46));
        assert_eq!(
            ring_blocks_by_card(&[96_468_992], &[4 * MIB, MIB]),
            Some(92)
        );
        // a figure a rank
        assert_eq!(
            ring_blocks_by_card(&[127_926_272, 127_926_272], &[MIB, MIB]),
            Some(122)
        );
        assert_eq!(
            ring_blocks_by_card(&[127_926_272, 127_926_272], &[2 * MIB, MIB]),
            Some(122)
        );
        assert_eq!(ring_blocks_by_card(&[0, 96_468_992], &[0, MIB]), Some(92));
        // rounded up a card
        assert_eq!(ring_blocks_by_card(&[MIB + 1], &[MIB]), Some(2));
        // nothing to ask, and nothing guessed
        assert_eq!(ring_blocks_by_card(&[0], &[MIB]), None);
        assert_eq!(ring_blocks_by_card(&[], &[MIB]), None);
        assert_eq!(ring_blocks_by_card(&[96_468_992], &[]), None);
        assert_eq!(ring_blocks_by_card(&[96_468_992], &[MIB, 0]), None);
        assert_eq!(ring_blocks_by_card(&[1, 1, 1], &[MIB, MIB]), None);
        assert_eq!(ring_blocks_by_card(&[MIB, MIB], &[MIB, 0]), None);
    }

    /// **The host's card number is the NVIDIA driver's ordinal plus one** (the GB10's load-peak row of 2026-11-19 asked
    /// the driver the host's number, an invalid device there): card 1 is ordinal 0, and no card is numbered zero.
    #[test]
    fn a_hosts_card_number_is_the_drivers_ordinal_plus_one() {
        assert_eq!(nvidia_driver_ordinal(1), Some(0));
        assert_eq!(nvidia_driver_ordinal(2), Some(1));
        assert_eq!(nvidia_driver_ordinal(0), None);
    }

    /// **The NVIDIA road's table warm-up, on Linux and on Windows** (the review of 015fb7128, its Medium 1): the shared
    /// executor sizes the n-gram table's warm-up from the reading the session hands it (`host_available`,
    /// [`system_memory_or_os`]) on every backend, so NVIDIA's Stream engine on Windows (no `/proc/meminfo`, the driver
    /// layer's own reading) now warms where it read nothing and warmed nothing, and on Linux it reads `MemAvailable` as
    /// before. Each row: `/proc/meminfo`'s figure, the OS call's, and the warm-up's bytes for Qwen4-35B-A3B's 12.8 GB
    /// table beside its 20.2 GB of other bytes.
    #[test]
    fn the_nvidia_roads_warm_up_reads_one_reading_on_every_system() {
        use tenta_serving::side_rows::{WARM_MARGIN_BYTES, warm_budget, warm_reading};
        let gib = 1_u64 << 30;
        let (table, kept) = (12_800_000_000_u64, 20_200_000_000_u64);
        let room = |available: u64| available - kept - WARM_MARGIN_BYTES;
        // (system, /proc/meminfo, the OS call, the warm-up's bytes)
        let rows: [(&str, Option<u64>, Option<u64>, u64); 5] = [
            ("Linux, a 128 GiB host", Some(128 * gib), Some(1), table),
            (
                "Linux, a 30 GiB host",
                Some(30 * gib),
                Some(128 * gib),
                room(30 * gib),
            ),
            ("Windows, a 64 GiB host", None, Some(64 * gib), table),
            ("Windows, a 24.4 GB host", None, Some(24_400_000_000), 0),
            ("a host read by neither", None, None, 0),
        ];
        for (system, meminfo, os, warmed) in rows {
            let handed = available_or_os(meminfo, os);
            assert_eq!(
                warm_budget(warm_reading(meminfo, handed), table, kept),
                warmed,
                "{system}"
            );
        }
    }

    /// **A backend that offers ABI 22's precision plan is asked for one** (ADR-0050): AMD and the
    /// Apple GPU (the cache pair and the prompt pass), never the CPU backend.
    /// **Only the readings that move no pool read the OS where `/proc` is absent** (Windows 4090: the pool plan regressed from
    /// 980 to 68 MB when the host tier was fed from the OS). A source census: `system_memory_or_os` is called once in the
    /// drafter plan, once for the side rows' table warm-up alone (the executor's `host_available`, 2026-12-15) and, in
    /// `main.rs`, only by the graph road, the cut of the optional stores' defaults and the prefix cache's
    /// memory tier's default (a host store's size, cut under `--ram` with the others), never by a pool division; a load's
    /// peak reads it through `host_available_for_a_load`, which cuts nothing.
    ///
    /// **Mutation.** Read it in another `main.rs` function: this fails.
    #[test]
    fn only_the_readings_that_move_no_pool_read_the_os_memory_where_proc_is_absent() {
        let session = include_str!("plugin_session.rs");
        let main = include_str!("main.rs");
        assert_eq!(session.matches("system_memory_or_os()").count(), 2);
        // the second: the side rows' table warm-up alone (`AdapterModelStepExecutorOptions::host_available`)
        assert_eq!(
            session
                .matches("host_available: crate::backend::system_memory_or_os().available(),")
                .count(),
            1
        );
        let body = |name: &str| {
            main.split_once(&format!("\nfn {name}("))
                .expect("the function")
                .1
                .split_once("\n}\n")
                .expect("its end")
                .0
        };
        assert_eq!(main.matches("system_memory_or_os()").count(), 3);
        assert_eq!(
            body("cache_tier_ram_bytes_now")
                .matches("system_memory_or_os()")
                .count(),
            1
        );
        assert_eq!(
            body("execute_graphs")
                .matches("system_memory_or_os()")
                .count(),
            1
        );
        assert_eq!(
            body("cut_the_host_stores_past")
                .matches("system_memory_or_os()")
                .count(),
            1
        );
        // the read the planner uses is untouched
        assert!(main.contains("SystemMemory::read()"));
        // a reading taken from the OS's own call is a reading
        assert_eq!(
            tenta_serving::placement::SystemMemory::from_os_available(10 << 30).available(),
            Some(10 << 30)
        );
    }

    /// **The process's own memory is read off the status text, anonymous and swapped, and anything else is unread**
    /// (design B; `RssAnon` and `VmSwap` since 2026-12-06): the GB10's own line at its first report, the 31B's default
    /// start at ready with 1.41 GB swapped (one run's three figures), a text without `VmSwap`, a text without `RssAnon`, a line in another unit, and numbers that do not
    /// fit.
    ///
    /// **Mutation.** Leave `VmSwap` out: the 31B's start at ready reads 162 MB where the process holds 1.57
    /// GB. Read `VmRSS`: the
    /// binary's and mapped files' pages count as the process's. Read the figure as bytes: 2,340 MiB reads as 2.3 MB.
    #[test]
    fn the_processes_own_memory_is_read_off_its_status_text() {
        let status = "Name:\ttenta\nVmPeak:\t 9000000 kB\nVmRSS:\t 2466816 kB\nRssAnon:\t 2396160 kB\nVmSwap:\t 0 kB\n";
        assert_eq!(super::process_memory_of(status), Some(2_396_160 * 1024));
        let swapped =
            "Name:\ttenta\nVmRSS:\t 206764 kB\nRssAnon:\t 157720 kB\nVmSwap:\t 1380492 kB\n";
        assert_eq!(
            super::process_memory_of(swapped),
            Some((157_720 + 1_380_492) * 1024)
        );
        assert_eq!(
            super::process_memory_of("RssAnon:\t 12 kB\n"),
            Some(12 * 1024)
        );
        assert_eq!(
            super::process_memory_of("Name:\ttenta\nVmRSS:\t 1 kB\n"),
            None
        );
        assert_eq!(super::process_memory_of("RssAnon:\t 12 mB\n"), None);
        assert_eq!(
            super::process_memory_of("RssAnon:\t 12 kB\nVmSwap:\t 3 mB\n"),
            None
        );
        assert_eq!(
            super::process_memory_of("RssAnon:\t 99999999999999999999 kB\n"),
            None
        );
        assert_eq!(
            super::process_memory_of("RssAnon:\t 18446744073709551615 kB\n"),
            None
        );
        assert_eq!(
            super::process_memory_of(
                "RssAnon:\t 18014398509481983 kB\nVmSwap:\t 18014398509481983 kB\n"
            ),
            None
        );
    }

    #[test]
    fn a_backend_with_a_plan_group_takes_the_precision_options() {
        assert!(Backend::Amd.takes_precision());
        assert!(Backend::Cpu.takes_precision());
        assert!(Backend::Cpu.exact_means_f32_activations());
        assert!(!Backend::Amd.exact_means_f32_activations());
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        assert!(Backend::AppleGpu.takes_precision());
    }

    /// **The MTP head's bytes are its image rounded to 64 plus a key/value cache a seat**: the
    /// stock head over 4,096 positions and two seats.
    #[test]
    fn the_mtp_head_is_its_image_plus_one_layer_of_cache_a_seat() {
        let plan = tenta_serving::mtp::planned(&super::release_classes::stock_target())
            .expect("the stock plan");
        let cache_per_seat = 4096_u64 * 4 * 256 * 4 * 2;
        assert_eq!(cache_per_seat, 33_554_432);
        assert_eq!(
            mtp_device_bytes(&plan.shape, plan.image_bytes, 4096, 2),
            plan.image_bytes + 2 * cache_per_seat
        );
        // An unaligned image is rounded up; a size past memory saturates.
        assert_eq!(mtp_device_bytes(&plan.shape, 65, 0, 1), 128);
        assert_eq!(
            mtp_device_bytes(&plan.shape, u64::MAX, u64::MAX, 8),
            u64::MAX
        );
    }

    /// **A KFD target version is spelt as its target**, the stepping in hex.
    #[test]
    fn a_target_version_is_spelt_as_its_target() {
        assert_eq!(super::gfx_target_name(120_001), "gfx1201");
        assert_eq!(super::gfx_target_name(110_000), "gfx1100");
        assert_eq!(super::gfx_target_name(90_010), "gfx90a");
    }

    /// **The span's targets come from the AMD backend alone.**
    #[test]
    fn only_amd_reports_span_targets() {
        assert!(super::device_targets(super::Backend::Cpu, &[0, 1]).is_err());
    }

    /// The 27B's pinned DFlash drafter.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    fn pinned_27b_drafter() -> tenta_serving::dflash::DFlashShape {
        tenta_serving::dflash::DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 5120,
            hidden_dim: 17408,
            block_size: 8,
            mask_token: 248_070,
            target_layers: vec![5, 19, 33, 47, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            windows: Vec::new(),
            vocabulary: 248_320,
            selector: Some(tenta_serving::dflash::DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
        }
    }

    /// **The NVIDIA drafter's granule is the card's, by the load stage's one rule** (TF-P02-104, 2026-11-24): the driver's
    /// `integrated` attribute where read, else the architecture, else discrete. An sm_86 card (the 3090) is discrete on
    /// every arm but a driver answering `integrated`, so the 27B's pinned drafter at 512 rows over a 262,144-position
    /// window is priced 2,308,964,352 B there, today's figure to the byte; the GB10 (sm_121a, integrated) 2,296,381,440 B.
    /// No 3090 start ran from the GB10's host: this is the 3090's proof. Since 2026-12-25 the capture holds 128 rows more, those
    /// of a decode pass between two segments of a prompt call cut at its layers' ends.
    ///
    /// **Mutation.** Read the architecture before the attribute, or take an unread card as integrated: the arms fail.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn the_nvidia_drafter_is_priced_at_its_cards_granule_by_the_load_stages_rule() {
        use tenta_backend_nvidia::kernel::Target;
        let by_architecture =
            |capability| Target::of_capability(capability).map(Target::shares_host_memory);
        let (sm86, sm121a) = (by_architecture((8, 6)), by_architecture((12, 1)));
        assert_eq!((sm86, sm121a), (Some(false), Some(true)));
        assert!(!memory_shared_by(None, sm86));
        assert!(!memory_shared_by(Some(false), sm86));
        assert!(!memory_shared_by(None, None));
        assert!(!memory_shared_by(Some(false), sm121a));
        assert!(memory_shared_by(None, sm121a));
        assert!(memory_shared_by(Some(true), sm121a));
        let shape = pinned_27b_drafter();
        let price = |unified| {
            nvidia_dflash_device_bytes(
                (&shape, DFlashProducts::Q8),
                (92, 262_144),
                512,
                false,
                unified,
            )
        };
        assert_eq!(price(memory_shared_by(None, sm86)), 2_329_935_872);
        assert_eq!(price(memory_shared_by(Some(false), sm86)), 2_329_935_872);
        assert_eq!(price(memory_shared_by(Some(true), sm121a)), 2_314_731_520);
    }

    /// RadixArk's Qwen4 35B-A3B DFlash 2 drafter's shape (every layer sliding, its convolutions and its selector).
    fn qwen4_dflash2() -> tenta_serving::dflash::DFlashShape {
        tenta_serving::dflash::DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 2048,
            hidden_dim: 6144,
            block_size: 8,
            mask_token: 248_077,
            target_layers: vec![19, 23, 27, 31, 35],
            layers: 5,
            heads: 16,
            kv_heads: 2,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            vocabulary: 248_320,
            selector: Some(tenta_serving::dflash::DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
            windows: vec![Some(2047); 5],
        }
    }

    /// **Meta's DFlash 2 drafter for Muse Glimmer as its GGUF reads**: five layers of 6,656 over the target's taps 1, 13,
    /// 25, 37 and 49, no window of its own but one radius of 2,047, a selector.
    fn muse_glimmer_drafter() -> tenta_serving::dflash::DFlashShape {
        tenta_serving::dflash::DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 6_656,
            hidden_dim: 19_968,
            block_size: 16,
            mask_token: 201_818,
            target_layers: vec![1, 13, 25, 37, 49],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1_000_000.0,
            epsilon: 1e-5,
            conv_group: 16,
            radius: 2_047,
            vocabulary: 202_048,
            selector: Some(tenta_serving::dflash::DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
            windows: Vec::new(),
        }
    }

    /// **A Muse Glimmer drafter is priced as its image keeps its projections and as its products run, on every backend**
    /// (the coordinator's item of 2026-12-19): Meta's GGUF drafter reads as `Q4_K` projections and the BF16 assistant as
    /// `Q8_0`, both drafting for Muse Glimmer, any other drafter as a `Q8_0` one for another target; the GGUF image's card
    /// part is smaller than a `Q8_0` image of its shape, and the Apple GPU's price is smaller by exactly the held
    /// difference; NVIDIA's is its layered drafter's under Muse's products (the codes its `Q4_K` products and Muse's head
    /// keep), its sealed image the `Q4_K` image's bytes and its rotary tables mapped on the host; AMD prices both in
    /// Gemma 4's program, the `Q4_K` image the smaller.
    ///
    /// **Mutation caught:** a GGUF entry read as `Q8_0`, Muse's drafters not marked as Muse's, the image priced at `Q8_0`
    /// on the Apple GPU, NVIDIA's Muse drafter priced through the stream or hybrid engine or without its codes, its load
    /// peak taken from a `Q8_0` image, its tables left off the host, AMD pricing the `Q4_K` image as a `Q8_0` one or
    /// refusing either.
    #[test]
    fn a_muse_glimmer_drafter_is_priced_by_its_encoding_and_its_products() {
        use tenta_serving::dflash::DFlashEncoding;
        let entry = |id| {
            tenta_serving::dflash::drafter_by_id(tenta_serving::dflash::CATALOGUE, id)
                .expect("a catalogued drafter")
        };
        let int4 = DFlashProducts::of(entry(tenta_serving::dflash::SERVING_MUSE_GLIMMER_DFLASH));
        let bf16 = DFlashProducts::of(entry(
            tenta_serving::dflash::SERVING_MUSE_GLIMMER_EXACT_DFLASH,
        ));
        assert_eq!(
            int4,
            DFlashProducts {
                projections: DFlashEncoding::Q4K,
                muse_glimmer: true,
            }
        );
        assert_eq!(
            bf16,
            DFlashProducts {
                projections: DFlashEncoding::Q8_0,
                muse_glimmer: true,
            }
        );
        assert_eq!(
            DFlashProducts::of(entry(tenta_serving::dflash::SERVING_GEMMA4_DFLASH)),
            DFlashProducts::Q8
        );
        let shape = muse_glimmer_drafter();
        let card = |projections| {
            tenta_serving::dflash::device_image_bytes(&shape, projections).expect("the card part")
        };
        assert!(card(DFlashEncoding::Q4K) < card(DFlashEncoding::Q8_0));
        let target = qwen38_27b();
        let at = DrafterTarget {
            window: 65_536,
            shape: &target,
            unified: false,
        };
        // AMD drafts either in Gemma 4's program, the `Q4_K` image the smaller
        let amd = |products| {
            drafter_device_bytes(
                Backend::Amd,
                &DrafterSizing::DFlash(&shape, products),
                8,
                at,
            )
            .expect("a drafter AMD runs")
            .expect("its price")
        };
        assert!(amd(int4) < amd(bf16), "{} {}", amd(int4), amd(bf16));
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        {
            let price = |products| {
                dflash_apple_device_bytes((&shape, products), 8, true, (false, true, 0))
                    .expect("a plan")
            };
            assert_eq!(
                price(bf16) - price(int4),
                apple_dspine::image_held_bytes(card(DFlashEncoding::Q8_0))
                    - apple_dspine::image_held_bytes(card(DFlashEncoding::Q4K))
            );
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        {
            let group = |products, ranks| {
                drafter_group_device_bytes(
                    Backend::Nvidia,
                    &DrafterSizing::DFlash(&shape, products),
                    39,
                    ranks,
                    at,
                )
            };
            let shares = group(int4, 2).expect("Muse TP2");
            assert!(shares[0] > shares[1]);
            for (rank, price) in shares.into_iter().enumerate() {
                assert_eq!(
                    price,
                    tenta_backend_nvidia::dense::drafter_device_bytes(
                        &shape,
                        tenta_backend_nvidia::dense::DrafterProducts::muse_glimmer(
                            int4.projections
                        ),
                        (39, nvidia_drafter_rows(at, 2), 65_536),
                        (rank, 2),
                        false,
                        false
                    )
                    .expect("rank price")
                );
            }
            assert!(group(bf16, 2).is_none());
            let grid = group(int4, 4).expect("Muse grid");
            assert!(grid[0] > grid[1] && grid[1] > grid[2]);
            assert_eq!(grid[2], grid[3]);
            assert!(group(int4, 3).is_none());
            let layered = |projections| {
                tenta_backend_nvidia::dense::drafter_device_bytes(
                    &shape,
                    tenta_backend_nvidia::dense::DrafterProducts::muse_glimmer(projections),
                    (8, 512, 65_536),
                    (0, 1),
                    false,
                    false,
                )
                .expect("the layered drafter's price")
            };
            assert_eq!(
                nvidia_dflash_device_bytes((&shape, int4), (8, 65_536), 512, true, false),
                layered(DFlashEncoding::Q4K)
            );
            assert_eq!(
                nvidia_dflash_device_bytes((&shape, bf16), (8, 65_536), 512, true, false),
                layered(DFlashEncoding::Q8_0)
            );
            assert_ne!(layered(DFlashEncoding::Q4K), layered(DFlashEncoding::Q8_0));
            assert_eq!(
                drafter_load_peak_bytes(Backend::Nvidia, &DrafterSizing::DFlash(&shape, int4)),
                if nvidia_unified() {
                    (
                        tenta_serving::dflash::image_bytes(&shape, DFlashEncoding::Q4K)
                            .expect("an image"),
                        0,
                    )
                } else {
                    (
                        0,
                        tenta_serving::dflash::image_bytes(&shape, DFlashEncoding::Q4K)
                            .expect("an image"),
                    )
                }
            );
            assert_eq!(
                drafter_mapped_host_bytes(
                    Backend::Nvidia,
                    &DrafterSizing::DFlash(&shape, int4),
                    65_536
                ),
                tenta_backend_nvidia::dense::drafter_table_bytes(&shape, 65_536)
            );
        }
    }

    /// **A Muse Glimmer drafting seat asks NVIDIA's dense engine's ring, not the hybrid ring** (the review of 4c2748e3a,
    /// its H4): Meta's drafter, cut as five non-causal sliding layers whose rings pack the arenas' 2 MiB extents, asks
    /// 62,914,560 bytes a seat under either image (the backend's own figure, one function both read), where the hybrid
    /// ring of its shape before the cut is 83,886,080 and still what a drafter of that shape for another target asks.
    ///
    /// **Mutation caught:** Muse's ask priced as the hybrid ring (20 MiB a seat over what the card lays, a fitting request
    /// refused), or another target's radius drafter priced as Muse's.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn a_muse_glimmer_seat_asks_the_dense_engines_ring() {
        use tenta_serving::dflash::DFlashEncoding;
        let shape = muse_glimmer_drafter();
        for projections in [DFlashEncoding::Q4K, DFlashEncoding::Q8_0] {
            let products = DFlashProducts {
                projections,
                muse_glimmer: true,
            };
            assert_eq!(
                drafter_seat_record_bytes(
                    Backend::Nvidia,
                    &DrafterSizing::DFlash(&shape, products),
                    None
                ),
                Some(vec![62_914_560]),
                "{projections:?}"
            );
        }
        assert_eq!(
            drafter_seat_record_bytes(
                Backend::Nvidia,
                &DrafterSizing::DFlash(&shape, DFlashProducts::Q8),
                None
            ),
            Some(vec![83_886_080])
        );
    }

    /// **AMD offers Qwen4 35B-A3B's DFlash 2 drafter where the mixed engine hosts it, and prices it as the engine
    /// holds it** (TF-P02-140): listed for a model hosted on one card or a tensor group (split by key heads over a pair) and for
    /// no span or member; a drafting seat asks
    /// its ring as the pool backs it (a piece of its own over ten slices of 136 blocks of 16 rows of 256 halves, 11,141,120
    /// bytes in six 2 MiB granules, 12,582,912: each ring has its own piece and a seat's record is what its ring holds
    /// backed), not the hybrid engine's ring; a snapshot page carries none of its context; and its fixed part is the
    /// backend's answer through the shared tables (`capability::dflash_drafter_one_budget_bytes`).
    ///
    /// **Mutation caught:** the drafter left out of AMD's list, listed for a span, or left out of a tensor group; a pair's
    /// rank priced as the whole drafter; the seat's record taken from the hybrid drafter's ring; a snapshot section
    /// planned for it.
    #[test]
    fn amd_offers_and_prices_the_qwen4_drafter() {
        let shape = qwen4_dflash2();
        assert!(
            serving_drafters(Backend::Amd, &[], DrafterPlace::OneCard)
                .contains(&tenta_serving::dflash::SERVING_QWEN4_DFLASH)
        );
        assert!(
            !serving_drafters(Backend::Amd, &[], DrafterPlace::Elsewhere)
                .contains(&tenta_serving::dflash::SERVING_QWEN4_DFLASH)
        );
        // and for an in-process tensor group, which splits it by key heads over a pair: each rank's share priced as the
        // rank shape's (its ring a seat on every rank, its fixed part a rank), the whole drafter's past its share the
        // drafter card's load-time peak, and a group past its two key heads leaves it out
        assert!(
            serving_drafters(Backend::Amd, &[], DrafterPlace::TensorGroup)
                .contains(&tenta_serving::dflash::SERVING_QWEN4_DFLASH)
        );
        assert!(drafter_splits_by_key_heads(Backend::Amd, &shape, 2));
        assert!(!drafter_splits_by_key_heads(Backend::Amd, &shape, 4));
        assert!(drafter_key_heads_short(Backend::Amd, &shape, 4));
        assert!(!drafter_key_heads_short(Backend::Amd, &shape, 2));
        let rank_records = drafter_seat_record_bytes(
            Backend::Amd,
            &DrafterSizing::DFlash(&shape, DFlashProducts::Q8),
            Some(2),
        )
        .expect("a rank's ring");
        assert_eq!(rank_records.len(), 2);
        assert!(
            rank_records[0] > 0 && rank_records[0] < 6 * (2 << 20),
            "{rank_records:?}"
        );
        let shares = tenta_backend_amd::plugin::capability::dflash_group_one_budget_bytes(
            &shape,
            tenta_serving::dflash::DFlashEncoding::Q8_0,
            32,
            2048,
            2,
            262_144,
        )
        .expect("the pair's shares");
        let (whole, _) = tenta_backend_amd::plugin::capability::dflash_drafter_one_budget_bytes(
            &shape,
            tenta_serving::dflash::DFlashEncoding::Q8_0,
            32,
            2048,
            262_144,
        )
        .expect("the whole drafter");
        assert_eq!(shares.len(), 2);
        assert_eq!(shares[0], shares[1]);
        assert!(shares[0] < whole, "{shares:?} {whole}");
        for hosted in [
            DrafterPlace::Elsewhere,
            DrafterPlace::TensorGroup,
            DrafterPlace::OneCard,
        ] {
            assert!(
                serving_drafters(Backend::Amd, &[], hosted)
                    .contains(&tenta_serving::dflash::SERVING_GEMMA4_DFLASH)
            );
        }
        let record = drafter_seat_record_bytes(
            Backend::Amd,
            &DrafterSizing::DFlash(&shape, DFlashProducts::Q8),
            None,
        );
        assert_eq!(record, Some(vec![6 * (2 << 20)]));
        assert_eq!(
            drafter_snapshot_section_bytes(
                Backend::Amd,
                &DrafterSizing::DFlash(&shape, DFlashProducts::Q8)
            ),
            0
        );
        let (fixed, ring) = tenta_backend_amd::plugin::capability::dflash_drafter_one_budget_bytes(
            &shape,
            tenta_serving::dflash::DFlashEncoding::Q8_0,
            32,
            2048,
            262_144,
        )
        .expect("priced");
        assert_eq!(ring, 0, "its rings are records of P, asked a seat");
        assert!(fixed > 0 && fixed < 1 << 30, "{fixed}");
    }

    /// **The Apple GPU offers Qwen4 35B-A3B's DFlash 2 drafter beside the Metal Stream program and prices its taps as
    /// the engine holds them** (TF-P02-140): listed with every other Apple drafter; a recurrent target's charge holds a
    /// second capture at the pass rows for a cut pass, a stream target's both captures at the wide word's rows
    /// (`apple_dspine::dflash_cut_capture_bytes`); its run feeds the drafter, a hybrid target's does not; and its
    /// verifies grow no partials at the window.
    ///
    /// **Mutation caught:** the drafter left out of the Apple list; either target's cut capture left out of its price,
    /// the wide word's priced for a hybrid target, or priced at the 2,048-row word where none is offered; the Apple arm of
    /// `chunk_run_feeds_drafter` dropped; a stream target's partials priced as a hybrid's at the window.
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn apple_offers_and_prices_the_qwen4_drafter() {
        let shape = qwen4_dflash2();
        assert!(
            serving_drafters(Backend::AppleGpu, &[], DrafterPlace::OneCard)
                .contains(&tenta_serving::dflash::SERVING_QWEN4_DFLASH)
        );
        let hybrid = qwen38_27b();
        let mut stream = hybrid;
        stream.stream.stream_present = 1;
        let word = Some(2_048);
        assert_eq!(apple_cut_capture_rows(&hybrid, word), 0);
        assert_eq!(apple_cut_capture_rows(&stream, word), 2_048);
        assert_eq!(apple_cut_capture_rows(&stream, None), 0);
        // Gemma 4's dense program cuts its prompt passes too (ABI 80): the cut capture at the pass rows
        let mut gemma4 = hybrid;
        gemma4.recurrence_present = 0;
        gemma4.kv_layout.layout_present = 1;
        assert_eq!(apple_cut_capture_rows(&gemma4, word), 0);
        let price = |target, offered| {
            dflash_apple_device_bytes(
                (&shape, DFlashProducts::Q8),
                8,
                false,
                (true, false, apple_cut_capture_rows(target, offered)),
            )
            .expect("a plan")
        };
        // two captures of five taps of 2,048 rows of 2,048 floats, less the prompt pass's one the fixed part holds
        let captures =
            apple_dspine::dflash_cut_capture_bytes(&shape, prefill_chunk_tokens(), 2_048);
        let tap = |rows: usize| (5 * rows * 2_048 * 4) as u64;
        assert_eq!(
            captures,
            2 * tap(2_048) - tap(prefill_chunk_tokens().max(128))
        );
        // no word offered: the capture at the pass rows the fixed part holds, and the cut capture as wide
        let pass = prefill_chunk_tokens().max(128);
        assert_eq!(
            apple_dspine::dflash_cut_capture_bytes(&shape, prefill_chunk_tokens(), 0),
            tap(pass)
        );
        assert_eq!(price(&stream, None), price(&hybrid, None));
        assert_eq!(
            price(&stream, word) + tap(pass),
            price(&hybrid, word) + captures
        );
        // Gemma 4's program: the production flags plan its stash, the second capture its follows behind the passes
        // hold (made at the attach at every seat count and under the one byte budget) and its cut capture
        let flags = |target| {
            (
                apple_drafter_stashes(target),
                apple_drafter_follows_behind(target),
                apple_cut_capture_rows(target, word),
            )
        };
        assert_eq!(flags(&gemma4), (true, true, 0));
        assert_eq!(flags(&hybrid), (true, false, 0));
        let spare = apple_dspine::dflash_behind_capture_bytes(&shape, prefill_chunk_tokens());
        assert_eq!(spare, tap(pass));
        for (seats, charged) in [(1, false), (8, false), (8, true), (128, false)] {
            let gemma = dflash_apple_device_bytes(
                (&shape, DFlashProducts::Q8),
                seats,
                charged,
                flags(&gemma4),
            )
            .expect("a plan");
            let hybrid_price = dflash_apple_device_bytes(
                (&shape, DFlashProducts::Q8),
                seats,
                charged,
                flags(&hybrid),
            )
            .expect("a plan");
            assert_eq!(
                gemma,
                hybrid_price + spare,
                "{seats} seats, rings {charged}"
            );
        }
        assert!(chunk_run_feeds_drafter(Backend::AppleGpu, &stream));
        assert!(!chunk_run_feeds_drafter(Backend::AppleGpu, &hybrid));
        // a Stream program's verify keeps no partials past the target's own, whatever the window (its attention's are
        // its runs' over the indexer's selection): 8.5 GB at Qwen4's 1,048,576 positions had been charged to the drafter
        assert_eq!(
            apple_dspine::verify_partials_growth_bytes(&stream, 1_048_576).expect("the growth"),
            0
        );
        assert!(
            apple_dspine::verify_partials_growth_bytes(&hybrid, 1_048_576).expect("the growth") > 0
        );
    }

    /// **Qwen4 35B-A3B's DFlash 2 drafter is priced as the stream program's child allocates it** (TF-P02-140): the shared
    /// drafter's allocations beside the program's head activations, not as the hybrid engine's drafter: on a GB10 (unified) beside 2,048-row passes over a 262,144-position window, its fixed
    /// part under the one byte budget, the arenas and the prompt slots past the first beside a pool of seats only, and a
    /// seat's record its row's reach.
    ///
    /// **Mutation caught:** the stream head's activations left out, the arenas or every prompt slot charged under the one
    /// byte budget, or a seat's record taken from the hybrid engine's ring.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn the_qwen4_drafter_is_priced_from_the_shared_tables() {
        let shape = tenta_serving::dflash::DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 2048,
            hidden_dim: 6144,
            block_size: 8,
            mask_token: 248_077,
            target_layers: vec![19, 23, 27, 31, 35],
            layers: 5,
            heads: 16,
            kv_heads: 2,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            vocabulary: 248_320,
            selector: Some(tenta_serving::dflash::DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
            windows: vec![Some(2047); 5],
        };
        let fixed = nvidia_dflash_device_bytes(
            (&shape, DFlashProducts::Q8),
            (32, 262_144),
            2048,
            false,
            true,
        );
        let pooled = nvidia_dflash_device_bytes(
            (&shape, DFlashProducts::Q8),
            (32, 262_144),
            2048,
            true,
            true,
        );
        eprintln!("qwen4 drafter: fixed {fixed} B, beside a pool of 32 seats {pooled} B");
        assert_eq!(
            Some(fixed),
            tenta_backend_nvidia::engine::shared_dflash_device_bytes(
                &shape,
                (32, 2048, 262_144),
                true,
                true
            )
        );
        // the arenas: ten of 32 rings (a seat's each, 136 blocks) at a 256-wide f16 key row; and the seven prompt slots past
        // the first (five taps of 2,048 rows in half, the positions, 256 KiB of items, a slot rounded to 2 MiB), records of
        // `P` under the one budget
        let slot = (5 * 2048 * 2048 * 2 + 2048 * 4 + (256 << 10) as u64).next_multiple_of(2 << 20);
        assert_eq!(
            pooled - fixed,
            10 * ((32 * 136) * 16 * 256 * 2_u64).div_ceil(64 << 10) * (64 << 10) + 7 * slot
        );
        assert!(fixed < 1_000_000_000, "{fixed}");
        // the shared drafter's own allocations (the dense program's child's) and the stream head's activations beside them
        assert!(
            fixed
                >= tenta_backend_nvidia::dense::drafter_device_bytes(
                    &shape,
                    tenta_backend_nvidia::dense::DrafterProducts::Q8,
                    (32, 2048, 262_144),
                    (0, 1),
                    true,
                    true
                )
                .unwrap_or(u64::MAX)
        );
        let record = drafter_seat_record_bytes(
            Backend::Nvidia,
            &DrafterSizing::DFlash(&shape, DFlashProducts::Q8),
            None,
        );
        assert_eq!(record, Some(vec![12 << 20]));
    }

    /// **The host charges the NVIDIA drafter exactly as the backend plans it** (TF-P02-104, 2026-11-02): the pinned
    /// DFlash 2 drafter's ring is 83,886,080 bytes, its fixed part (the plan at one ring, less the ring) 2,154,837,504
    /// on every card (the eight-ring plan 2,825,926,144 less eight rings; the sealed image is given back at the attach,
    /// so a unified card is charged no second copy of it), the pool never more than eight rings, and the host embedding
    /// of Qwen 3.8 27B 2,542,796,800 bytes. The host calls the backend's own sizing, so these pins fail if either side
    /// moves alone.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn the_nvidia_drafter_plan_is_the_backends_fixed_part_plus_its_pool_of_rings() {
        let nano = Some(tenta_serving::dflash::DrafterKind::Mtp);
        for seats in [1, 32, 128] {
            assert_eq!(
                super::attached_drafter_rings(super::Backend::Nvidia, nano, seats, false),
                0
            );
            assert_eq!(
                super::attached_drafter_rings(super::Backend::Nvidia, nano, seats, true),
                32
            );
        }
        let shape = pinned_27b_drafter();
        use tenta_backend_nvidia::engine::{
            dflash_device_bytes, dflash_pool_rings, dflash_ring_bytes,
        };
        let ring = dflash_ring_bytes(&shape);
        assert_eq!(ring, 83_886_080);
        // **the seat record the host asks for is that ring**: a shape that names no windows attends over its whole
        // context, so it is never priced as a shared drafter's one sliding ring a seat (an empty list's `all` is true)
        assert!(!shape.every_layer_slides());
        assert_eq!(
            super::drafter_seat_record_bytes(
                super::Backend::Nvidia,
                &DrafterSizing::DFlash(&shape, DFlashProducts::Q8),
                None
            ),
            Some(vec![
                tenta_backend_nvidia::engine::dflash_ring_record_bytes(
                    &shape,
                    super::NVIDIA_MAP_GRANULE_BYTES
                )
            ])
        );
        // no decode graph (TF-P02-104, 2026-11-16): on a card alone the drafter's pass records its widths at their
        // first use in the target's one graph set, which the target's working set prices; the 32 widths once recorded
        // at attach (32 x 12,030,233 bytes) are charged nowhere
        assert_eq!(tenta_backend_nvidia::engine::pass_graph_bytes(1), 0);
        // every buffer the attach allocates as the card holds it, over a 262,144-position window at 256 rows: the card
        // test's reading of the attached drafter on one 3090 (`plugin::memory_parts_tests`), to the byte, and since
        // 2026-12-19 the products' half rows beside it (4 MiB at the granule, `half_products`), and since 2026-12-25 the
        // capture's 128 rows past a cut prompt call (12 MiB at the granule)
        let fixed = dflash_device_bytes(&shape, 1, 256, 262_144, false) - ring;
        assert_eq!(fixed, 2_283_798_528);
        assert_eq!(
            dflash_device_bytes(&shape, dflash_pool_rings(92), 256, 262_144, false),
            fixed + dflash_pool_rings(92) as u64 * ring
        );
        assert_eq!(
            dflash_device_bytes(&shape, 8, 256, 262_144, false),
            fixed + 8 * ring
        );
        assert_eq!(248_320_u64 * 5120 * 2, 2_542_796_800);
        assert_eq!(
            super::drafter_rings(super::Backend::Nvidia, None, 92),
            dflash_pool_rings(92)
        );
        // **under the one byte budget the host charges the fixed part alone** (TF-P02-104, 2026-11-16): every ring is a
        // record of the card's `P` the engine maps while a seat holds it, 80 MiB in whole two-MiB granules, so the charge
        // is the plan less its pool of rings and the same at every seat count; beside a pool of seats it is the plan
        let pinned = nvidia_dflash_device_bytes(
            (&shape, DFlashProducts::Q8),
            (92, 262_144),
            256,
            false,
            false,
        );
        for seats in [1_usize, 8, 92, 1_024] {
            let charged = nvidia_dflash_device_bytes(
                (&shape, DFlashProducts::Q8),
                (seats, 262_144),
                256,
                true,
                false,
            );
            assert_eq!(
                charged,
                dflash_device_bytes(&shape, dflash_pool_rings(seats), 256, 262_144, false)
            );
            assert_eq!(
                nvidia_dflash_device_bytes(
                    (&shape, DFlashProducts::Q8),
                    (seats, 262_144),
                    256,
                    false,
                    false
                ),
                pinned
            );
            assert_eq!(charged - pinned, dflash_pool_rings(seats) as u64 * ring);
        }
        assert_eq!(pinned, fixed);
        // **the load's peak past the steady charge is the sealed image, the card's on a unified card and the host's on
        // a discrete one** (2026-11-16): held from the drafter's seal to its attach, then given back
        let (card_peak, host_peak) = super::drafter_load_peak_bytes(
            super::Backend::Nvidia,
            &DrafterSizing::DFlash(&shape, DFlashProducts::Q8),
        );
        assert_eq!(card_peak + host_peak, 2_220_364_800);
        assert_eq!(
            (card_peak, host_peak),
            if nvidia_unified() {
                (2_220_364_800, 0)
            } else {
                (0, 2_220_364_800)
            }
        );
        assert_eq!(
            super::drafter_load_peak_bytes(
                super::Backend::Amd,
                &DrafterSizing::DFlash(&shape, DFlashProducts::Q8)
            ),
            (0, 0)
        );
        assert_eq!(
            tenta_backend_nvidia::engine::dflash_ring_record_bytes(&shape, 2 << 20),
            ring
        );
    }

    /// **The host charges a tensor group's drafter by the backend's own per-rank sizing**: every rank its share of the
    /// drafter split over the group (its heads, its feed-forward steps, its rings of its key heads; its candidate logits
    /// cover its block of the head, not the vocabulary); a card alone, a drafter the group cannot cut and every other
    /// backend have no shares.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    /// **The served window moves the NVIDIA DFlash drafter's charge alone** (its rotary tables are cut for the window): AMD's
    /// and every other backend's drafter figures are the same at every window, byte for byte, and a backend that runs no
    /// such drafter answers none at any.
    ///
    /// **Mutation.** Read the window in AMD's sizing, or price NVIDIA's tables at a fixed length: this fails.
    #[test]
    fn the_window_moves_only_the_nvidia_drafters_charge() {
        let shape = tenta_serving::dflash::DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 5120,
            hidden_dim: 17408,
            block_size: 8,
            mask_token: 248_070,
            target_layers: vec![5, 19, 33, 47, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            windows: Vec::new(),
            vocabulary: 248_320,
            selector: Some(tenta_serving::dflash::DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
        };
        let sizing = DrafterSizing::DFlash(&shape, DFlashProducts::Q8);
        let target = qwen38_27b();
        let at = |backend, window| {
            drafter_device_bytes(
                backend,
                &sizing,
                92,
                DrafterTarget {
                    window,
                    shape: &target,
                    unified: false,
                },
            )
            .map(|bytes| bytes.expect("sized"))
        };
        assert_eq!(at(Backend::Amd, 4_096), at(Backend::Amd, 262_144));
        assert!(at(Backend::Amd, 4_096).is_some());
        assert_eq!(
            drafter_group_device_bytes(
                Backend::Amd,
                &sizing,
                92,
                4,
                DrafterTarget {
                    window: 4_096,
                    shape: &qwen38_27b(),
                    unified: false,
                }
            ),
            drafter_group_device_bytes(
                Backend::Amd,
                &sizing,
                92,
                4,
                DrafterTarget {
                    window: 262_144,
                    shape: &qwen38_27b(),
                    unified: false,
                }
            )
        );
        assert!(at(Backend::Cpu, 4_096).is_none() && at(Backend::Cpu, 262_144).is_none());
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        {
            let (short, long) = (
                at(Backend::Nvidia, 4_096).expect("NVIDIA's"),
                at(Backend::Nvidia, 262_144).expect("NVIDIA's"),
            );
            // two tables of 128-wide heads, a row of blocks one past the window: 64 positions' half-width floats a table
            assert!(long > short + 2 * (262_144 - 4_096) * 64 * 4 - (4 << 20));
        }
    }

    /// **An NVIDIA pair is charged each rank's share of Gemma 4 31B's drafter**: a drafter whose layers name windows is the
    /// dense engine's, split by the group's ranks (`tenta_backend_nvidia::dense::drafter_device_bytes` of each
    /// rank), the head's buffers on rank zero; a group the drafter does not divide is charged nothing (no plan).
    ///
    /// **Mutation caught:** the hybrid group's equal shares charged to Gemma 4's drafter, or a share of a group it does not
    /// divide answered.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn an_nvidia_pair_charges_every_rank_its_share_of_the_gemma4_drafter() {
        let shape = tenta_serving::dflash::DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 5376,
            hidden_dim: 10_752,
            block_size: 16,
            mask_token: 4,
            target_layers: vec![1, 12, 23, 35, 46, 57],
            layers: 5,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e6,
            epsilon: 1e-6,
            conv_group: 0,
            radius: 0,
            windows: vec![Some(2_047), Some(2_047), Some(2_047), Some(2_047), None],
            vocabulary: 262_144,
            selector: None,
        };
        let sizing = DrafterSizing::DFlash(&shape, DFlashProducts::Q8);
        let target = qwen38_27b();
        let at = DrafterTarget {
            window: 262_144,
            shape: &target,
            unified: false,
        };
        let shares =
            drafter_group_device_bytes(Backend::Nvidia, &sizing, 39, 2, at).expect("shares");
        let rank = |rank| {
            tenta_backend_nvidia::dense::drafter_device_bytes(
                &shape,
                tenta_backend_nvidia::dense::DrafterProducts::Q8,
                (39, nvidia_drafter_rows(at, 2), 262_144),
                (rank, 2),
                false,
                false,
            )
            .expect("a rank's share")
        };
        assert_eq!(shares, vec![rank(0), rank(1)]);
        assert!(shares[0] > shares[1], "the head's buffers on rank zero");
        assert!(drafter_group_device_bytes(Backend::Nvidia, &sizing, 39, 3, at).is_none());
    }

    /// **NVIDIA's routed stream group is planned no drafter, by the group's own words**: Qwen4-35B-A3B's shape answers
    /// the words the group's `attach_dflash` answers with, the 27B's none (its hybrid group attaches the drafter), and
    /// AMD answers none for either (its routed stream pair splits the drafter by key heads).
    /// **Mutation caught:** the gap answered for every shape, or for none.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn an_nvidia_stream_group_is_planned_no_drafter() {
        let gap = group_drafter_gap(Backend::Nvidia, &qwen4_35b_a3b()).expect("the group's words");
        assert_eq!(
            gap,
            "a drafter is not built for the Stream engine's tensor group"
        );
        assert!(group_drafter_gap(Backend::Nvidia, &qwen38_27b()).is_none());
        for shape in [qwen4_35b_a3b(), qwen38_27b()] {
            assert!(group_drafter_gap(Backend::Amd, &shape).is_none());
        }
    }

    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn the_nvidia_group_charges_every_rank_its_share_of_the_drafter() {
        let shape = tenta_serving::dflash::DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 5120,
            hidden_dim: 17408,
            block_size: 8,
            mask_token: 248_070,
            target_layers: vec![5, 19, 33, 47, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            windows: Vec::new(),
            vocabulary: 248_320,
            selector: Some(tenta_serving::dflash::DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
        };
        let sizing = DrafterSizing::DFlash(&shape, DFlashProducts::Q8);
        let shares = drafter_group_device_bytes(
            Backend::Nvidia,
            &sizing,
            92,
            4,
            DrafterTarget {
                window: 262_144,
                shape: &qwen38_27b(),
                unified: false,
            },
        )
        .expect("shares");
        let whole = drafter_device_bytes(
            Backend::Nvidia,
            &sizing,
            92,
            DrafterTarget {
                window: 262_144,
                shape: &qwen38_27b(),
                unified: false,
            },
        )
        .expect("a plan")
        .expect("sized");
        let graphs = |ranks| tenta_backend_nvidia::engine::pass_graph_bytes(ranks);
        // the 27B's shares are equal (8 query heads, 2 key heads, 17 feed-forward steps and 62,080 head rows a rank)
        assert!(shares.iter().all(|share| *share == shares[0]), "{shares:?}");
        assert!(shares[0] < whole, "a share is not the drafter");
        // at 256 pass rows and 8 rings: the share's attach buffers as a card holds them (its image of 650,040,320, the
        // context projection, the coefficient projections, the selector's projection and the vectors whole, its work,
        // capture, staging, half rows and rotary tables), rings 167,772,160, and the rank's own set of the drafter's pass's decode
        // graphs (its two widths, recorded at their first use)
        let at_256 =
            tenta_backend_nvidia::engine::dflash_group_device_bytes(&shape, 8, 256, 4, 262_144)
                .expect("shares at 256 rows");
        assert_eq!(at_256, vec![1_073_741_824 + graphs(4); 4]);
        // the host's shares follow the machine's pass rows (256 on a card of 64 GiB or less, 1,024 beside a larger memory)
        let rings = tenta_backend_nvidia::engine::dflash_pool_rings(92);
        let target = qwen38_27b();
        let at_target = DrafterTarget {
            window: 262_144,
            shape: &target,
            unified: false,
        };
        let at_machine = tenta_backend_nvidia::engine::dflash_group_device_bytes(
            &shape,
            rings,
            nvidia_drafter_rows(at_target, 4),
            4,
            262_144,
        )
        .expect("shares at the machine's rows");
        assert_eq!(shares, at_machine);
        let wide =
            tenta_backend_nvidia::engine::dflash_group_device_bytes(&shape, 8, 1024, 4, 262_144)
                .expect("shares at 1,024 rows");
        assert!(
            wide.iter().zip(&at_256).all(|(wide, narrow)| wide > narrow),
            "every rank grows with the pass: {wide:?} {at_256:?}"
        );
        assert!(
            drafter_group_device_bytes(
                Backend::Nvidia,
                &sizing,
                92,
                1,
                DrafterTarget {
                    window: 262_144,
                    shape: &qwen38_27b(),
                    unified: false,
                }
            )
            .is_none()
        );
        assert!(
            drafter_group_device_bytes(
                Backend::Amd,
                &sizing,
                92,
                1,
                DrafterTarget {
                    window: 262_144,
                    shape: &qwen38_27b(),
                    unified: false,
                }
            )
            .is_none()
        );
        // AMD: the drafter whole on the last card, its feed-forwards' halves (if it halves them) on rank 0
        let amd = drafter_group_device_bytes(
            Backend::Amd,
            &sizing,
            92,
            4,
            DrafterTarget {
                window: 262_144,
                shape: &qwen38_27b(),
                unified: false,
            },
        )
        .expect("AMD shares");
        assert_eq!(amd.len(), 4);
        assert_eq!(amd[1..3], [0, 0]);
        assert_eq!(
            amd[3],
            drafter_device_bytes(
                Backend::Amd,
                &sizing,
                92,
                DrafterTarget {
                    window: 262_144,
                    shape: &qwen38_27b(),
                    unified: false,
                }
            )
            .expect("AMD runs DFlash")
            .expect("sized")
        );
        assert!(
            drafter_group_device_bytes(
                Backend::Cpu,
                &sizing,
                92,
                4,
                DrafterTarget {
                    window: 262_144,
                    shape: &qwen38_27b(),
                    unified: false,
                }
            )
            .is_none()
        );
    }

    /// **The Apple drafter plan equals what the card holds** (measured with the placement ledger on
    /// the M5 Max, 2026-10-27, Qwen3.8 27B with the pinned DFlash 2 drafter): the loaded image
    /// 2,220,364,800 bytes, the card part inside it 1,966,085,120, the pool's rings (one a seat up to
    /// eight, no more past it) and the slide stage; the plan adds the stash and its passes' buffers at their widest.
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn the_apple_drafter_plan_counts_the_loaded_image_the_rings_and_the_stage() {
        let shape = tenta_serving::dflash::DFlashShape {
            model_dim: 5120,
            hidden_dim: 17408,
            block_size: 8,
            mask_token: 248_070,
            target_layers: vec![5, 19, 33, 47, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            windows: Vec::new(),
            never_proposed: Vec::new(),
            vocabulary: 248_320,
            selector: Some(tenta_serving::dflash::DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
        };
        const IMAGE: u64 = 2_220_364_800;
        const CARD_PART: u64 = 1_966_085_120;
        const STAGE: u64 = 2560 * 1024 * 2;
        const STASH: u64 = 5 * 256 * 5120 * 4;
        // the capture a prompt pass cut by its layers writes: the five taps of the 256-row pass
        const CAPTURE: u64 = 5 * 256 * 5120 * 4;
        let card = tenta_serving::dflash::device_image_bytes(
            &shape,
            tenta_serving::dflash::DFlashEncoding::Q8_0,
        )
        .expect("the card part");
        let tables = tenta_backend_amd::plugin::capability::dflash_drafter_host_bytes(&shape)
            .expect("the host tables");
        assert_eq!((card, card + tables), (CARD_PART, IMAGE));
        for seats in [1_u64, 3, 8, 24, 34, 128] {
            let ring = 5 * 2 * seats.min(8) * 4096 * 1024 * 2;
            // the card part's arena in whole pages (11,264 B past it), the selector's tables beside it
            let held = apple_dspine::image_held_bytes(CARD_PART)
                + (IMAGE - CARD_PART)
                + ring
                + STAGE
                + STASH
                + CAPTURE;
            // the passes' buffers at their widest (the backend's lists, held to the engine by its card tests), both sets
            // kept from pass to pass: the follow of a whole prompt pass with the rows it captured (58,343,424 B at this
            // test's 256-row pass) and the draft pass of the pool's rings (10,534,912 B at one ring, 83,410,944 B at
            // eight, the logits in three buffers, each with the never-proposed list's page), the capture less the target's placeholder page its scratch already holds; the 384 MiB allowance
            // they replaced was 402,653,184 B
            let working =
                apple_dspine::dflash_working_bytes(&shape, seats as usize, prefill_chunk_tokens());
            assert_eq!(
                working,
                match seats {
                    1 => 68_861_952,
                    3 => 89_686_016,
                    _ => 141_737_984,
                },
                "{seats} seats"
            );
            let plan = dflash_apple_device_bytes(
                (&shape, DFlashProducts::Q8),
                seats as usize,
                true,
                (true, false, 0),
            )
            .expect("a plan");
            assert_eq!(plan, held + working, "{seats} seats");
            // under the one byte budget the rings are records of `P`: the fixed part alone
            let fixed = dflash_apple_device_bytes(
                (&shape, DFlashProducts::Q8),
                seats as usize,
                false,
                (true, false, 0),
            )
            .expect("a plan");
            assert_eq!(fixed, held - ring + working, "{seats} seats");
            // a dense target plans no stash, and holds one capture more for the follow behind its pass
            let dense = dflash_apple_device_bytes(
                (&shape, DFlashProducts::Q8),
                seats as usize,
                false,
                (false, true, 0),
            )
            .expect("a plan");
            assert_eq!(dense, fixed - STASH + CAPTURE, "{seats} seats");
        }
    }

    /// **Every Apple GPU DSpine arm answers the Apple backend's own sizing** (TF-P02-104 Apple port slice A0): the
    /// device charge is `apple_dspine::dspine_device_bytes` (its pool of eight rings, so the
    /// charge at 8 and at 128 seats is one figure), the host tier is charged nothing (unified memory), the attach
    /// builds nothing on the card, the start line names the pool's rings and the verify widths are the flat table.
    /// **Mutation caught:** an arm falling to `_ => None` (`drafter=none reason=backend-runs-no-drafter`), a ring a
    /// seat, a host charge on top of the device one. A seat below eight takes one ring more and its share of the draft
    /// pass's buffers (`apple_dspine::dspine_working_bytes`).
    /// **The Apple GPU's DSpine ring a seat is a record the floor holds** (the Mac's 27B at --vram 12GiB, 2026-11-21: `P` held
    /// the seat's records and no ring, so every verify was refused): the 27B's drafter rings 251,658,240 B a seat, the figure
    /// the plan's smallest pool keeps beside the seat's records.
    ///
    /// **Mutation (by reading on Windows, run on the Mac).** Drop the row: `drafter_ring=0` and this fails.
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn the_apple_dspine_ring_is_a_seat_record() {
        let shape = tenta_serving::dspine::DSpineShape {
            model_dim: 5120,
            hidden_dim: 17_408,
            block_size: 16,
            mask_token: 248_070,
            target_layers: vec![1, 16, 31, 46, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            window: 8192,
            code: 1024,
            rank: 512,
            bridge_epsilon: 1e-6,
            top_k: 16,
            vocabulary: 248_320,
            mlp: tenta_serving::dspine::DSpineEncoding::Mxfp4,
        };
        assert_eq!(
            drafter_seat_record_bytes(Backend::AppleGpu, &DrafterSizing::DSpine(&shape), None),
            Some(vec![251_658_240])
        );
    }

    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn the_apple_dspine_arms_answer_the_apple_sizing() {
        let shape = tenta_serving::dspine::DSpineShape {
            model_dim: 5120,
            hidden_dim: 17_408,
            block_size: 16,
            mask_token: 248_070,
            target_layers: vec![1, 16, 31, 46, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            window: 8192,
            code: 1024,
            rank: 512,
            bridge_epsilon: 1e-6,
            top_k: 16,
            vocabulary: 248_320,
            mlp: tenta_serving::dspine::DSpineEncoding::Mxfp4,
        };
        let sizing = DrafterSizing::DSpine(&shape);
        let bytes = |seats: usize| {
            drafter_device_bytes(
                Backend::AppleGpu,
                &sizing,
                seats,
                DrafterTarget {
                    window: 262_144,
                    shape: &qwen38_27b(),
                    unified: false,
                },
            )
            .expect("an Apple DSpine charge")
            .expect("a plan")
        };
        // and the growth of the target's kept partials a verify keeps at the window (the coordinator's ruling of 2026-12-04)
        let growth =
            apple_dspine::verify_partials_growth_bytes(&qwen38_27b(), 262_144).expect("the growth");
        assert!(
            growth > 0,
            "a 27B's verify at 256K outgrows the 4 MiB kept without a drafter"
        );
        assert_eq!(
            bytes(8),
            apple_dspine::dspine_device_bytes(&shape, 8, prefill_chunk_tokens())
                .expect("the backend's")
                + growth
        );
        assert_eq!(bytes(8), bytes(128));
        // a seat below eight takes one ring more and that ring's share of the draft pass's buffers
        assert_eq!(
            bytes(8) - bytes(7),
            (240 << 20) + apple_dspine::dspine_working_bytes(&shape, 8, prefill_chunk_tokens())
                - apple_dspine::dspine_working_bytes(&shape, 7, prefill_chunk_tokens()),
            "one ring"
        );
        assert_eq!(
            drafter_host_bytes(Backend::AppleGpu, &sizing, 1)
                .expect("an answer")
                .expect("a figure"),
            0
        );
        assert_eq!(
            drafter_attach_bytes(Backend::AppleGpu, &sizing, (248_320, 5120, 1), true),
            0
        );
        let kind = Some(DrafterKind::DSpine);
        assert_eq!(drafter_rings(Backend::AppleGpu, kind, 128), 8);
        assert_eq!(drafter_rings(Backend::AppleGpu, kind, 3), 3);
        assert_eq!(
            drafter_rings(Backend::AppleGpu, Some(DrafterKind::DFlash), 128),
            128
        );
        assert_eq!(
            dspine_verify_rows(Backend::AppleGpu, 1),
            Some([12, 8, 8, 8, 8, 8, 8, 8])
        );
    }

    /// **The AMD drafter is charged its ring pool, not a ring a slot, and the 27B pair then derives the ceiling**
    /// (owner decision of 2026-11-07): the charge is the same beside 16 and beside 128 slots (it is the backend's own
    /// sizing, which the plugin allocates from), the start line names `min(slots, 16)` rings, and a pool that the
    /// measured 60-slot run left at 9,960 blocks (one ring a slot) holds 128 slots and at least the 12,928 blocks of a
    /// 204,800-token request when the rings are the pool's. The model is calibrated on that measured point
    /// (`evidence/TF-P02-104/amd-drafter-footprint-numbers-20261107.md`: 9,960 blocks at 60 slots, 266,276 B a block,
    /// about 24.1 blocks of other cost a slot) and prices the drafter by the real sizing. **Mutation caught:** a charge
    /// that follows the slots (the old 60 slots come back), a pool of more than 16 rings.
    #[test]
    fn amd_charges_the_ring_pool_and_the_27b_pair_derives_the_ceiling() {
        use tenta_serving::slots::{SlotStop, fit_slots};
        let shape = tenta_serving::dflash::DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 5120,
            hidden_dim: 17408,
            block_size: 8,
            mask_token: 248_070,
            target_layers: vec![5, 19, 33, 47, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            windows: Vec::new(),
            vocabulary: 248_320,
            selector: Some(tenta_serving::dflash::DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
        };
        let sizing = DrafterSizing::DFlash(&shape, DFlashProducts::Q8);
        let bytes = |slots: usize| {
            drafter_device_bytes(
                Backend::Amd,
                &sizing,
                slots,
                DrafterTarget {
                    window: 262_144,
                    shape: &qwen38_27b(),
                    unified: false,
                },
            )
            .expect("a plan")
            .expect("the AMD drafter plan")
        };
        assert_eq!(bytes(16), bytes(60));
        assert_eq!(bytes(60), bytes(128));
        assert_eq!(
            drafter_rings(Backend::Amd, Some(DrafterKind::DFlash), 128),
            16
        );
        assert_eq!(
            drafter_rings(Backend::Amd, Some(DrafterKind::DFlash), 60),
            16
        );
        assert_eq!(drafter_rings(Backend::Amd, None, 5), 5);
        assert_eq!(
            drafter_rings(Backend::Amd, Some(DrafterKind::DSpine), 60),
            8
        );
        const RING: u64 = 94_371_840;
        const BLOCK: u64 = 266_276;
        let other_a_slot = BLOCK * 241 / 10;
        // the pool in bytes a slot count leaves, calibrated on the measured one-ring-a-slot point
        let calibration = 9_960 * BLOCK + 60 * other_a_slot + bytes(60) + 44 * RING;
        let pool_at = |slots: usize, rings: u64| {
            let held = calibration.saturating_sub(slots as u64 * other_a_slot + bytes(slots))
                - rings * RING;
            held / BLOCK
        };
        let derive = |per_slot_rings: bool| {
            fit_slots(128, SlotStop::Ceiling, 161, 12_832, 1_024, |slots| {
                let extra = if per_slot_rings {
                    slots.saturating_sub(16) as u64
                } else {
                    0
                };
                Ok(Some(pool_at(slots, extra)))
            })
            .expect("a fit")
        };
        let per_slot = derive(true);
        assert_eq!((per_slot.slots, per_slot.pool_blocks), (60, 9_960));
        let pooled = derive(false);
        assert_eq!(pooled.slots, 128);
        assert!(pooled.pool_blocks >= 12_928, "{}", pooled.pool_blocks);
        assert!(pooled.pool_blocks > 23_000, "{}", pooled.pool_blocks);
    }

    /// **The AMD pair hands serving its own DSpine verify round cost, and the shared rule then picks the
    /// widths its sweep measured** (windows a49-avw and a49-avw3, owner decision of 2026-11-12,
    /// "adaptive"): the row is the backend's (the verify part of `pass_cost(2)`), one card states none; at the
    /// acceptance each sweep prompt showed (one client, its widest run's accepted over accepted plus
    /// verify rounds) the rule keeps the table's 16 rows at 2K, 8K and 32K (the sweep's fastest at 8K
    /// and 32K) and narrows at 64K and 128K to 11 and 9 rows (the sweep's fastest there was 8, the table's
    /// 16 the slowest but one); beside two to eight requests the table's 8 is the cap, which the sweep
    /// measured fastest at 2, 4 and 8 clients of 8K and 4 of 32K; the width never grows with the context.
    #[test]
    fn the_amd_pair_prices_dspine_verify_and_the_rule_picks_its_sweeps_widths() {
        use tenta_serving::execute::adaptive_verify_rows;
        let verify_of = |backend, ranks| pass_cost(backend, ranks, None).and_then(|row| row.verify);
        let cost = verify_of(Backend::Amd, 2).expect("the pair's row");
        assert_eq!(
            Some(cost),
            tenta_backend_amd::kernels::dspine::pass_cost(2).and_then(|row| row.verify)
        );
        assert!(verify_of(Backend::Amd, 1).is_none());
        assert!(verify_of(Backend::Cpu, 1).is_none());
        let table = dspine_verify_rows(Backend::Amd, 2).expect("the pair's table");
        // (acceptance, position, width): 2K, 8K, 32K, 64K, 128K at one client
        for (acceptance, position, rows) in [
            (0.808, 2_176, 16),
            (0.835, 8_320, 16),
            (0.800, 32_896, 16),
            (0.722, 65_664, 11),
            (0.722, 131_200, 9),
        ] {
            assert_eq!(
                adaptive_verify_rows(table[0], acceptance, position, cost),
                rows,
                "{position}"
            );
        }
        // two to eight requests: the table's 8 at every measured cell
        for (acceptance, position) in [
            (0.807, 9_000),
            (0.768, 9_000),
            (0.734, 33_800),
            (0.778, 9_000),
        ] {
            assert_eq!(
                adaptive_verify_rows(table[7], acceptance, position, cost),
                8
            );
        }
        // a request whose drafts are mostly rejected narrows, never under two rows
        assert_eq!(adaptive_verify_rows(table[0], 0.5, 131_072, cost), 5);
        assert_eq!(adaptive_verify_rows(table[0], 0.0, 0, cost), 2);
        let mut previous = usize::MAX;
        for position in [0_u64, 8_192, 32_768, 65_536, 131_072, 262_144] {
            let rows = adaptive_verify_rows(table[0], 0.75, position, cost);
            assert!(rows <= previous, "{position}: {rows} after {previous}");
            previous = rows;
        }
    }

    #[test]
    fn nano_mixer_pricing_charges_the_shared_image_and_a_bounded_ring() {
        let sizing = DrafterSizing::NanoMixer { affine: false };
        let shape = tenta_serving::plugin::ModelShapeRepr::nemochonk_nano();
        let target = DrafterTarget {
            window: 32_768,
            shape: &shape,
            unified: true,
        };
        assert!(
            drafter_device_bytes(Backend::Amd, &sizing, 1, target)
                .unwrap()
                .is_err()
        );
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        {
            use super::{NANO_MIXER_FIXED_BYTES, NANO_MIXER_SEAT_BYTES};
            let apple = Backend::AppleGpu;
            let peak = 1_119_685_744_u64.next_multiple_of(16_384)
                + (1_119_676_928_u64 + 40).next_multiple_of(16_384);
            assert_eq!(drafter_upload_bytes(apple, &sizing), peak);
            assert_eq!(drafter_load_peak_bytes(apple, &sizing), (0, 0));
            assert_eq!(drafter_host_bytes(apple, &sizing, 8).unwrap().unwrap(), 0);
            let head = DrafterSizing::NanoMtp {
                embedded: true,
                image_bytes: 0,
                window: target.window,
                head: None,
            };
            let verification = super::drafter_seat_record_bytes(apple, &head, None).unwrap();
            let [verification] = verification.as_slice() else {
                panic!("an embedded head uses one verification record");
            };
            let record = *verification + (5_u64 * 2053 * 2 * 256 * 4).next_multiple_of(16_384);
            assert_eq!(record, NANO_MIXER_SEAT_BYTES);
            assert_eq!(
                super::drafter_seat_record_bytes(apple, &sizing, None),
                Some(vec![record])
            );
            let device = |seats| {
                drafter_device_bytes(apple, &sizing, seats, target)
                    .unwrap()
                    .unwrap()
            };
            assert_eq!(device(0), NANO_MIXER_FIXED_BYTES);
            let affine = DrafterSizing::NanoMixer { affine: true };
            let saved = (1_119_676_928_u64 + 40).next_multiple_of(16_384)
                - (534_669_824_u64 + 40).next_multiple_of(16_384);
            assert_eq!(drafter_upload_bytes(apple, &affine), peak - saved);
            assert_eq!(
                drafter_device_bytes(apple, &affine, 8, target)
                    .unwrap()
                    .unwrap(),
                device(8) - saved
            );
            assert_eq!(
                super::drafter_seat_record_bytes(apple, &affine, None),
                Some(vec![record])
            );
            assert_eq!(
                device(8),
                device(0)
                    + if crate::precision::names_pool_accounting() {
                        0
                    } else {
                        8 * record
                    }
            );
            let floor = |n| super::pool_a_drafter_drafts_in(apple, &sizing, n).unwrap();
            assert!(floor(1) > record);
            assert!(floor(32_768) > floor(1));
        }
    }

    /// **NemoChonk Nano's head is its image and one sparse layer's cache a seat**, whichever backend holds it, and
    /// until a backend's engine runs it nothing is planned for a Nano file: every GPU backend's does. NVIDIA's holds the rings
    /// of every seat at once, so no seat of it has a record. AMD's cuts a ring a seat of its own beside it, whatever the
    /// window, and readouts in host memory.
    #[test]
    fn a_nano_head_is_its_image_and_a_seats_positions_and_every_gpu_drafts_with_it() {
        use tenta_serving::ResidentProfileKind as Kind;
        use tenta_serving::dflash::DrafterKind;
        const IMAGE: u64 = 1_800_001_536;
        assert_eq!(nano_mtp_device_bytes(IMAGE, 32_768, 0), IMAGE);
        assert_eq!(
            nano_mtp_device_bytes(IMAGE, 32_768, 8),
            IMAGE + 8 * 32_768 * 1_152
        );
        assert_eq!(nano_mtp_device_bytes(IMAGE, u64::MAX, 2), u64::MAX);
        let sizing = DrafterSizing::NanoMtp {
            embedded: false,
            image_bytes: IMAGE,
            window: 32_768,
            head: None,
        };
        let shape = qwen38_27b();
        let target = DrafterTarget {
            window: 32_768,
            shape: &shape,
            unified: false,
        };
        let amd = |seats| {
            let card = drafter_device_bytes(Backend::Amd, &sizing, seats, target);
            let host = drafter_host_bytes(Backend::Amd, &sizing, seats);
            [card, host].map(|bytes| bytes.expect("a head").expect("bytes"))
        };
        let [few, many] = [amd(8), amd(40)];
        let embedded = DrafterSizing::NanoMtp {
            embedded: true,
            image_bytes: 1_872_623_616,
            window: 32_768,
            head: None,
        };
        assert!(
            drafter_device_bytes(Backend::Amd, &embedded, 8, target)
                .unwrap()
                .is_err()
        );
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        {
            let device = |shape| {
                drafter_device_bytes(Backend::AppleGpu, shape, 0, target)
                    .unwrap()
                    .unwrap()
            };
            assert_eq!(device(&sizing), IMAGE + NANO_HEAD_BESIDE_BYTES);
            let arena = nano_embedded_head_arena_bytes;
            assert_eq!(arena(16_384), 32_768);
            assert_eq!(arena(16_384 - 256), 16_384);
            assert_eq!(arena(u64::MAX), u64::MAX);
            assert_eq!(
                device(&embedded),
                1_872_625_664 + NANO_EMBEDDED_HEAD_BESIDE_BYTES
            );
            assert_eq!(
                drafter_load_peak_bytes(Backend::AppleGpu, &embedded),
                (0, 0)
            );
            assert_eq!(
                drafter_upload_bytes(Backend::AppleGpu, &embedded),
                1_872_625_664 + 1_872_623_616,
            );
            assert_eq!(drafter_upload_bytes(Backend::AppleGpu, &sizing), 0);
            assert_eq!(drafter_load_peak_bytes(Backend::AppleGpu, &sizing), (0, 0));
        }
        // A copy of three quarters of the first card's half of the output matrix, not of the whole half.
        assert!(few[0] > IMAGE + 400_000_000 && few[0] < IMAGE + 500_000_000);
        assert!(many[0] - few[0] < 32 * 4 * 1024 * 1024, "{few:?} {many:?}");
        assert!(few[1] > 0 && many[1] - few[1] < 32 * 4 * 1024 * 1024);
        assert!(drafter_host_bytes(Backend::Cpu, &sizing, 8).is_none());
        // A pair keeps the head beside MXFP4, whose pool is over 750 MB a card, and not where it leaves 271 MB.
        let pool = |backend, positions| {
            pool_a_drafter_drafts_in(backend, &sizing, positions).expect("bytes")
        };
        let lone = pool(Backend::Amd, 33_024);
        assert!((400_000_000..550_000_000).contains(&lone), "{lone}");
        assert!(pool(Backend::Amd, 1) < lone && pool(Backend::Amd, 1) > 270_722_662);
        assert_eq!(pool(Backend::Cpu, 33_024), 0);
        // a state, seventeen extents of nine blocks and the room of a verify's rows
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        {
            let lone = pool(Backend::AppleGpu, 33_024);
            assert!((236_000_000..246_000_000).contains(&lone), "{lone}");
        }
        for backend in [
            Backend::Amd,
            Backend::Cpu,
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            Backend::AppleGpu,
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            Backend::Nvidia,
        ] {
            assert_eq!(
                drafts_for_target(backend, DrafterKind::Mtp, Kind::NemoChonkNano),
                backend != Backend::Cpu
            );
            let record = drafter_seat_record_bytes(backend, &sizing, None);
            assert_eq!(record.is_some(), backend.is_apple_gpu(), "{record:?}");
            assert_eq!(
                drafts_for_target(backend, DrafterKind::Mtp, Kind::Qwen35Hybrid),
                backend.is_apple_gpu()
            );
        }
    }

    /// AMD's rows are unchanged for DFlash and absent for a MTP head.
    #[test]
    fn amd_sizes_no_mtp_head_and_the_cpu_sizes_nothing() {
        let plan = tenta_serving::mtp::planned(&super::release_classes::stock_target())
            .expect("the stock plan");
        let sizing = DrafterSizing::Mtp {
            shape: &plan.shape,
            image_bytes: plan.image_bytes,
            window: 4096,
        };
        assert!(
            drafter_device_bytes(
                Backend::Amd,
                &sizing,
                1,
                DrafterTarget {
                    window: 262_144,
                    shape: &qwen38_27b(),
                    unified: false,
                }
            )
            .is_none()
        );
        assert!(drafter_host_bytes(Backend::Amd, &sizing, 1).is_none());
        assert!(
            drafter_device_bytes(
                Backend::Cpu,
                &sizing,
                1,
                DrafterTarget {
                    window: 262_144,
                    shape: &qwen38_27b(),
                    unified: false,
                }
            )
            .is_none()
        );
        assert!(drafter_host_bytes(Backend::Cpu, &sizing, 1).is_none());
        assert_eq!(MTP_HOST_BYTES, 0);
    }
}

/// What a `--model` is to detection: the kinds that decide a backend without a card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DetectedModel {
    /// An `.onnx` model, a tensor graph or a Piper voice: it goes to the card where the machine
    /// has one and to the CPU where it has none. Every GPU backend declares every operator the CPU
    /// runs (`tenta_ir::onnx_registry::ONNX_GPU_REALIZATIONS`), in `f32`: a graph that keeps a
    /// value of another type (an integer port, integer arithmetic the compile did not fold) is
    /// refused by name at its load on a card, and is the CPU's under a written `--backend cpu`.
    Onnx,
    /// Anything else: a GPU backend, or the operator's `--backend cpu`.
    Other,
}

/// What detection reads about this build and machine, as data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DetectionFacts {
    /// Every `--model` is an `.onnx` model, a tensor graph or a voice: a line the CPU serves where
    /// no card is found.
    pub all_graphs_or_voices: bool,
    /// Built with `apple-gpu` for macOS aarch64.
    pub apple_gpu_build: bool,
    /// Built with the `amd` feature for Linux.
    pub amd_build: bool,
    /// The machine's KFD topology lists an RDNA4 card. A KFD node alone is not one: an integrated
    /// AMD GPU or a card of another generation has it too.
    pub rdna4_card_present: bool,
    /// Built with the `nvidia` feature for Linux or Windows.
    pub nvidia_build: bool,
    /// The NVIDIA driver loads and lists a card. Asked only where no earlier backend was found (the
    /// driver's library is loaded to ask).
    pub nvidia_card_present: bool,
}

impl DetectionFacts {
    /// This build and machine, with the cheap host probes.
    pub(crate) fn of_this_host(models: &[DetectedModel]) -> Self {
        let all_graphs_or_voices = models.iter().all(|model| *model != DetectedModel::Other);
        // The parser tests write command lines for the card this binary was written for; their
        // outcome must not depend on the machine running them. Detection itself is tested as data.
        #[cfg(test)]
        return Self {
            all_graphs_or_voices,
            apple_gpu_build: false,
            amd_build: true,
            rdna4_card_present: true,
            nvidia_build: false,
            nvidia_card_present: false,
        };
        #[cfg(not(test))]
        {
            let apple_gpu_build = cfg!(all(
                feature = "apple-gpu",
                target_os = "macos",
                target_arch = "aarch64"
            ));
            // The `amd` feature is on by default everywhere but the backend only exists on Linux.
            let amd_build = cfg!(all(feature = "amd", target_os = "linux"));
            let rdna4_card_present = amd_build && rdna4_card_present();
            let nvidia_build = cfg!(all(
                feature = "nvidia",
                any(target_os = "linux", target_os = "windows")
            ));
            let found_earlier = apple_gpu_build || rdna4_card_present;
            Self {
                all_graphs_or_voices,
                apple_gpu_build,
                amd_build,
                rdna4_card_present,
                nvidia_build,
                nvidia_card_present: nvidia_build && !found_earlier && nvidia_card_present(),
            }
        }
    }
}

/// **The backend word a command line without `--backend` gets**: `apple-gpu` on an Apple build,
/// else `amd` on an AMD build of a machine with an RDNA4 card, else `nvidia` on an NVIDIA build of
/// a machine whose driver lists a card, else `cpu` for a line of tensor graphs and voices (each
/// runs on the card where there is one, and on the CPU where there is none), else a refusal naming
/// what this build and machine offer. Never a backend that cannot run the models.
pub(crate) fn detect(facts: DetectionFacts) -> Result<&'static str, String> {
    if facts.apple_gpu_build {
        return Ok("apple-gpu");
    }
    if facts.amd_build && facts.rdna4_card_present {
        return Ok("amd");
    }
    if facts.nvidia_build && facts.nvidia_card_present {
        return Ok("nvidia");
    }
    if facts.all_graphs_or_voices {
        return Ok("cpu");
    }
    let built = |built: bool| if built { "yes" } else { "no" };
    Err(format!(
        "no GPU backend available: this build has apple-gpu={} amd={}{} nvidia={}{}; pass \
         --backend cpu to run on the CPU",
        built(facts.apple_gpu_build),
        built(facts.amd_build),
        if facts.amd_build && !facts.rdna4_card_present {
            " (this machine has no RDNA4 card)"
        } else {
            ""
        },
        built(facts.nvidia_build),
        if facts.nvidia_build && !facts.nvidia_card_present {
            " (the NVIDIA driver lists no card)"
        } else {
            ""
        },
    ))
}

/// **The bytes `backend` would keep in host memory if asked** (the host embedding of a hybrid NVIDIA model on a discrete
/// card; zero for every other backend, a dense shape, a unified-memory machine). Under one byte budget a model whose
/// backend offers it keeps its embedding there by default on every road, whatever its drafter (`server_seats`, the
/// one-shot roads).
pub(crate) fn host_resident_offer(
    backend: Backend,
    shape: &tenta_serving::plugin::ModelShapeRepr,
) -> u64 {
    #[cfg(not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))))]
    let _ = shape;
    match backend {
        Backend::Amd | Backend::Cpu => 0,
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => 0,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia if nvidia_unified() => 0,
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => tenta_backend_nvidia::engine::host_embedding_offer(
            shape.vocabulary,
            shape.hidden,
            shape.recurrence_present == 1,
        ),
    }
}

/// **Asks `backend` to keep what [`host_resident_offer`] names in host memory (or stops asking)**; the placement
/// reports read after it and the loads that follow carry the request.
pub(crate) fn request_host_resident(backend: Backend, keep: bool) {
    match backend {
        Backend::Amd | Backend::Cpu => {}
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        Backend::AppleGpu => {}
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        Backend::Nvidia => tenta_backend_nvidia::engine::keep_host_embedding_for_drafter(keep),
    }
    #[cfg(not(all(feature = "nvidia", any(target_os = "linux", target_os = "windows"))))]
    let _ = keep;
}

#[cfg(test)]
mod detection_tests {
    use super::{DetectionFacts, detect};

    const NONE: DetectionFacts = DetectionFacts {
        all_graphs_or_voices: false,
        apple_gpu_build: false,
        amd_build: false,
        rdna4_card_present: false,
        nvidia_build: false,
        nvidia_card_present: false,
    };

    #[test]
    fn detection_table() {
        // a line of tensor graphs takes the card as any other line does, in the same order
        let onnx = DetectionFacts {
            all_graphs_or_voices: true,
            apple_gpu_build: true,
            amd_build: true,
            rdna4_card_present: true,
            nvidia_build: true,
            nvidia_card_present: true,
        };
        assert_eq!(detect(onnx), Ok("apple-gpu"));
        let apple = DetectionFacts {
            apple_gpu_build: true,
            amd_build: true,
            rdna4_card_present: true,
            ..NONE
        };
        assert_eq!(detect(apple), Ok("apple-gpu"));
        let amd = DetectionFacts {
            amd_build: true,
            rdna4_card_present: true,
            ..NONE
        };
        assert_eq!(detect(amd), Ok("amd"));
        // an AMD build beside an NVIDIA card (the release's Linux binary on an NVIDIA machine, also
        // one whose processor has an AMD GPU): the card the machine has is the backend
        let nvidia = DetectionFacts {
            amd_build: true,
            nvidia_build: true,
            nvidia_card_present: true,
            ..NONE
        };
        assert_eq!(detect(nvidia), Ok("nvidia"));
        let both = DetectionFacts {
            rdna4_card_present: true,
            ..nvidia
        };
        assert_eq!(detect(both), Ok("amd"));
        let no_driver = DetectionFacts {
            nvidia_build: true,
            ..NONE
        };
        let refused = detect(no_driver).expect_err("an NVIDIA build with no card");
        assert!(
            refused.contains("nvidia=yes (the NVIDIA driver lists no card)"),
            "{refused}"
        );
        let no_node = DetectionFacts {
            amd_build: true,
            ..NONE
        };
        let refused = detect(no_node).expect_err("an AMD build with no RDNA4 card");
        assert!(
            refused.contains("amd=yes (this machine has no RDNA4 card)"),
            "{refused}"
        );
        let bare = detect(NONE).expect_err("nothing offered");
        assert_eq!(
            bare,
            "no GPU backend available: this build has apple-gpu=no amd=no nvidia=no; pass \
             --backend cpu to run on the CPU"
        );
        let node_without_build = DetectionFacts {
            rdna4_card_present: true,
            ..NONE
        };
        assert!(detect(node_without_build).is_err());
    }

    /// **A voice and a tensor graph run on the card where the machine has one, and on the CPU
    /// where it has none.** (A graph was the CPU's whatever the machine had: a detector answered
    /// three to twenty times slower beside an idle card.)
    #[test]
    fn a_voice_and_a_graph_take_the_card_and_the_cpu_only_without_one() {
        use super::DetectedModel::{Onnx, Other};
        let facts = |models: &[super::DetectedModel]| {
            let of_models = DetectionFacts::of_this_host(models);
            DetectionFacts {
                all_graphs_or_voices: of_models.all_graphs_or_voices,
                ..NONE
            }
        };
        let with_nvidia = |facts: DetectionFacts| DetectionFacts {
            nvidia_build: true,
            nvidia_card_present: true,
            ..facts
        };
        let with_amd = |facts: DetectionFacts| DetectionFacts {
            amd_build: true,
            rdna4_card_present: true,
            ..facts
        };
        let apple = |facts: DetectionFacts| DetectionFacts {
            apple_gpu_build: true,
            ..facts
        };
        assert_eq!(detect(with_nvidia(facts(&[Onnx]))), Ok("nvidia"));
        assert_eq!(detect(with_amd(facts(&[Onnx, Onnx]))), Ok("amd"));
        assert_eq!(detect(apple(facts(&[Onnx]))), Ok("apple-gpu"));
        // no card: built for both, neither finds one
        let no_card = |facts: DetectionFacts| DetectionFacts {
            amd_build: true,
            nvidia_build: true,
            ..facts
        };
        assert_eq!(detect(no_card(facts(&[Onnx]))), Ok("cpu"));
        assert_eq!(detect(no_card(facts(&[Onnx, Onnx]))), Ok("cpu"));
        assert!(detect(no_card(facts(&[Onnx, Other]))).is_err());
        assert!(detect(no_card(facts(&[Other]))).is_err());
        // beside a model of another kind the line is the card's as well
        assert_eq!(detect(with_nvidia(facts(&[Onnx, Other]))), Ok("nvidia"));
    }

    /// A pass equal to the chunk (the 4090's 256 and 256) cannot hold a chunk beside decode rows
    /// and the start-up line says off; 512 over 256 is on. Fails if the rule is dropped.
    #[test]
    fn a_pass_under_the_chunk_plus_riders_turns_mixed_rounds_off() {
        let line = super::pass_under_chunk(256, 256).expect("256 over 256 never fits a rider");
        assert!(line.starts_with("mixed_rounds=off reason="), "{line}");
        assert!(super::pass_under_chunk(287, 256).is_some());
        assert!(super::pass_under_chunk(288, 256).is_none());
        assert!(super::pass_under_chunk(512, 256).is_none());
    }
}

#[cfg(test)]
mod reference_padding_cap_tests {
    use super::{Backend, reference_padding_cap};
    use tenta_serving::slots::{REFERENCE_CHUNK, reference_blocks};

    /// **Only the AMD pair counts the whole padding; the CPU (and the Apple GPU and NVIDIA wherever
    /// they are built) derive exactly as before**, on the representative inputs of each: the CPU's
    /// 16,384 window with its 256 chunk, the AMD pair's 2,048 chunk at positions 2,048 and 8,192.
    #[test]
    fn only_the_amd_pair_counts_the_whole_padding() {
        assert_eq!(reference_padding_cap(Backend::Amd), usize::MAX);
        assert_eq!(reference_padding_cap(Backend::Cpu), REFERENCE_CHUNK);
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        assert_eq!(reference_padding_cap(Backend::AppleGpu), REFERENCE_CHUNK);
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        assert_eq!(reference_padding_cap(Backend::Nvidia), REFERENCE_CHUNK);
        let reference = |backend, window, chunk| {
            reference_blocks(
                window,
                256,
                chunk,
                chunk,
                16,
                reference_padding_cap(backend),
            )
        };
        // AMD: 161 blocks at 8,192 positions, the 128-block window at 2,048 (was 49)
        assert_eq!(reference(Backend::Amd, 8_192, 2_048), 161);
        assert_eq!(reference(Backend::Amd, 2_048, 2_048), 128);
        // CPU: the 256 chunk and padding, 16,384 positions: 769 positions, 49 blocks, as before
        assert_eq!(reference(Backend::Cpu, 16_384, 256), 49);
        // a wide pass on a backend that keeps the cap is still sized by its grid
        assert_eq!(reference(Backend::Cpu, 8_192, 2_048), 49);
    }
}

#[cfg(test)]
mod pass_rules_tests {
    use super::drafter_sizing_tests::{qwen4_35b_a3b, qwen38_27b};
    use super::*;
    use tenta_serving::concurrent::BackendRules;

    /// **NemoChonk Nano has a shorter gap on AMD and the Apple GPU. Other shapes keep the backend's gap.**
    ///
    /// **Mutation.** Drop the shape from the filter: every AMD model stops its prompts after 90 ms.
    #[test]
    fn nano_has_a_shorter_gap_where_a_row_says_so() {
        let other = qwen38_27b();
        let nano = tenta_serving::plugin::ModelShapeRepr {
            gdp: [1; 4],
            ..other
        };
        let short = std::time::Duration::from_millis(90);
        assert_eq!(served_gap(Backend::Amd, &nano), Some(short));
        assert_eq!(served_gap(Backend::Cpu, &nano), decode_gap(Backend::Cpu));
        assert_eq!(served_gap(Backend::Amd, &other), decode_gap(Backend::Amd));
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        {
            let gap = |shape| served_gap(Backend::AppleGpu, shape);
            assert_eq!(gap(&nano), Some(std::time::Duration::from_millis(222)));
            assert_eq!(gap(&other), Some(std::time::Duration::from_millis(250)));
        }
    }

    /// **Nano's three rows of the shared driver's rounds stand only where they were measured** (TF-P02-142): the first texts lead
    /// on two R9700s, late rounds keep their price on the RTX 3090s, and drafts end at the gap on two R9700s and, up to eight
    /// requests, on one GB10. No other model has one.
    ///
    /// **Mutation caught.** A row read without the shape's own words, the cards or the compute capability.
    #[test]
    fn nanos_rounds_have_rows_where_they_were_measured() {
        let mut nano = qwen38_27b();
        nano.gdp = [1; 4];
        let other = qwen38_27b();
        let cases = [
            (&nano, Backend::Amd, 2, None, (true, false, usize::MAX)),
            (&nano, Backend::Amd, 1, None, (false, false, 0)),
            (&nano, Backend::Cpu, 1, None, (false, false, 0)),
            (&other, Backend::Amd, 2, None, (false, false, 0)),
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            (&nano, Backend::Nvidia, 4, Some((8, 6)), (false, true, 0)),
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            (&nano, Backend::Nvidia, 1, Some((12, 1)), (false, false, 8)),
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            (&nano, Backend::Nvidia, 2, Some((12, 1)), (false, false, 0)),
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            (&other, Backend::Nvidia, 4, Some((8, 6)), (false, false, 0)),
        ];
        for (shape, backend, cards, capability, rows) in cases {
            let facts = PassFacts {
                cards,
                ..hybrid(shape, DrafterTable::PassAToken)
            };
            let own = (
                first_texts_lead(backend, &facts),
                late_rounds_keep_price(backend, &facts, capability),
                drafts_end_at_gap(backend, &facts, capability),
            );
            assert_eq!(own, rows, "{} on {cards} cards", backend.as_str());
            assert_eq!(drafts_give_room(backend), backend.as_str() == "nvidia");
        }
    }

    /// **Every backend's rules carry its row of the decode gap table, a gap shorter than a slice's hold** (ADR-0062
    /// amendment of 2026-12-05): a gap at or past the hold would never pause a slice.
    ///
    /// **Mutation caught.** Composing the rules with no gap (`decode_gap: None`), or a row at the hold, fails here.
    #[test]
    fn the_rules_carry_the_backends_decode_gap_shorter_than_the_hold() {
        let shape = qwen38_27b();
        let facts = PassFacts {
            seats_rewind: true,
            shape: &shape,
            cards: 1,
            stages: 1,
            plan: EXACT,
            drafter_attached: false,
            drafter_table: DrafterTable::None,
            tower: false,
            chunk_run: false,
        };
        let figures = DeviceFigures {
            pass_rows: 256,
            prefill_call_rows: 0,
            pass_rule: String::new(),
            compute_capability: None,
        };
        for backend in [Backend::Amd, Backend::Cpu] {
            let (rules, _) = compose_pass_rules(backend, facts, figures.clone());
            let gap = rules.decode_gap.expect("a row");
            assert_eq!(Some(gap), decode_gap(backend));
            assert!(
                !gap.is_zero() && gap < tenta_serving::HOLD,
                "{backend:?}: {gap:?}"
            );
        }
    }

    /// **The Apple GPU's row is the owner's 250 ms of 2026-12-06** (`evidence/TF-P02-104/apple-decode-gap-20261206.md`),
    /// shorter than a slice's hold.
    ///
    /// **Mutation caught.** The row left at 125 ms, or put at the hold, fails here.
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn the_apple_gpus_decode_gap_is_the_owners_250_ms() {
        let gap = decode_gap(Backend::AppleGpu).expect("a row");
        assert_eq!(gap, std::time::Duration::from_millis(250));
        assert!(gap < tenta_serving::HOLD);
    }

    /// The exact plan with an f16 cache, the one every mixed-round proof ran under.
    const EXACT: crate::precision::ServedMixedPlan = crate::precision::ServedMixedPlan {
        exact_compute: true,
        prompt_bf16: false,
        kv_cache: "f16",
        offered_word: 0,
    };

    /// A hybrid model on one card with nothing attached, its drafter table `drafter_table`.
    fn hybrid(
        shape: &tenta_serving::plugin::ModelShapeRepr,
        drafter_table: DrafterTable,
    ) -> PassFacts<'_> {
        PassFacts {
            seats_rewind: false,
            shape,
            cards: 1,
            stages: 1,
            plan: EXACT,
            drafter_attached: !matches!(drafter_table, DrafterTable::None),
            drafter_table,
            tower: false,
            chunk_run: false,
        }
    }

    /// **A prompt chunk run is ruled in only where the plugin declares it and no drafter is attached that the run
    /// would not feed, whether the seats rewind or carry a recurrence** (ABI 72, group 48; a handle at its own end ends
    /// the run whose last chunk lands there, the flow's rule, ADR-0013 amendments of 2026-12-08 and 2026-12-09): AMD's
    /// run feeds its drafter (`chunk_run_feeds_drafter`), the CPU's does not.
    #[test]
    fn a_chunk_run_follows_the_declaration_and_the_drafter() {
        let shape = qwen38_27b();
        for (backend, declared, rewinds, drafter, ruled) in [
            (Backend::Amd, true, true, false, true),
            (Backend::Amd, false, true, false, false),
            (Backend::Amd, true, false, false, true),
            (Backend::Amd, false, false, false, false),
            (Backend::Amd, true, true, true, true),
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            (Backend::Nvidia, true, false, false, true),
            (Backend::Cpu, true, true, true, false),
            (Backend::Cpu, true, true, false, true),
        ] {
            let table = if drafter {
                DrafterTable::DFlash { devices: 1 }
            } else {
                DrafterTable::None
            };
            let facts = PassFacts {
                seats_rewind: rewinds,
                chunk_run: declared,
                ..hybrid(&shape, table)
            };
            let (rules, _) = compose_pass_rules(backend, facts, fixed());
            assert_eq!(
                rules.chunk_run, ruled,
                "{backend:?} {declared} {rewinds} {drafter}"
            );
        }
        // **the Apple GPU's run feeds a drafter on the Stream program and the dense engine**: a shape with no recurrence
        // runs drafted, a hybrid's stays off the run
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        {
            let mut dense = shape;
            dense.recurrence_present = 0;
            for (shape, ruled) in [(&shape, false), (&dense, true)] {
                let facts = PassFacts {
                    chunk_run: true,
                    ..hybrid(shape, DrafterTable::DFlash { devices: 1 })
                };
                let (rules, _) = compose_pass_rules(Backend::AppleGpu, facts, fixed());
                assert_eq!(
                    rules.chunk_run, ruled,
                    "apple-gpu recurrence {}",
                    shape.recurrence_present
                );
            }
        }
        // **NVIDIA's run feeds a drafter on the Stream engine alone**: a routed stream shape's drafted prompt runs; any
        // other shape's (the dense engine's Gemma 4, the hybrid engine) stays off the run
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        {
            let mut stream = shape;
            stream.stream.stream_present = 1;
            for (shape, ruled) in [(&shape, false), (&stream, true)] {
                let facts = PassFacts {
                    chunk_run: true,
                    ..hybrid(shape, DrafterTable::DFlash { devices: 1 })
                };
                let (rules, _) = compose_pass_rules(Backend::Nvidia, facts, fixed());
                assert_eq!(
                    rules.chunk_run, ruled,
                    "stream_present {}",
                    shape.stream.stream_present
                );
            }
        }
    }

    /// **AMD's lone prompt runs come in whole joined passes for a routed-stream model** (2026-12-15): the mixed engine
    /// joins eight 256-row words into one 2,048-row pass (four into 1,024 until 2026-12-19), so a run the hold cut at
    /// three words paid a pass of four. AMD's
    /// row states the joined pass for Qwen4-35B-A3B's shape, whatever word was offered; a hybrid shape and the CPU state
    /// none, as before.
    ///
    /// **Mutation caught:** the row stated for AMD's hybrid shape, for every backend, or at a word other than the joined pass.
    #[test]
    fn amds_routed_stream_runs_fill_its_joined_pass() {
        let hybrid = qwen38_27b();
        let stream = qwen4_35b_a3b();
        for offered in [0, 512, 4_096] {
            assert_eq!(run_word(Backend::Amd, offered, &stream), 2_048, "{offered}");
            assert_eq!(run_word(Backend::Amd, offered, &hybrid), 0, "{offered}");
            assert_eq!(run_word(Backend::Cpu, offered, &stream), 0, "{offered}");
        }
        assert_eq!(AMD_ROUTED_STREAM_RUN_WORD, 8 * 256);
    }

    /// **A lone Nano prompt runs in whole blocks** on AMD and NVIDIA, and a dense shape there has no word.
    ///
    /// **Mutation caught:** the word stated for the dense shape, or left to the hold for Nano.
    #[test]
    fn a_lone_nano_prompt_fills_its_blocks() {
        let nano = tenta_serving::plugin::ModelShapeRepr::nemochonk_nano();
        assert_eq!(run_word(Backend::Amd, 0, &nano), 4_096);
        assert_eq!(run_word(Backend::Amd, 0, &qwen38_27b()), 0);
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        {
            assert_eq!(run_word(Backend::Nvidia, 0, &nano), 2_048);
            assert_eq!(run_word(Backend::Nvidia, 0, &qwen38_27b()), 0);
        }
    }

    /// **An NVIDIA span by layers runs four wide passes a stage in one chunk run** (2026-12-16): the wavefront's fill and
    /// drain cost a pass a stage less one, so the run carries `stages · 4` passes of 2,048 rows, within the ABI's run
    /// bound; NemoChonk Nano, a 32K prompt whole, 32,768 rows; one card, a tensor group (a stage count of
    /// one) and every other backend state none.
    ///
    /// **Mutation caught:** a word for one stage, for AMD or the CPU, past the run bound, not four passes a stage, or
    /// Nano's run cut like the stream engine's.
    #[test]
    fn an_nvidia_span_runs_four_passes_a_stage() {
        let stream = qwen38_27b();
        let mut nano = stream;
        nano.gdp = [1; 4];
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        {
            let most = tenta_serving::concurrent::CHUNK_RUN_MOST_TOKENS;
            for stages in [2, 3, 4] {
                assert_eq!(span_run_word(Backend::Nvidia, stages, &nano), 32_768);
            }
            assert_eq!(span_run_word(Backend::Nvidia, 1, &nano), 0);
            assert_eq!(span_run_word(Backend::Nvidia, 1, &stream), 0);
            assert_eq!(span_run_word(Backend::Nvidia, 2, &stream), 16_384);
            assert_eq!(span_run_word(Backend::Nvidia, 4, &stream), 32_768);
            assert_eq!(
                span_run_word(Backend::Nvidia, 32, &stream),
                most.min(32 * 4 * 2_048)
            );
        }
        for stages in [1, 2, 4] {
            for shape in [&stream, &nano] {
                assert_eq!(span_run_word(Backend::Amd, stages, shape), 0);
                assert_eq!(span_run_word(Backend::Cpu, stages, shape), 0);
            }
        }
    }

    /// Whole prompts lie behind one another in a call only for NemoChonk Nano, on a tensor group of NVIDIA cards and on the
    /// Apple GPU, no entry longer than the word takes.
    #[test]
    fn whole_prompts_are_packed_on_a_tensor_group_and_on_the_apple_gpu() {
        let nano = tenta_serving::plugin::ModelShapeRepr::nemochonk_nano();
        let runs = |backend, cards| super::packed_runs(backend, &nano, cards);
        assert_eq!(runs(Backend::Amd, 2), None);
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        {
            let row = runs(Backend::AppleGpu, 1).expect("a row");
            assert!(row.entry <= 8_192 && row.pass_ends == 2_048);
            assert_eq!(
                super::packed_runs(Backend::AppleGpu, &qwen38_27b(), 1),
                None
            );
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        {
            for cards in [2, 3, 4] {
                let row = runs(Backend::Nvidia, cards).expect("a row");
                assert!(row.entry <= 8_192 && row.pass_ends == 0);
            }
            assert_eq!(runs(Backend::Nvidia, 1), None);
            let other = super::packed_runs(Backend::Nvidia, &qwen38_27b(), 4);
            assert_eq!(other, None);
        }
    }

    /// A span of NemoChonk Nano takes larger packed calls and a shorter decode gap than one card, and says so. One card's
    /// rules, and those of a stream model's span but for its run, stay as they were.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn a_nano_span_has_its_own_calls_and_gap() {
        let nano = tenta_serving::plugin::ModelShapeRepr::nemochonk_nano();
        let one = BackendRules {
            prefill_call_rows: 2_048,
            packed_cut: Some(NVIDIA_NANO_CUT),
            decode_gap: decode_gap(Backend::Nvidia),
            ..BackendRules::UNBATCHED
        };
        let of = |stages, shape| {
            let mut rules = one;
            let words = span_rules(Backend::Nvidia, (stages, 1), shape, &mut rules);
            (rules, words)
        };
        assert_eq!(of(1, &nano), (one, String::new()));
        let (rules, words) = of(3, &nano);
        let seats = rules.packed_cut.map(|cut| (cut.runs, cut.seats));
        assert_eq!((rules.prefill_call_rows, seats), (16_384, Some((16, 16))));
        assert_eq!(rules.packed_runs, None);
        assert_eq!(
            (rules.decode_gap, rules.run_word),
            (Some(NVIDIA_NANO_SPAN_GAP), 32_768)
        );
        assert_eq!(
            words,
            " span_stages=3 span_call_rows=16384 span_call_seats=16 span_gap_ms=105"
        );
        // (a tensor group's call is half as long)
        for cards in [2, 4] {
            let mut rules = one;
            let words = span_rules(Backend::Nvidia, (1, cards), &nano, &mut rules);
            assert_eq!(rules.prefill_call_rows, NVIDIA_NANO_SPLIT_CALL_ROWS);
            assert!(words.contains(" span_call_rows=8192 "), "{words}");
        }
        let (rules, words) = of(2, &qwen38_27b());
        let run_word = 16_384;
        assert_eq!(
            (rules, words),
            (BackendRules { run_word, ..one }, String::new())
        );
    }

    /// **One GB10 gives a prompt of NemoChonk Nano 85 % of a round** (the owner, 2026-12-24); another card, a card whose
    /// capability cannot be read, two cards and another model give 60.
    ///
    /// **Mutation caught.** Reading the row for every NVIDIA target, for every model or for a span fails its line.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn one_gb10_gives_a_nano_prompt_the_owners_share() {
        let nano = tenta_serving::plugin::ModelShapeRepr::nemochonk_nano();
        let share =
            |shape, cards, capability| cut_share_percent(Backend::Nvidia, shape, cards, capability);
        assert_eq!(share(&nano, 1, Some((12, 1))), 85);
        assert_eq!(share(&nano, 1, Some((8, 6))), 60);
        assert_eq!(share(&nano, 1, None), 60);
        assert_eq!(share(&nano, 2, Some((12, 1))), 60);
        assert_eq!(share(&qwen38_27b(), 1, Some((12, 1))), 60);
        assert_eq!(cut_share_percent(Backend::Amd, &nano, 1, None), 60);
    }

    /// **A lone prompt of NemoChonk Nano runs its blocks side by side on one GB10, a segment at a time**, and nowhere else.
    ///
    /// **Mutation caught.** Reading the row for every NVIDIA target, for every model or for a span fails its line.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn one_gb10_runs_a_lone_nano_prompt_in_segments() {
        let nano = tenta_serving::plugin::ModelShapeRepr::nemochonk_nano();
        let run = |shape, cards, capability| run_segment(Backend::Nvidia, shape, cards, capability);
        let rows = &tenta_backend_nvidia::plugin::NANO_RUN_WORDS[..];
        let segment = std::time::Duration::from_millis(250);
        assert_eq!(run(&nano, 1, Some((12, 1))), Some((rows, segment)));
        for (shape, cards, capability) in [
            (&nano, 1, Some((8, 6))),
            (&nano, 1, None),
            (&nano, 2, Some((12, 1))),
            (&qwen38_27b(), 1, Some((12, 1))),
        ] {
            assert_eq!(run(shape, cards, capability), None);
        }
        for backend in [Backend::Amd, Backend::Cpu] {
            assert_eq!(run_segment(backend, &nano, 1, Some((12, 1))), None);
            assert!(run_words(backend, &nano).is_empty());
        }
    }

    /// **A lone prompt of NemoChonk Nano runs four of its blocks side by side on the Apple GPU, a segment at a time**, its
    /// head fed by the run; a start that was offered no word of a whole block, and every other model there, has no segment.
    ///
    /// **Mutation caught.** The row read for every model of the Apple GPU, the run left at one block, or the segment kept
    /// where a start offers a narrower word.
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn the_apple_gpu_runs_a_lone_nano_prompt_in_segments() {
        let nano = tenta_serving::plugin::ModelShapeRepr::nemochonk_nano();
        let other = qwen38_27b();
        let segment = std::time::Duration::from_millis(250);
        let rules = |shape, offered| {
            let mut facts = hybrid(shape, DrafterTable::PassAToken);
            facts.plan.offered_word = offered;
            compose_pass_rules(Backend::AppleGpu, facts, fixed()).0
        };
        let own = |shape, offered| {
            let rules = rules(shape, offered);
            (rules.run_word, rules.run_segment)
        };
        assert_eq!(own(&nano, 2_048), (8_192, Some(segment)));
        assert_eq!(own(&nano, 512).1, None);
        assert_eq!(own(&other, 2_048), (2_048, None));
        assert!(chunk_run_feeds_drafter(Backend::AppleGpu, &nano));
        // the scratch of a run is borrowed from the pool, so a start has no word to offer for it
        assert!(run_words(Backend::AppleGpu, &nano).is_empty());
    }

    /// **The prompts of NemoChonk Nano leave a growing round its time on one GB10 and on the Apple GPU**, and nowhere else.
    ///
    /// **Mutation caught.** One answer for every model, for every NVIDIA target or for a span fails its line.
    #[test]
    fn nanos_prompts_leave_a_growing_round_its_time() {
        let nano = tenta_serving::plugin::ModelShapeRepr::nemochonk_nano();
        assert!(!leaves_room_for_rows(Backend::Amd, &nano, 2, None));
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        {
            let on = |shape| leaves_room_for_rows(Backend::AppleGpu, shape, 1, None);
            assert!(on(&nano) && !on(&qwen38_27b()));
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        {
            let on = |shape, cards, capability| {
                leaves_room_for_rows(Backend::Nvidia, shape, cards, capability)
            };
            assert!(on(&nano, 1, Some((12, 1))));
            assert!(!on(&nano, 3, Some((8, 6))) && !on(&nano, 2, Some((12, 1))));
            assert!(!on(&nano, 1, Some((8, 6))) && !on(&qwen38_27b(), 1, Some((12, 1))));
        }
    }

    /// **The Apple GPU alone ends a prompt's calls with their slice's hold** beside decoders, whatever the gap has left.
    ///
    /// **Mutation caught:** one answer for every backend.
    #[test]
    fn a_share_outlasts_the_hold_but_on_the_apple_gpu() {
        assert!(share_outlasts_hold(Backend::Amd));
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        assert!(share_outlasts_hold(Backend::Nvidia));
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        assert!(!share_outlasts_hold(Backend::AppleGpu));
    }

    /// **A lone request probes late only where its drafter parks a held seat's rows**: AMD's routed-stream model, no
    /// other shape there and no other backend (the Apple GPU's hybrid engine and NVIDIA's Stream engine let a held
    /// seat's context go at its idle passes; the review of 1f6c40054, its Medium 4).
    ///
    /// **Mutation caught:** late probes stated for every AMD shape, or for any backend.
    #[test]
    fn only_a_drafter_that_parks_probes_late() {
        assert!(late_probes(Backend::Amd, &qwen4_35b_a3b()));
        assert!(!late_probes(Backend::Amd, &qwen38_27b()));
        assert!(!late_probes(Backend::Cpu, &qwen4_35b_a3b()));
    }

    /// **A packed prompt call is cut by the stream programs and NVIDIA's Nano, within the records their cut walks** (ABI 82,
    /// ADR-0013 amendment of 2026-12-11 on a packed call's cut): a routed-stream shape on the Apple GPU under a wide word
    /// of 2,048 rows over 512-row passes states four runs of at least the prompt product's floor; with no wide word (one
    /// record walked) none; any other shape there none. On AMD a routed-stream shape states one run a whole 256-row
    /// chunk of its packed pass, of two tokens or more, no more than the pass holds words, and only where calls pack (its
    /// shared drafter attached or not). Both rows lead a burst with its shortest prompt. An engine that
    /// stops a pass of one chunk alone states one run, and a long prompt takes the whole gap there.
    ///
    /// **Mutation caught:** the packed row stated for every Apple GPU shape or for AMD's hybrid shape, withheld from AMD
    /// with a drafter attached, stated for a load whose calls do not pack or for AMD's tensor group (whose packed calls run
    /// whole); the row of one chunk dropped where no calls pack or stated for a hybrid shape on a pair; a cut past the
    /// records it walks or the words the pass holds, or AMD's row leading no burst.
    #[test]
    fn a_packed_call_is_cut_where_the_engine_walks_its_records() {
        let shape = qwen38_27b();
        let stream = qwen4_35b_a3b();
        let eight = Some(tenta_serving::concurrent::PackedCut {
            runs: 8,
            least: 2,
            seats: AMD_PACKED_CUT_SEATS,
            burst_lead: AMD_BURST_LEAD_TOKENS,
            led_whole: 0,
        });
        let packing = |call: usize| DeviceFigures {
            prefill_call_rows: call,
            ..fixed()
        };
        for (shape, drafter, call, cut) in [
            (&shape, DrafterTable::None, 2_048, Some(LONE_CHUNK_CUT)),
            (&stream, DrafterTable::None, 2_048, eight),
            (&stream, DrafterTable::None, 0, None),
            (&stream, DrafterTable::DFlash { devices: 1 }, 2_048, eight),
        ] {
            let attached = !matches!(drafter, DrafterTable::None);
            let (rules, _) =
                compose_pass_rules(Backend::Amd, hybrid(shape, drafter), packing(call));
            assert_eq!(
                rules.packed_cut, cut,
                "stream_present {} call {call} drafter {attached}",
                shape.stream.stream_present
            );
        }
        // (eight on an R9700 and where no AMD card is present; a smaller card halves the engine's pass, and the runs)
        let small_card = tenta_backend_amd::discovery::Device::present()
            .into_iter()
            .filter_map(tenta_backend_amd::discovery::card_memory_bytes)
            .any(|bytes| bytes < 30 << 30);
        if !small_card {
            assert_eq!(packed_cut(Backend::Amd, &stream, (256, 0), 1), eight);
            assert_eq!(packed_cut(Backend::Amd, &stream, (256, 256), 1), eight);
            assert_eq!(
                packed_cut(Backend::Amd, &stream, (256, 1_024), 1),
                Some(tenta_serving::concurrent::PackedCut {
                    runs: 2,
                    least: 2,
                    seats: 2,
                    burst_lead: AMD_BURST_LEAD_TOKENS,
                    led_whole: 0,
                })
            );
        }
        assert_eq!(packed_cut(Backend::Amd, &shape, (256, 0), 2), None);
        // NemoChonk Nano's calls on AMD's pair are cut whatever the start offers, beside a burst's lead too
        let nano = tenta_serving::plugin::ModelShapeRepr::nemochonk_nano();
        for offered in [0, 1_024] {
            let cut = packed_cut(Backend::Amd, &nano, (1_024, offered), 2);
            assert_eq!(cut, Some(AMD_NANO_CUT));
        }
        assert_eq!(packed_prefill_rows(Backend::Amd, false, &nano, 2), 2_048);
        // an engine that stops a pass of one chunk alone takes one a call and every gap whole, though it packs no calls: the
        // dense program of a model with layers of two kinds and the hybrid schedule on one card; a tensor group states no cut
        let layered = tenta_serving::plugin::ModelShapeRepr {
            kv_layout: tenta_serving::plugin::KvLayoutRepr {
                layout_present: 1,
                ..shape.kv_layout
            },
            ..shape
        };
        assert_eq!(packed_cut(Backend::Amd, &layered, (256, 0), 2), None);
        let composed = |shape, cards, call| {
            let facts = PassFacts {
                cards,
                ..hybrid(shape, DrafterTable::None)
            };
            let (rules, _) = compose_pass_rules(Backend::Amd, facts, packing(call));
            (rules.packed_cut, rules.prompt_cut)
        };
        let past = prompt_cut(Backend::Amd);
        assert_eq!(composed(&layered, 1, 0), (Some(LONE_CHUNK_CUT), None));
        assert_eq!(composed(&stream, 2, 2_048), (None, past));
        assert_eq!(composed(&stream, 1, 2_048), (eight, past));
        assert_eq!(composed(&shape, 1, 2_048), (Some(LONE_CHUNK_CUT), None));
        assert_eq!(composed(&shape, 2, 2_048), (None, past));
        assert_eq!(composed(&nano, 2, 2_048), (Some(AMD_NANO_CUT), None));
        // NemoChonk Nano's calls on NVIDIA are cut on one card and on a span, beside a burst's lead too
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        {
            for cards in [1, 3] {
                let cut = packed_cut(Backend::Nvidia, &nano, (1_024, 0), cards);
                assert_eq!(cut, Some(NVIDIA_NANO_CUT));
                assert_eq!(
                    packed_prefill_rows(Backend::Nvidia, false, &nano, cards),
                    2_048
                );
            }
            assert_eq!(packed_cut(Backend::Nvidia, &stream, (1_024, 0), 1), None);
            // the hybrid engine's are cut on one card, in calls of the pass, with a drafter attached too
            for (cards, cut) in [(1, Some(NVIDIA_HYBRID_CUT)), (2, None)] {
                assert_eq!(packed_cut(Backend::Nvidia, &shape, (1_024, 0), cards), cut);
            }
            assert!(
                packed_prefill_rows(Backend::Nvidia, false, &shape, 1) >= prefill_chunk_tokens()
            );
            assert!(a_long_prompt_takes_the_gap(
                Backend::Nvidia,
                &shape,
                &NVIDIA_HYBRID_CUT
            ));
            for drafter in [DrafterTable::None, DrafterTable::DFlash { devices: 1 }] {
                let facts = hybrid(&shape, drafter);
                let (rules, _) = compose_pass_rules(Backend::Nvidia, facts, packing(1_024));
                assert_eq!(rules.packed_cut, Some(NVIDIA_HYBRID_CUT));
            }
        }
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        {
            let four = Some(tenta_serving::concurrent::PackedCut {
                runs: 4,
                least: 32,
                seats: 4,
                burst_lead: 2_048,
                led_whole: 0,
            });
            let dense = tenta_serving::plugin::ModelShapeRepr {
                recurrence_present: 0,
                ..shape
            };
            for (shape, call, cut) in [
                (&layered, 0, Some(LONE_CHUNK_CUT)),
                (&shape, 0, Some(LONE_CHUNK_CUT)),
                (&dense, 0, Some(LONE_CHUNK_CUT)),
            ] {
                let (rules, _) = compose_pass_rules(
                    Backend::AppleGpu,
                    hybrid(shape, DrafterTable::None),
                    packing(call),
                );
                assert_eq!((rules.packed_cut, rules.prompt_cut), (cut, None));
            }
            for (shape, words, cut) in [
                (&shape, (512, 2_048), Some(LONE_CHUNK_CUT)),
                (&dense, (512, 0), Some(LONE_CHUNK_CUT)),
                (&layered, (256, 0), Some(LONE_CHUNK_CUT)),
                (&stream, (512, 2_048), four),
                (&stream, (512, 0), None),
                (&stream, (512, 512), None),
            ] {
                assert_eq!(
                    packed_cut(Backend::AppleGpu, shape, words, 1),
                    cut,
                    "stream_present {} words {words:?}",
                    shape.stream.stream_present
                );
            }
        }
    }

    /// **AMD's DFlash 2 verify table is the hybrid's alone** (TF-P02-140): a hybrid target reads the measured row, a
    /// routed-stream target (Qwen4-35B-A3B) none, so its round gate prices every round.
    ///
    /// **Mutation caught:** the table given to the stream shape too (its 8-client rounds verify whole, as served).
    #[test]
    fn amd_gives_its_dflash_verify_table_to_the_hybrid_alone() {
        let shape = qwen38_27b();
        let mut stream = shape;
        stream.stream.stream_present = 1;
        for (shape, tabled) in [(&shape, true), (&stream, false)] {
            let (rules, _) = compose_pass_rules(
                Backend::Amd,
                hybrid(shape, DrafterTable::DFlash { devices: 1 }),
                fixed(),
            );
            assert_eq!(
                rules.drafter_verify_rows.is_some(),
                tabled,
                "stream_present {}",
                shape.stream.stream_present
            );
        }
    }

    /// **AMD packs a routed-stream model's prompt chunks on one card alone** (TF-P02-140): a call carries the mixed
    /// engine's packed pass there, and one chunk for a model without the stream block, a model whose seats rewind or a
    /// model over two cards.
    #[test]
    fn amd_packs_a_routed_stream_models_chunks_on_one_card_and_a_group() {
        let shape = qwen38_27b();
        let mut stream = shape;
        stream.stream.stream_present = 1;
        let packed = tenta_backend_amd::kernels::schedule::PACKED_PROMPT_ROWS;
        for (shape, rewinds, cards, rows) in [
            (&stream, false, 1, packed),
            (&stream, false, 2, packed),
            (&stream, true, 1, 0),
            (&shape, false, 1, 0),
        ] {
            assert_eq!(
                packed_prefill_rows(Backend::Amd, rewinds, shape, cards),
                rows,
                "{} {rewinds} {cards}",
                shape.stream.stream_present
            );
        }
    }

    /// What a backend other than NVIDIA reads off the device: a chunk's pass, one chunk a call, no rule, no capability.
    fn fixed() -> DeviceFigures {
        DeviceFigures {
            pass_rows: 256,
            prefill_call_rows: 0,
            pass_rule: String::new(),
            compute_capability: None,
        }
    }

    /// **Muse Glimmer's DFlash 2 drafter reads its table and its own round cost on one GB10 card** (TF-P02-141, the
    /// coordinator's rulings of 2026-12-19): beside a DFlash 2 drafter on sm_121a the rules carry NVIDIA's row
    /// (`MUSE_GLIMMER_DFLASH_VERIFY`) and the verify part is that row's cost, not the DSpine slot; on sm_86 (not yet
    /// measured), over a group, without a drafter or for another model's shape (the hybrid Qwen 3.8 27B) the rules carry
    /// neither, as before; AMD states its own rows and no cost.
    ///
    /// **Mutation caught:** the DFlash arm of `card_pass_cost` left at `None`, or the DSpine slot read for it; the
    /// capability not passed to `dflash_verify_rows`.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn muse_glimmers_dflash_drafter_reads_its_gb10_table_and_round_cost() {
        let muse = tenta_backend_nvidia::plugin::muse_glimmer_30b_shape();
        let [(target, rows, cost)] = tenta_backend_nvidia::plugin::MUSE_GLIMMER_DFLASH_VERIFY;
        assert_eq!(target, tenta_backend_nvidia::kernel::Target::Sm121a);
        let figures = |capability| DeviceFigures {
            compute_capability: capability,
            ..fixed()
        };
        let drafted = |shape, cards| PassFacts {
            seats_rewind: true,
            cards,
            ..hybrid(
                shape,
                DrafterTable::DFlash {
                    devices: cards as usize,
                },
            )
        };
        let (rules, _) =
            compose_pass_rules(Backend::Nvidia, drafted(&muse, 1), figures(Some((12, 1))));
        assert_eq!(rules.drafter_verify_rows, Some(rows));
        assert!(
            rules.draws_drafts,
            "its drafts are drawn and judged by rejection"
        );
        assert_eq!(rules.pass_cost.and_then(|row| row.verify), Some(cost));
        let hybrid_27b = qwen38_27b();
        for (shape, cards, capability) in [
            (&muse, 1, Some((8, 6))),
            (&muse, 1, None),
            (&muse, 2, Some((12, 1))),
            (&hybrid_27b, 1, Some((12, 1))),
        ] {
            let (rules, _) =
                compose_pass_rules(Backend::Nvidia, drafted(shape, cards), figures(capability));
            assert_eq!(rules.drafter_verify_rows, None, "{cards} {capability:?}");
            assert_eq!(
                rules.pass_cost.and_then(|row| row.verify),
                None,
                "{cards} {capability:?}"
            );
        }
        let (undrafted, _) = compose_pass_rules(
            Backend::Nvidia,
            PassFacts {
                seats_rewind: true,
                ..hybrid(&muse, DrafterTable::None)
            },
            figures(Some((12, 1))),
        );
        assert_eq!(undrafted.drafter_verify_rows, None);
        assert_eq!(undrafted.pass_cost, None);
        // (AMD states its rows, measured on the R9700, and no cost: `MUSE_GLIMMER_DFLASH_VERIFY`, 2026-12-20)
        assert_eq!(
            dflash_verify_cost(Backend::Amd, 1, &muse, Some((12, 1))),
            None
        );
        assert_eq!(
            dflash_verify_rows(Backend::Amd, 2, &muse, None),
            Some(tenta_backend_amd::kernels::dflash::MUSE_GLIMMER_DFLASH_VERIFY[1].1)
        );
    }

    /// **AMD's row is today's** (ADR-0069 step 6 S6-1a, behaviour-neutral) but for its decode gap and its row of one chunk
    /// a call beside decoders: a chunk's pass, mixed rounds refused with the start line's words byte for byte, no mixed pass
    /// feeding the drafter, and the DSpine and
    /// DFlash 2 tables and the DSpine round cost the backend's own (the pair's cost row, none on one card).
    ///
    /// **Mutation (run).** Read the DFlash table for a DSpine drafter in `compose_pass_rules`: the DSpine rows differ
    /// from the backend's and this fails.
    #[test]
    fn amd_states_todays_rules() {
        let shape = qwen38_27b();
        let (rules, line) =
            compose_pass_rules(Backend::Amd, hybrid(&shape, DrafterTable::None), fixed());
        assert_eq!(
            rules,
            BackendRules {
                decode_gap: decode_gap(Backend::Amd),
                packed_cut: Some(LONE_CHUNK_CUT),
                ..BackendRules::UNBATCHED
            }
        );
        assert_eq!(
            line,
            "mixed_rounds=off reason=\"a one-token chunk runs the prompt road's attention, \
             recurrence and head, not the step's, and prefill_packed refuses one-token chunks \
             (ADR-0062)\""
        );
        for devices in [1, 2] {
            let (dspine, _) = compose_pass_rules(
                Backend::Amd,
                hybrid(&shape, DrafterTable::DSpine { devices }),
                fixed(),
            );
            assert_eq!(
                dspine.drafter_verify_rows,
                Some(tenta_backend_amd::kernels::dspine::dspine_verify_rows(
                    devices
                ))
            );
            assert_eq!(
                dspine.pass_cost.and_then(|row| row.verify),
                tenta_backend_amd::kernels::dspine::pass_cost(devices).and_then(|row| row.verify)
            );
            assert_eq!(dspine.mixed, None);
            let (dflash, _) = compose_pass_rules(
                Backend::Amd,
                hybrid(&shape, DrafterTable::DFlash { devices }),
                fixed(),
            );
            assert_eq!(
                dflash.drafter_verify_rows,
                Some(tenta_backend_amd::kernels::dflash::dflash_verify_rows(
                    devices
                ))
            );
            assert_eq!(
                dflash.pass_cost, None,
                "a DFlash 2 drafter reads no round cost"
            );
        }
        let (pair, _) = compose_pass_rules(
            Backend::Amd,
            hybrid(&shape, DrafterTable::DSpine { devices: 2 }),
            fixed(),
        );
        assert!(
            pair.pass_cost.and_then(|row| row.verify).is_some(),
            "the pair states its row"
        );
    }

    /// **No backend states a prompt part, and the pair's row is its DSpine verify part alone** (ADR-0069 step 6, S6-1d
    /// and the coordinator's ruling after it): with no drafter, AMD on one card and on a group of two, three, four and
    /// eight cards and the CPU hand on no row, and NVIDIA on its three architectures (where built) answers `None`, so
    /// the hold prices by what ran; beside a DSpine drafter on the pair the row is its verify part, the figures it was
    /// as `VerifyWidthCost` and then `drafter_verify_cost` (base 0.0011, row 0, growth 0.0002 a thousand positions),
    /// nothing else stated, and one card states none.
    #[test]
    fn no_backend_states_a_pass_cost_row_and_the_pairs_verify_view_is_its_fit() {
        let shape = qwen38_27b();
        for cards in [0, 1, 2, 3, 4, 8] {
            for backend in [Backend::Amd, Backend::Cpu] {
                let facts = PassFacts {
                    cards,
                    ..hybrid(&shape, DrafterTable::None)
                };
                let (rules, _) = compose_pass_rules(backend, facts, fixed());
                assert_eq!(rules.pass_cost, None, "{backend:?} x {cards}");
            }
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        for capability in [(8, 6), (8, 9), (12, 1)] {
            assert_eq!(
                pass_cost(Backend::Nvidia, 1, Some(capability)),
                None,
                "{capability:?}"
            );
        }
        let (pair, _) = compose_pass_rules(
            Backend::Amd,
            hybrid(&shape, DrafterTable::DSpine { devices: 2 }),
            fixed(),
        );
        assert_eq!(
            pair.pass_cost,
            Some(tenta_serving::execute::PassCostRow {
                verify: Some(tenta_serving::execute::PassCost {
                    base_per_k: 0.0011,
                    row: 0.0,
                    row_per_k: 0.0002,
                }),
                ..tenta_serving::execute::PassCostRow::NOTHING
            }),
            "the pair states its verify part alone"
        );
        let (one, _) = compose_pass_rules(
            Backend::Amd,
            hybrid(&shape, DrafterTable::DSpine { devices: 1 }),
            fixed(),
        );
        assert_eq!(one.pass_cost, None);
    }

    /// **Each DSpine seat's adaptive width on AMD is as before the verify part moved into the row** (the coordinator's
    /// ruling after S6-1d: `BackendRules::drafter_verify_cost` deleted, its figure the verify part of `pass_cost`): over
    /// 20,000 random requests (live 0 to 10, contexts to 160K, acceptance 0 to 1) on the pair (a tensor group of two and
    /// a span of two over one card's composition), on one card and with a DFlash 2 drafter on the pair, the width the
    /// composed row gives (its table's entry, cut by `adaptive_verify_rows` at its verify part) is the old composition's:
    /// the same table and, beside a DSpine drafter on the pair only, the old `VerifyWidthCost` literal 0.0011 / 0 /
    /// 0.0002. Every width occurs narrowed below the table's somewhere.
    ///
    /// **Mutation (run).** Read the verify part over the model's tensor group instead of the drafter's devices in
    /// `card_pass_cost`: the span of two over one card's composition loses its cost and this fails.
    #[test]
    fn each_dspine_seats_adaptive_width_on_amd_is_as_before() {
        use tenta_serving::execute::{PassCost, adaptive_verify_rows};
        let shape = qwen38_27b();
        let old_pair = PassCost {
            base_per_k: 0.0011,
            row: 0.0,
            row_per_k: 0.0002,
        };
        // (cards, drafter table, the old composition's table and cost)
        let cases = [
            (
                2,
                DrafterTable::DSpine { devices: 2 },
                tenta_backend_amd::kernels::dspine::dspine_verify_rows(2),
                Some(old_pair),
            ),
            (
                1,
                DrafterTable::DSpine { devices: 2 },
                tenta_backend_amd::kernels::dspine::dspine_verify_rows(2),
                Some(old_pair),
            ),
            (
                1,
                DrafterTable::DSpine { devices: 1 },
                tenta_backend_amd::kernels::dspine::dspine_verify_rows(1),
                None,
            ),
            (
                2,
                DrafterTable::DFlash { devices: 2 },
                tenta_backend_amd::kernels::dflash::dflash_verify_rows(2),
                None,
            ),
        ];
        let width = |table: &[usize], cost: Option<PassCost>, live: usize, context, acceptance| {
            let most = table
                .get(live.max(1) - 1)
                .copied()
                .filter(|rows| *rows >= 2)?;
            Some(cost.map_or(most, |cost| {
                adaptive_verify_rows(most, acceptance, context, cost)
            }))
        };
        let mut state = 0x00ad_a971_7e00_0003_u64;
        let mut draw = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound.max(1)
        };
        let mut narrowed = 0;
        for (cards, drafter_table, old_table, old_cost) in cases {
            let facts = PassFacts {
                cards,
                ..hybrid(&shape, drafter_table)
            };
            let (rules, _) = compose_pass_rules(Backend::Amd, facts, fixed());
            let table = rules.drafter_verify_rows.expect("AMD's table");
            assert_eq!(table, old_table, "{cards} cards, {drafter_table:?}");
            let cost = rules.pass_cost.and_then(|row| row.verify);
            assert_eq!(cost, old_cost, "{cards} cards, {drafter_table:?}");
            for _ in 0..20_000 {
                let live = draw(11) as usize;
                let context = draw(160_001);
                let acceptance = draw(1_001) as f64 / 1_000.0;
                let new = width(&table, cost, live, context, acceptance);
                let old = width(&old_table, old_cost, live, context, acceptance);
                assert_eq!(
                    new, old,
                    "{cards} cards, {drafter_table:?}, live {live}, {context}, {acceptance}"
                );
                if new.is_some_and(|rows| rows < table[live.max(1) - 1]) {
                    narrowed += 1;
                }
            }
        }
        assert!(narrowed > 1_000, "{narrowed} widths narrowed");
    }

    /// **The CPU's row is today's** but for its decode gap and the drafts nobody draws: the qwen35-hybrid's mixed round unproven, said by name; no drafter table, whatever
    /// drafter is named (the CPU runs none).
    #[test]
    fn the_cpu_is_unproven_and_states_no_tables() {
        let shape = qwen38_27b();
        let (rules, line) =
            compose_pass_rules(Backend::Cpu, hybrid(&shape, DrafterTable::None), fixed());
        assert_eq!(
            rules,
            BackendRules {
                decode_gap: decode_gap(Backend::Cpu),
                draws_drafts: false,
                ..BackendRules::UNBATCHED
            }
        );
        assert_eq!(
            line,
            "mixed_rounds=off reason=\"not proven bit for bit yet: a serving run of the CPU \
             qwen35-hybrid whose digests equal the separate words\""
        );
        // a drafter attached: no table, and the drafter's own reason before the declaration's
        let (rules, line) = compose_pass_rules(
            Backend::Cpu,
            hybrid(&shape, DrafterTable::DSpine { devices: 1 }),
            fixed(),
        );
        assert_eq!(
            rules,
            BackendRules {
                decode_gap: decode_gap(Backend::Cpu),
                draws_drafts: false,
                ..BackendRules::UNBATCHED
            }
        );
        assert_eq!(
            line,
            "mixed_rounds=off reason=\"a drafter is attached; a mixed pass captures no drafter \
             context and no verify run rides (ADR-0062 S2)\""
        );
    }

    /// **The start line's words are `mixed_rounds`' and the packed-call rule's, joined as before**, and a plan that is
    /// not exact in every part never mixes, said by name.
    #[test]
    fn the_start_line_joins_the_packed_call_rule() {
        let shape = qwen38_27b();
        let figures = DeviceFigures {
            pass_rule: "pass_rule=a-rule".to_owned(),
            ..fixed()
        };
        let (_, line) =
            compose_pass_rules(Backend::Amd, hybrid(&shape, DrafterTable::None), figures);
        assert!(line.starts_with("mixed_rounds=off reason=\"a one-token chunk"));
        assert!(line.ends_with("(ADR-0062)\" pass_rule=a-rule"), "{line}");
        let (rules, line) = compose_pass_rules(
            Backend::Cpu,
            PassFacts {
                plan: crate::precision::ServedMixedPlan {
                    exact_compute: false,
                    prompt_bf16: false,
                    kv_cache: "f16",
                    offered_word: 0,
                },
                ..hybrid(&shape, DrafterTable::None)
            },
            fixed(),
        );
        assert_eq!(rules.mixed, None);
        assert!(line.contains("the effective plan is not exact"), "{line}");
    }

    /// **NVIDIA's row is today's**: its hybrid engine's mixed rounds declared in its proof's scope (an sm_86 card, one
    /// card, the exact plan, no drafter or tower) over the plugin's pass rows, its mixed pass feeding a drafter, its
    /// packed-call rows and rule as the plugin read them; the dense engine refused; a GB10 hybrid with its piece; a pass that
    /// cannot hold a chunk beside the riders off by name; no drafter table; its prompt calls cut at a layer's end (ABI 82).
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn nvidia_declares_its_hybrid_in_its_scope() {
        let shape = qwen38_27b();
        let sm86 = || DeviceFigures {
            pass_rows: 1024,
            prefill_call_rows: 1024,
            pass_rule: "pass_rule=a-rule".to_owned(),
            compute_capability: Some((8, 6)),
        };
        let (rules, line) = compose_pass_rules(
            Backend::Nvidia,
            hybrid(&shape, DrafterTable::DFlash { devices: 1 }),
            sm86(),
        );
        // a drafter attached is outside the proof's scope: unproven, the drafter table none
        assert_eq!(rules.mixed, None);
        assert_eq!(rules.drafter_verify_rows, None);
        assert!(line.starts_with("mixed_rounds=off"), "{line}");
        let (rules, line) =
            compose_pass_rules(Backend::Nvidia, hybrid(&shape, DrafterTable::None), sm86());
        assert_eq!(
            rules,
            BackendRules {
                pass_rows: 1024,
                prefill_call_rows: 1024,
                mixed: Some(tenta_serving::concurrent::MixedRounds {
                    pass_rows: 1024,
                    piece: Some(SM86_PIECE),
                }),
                mixed_feeds_drafter: true,
                drafter_verify_rows: None,
                pass_cost: None,
                chunk_run: false,
                decode_gap: decode_gap(Backend::Nvidia),
                prompt_cut: None,
                packed_cut: Some(NVIDIA_HYBRID_CUT),
                cut_share_percent: 60,
                share_outlasts_hold: true,
                leaves_room_for_rows: false,
                draft_break_even: None,
                run_word: 0,
                run_segment: None,
                first_probe_after: None,
                verify_run_rows: None,
                draft_pass_a_token: false,
                drafter_ends_drafts: false,
                verify_pass_rows: 0,
                drafts_end_at_gap: 0,
                first_texts_lead: false,
                late_rounds_keep_price: false,
                drafts_give_room: true,
                packed_runs: None,
                draft_verify_share: 0.0,
                draft_rounds: None,
                late_probes: false,
                drafts_by_lookup: true,
                draws_drafts: false,
                tail_balance: None,
            }
        );
        assert_eq!(
            line,
            "mixed_rounds=on pass_rows=1024 piece=64/64 source=\"declared\" pass_rule=a-rule"
        );
        let (dense, line) = compose_pass_rules(
            Backend::Nvidia,
            PassFacts {
                seats_rewind: true,
                ..hybrid(&shape, DrafterTable::None)
            },
            sm86(),
        );
        assert_eq!(dense.mixed, None);
        assert!(
            line.starts_with(
                "mixed_rounds=off reason=\"the dense engine runs a mixed pass for Gemma 4"
            ),
            "{line}"
        );
        let (gb10, line) = compose_pass_rules(
            Backend::Nvidia,
            hybrid(&shape, DrafterTable::None),
            DeviceFigures {
                compute_capability: Some((12, 1)),
                ..sm86()
            },
        );
        assert_eq!(gb10.mixed.and_then(|mixed| mixed.piece), Some(GB10_PIECE));
        assert!(line.starts_with("mixed_rounds=on"), "{line}");
        let (narrow, line) = compose_pass_rules(
            Backend::Nvidia,
            hybrid(&shape, DrafterTable::None),
            DeviceFigures {
                pass_rows: 256,
                compute_capability: Some((8, 9)),
                ..sm86()
            },
        );
        assert_eq!(narrow.mixed, None);
        assert_eq!(
            line,
            "mixed_rounds=off reason=\"pass_rows 256 is under the prompt chunk 256 plus 32 decode \
             rows; a chunk never fits beside the riders\" pass_rule=a-rule"
        );
    }

    /// **AMD states a plain DFlash drafter's table beside a target of layer kinds only** (Gemma 4): one seat's sixteen
    /// rows, so the table road's price gate holds a lone seat whose drafts do not pay; a target of one kind reads none.
    ///
    /// **Mutation caught:** AMD's arm dropped (no table beside Gemma 4), or the table stated beside any target.
    #[test]
    fn amd_states_a_plain_dflash_table_beside_gemma4_only() {
        let shape = qwen38_27b();
        let (plain, _) = compose_pass_rules(
            Backend::Amd,
            hybrid(&shape, DrafterTable::DFlashBlock),
            fixed(),
        );
        assert_eq!(plain.drafter_verify_rows, None);
        let kinds = tenta_serving::plugin::ModelShapeRepr {
            kv_layout: tenta_serving::plugin::KvLayoutRepr {
                layout_present: 1,
                owning_layers: 1,
                ..tenta_serving::plugin::KvLayoutRepr::NONE
            },
            ..shape
        };
        let (gemma, _) = compose_pass_rules(
            Backend::Amd,
            hybrid(&kinds, DrafterTable::DFlashBlock),
            fixed(),
        );
        assert_eq!(
            gemma.drafter_verify_rows,
            Some(tenta_serving::dflash::gemma4_dflash_block_verify_rows(
                Some("rdna4")
            ))
        );
        assert_eq!(
            tenta_serving::dflash::gemma4_dflash_block_verify_rows(Some("rdna4"))[0],
            16
        );
    }

    /// **NVIDIA states Gemma 4's DFlash break-even on a pair of sm_86 cards alone** ([`draft_break_even`]): beside a
    /// target of layer kinds with a plain DFlash drafter on two sm_86 cards; not on one card, another card, another drafter
    /// or a target of one width, and on no other backend.
    ///
    /// **Mutation caught:** the row stated beside any drafter, any card count or any architecture.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn nvidia_states_gemma4s_break_even_on_the_sm86_pair_alone() {
        let shape = qwen38_27b();
        let kinds = tenta_serving::plugin::ModelShapeRepr {
            kv_layout: tenta_serving::plugin::KvLayoutRepr {
                layout_present: 1,
                owning_layers: 1,
                ..tenta_serving::plugin::KvLayoutRepr::NONE
            },
            ..shape
        };
        let sm = |major, minor| DeviceFigures {
            compute_capability: Some((major, minor)),
            ..fixed()
        };
        let row = |backend, shape, table, cards, figures| {
            compose_pass_rules(
                backend,
                PassFacts {
                    cards,
                    ..hybrid(shape, table)
                },
                figures,
            )
            .0
            .draft_break_even
        };
        assert_eq!(
            row(
                Backend::Nvidia,
                &kinds,
                DrafterTable::DFlashBlock,
                2,
                sm(8, 6)
            ),
            Some(NVIDIA_SM86_PAIR_GEMMA4_DFLASH)
        );
        for (backend, shape, table, cards, figures) in [
            (
                Backend::Nvidia,
                &kinds,
                DrafterTable::DFlashBlock,
                1,
                sm(8, 6),
            ),
            (
                Backend::Nvidia,
                &kinds,
                DrafterTable::DFlashBlock,
                2,
                sm(12, 1),
            ),
            (Backend::Nvidia, &kinds, DrafterTable::None, 2, sm(8, 6)),
            (
                Backend::Nvidia,
                &shape,
                DrafterTable::DFlashBlock,
                2,
                sm(8, 6),
            ),
        ] {
            assert_eq!(row(backend, shape, table, cards, figures), None);
        }
    }

    /// **NVIDIA states the break-even of NemoChonk Nano's head on three or four sm_86 cards and on one GB10**
    /// ([`draft_break_even`]): none beside another drafter, another target or another count of stages.
    ///
    /// **Mutation caught:** the rows swapped, or stated beside any drafter, target or card count.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn nvidia_states_the_break_even_of_nanos_head_by_its_stages() {
        let other = qwen38_27b();
        let mut nano = other;
        nano.gdp[0] = 1;
        let row = |shape, table, stages, capability| {
            let figures = DeviceFigures {
                compute_capability: Some(capability),
                ..fixed()
            };
            let facts = PassFacts {
                stages,
                ..hybrid(shape, table)
            };
            let rules = compose_pass_rules(Backend::Nvidia, facts, figures).0;
            assert_eq!(rules.drafts_by_lookup, shape.gdp[0] == 0);
            assert!(
                !rules.draws_drafts,
                "every other model keeps the walk by equality"
            );
            rules.draft_break_even
        };
        let head = DrafterTable::PassAToken;
        for stages in [3, 4] {
            let own = row(&nano, head, stages, (8, 6));
            assert_eq!(own, Some(NVIDIA_SM86_NANO_HEAD));
        }
        let own = row(&nano, head, 1, (12, 1));
        assert_eq!(own, Some(NVIDIA_SM121A_NANO_HEAD));
        for (shape, table, stages, capability) in [
            (&nano, head, 1, (8, 6)),
            (&nano, head, 3, (12, 1)),
            (&nano, DrafterTable::None, 3, (8, 6)),
            (&nano, DrafterTable::DFlashBlock, 1, (12, 1)),
            (&other, head, 3, (8, 6)),
        ] {
            assert_eq!(row(shape, table, stages, capability), None);
        }
    }

    /// **AMD states Gemma 4's DFlash break-even on one card and on a pair** ([`draft_break_even`]): beside a target of
    /// layer kinds with a plain DFlash drafter, one row for one card and one for a group of two; none beside another
    /// drafter, a target of one width or a group of four.
    ///
    /// **Mutation caught:** the rows swapped, or stated beside any drafter, target or card count.
    #[test]
    fn amd_states_gemma4s_break_even_on_one_card_and_the_pair() {
        let shape = qwen38_27b();
        let kinds = tenta_serving::plugin::ModelShapeRepr {
            kv_layout: tenta_serving::plugin::KvLayoutRepr {
                layout_present: 1,
                owning_layers: 1,
                ..tenta_serving::plugin::KvLayoutRepr::NONE
            },
            ..shape
        };
        let row = |shape, table, cards| {
            compose_pass_rules(
                Backend::Amd,
                PassFacts {
                    cards,
                    ..hybrid(shape, table)
                },
                fixed(),
            )
            .0
            .draft_break_even
        };
        assert_eq!(
            row(&kinds, DrafterTable::DFlashBlock, 1),
            Some(AMD_ONE_CARD_GEMMA4_DFLASH)
        );
        assert_eq!(
            row(&kinds, DrafterTable::DFlashBlock, 2),
            Some(AMD_PAIR_GEMMA4_DFLASH)
        );
        // the 12B's own rows, by its shape
        let twelve = tenta_serving::plugin::ModelShapeRepr {
            layers: 48,
            hidden: 3_840,
            ..kinds
        };
        assert_eq!(
            row(&twelve, DrafterTable::DFlashBlock, 1),
            Some(AMD_ONE_CARD_GEMMA4_12B_DFLASH)
        );
        assert_eq!(
            row(&twelve, DrafterTable::DFlashBlock, 2),
            Some(AMD_PAIR_GEMMA4_12B_DFLASH)
        );
        assert_ne!(AMD_ONE_CARD_GEMMA4_12B_DFLASH, AMD_ONE_CARD_GEMMA4_DFLASH);
        for (shape, table, cards) in [
            (&kinds, DrafterTable::DFlashBlock, 4),
            (&kinds, DrafterTable::None, 1),
            (&shape, DrafterTable::DFlashBlock, 1),
        ] {
            assert_eq!(row(shape, table, cards), None);
        }
    }

    /// **AMD states Qwen4-35B-A3B's DFlash 2 break-even on one card and on a pair** ([`draft_break_even`]): beside a
    /// routed-stream target with its drafter, each card count its own row; none with no drafter, over four cards or
    /// beside a target without the stream block.
    ///
    /// **Mutation caught:** the row stated beside a model with no drafter, over four cards, or beside the hybrid; the
    /// pair given the one card's row, or its row stated beside another drafter than the split DFlash 2 one.
    #[test]
    fn amd_states_qwen4s_break_even_on_one_card_and_a_pair() {
        let shape = qwen38_27b();
        let mut stream = shape;
        stream.stream.stream_present = 1;
        let row = |shape, table, cards| {
            compose_pass_rules(
                Backend::Amd,
                PassFacts {
                    cards,
                    ..hybrid(shape, table)
                },
                fixed(),
            )
            .0
            .draft_break_even
        };
        assert_eq!(
            row(&stream, DrafterTable::DFlash { devices: 1 }, 1),
            Some(AMD_ONE_CARD_QWEN4_DFLASH)
        );
        assert_eq!(
            row(&stream, DrafterTable::DFlash { devices: 2 }, 2),
            Some(AMD_PAIR_QWEN4_DFLASH)
        );
        assert_ne!(AMD_PAIR_QWEN4_DFLASH, AMD_ONE_CARD_QWEN4_DFLASH);
        for (shape, table, cards) in [
            (&stream, DrafterTable::None, 1),
            (&stream, DrafterTable::None, 2),
            (&stream, DrafterTable::DFlash { devices: 2 }, 4),
            (&stream, DrafterTable::DFlashBlock, 2),
            (&stream, DrafterTable::DSpine { devices: 2 }, 2),
            (&shape, DrafterTable::DFlash { devices: 2 }, 2),
            (&shape, DrafterTable::DFlash { devices: 1 }, 1),
        ] {
            assert_eq!(row(shape, table, cards), None);
        }
    }

    /// **AMD states a break-even for NemoChonk Nano's prediction head on a pair** ([`draft_break_even`]), and beside it what a
    /// verify costs a drafted token ([`draft_verify_share`]).
    ///
    /// Without the head Nano does not draft by lookup, as every other model does.
    ///
    /// **Mutation caught:** the row stated with no drafter, over other card counts, or beside another model whose drafter
    /// runs a pass a token.
    #[test]
    fn amd_states_the_break_even_of_nanos_head_on_a_pair() {
        let shape = qwen38_27b();
        let mut nano = shape;
        nano.gdp = [1; 4];
        let row = |shape, table, cards| {
            let facts = PassFacts {
                cards,
                ..hybrid(shape, table)
            };
            let (rules, _) = compose_pass_rules(Backend::Amd, facts, fixed());
            (rules.draft_break_even, rules.draft_verify_share)
        };
        assert_eq!(
            row(&nano, DrafterTable::PassAToken, 2),
            (Some(AMD_PAIR_NANO_HEAD), 0.9)
        );
        assert!(!drafts_by_lookup(Backend::Amd, true) && drafts_by_lookup(Backend::Amd, false));
        assert!(drafts_by_lookup(Backend::Cpu, true));
        for (shape, table, cards) in [
            (&nano, DrafterTable::None, 2),
            (&nano, DrafterTable::PassAToken, 1),
            (&nano, DrafterTable::PassAToken, 4),
            (&shape, DrafterTable::PassAToken, 2),
        ] {
            assert_eq!(row(shape, table, cards), (None, 0.0));
        }
    }

    /// **A lone round of NemoChonk Nano's head has a price for each number of drafts on two R9700s, on one GB10, on a span of
    /// RTX 3090s and on the Apple GPU alone** ([`draft_rounds`]), the row rises, so a longer draft never looks
    /// free, and a verify there holds as many rows as the row prices.
    ///
    /// **Mutation caught:** the row stated with no drafter, on one R9700, on a target whose longer drafts were not served (an
    /// RTX 4090), or beside another model whose drafter runs a pass a token; an NVIDIA engine left at three.
    #[test]
    fn nanos_head_has_a_price_for_every_depth_where_it_was_served() {
        let shape = qwen38_27b();
        let mut nano = shape;
        nano.gdp = [1; 4];
        let on = |backend, shape, table, (cards, stages), capability| {
            let facts = PassFacts {
                cards,
                stages,
                ..hybrid(shape, table)
            };
            draft_rounds(backend, &facts, capability)
        };
        let row = |backend, shape, table, cards| on(backend, shape, table, (cards, 1), None);
        let table = DrafterTable::PassAToken;
        let priced = [
            (Backend::Amd, (2, 1), None),
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            (Backend::AppleGpu, (1, 1), None),
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            (Backend::Nvidia, (1, 1), Some((12, 1))),
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            (Backend::Nvidia, (1, 3), Some((8, 6))),
        ];
        for (backend, cards, capability) in priced {
            let own = on(backend, &nano, table, cards, capability).expect("it was served");
            assert!(own[0] > 0.0 && own.is_sorted(), "{own:?}");
            let rows = verify_run_rows(backend, &nano, capability);
            // (where a verify has room for them, a copy of the seat's own text has more words than any draft of the head)
            let most = match backend {
                #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
                Backend::Nvidia => tenta_backend_nvidia::plugin::nano_verify_rows(capability),
                _ => 1 + own.len(),
            };
            assert_eq!(rows, Some(most));
            assert!(most > own.len());
        }
        // the host reads an empty draft as the head's word exactly where the head ends its drafts
        let ends = |backend, shape, table, capability| {
            drafter_ends_drafts(backend, &hybrid(shape, table), capability)
        };
        assert!(ends(Backend::Amd, &nano, table, None));
        assert!(!ends(Backend::Amd, &shape, table, None));
        assert!(!ends(Backend::Amd, &nano, DrafterTable::None, None));
        assert!(!ends(Backend::Cpu, &nano, table, None));
        #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
        {
            assert!(ends(Backend::AppleGpu, &nano, table, None));
            assert!(!ends(Backend::AppleGpu, &shape, table, None));
            assert!(!ends(Backend::AppleGpu, &nano, DrafterTable::None, None));
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        for capability in [(12, 1), (8, 6), (8, 9)] {
            let own = tenta_backend_nvidia::plugin::nano_head_ends_drafts(Some(capability));
            assert_eq!(ends(Backend::Nvidia, &nano, table, Some(capability)), own);
            assert!(!ends(Backend::Nvidia, &shape, table, Some(capability)));
            assert!(!ends(
                Backend::Nvidia,
                &nano,
                DrafterTable::None,
                Some(capability)
            ));
        }
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        for (capability, stages, rows) in [
            ((8, 6), 1, 6),
            ((8, 9), 1, 4),
            ((8, 9), 3, 4),
            ((12, 1), 2, 16),
        ] {
            let capability = Some(capability);
            assert_eq!(
                on(Backend::Nvidia, &nano, table, (1, stages), capability),
                None
            );
            assert_eq!(
                verify_run_rows(Backend::Nvidia, &nano, capability),
                Some(rows)
            );
        }
        for (backend, shape, table, cards) in [
            (Backend::Amd, &nano, DrafterTable::None, 2),
            (Backend::Amd, &nano, table, 1),
            (Backend::Amd, &shape, table, 2),
            (Backend::Cpu, &nano, table, 2),
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            (Backend::AppleGpu, &nano, table, 2),
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            (Backend::AppleGpu, &nano, DrafterTable::None, 1),
            #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
            (Backend::AppleGpu, &shape, table, 1),
        ] {
            assert_eq!(row(backend, shape, table, cards), None);
        }
        for cards in [1, 2] {
            #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
            assert_eq!(row(Backend::Nvidia, &nano, table, cards), None);
            assert_eq!(row(Backend::Cpu, &nano, table, cards), None);
        }
    }

    /// **NVIDIA states the same plain DFlash table beside Gemma 4 alone** (its dense engine hosts Gemma 4's drafter) and
    /// lists the 31B's drafter first among its serving drafters of a model whole on one card, and for no model across
    /// cards.
    ///
    /// **Mutation caught:** NVIDIA's arm dropped, the table stated beside a target of one width, the drafter left out of
    /// NVIDIA's one-card list, or listed for a model across cards.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn nvidia_states_a_plain_dflash_table_beside_gemma4_only() {
        let shape = qwen38_27b();
        assert_eq!(
            dflash_block_verify_rows(Backend::Nvidia, &shape, None),
            None
        );
        let kinds = tenta_serving::plugin::ModelShapeRepr {
            kv_layout: tenta_serving::plugin::KvLayoutRepr {
                layout_present: 1,
                owning_layers: 1,
                ..tenta_serving::plugin::KvLayoutRepr::NONE
            },
            ..shape
        };
        // a card without a row of its own reads AMD's; the GB10 its own, the lone seat's 16 kept
        let amd = tenta_serving::dflash::gemma4_dflash_block_verify_rows(Some("rdna4"));
        for capability in [None, Some((8, 6)), Some((8, 9))] {
            assert_eq!(
                dflash_block_verify_rows(Backend::Nvidia, &kinds, capability),
                Some(amd),
                "{capability:?}"
            );
        }
        let gb10 = dflash_block_verify_rows(Backend::Nvidia, &kinds, Some((12, 1)))
            .expect("the GB10's row");
        assert_eq!(gb10, [16, 16, 0, 5, 0, 0, 0, 8]);
        assert_ne!(gb10, amd);
        assert!(
            serving_drafters(Backend::Nvidia, &[], DrafterPlace::OneCard)
                .first()
                .is_some_and(|id| *id == tenta_serving::dflash::SERVING_GEMMA4_DFLASH)
        );
        // a span by layers or a member attaches none (one card and a tensor group are `true` above)
        assert!(
            !serving_drafters(Backend::Nvidia, &[], DrafterPlace::Elsewhere)
                .contains(&tenta_serving::dflash::SERVING_GEMMA4_DFLASH)
        );
        // the 12B's drafter is NVIDIA's and AMD's, on one card and on a tensor group (ADR-0016 amendment of 2026-12-16)
        assert!(
            serving_drafters(Backend::Nvidia, &[], DrafterPlace::OneCard)
                .contains(&tenta_serving::dflash::SERVING_GEMMA4_12B_DFLASH)
        );
        for hosted in [DrafterPlace::TensorGroup, DrafterPlace::OneCard] {
            assert!(
                serving_drafters(Backend::Amd, &[], hosted)
                    .contains(&tenta_serving::dflash::SERVING_GEMMA4_12B_DFLASH)
            );
        }
        // ... and a measured row keeps it out of a default start (`DRAFTERS_WRITTEN_ONLY`): the unwritten list is the
        // written one less it, in order, one list for the process; a list without such a drafter is itself
        let twelve = tenta_serving::dflash::SERVING_GEMMA4_12B_DFLASH;
        assert!(drafter_written_only(Backend::Nvidia, twelve));
        assert!(!drafter_written_only(Backend::Amd, twelve));
        assert!(!drafter_written_only(
            Backend::Nvidia,
            tenta_serving::dflash::SERVING_GEMMA4_DFLASH
        ));
        for place in [DrafterPlace::OneCard, DrafterPlace::TensorGroup] {
            let written = serving_drafters(Backend::Nvidia, &[], place);
            let unwritten = unwritten_serving_drafters(Backend::Nvidia, written);
            let expected: Vec<&str> = written.iter().copied().filter(|id| *id != twelve).collect();
            assert_eq!(unwritten, &expected[..]);
            assert!(std::ptr::eq(
                unwritten,
                unwritten_serving_drafters(Backend::Nvidia, written)
            ));
        }
        let amd = serving_drafters(Backend::Amd, &[], DrafterPlace::OneCard);
        assert!(std::ptr::eq(
            unwritten_serving_drafters(Backend::Amd, amd),
            amd
        ));
        // the `Stream` engine's Qwen4 drafter is listed on one card alone too (TF-P02-140)
        assert!(
            serving_drafters(Backend::Nvidia, &[], DrafterPlace::OneCard)
                .contains(&tenta_serving::dflash::SERVING_QWEN4_DFLASH)
        );
        assert!(
            !serving_drafters(Backend::Nvidia, &[], DrafterPlace::Elsewhere)
                .contains(&tenta_serving::dflash::SERVING_QWEN4_DFLASH)
        );
        // AMD lists Gemma 4's drafter whatever the composition (its own test pins Qwen4's, TF-P02-140)
        for hosted in [
            DrafterPlace::Elsewhere,
            DrafterPlace::TensorGroup,
            DrafterPlace::OneCard,
        ] {
            assert!(
                serving_drafters(Backend::Amd, &[], hosted)
                    .contains(&tenta_serving::dflash::SERVING_GEMMA4_DFLASH)
            );
        }
    }

    /// **The Apple GPU mixes the listed layouts alone**: any other model is refused by name with a drafter or without,
    /// every listed layout runs the 512-row pass its row was measured on and cuts at the matrix units' tile, and two
    /// models of which one is not listed mix nothing. The DSpine table is its own sweep's and its round cost the verify
    /// part of `apple_dspine::pass_cost`, no DFlash table and no round cost beside a DFlash drafter.
    ///
    /// **Mutation.** Answer the first model's row whatever the others are: the pair mixes, and this fails.
    #[cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn the_apple_gpu_mixes_its_listed_layouts_alone() {
        for (layout, piece) in super::APPLE_MIXED_ROUNDS {
            assert!(super::APPLE_512_PASS_TESTED.contains(layout));
            assert!(piece.tile == 64 && piece.least > piece.tile);
            let listed = tenta_serving::ModelClass {
                layout: *layout,
                ..super::release_classes::BIELIK_7B
            };
            let other = super::release_classes::BIELIK_7B;
            assert_eq!(super::apple_mixed_piece(&[listed]), Some(*piece));
            assert_eq!(super::apple_mixed_piece(&[listed, other]), None);
            assert_eq!(super::apple_mixed_piece(&[other]), None);
        }
        assert_eq!(super::apple_mixed_piece(&[]), None);
        let shape = qwen38_27b();
        let (rules, line) = compose_pass_rules(
            Backend::AppleGpu,
            hybrid(&shape, DrafterTable::DSpine { devices: 1 }),
            fixed(),
        );
        let (undrafted, undrafted_line) = compose_pass_rules(
            Backend::AppleGpu,
            hybrid(&shape, DrafterTable::None),
            fixed(),
        );
        for (mixed, line) in [(rules.mixed, line), (undrafted.mixed, undrafted_line)] {
            assert_eq!(mixed, None);
            assert!(
                line.starts_with("mixed_rounds=off reason=\"no measured row for this model"),
                "{line}"
            );
        }
        assert_eq!(
            rules.drafter_verify_rows,
            Some(apple_dspine::dspine_verify_rows())
        );
        assert_eq!(
            rules.pass_cost.and_then(|row| row.verify),
            Some(tenta_serving::execute::PassCost {
                base_per_k: 0.0013,
                row: 0.0066,
                row_per_k: 0.00139,
            })
        );
        let (dflash, _) = compose_pass_rules(
            Backend::AppleGpu,
            hybrid(&shape, DrafterTable::DFlash { devices: 1 }),
            fixed(),
        );
        assert_eq!(dflash.drafter_verify_rows, None);
        assert_eq!(
            dflash.pass_cost, None,
            "a DFlash drafter reads no round cost"
        );
        // Muse Glimmer's drafter reads its lone request's width and no cost: a line over the rows holds no step
        let muse = apple_dspine::muse_glimmer_30b_shape();
        let (muse, _) = compose_pass_rules(
            Backend::AppleGpu,
            hybrid(&muse, DrafterTable::DFlash { devices: 1 }),
            fixed(),
        );
        assert_eq!(muse.drafter_verify_rows, Some([8, 0, 0, 0, 0, 0, 0, 0]));
        assert_eq!(muse.pass_cost, None);
        // a plain DFlash drafter reads the Apple GPU's table only beside a target of layer kinds (Gemma 4)
        let (plain, _) = compose_pass_rules(
            Backend::AppleGpu,
            hybrid(&shape, DrafterTable::DFlashBlock),
            fixed(),
        );
        assert_eq!(plain.drafter_verify_rows, None);
        let kinds = tenta_serving::plugin::ModelShapeRepr {
            kv_layout: tenta_serving::plugin::KvLayoutRepr {
                layout_present: 1,
                owning_layers: 1,
                ..tenta_serving::plugin::KvLayoutRepr::NONE
            },
            ..shape
        };
        let (gemma, _) = compose_pass_rules(
            Backend::AppleGpu,
            hybrid(&kinds, DrafterTable::DFlashBlock),
            fixed(),
        );
        assert_eq!(
            gemma.drafter_verify_rows,
            Some(apple_dspine::dflash_block_verify_rows())
        );
        assert_eq!(gemma.pass_cost, None);
    }

    /// **NVIDIA's one-card dense Gemma 4 BF16 intermediate activation road mixes on the GB10** (ADR-0050 amendment of
    /// 2026-12-13, proven bit-invariant for mixed riders in `gemma4_step::the_bf16_activations_road_is_bit_invariant`);
    /// a hybrid model, a card outside `NVIDIA_DENSE_MIXED_PROVEN`, a multi-card group, or another backend never mixes on
    /// `prompt_bf16`.
    ///
    /// **Mutation caught:** `prompt_bf16` turning `mixed_rounds` off on GB10 Gemma 4 31B, or turning it on for a hybrid
    /// model or another backend.
    #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
    #[test]
    fn nvidia_dense_bf16_activations_road_mixes_on_gb10_only() {
        let mut windowed_mask = 0_u64;
        for layer in 0..60_u32 {
            if (layer + 1) % 6 != 0 {
                windowed_mask |= 1_u64 << layer;
            }
        }
        let shape = tenta_serving::plugin::ModelShapeRepr {
            struct_size: std::mem::size_of::<tenta_serving::plugin::ModelShapeRepr>(),
            layers: 60,
            hidden: 5376,
            feed_forward: 21_504,
            query_heads: 32,
            kv_heads: 16,
            head_dim: 512,
            kv_elements: 16 * 512,
            rotary_dim: 512,
            rope_base_bits: 1_000_000.0_f32.to_bits(),
            epsilon_bits: 1.0e-6_f32.to_bits(),
            context: 262_144,
            vocabulary: 262_144,
            recurrence_present: 0,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            kv_layout: {
                let mut layout = tenta_serving::plugin::KvLayoutRepr::NONE;
                layout.layout_present = 1;
                layout.owning_layers = 60;
                layout.windowed_layers = [windowed_mask, 0, 0, 0];
                layout.windowed.kv_elements = 16 * 256;
                layout.windowed.head_dim = 256;
                layout.windowed.rotated_pairs = 128;
                layout.windowed.window = 1024;
                layout.full.kv_elements = 4 * 512;
                layout.full.head_dim = 512;
                layout.full.rotated_pairs = 256;
                layout.full.window = 0;
                layout
            },
            moe: tenta_serving::plugin::MoeShapeRepr::NONE,
            stream: tenta_serving::plugin::StreamShapeRepr::NONE,
            suppressed: tenta_serving::plugin::SuppressedTokensRepr::NONE,
        };
        let figures = |capability: (u32, u32), pass_rows: usize| DeviceFigures {
            pass_rows,
            prefill_call_rows: 1024,
            pass_rule: "pass_rule=one-chunk-a-call-dense".to_owned(),
            compute_capability: Some(capability),
        };
        let bf16 = crate::precision::ServedMixedPlan {
            exact_compute: false,
            prompt_bf16: true,
            kv_cache: "f16",
            offered_word: 0,
        };
        let (mixed, line) = compose_pass_rules(
            Backend::Nvidia,
            PassFacts {
                seats_rewind: true,
                plan: bf16,
                ..hybrid(&shape, DrafterTable::None)
            },
            figures((12, 1), 1088),
        );
        assert_eq!(
            mixed.mixed,
            Some(tenta_serving::concurrent::MixedRounds {
                pass_rows: 1088,
                piece: Some(GB10_DENSE_PIECE),
            }),
            "{line}"
        );
        assert!(line.starts_with("mixed_rounds=on "), "{line}");
        // hybrid model with prompt_bf16 stays off
        let qwen = qwen38_27b();
        let (hyb, hyb_line) = compose_pass_rules(
            Backend::Nvidia,
            PassFacts {
                plan: bf16,
                ..hybrid(&qwen, DrafterTable::None)
            },
            figures((8, 6), 1024),
        );
        assert_eq!(hyb.mixed, None, "{hyb_line}");
        // sm_86 dense Gemma 4 with prompt_bf16 stays off (not in NVIDIA_DENSE_MIXED_PROVEN)
        let (other_card, other_line) = compose_pass_rules(
            Backend::Nvidia,
            PassFacts {
                seats_rewind: true,
                plan: bf16,
                ..hybrid(&shape, DrafterTable::None)
            },
            figures((8, 6), 1088),
        );
        assert_eq!(other_card.mixed, None, "{other_line}");
    }
}

/// **The classes of the releases the tests name** (ADR-0070), as `ModelClass::read` answers their files
/// (`every_former_release_recognises_to_its_identitys_kind_and_heads` prints each); a layout no test of this machine
/// reads is zero.
#[cfg(test)]
pub(crate) mod release_classes {
    use super::{GROUP_SPAN_ROWS, a_group_is_the_default, layout};
    use tenta_serving::{
        ActivationFormat::{Mxfp4Block32, Working},
        ModelClass,
        ModelFamily::{Gemma4Text, LlamaBidirectional, LlamaDense, Qwen3Dense, Qwen35Hybrid},
        QuantizationType::{self, Mxfp4, Nvfp4, Q4_0, Q4K, Q5K, Q6K, Q8_0},
        ResidentProfileKind as K,
    };

    /// The vocabulary of every Qwen 3.5, 3.6 and 3.8 file.
    const QWEN: [u8; 32] =
        layout("61f08feeb12a0a6f8ce0bb64db4b9a872cc65a2b3a4cb79c60975d60399b0b12");

    const fn class(
        family: tenta_serving::ModelFamily,
        kind: K,
        bulk: QuantizationType,
        (decoder_layers, hidden): (usize, usize),
        layout: [u8; 32],
    ) -> ModelClass {
        ModelClass {
            release_cache_fp8: false,
            suppresses: false,
            family,
            kind,
            bulk,
            affine_bits: 0,
            affine_group: 0,
            activation: Working,
            decoder_layers,
            hidden,
            predicts: false,
            layout,
            vocabulary: [0; 32],
            class_prompt_computed: false,
        }
    }

    /// Four RTX 3090s run Nano's MXFP4 release as a tensor group where nothing is written, and nothing else does: neither other
    /// cards or files, nor the release beside a vision tower or a fine-tune of it that names suppressed tokens.
    #[test]
    fn a_group_is_the_default_where_its_row_says_so() {
        let nano = class(
            tenta_serving::ModelFamily::NemoChonkNano,
            K::NemoChonkNano,
            Mxfp4,
            (40, 3072),
            [0; 32],
        );
        let cards = |target: &str, count| vec![target.to_owned(); count];
        let asked = |backend, targets: Vec<String>, class: &ModelClass| {
            a_group_is_the_default(GROUP_SPAN_ROWS, backend, &targets, class, false)
        };
        assert!(asked("nvidia", cards("sm_86", 4), &nano));
        let four = cards("sm_86", 4);
        assert!(!a_group_is_the_default(
            GROUP_SPAN_ROWS,
            "nvidia",
            &four,
            &nano,
            true
        ));
        let masked = ModelClass {
            suppresses: true,
            ..nano
        };
        assert!(!asked("nvidia", four, &masked));
        assert!(!asked("nvidia", cards("sm_86", 3), &nano));
        assert!(!asked("nvidia", cards("sm_86", 2), &nano));
        assert!(!asked("nvidia", cards("sm_89", 4), &nano));
        assert!(!asked("amd", cards("sm_86", 4), &nano));
        let mut mixed = cards("sm_86", 3);
        mixed.push("sm_89".to_owned());
        assert!(!asked("nvidia", mixed, &nano));
        let other = ModelClass { bulk: Q4K, ..nano };
        assert!(!asked("nvidia", cards("sm_86", 4), &other));
        let other = ModelClass {
            family: tenta_serving::ModelFamily::Qwen4Exp,
            ..nano
        };
        assert!(!asked("nvidia", cards("sm_86", 4), &other));
        #[cfg(all(feature = "nvidia", any(target_os = "linux", target_os = "windows")))]
        assert!(!super::spans_as_a_group(
            super::Backend::Nvidia,
            &[0, 1, 2, 3],
            std::path::Path::new("no-such-file.gguf"),
            false,
        ));
    }

    const fn qwen(
        kind: K,
        bulk: QuantizationType,
        shape: (usize, usize),
        digest: &str,
    ) -> ModelClass {
        ModelClass {
            vocabulary: QWEN,
            ..class(Qwen35Hybrid, kind, bulk, shape, layout(digest))
        }
    }

    pub(crate) const BIELIK_7B: ModelClass = ModelClass {
        vocabulary: layout("81a19905d6b04a04b7bf1f4d163bcbb705929fb2cf95dc21e84573fd90289d96"),
        ..class(
            LlamaDense,
            K::DenseNative,
            Q4K,
            (40, 4096),
            layout("247edd5858432682ce1457535cd055b2e073ccb5b1ab61f09ce74dabdde33e2e"),
        )
    };
    pub(crate) const BIELIK_11B: ModelClass = ModelClass {
        vocabulary: layout("669b6a6a9bf9fcec5fb94f73cd45f3fcdec6b2929dfdf32840266300f0daa24a"),
        ..class(
            LlamaDense,
            K::DenseNative,
            Q4K,
            (50, 4096),
            layout("87598b7bb1f11706fad122e694cec1ca54ef8031db976e525f4296a9e1b66884"),
        )
    };
    pub(crate) const QWEN35_08B: ModelClass = qwen(
        K::Qwen35Hybrid,
        Q6K,
        (24, 1024),
        "2b0331a0db2429436b05c01075d16e213a004b7034b2bd3706e9ae55062d2230",
    );
    pub(crate) const QWEN35_4B: ModelClass = qwen(
        K::Qwen35Hybrid,
        Q4K,
        (32, 2560),
        "6e0b6b4a97056ab4e55b210af3bb9900c3a2e504a2ca94c2b7128ac9c4a39a8a",
    );
    pub(crate) const QWEN38_MIXED: ModelClass = qwen(
        K::Qwen38Mixed,
        Q4K,
        (64, 5120),
        "c19b63f663213d5ab4265065ed4636b8867377b3dc1f5002659e36937aa53029",
    );
    pub(crate) const QWEN38_STOCK: ModelClass = ModelClass {
        predicts: true,
        ..qwen(
            K::Qwen35Hybrid,
            Q4K,
            (64, 5120),
            "4618bc753558c311fde1293c5b66fd56c23f0deff10e9879cd1286d7bd0bdef7",
        )
    };
    pub(crate) const QWEN38_MXFP4: ModelClass = ModelClass {
        activation: Mxfp4Block32,
        ..qwen(
            K::Qwen38Mxfp4,
            Mxfp4,
            (64, 5120),
            "4cca87c8b6af976ed8de2f78eca53cd14f6b994a81ea83ad37c051547c70d4ec",
        )
    };
    pub(crate) const QWEN36_NVFP4: ModelClass = ModelClass {
        predicts: true,
        ..qwen(
            K::Qwen36Nvfp4Mixed,
            Nvfp4,
            (64, 5120),
            "b2b7f65eb7dae32d2feaa128dad0bc54043ddd9b816c594d55f020a904c14bfd",
        )
    };
    pub(crate) const GEMMA4_E2B: ModelClass = class(
        Gemma4Text,
        K::Gemma4Text,
        Q6K,
        (35, 1536),
        layout("11310876d0e842cd5abd809850d9104b17516a7608e7f0d504f52913dac1260d"),
    );
    pub(crate) const GEMMA4_31B_Q40: ModelClass = class(
        Gemma4Text,
        K::Gemma4Text,
        Q4_0,
        (60, 5376),
        layout("fbdf69e330c38c14f6e963bdcff54bc8bd2a8356e0f7d5f435f28708fd5b5832"),
    );
    pub(crate) const JINA_V5_SMALL: ModelClass = class(
        Qwen3Dense,
        K::Qwen3Dense,
        Q5K,
        (28, 1024),
        layout("22c809cbbb7f6c191b57211c623c2c48f4efb0e8748a438d2cbb57d8b2ba2889"),
    );
    pub(crate) const QWEN3_RERANKER_06B_Q8: ModelClass =
        class(Qwen3Dense, K::Qwen3Dense, Q8_0, (28, 1024), [0; 32]);
    pub(crate) const QWEN3_RERANKER_4B_Q8: ModelClass =
        class(Qwen3Dense, K::Qwen3Dense, Q8_0, (36, 2560), [0; 32]);
    pub(crate) const NEMOTRON_EMBED: ModelClass = class(
        LlamaBidirectional,
        K::LlamaBidirectional,
        Q8_0,
        (16, 2048),
        layout("80bb9bfe0b6c51b7adb046901abb88903b77c82fc1419fc8326e8602cb1da3f7"),
    );

    /// **What a file of `class` naming `names` says of itself for a drafter** (no declared base model).
    pub(crate) fn draft_target(
        class: ModelClass,
        names: &[&str],
    ) -> tenta_serving::dflash::DraftTarget {
        tenta_serving::dflash::DraftTarget {
            architecture: class.family.architecture().to_owned(),
            vocabulary: class.vocabulary,
            class: class.draft_class(),
            predicts: class.predicts,
            lineage: tenta_serving::Lineage {
                base_models: Vec::new(),
                names: names.iter().map(|name| (*name).to_owned()).collect(),
            },
        }
    }

    /// The frozen releases' drafter views, as their headers read.
    pub(crate) fn mixed_target() -> tenta_serving::dflash::DraftTarget {
        draft_target(QWEN38_MIXED, &["Qwen3.8-27B"])
    }
    pub(crate) fn mxfp4_target() -> tenta_serving::dflash::DraftTarget {
        draft_target(QWEN38_MXFP4, &["Qwen3.8-27B"])
    }
    pub(crate) fn stock_target() -> tenta_serving::dflash::DraftTarget {
        draft_target(QWEN38_STOCK, &["Qwen_Qwen3.8 27B", "Qwen_Qwen3.8"])
    }
    pub(crate) fn bielik_7b_target() -> tenta_serving::dflash::DraftTarget {
        draft_target(
            BIELIK_7B,
            &[
                "minitron-Bielik-7B-v3.0-Instruct",
                "minitron-Bielik-7B-v3.0",
            ],
        )
    }

    /// **A span's stage costs are a row's of its backend, target and engine** (`SPAN_STAGE_COSTS`): NVIDIA's routed stream
    /// on sm_86 has one, the first stage paying its embedding beside its layers, and NemoChonk Nano its own, whose experts'
    /// weights cost too; another target, another backend or a shape of neither engine has none (the pool's split).
    /// **Mutation caught:** the target or the engine left out of the key.
    #[test]
    fn a_spans_stage_costs_are_its_backend_target_and_engines_row() {
        use super::{SPAN_STAGE_COSTS as ROWS, span_costs_in as costs};
        let mut stream = super::drafter_sizing_tests::qwen4_35b_a3b();
        stream.stream.stream_present = 1;
        let row = costs("nvidia", "sm86", &stream, ROWS).expect("the 3090's row");
        assert!(row.first > 0 && row.cached > row.recurrent && row.recurrent > 0);
        assert_eq!(row.extra(0, 4), row.first);
        assert_eq!(row.extra(3, 4), row.last);
        assert!(costs("nvidia", "sm121a", &stream, ROWS).is_none());
        assert!(costs("amd", "sm86", &stream, ROWS).is_none());
        let plain = super::drafter_sizing_tests::qwen38_27b();
        assert!(costs("nvidia", "sm86", &plain, ROWS).is_none());
        let mut nano = plain;
        nano.gdp = [1; 4];
        let own = costs("nvidia", "sm86", &nano, ROWS).expect("the 3090's row of Nano");
        assert!(own != row && own.per_gib > 0 && own.cached > own.recurrent);
        assert!(costs("nvidia", "sm121a", &nano, ROWS).is_none());
    }

    /// **A release's declared FP8 cache is a listed row's default alone** (ADR-0050 amendment of 2026-12-16,
    /// [`super::release_cache_listed_in`]): NVIDIA's sm_121a takes it for Gemma 4, not for the hybrid Qwen release (whose
    /// NVFP4 file declares the cache too), not on another target or backend, and not for a model set holding one model no
    /// row lists, or none; AMD and the CPU read no target and take none.
    ///
    /// **Mutation.** Match a row by its backend alone, or by any model of the set: this fails.
    #[test]
    fn a_releases_declared_cache_is_taken_where_a_row_lists_the_model() {
        use super::release_classes::{GEMMA4_31B_Q40 as GEMMA, QWEN36_NVFP4 as QWEN};
        use super::{RELEASE_CACHE_ROWS as ROWS, release_cache_listed_in as listed};
        assert!(listed("nvidia", "sm121a", &[GEMMA], ROWS));
        assert!(listed("nvidia", "sm121a", &[GEMMA, GEMMA], ROWS));
        assert!(!listed("nvidia", "sm121a", &[QWEN], ROWS));
        assert!(!listed("nvidia", "sm121a", &[GEMMA, QWEN], ROWS));
        assert!(!listed("nvidia", "sm121a", &[], ROWS));
        assert!(!listed("nvidia", "sm86", &[GEMMA], ROWS));
        assert!(!listed("amd", "sm121a", &[GEMMA], ROWS));
        assert!(!super::Backend::Amd.takes_a_releases_declared_cache(&[GEMMA]));
        assert!(!super::Backend::Cpu.takes_a_releases_declared_cache(&[GEMMA]));
    }

    /// **The `Q8_0` copy's table names a release by backend, target and whole layout** ([`super::weight_copy_scope_in`]):
    /// the NVFP4 31B's row on NVIDIA's sm_121a answers its scope; another target, another backend, another layout, or a
    /// load of two classes one of which has no row answer none, and two rows' scopes meet.
    ///
    /// **Mutation.** Match a row by its backend alone, or answer the first class's scope: this fails.
    #[test]
    fn the_weight_copy_is_named_by_backend_target_and_layout() {
        use super::{WEIGHT_COPY_ROWS, WeightCopyRow, weight_copy_listed_in, weight_copy_scope_in};
        use tenta_serving::plugin::precision_role::{WEIGHT_COPY_HEAD, WEIGHT_COPY_LAYER_MATRICES};
        let row = WEIGHT_COPY_ROWS[0];
        let release = tenta_serving::ModelClass {
            layout: row.layout,
            ..super::release_classes::BIELIK_7B
        };
        let other = super::release_classes::BIELIK_7B;
        let at = |backend, target, classes: &[tenta_serving::ModelClass]| {
            weight_copy_scope_in(backend, target, classes, WEIGHT_COPY_ROWS)
        };
        assert_eq!(at("nvidia", "sm121a", &[release]), Some(WEIGHT_COPY_HEAD));
        assert_eq!(at("nvidia", "sm86", &[release]), None);
        assert_eq!(at("amd", "sm121a", &[release]), None);
        assert_eq!(at("nvidia", "sm121a", &[other]), None);
        assert_eq!(at("nvidia", "sm121a", &[release, other]), None);
        let both = WeightCopyRow {
            scope: WEIGHT_COPY_HEAD | WEIGHT_COPY_LAYER_MATRICES,
            ..row
        };
        let head_only = [
            both,
            WeightCopyRow {
                layout: other.layout,
                scope: WEIGHT_COPY_HEAD,
                ..row
            },
        ];
        assert_eq!(
            weight_copy_scope_in("nvidia", "sm121a", &[release, other], &head_only),
            Some(WEIGHT_COPY_HEAD)
        );
        // the operator's `q8-copy` is computed on a listed backend and target, whatever layout
        assert!(weight_copy_listed_in("nvidia", "sm121a", WEIGHT_COPY_ROWS));
        assert!(!weight_copy_listed_in("nvidia", "sm86", WEIGHT_COPY_ROWS));
        assert!(!weight_copy_listed_in("amd", "sm121a", WEIGHT_COPY_ROWS));
    }
}
