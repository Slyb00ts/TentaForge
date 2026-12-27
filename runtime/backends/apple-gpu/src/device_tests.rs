// =============================================================================
// File: device_tests.rs
// Description: Tests on the Metal device: identity, ledger, refusals and kernels against the reference.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu -- --include-ignored
// =============================================================================
//! Tolerances follow the operands, not the output: a reordered `f32` sum of `n` terms differs from
//! the sequential reference by at most about `2 n u` times the sum of the terms' magnitudes, with
//! `u` the unit roundoff. Each bound below says which magnitude it is taken against.

use std::sync::{Mutex, MutexGuard, PoisonError};

use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, K_QUANT_ELEMENTS, NumericRegistry,
    Q4_K_BLOCK_BYTES, RegisteredSemanticRef, ScalarByteOrder, decode_block, fp16_to_f32,
    standard_alias,
};
use tenta_reference::qwen::{
    attend, conv_step, delta_net_step, l2_norm, rotate_head, sigmoid, silu, softplus,
};
use tenta_reference::{
    FillU32Case, gated_silu, q4_k_row_dot, q5_k_row_dot, q6_k_row_dot, q8_0_row_dot, residual_add,
    rms_norm, rotary_interleaved,
};

use crate::device::{
    MINIMUM_APPLE_FAMILY, MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline,
};
use crate::error::MetalError;
use crate::kernels::{KernelSet, STEP_ORDER_GROUPS};
use crate::shape::{
    AppendShape, AttentionShape, BlockFormat, ConvShape, DeltaShape, ElementwiseShape, GatherShape,
    GemmShape, GemvShape, L2NormShape, PickRecord, PickShape, PreworkShape, RmsNormShape,
    RotaryPairing, RotaryShape, SampleShape,
};
use crate::test_support::{round_half, run_product};

const UNIT_ROUNDOFF: f32 = f32::EPSILON / 2.0;

/// The numeric registry's storage profile of each block format, which the reference decodes
/// through. One per thread: the registry is built once, not per row.
struct BlockReference {
    registry: NumericRegistry,
    q4_k: RegisteredSemanticRef,
    q5_k: RegisteredSemanticRef,
    q6_k: RegisteredSemanticRef,
    q8_0: RegisteredSemanticRef,
}

impl BlockReference {
    fn new() -> Self {
        let registry = NumericRegistry::with_standard_formats().expect("the standard formats");
        let storage = |alias: &str| {
            let id = standard_alias(&registry, alias).expect("a standard alias");
            RegisteredSemanticRef::of(registry.resolve(&id).expect("registered"))
                .expect("a storage reference")
        };
        Self {
            q4_k: storage("gguf-q4-k"),
            q5_k: storage("gguf-q5-k"),
            q6_k: storage("gguf-q6-k"),
            q8_0: storage("gguf-q8-0"),
            registry,
        }
    }

    fn storage(&self, format: BlockFormat) -> &RegisteredSemanticRef {
        match format {
            BlockFormat::Q4K => &self.q4_k,
            BlockFormat::Q5K => &self.q5_k,
            BlockFormat::Q6K => &self.q6_k,
            BlockFormat::Q80 => &self.q8_0,
            BlockFormat::Q8Step => unreachable!("the resident Q8 step is held to Q8_0 by layout"),
            BlockFormat::Affine(_)
            | BlockFormat::Bf16
            | BlockFormat::Mxfp4
            | BlockFormat::Nvfp4
            | BlockFormat::Q40
            | BlockFormat::F16 => {
                unreachable!("resident tests use independently packed residents")
            }
        }
    }
}

thread_local! {
    static BLOCK_REFERENCE: BlockReference = BlockReference::new();
}

/// A budget no test reaches: the reference counts decode work, and the tests bound their inputs.
fn unbounded_budget() -> BlockDecodeBudget {
    BlockDecodeBudget::new(BlockDecodeLimits {
        blocks: u64::MAX,
        input_bytes: u64::MAX,
        output_elements: u64::MAX,
    })
}

/// `tenta_reference`'s row dot product of one quantized row and one input.
fn reference_row_dot(
    format: BlockFormat,
    row: &[u8],
    input: &[f32],
) -> Result<f32, tenta_reference::ReferenceError> {
    BLOCK_REFERENCE.with(|reference| {
        let dot = match format {
            BlockFormat::Q4K => q4_k_row_dot,
            BlockFormat::Q5K => q5_k_row_dot,
            BlockFormat::Q6K => q6_k_row_dot,
            BlockFormat::Q80 => q8_0_row_dot,
            BlockFormat::Q8Step => unreachable!("the resident Q8 step is held to Q8_0 by layout"),
            BlockFormat::Affine(_)
            | BlockFormat::Bf16
            | BlockFormat::Mxfp4
            | BlockFormat::Nvfp4
            | BlockFormat::Q40
            | BlockFormat::F16 => {
                unreachable!("resident tests use an independent F64 dot product")
            }
        };
        dot(
            &reference.registry,
            reference.storage(format),
            &mut unbounded_budget(),
            row,
            input,
        )
    })
}

/// Every test opens the same system device, and its allocation counter counts the whole process,
/// so a test reading it would see another test's buffers. One test at a time holds the device.
pub(crate) static DEVICE: Mutex<()> = Mutex::new(());

pub(crate) struct Opened {
    _turn: MutexGuard<'static, ()>,
    pub(crate) device: MetalDevice,
    pub(crate) kernels: KernelSet,
}

pub(crate) fn open() -> Option<Opened> {
    let turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("the Mac has a supported Metal device");
    let kernels = match KernelSet::compile(&device) {
        Ok(kernels) => kernels,
        Err(error @ MetalError::MatrixUnitSelfTest { .. }) => {
            eprintln!(
                "\n!!!!!! SKIPPED, NOT PASSED: {error}\n!!!!!! (every test that opens the device is skipped on a device the self-test refuses)\n"
            );
            return None;
        }
        Err(error) => panic!("the kernel source compiles: {error:?}"),
    };
    Some(Opened {
        _turn: turn,
        device,
        kernels,
    })
}

/// Opens the device, or returns from the test, loudly, when the open-time self-test refused it.
macro_rules! open {
    () => {
        match open() {
            Some(opened) => opened,
            None => return,
        }
    };
}

/// xorshift64*: deterministic test data with no dependency.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in `[-1, 1)`.
    fn signed_unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    fn bytes(&mut self, output: &mut [u8]) {
        for byte in output {
            *byte = self.next() as u8;
        }
    }

    /// A positive normal fp16 between 2^-7 and 2^-3, like the scales of real Q4_K blocks.
    fn scale_half(&mut self) -> [u8; 2] {
        let exponent = 8 + self.next() % 5;
        let mantissa = self.next() % 1024;
        ((exponent << 10 | mantissa) as u16).to_le_bytes()
    }
}

/// A dispatch of a program the test wrote. Every program a test passes here writes one word of a
/// `Write` buffer of at least one word, or is refused before encoding.
pub(crate) fn unchecked<'a>(
    pipeline: &'a MetalPipeline,
    bindings: Vec<MetalBinding<'a>>,
    threadgroups: [usize; 3],
    threads_per_threadgroup: [usize; 3],
) -> MetalDispatch<'a> {
    #[allow(unsafe_code)]
    // SAFETY: see above; the refused dispatches never reach the device.
    unsafe {
        MetalDispatch::unchecked(pipeline, bindings, threadgroups, threads_per_threadgroup)
    }
}

pub(crate) fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn read_f32s(buffer: &MetalBuffer) -> Vec<f32> {
    buffer
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

pub(crate) fn filled(device: &MetalDevice, bytes: &[u8]) -> MetalBuffer {
    let mut buffer = device.allocate(bytes.len()).expect("a test buffer");
    buffer.write(bytes).expect("same length");
    buffer
}

#[test]
#[ignore = "opens the Metal device"]
fn the_identity_is_read_from_the_device() {
    let Opened { device, .. } = &open!();
    let identity = device.identity();
    assert!(!identity.name.is_empty(), "the device names itself");
    assert_ne!(
        identity.registry_id, 0,
        "a registered device has a registry ID"
    );
    assert!(
        identity
            .apple_family
            .is_some_and(|family| family >= MINIMUM_APPLE_FAMILY),
        "{identity:?}"
    );
    assert!(
        identity.unified_memory,
        "Apple silicon shares one memory: {identity:?}"
    );
    assert!(identity.recommended_working_set_bytes > 0);
    assert!(identity.max_buffer_bytes >= 256 << 20);
    assert!(identity.max_threadgroup_memory_bytes >= 32 << 10);
}

/// **Every buffer is an account's of the device's one ledger** (ADR-0069 step 2a): a buffer moves the class it is held
/// as by the pages the device took for it and no other class, a buffer a `Pool` account holds moves none, the classes
/// and the pooled buffers together are every buffer of the device, and a dropped buffer gives its class back.
#[test]
#[ignore = "opens the Metal device"]
fn a_buffer_is_held_by_the_class_it_is_allocated_as() {
    use crate::device::HeldAs;
    // the device's turn: its buffers move the device's own counter, which other tests read before and after
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    // a ledger of the test's own: the process's other tests allocate on the device's shared one meanwhile
    let device = &MetalDevice::open_default().expect("the device").alone();
    let sum = |classes: (u64, u64, u64, u64)| classes.0 + classes.1 + classes.2 + classes.3;
    let (classes_before, totals_before) = (device.class_backed(), device.ledger());
    assert_eq!(
        sum(classes_before),
        (totals_before.allocated_bytes - totals_before.pooled_bytes) as u64,
        "the classes hold every buffer no pool account holds"
    );
    let mut held = Vec::new();
    for (index, holding) in [
        HeldAs::Weights,
        HeldAs::Fixed,
        HeldAs::Graph,
        HeldAs::Ordinary,
        HeldAs::Pooled,
    ]
    .into_iter()
    .enumerate()
    {
        let (was, pooled_was) = (device.class_backed(), device.ledger().pooled_bytes);
        let buffer = device
            .allocate_as(holding, (index + 1) * 20_000 + 1)
            .expect("a small allocation");
        let taken = buffer.allocated_bytes() as u64;
        let now = device.class_backed();
        let moved = (now.0 - was.0, now.1 - was.1, now.2 - was.2, now.3 - was.3);
        let expected = match holding {
            HeldAs::Weights => (taken, 0, 0, 0),
            HeldAs::Fixed => (0, taken, 0, 0),
            HeldAs::Graph => (0, 0, taken, 0),
            HeldAs::Ordinary => (0, 0, 0, taken),
            HeldAs::Pooled => (0, 0, 0, 0),
        };
        assert_eq!(moved, expected, "{holding:?}");
        assert_eq!(
            (device.ledger().pooled_bytes - pooled_was) as u64,
            if holding == HeldAs::Pooled { taken } else { 0 },
            "{holding:?}"
        );
        held.push(buffer);
    }
    let totals = device.ledger();
    assert_eq!(
        sum(device.class_backed()),
        (totals.allocated_bytes - totals.pooled_bytes) as u64
    );
    // the plain allocation is the fixed class's
    let was = device.class_backed();
    let plain = device.allocate(4096).expect("a small allocation");
    assert_eq!(
        device.class_backed().1 - was.1,
        plain.allocated_bytes() as u64
    );
    drop(plain);
    drop(held);
    assert_eq!(
        device.class_backed(),
        classes_before,
        "a dropped buffer gives its class back"
    );
    assert_eq!(device.ledger(), totals_before);
}

/// **Every request of the device's ledger is held to the device's room before anything is made** (ADR-0069 step 2a,
/// `RoomRule::BeforeMap`: macOS compresses and swaps instead of refusing, so a buffer that was made proves nothing).
/// With the device's free figure stated: a promise nothing backs comes off the room, a buffer past the room is refused
/// with nothing taken, one within it is made, and a dropped promise gives its room back.
#[test]
#[ignore = "opens the Metal device"]
fn a_request_past_the_devices_room_is_refused_before_it_is_made() {
    use crate::device::HeldAs;
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let device = &MetalDevice::open_default().expect("the device").alone();
    let page = crate::ffi::page_bytes() as u64;
    let free = 64 * page;
    // no allocation is refused by the device itself; only its free figure is stated
    let _stated = crate::device::refusals::refuse_from(usize::MAX, free);
    assert!(
        device.can_give() <= free,
        "the stated figure bounds the room"
    );
    let room = device.room_now();
    assert_eq!(device.promised(), 0, "nothing is promised yet");
    assert!(
        room > 16 * page,
        "the machine has the test's 64 pages to give"
    );
    let promise = device
        .promise_fixed(8 * page)
        .expect("a promise within the room");
    assert_eq!(device.promised(), 8 * page);
    assert_eq!(
        device.room_now(),
        room - 8 * page,
        "a promise comes off the room"
    );
    // a buffer of the whole room no longer fits beside the promise: refused, nothing taken
    let (classes, totals) = (device.class_backed(), device.ledger());
    let refused = device.allocate_as(HeldAs::Weights, room as usize);
    assert!(
        matches!(refused, Err(MetalError::AllocationFailed { .. })),
        "a buffer past the room is refused before it is made"
    );
    assert_eq!((device.class_backed(), device.ledger()), (classes, totals));
    assert_eq!(device.promised(), 8 * page);
    // a second promise past what is left is the ledger's shortfall of the room, by name
    let short = device
        .promise_fixed(room)
        .err()
        .expect("a promise past the room");
    assert_eq!(short.why, tenta_cache::one_budget::ShortOf::Room);
    assert_eq!((short.asked, short.free), (room, room - 8 * page));
    // within the room a buffer is made; it is the class's then, and no promise
    let held = device
        .allocate_as(HeldAs::Weights, (room - 8 * page) as usize)
        .expect("a buffer within the room");
    assert_eq!(device.class_backed().0, room - 8 * page);
    assert_eq!(device.promised(), 8 * page);
    drop(held);
    drop(promise);
    assert_eq!(device.promised(), 0);
    assert_eq!(
        device.room_now(),
        room,
        "a dropped promise gives its room back"
    );
}

/// **The graph account has no cap of its own; the device's room holds it** (ADR-0069 step 2a, the ADR-0047
/// amendment of 2026-12-01): loads promised by any backend of the process share one account, a load past the old
/// 4 GiB cap is promised where the device has the room, a load past the room is its shortfall by the room's name with
/// nothing taken, a buffer made for a load is taken off its promise, and what a load gives back is room for the next.
#[test]
#[ignore = "opens the Metal device"]
fn the_graph_account_has_no_cap_of_its_own() {
    use crate::device::HeldAs;
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let device = &MetalDevice::open_default().expect("the device").alone();
    let page = crate::ffi::page_bytes() as u64;
    let past_the_old_cap = (4_u64 << 30) + 8 * page;
    if device.room_now() < 2 * past_the_old_cap {
        eprintln!("SKIPPED: the device's room is under twice the retired graph cap");
        return;
    }
    let mut first = device
        .promise(HeldAs::Graph, past_the_old_cap)
        .expect("a load past the retired 4 GiB cap, under the device's room");
    let room = device.room_now();
    let short = device
        .promise(HeldAs::Graph, room + page)
        .err()
        .expect("a load past the device's room");
    assert_ne!(short.why, tenta_cache::one_budget::ShortOf::ClassCap);
    assert_eq!(
        device.promised(),
        past_the_old_cap,
        "a refused promise takes nothing"
    );
    // a buffer of the load is taken off its promise: the class holds no more for it than it promised
    let span = device
        .allocate_promised(&mut first, 2 * page as usize)
        .expect("the load's span");
    assert_eq!(device.class_backed().2, 2 * page);
    assert_eq!(device.promised(), past_the_old_cap - 2 * page);
    let second = device
        .promise(HeldAs::Graph, past_the_old_cap)
        .expect("a second load past the retired cap: the account has none");
    drop(second);
    drop(first);
    assert_eq!(device.promised(), 0);
    drop(span);
    assert_eq!(device.class_backed().2, 0);
}

/// **The report's baseline never passes the device's total, so every held byte lowers the report** (ADR-0069 step 2a,
/// slice (d)). Where the working set is the nearer bound (the operating system has more to give than the working set
/// has free), what the device can give plus the kernel's reserve would pass the total; a figure clamped only when it
/// is answered would then stand at the total until the holdings passed that excess, and a held buffer would not move
/// it (conformance check 24). Clamped where it is taken, the report is the baseline less the holdings, to the byte.
#[test]
fn the_reports_baseline_never_passes_the_devices_total() {
    let (total, headroom) = (16_u64 << 30, 65_536_000_u64);
    // the working set's arm: all but Metal's own half megabyte is free, and the kernel's reserve comes on top
    let baseline = crate::device::baseline_of(total - 458_752, 0, headroom, total);
    assert_eq!(baseline, total);
    for held in [16_384_u64, 1 << 20, 57 << 20, 4 << 30] {
        assert_eq!(
            baseline - held,
            total - held,
            "{held} bytes held lower the report by {held}"
        );
    }
    // the operating system's arm, the nearer one: the baseline is what it gives, what was backed and the reserve
    assert_eq!(
        crate::device::baseline_of(10 << 30, 1 << 30, headroom, total),
        (11 << 30) + headroom
    );
    // a baseline taken late puts back what the ledger had backed, still never past the total
    assert_eq!(
        crate::device::baseline_of(total - (1 << 30), 2 << 30, headroom, total),
        total
    );
}

/// **An admission is held to the smaller of the live room and the report** (the AMD coordinator's decision of
/// 2026-11-19). A device whose report leaves half of what it can give: a buffer made and never touched lowers the
/// report by its pages (the kernel's counters do not show it), the room every admission reads is the report's, and a
/// request the live room alone would grant is refused before a buffer is made, by a name that says the report was
/// short.
///
/// **Mutation.** Leave the report out of `MetalRoom::free_now`: the room is the live one and the request is granted.
#[test]
#[ignore = "opens the Metal device"]
fn an_admission_is_held_to_the_smaller_of_the_live_room_and_the_report() {
    // the device's turn: its buffers move the device's own counter, which other tests read before and after
    let _turn = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(device) = MetalDevice::open_default().ok().map(MetalDevice::alone) else {
        eprintln!("SKIPPED: no Metal device");
        return;
    };
    let page = crate::ffi::page_bytes() as u64;
    let live = device.live_room();
    assert_eq!(
        device.short_of(),
        crate::device::RoomArm::Live,
        "no report yet"
    );
    // the report's total is half the live room, so its baseline is that and the report is the nearer figure
    let total = (live / 2).next_multiple_of(page);
    let baseline = device.report_baseline(0, total);
    assert_eq!(baseline, total);
    let reported = |device: &MetalDevice| baseline - device.backed() - device.promised();
    let before = reported(&device);
    assert_eq!(device.room_now(), before, "the room is the report's");
    // a buffer made and never touched: off the report, to the page
    let held = device.allocate((1 << 20) + 1).expect("a small buffer");
    assert_eq!(before - reported(&device), held.allocated_bytes() as u64);
    assert_eq!(device.room_now(), reported(&device));
    assert_eq!(device.short_of(), crate::device::RoomArm::Reported);
    // what the live room alone would grant is refused, and no buffer is made for it
    let ask = usize::try_from(reported(&device) + page).expect("a length");
    assert!((ask as u64) < device.live_room(), "the live room holds it");
    let made = device.buffers_made();
    assert_eq!(
        device.allocate(ask).err(),
        Some(MetalError::AllocationFailed { bytes: ask })
    );
    assert_eq!(device.buffers_made(), made);
    // by name: the executor's admissions say the report was short
    let named = device.named(crate::refusal::AppleRefusal::OutOfDeviceMemory {
        charged: ask as u64,
        free: device.room_now(),
    });
    assert_eq!(
        named,
        crate::refusal::AppleRefusal::PastReportedFree {
            charged: ask as u64,
            free: device.room_now(),
        }
    );
    assert_eq!(named.status(), tenta_device::plugin::Status::BUSY);
    let record = tenta_device::plugin::refusal::record_of(&named).expect("a reason");
    assert_eq!(
        record.code,
        tenta_device::plugin::repr::RefusalReasonRepr::MEMORY
    );
    // what fits the report is granted
    drop(
        device
            .allocate(1 << 20)
            .expect("a buffer within the report"),
    );
}

#[test]
#[ignore = "opens the Metal device"]
fn the_ledger_moves_with_the_device_counter() {
    let Opened { device, .. } = &open!();
    let ledger_before = device.ledger();
    let device_before = device.device_allocated_bytes();
    let sizes = [1usize << 20, (3 << 20) + 1, 64 << 10, 1];
    let buffers: Vec<MetalBuffer> = sizes
        .iter()
        .map(|bytes| device.allocate(*bytes).expect("a small allocation"))
        .collect();
    let ledger_after = device.ledger();
    let device_after = device.device_allocated_bytes();

    assert_eq!(ledger_after.buffers - ledger_before.buffers, sizes.len());
    assert_eq!(
        ledger_after.requested_bytes - ledger_before.requested_bytes,
        sizes.iter().sum::<usize>()
    );
    for (buffer, requested) in buffers.iter().zip(sizes) {
        assert_eq!(buffer.byte_len(), requested);
        assert!(
            buffer.allocated_bytes() >= requested,
            "Metal took at least what was asked"
        );
    }
    assert_eq!(
        device_after - device_before,
        ledger_after.allocated_bytes - ledger_before.allocated_bytes,
        "the device counted exactly what the ledger recorded"
    );

    drop(buffers);
    assert_eq!(
        device.ledger(),
        ledger_before,
        "dropping returns every byte to the ledger"
    );
    assert_eq!(
        device.device_allocated_bytes(),
        device_before,
        "and to the device"
    );
}

/// **A dropped buffer's bytes are room again at once** (the residency set's removals wait for its next commit, the
/// buffer's retain with them): with the device open and no command buffer or allocation after the drop, the device's
/// count and the room it leaves (`free_bytes`, the device's arm of every admission's room) come back to what they were
/// before a large buffer, so a graph
/// unloaded beside an open device leaves the room the next load is admitted against.
///
/// **Mutation caught.** The counter read without committing the pending removals (`allocated_now`): the room stays short
/// by the dropped buffer until the next allocation.
#[test]
#[ignore = "opens the Metal device"]
fn a_dropped_buffers_bytes_are_room_again_at_once() {
    let Opened { device, .. } = &open!();
    // settle what the open left pending
    let _ = device.device_allocated_bytes();
    let (counted, room) = (device.device_allocated_bytes(), device.free_bytes());
    let size = usize::try_from(room / 2)
        .unwrap_or(usize::MAX)
        .min(8 << 30)
        .min(device.identity().max_buffer_bytes);
    let mut buffer = device.allocate(size).expect("a large buffer");
    buffer.as_bytes_mut()[size - 1] = 1;
    assert!(
        device.free_bytes() + size as u64 / 2 <= room,
        "the buffer takes its room: {} of {room}",
        device.free_bytes()
    );
    drop(buffer);
    assert_eq!(
        device.device_allocated_bytes(),
        counted,
        "the device no longer counts the dropped buffer"
    );
    let back = device.free_bytes();
    assert!(
        back + (64 << 20) >= room,
        "the room an admission reads is back: {back} of {room}"
    );
    // and an admission of the same size is granted again
    drop(device.allocate(size).expect("the room it left"));
}

#[test]
#[ignore = "opens the Metal device"]
fn a_new_buffer_reads_as_zero() {
    let Opened { device, .. } = &open!();
    let buffer = device.allocate(1 << 16).expect("a buffer");
    assert!(buffer.as_bytes().iter().all(|byte| *byte == 0));
}

#[test]
#[ignore = "opens the Metal device"]
fn allocations_the_device_cannot_serve_are_refused_by_name() {
    let Opened { device, .. } = &open!();
    assert_eq!(device.allocate(0).err(), Some(MetalError::EmptyBuffer));
    let maximum = device.identity().max_buffer_bytes;
    assert_eq!(
        device.allocate(maximum + 1).err(),
        Some(MetalError::BufferTooLarge {
            requested: maximum + 1,
            maximum
        })
    );
    let mut buffer = device.allocate(16).expect("a buffer");
    assert_eq!(
        buffer.write(&[0; 15]),
        Err(MetalError::LengthMismatch {
            expected: 16,
            actual: 15
        })
    );
}

#[test]
#[ignore = "opens the Metal device"]
fn source_is_compiled_at_run_time_and_its_errors_are_the_compilers() {
    let Opened { device, .. } = &open!();
    let library = device
        .compile("kernel void late(device uint *o [[buffer(0)]]) { o[0] = 41u + 1u; }")
        .expect("a program the binary was not built with");
    let pipeline = device.pipeline(&library, "late").expect("its pipeline");
    let mut output = device.allocate(4).expect("one word");
    device
        .run(&[unchecked(
            &pipeline,
            vec![MetalBinding::Write(&mut output)],
            [1, 1, 1],
            [1, 1, 1],
        )])
        .expect("it runs");
    assert_eq!(output.as_bytes(), 42u32.to_le_bytes());

    match device.compile("kernel void broken( {") {
        Err(MetalError::Compile(reason)) => assert!(!reason.is_empty(), "the compiler says why"),
        other => panic!(
            "a syntax error is a compile refusal, not {:?}",
            other.map(|_| ())
        ),
    }
    assert_eq!(
        device.pipeline(&library, "absent").err(),
        Some(MetalError::MissingFunction("absent".to_owned()))
    );
}

#[test]
#[ignore = "opens the Metal device"]
fn a_dispatch_the_encoder_cannot_take_is_refused_and_submits_nothing() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut output = device.allocate(64).expect("a buffer");
    let mut other = device.allocate(64).expect("a buffer");
    let pipeline = {
        let library = device
            .compile(crate::kernels::KERNEL_SOURCE)
            .expect("compiles");
        device.pipeline(&library, "fill_u32").expect("a pipeline")
    };
    let maximum = pipeline.max_threads_per_threadgroup();
    let inline = || MetalBinding::Inline(vec![0; 8]);
    let refusals = [
        (
            vec![inline()],
            [1, 1, 1],
            [0, 1, 1],
            MetalError::InvalidThreadgroup {
                requested: 0,
                maximum,
            },
        ),
        (
            vec![inline()],
            [1, 1, 1],
            [maximum + 1, 1, 1],
            MetalError::InvalidThreadgroup {
                requested: maximum + 1,
                maximum,
            },
        ),
        (vec![inline()], [0, 1, 1], [32, 1, 1], MetalError::EmptyGrid),
        (
            (0..32).map(|_| inline()).collect(),
            [1, 1, 1],
            [32, 1, 1],
            MetalError::TooManyArguments {
                count: 32,
                maximum: 31,
            },
        ),
        (
            vec![MetalBinding::Inline(Vec::new())],
            [1, 1, 1],
            [32, 1, 1],
            MetalError::InvalidInlineBytes { bytes: 0 },
        ),
        (
            vec![MetalBinding::Inline(vec![0; 4097])],
            [1, 1, 1],
            [32, 1, 1],
            MetalError::InvalidInlineBytes { bytes: 4097 },
        ),
    ];
    for (bindings, threadgroups, threads_per_threadgroup, refusal) in refusals {
        let valid = kernels
            .fill_u32(&mut output, 0xdead_beef)
            .expect("a valid fill");
        let invalid = unchecked(&pipeline, bindings, threadgroups, threads_per_threadgroup);
        assert_eq!(device.run(&[valid, invalid]).err(), Some(refusal));
        assert!(
            output.as_bytes().iter().all(|byte| *byte == 0),
            "the valid fill before it never ran"
        );
    }

    let shape = GemvShape::new(BlockFormat::Q4K, 4, 256).expect("one block a row");
    let small = device.allocate(4).expect("a buffer");
    assert_eq!(
        kernels
            .gemv_nax_decode(shape, 1, &small, &small, &mut other)
            .err(),
        Some(MetalError::BufferTooSmall {
            argument: "weights",
            needed: 4 * 144,
            actual: 4
        })
    );
}

#[test]
#[ignore = "opens the Metal device"]
fn fill_matches_the_reference() {
    let Opened {
        device, kernels, ..
    } = &open!();
    for (elements, value) in [
        (1u32, 7u32),
        (255, 0xa5a5_5a5a),
        (256, 1),
        (1000, u32::MAX),
        (65_537, 3),
    ] {
        let expected = FillU32Case::new(elements as usize, value, 0)
            .expect("a valid case")
            .evaluate();
        let mut output = device.allocate(elements as usize * 4).expect("a buffer");
        device
            .run(&[kernels.fill_u32(&mut output, value).expect("a dispatch")])
            .expect("it runs");
        assert!(
            output.padding().iter().all(|byte| *byte == 0),
            "nothing is written past the {elements} requested words"
        );
        let written: Vec<u32> = output
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(written, expected, "{elements} elements of {value:#x}");
    }
}

#[test]
#[ignore = "opens the Metal device"]
fn rms_norm_matches_the_reference_within_its_operand_bound() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_0001);
    // The last case has inputs so small that epsilon is most of the denominator, so a kernel that
    // dropped or misplaced it would be off by orders of magnitude rather than by rounding.
    for (rows, columns, epsilon, amplitude) in [
        (1u32, 1u32, 1e-6f32, 4.0f32),
        (3, 5_120, 1e-6, 4.0),
        (2, 4_096, 1e-5, 4.0),
        (5, 77, 1e-6, 4.0),
        (2, 512, 1e-5, 1e-4),
    ] {
        let shape = RmsNormShape::new(rows, columns, epsilon).expect("a valid shape");
        let input: Vec<f32> = (0..rows * columns)
            .map(|_| numbers.signed_unit() * amplitude)
            .collect();
        let weight: Vec<f32> = (0..columns)
            .map(|_| 0.5 + numbers.signed_unit().abs())
            .collect();
        let input_buffer = filled(device, &f32_bytes(&input));
        let weight_buffer = filled(device, &f32_bytes(&weight));
        let elements = (rows * columns) as usize;
        let mut output = filled(device, &f32_bytes(&vec![sentinel(); elements + TAIL]));
        device
            .run(&[kernels
                .rms_norm_f32(shape, &input_buffer, &weight_buffer, &mut output)
                .expect("a dispatch")])
            .expect("it runs");
        let gpu = read_f32s(&output);
        assert_tail_untouched(&gpu, elements);

        // The sum of squares has only nonnegative terms, so its reordering error is relative to
        // the sum itself: at most `columns u`, halved by the square root, plus a few roundings for
        // the mean, epsilon, square root, division and two products.
        let relative = (columns as f32 / 2.0 + 16.0) * 2.0 * UNIT_ROUNDOFF;
        for row in 0..rows as usize {
            let range = row * columns as usize..(row + 1) * columns as usize;
            let expected = rms_norm(&input[range.clone()], &weight, epsilon).expect("reference");
            for (column, (gpu, expected)) in gpu[range].iter().zip(&expected).enumerate() {
                assert!(
                    (gpu - expected).abs() <= relative * expected.abs(),
                    "row {row} column {column}: {gpu} against {expected} ({rows}x{columns})"
                );
            }
        }
    }
}

/// The unit roundoff of half precision, 2^-11.
const HALF_ROUNDOFF: f32 = 1.0 / 2048.0;

/// `rows` random `Q4_K` rows of `columns` elements: real fp16 scales, random packed scales,
/// minima and quants.
fn q4_k_matrix(numbers: &mut Numbers, rows: u32, columns: u32) -> Vec<u8> {
    let blocks = rows as usize * columns as usize / K_QUANT_ELEMENTS;
    let mut matrix = vec![0u8; blocks * Q4_K_BLOCK_BYTES];
    for block in matrix.as_chunks_mut::<Q4_K_BLOCK_BYTES>().0 {
        block[0..2].copy_from_slice(&numbers.scale_half());
        block[2..4].copy_from_slice(&numbers.scale_half());
        numbers.bytes(&mut block[4..]);
    }
    matrix
}

/// The bound a reordered `f32` sum of this row may differ from the sequential reference by.
///
/// Two parts. The sum: `2 (n + 4) u Σ|w x|`, with `w` the reference's own decoded weights. The
/// weights: a device may contract `d s q - dmin m` into one fused operation, which moves each `w`
/// by at most `u (|d s q| + |dmin m|)`, and `s, m <= 63`, `q <= 15` bound that by
/// `u (945 |d| + 63 |dmin|)` per element.
fn q4_k_row_bound(row: &[u8], input: &[f32]) -> f32 {
    let columns = input.len() as f32;
    row.as_chunks::<Q4_K_BLOCK_BYTES>()
        .0
        .iter()
        .zip(input.as_chunks::<K_QUANT_ELEMENTS>().0)
        .map(|(block, values)| {
            let weights = decoded(BlockFormat::Q4K, block);
            let d = fp16_to_f32(u16::from_le_bytes([block[0], block[1]])).abs();
            let dmin = fp16_to_f32(u16::from_le_bytes([block[2], block[3]])).abs();
            let products: f32 = weights.iter().zip(values).map(|(w, x)| (w * x).abs()).sum();
            let magnitudes: f32 = values.iter().map(|x| x.abs()).sum();
            2.0 * (columns + 4.0) * UNIT_ROUNDOFF * products
                + 2.0 * UNIT_ROUNDOFF * (945.0 * d + 63.0 * dmin) * magnitudes
                // The matrix units form each weight in half: `d s q` and `dmin m` and their
                // difference each round, in the units' operand format.
                + 4.0 * HALF_ROUNDOFF * products
                + 2.0 * HALF_ROUNDOFF * (945.0 * d + 63.0 * dmin) * magnitudes
        })
        .sum()
}

#[test]
#[ignore = "opens the Metal device"]
fn q4_k_gemv_matches_the_reference_within_its_operand_bound() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_0002);
    for (rows, columns) in [
        (1u32, 256u32),
        (4, 256),
        (7, 512),
        (33, 5_120),
        (130, 17_408),
        // Seven and ten blocks a row: past one round of four blocks in flight, and not a
        // multiple of four, so the last blocks fall to only some quarters of the SIMD group.
        (9, 1_792),
        (11, 2_560),
    ] {
        let shape = GemvShape::new(BlockFormat::Q4K, rows, columns).expect("a valid shape");
        let matrix = q4_k_matrix(&mut numbers, rows, columns);
        let input: Vec<f32> = round_half(
            &(0..columns)
                .map(|_| numbers.signed_unit())
                .collect::<Vec<f32>>(),
        );
        let weights = filled(device, &matrix);
        let input_buffer = filled(device, &f32_bytes(&input));
        // Four more rows than the shape, so a write past the last row shows.
        let sentinel = f32::from_bits(0x7fc0_dead);
        let mut output = filled(device, &f32_bytes(&vec![sentinel; rows as usize + 4]));
        run_product(
            device,
            kernels,
            GemmShape::new(shape.format(), 1, rows, columns).expect("a shape"),
            &weights,
            &input_buffer,
            &mut output,
        )
        .expect("it runs");
        let gpu = read_f32s(&output);

        let row_bytes = shape.weight_bytes() / rows as usize;
        for (row, block_row) in matrix.chunks_exact(row_bytes).enumerate() {
            let expected =
                reference_row_dot(BlockFormat::Q4K, block_row, &input).expect("reference");
            let bound = q4_k_row_bound(block_row, &input);
            assert!(
                (gpu[row] - expected).abs() <= bound,
                "row {row} of {rows}x{columns}: {} against {expected}, bound {bound}",
                gpu[row]
            );
        }
        for tail in &gpu[rows as usize..] {
            assert_eq!(
                tail.to_bits(),
                sentinel.to_bits(),
                "nothing is written past the last row"
            );
        }
    }
}

/// `rows` random rows of `format` blocks: real fp16 scales, every other byte random.
fn block_matrix(numbers: &mut Numbers, format: BlockFormat, rows: u32, columns: u32) -> Vec<u8> {
    let blocks = rows as usize * (columns / format.block_elements()) as usize;
    let mut matrix = vec![0u8; blocks * format.block_bytes()];
    for block in matrix.chunks_exact_mut(format.block_bytes()) {
        numbers.bytes(block);
        match format {
            BlockFormat::Q4K | BlockFormat::Q5K => {
                block[0..2].copy_from_slice(&numbers.scale_half());
                block[2..4].copy_from_slice(&numbers.scale_half());
            }
            BlockFormat::Q6K => block[208..210].copy_from_slice(&numbers.scale_half()),
            BlockFormat::Q80 => block[0..2].copy_from_slice(&numbers.scale_half()),
            // the file's step: eight 18-byte blocks, each a half scale and sixteen bytes of codes
            BlockFormat::Q40 => {
                for sub in block.as_chunks_mut::<18>().0 {
                    sub[0..2].copy_from_slice(&numbers.scale_half());
                }
            }
            BlockFormat::Q8Step => unreachable!("the resident Q8 step is made by the transcode"),
            BlockFormat::Affine(_)
            | BlockFormat::Bf16
            | BlockFormat::Mxfp4
            | BlockFormat::Nvfp4
            | BlockFormat::F16 => {
                unreachable!("resident tests use independently packed residents")
            }
        }
    }
    matrix
}

pub(crate) fn decoded(format: BlockFormat, block: &[u8]) -> Vec<f32> {
    BLOCK_REFERENCE.with(|reference| {
        // The registry decodes into exactly one block's elements: 32 for Q8_0, 256 for the K
        // formats.
        let elements = match format {
            BlockFormat::Q80 => 32,
            BlockFormat::Q4K | BlockFormat::Q5K | BlockFormat::Q6K | BlockFormat::Q8Step => {
                K_QUANT_ELEMENTS
            }
            BlockFormat::Affine(_)
            | BlockFormat::Bf16
            | BlockFormat::Mxfp4
            | BlockFormat::Nvfp4
            | BlockFormat::Q40
            | BlockFormat::F16 => {
                unreachable!("resident tests decode their independently packed residents")
            }
        };
        let mut bits = vec![0_u32; elements];
        decode_block(
            &reference.registry,
            reference.storage(format),
            BlockInput {
                bytes: block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut bits,
            &mut unbounded_budget(),
        )
        .expect("a block")
        .bits()
        .iter()
        .copied()
        .map(f32::from_bits)
        .collect()
    })
}

/// `2 (n + 4) u Σ|w x|` over the reference's decoded weights. Q6_K and Q8_0 weights are formed by
/// the same operations in the same order on both sides (Q8_0's are exact), so the sum is the whole
/// bound; Q4_K adds its contraction term, as in [`q4_k_row_bound`].
fn gemv_row_bound(format: BlockFormat, row: &[u8], input: &[f32]) -> f32 {
    if format == BlockFormat::Q4K {
        return q4_k_row_bound(row, input);
    }
    let elements = format.block_elements() as usize;
    let products: f32 = row
        .chunks_exact(format.block_bytes())
        .zip(input.chunks_exact(elements))
        .map(|(block, values)| {
            decoded(format, block)
                .iter()
                .zip(values)
                .map(|(w, x)| (w * x).abs())
                .sum::<f32>()
        })
        .sum();
    // The matrix units form each weight in half: a few roundings of the units' operand format.
    2.0 * (input.len() as f32 + 4.0) * UNIT_ROUNDOFF * products + 4.0 * HALF_ROUNDOFF * products
}

#[test]
#[ignore = "opens the Metal device"]
fn q5_k_and_q6_k_products_match_the_reference_within_their_operand_bounds() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_0003);
    for (format, rows, columns) in [
        (BlockFormat::Q6K, 1u32, 256u32),
        (BlockFormat::Q6K, 5, 512),
        // Q5_K at the widths the Qwen3.5 files carry it: the 0.8B's `attn_qkv` (6144 x 1024) and
        // `ssm_out` (1024 x 2048) and the 4B's `ssm_out` (2560 x 4096).
        (BlockFormat::Q5K, 1, 256),
        (BlockFormat::Q5K, 33, 1_024),
        (BlockFormat::Q5K, 70, 2_048),
        (BlockFormat::Q5K, 9, 4_096),
        (BlockFormat::Q6K, 33, 5_120),
    ] {
        let shape = GemvShape::new(format, rows, columns).expect("a valid shape");
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        let input: Vec<f32> = round_half(
            &(0..columns)
                .map(|_| numbers.signed_unit())
                .collect::<Vec<f32>>(),
        );
        let weights = filled(device, &matrix);
        let input_buffer = filled(device, &f32_bytes(&input));
        let sentinel = f32::from_bits(0x7fc0_dead);
        let mut output = filled(device, &f32_bytes(&vec![sentinel; rows as usize + 4]));
        run_product(
            device,
            kernels,
            GemmShape::new(shape.format(), 1, rows, columns).expect("a shape"),
            &weights,
            &input_buffer,
            &mut output,
        )
        .expect("it runs");
        let gpu = read_f32s(&output);
        let row_bytes = shape.weight_bytes() / rows as usize;
        for (row, block_row) in matrix.chunks_exact(row_bytes).enumerate() {
            let expected = reference_row_dot(format, block_row, &input).expect("reference");
            let bound = gemv_row_bound(format, block_row, &input);
            assert!(
                (gpu[row] - expected).abs() <= bound,
                "{format:?} row {row} of {rows}x{columns}: {} against {expected}, bound {bound}",
                gpu[row]
            );
        }
        for tail in &gpu[rows as usize..] {
            assert_eq!(
                tail.to_bits(),
                sentinel.to_bits(),
                "nothing past the last row"
            );
        }
    }
}

/// Every input is `TAIL` values longer than the shape, with values that are not zero, and every
/// output `TAIL` values longer, holding a sentinel: a kernel that runs past its count reads the
/// tail into a value the sentinel check sees, or writes over the sentinel.
const TAIL: usize = 64;

fn sentinel() -> f32 {
    f32::from_bits(0x7fc0_dead)
}

fn assert_tail_untouched(values: &[f32], from: usize) {
    for (offset, value) in values[from..].iter().enumerate() {
        assert_eq!(
            value.to_bits(),
            sentinel().to_bits(),
            "element {} past the shape was written",
            from + offset
        );
    }
}

#[test]
#[ignore = "opens the Metal device"]
fn elementwise_kernels_match_the_reference() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_0004);
    for count in [1u32, 255, 1_000, 15_360] {
        let shape = ElementwiseShape::new(count).expect("a shape");
        let elements = count as usize;
        // Gates to ±40: wide enough that a fast `exp` misses the SwiGLU bound in the tail, which
        // is what pins the precise library functions.
        let left: Vec<f32> = (0..elements + TAIL)
            .map(|_| numbers.signed_unit() * 40.0)
            .collect();
        let right: Vec<f32> = (0..elements + TAIL)
            .map(|_| numbers.signed_unit() * 8.0)
            .collect();
        let left_buffer = filled(device, &f32_bytes(&left));
        let right_buffer = filled(device, &f32_bytes(&right));
        let outputs = vec![sentinel(); elements + TAIL];

        let mut sum = filled(device, &f32_bytes(&outputs));
        device
            .run(&[kernels
                .residual_add_f32(shape, &left_buffer, &right_buffer, &mut sum)
                .expect("a dispatch")])
            .expect("it runs");
        let expected = residual_add(&left[..elements], &right[..elements]).expect("reference");
        let gpu = read_f32s(&sum);
        assert_eq!(
            gpu[..elements],
            expected[..],
            "one rounded addition is exact on both sides"
        );
        assert_tail_untouched(&gpu, elements);

        // Precise `exp` is within an ulp or two; the quotient and product add one rounding each.
        let mut gated = filled(device, &f32_bytes(&outputs));
        device
            .run(&[kernels
                .gated_silu_f32(shape, &left_buffer, &right_buffer, &mut gated)
                .expect("a dispatch")])
            .expect("it runs");
        let expected = gated_silu(&left[..elements], &right[..elements]).expect("reference");
        let gpu = read_f32s(&gated);
        for (index, (gpu, expected)) in gpu.iter().zip(&expected).enumerate() {
            assert!(
                (gpu - expected).abs() <= 16.0 * UNIT_ROUNDOFF * expected.abs() + f32::MIN_POSITIVE,
                "element {index}: {gpu} against {expected}"
            );
        }
        assert_tail_untouched(&gpu, elements);
    }
}

#[test]
#[ignore = "opens the Metal device"]
fn rotary_matches_the_reference_in_both_pairings() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_0005);
    for (rows, heads, width, rotary, pairing, base) in [
        (
            3u32,
            4u32,
            256u32,
            64u32,
            RotaryPairing::Split,
            10_000_000.0f32,
        ),
        (2, 8, 128, 128, RotaryPairing::Split, 10_000.0),
        (2, 8, 128, 128, RotaryPairing::Adjacent, 10_000.0),
    ] {
        let shape = RotaryShape::new(rows, heads, width, rotary, pairing).expect("a shape");
        let positions: Vec<u32> = (0..rows).map(|row| row * 40_000 + 7).collect();
        let values: Vec<f32> = (0..rows * heads * width)
            .map(|_| numbers.signed_unit() * 3.0)
            .collect();
        // One more row of heads and of table entries past the shape, none of them zero, so a
        // thread past the last pair would rotate the extra row and change it.
        let mut table = shape.table(base, &positions).expect("a table");
        table.extend((0..rotary).map(|index| if index % 2 == 0 { 0.6 } else { 0.8 }));
        let table = filled(device, &f32_bytes(&table));
        let spare = (heads * width) as usize;
        let mut stored = values.clone();
        stored.extend(std::iter::repeat_n(12_345.0f32, spare));
        let mut rotated = filled(device, &f32_bytes(&stored));
        device
            .run(&[kernels
                .rotary_f32(shape, &mut rotated, &table)
                .expect("a dispatch")])
            .expect("it runs");
        let gpu = read_f32s(&rotated);
        assert!(
            gpu[values.len()..].iter().all(|value| *value == 12_345.0),
            "the row past the shape is not rotated"
        );
        let pairs = rotary as usize / 2;
        for (index, head) in values.chunks_exact(width as usize).enumerate() {
            let position = positions[index / heads as usize];
            let expected = match pairing {
                RotaryPairing::Split => {
                    let mut head = head.to_vec();
                    rotate_head(&mut head, position as usize, rotary as usize, base);
                    head
                }
                RotaryPairing::Adjacent => {
                    rotary_interleaved(head, position, base).expect("reference")
                }
            };
            let got = &gpu[index * width as usize..(index + 1) * width as usize];
            for element in 0..width as usize {
                // Each output is two products and one sum; a device may fuse one product into the
                // sum. The partner element is the one each output combines with.
                let partner = match pairing {
                    _ if element >= rotary as usize => element,
                    RotaryPairing::Split => (element + pairs) % (2 * pairs),
                    RotaryPairing::Adjacent => element ^ 1,
                };
                let bound = 2.0 * UNIT_ROUNDOFF * (head[element].abs() + head[partner].abs());
                assert!(
                    (got[element] - expected[element]).abs() <= bound,
                    "{pairing:?} head {index} element {element}: {} against {}",
                    got[element],
                    expected[element]
                );
            }
        }
    }
}

/// A row of `width` elements for the pick tests, of one of fourteen kinds: plain numbers; few
/// distinct values (ties, both zeros); NaN sprinkled; runs of negative infinity; nothing but NaN;
/// nothing but negative infinity; NaN and negative infinity only; a positive infinity among
/// numbers; subnormals of both signs; zeros of both signs only; the maximum at the last element;
/// nothing but negative quiet NaN (any payload); negative quiet and signalling NaN of both signs
/// only; zeros of both signs scattered among negative infinity (and a negative NaN), so the
/// maxima `-0`, `+0`, `-0` fall to different threads.
fn pick_case(numbers: &mut Numbers, width: usize, kind: u64) -> Vec<f32> {
    let (nan, inf, ninf) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
    let mut row: Vec<f32> = (0..width)
        .map(|_| match kind {
            0 | 10 => numbers.signed_unit() * 30.0,
            1 => [-1.0, 0.0, -0.0, 1.0, 2.0][(numbers.next() % 5) as usize],
            2 => {
                if numbers.next().is_multiple_of(3) {
                    nan
                } else {
                    numbers.signed_unit()
                }
            }
            3 => {
                if numbers.next().is_multiple_of(4) {
                    numbers.signed_unit()
                } else {
                    ninf
                }
            }
            4 => nan,
            5 => ninf,
            6 => {
                if numbers.next().is_multiple_of(2) {
                    nan
                } else {
                    ninf
                }
            }
            7 => {
                if numbers.next().is_multiple_of(97) {
                    inf
                } else {
                    numbers.signed_unit()
                }
            }
            8 => f32::from_bits((numbers.next() as u32 & 0x807f_ffff) | 1),
            9 => {
                if numbers.next().is_multiple_of(2) {
                    0.0
                } else {
                    -0.0
                }
            }
            // a negative quiet NaN, its payload random
            11 => f32::from_bits(0xffc0_0000 | (numbers.next() as u32 & 0x003f_ffff)),
            // negative quiet NaN and signalling NaN of either sign (a nonzero payload under a
            // clear quiet bit)
            12 => {
                let payload = (numbers.next() as u32 & 0x003f_ffff) | 1;
                match numbers.next() % 3 {
                    0 => f32::from_bits(0xffc0_0000 | payload),
                    1 => f32::from_bits(0x7f80_0000 | payload),
                    _ => f32::from_bits(0xff80_0000 | payload),
                }
            }
            13 => match numbers.next() % 61 {
                0 => -0.0,
                1 => 0.0,
                2 => f32::from_bits(0xffc0_0001),
                _ => ninf,
            },
            _ => unreachable!("fourteen kinds"),
        })
        .collect();
    if kind == 10
        && let Some(last) = row.last_mut()
    {
        *last = 31.0;
    }
    // Kind 13 always holds the three maxima, -0, +0 and -0, a thread stride apart where the row is
    // that wide (the first -0 is the pick).
    if kind == 13 {
        let stride = 1_024;
        for (slot, zero) in [(0, -0.0_f32), (1, 0.0), (2, -0.0)] {
            if let Some(element) = row.get_mut(slot * stride + 3 * slot) {
                *element = zero;
            }
        }
    }
    row
}

/// **Picks `rows` (one width) on the device**, the rows named in the order `order`: each pick's
/// record bytes, in `order`'s order.
fn device_picks(
    Opened {
        device, kernels, ..
    }: &Opened,
    rows: &[Vec<f32>],
    order: &[u32],
    record: PickRecord,
) -> Vec<Vec<u8>> {
    let width = rows[0].len();
    let values: Vec<u8> = rows.iter().flat_map(|row| f32_bytes(row)).collect();
    let values = filled(device, &values);
    let indices: Vec<u8> = order.iter().flat_map(|index| index.to_le_bytes()).collect();
    let indices = filled(device, &indices);
    let shape = PickShape::new(order.len() as u32, width as u32, record).expect("a shape");
    let mut output = device.allocate(shape.output_bytes()).expect("the records");
    device
        .run(&[kernels
            .picks
            .pick_rows_f32(shape, &values, &indices, &mut output)
            .expect("a dispatch")])
        .expect("it runs");
    output
        .as_bytes()
        .chunks_exact(record.words() as usize * 4)
        .map(<[u8]>::to_vec)
        .collect()
}

/// The 16 bytes of `GreedyPickRepr::of_row(row)`, as the kernel writes a whole record.
fn record_of(row: &[f32]) -> Vec<u8> {
    let want = tenta_device::plugin::repr::GreedyPickRepr::of_row(row);
    [want.token, want.candidates, want.value, want.reserved]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect()
}

/// **`pick_rows_f32` is `GreedyPickRepr::of_row` bit for bit** (ABI group 33, the one rule): every
/// conformance row, and 2,010 seeded rows of fourteen kinds (ties, both zeros, NaN anywhere, nothing
/// but NaN, nothing but negative NaN, negative quiet beside signalling NaN, runs and rows of
/// negative infinity, `-0`/`+0`/`-0` maxima in different threads among negative infinity, a
/// positive infinity, subnormals, the maximum last)
/// at widths 1, 2, 7, the threadgroup edges, 32,000, 248,320, 300,000 and random widths up to
/// 300,000; all 16 bytes (token, candidates, value bits, the zero word) compared. Rows of a width
/// are picked together in a shuffled order and each one alone, and the two answers are the same
/// bytes; the token-only record is the whole record's first word.
///
/// **Mutation.** Rank a NaN, keep the last of equal elements, compare the zeros as different, count
/// negative infinity or NaN as a candidate, report the bits of another equal element than the
/// first, or cut the threadgroup by the number of rows: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn pick_rows_answer_the_greedy_pick_rule_bit_for_bit() {
    let opened = &open!();
    for (row, token, value) in tenta_device::plugin::repr::GreedyPickRepr::conformance_rows() {
        let got = device_picks(opened, std::slice::from_ref(&row), &[0], PickRecord::Whole);
        assert_eq!(
            got[0],
            record_of(&row),
            "the conformance row {:?}",
            &row[..row.len().min(8)]
        );
        assert_eq!(got[0][..4], token.to_le_bytes(), "its token");
        assert_eq!(got[0][8..12], value.to_le_bytes(), "its value");
    }
    let mut numbers = Numbers(0x5eed_00a1);
    let mut widths: Vec<usize> = vec![
        1, 2, 7, 31, 32, 33, 1_023, 1_024, 1_025, 2_047, 2_048, 2_049, 32_000, 248_320, 300_000,
    ];
    for index in 0..655_u64 {
        widths.push(match index % 9 {
            0 | 3 | 6 => 1 + (numbers.next() % 300) as usize,
            1 | 4 | 7 => 300 + (numbers.next() % 4_700) as usize,
            2 => 5_000 + (numbers.next() % 295_000) as usize,
            _ => 1 + (numbers.next() % 2_048) as usize,
        });
    }
    let mut checked = 0;
    for (case, width) in widths.into_iter().enumerate() {
        let rows: Vec<Vec<f32>> = (0..3)
            .map(|offset| pick_case(&mut numbers, width, (case as u64 * 3 + offset) % 14))
            .collect();
        let order = [2_u32, 0, 1];
        let together = device_picks(opened, &rows, &order, PickRecord::Whole);
        let tokens = device_picks(opened, &rows, &order, PickRecord::Token);
        for (position, &index) in order.iter().enumerate() {
            let row = &rows[index as usize];
            let want = record_of(row);
            assert_eq!(
                together[position], want,
                "width {width} case {case} row {index}"
            );
            assert_eq!(
                tokens[position],
                want[..4],
                "width {width} row {index}: the token"
            );
            let alone = device_picks(opened, &rows, &[index], PickRecord::Whole);
            assert_eq!(
                alone[0], together[position],
                "width {width} row {index}: alone"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 2_010);
}

/// **`dflash_attention_f16` is its definition at every count of heads a key head**: 1 to 16 query heads a key head (under,
/// at and past a threadgroup's four, whole and not), widths of 32 to 128, windows inside, at and past the ring's rows,
/// causal and not, a ring that begins past zero; each value against the definition in `f64`, within 2e-5 of the row's
/// largest value. The kernel's order is one for every pass, so its own words are no golden here.
///
/// **Mutation.** Answer a key head's fifth query head from its first four, give the last threadgroup of an uneven key head
/// four heads, or drop a SIMD group's part from the merge: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_dflash_attention_is_its_definition_at_every_head_count() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x6466_6c61);
    for (heads, kv_heads, width) in [
        (16_usize, 2_usize, 128_usize),
        (8, 8, 64),
        (12, 2, 96),
        (5, 1, 32),
        (16, 1, 128),
        (12, 4, 128),
    ] {
        for (first, block, base, behind, ahead) in [
            (0_usize, 8_usize, 0_usize, u32::MAX, u32::MAX),
            (300, 8, 0, 250, 0),
            (777, 16, 700, 40, 40),
            (2_047, 1, 0, u32::MAX, 0),
        ] {
            let rows = first + block - base;
            let query: Vec<f32> = (0..block * heads * width)
                .map(|_| 3.0 * numbers.signed_unit())
                .collect();
            let mut halves = || -> Vec<f32> {
                (0..rows * kv_heads * width)
                    .map(|_| fp16_to_f32(tenta_quant::f32_to_fp16(2.0 * numbers.signed_unit())))
                    .collect()
            };
            let (keys, values) = (halves(), halves());
            let bytes = |list: &[f32]| -> Vec<u8> {
                list.iter()
                    .flat_map(|value| tenta_quant::f32_to_fp16(*value).to_le_bytes())
                    .collect()
            };
            let mut output = device
                .allocate(block * heads * width * 4)
                .expect("the output");
            let (q, k, v) = (
                filled(device, &f32_bytes(&query)),
                filled(device, &bytes(&keys)),
                filled(device, &bytes(&values)),
            );
            device
                .run(&[kernels
                    .dflash_attention_f16(
                        (heads as u32, kv_heads as u32, width as u32),
                        (first as u32, block as u32, base as u32),
                        (behind, ahead),
                        &q,
                        &k,
                        &v,
                        &mut output,
                    )
                    .expect("a dispatch")])
                .expect("it runs");
            let got: Vec<f32> = output.as_bytes()[..block * heads * width * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect();
            for row in 0..block {
                for head in 0..heads {
                    let key_head = head / (heads / kv_heads);
                    let at = |physical: usize| (physical * kv_heads + key_head) * width;
                    let own = &query[(row * heads + head) * width..][..width];
                    let logical = first + row;
                    let seen: Vec<(usize, f64)> = (0..rows)
                        .filter(|physical| {
                            let position = physical + base;
                            logical.saturating_sub(position) <= behind as usize
                                && position.saturating_sub(logical) <= ahead as usize
                        })
                        .map(|physical| {
                            let score: f64 = own
                                .iter()
                                .zip(&keys[at(physical)..])
                                .map(|(q, k)| f64::from(*q) * f64::from(*k))
                                .sum();
                            (physical, score / (width as f64).sqrt())
                        })
                        .collect();
                    let most = seen.iter().map(|one| one.1).fold(f64::MIN, f64::max);
                    let total: f64 = seen.iter().map(|one| (one.1 - most).exp()).sum();
                    let want: Vec<f64> = (0..width)
                        .map(|column| {
                            seen.iter()
                                .map(|(physical, score)| {
                                    (score - most).exp() / total
                                        * f64::from(values[at(*physical) + column])
                                })
                                .sum()
                        })
                        .collect();
                    let largest = want
                        .iter()
                        .fold(0.0_f64, |most, value| most.max(value.abs()));
                    let answered = &got[(row * heads + head) * width..][..width];
                    for (column, (got, want)) in answered.iter().zip(&want).enumerate() {
                        assert!(
                            (f64::from(*got) - want).abs() <= 2e-5 * largest,
                            "{heads}/{kv_heads}x{width} at {first} from {base}: row {row} head {head} column {column}: \
                             {got} for {want}"
                        );
                    }
                }
            }
        }
    }
}

/// **`top_candidates_f32` and the host's merge of its slices answer the selector's sixteen candidates bit for bit**
/// (`test_support::top_candidates`, the definition): 420 seeded rows of `pick_case`'s fourteen kinds (ties, both zeros, NaN
/// anywhere or everywhere, runs and rows of negative infinity, subnormals, the maximum last) and 60 rows whose best words
/// all fall in one thread's stride or stand side by side, at widths under sixteen, at the threadgroup's and the slice's
/// edges and at the served vocabularies; every word and every value's bits compared, a row alone and among seven others,
/// read whole and as two ranges of its words.
///
/// **Mutation.** Take a NaN or negative infinity, keep the later of equal words, offer a taken word again, read again
/// another stride than the taken word's, end a stride at its first 32 elements, or merge a range's words without its first:
/// this fails.
#[test]
#[ignore = "opens the Metal device"]
fn top_candidates_are_the_sixteen_best_of_the_rule_bit_for_bit() {
    use crate::{dspine::top_candidate_bytes, kernels::merged_candidates};
    let Opened {
        device, kernels, ..
    } = &open!();
    let answers_of = |rows: &[&[f32]]| -> Vec<Vec<u8>> {
        let (count, width) = (rows.len(), rows[0].len());
        let bytes: Vec<u8> = rows.iter().flat_map(|row| f32_bytes(row)).collect();
        let logits = filled(device, &bytes);
        let mut answers = device
            .allocate(top_candidate_bytes(count, width))
            .expect("the answers");
        device
            .run(&[kernels
                .picks
                .top_candidates_f32((count as u32, width as u32), &logits, &mut answers)
                .expect("a dispatch")])
            .expect("it runs");
        answers.as_bytes()[..top_candidate_bytes(count, width)]
            .chunks_exact(top_candidate_bytes(1, width))
            .map(<[u8]>::to_vec)
            .collect()
    };
    let bits = |row: [(u32, f32); 16]| row.map(|(word, value)| (word, value.to_bits())).to_vec();
    let mut numbers = Numbers(0x7069_636b);
    let widths = [
        1_usize, 7, 15, 16, 17, 33, 1_023, 1_025, 2_049, 32_768, 32_769, 33_000, 151_936, 248_320,
        262_144,
    ];
    for (case, width) in widths.into_iter().cycle().take(60).enumerate() {
        let mut rows: Vec<Vec<f32>> = (0..7)
            .map(|offset| pick_case(&mut numbers, width, (case as u64 * 7 + offset) % 14))
            .collect();
        // the best twenty in one thread's slice, then side by side
        let step = if case % 2 == 0 { 1_024 } else { 1 };
        let mut row: Vec<f32> = (0..width).map(|_| numbers.signed_unit()).collect();
        let first = (numbers.next() % width as u64) as usize % 1_024;
        for (k, value) in row
            .iter_mut()
            .skip(first)
            .step_by(step)
            .take(20)
            .enumerate()
        {
            *value = 2.0 + (k % 5) as f32;
        }
        rows.push(row);
        let all: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        let together = answers_of(&all);
        let cut = width / 3;
        let parts = (cut > 0).then(|| {
            let of = |range: std::ops::Range<usize>| {
                let own: Vec<&[f32]> = rows.iter().map(|row| &row[range.clone()]).collect();
                answers_of(&own)
            };
            (of(cut..width), of(0..cut))
        });
        for (index, row) in rows.iter().enumerate() {
            let (words, values) = crate::test_support::top_candidates(row, width, 1);
            let want: Vec<(u32, u32)> = words
                .into_iter()
                .zip(values.iter().map(|value| value.to_bits()))
                .collect();
            let named = format!("width {width} case {case} row {index}");
            assert_eq!(
                bits(merged_candidates([(0, &together[index][..])])),
                want,
                "{named}"
            );
            assert_eq!(answers_of(&[row])[0], together[index], "{named}: alone");
            if let Some((behind, ahead)) = &parts {
                let ranges = [(cut as u32, &behind[index][..]), (0, &ahead[index][..])];
                assert_eq!(bits(merged_candidates(ranges)), want, "{named}: two ranges");
            }
        }
    }
}

/// The 32 bytes of one `SampleParams` record of `params`, as `sample_rows_f32` reads it.
pub(crate) fn sample_params_bytes(
    params: &tenta_device::plugin::repr::SamplingParamsRepr,
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(32);
    bytes.extend(params.scale().to_le_bytes());
    bytes.extend(params.mass().to_le_bytes());
    bytes.extend(params.top_k.to_le_bytes());
    bytes.extend(params.soft_cap.to_bits().to_le_bytes());
    bytes.extend(params.seed.to_le_bytes());
    bytes.extend(params.position.to_le_bytes());
    bytes
}

/// **Draws `rows` (one width) on the device**, the rows named in the order `order`, each under its
/// own parameters: each draw's 16 record bytes, in `order`'s order.
fn device_samples(
    Opened {
        device, kernels, ..
    }: &Opened,
    rows: &[Vec<f32>],
    order: &[u32],
    params: &[tenta_device::plugin::repr::SamplingParamsRepr],
) -> Vec<Vec<u8>> {
    let width = rows[0].len();
    let values: Vec<u8> = rows.iter().flat_map(|row| f32_bytes(row)).collect();
    let values = filled(device, &values);
    // The list: the indices, padded to an eight-byte boundary, then the parameters.
    let mut list: Vec<u8> = order.iter().flat_map(|index| index.to_le_bytes()).collect();
    while !list.len().is_multiple_of(8) {
        list.push(0);
    }
    let params_offset = list.len() as u32;
    list.extend(params.iter().flat_map(sample_params_bytes));
    let list = filled(device, &list);
    let shape =
        SampleShape::new(order.len() as u32, width as u32, 0, 0, params_offset).expect("a shape");
    let mut output = device.allocate(shape.output_bytes()).expect("the records");
    let mut values = values;
    // a capped record's row is capped in place first, as `encode_picks` orders the two
    if params.iter().any(|params| params.soft_cap.to_bits() != 0) {
        device
            .run(&[kernels
                .picks
                .soft_cap_rows_f32(shape, &mut values, &list)
                .expect("a dispatch")])
            .expect("it runs");
    }
    device
        .run(&[kernels
            .picks
            .sample_rows_f32(shape, &values, &list, &mut output)
            .expect("a dispatch")])
        .expect("it runs");
    output
        .as_bytes()
        .as_chunks::<16>()
        .0
        .iter()
        .map(|record| record.to_vec())
        .collect()
}

/// The 16 bytes of `SampledPickRepr::of_row(row, params)`, as the kernel writes a record.
fn sampled_record_of(
    row: &[f32],
    params: &tenta_device::plugin::repr::SamplingParamsRepr,
) -> Vec<u8> {
    let want = tenta_device::plugin::repr::SampledPickRepr::of_row(row, params);
    [want.token, want.candidates, want.draws, want.reserved]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect()
}

/// **`sample_rows_f32` is `SampledPickRepr::of_row` bit for bit** (ABI 45 group 42, the one
/// definition of the draw): rows of fourteen kinds (ties, both zeros, NaN anywhere, nothing but
/// NaN, runs of negative infinity, a positive infinity, subnormals, the maximum last) at widths
/// from 1 to 248,320, each under temperatures 0.1 to 2, nucleus masses 1e-6 to 1, top-k bounds 0, 1,
/// 3 and 40 and seeds and counters of its own; all 16 bytes compared. The rows of a width are drawn
/// together in a shuffled order, each under its own parameters, and each alone, and the answers are
/// the same bytes.
///
/// **Mutation.** Another generator word, a draw order by thread block instead of by lane, a nucleus
/// that stops one element early or late, a top-k that counts from one, a weight polynomial
/// evaluated with unfused operations, or a threadgroup cut by the number of rows: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn sample_rows_answer_the_sampled_pick_definition_bit_for_bit() {
    use tenta_device::plugin::repr::SamplingParamsRepr;
    let opened = &open!();
    let mut numbers = Numbers(0x5eed_00b2);
    let sets: [(f32, f32, u32); 8] = [
        (1.0, 0.95, 20),
        (0.1, 1.0, 0),
        (2.0, 0.5, 3),
        (0.7, 0.8, 40),
        (1.0, 1.0, 1),
        (1.0, 1.0e-6, 0),
        (1.5, 0.99, 0),
        (0.3, 0.9, 5),
    ];
    let widths = [
        1_usize, 2, 7, 255, 256, 257, 1_023, 1_025, 5_000, 32_000, 100_003, 248_320,
    ];
    let mut checked = 0;
    for (case, width) in widths.into_iter().enumerate() {
        let rows: Vec<Vec<f32>> = (0..3)
            .map(|offset| pick_case(&mut numbers, width, (case as u64 * 3 + offset) % 14))
            .collect();
        for (set, &(temperature, top_p, top_k)) in sets.iter().enumerate() {
            let params: Vec<SamplingParamsRepr> = (0..3)
                .map(|row| SamplingParamsRepr {
                    temperature,
                    top_p,
                    top_k,
                    soft_cap: 0.0,
                    seed: numbers.next(),
                    position: (case * 8 + set) as u64 * 3 + row,
                })
                .collect();
            let order = [2_u32, 0, 1];
            let together = device_samples(
                opened,
                &rows,
                &order,
                &order.map(|index| params[index as usize]),
            );
            for (position, &index) in order.iter().enumerate() {
                let (row, own) = (&rows[index as usize], &params[index as usize]);
                let want = sampled_record_of(row, own);
                assert_eq!(
                    together[position], want,
                    "width {width} case {case} set {set} row {index} {row:?} {own:?}"
                );
                let alone = device_samples(opened, &rows, &[index], &[*own]);
                assert_eq!(
                    alone[0], want,
                    "width {width} case {case} set {set} row {index}: alone"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 12 * 8 * 3);
}

/// **`soft_cap_rows_f32` is `tenta_numerics::tenta_soft_cap` bit for bit** (`tenta-soft-cap` v2, ABI 71): every 251st
/// binary32 (17,111,424 values: every sign, exponent and both infinities), NaNs of several payloads, both zeros, the
/// subnormals' ends, `f32::MAX` and `MIN`, eight ulps on each side of `2^-12`, 0.625 and 9.5 times the cap (the
/// definition's branch points), both signs, and values whose quotient lands by a half step of the subnormal grid, under caps 30 (Gemma 4's), 4, 0.5 and 0.001; every element compared by its
/// bits. A row whose record carries no cap is left as it was.
///
/// **Mutation.** A fused multiply-add anywhere in the definition, `precise::tanh` in place of its steps, a quotient by
/// the reciprocal, or the saturation taken at 9 instead of 9.5: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_soft_cap_on_the_card_is_the_definitions_bits() {
    use tenta_device::plugin::repr::SamplingParamsRepr;
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut sweep: Vec<f32> = (0..=u32::MAX / 251)
        .map(|n| f32::from_bits(n * 251))
        .collect();
    sweep.extend([
        0.0f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7F80_0001),
        f32::from_bits(0xFFC0_1234),
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x007F_FFFF),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
    ]);
    let width = 65_536_usize;
    let mut differ_total = 0_usize;
    for cap in [30.0_f32, 4.0, 0.5, 0.001] {
        let mut values = sweep.clone();
        for edge in [
            tenta_numerics::TANH_F32_SMALL_BITS,
            tenta_numerics::TANH_F32_NEAR_BITS,
            tenta_numerics::TANH_F32_SATURATION_BITS,
        ] {
            let at = f32::from_bits(edge) * cap;
            let (mut up, mut down) = (at, at);
            for _ in 0..8 {
                values.extend([up, down, -up, -down]);
                up = up.next_up();
                down = down.next_down();
            }
        }
        // quotients that land on or beside a half step of the subnormal grid (2^-149), and a carry into the least
        // normal: x = cap * (n + 1/2) * 2^-149 for small n, then its neighbours
        // (exactly a tie where the cap's bits allow it, as under 4 and 30; the nearest binary32 otherwise)
        for n in [0_u32, 1, 2, 3, 0x7f_fffe, 0x7f_ffff] {
            let at = (f64::from(cap) * (f64::from(n) + 0.5) * 2_f64.powi(-149)) as f32;
            values.extend([at, at.next_up(), at.next_down(), -at]);
        }
        values.resize(values.len().div_ceil(width) * width, 1.0);
        let rows = values.len() / width;
        // one more row, under no cap: it must come back as it went
        let plain: Vec<f32> = (0..width)
            .map(|n| f32::from_bits(n as u32 * 65_521))
            .collect();
        let mut buffer = filled(
            device,
            &values
                .iter()
                .chain(&plain)
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let capped = SamplingParamsRepr {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            soft_cap: cap,
            seed: 1,
            position: 0,
        };
        let uncapped = SamplingParamsRepr {
            soft_cap: 0.0,
            ..capped
        };
        let mut list: Vec<u8> = (0..=rows as u32).flat_map(u32::to_le_bytes).collect();
        while !list.len().is_multiple_of(8) {
            list.push(0);
        }
        let params_offset = list.len() as u32;
        list.extend((0..rows).flat_map(|_| sample_params_bytes(&capped)));
        list.extend(sample_params_bytes(&uncapped));
        let list = filled(device, &list);
        let shape =
            SampleShape::new(rows as u32 + 1, width as u32, 0, 0, params_offset).expect("a shape");
        device
            .run(&[kernels
                .picks
                .soft_cap_rows_f32(shape, &mut buffer, &list)
                .expect("a dispatch")])
            .expect("it runs");
        let got: Vec<f32> = buffer
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        let mut differ = 0_usize;
        for (value, card) in values.iter().zip(&got) {
            let want = tenta_numerics::tenta_soft_cap(*value, cap);
            if want.to_bits() != card.to_bits() {
                if differ < 8 {
                    eprintln!(
                        "cap {cap}: x {:#010x} card {:#010x} definition {:#010x}",
                        value.to_bits(),
                        card.to_bits(),
                        want.to_bits()
                    );
                }
                differ += 1;
            }
        }
        let untouched = plain
            .iter()
            .zip(&got[values.len()..])
            .all(|(want, card)| want.to_bits() == card.to_bits());
        eprintln!(
            "SOFTCAP cap {cap}: {} values over {rows} rows, {differ} differ, the uncapped row untouched: {untouched}",
            values.len()
        );
        assert!(untouched, "cap {cap}: a row with no cap was changed");
        differ_total += differ;
    }
    assert_eq!(
        differ_total, 0,
        "the card's soft-cap is not the definition's bits"
    );
}

/// **A capped sampled pick is the draw of the capped row** (`SampledPickRepr::of_row`, which caps the row first): rows of
/// fourteen kinds at widths 257 to 262,144 under caps 30, 4, 0.5 and none, several temperatures, nucleus masses and
/// top-k bounds, drawn together in one pass beside uncapped rows and each alone; all 16 record bytes compared.
///
/// **Mutation.** Skip the cap, cap after the peak is found, or cap the uncapped rows of the same pass: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_capped_sampled_pick_is_the_draw_of_the_capped_row() {
    use tenta_device::plugin::repr::SamplingParamsRepr;
    let opened = &open!();
    let mut numbers = Numbers(0x5eed_5c47);
    let sets: [(f32, f32, u32); 4] = [(1.0, 1.0, 0), (0.7, 0.95, 40), (1.5, 0.9, 0), (0.3, 0.8, 5)];
    let mut checked = 0;
    let mut moved = 0;
    for (case, width) in [257_usize, 4_099, 65_537, 262_144].into_iter().enumerate() {
        let rows: Vec<Vec<f32>> = (0..4)
            .map(|offset| {
                // logits of a head's range, so the cap bends them
                pick_case(&mut numbers, width, (case as u64 * 4 + offset) % 14)
                    .into_iter()
                    .map(|value| value * 40.0)
                    .collect()
            })
            .collect();
        for (set, &(temperature, top_p, top_k)) in sets.iter().enumerate() {
            let params: Vec<SamplingParamsRepr> = [30.0_f32, 4.0, 0.5, 0.0]
                .iter()
                .enumerate()
                .map(|(row, &soft_cap)| SamplingParamsRepr {
                    temperature,
                    top_p,
                    top_k,
                    soft_cap,
                    seed: numbers.next(),
                    position: (case * 4 + set) as u64 * 4 + row as u64,
                })
                .collect();
            let order = [3_u32, 1, 0, 2];
            let together = device_samples(
                opened,
                &rows,
                &order,
                &order.map(|index| params[index as usize]),
            );
            for (position, &index) in order.iter().enumerate() {
                let (row, own) = (&rows[index as usize], &params[index as usize]);
                let want = sampled_record_of(row, own);
                assert_eq!(
                    together[position], want,
                    "width {width} case {case} set {set} row {index} {own:?}"
                );
                let alone = device_samples(opened, &rows, &[index], &[*own]);
                assert_eq!(alone[0], want, "width {width} set {set} row {index}: alone");
                let raw = sampled_record_of(
                    row,
                    &SamplingParamsRepr {
                        soft_cap: 0.0,
                        ..*own
                    },
                );
                moved += usize::from(own.soft_cap != 0.0 && raw != want);
                checked += 1;
            }
        }
    }
    eprintln!("SOFTCAPPICK {checked} picks equal the definition, the cap moved {moved} draws");
    assert_eq!(checked, 4 * 4 * 4);
    assert!(
        moved > 0,
        "no draw moved under a cap: the rows do not test it"
    );
}

/// Timing diagnostic (prints `SAMPLETIME`): 32 rows of a 248,320-wide vocabulary with a few boosted
/// tokens, the greedy pick against the sampled pick, microseconds a call.
#[test]
#[ignore = "a timing diagnostic"]
fn sample_rows_time_against_pick_rows() {
    use tenta_device::plugin::repr::SamplingParamsRepr;
    let opened = &open!();
    let Opened {
        device, kernels, ..
    } = opened;
    let mut numbers = Numbers(0x5eed_71e1);
    let width = 248_320_usize;
    for count in [8_usize, 32] {
        let rows: Vec<Vec<f32>> = (0..count)
            .map(|_| {
                let mut row: Vec<f32> = (0..width).map(|_| numbers.signed_unit() * 3.0).collect();
                for _ in 0..6 {
                    let at = (numbers.next() % width as u64) as usize;
                    row[at] += 12.0 + (numbers.next() % 4) as f32;
                }
                row
            })
            .collect();
        let order: Vec<u32> = (0..count as u32).collect();
        let params: Vec<SamplingParamsRepr> = order
            .iter()
            .map(|&row| SamplingParamsRepr {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                soft_cap: 0.0,
                seed: numbers.next(),
                position: u64::from(row),
            })
            .collect();
        let values: Vec<u8> = rows.iter().flat_map(|row| f32_bytes(row)).collect();
        let values = filled(device, &values);
        let mut list: Vec<u8> = order.iter().flat_map(|index| index.to_le_bytes()).collect();
        while !list.len().is_multiple_of(8) {
            list.push(0);
        }
        let params_offset = list.len() as u32;
        list.extend(params.iter().flat_map(sample_params_bytes));
        let list = filled(device, &list);
        let sample_shape =
            SampleShape::new(count as u32, width as u32, 0, 0, params_offset).expect("a shape");
        let mut sampled = device
            .allocate(sample_shape.output_bytes())
            .expect("records");
        let indices = filled(
            device,
            &order
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let pick_shape =
            PickShape::new(count as u32, width as u32, PickRecord::Whole).expect("a shape");
        let mut picked = device.allocate(pick_shape.output_bytes()).expect("records");
        for (name, sample) in [("greedy", false), ("sampled", true)] {
            let mut best = f64::MAX;
            for round in 0..12 {
                let started = std::time::Instant::now();
                let dispatch = if sample {
                    kernels
                        .picks
                        .sample_rows_f32(sample_shape, &values, &list, &mut sampled)
                } else {
                    kernels
                        .picks
                        .pick_rows_f32(pick_shape, &values, &indices, &mut picked)
                }
                .expect("a dispatch");
                device.run(&[dispatch]).expect("it runs");
                if round > 1 {
                    best = best.min(started.elapsed().as_secs_f64());
                }
            }
            eprintln!("SAMPLETIME rows {count} {name}: {:.0} us", best * 1e6);
        }
    }
}

/// **A pick names only rows the values hold**: an index past them is refused before anything is
/// encoded.
#[test]
#[ignore = "opens the Metal device"]
fn pick_rows_refuse_a_row_outside_the_values() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let values = filled(device, &f32_bytes(&[1.0; 6]));
    let indices = filled(device, &[1_u32, 2].map(u32::to_le_bytes).concat());
    let mut output = device.allocate(32).expect("the records");
    let shape = PickShape::new(2, 3, PickRecord::Whole).expect("two rows of three");
    assert!(matches!(
        kernels
            .picks
            .pick_rows_f32(shape, &values, &indices, &mut output),
        Err(MetalError::InvalidShape {
            kernel: "pick_rows_f32",
            ..
        })
    ));
}

#[test]
#[ignore = "opens the Metal device"]
fn gathered_rows_match_the_references_decoding() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_0007);
    for format in [BlockFormat::Q4K, BlockFormat::Q5K, BlockFormat::Q6K] {
        let (vocabulary, columns) = (37u32, 512u32);
        let tokens = [0u32, 36, 5, 5, 17];
        let shape =
            GatherShape::new(format, vocabulary, columns, tokens.len() as u32).expect("a shape");
        let matrix = block_matrix(&mut numbers, format, vocabulary, columns);
        let table = filled(device, &matrix);
        let token_buffer = filled(
            device,
            &tokens
                .iter()
                .flat_map(|token| token.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let mut output = device.allocate(shape.output_bytes()).expect("a buffer");
        device
            .run(&[kernels
                .gather_rows_f32(shape, &table, &token_buffer, &mut output)
                .expect("a dispatch")])
            .expect("it runs");
        let gpu = read_f32s(&output);
        let row_bytes = matrix.len() / vocabulary as usize;
        for (slot, token) in tokens.iter().enumerate() {
            let row = &matrix[*token as usize * row_bytes..(*token as usize + 1) * row_bytes];
            for (block_index, block) in row.chunks_exact(format.block_bytes()).enumerate() {
                let expected = decoded(format, block);
                // Q6_K forms each weight with the reference's own two products: bit for bit. Q4_K
                // may fuse `scale q - minimum`: one rounding of its two terms.
                let tolerance = match format {
                    BlockFormat::Q4K | BlockFormat::Q5K => {
                        let d = fp16_to_f32(u16::from_le_bytes([block[0], block[1]])).abs();
                        let dmin = fp16_to_f32(u16::from_le_bytes([block[2], block[3]])).abs();
                        let top = if format == BlockFormat::Q5K {
                            31.0
                        } else {
                            15.0
                        };
                        UNIT_ROUNDOFF * (63.0 * top * d + 63.0 * dmin)
                    }
                    _ => 0.0,
                };
                let start = slot * columns as usize + block_index * 256;
                for (element, expected) in expected.iter().enumerate() {
                    let got = gpu[start + element];
                    assert!(
                        (got - expected).abs() <= tolerance,
                        "{format:?} token {token} element {}: {got} against {expected}",
                        block_index * 256 + element
                    );
                }
            }
        }
        assert!(output.padding().iter().all(|byte| *byte == 0));

        let outside = filled(device, &vocabulary.to_le_bytes());
        let one = GatherShape::new(format, vocabulary, columns, 1).expect("a shape");
        let mut small = device.allocate(one.output_bytes()).expect("a buffer");
        match kernels.gather_rows_f32(one, &table, &outside, &mut small) {
            Err(MetalError::InvalidShape {
                kernel: "rows_f32", ..
            }) => {}
            other => panic!(
                "a token outside the vocabulary is refused, not {:?}",
                other.err()
            ),
        }
    }
}

#[test]
#[ignore = "opens the Metal device"]
fn attention_matches_the_reference_within_its_operand_bound() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_0008);
    // Decode is one query row after `history` cached rows; prefill is several rows, each attending
    // causally to its own position. `factor` 2 gives the kernel twice the reference's scale and
    // the reference a query doubled element by element: both doublings are exact, so the scores
    // agree, and a kernel that ignored the scale it is given would not.
    for (query_heads, kv_heads, width, tokens, history, factor) in [
        (8u32, 2u32, 128u32, 1u32, 0u32, 1.0f32),
        (8, 2, 128, 1, 6, 1.0),
        (8, 2, 128, 1, 999, 1.0),
        (4, 4, 256, 1, 512, 1.0),
        (6, 1, 80, 1, 32, 1.0),
        (8, 2, 128, 1, 64, 2.0),
        (8, 2, 128, 5, 3, 1.0),
        (24, 4, 256, 40, 0, 1.0),
        (6, 3, 80, 9, 17, 2.0),
    ] {
        let reference_scale = 1.0 / (width as f32).sqrt();
        let shape = AttentionShape::new(
            query_heads,
            kv_heads,
            width,
            tokens,
            history,
            factor * reference_scale,
        )
        .expect("a shape");
        let positions = (history + tokens) as usize;
        let query: Vec<f32> = (0..tokens * query_heads * width)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let cache_elements = positions * (kv_heads * width) as usize;
        let keys: Vec<f32> = (0..cache_elements)
            .map(|_| numbers.signed_unit() * 2.0)
            .collect();
        let values: Vec<f32> = (0..cache_elements).map(|_| numbers.signed_unit()).collect();
        let query_buffer = filled(device, &f32_bytes(&query));
        let key_buffer = filled(device, &f32_bytes(&keys));
        let value_buffer = filled(device, &f32_bytes(&values));
        let outputs = query.len();
        let mut output = filled(device, &f32_bytes(&vec![sentinel(); outputs + TAIL]));
        device
            .run(&[kernels
                .attention_f32(
                    shape,
                    &query_buffer,
                    &key_buffer,
                    &value_buffer,
                    &mut output,
                )
                .expect("a dispatch")])
            .expect("it runs");
        let gpu = read_f32s(&output);
        assert_tail_untouched(&gpu, outputs);

        let width = width as usize;
        let group = (query_heads / kv_heads) as usize;
        for token in 0..tokens as usize {
            let visible = history as usize + token + 1;
            for head in 0..query_heads as usize {
                let kv = head / group;
                let gather = |cache: &[f32]| -> Vec<f32> {
                    (0..visible)
                        .flat_map(|position| {
                            let start = (position * kv_heads as usize + kv) * width;
                            cache[start..start + width].to_vec()
                        })
                        .collect()
                };
                let (head_keys, head_values) = (gather(&keys), gather(&values));
                let row = (token * query_heads as usize + head) * width;
                let q: Vec<f32> = query[row..row + width]
                    .iter()
                    .map(|value| value * factor)
                    .collect();
                let mut expected = vec![0.0f32; width];
                attend(&q, &head_keys, &head_values, visible, &mut expected);

                // Bound: each score is a `width`-term dot product, off by at most `2 width u` of
                // its magnitude; a score error moves its weight relatively by about twice itself;
                // the exponentials, rescalings and the final division add
                // `visible + width + 16` roundings. The output error is that relative error of
                // the weighted magnitudes.
                let dot = |key: &[f32]| q.iter().zip(key).map(|(a, b)| a * b).sum::<f32>();
                let magnitude =
                    |key: &[f32]| q.iter().zip(key).map(|(a, b)| (a * b).abs()).sum::<f32>();
                let scores: Vec<f32> = head_keys
                    .chunks_exact(width)
                    .map(|key| reference_scale * dot(key))
                    .collect();
                let largest = head_keys
                    .chunks_exact(width)
                    .map(|key| reference_scale * magnitude(key))
                    .fold(0.0f32, f32::max);
                let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exponentials: Vec<f32> =
                    scores.iter().map(|score| (score - maximum).exp()).collect();
                let denominator: f32 = exponentials.iter().sum();
                let score_error = largest * 2.0 * width as f32 * UNIT_ROUNDOFF;
                let relative = 4.0 * score_error
                    + 4.0 * (visible as f32 + width as f32 + 16.0) * UNIT_ROUNDOFF;
                for element in 0..width {
                    let weighted: f32 = exponentials
                        .iter()
                        .zip(head_values.chunks_exact(width))
                        .map(|(weight, value)| weight / denominator * value[element].abs())
                        .sum();
                    let got = gpu[row + element];
                    assert!(
                        (got - expected[element]).abs() <= relative * weighted + f32::MIN_POSITIVE,
                        "{query_heads}/{kv_heads}x{width}, {tokens} rows after {history}: \
                         token {token} head {head} element {element}: {got} against {}",
                        expected[element]
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "opens the Metal device"]
fn kv_append_copies_rows_and_nothing_else() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_000a);
    let (row_elements, capacity) = (4 * 256u32, 12usize);
    for (first_row, tokens) in [(0u32, 1u32), (5, 3), (11, 1), (0, 12)] {
        let shape = AppendShape::new(row_elements, first_row, tokens).expect("a shape");
        let rows: Vec<f32> = (0..tokens * row_elements)
            .map(|_| numbers.signed_unit())
            .collect();
        let source = filled(device, &f32_bytes(&rows));
        let mut cache = filled(
            device,
            &f32_bytes(&vec![sentinel(); capacity * row_elements as usize]),
        );
        device
            .run(&[kernels
                .kv_append_f32(shape, &source, &mut cache)
                .expect("a dispatch")])
            .expect("it runs");
        let gpu = read_f32s(&cache);
        let start = first_row as usize * row_elements as usize;
        let end = start + rows.len();
        assert_eq!(gpu[start..end], rows[..], "the rows are copied bit for bit");
        for (index, value) in gpu.iter().enumerate() {
            if !(start..end).contains(&index) {
                assert_eq!(
                    value.to_bits(),
                    sentinel().to_bits(),
                    "element {index} was written"
                );
            }
        }
    }
    let shape = AppendShape::new(row_elements, 11, 2).expect("a shape");
    let source = device.allocate(shape.source_bytes()).expect("a buffer");
    let mut short = device
        .allocate(capacity * row_elements as usize * 4)
        .expect("a buffer");
    assert_eq!(
        kernels.kv_append_f32(shape, &source, &mut short).err(),
        Some(MetalError::BufferTooSmall {
            argument: "cache",
            needed: 13 * 1_024 * 4,
            actual: 12 * 1_024 * 4,
        })
    );
}

#[test]
#[ignore = "opens the Metal device"]
fn l2_norm_matches_the_reference() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_000b);
    // The last case is below epsilon, where the divisor is clamped rather than offset.
    for (rows, width, amplitude) in [
        (1u32, 128u32, 1.0f32),
        (33, 128, 3.0),
        (5, 80, 1.0),
        (4, 128, 1e-8),
    ] {
        let shape = L2NormShape::new(rows, width, 1e-6).expect("a shape");
        let values: Vec<f32> = (0..rows * width)
            .map(|_| numbers.signed_unit() * amplitude)
            .collect();
        let mut stored = values.clone();
        stored.extend(std::iter::repeat_n(12_345.0f32, TAIL));
        let mut buffer = filled(device, &f32_bytes(&stored));
        device
            .run(&[kernels.l2_norm_f32(shape, &mut buffer).expect("a dispatch")])
            .expect("it runs");
        let gpu = read_f32s(&buffer);
        assert!(gpu[values.len()..].iter().all(|value| *value == 12_345.0));
        let relative = (width as f32 / 2.0 + 8.0) * 2.0 * UNIT_ROUNDOFF;
        for (row, chunk) in values.chunks_exact(width as usize).enumerate() {
            let mut expected = chunk.to_vec();
            l2_norm(&mut expected, 1e-6);
            for (column, expected) in expected.iter().enumerate() {
                let got = gpu[row * width as usize + column];
                assert!(
                    (got - expected).abs() <= relative * expected.abs() + f32::MIN_POSITIVE,
                    "row {row} column {column}: {got} against {expected}"
                );
            }
        }
    }
}

/// **A row holding a NaN or an infinity never moves a finite row's bits, and answers a value that is not a
/// number** (the NaN lesson of the AMD FP8 prompt mode, ADR-0063 amendment of 2026-11-08): `rms_norm_f32`,
/// `l2_norm_f32` and the W8A8 activation quantizer `quantize_act_q8_blocks` run over rows 0..3 where rows 1 and 3 hold
/// a NaN and an infinity, at widths where many threads of a row own no element (77, 1,000) and a width that
/// fills them (5,120; the quantizer at that width alone, its blocks being 32 columns). The output buffers start as NaN,
/// and a dispatch over rows of nothing but NaN runs just before each one so the threadgroup memory it leaves behind is
/// NaN too. Rows 0 and 2 must equal, bit for bit, the same rows of a run whose other rows are finite, and the
/// quantizer's scale of the block holding a NaN is a NaN (not the one a finite block of zeros gets).
///
/// **Mutation.** A `max` that drops a NaN (the library `max`), a lane that feeds a register it never
/// wrote into a sum, or a partial sum read past the groups that wrote one: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_row_with_no_number_never_moves_a_finite_rows_bits() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_0a11);
    let nan = f32::NAN;
    for columns in [77u32, 1_000, 5_120] {
        let rows = 4u32;
        let width = columns as usize;
        let finite: Vec<f32> = (0..rows * columns)
            .map(|_| numbers.signed_unit() * 4.0)
            .collect();
        let mut broken = finite.clone();
        broken[width + width / 2] = nan;
        broken[3 * width + 1] = f32::INFINITY;
        let weight: Vec<f32> = (0..columns)
            .map(|_| 0.5 + numbers.signed_unit().abs())
            .collect();
        let weight = filled(device, &f32_bytes(&weight));
        let poison_input = filled(device, &f32_bytes(&vec![nan; (rows * columns) as usize]));
        let shape = RmsNormShape::new(rows, columns, 1e-6).expect("a valid shape");
        let l2_shape = L2NormShape::new(rows, columns, 1e-6).expect("a shape");
        let elements = (rows * columns) as usize;

        let run_rms = |values: &[f32]| -> Vec<f32> {
            let input = filled(device, &f32_bytes(values));
            let mut poison_output = filled(device, &f32_bytes(&vec![nan; elements]));
            let mut output = filled(device, &f32_bytes(&vec![nan; elements]));
            device
                .run(&[
                    kernels
                        .rms_norm_f32(shape, &poison_input, &weight, &mut poison_output)
                        .expect("a dispatch"),
                    kernels
                        .rms_norm_f32(shape, &input, &weight, &mut output)
                        .expect("a dispatch"),
                ])
                .expect("it runs");
            read_f32s(&output)
        };
        let run_l2 = |values: &[f32]| -> Vec<f32> {
            let mut poison = filled(device, &f32_bytes(&vec![nan; elements]));
            let mut buffer = filled(device, &f32_bytes(values));
            device
                .run(&[
                    kernels
                        .l2_norm_f32(l2_shape, &mut poison)
                        .expect("a dispatch"),
                    kernels
                        .l2_norm_f32(l2_shape, &mut buffer)
                        .expect("a dispatch"),
                ])
                .expect("it runs");
            read_f32s(&buffer)
        };
        let same = |name: &str, with: &[f32], without: &[f32]| {
            for row in [0usize, 2] {
                let range = row * width..(row + 1) * width;
                let a: Vec<u32> = with[range.clone()].iter().map(|v| v.to_bits()).collect();
                let b: Vec<u32> = without[range].iter().map(|v| v.to_bits()).collect();
                assert_eq!(a, b, "{name}: row {row} moved at width {columns}");
            }
            for row in [1usize, 3] {
                assert!(
                    with[row * width..(row + 1) * width]
                        .iter()
                        .any(|v| !v.is_finite()),
                    "{name}: row {row} at width {columns} answered only numbers"
                );
            }
        };
        same("rms_norm_f32", &run_rms(&broken), &run_rms(&finite));
        same("l2_norm_f32", &run_l2(&broken), &run_l2(&finite));

        // the W8A8 product's input is quantised a 32-column block at a time
        if kernels.mpp_gemm_serves(BlockFormat::Q4K, 64, 256) && columns.is_multiple_of(32) {
            let blocks = width / 32;
            let run_quantize = |values: &[f32]| -> (Vec<u8>, Vec<f32>) {
                let input = filled(device, &f32_bytes(values));
                let poison_in = filled(device, &f32_bytes(&vec![nan; elements]));
                let poison = |count: usize| filled(device, &f32_bytes(&vec![nan; count]));
                let (mut poison_q, mut poison_s, mut poison_u) = (
                    filled(device, &vec![0x7f_u8; elements]),
                    poison(elements / 32),
                    poison(elements / 32),
                );
                let mut codes = filled(device, &vec![0x7f_u8; elements]);
                let (mut scales, mut sums) = (poison(elements / 32), poison(elements / 32));
                device
                    .run(&[
                        kernels
                            .quantize_act_q8_blocks(
                                (rows, columns),
                                &poison_in,
                                &mut poison_q,
                                &mut poison_s,
                                &mut poison_u,
                            )
                            .expect("a dispatch"),
                        kernels
                            .quantize_act_q8_blocks(
                                (rows, columns),
                                &input,
                                &mut codes,
                                &mut scales,
                                &mut sums,
                            )
                            .expect("a dispatch"),
                    ])
                    .expect("it runs");
                (codes.as_bytes()[..elements].to_vec(), read_f32s(&scales))
            };
            let (with_q, with_s) = run_quantize(&broken);
            let (without_q, without_s) = run_quantize(&finite);
            let blocks_of = |scales: &[f32], row: usize| -> Vec<u32> {
                scales[row * blocks..(row + 1) * blocks]
                    .iter()
                    .map(|scale| scale.to_bits())
                    .collect()
            };
            for row in [0usize, 2] {
                assert_eq!(
                    with_q[row * width..(row + 1) * width],
                    without_q[row * width..(row + 1) * width],
                    "quantize_act_q8_blocks: row {row} moved at width {columns}"
                );
                assert_eq!(blocks_of(&with_s, row), blocks_of(&without_s, row));
            }
            assert!(
                with_s[blocks..2 * blocks]
                    .iter()
                    .any(|scale| scale.is_nan()),
                "a NaN row's block holding it is scaled by a NaN"
            );
            assert!(
                with_s[3 * blocks..4 * blocks]
                    .iter()
                    .any(|scale| !scale.is_finite()),
                "an infinite row's block holding it is not scaled by a number"
            );
        }
    }
}

#[test]
#[ignore = "opens the Metal device"]
fn causal_convolution_matches_the_reference_and_carries_its_window() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_000c);
    // past one thread's block of tokens too (several blocks, a short last one; fewer tokens than the history; the
    // widest kernel)
    for (tokens, channels, kernel) in [
        (1u32, 64u32, 4u32),
        (7, 100, 4),
        (3, 10_240, 4),
        (5, 33, 2),
        (2, 64, 4),
        (20, 100, 4),
        (17, 33, 8),
    ] {
        let shape = ConvShape::new(tokens, channels, kernel).expect("a shape");
        let (tokens, channels, kernel) = (tokens as usize, channels as usize, kernel as usize);
        let input: Vec<f32> = (0..tokens * channels)
            .map(|_| numbers.signed_unit() * 3.0)
            .collect();
        let weight: Vec<f32> = (0..channels * kernel)
            .map(|_| numbers.signed_unit())
            .collect();
        let history: Vec<f32> = (0..(kernel - 1) * channels)
            .map(|_| numbers.signed_unit() * 3.0)
            .collect();
        let input_buffer = filled(device, &f32_bytes(&input));
        let weight_buffer = filled(device, &f32_bytes(&weight));
        let mut history_buffer = filled(device, &f32_bytes(&history));
        let mut output = filled(
            device,
            &f32_bytes(&vec![sentinel(); tokens * channels + TAIL]),
        );
        device
            .run(&[kernels
                .causal_conv_silu_f32(
                    shape,
                    &input_buffer,
                    &weight_buffer,
                    &mut history_buffer,
                    &mut output,
                )
                .expect("a dispatch")])
            .expect("it runs");
        let gpu = read_f32s(&output);
        assert_tail_untouched(&gpu, tokens * channels);

        // The reference's own loop: shift the window, write the current row last, convolve, SiLU.
        // The shift drops the window's oldest row first, so the history occupies the rows after
        // it.
        let mut window = vec![0.0f32; kernel * channels];
        window[channels..].copy_from_slice(&history);
        for token in 0..tokens {
            window.copy_within(channels.., 0);
            window[(kernel - 1) * channels..]
                .copy_from_slice(&input[token * channels..(token + 1) * channels]);
            let mut convolved = vec![0.0f32; channels];
            conv_step(&window, &weight, channels, kernel, &mut convolved);
            for (channel, sum) in convolved.iter().enumerate() {
                let expected = silu(*sum);
                // A `kernel`-term sum, then SiLU, whose slope stays below 1.1, and its `exp`,
                // division and product.
                let magnitude: f32 = (0..kernel)
                    .map(|tap| {
                        (window[tap * channels + channel] * weight[channel * kernel + tap]).abs()
                    })
                    .sum();
                let bound = 1.1 * 2.0 * (kernel as f32 + 2.0) * UNIT_ROUNDOFF * magnitude
                    + 8.0 * UNIT_ROUNDOFF * expected.abs()
                    + f32::MIN_POSITIVE;
                let got = gpu[token * channels + channel];
                assert!(
                    (got - expected).abs() <= bound,
                    "{tokens}x{channels}, kernel {kernel}: token {token} channel {channel}: \
                     {got} against {expected}"
                );
            }
        }
        assert_eq!(
            read_f32s(&history_buffer)[..(kernel - 1) * channels],
            window[channels..],
            "the history ends holding the last kernel - 1 rows, bit for bit"
        );
    }
    // a token's bits are its own window's: 37 tokens in one pass, and cut in passes of 2, 9 and 26 carrying the history,
    // answer the same outputs and the same history
    let (channels, kernel) = (96_usize, 4_usize);
    let input: Vec<f32> = (0..37 * channels)
        .map(|_| numbers.signed_unit() * 3.0)
        .collect();
    let weight: Vec<f32> = (0..channels * kernel)
        .map(|_| numbers.signed_unit())
        .collect();
    let history: Vec<f32> = (0..(kernel - 1) * channels)
        .map(|_| numbers.signed_unit() * 3.0)
        .collect();
    let weight_buffer = filled(device, &f32_bytes(&weight));
    let run = |cuts: &[usize]| -> (Vec<f32>, Vec<f32>) {
        let mut history_buffer = filled(device, &f32_bytes(&history));
        let mut outputs = Vec::new();
        let mut from = 0;
        for cut in cuts {
            let rows = &input[from * channels..(from + cut) * channels];
            let input_buffer = filled(device, &f32_bytes(rows));
            let mut output = filled(device, &f32_bytes(&vec![0.0; rows.len()]));
            let shape =
                ConvShape::new(*cut as u32, channels as u32, kernel as u32).expect("a shape");
            device
                .run(&[kernels
                    .causal_conv_silu_f32(
                        shape,
                        &input_buffer,
                        &weight_buffer,
                        &mut history_buffer,
                        &mut output,
                    )
                    .expect("a dispatch")])
                .expect("it runs");
            outputs.extend(read_f32s(&output)[..rows.len()].to_vec());
            from += cut;
        }
        (
            outputs,
            read_f32s(&history_buffer)[..(kernel - 1) * channels].to_vec(),
        )
    };
    let whole = run(&[37]);
    let cut = run(&[2, 9, 26]);
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&whole.0),
        bits(&cut.0),
        "the outputs cut in three passes"
    );
    assert_eq!(
        bits(&whole.1),
        bits(&cut.1),
        "the history cut in three passes"
    );
}

/// One recurrence case: the reference's loop over tokens and heads, and beside it the same
/// recurrence over magnitudes in f64. Every rounding of the f32 computation is bounded relative to
/// the magnitude of the quantity it rounds, so `4 (2 width + 32) steps u` of the magnitude bounds
/// the difference between two orderings of it. The `+ 32` per step also assumes the CPU's and the
/// GPU's `exp`, `log` and sigmoid agree within a few units in the last place over the gates drawn
/// here; a gate far larger than these would move the decay by `|gate|` times that error.
struct DeltaCase {
    tokens: usize,
    key_heads: usize,
    value_heads: usize,
    width: usize,
    gates: GateRange,
}

/// Where `alpha + dt_bias` lies, and so which form of softplus the gate takes.
#[derive(Clone, Copy)]
enum GateRange {
    /// Within ±4: `log(1 + e^x)`.
    Moderate,
    /// 21 to 30, with a small `ssm_a` so the decay stays between about 0.55 and 0.81: the
    /// large-argument branch, whose wrong body (`2x`, `0`, `x + 0.01`) shows in the output.
    /// Moving the threshold within about 15 to 20 moves the result by an ulp or so, below the
    /// bound, since `log(1 + e^x)` and `x` agree to that there.
    Large,
    /// 91 to 99, past where `exp(x)` overflows f32: without the branch the gate would be -inf
    /// and the decay zero, where the reference keeps `x * ssm_a`.
    Overflow,
}

/// **The gated delta rule, once with the state kept in float and once in half** (heads of 128 keep it in
/// half; other widths keep float). The half run
/// starts the reference from the half-rounded state the kernel reads and allows the final state the
/// half rounding the kernel writes it with.
#[test]
#[ignore = "opens the Metal device"]
fn gated_delta_matches_the_reference_within_its_operand_bound() {
    let Opened {
        device,
        mut kernels,
        ..
    } = open!();
    for half in [false, true] {
        kernels.set_recurrent_state_half(half);
        gated_delta_cases(&device, &kernels);
    }
}

fn gated_delta_cases(device: &MetalDevice, kernels: &KernelSet) {
    let mut numbers = Numbers(0x5eed_000d);
    for case in [
        DeltaCase {
            tokens: 1,
            key_heads: 1,
            value_heads: 1,
            width: 32,
            gates: GateRange::Moderate,
        },
        DeltaCase {
            tokens: 3,
            key_heads: 2,
            value_heads: 6,
            width: 32,
            gates: GateRange::Moderate,
        },
        DeltaCase {
            tokens: 4,
            key_heads: 4,
            value_heads: 12,
            width: 128,
            gates: GateRange::Moderate,
        },
        DeltaCase {
            tokens: 2,
            key_heads: 3,
            value_heads: 3,
            width: 80,
            gates: GateRange::Moderate,
        },
        DeltaCase {
            tokens: 3,
            key_heads: 2,
            value_heads: 4,
            width: 32,
            gates: GateRange::Large,
        },
        // Four threads a column: 36 columns are 144 threads, rounded up to 160, so the last four
        // columns' threads exist without a column and must write nothing.
        DeltaCase {
            tokens: 2,
            key_heads: 2,
            value_heads: 4,
            width: 36,
            gates: GateRange::Moderate,
        },
        // Widths that four threads cannot split evenly: a column's last part holds fewer rows
        // (33: 9, 9, 9, 6; 127: 32, 32, 32, 31), and at width 5 parts hold 2, 2, 1 and 0 rows.
        DeltaCase {
            tokens: 2,
            key_heads: 1,
            value_heads: 3,
            width: 33,
            gates: GateRange::Moderate,
        },
        DeltaCase {
            tokens: 2,
            key_heads: 2,
            value_heads: 2,
            width: 127,
            gates: GateRange::Moderate,
        },
        DeltaCase {
            tokens: 3,
            key_heads: 1,
            value_heads: 2,
            width: 5,
            gates: GateRange::Moderate,
        },
        DeltaCase {
            tokens: 2,
            key_heads: 2,
            value_heads: 4,
            width: 32,
            gates: GateRange::Overflow,
        },
    ] {
        let DeltaCase {
            tokens,
            key_heads,
            value_heads,
            width,
            gates: range,
        } = case;
        let query_scale = 1.0 / (width as f32).sqrt();
        let shape = DeltaShape::new(
            tokens as u32,
            key_heads as u32,
            value_heads as u32,
            width as u32,
            query_scale,
        )
        .expect("a shape");
        let channels = shape.channels() as usize;
        let key_span = key_heads * width;
        // Unit-length queries and keys, as the L2 norm leaves them.
        let mut mixed: Vec<f32> = (0..tokens * channels)
            .map(|_| numbers.signed_unit())
            .collect();
        for token in 0..tokens {
            for block in 0..2 * key_heads {
                let start = token * channels + block * width;
                l2_norm(&mut mixed[start..start + width], 1e-6);
            }
        }
        let gates = tokens * value_heads;
        let (alpha_centre, alpha_spread, bias_spread, decay_floor) = match range {
            GateRange::Moderate => (0.0, 3.0, 1.0, -0.5),
            GateRange::Large => (25.5, 4.0, 0.5, -0.01),
            GateRange::Overflow => (95.0, 3.5, 0.5, -0.003),
        };
        let alpha: Vec<f32> = (0..gates)
            .map(|_| alpha_centre + numbers.signed_unit() * alpha_spread)
            .collect();
        let beta_raw: Vec<f32> = (0..gates).map(|_| numbers.signed_unit() * 3.0).collect();
        let dt_bias: Vec<f32> = (0..value_heads)
            .map(|_| numbers.signed_unit() * bias_spread)
            .collect();
        let decay_scale: Vec<f32> = (0..value_heads)
            .map(|_| decay_floor * (1.0 + numbers.signed_unit().abs()))
            .collect();
        let half_state = kernels.state_is_half(width as u32);
        let state: Vec<f32> = (0..value_heads * width * width)
            .map(|_| {
                let value = numbers.signed_unit() * 0.5;
                if half_state {
                    fp16_to_f32(tenta_quant::f32_to_fp16(value))
                } else {
                    value
                }
            })
            .collect();
        let inputs = [&mixed, &alpha, &beta_raw, &dt_bias, &decay_scale]
            .map(|values| filled(device, &f32_bytes(values)));
        let mut state_buffer = filled(
            device,
            &if half_state {
                state
                    .iter()
                    .flat_map(|value| tenta_quant::f32_to_fp16(*value).to_le_bytes())
                    .collect()
            } else {
                f32_bytes(&state)
            },
        );
        let outputs = tokens * value_heads * width;
        let mut output = filled(device, &f32_bytes(&vec![sentinel(); outputs + TAIL]));
        device
            .run(&[kernels
                .gated_delta_f32(
                    shape,
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    &inputs[3],
                    &inputs[4],
                    &mut state_buffer,
                    &mut output,
                )
                .expect("a dispatch")])
            .expect("it runs");
        let gpu = read_f32s(&output);
        assert_tail_untouched(&gpu, outputs);
        let gpu_state: Vec<f32> = if half_state {
            state_buffer
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|word| fp16_to_f32(u16::from_le_bytes(*word)))
                .collect()
        } else {
            read_f32s(&state_buffer)
        };

        let mut expected_state = state.clone();
        let mut magnitude_state: Vec<f64> =
            state.iter().map(|value| f64::from(value.abs())).collect();
        for token in 0..tokens {
            let row = &mixed[token * channels..(token + 1) * channels];
            for head in 0..value_heads {
                let key_head = head % key_heads;
                let query: Vec<f32> = row[key_head * width..(key_head + 1) * width]
                    .iter()
                    .map(|value| value * query_scale)
                    .collect();
                let key = &row[key_span + key_head * width..key_span + (key_head + 1) * width];
                let value = &row[2 * key_span + head * width..2 * key_span + (head + 1) * width];
                let index = token * value_heads + head;
                let gate = softplus(alpha[index] + dt_bias[head]) * decay_scale[head];
                let beta = sigmoid(beta_raw[index]);
                let span = head * width * width..(head + 1) * width * width;
                let mut expected = vec![0.0f32; width];
                delta_net_step(
                    &mut expected_state[span.clone()],
                    &query,
                    key,
                    value,
                    gate,
                    beta,
                    &mut expected,
                )
                .expect("shapes");

                let magnitudes = &mut magnitude_state[span];
                let decay = f64::from(gate.exp());
                let mut out_magnitude = vec![0.0f64; width];
                for (j, out) in out_magnitude.iter_mut().enumerate() {
                    let read: f64 = (0..width)
                        .map(|i| magnitudes[i * width + j] * decay * f64::from(key[i].abs()))
                        .sum();
                    let correction = f64::from(beta) * (f64::from(value[j].abs()) + read);
                    for i in 0..width {
                        magnitudes[i * width + j] = magnitudes[i * width + j] * decay
                            + f64::from(key[i].abs()) * correction;
                    }
                    *out = (0..width)
                        .map(|i| magnitudes[i * width + j] * f64::from(query[i].abs()))
                        .sum();
                }
                let factor = 4.0
                    * (2.0 * width as f64 + 32.0)
                    * (token + 1) as f64
                    * f64::from(UNIT_ROUNDOFF);
                for j in 0..width {
                    let got = gpu[(token * value_heads + head) * width + j];
                    let bound = (factor * out_magnitude[j]) as f32 + f32::MIN_POSITIVE;
                    assert!(
                        (got - expected[j]).abs() <= bound,
                        "{tokens} tokens, {key_heads}/{value_heads}x{width}: token {token} \
                         head {head} column {j}: {got} against {}, bound {bound}",
                        expected[j]
                    );
                }
            }
        }
        let factor = 4.0 * (2.0 * width as f64 + 32.0) * tokens as f64 * f64::from(UNIT_ROUNDOFF);
        for (index, (got, expected)) in gpu_state.iter().zip(&expected_state).enumerate() {
            // The half kernel rounds the state to half after every token (what a run of single
            // steps does), so the rounding of each token is allowed, on the magnitude the element and
            // the elements it was read through ever had.
            let stored = if half_state {
                (magnitude_state[index] as f32 / 1024.0 + 1.0 / 33_554_432.0) * tokens as f32
            } else {
                0.0
            };
            let bound = (factor * magnitude_state[index]) as f32 + f32::MIN_POSITIVE + stored;
            assert!(
                (got - expected).abs() <= bound,
                "state element {index}: {got} against {expected}, bound {bound}"
            );
        }
    }
}

#[test]
#[ignore = "opens the Metal device"]
fn gemm_matches_the_reference_within_its_operand_bound() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_0009);
    // Whole and ragged tiles in both axes, one token, and a Qwen width.
    for (format, tokens, rows, columns) in [
        (BlockFormat::Q4K, 32u32, 32u32, 256u32),
        (BlockFormat::Q4K, 33, 70, 512),
        (BlockFormat::Q4K, 1, 5, 256),
        (BlockFormat::Q4K, 64, 96, 5_120),
        (BlockFormat::Q6K, 33, 70, 512),
        (BlockFormat::Q6K, 64, 96, 5_120),
        (BlockFormat::Q5K, 33, 70, 512),
        (BlockFormat::Q5K, 64, 96, 2_048),
        (BlockFormat::Q5K, 130, 40, 1_024),
        // More tokens than one tile holds, so tiles along the token axis are exercised too.
        (BlockFormat::Q4K, 130, 40, 256),
    ] {
        let shape = GemmShape::new(format, tokens, rows, columns).expect("a shape");
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        let input: Vec<f32> = round_half(
            &(0..tokens * columns)
                .map(|_| numbers.signed_unit())
                .collect::<Vec<f32>>(),
        );
        let weights = filled(device, &matrix);
        let input_buffer = filled(device, &f32_bytes(&input));
        // A tail of one whole tile row past the output, so a store of a row or token past the end
        // lands on a sentinel rather than on padding that already reads as zero.
        let sentinel = f32::from_bits(0x7fc0_dead);
        let elements = (tokens * rows) as usize;
        let mut output = filled(device, &f32_bytes(&vec![sentinel; elements + 32 * 32]));
        run_product(device, kernels, shape, &weights, &input_buffer, &mut output).expect("it runs");
        let gpu = read_f32s(&output);
        for tail in &gpu[elements..] {
            assert_eq!(
                tail.to_bits(),
                sentinel.to_bits(),
                "nothing past the last token's row"
            );
        }
        let row_bytes = matrix.len() / rows as usize;
        for token in 0..tokens as usize {
            let x = &input[token * columns as usize..(token + 1) * columns as usize];
            for (row, block_row) in matrix.chunks_exact(row_bytes).enumerate() {
                let expected = reference_row_dot(format, block_row, x).expect("reference");
                let bound = gemv_row_bound(format, block_row, x);
                let got = gpu[token * rows as usize + row];
                assert!(
                    (got - expected).abs() <= bound,
                    "{format:?} {tokens}x{rows}x{columns}: token {token} row {row}: {got} against {expected}, bound {bound}"
                );
            }
        }
    }
}

/// **The matrix-unit product agrees with the reference to the half rounding of its operands**
/// (TF-P02-096): the input is converted by the device's own `f32_to_f16` pass, the weights are
/// dequantised to half in threadgroup memory, the sums are float. The bound is the simdgroup
/// kernel's operand bound plus two roundings of a half (2^-11 each) over the row's magnitude;
/// ragged tiles in both axes and the 27B's widths are covered, and nothing is stored past the end.
#[test]
#[ignore = "opens the Metal device"]
fn mpp_gemm_matches_the_reference_within_the_half_operand_bound() {
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.mpp_gemm_serves(BlockFormat::Q4K, 64, 256) {
        eprintln!("the matrix-unit kernels did not compile on this device: skipped");
        return;
    }
    let mut numbers = Numbers(0x5eed_0a0a);
    for (format, tokens, rows, columns) in [
        (BlockFormat::Q4K, 33u32, 70u32, 512u32),
        (BlockFormat::Q4K, 130, 40, 256),
        (BlockFormat::Q4K, 64, 96, 5_120),
        (BlockFormat::Q6K, 33, 70, 512),
        (BlockFormat::Q6K, 130, 40, 256),
        (BlockFormat::Q6K, 64, 96, 5_120),
        (BlockFormat::Q5K, 33, 70, 512),
        (BlockFormat::Q5K, 130, 40, 256),
        (BlockFormat::Q5K, 64, 96, 5_120),
    ] {
        let shape = GemmShape::new(format, tokens, rows, columns).expect("a shape");
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        let input: Vec<f32> = (0..tokens * columns)
            .map(|_| numbers.signed_unit())
            .collect();
        let weights = filled(device, &matrix);
        let input_buffer = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
        let sentinel = f32::from_bits(0x7fc0_dead);
        let elements = (tokens * rows) as usize;
        let mut output = filled(device, &f32_bytes(&vec![sentinel; elements + 32 * 32]));
        device
            .run(&[kernels
                .convert_f16(tokens * columns, &input_buffer, &mut half)
                .expect("a conversion")])
            .expect("it converts");
        device
            .run(&[kernels
                .gemm_mpp_f16(shape, &weights, &half, &mut output)
                .expect("a dispatch")])
            .expect("it runs");
        let gpu = read_f32s(&output);
        for tail in &gpu[elements..] {
            assert_eq!(
                tail.to_bits(),
                sentinel.to_bits(),
                "nothing past the last token's row"
            );
        }
        let row_bytes = matrix.len() / rows as usize;
        let mut largest = 0.0f32;
        let mut expected_all = Vec::new();
        for token in 0..tokens as usize {
            let x = &input[token * columns as usize..(token + 1) * columns as usize];
            for block_row in matrix.chunks_exact(row_bytes) {
                expected_all.push(reference_row_dot(format, block_row, x).expect("reference"));
            }
        }
        let rms = (expected_all
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            / expected_all.len() as f64)
            .sqrt() as f32;
        for token in 0..tokens as usize {
            let x = &input[token * columns as usize..(token + 1) * columns as usize];
            for (row, block_row) in matrix.chunks_exact(row_bytes).enumerate() {
                let expected = expected_all[token * rows as usize + row];
                let bound = gemv_row_bound(format, block_row, x) + 4.0e-3 * rms;
                let got = gpu[token * rows as usize + row];
                largest = largest.max((got - expected).abs() / bound);
                assert!(
                    (got - expected).abs() <= bound,
                    "{format:?} {tokens}x{rows}x{columns}: token {token} row {row}: {got} against {expected}, bound {bound}"
                );
            }
        }
        eprintln!("{format:?} {tokens}x{rows}x{columns}: largest error {largest:.3} of its bound");
    }
}

/// **The matrix-unit decode product agrees with the reference to the half rounding of its operands**
/// for the K-quants, one to twenty tokens, so a K-quant encoder or model reads its short inputs on
/// the matrix units: `Q5_K` (the fifth bit from `qh`) beside `Q4_K` and `Q6_K`.
#[test]
#[ignore = "opens the Metal device"]
fn nax_decode_matches_the_reference_within_the_half_operand_bound() {
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.nax_decode_serves(BlockFormat::Q5K, 256) {
        eprintln!("the matrix-unit kernels did not compile on this device: skipped");
        return;
    }
    let mut numbers = Numbers(0x5eed_0a0b);
    for (format, tokens, rows, columns) in [
        (BlockFormat::Q5K, 1u32, 70u32, 512u32),
        (BlockFormat::Q5K, 5, 40, 256),
        (BlockFormat::Q5K, 20, 96, 5_120),
        (BlockFormat::Q5K, 3, 8_000, 1_024),
        (BlockFormat::Q4K, 5, 40, 256),
        (BlockFormat::Q6K, 5, 40, 256),
    ] {
        let shape = GemvShape::new(format, rows, columns).expect("a shape");
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        let input: Vec<f32> = (0..tokens * columns)
            .map(|_| numbers.signed_unit())
            .collect();
        let weights = filled(device, &matrix);
        let input_buffer = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
        let mut output = filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize]));
        device
            .run(&[kernels
                .convert_f16(tokens * columns, &input_buffer, &mut half)
                .expect("a conversion")])
            .expect("it converts");
        device
            .run(&[kernels
                .gemv_nax_decode(shape, tokens, &weights, &half, &mut output)
                .expect("a dispatch")])
            .expect("it runs");
        let gpu = read_f32s(&output);
        let row_bytes = matrix.len() / rows as usize;
        let mut expected_all = Vec::new();
        for token in 0..tokens as usize {
            let x = &input[token * columns as usize..(token + 1) * columns as usize];
            for block_row in matrix.chunks_exact(row_bytes) {
                expected_all.push(reference_row_dot(format, block_row, x).expect("reference"));
            }
        }
        let rms = (expected_all
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            / expected_all.len() as f64)
            .sqrt() as f32;
        for token in 0..tokens as usize {
            let x = &input[token * columns as usize..(token + 1) * columns as usize];
            for (row, block_row) in matrix.chunks_exact(row_bytes).enumerate() {
                let expected = expected_all[token * rows as usize + row];
                let bound = gemv_row_bound(format, block_row, x) + 4.0e-3 * rms;
                let got = gpu[token * rows as usize + row];
                assert!(
                    (got - expected).abs() <= bound,
                    "{format:?} {tokens}x{rows}x{columns}: token {token} row {row}: {got} against {expected}, bound {bound}"
                );
            }
        }
    }
}

/// **One order for every row of the matrix-unit product**: a token's row from the prompt GEMM
/// (many tokens, any position in the tile) equals, bit for bit, the row the decode tile gives that
/// token alone and in a batch of several, for a small matrix (more virtual K groups) and a large one
/// (four), at widths whose block count is smaller and larger than the group count.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn assert_one_order(
    device: &MetalDevice,
    kernels: &KernelSet,
    numbers: &mut Numbers,
    format: BlockFormat,
    rows: u32,
    columns: u32,
    group_shift: u32,
    matrix: &[u8],
) {
    let tokens = 70_u32;
    let gemv = GemvShape::new(format, rows, columns)
        .and_then(|shape| shape.with_group_shift(group_shift))
        .expect("a shape");
    let gemm = GemmShape::new(format, tokens, rows, columns)
        .and_then(|shape| shape.with_group_shift(group_shift))
        .expect("a shape");
    let input: Vec<f32> = (0..tokens * columns)
        .map(|_| numbers.signed_unit())
        .collect();
    let weights = filled(device, matrix);
    let input_buffer = filled(device, &f32_bytes(&input));
    let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
    device
        .run(&[kernels
            .convert_f16(tokens * columns, &input_buffer, &mut half)
            .expect("a conversion")])
        .expect("it converts");
    let mut prompt = filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize]));
    device
        .run(&[kernels
            .gemm_mpp_f16(gemm, &weights, &half, &mut prompt)
            .expect("a dispatch")])
        .expect("it runs");
    let prompt = read_f32s(&prompt);
    // The decode tile over every token at once (16 to a tile) ...
    let mut batched = filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize]));
    device
        .run(&[kernels
            .gemv_nax_decode(gemv, tokens, &weights, &half, &mut batched)
            .expect("a dispatch")])
        .expect("it runs");
    let batched = read_f32s(&batched);
    // ... and token by token.
    for token in 0..tokens as usize {
        let row_f32 = filled(
            device,
            &f32_bytes(&input[token * columns as usize..(token + 1) * columns as usize]),
        );
        let mut row_input = filled(device, &vec![0_u8; columns as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(columns, &row_f32, &mut row_input)
                .expect("a conversion")])
            .expect("it converts");
        let mut alone = filled(device, &f32_bytes(&vec![0.0; rows as usize]));
        device
            .run(&[kernels
                .gemv_nax_decode(gemv, 1, &weights, &row_input, &mut alone)
                .expect("a dispatch")])
            .expect("it runs");
        let alone = read_f32s(&alone);
        for row in 0..rows as usize {
            let at = token * rows as usize + row;
            assert_eq!(
                alone[row].to_bits(),
                prompt[at].to_bits(),
                "{format:?} {rows}x{columns}: token {token} row {row}: alone {} against the prompt product {}",
                alone[row],
                prompt[at]
            );
            assert_eq!(
                batched[at].to_bits(),
                prompt[at].to_bits(),
                "{format:?} {rows}x{columns}: token {token} row {row}: batched decode {} against the prompt product {}",
                batched[at],
                prompt[at]
            );
        }
    }
}

#[test]
#[ignore = "opens the Metal device"]
fn the_prompt_product_and_the_decode_tile_sum_in_one_order() {
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.nax_decode_serves(BlockFormat::Q4K, 256) {
        eprintln!("the matrix-unit kernels did not compile on this device: skipped");
        return;
    }
    let mut numbers = Numbers(0x5eed_0a0c);
    for (format, rows, columns) in [
        (BlockFormat::Q4K, 70u32, 512u32),
        (BlockFormat::Q4K, 90, 4_096),
        (BlockFormat::Q5K, 70, 1_024),
        (BlockFormat::Q6K, 70, 2_048),
        (BlockFormat::Q4K, 13_000, 5_120),
        (BlockFormat::Q6K, 9_000, 5_120),
    ] {
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        assert_one_order(
            device,
            kernels,
            &mut numbers,
            format,
            rows,
            columns,
            0,
            &matrix,
        );
    }
}

/// The nearest half to `value` (ties to even), from the exact `f64`: a half `fma` rounds once.
fn half_of_exact(value: f64) -> f32 {
    let magnitude = value.abs();
    let sign = if value.is_sign_negative() { -1.0 } else { 1.0 };
    if magnitude >= 65_520.0 {
        return sign as f32 * f32::INFINITY;
    }
    let exponent = if magnitude == 0.0 {
        -24
    } else {
        (magnitude.log2().floor() as i32).max(-14)
    };
    // `log2` may be one off at a power of two: settle the exponent on the quantum's range
    let mut exponent = exponent;
    while exponent > -14 && magnitude < 2f64.powi(exponent) {
        exponent -= 1;
    }
    while magnitude >= 2f64.powi(exponent + 1) {
        exponent += 1;
    }
    let quantum = 2f64.powi(exponent.max(-14) - 10);
    let rounded = (magnitude / quantum).round_ties_even() * quantum;
    (sign * rounded) as f32
}

/// **The step order's definition** (`STEP_ORDER_GROUPS` groups) over a row-major Q4_K or Q6_K matrix and half-exact
/// activations: group g of a row is one chain over its two 32-wide steps of every block ([`order_steps`]; blocks
/// ascending, a step's positions in `matrix_k` order, one fused multiply-add a weight with the unit's operand), the
/// groups added in group order from +0.0. A row's bits as `u32`.
fn step_order_reference(
    format: BlockFormat,
    matrix: &[u8],
    rows: usize,
    columns: usize,
    input: &[f32],
) -> Vec<u32> {
    let blocks = columns / 256;
    if format == BlockFormat::Q6K {
        return step_order_reference_q6k(matrix, rows, blocks, input);
    }
    let matrix_k = |u: usize| 4 * (u >> 4) + 8 * ((u >> 2) & 3) + (u & 3);
    (0..rows)
        .map(|row| {
            let mut total = 0.0_f32;
            for g in 0..STEP_ORDER_GROUPS {
                let mut acc = 0.0_f32;
                let steps = order_steps(format, g);
                for (b, s) in (0..blocks).flat_map(|b| steps.map(move |s| (b, s))) {
                    let block = &matrix[(row * blocks + b) * 144..][..144];
                    let d = fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    let dmin = fp16_to_f32(u16::from_le_bytes([block[2], block[3]]));
                    let q = &block[4..16];
                    let (scale, least) = if s < 4 {
                        (q[s] & 63, q[s + 4] & 63)
                    } else {
                        (
                            (q[s + 4] & 0xF) | ((q[s - 4] >> 6) << 4),
                            (q[s + 4] >> 4) | ((q[s] >> 6) << 4),
                        )
                    };
                    let scale_h = round_half(&[d * f32::from(scale)])[0];
                    let least_h = round_half(&[-(dmin * f32::from(least))])[0];
                    for u in 0..32 {
                        let k = matrix_k(u);
                        let code = (block[16 + 32 * (s / 2) + k] >> (4 * (s % 2))) & 0xF;
                        let weight = half_of_exact(
                            f64::from(code) * f64::from(scale_h) + f64::from(least_h),
                        );
                        acc = weight.mul_add(input[b * 256 + s * 32 + k], acc);
                    }
                }
                total += acc;
            }
            total.to_bits()
        })
        .collect()
}

/// The two steps of group `g` of the step order, ascending: the steps whose codes share their bytes (Q4_K the low
/// and high nibbles of the 32-byte run g; Q6_K the low and high nibbles of one `ql` run under one `qh` run).
fn order_steps(format: BlockFormat, g: usize) -> [usize; 2] {
    match format {
        BlockFormat::Q6K => [4 * (g / 2) + g % 2, 4 * (g / 2) + g % 2 + 2],
        _ => [2 * g, 2 * g + 1],
    }
}

/// `step_order_reference` for Q6_K: step `s` is half `s / 4`, quarter `s % 4`; the weight is
/// `half(q - 32) * half(d * scale)`.
fn step_order_reference_q6k(matrix: &[u8], rows: usize, blocks: usize, input: &[f32]) -> Vec<u32> {
    let matrix_k = |u: usize| 4 * (u >> 4) + 8 * ((u >> 2) & 3) + (u & 3);
    (0..rows)
        .map(|row| {
            let mut total = 0.0_f32;
            for g in 0..STEP_ORDER_GROUPS {
                let mut acc = 0.0_f32;
                let steps = order_steps(BlockFormat::Q6K, g);
                for (b, s) in (0..blocks).flat_map(|b| steps.map(move |s| (b, s))) {
                    let (h, q) = (s / 4, s % 4);
                    let block = &matrix[(row * blocks + b) * 210..][..210];
                    let d = fp16_to_f32(u16::from_le_bytes([block[208], block[209]]));
                    for u in 0..32 {
                        let k = matrix_k(u);
                        let low =
                            (block[64 * h + 32 * (q % 2) + k] >> if q < 2 { 0 } else { 4 }) & 0xF;
                        let high = (block[128 + 32 * h + k] >> (2 * q)) & 3;
                        let code = i32::from(low | (high << 4)) - 32;
                        let scale = block[192 + 8 * h + 2 * q + k / 16] as i8;
                        let scale_h = round_half(&[d * f32::from(scale)])[0];
                        let weight = half_of_exact(f64::from(code) * f64::from(scale_h));
                        acc = weight.mul_add(input[b * 256 + s * 32 + k], acc);
                    }
                }
                total += acc;
            }
            total.to_bits()
        })
        .collect()
}

/// **The step order answers its definition on every road** (owner decision of 2026-11-14): on a device whose matrix
/// unit is an ordered adder (the M4 class), every Q4_K and Q6_K row, whether the few-row vector product (each of its
/// row counts), the decode tile or the prompt product of either token tile serves it, is bit for bit
/// `step_order_reference`, on the row-major matrix and on ADR-0016's block interleave, at even and odd block counts.
/// A device that sums otherwise keeps the order by blocks and skips.
#[test]
#[ignore = "opens the Metal device"]
fn the_step_order_answers_its_definition_on_every_road() {
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.step_order(BlockFormat::Q4K) {
        eprintln!("this device's matrix unit is not an ordered adder: skipped");
        return;
    }
    // the engine's set, sets whose decode words of 2-16 rows all run the tile (its 8-token form to 8 rows) or all the
    // vector product, and one whose tile is 16 tokens at every row count
    answers_the_step_order_on_every_road(device, kernels);
    for most in [1, 16] {
        let set = KernelSet::compile(device)
            .expect("a second set")
            .with_vector_rows_most(most);
        answers_the_step_order_on_every_road(device, &set);
    }
    let wide = KernelSet::compile(device)
        .expect("a third set")
        .with_vector_rows_most(1)
        .without_narrow_tile();
    answers_the_step_order_on_every_road(device, &wide);
}

/// **An ordered device takes the 8-token decode tile** (`narrow_tile_of`): on the M4 class the probe's two 8-token ops
/// give the 16-token op's bits (and, on a hand-laid device, keep every lane's elements where the hand layout puts them,
/// printing those that are not), so the step order's decode words of 5-8 rows pay half the 16-token tile's products.
#[test]
#[ignore = "opens the Metal device"]
fn an_ordered_device_takes_the_narrow_tile() {
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.step_order(BlockFormat::Q4K) {
        eprintln!("this device's matrix unit is not an ordered adder: skipped");
        return;
    }
    let hand_layout = kernels.hand_layout();
    let probe = crate::kernels::narrow_tile_probe(device)
        .expect("the probe runs")
        .expect("the 8-token op compiles");
    for (at, &word) in probe.layout.iter().enumerate().filter(|_| hand_layout) {
        let (lane, slot) = (at as u32 / 48, at as u32 % 48);
        let hand = crate::kernels::narrow_layout_word(lane, slot);
        if word != hand {
            eprintln!(
                "lane {lane} slot {slot}: the device {word:#010x}, the hand layout {hand:#010x}"
            );
        }
    }
    assert!(
        probe.order_agrees,
        "two 8-token ops differ from one 16-token op"
    );
    assert!(
        !hand_layout || crate::kernels::narrow_layout_misses(&probe.layout) == 0,
        "the 8-token op's elements are off the hand layout"
    );
    assert!(kernels.narrow_tile(), "the set has no 8-token tile");
}

fn answers_the_step_order_on_every_road(device: &MetalDevice, kernels: &KernelSet) {
    let groups = STEP_ORDER_GROUPS;
    let mut numbers = Numbers(0x5eed_5e12);
    for (format, rows, columns) in [
        (BlockFormat::Q4K, 70u32, 512u32),
        (BlockFormat::Q4K, 70, 768),
        (BlockFormat::Q4K, 70, 1_280),
        (BlockFormat::Q4K, 1_024, 4_096),
        (BlockFormat::Q4K, 2_048, 1_024),
        (BlockFormat::Q6K, 70, 512),
        (BlockFormat::Q6K, 70, 768),
        (BlockFormat::Q6K, 70, 1_280),
        (BlockFormat::Q6K, 256, 11_264),
        (BlockFormat::Q6K, 2_048, 1_024),
    ] {
        let tokens = 70_u32;
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        let input = round_half(
            &(0..tokens * columns)
                .map(|_| numbers.signed_unit())
                .collect::<Vec<_>>(),
        );
        let expected: Vec<Vec<u32>> = (0..tokens as usize)
            .map(|token| {
                step_order_reference(
                    format,
                    &matrix,
                    rows as usize,
                    columns as usize,
                    &input[token * columns as usize..][..columns as usize],
                )
            })
            .collect();
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(tokens * columns, &source, &mut half)
                .expect("a conversion")])
            .expect("it converts");
        let interleaved = interleaved_rows(&matrix, rows, columns);
        for (shift, packed) in [(0, &matrix), (5, &interleaved)] {
            let weights = filled(device, packed);
            let check = |road: &str, count: u32, output: &MetalBuffer| {
                let got = read_f32s(output);
                for token in 0..count as usize {
                    let wrong = (0..rows as usize)
                        .filter(|&r| got[token * rows as usize + r].to_bits() != expected[token][r])
                        .count();
                    assert_eq!(
                        wrong, 0,
                        "{format:?} {rows}x{columns} shift {shift} {road}: token {token}, {wrong} rows off the step order of {groups}"
                    );
                }
            };
            let gemv = GemvShape::new(format, rows, columns)
                .and_then(|shape| shape.with_group_shift(shift))
                .expect("a shape");
            for count in [1_u32, 2, 3, 4, 5, 7, 8, 9, 16, 19] {
                let mut output = filled(device, &f32_bytes(&vec![0.0; (count * rows) as usize]));
                device
                    .run(&[kernels
                        .gemv_nax_decode(gemv, count, &weights, &half, &mut output)
                        .expect("a dispatch")])
                    .expect("it runs");
                check(&format!("decode of {count} rows"), count, &output);
            }
            let gemm = GemmShape::new(format, tokens, rows, columns)
                .and_then(|shape| shape.with_group_shift(shift))
                .expect("a shape");
            for tile in [128, 64] {
                let mut output = filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize]));
                device
                    .run(&[kernels
                        .gemm_mpp_f16_tiled(gemm, tile, &weights, &half, &mut output)
                        .expect("a dispatch")])
                    .expect("it runs");
                check(&format!("prompt product, tile {tile}"), tokens, &output);
            }
        }
    }
}

#[path = "plumbing_tests.rs"]
mod plumbing;

#[path = "fp8_cache_tests.rs"]
mod fp8_cache;
#[path = "fp_weight_tests.rs"]
mod fp_weight;
#[path = "gemma4_attention_tests.rs"]
mod gemma4_attention;
#[path = "gemma4_block_tests.rs"]
mod gemma4_block;
#[path = "gemma4_engine_tests.rs"]
mod gemma4_engine;
#[path = "gemma4_product_tests.rs"]
mod gemma4_product;
#[path = "stream_engine_tests.rs"]
mod stream_engine;

#[path = "interleave_tests.rs"]
mod interleave;

/// Prices a barrier between two dependent one-row dispatches (the cost every decode step pays per
/// ordered dispatch): chains of 64 and 512 small norms, ordered against unordered. The cost of one
/// dependent dispatch is the ordered chain's time per dispatch less the unordered one's.
#[test]
#[ignore = "timing"]
fn ordered_dispatch_cost() {
    let opened = open!();
    let Opened {
        device, kernels, ..
    } = &opened;
    let shape = RmsNormShape::new(1, 4_096, 1e-6).expect("a valid shape");
    for (chain, ordered) in [64_usize, 512]
        .into_iter()
        .flat_map(|chain| [true, false, true, false].map(move |ordered| (chain, ordered)))
    {
        let mut set = vec![
            filled(device, &f32_bytes(&vec![1.0; 4_096])),
            filled(device, &f32_bytes(&vec![1.0; 4_096])),
            filled(device, &f32_bytes(&vec![0.0; 4_096])),
        ];
        let mut batch = device.batch_with(&mut set, true).expect("batch");
        for _ in 0..chain {
            if ordered {
                batch
                    .encode(move |set| {
                        let ([input, weight], [output]) = set.slots([0, 1], [2])?;
                        kernels.rms_norm_f32(shape, input, weight, output)
                    })
                    .expect("encode");
            } else {
                batch
                    .encode_unordered(move |set| {
                        let ([input, weight], [output]) = set.slots([0, 1], [2])?;
                        kernels.rms_norm_f32(shape, input, weight, output)
                    })
                    .expect("encode");
            }
        }
        let seconds = batch.finish().expect("ran").gpu_seconds;
        eprintln!(
            "chain={chain} ordered={ordered}: {:.2} us per dispatch",
            seconds / chain as f64 * 1e6
        );
    }
}

#[test]
#[ignore = "a timing, not a check"]
fn gemm_speed() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_5151);
    // The first row is a warm-up: the GPU is cold when the test starts, and a first 5,120 x 5,120 read 24 TFLOPS
    // against 50 when warm (2026-11-11), so it is run twice and the second reading is the one to quote.
    for (format, rows, columns, tokens) in [
        (BlockFormat::Q4K, 5_120u32, 5_120u32, 512u32),
        (BlockFormat::Q4K, 5_120, 5_120, 512),
        (BlockFormat::Q4K, 17_408, 5_120, 512),
        (BlockFormat::Q6K, 5_120, 5_120, 512),
        (BlockFormat::Q4K, 1_024, 1_024, 512),
        (BlockFormat::Q4K, 14_336, 4_096, 512),
        (BlockFormat::Q4K, 4_096, 14_336, 512),
        (BlockFormat::Q4K, 4_096, 4_096, 512),
        (BlockFormat::Q4K, 1_024, 4_096, 512),
        (BlockFormat::Q6K, 4_096, 14_336, 512),
        (BlockFormat::Q4K, 5_120, 5_120, 2_048),
        // the 27B's prompt pass (256 rows): its Q4_K and Q6_K halves of down and of the delta layers' qkv
        (BlockFormat::Q4K, 5_120, 17_408, 256),
        (BlockFormat::Q6K, 5_120, 17_408, 256),
        (BlockFormat::Q4K, 10_240, 5_120, 256),
        (BlockFormat::Q6K, 10_240, 5_120, 256),
        (BlockFormat::Q4K, 17_408, 5_120, 256),
    ] {
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        let weights = filled(device, &matrix);
        let input: Vec<f32> = (0..tokens * columns)
            .map(|_| numbers.signed_unit())
            .collect();
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(tokens * columns, &source, &mut half)
                .expect("c")])
            .expect("c");
        let mut output = filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize]));
        let shape = GemmShape::new(format, tokens, rows, columns).expect("s");
        let mut best = f64::MAX;
        for _ in 0..8 {
            let report = device
                .run(&[kernels
                    .gemm_mpp_f16(shape, &weights, &half, &mut output)
                    .expect("d")])
                .expect("r");
            best = best.min(report.gpu_seconds);
        }
        let flops = 2.0 * f64::from(tokens) * f64::from(rows) * f64::from(columns);
        eprintln!(
            "{format:?} {tokens}x{rows}x{columns}: {:.3} ms, {:.1} TFLOPS",
            best * 1e3,
            flops / best / 1e12
        );
    }
}

/// **Diagnostic: Gemma 4 E2B's prompt products at a pass of 512 rows** (ignored; prints `G4PRODUCT`): every `Q4_0`
/// product a layer runs before the skip (1,536 wide, query heads of 256 on a sliding layer and 512 on a full one, one key
/// head, 6,144 feed-forward, a per-layer input of 256), and the concatenations a fused product would run (k|v, q|k|v,
/// gate|up), the best of nine runs, at the served token tile and at 64 and 128. FLOPs: `2 M N K`. The warm shape runs three
/// times first, to warm the unit before the shapes are read.
#[test]
#[ignore = "a timing diagnostic"]
fn diagnostic_gemma4_products_at_512_rows() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_4a4a);
    let tokens = 512u32;
    for (label, rows, columns) in [
        ("warm", 6_144u32, 1_536u32),
        ("warm", 6_144u32, 1_536u32),
        ("warm", 6_144u32, 1_536u32),
        ("q sliding", 2_048, 1_536),
        ("k or v sliding", 256, 1_536),
        ("k|v sliding", 512, 1_536),
        ("q|k|v sliding", 2_560, 1_536),
        ("q full", 4_096, 1_536),
        ("k or v full", 512, 1_536),
        ("k|v full", 1_024, 1_536),
        ("q|k|v full", 5_120, 1_536),
        ("o sliding", 1_536, 2_048),
        ("o full", 1_536, 4_096),
        ("gate or up", 6_144, 1_536),
        ("gate|up", 12_288, 1_536),
        ("down", 1_536, 6_144),
        ("per-layer gate", 256, 1_536),
        ("per-layer projection", 1_536, 256),
    ] {
        let matrix = block_matrix(&mut numbers, BlockFormat::Q40, rows, columns);
        let weights = filled(device, &matrix);
        let input: Vec<f32> = (0..tokens * columns)
            .map(|_| numbers.signed_unit())
            .collect();
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(tokens * columns, &source, &mut half)
                .expect("a conversion")])
            .expect("it runs");
        let mut output = filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize]));
        let shape = GemmShape::new(BlockFormat::Q40, tokens, rows, columns).expect("a shape");
        let flops = 2.0 * f64::from(tokens) * f64::from(rows) * f64::from(columns);
        let served = kernels.token_tile_of(shape);
        for (index, tile) in [served, 64, 128].into_iter().enumerate() {
            let mut best = f64::MAX;
            for _ in 0..9 {
                let report = device
                    .run(&[kernels
                        .gemm_mpp_f16_tiled(shape, tile, &weights, &half, &mut output)
                        .expect("a dispatch")])
                    .expect("it runs");
                best = best.min(report.gpu_seconds);
            }
            let library = if index == 0 {
                format!("served (tile {tile})")
            } else {
                format!("tile {tile}")
            };
            eprintln!(
                "G4PRODUCT {label} {library}: {tokens} x {rows} x {columns}: {:.4} ms, {:.1} TFLOPS",
                best * 1e3,
                flops / best / 1e12
            );
        }
    }
}

/// **Diagnostic: Qwen3-Reranker 4B's products at a pass of 8,192 rows** (ignored; prints `RRPRODUCT`): the served BF16
/// prompt product at each of the layer's shapes (q, k and v, o, gate and up, down: 2,560 hidden, 32 query and 8 key
/// heads of 128, 9,728 feed-forward), the best of nine runs (the first shape is a warm one), then the same shape forced to each token tile (64 and 128),
/// beside the same shape's PyTorch MPS time (`apple-reranker-products-20261203.py`). FLOPs: `2 M N K`. The digest (FNV-1a over the output) is how a layout probe is
/// held to the served bits (`evidence/TF-P02-104/apple-product-tile-band-20261203.md`).
#[test]
#[ignore = "a timing diagnostic"]
fn diagnostic_reranker_products_at_8192_rows() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_4b4b);
    let tokens = 8_192u32;
    for (label, rows, columns) in [
        ("warm", 4_096u32, 2_560u32),
        ("q", 4_096, 2_560),
        ("k v", 1_024, 2_560),
        ("o", 2_560, 4_096),
        ("gate up", 9_728, 2_560),
        ("down", 2_560, 9_728),
    ] {
        // The values are not read for a check: BF16 bits of magnitudes about 2^-8 to 2^-7, any lane order.
        let matrix: Vec<u8> = (0..rows as usize * columns as usize)
            .flat_map(|_| {
                [
                    (numbers.next() & 0xff) as u8,
                    0x3b | ((numbers.next() & 1) << 7) as u8,
                ]
            })
            .collect();
        let weights = filled(device, &matrix);
        let input: Vec<f32> = (0..tokens * columns)
            .map(|_| numbers.signed_unit())
            .collect();
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(tokens * columns, &source, &mut half)
                .expect("a conversion")])
            .expect("it runs");
        let mut output = filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize]));
        let shape = GemmShape::new(BlockFormat::Bf16, tokens, rows, columns).expect("a shape");
        let flops = 2.0 * f64::from(tokens) * f64::from(rows) * f64::from(columns);
        let served = kernels.token_tile_of(shape);
        for (index, tile) in [served, 64, 128].into_iter().enumerate() {
            let mut best = f64::MAX;
            for _ in 0..9 {
                let report = device
                    .run(&[kernels
                        .gemm_mpp_f16_tiled(shape, tile, &weights, &half, &mut output)
                        .expect("a dispatch")])
                    .expect("it runs");
                best = best.min(report.gpu_seconds);
            }
            let digest = output
                .as_bytes()
                .iter()
                .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                    (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
                });
            let library = if index == 0 {
                format!("served (tile {tile})")
            } else {
                format!("tile {tile}")
            };
            eprintln!(
                "RRPRODUCT {label} {library}: {tokens} x {rows} x {columns}: {:.3} ms, {:.1} TFLOPS, digest {digest:016x}",
                best * 1e3,
                flops / best / 1e12
            );
        }
    }
}

/// **The narrow token tile writes the bits of the wide one.** The tile only cuts the grid of
/// threadgroups; a SIMD group owns the same 32 token rows by the same weight columns and walks K in
/// the same order, so every output element is the same sum. Held bit for bit across formats, token
/// counts that end a tile, cross one and fall short of one, and a row count that is not a tile.
#[test]
#[ignore = "opens the Metal device"]
fn the_narrow_token_tile_writes_the_bits_of_the_wide_one() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x7117_0064);
    for (format, rows, columns) in [
        (BlockFormat::Q4K, 70_u32, 512_u32),
        (BlockFormat::Q5K, 96, 768),
        (BlockFormat::Q6K, 130, 512),
        (BlockFormat::Q4K, 2_048, 512),
    ] {
        if !kernels.mpp_gemm_serves(format, 64, columns) {
            continue;
        }
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        let weights = filled(device, &matrix);
        for tokens in [33_u32, 64, 65, 127, 128, 129, 200, 513, 700] {
            let input: Vec<f32> = (0..tokens * columns)
                .map(|_| numbers.signed_unit())
                .collect();
            let source = filled(device, &f32_bytes(&input));
            let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
            device
                .run(&[kernels
                    .convert_f16(tokens * columns, &source, &mut half)
                    .expect("a conversion")])
                .expect("it converts");
            let shape = GemmShape::new(format, tokens, rows, columns).expect("a shape");
            let mut answers = Vec::new();
            for tile in [128_usize, 64] {
                let mut output = filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize]));
                device
                    .run(&[kernels
                        .gemm_mpp_f16_tiled(shape, tile, &weights, &half, &mut output)
                        .expect("a dispatch")])
                    .expect("it runs");
                answers.push(read_f32s(&output));
            }
            assert_eq!(answers[0].len(), (tokens * rows) as usize);
            for (index, (wide, narrow)) in answers[0].iter().zip(&answers[1]).enumerate() {
                assert_eq!(
                    wide.to_bits(),
                    narrow.to_bits(),
                    "{format:?} {tokens}x{rows}x{columns}: element {index} differs between the tiles"
                );
            }
        }
    }
}

/// **A row's bits are the same alone and inside any batch.** The encoders pack inputs of up to 1,023
/// tokens into one pass, so a row meets the prompt product at the row count of its neighbours: the
/// rows of two inputs laid one after another (700 + 400, which crosses the 128/64 token tile choice
/// and ends a tile; 33 + 191, which are under and over the decode product's limit) give each input
/// the bytes it gives alone, for the Q8 step the Gemma encoder holds and the K-quants beside it.
/// (The real-model check of the whole encoder is `encoder_pack_identity_apple.py` and
/// `an_encoder_input_answers_the_same_alone_and_in_any_pack`.)
#[test]
#[ignore = "opens the Metal device"]
fn a_rows_bits_are_the_same_alone_and_in_any_batch() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0xba7c_4ed1);
    let mut compared = 0_usize;
    for (format, rows, columns) in [
        (BlockFormat::Q8Step, 2_048_u32, 512_u32),
        (BlockFormat::Q8Step, 512, 2_048),
        (BlockFormat::Q8Step, 1_024, 512),
        (BlockFormat::Q4K, 512, 512),
        (BlockFormat::Q6K, 130, 512),
    ] {
        if !kernels.mpp_gemm_serves(format, 512, columns) {
            continue;
        }
        let matrix = if format == BlockFormat::Q8Step {
            // Any quants; the half scale of each 32-wide sub-block is a normal number (exponent
            // 8..=15 below one), the resident Q8 step being made by the transcode.
            let mut bytes =
                vec![0_u8; rows as usize * (columns / 256) as usize * format.block_bytes()];
            numbers.bytes(&mut bytes);
            for block in bytes.chunks_exact_mut(format.block_bytes()) {
                for scale in block[..16].as_chunks_mut::<2>().0 {
                    let bits = 0x2000_u16 + (numbers.signed_unit().abs() * 2000.0) as u16;
                    *scale = bits.to_le_bytes();
                }
            }
            bytes
        } else {
            block_matrix(&mut numbers, format, rows, columns)
        };
        let weights = filled(device, &matrix);
        let run = |input: &[f32], tokens: u32| -> Vec<u32> {
            let source = filled(device, &f32_bytes(input));
            let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
            device
                .run(&[kernels
                    .convert_f16(tokens * columns, &source, &mut half)
                    .expect("a conversion")])
                .expect("it converts");
            let shape = GemmShape::new(format, tokens, rows, columns).expect("a shape");
            let mut output = filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize]));
            device
                .run(&[kernels
                    .gemm_mpp_f16(shape, &weights, &half, &mut output)
                    .expect("a dispatch")])
                .expect("it runs");
            read_f32s(&output).iter().map(|v| v.to_bits()).collect()
        };
        for (first, second) in [
            (700_u32, 400_u32),
            (36, 192),
            (340, 340),
            (128, 4),
            (1_000, 24),
        ] {
            let a: Vec<f32> = (0..first * columns)
                .map(|_| numbers.signed_unit())
                .collect();
            let b: Vec<f32> = (0..second * columns)
                .map(|_| numbers.signed_unit())
                .collect();
            let alone_a = run(&a, first);
            let alone_b = run(&b, second);
            let together = run(&[a.clone(), b.clone()].concat(), first + second);
            let split = (first * rows) as usize;
            assert_eq!(
                together[..split],
                alone_a[..],
                "{format:?} {rows}x{columns}: the first input of {first}+{second} rows"
            );
            assert_eq!(
                together[split..],
                alone_b[..],
                "{format:?} {rows}x{columns}: the second input of {first}+{second} rows"
            );
            compared += 1;
        }
    }
    assert!(compared >= 15, "only {compared} batches compared");
}

/// The prompt product's time, the 128-token tile and the 64-token tile (`wide/narrow`), against the
/// token count across a token tile and the 512 mark, at the
/// shapes of the 512-wide Gemma encoder (Q4_K and the Q8 step the Gemma encoder holds): where a step in an input-length scan comes from.
/// A timing, not a check.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn gemm_token_scan() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_5ca1);
    for (format, rows, columns) in [
        (BlockFormat::Q4K, 512_u32, 512_u32),
        (BlockFormat::Q4K, 2_048, 512),
        (BlockFormat::Q4K, 512, 2_048),
        (BlockFormat::Q8Step, 512, 512),
        (BlockFormat::Q8Step, 2_048, 512),
        (BlockFormat::Q8Step, 512, 2_048),
        // The 4B and 7B model shapes: the wave model's cores matter there (M5 Max 40, M4 10).
        (BlockFormat::Q8Step, 5_120, 5_120),
        (BlockFormat::Q8Step, 17_408, 5_120),
        (BlockFormat::Q4K, 4_096, 4_096),
    ] {
        if !kernels.mpp_gemm_serves(format, 512, columns) {
            eprintln!("the matrix-unit kernels do not serve {format:?}: skipped");
            return;
        }
        let matrix = if format == BlockFormat::Q8Step {
            // Any bytes time the same as a real step's (the resident Q8 step is made by the transcode).
            let mut bytes =
                vec![0_u8; rows as usize * (columns / 256) as usize * format.block_bytes()];
            numbers.bytes(&mut bytes);
            bytes
        } else {
            block_matrix(&mut numbers, format, rows, columns)
        };
        let weights = filled(device, &matrix);
        let mut line = format!("{format:?} {rows}x{columns}:");
        for tokens in [
            255_u32, 256, 257, 341, 342, 448, 480, 510, 512, 513, 522, 576, 640, 641, 700,
        ] {
            let input: Vec<f32> = (0..tokens * columns)
                .map(|_| numbers.signed_unit())
                .collect();
            let source = filled(device, &f32_bytes(&input));
            let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
            device
                .run(&[kernels
                    .convert_f16(tokens * columns, &source, &mut half)
                    .expect("a conversion")])
                .expect("it converts");
            let mut output = filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize]));
            let shape = GemmShape::new(format, tokens, rows, columns).expect("a shape");
            let mut times = [f64::MAX; 2];
            for (time, tile) in times.iter_mut().zip([128_usize, 64]) {
                for _ in 0..16 {
                    let report = device
                        .run(&[kernels
                            .gemm_mpp_f16_tiled(shape, tile, &weights, &half, &mut output)
                            .expect("a dispatch")])
                        .expect("it runs");
                    *time = time.min(report.gpu_seconds);
                }
            }
            line.push_str(&format!(
                " {tokens}:{:.0}/{:.0}us",
                times[0] * 1e6,
                times[1] * 1e6
            ));
        }
        eprintln!("{line}");
    }
}

/// The decode tile's time per format and shape, at the shapes a 7B model's decode and small
/// batches use (tokens 1, 4 and 8 are the rows of one to eight clients): the same test on two
/// builds prices a change of the tile product by product. A timing, not a check.
#[test]
#[ignore = "a timing, not a check: run alone, once on each build, with --nocapture"]
fn decode_tile_speed() {
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.nax_decode_serves(BlockFormat::Q4K, 256) {
        eprintln!("the matrix-unit kernels did not compile on this device: skipped");
        return;
    }
    let mut numbers = Numbers(0x5eed_d0d0);
    for (format, rows, columns) in [
        (BlockFormat::Q4K, 4_096u32, 4_096u32),
        (BlockFormat::Q4K, 14_336, 4_096),
        (BlockFormat::Q4K, 4_096, 14_336),
        (BlockFormat::Q6K, 4_096, 14_336),
        (BlockFormat::Q6K, 32_000, 4_096),
        (BlockFormat::Q5K, 14_336, 4_096),
    ] {
        let shape = GemvShape::new(format, rows, columns).expect("a shape");
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        let weights = filled(device, &matrix);
        for tokens in [1_u32, 4, 8] {
            let input: Vec<f32> = (0..tokens * columns)
                .map(|_| numbers.signed_unit())
                .collect();
            let source = filled(device, &f32_bytes(&input));
            let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
            device
                .run(&[kernels
                    .convert_f16(tokens * columns, &source, &mut half)
                    .expect("a conversion")])
                .expect("it converts");
            let mut output = filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize]));
            let mut best = f64::MAX;
            // enough back-to-back runs for the GPU clock to ramp (24 read 95-133 GB/s on a cold start)
            for _ in 0..1500 {
                let report = device
                    .run(&[kernels
                        .gemv_nax_decode(shape, tokens, &weights, &half, &mut output)
                        .expect("a dispatch")])
                    .expect("it runs");
                best = best.min(report.gpu_seconds);
            }
            let bytes = matrix.len() as f64;
            eprintln!(
                "{format:?} {rows}x{columns} tokens={tokens}: {:.1} us, {:.0} GB/s of weights",
                best * 1e6,
                bytes / best / 1e9
            );
        }
    }
}

/// **The decode tile at DRAM bandwidth**: `decode_tile_speed` runs one matrix 24 times, so after the first run
/// its weights sit in the system-level cache and the figure is the cache's, not the memory's. This one cuts a
/// working set of `LAYERS` copies of the matrix (more than 2 GB for the 14336 x 4096 Q4_K matrix, well past any
/// system cache) and runs the product on each in turn, so every run finds its weights evicted by the others:
/// the time of a run is the time to stream the matrix from memory. Reported as the median and the best of
/// `PASSES` rotations, in microseconds and GB/s of weights, for 1, 4 and 8 token rows. Run alone, once on each
/// build, with `--nocapture`; a diagnostic of a build against another (a bandwidth lever shows here and not in
/// the cache-resident figure), and on a device with another accumulation order a figure for that device only.
#[test]
#[ignore = "a timing, not a check: run alone, once on each build, with --nocapture"]
fn decode_tile_dram_speed() {
    const LAYERS: usize = 64;
    const PASSES: usize = 5;
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.nax_decode_serves(BlockFormat::Q4K, 256) {
        eprintln!("the matrix-unit kernels did not compile on this device: skipped");
        return;
    }
    let mut numbers = Numbers(0x5eed_d0d1);
    for (format, rows, columns) in [
        (BlockFormat::Q4K, 14_336u32, 4_096u32),
        (BlockFormat::Q4K, 4_096, 14_336),
        (BlockFormat::Q4K, 4_096, 4_096),
        (BlockFormat::Q6K, 4_096, 14_336),
        // Bielik 7B (hidden 4096, feed-forward 11264, 8 KV heads of 128)
        (BlockFormat::Q4K, 11_264, 4_096),
        (BlockFormat::Q4K, 4_096, 11_264),
        (BlockFormat::Q4K, 1_024, 4_096),
        (BlockFormat::Q6K, 4_096, 11_264),
        (BlockFormat::Q6K, 1_024, 4_096),
        // Qwen3.5 4B (hidden 2560, feed-forward 9216)
        (BlockFormat::Q4K, 9_216, 2_560),
        (BlockFormat::Q4K, 2_560, 9_216),
        (BlockFormat::Q6K, 2_560, 9_216),
        (BlockFormat::Q5K, 8_192, 2_560),
        (BlockFormat::Q5K, 2_560, 4_096),
        (BlockFormat::Q4K, 4_096, 2_560),
        (BlockFormat::Q4K, 8_192, 2_560),
        (BlockFormat::Q4K, 2_560, 4_096),
        // two matrices of one layer read as one (what a fused gate+up dispatch would run)
        (BlockFormat::Q4K, 18_432, 2_560),
        (BlockFormat::Q4K, 22_528, 4_096),
        (BlockFormat::Q4K, 12_288, 2_560),
        (BlockFormat::Q4K, 12_288, 4_096),
    ] {
        let shape = GemvShape::new(format, rows, columns).expect("a shape");
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        let layers: Vec<_> = (0..LAYERS).map(|_| filled(device, &matrix)).collect();
        let set_gb = (matrix.len() * LAYERS) as f64 / 1e9;
        for tokens in [1_u32, 4, 8] {
            let input: Vec<f32> = (0..tokens * columns)
                .map(|_| numbers.signed_unit())
                .collect();
            let source = filled(device, &f32_bytes(&input));
            let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
            device
                .run(&[kernels
                    .convert_f16(tokens * columns, &source, &mut half)
                    .expect("a conversion")])
                .expect("it converts");
            let mut output = filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize]));
            let mut times = Vec::new();
            for pass in 0..=PASSES {
                for weights in &layers {
                    let report = device
                        .run(&[kernels
                            .gemv_nax_decode(shape, tokens, weights, &half, &mut output)
                            .expect("a dispatch")])
                        .expect("it runs");
                    // the first rotation warms the pipelines and is not counted
                    if pass > 0 {
                        times.push(report.gpu_seconds);
                    }
                }
            }
            times.sort_by(f64::total_cmp);
            let median = times[times.len() / 2];
            let best = times[0];
            let bytes = matrix.len() as f64;
            eprintln!(
                "{format:?} {rows}x{columns} tokens={tokens} ({set_gb:.1} GB set): median {:.1} us {:.0} GB/s, best {:.1} us {:.0} GB/s",
                median * 1e6,
                bytes / median / 1e9,
                best * 1e6,
                bytes / best / 1e9
            );
        }
    }
}

/// **The step order's products against the order by blocks, at the row counts a step serves** (TF-P02-077, a
/// diagnostic): Bielik 7B's planes in the block interleave, a working set past the system cache (`decode_tile_dram_speed`'s
/// rotation), the decode word of 1-16 rows (the engine's choice and the decode tile alone) and the prompt product of
/// 32-512 tokens, each in the step order and in the order by blocks of a set opened with [`KernelSet::in_the_order_by_blocks`]. Median
/// of `PASSES` rotations, microseconds. Run alone with `--nocapture`; a device whose unit is not ordered skips.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn step_order_small_product_speed() {
    const PASSES: usize = 5;
    const SET_BYTES: usize = 1_200_000_000;
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.step_order(BlockFormat::Q4K) {
        eprintln!("this device's matrix unit is not an ordered adder: skipped");
        return;
    }
    let blocks = KernelSet::compile(device)
        .expect("a second set")
        .in_the_order_by_blocks();
    let tile = KernelSet::compile(device)
        .expect("a third set")
        .with_vector_rows_most(1);
    let wide = KernelSet::compile(device)
        .expect("a fourth set")
        .with_vector_rows_most(1)
        .without_narrow_tile();
    let mut numbers = Numbers(0x5eed_5e13);
    let median = |times: &mut Vec<f64>| {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2] * 1e6
    };
    for (format, rows, columns) in [
        (BlockFormat::Q4K, 11_264u32, 4_096u32),
        (BlockFormat::Q4K, 4_096, 11_264),
        (BlockFormat::Q4K, 4_096, 4_096),
        (BlockFormat::Q4K, 1_024, 4_096),
        (BlockFormat::Q6K, 4_096, 11_264),
        (BlockFormat::Q6K, 1_024, 4_096),
    ] {
        let matrix = interleaved_rows(
            &block_matrix(&mut numbers, format, rows, columns),
            rows,
            columns,
        );
        let copies = (SET_BYTES / matrix.len()).clamp(4, 64);
        let layers: Vec<_> = (0..copies).map(|_| filled(device, &matrix)).collect();
        let most = 512_u32;
        let input: Vec<f32> = (0..most * columns).map(|_| numbers.signed_unit()).collect();
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; (most * columns) as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(most * columns, &source, &mut half)
                .expect("a conversion")])
            .expect("it converts");
        let mut output = filled(device, &f32_bytes(&vec![0.0; (most * rows) as usize]));
        let gemv = GemvShape::new(format, rows, columns)
            .and_then(|shape| shape.with_group_shift(5))
            .expect("a shape");
        for count in [1_u32, 2, 3, 4, 6, 8, 12, 16] {
            let mut time = |set: &KernelSet| {
                let mut times = Vec::new();
                for pass in 0..=PASSES {
                    for weights in &layers {
                        let report = device
                            .run(&[set
                                .gemv_nax_decode(gemv, count, weights, &half, &mut output)
                                .expect("a dispatch")])
                            .expect("it runs");
                        if pass > 0 {
                            times.push(report.gpu_seconds);
                        }
                    }
                }
                median(&mut times)
            };
            let (engine, by_tile, by_wide, by_blocks) =
                (time(kernels), time(&tile), time(&wide), time(&blocks));
            eprintln!(
                "{format:?} {rows}x{columns} decode {count} rows: engine {engine:.1} us ({:+.0} %), step tile {by_tile:.1} us ({:+.0} %), 16-token step tile {by_wide:.1} us, blocks tile {by_blocks:.1} us",
                (engine / by_blocks - 1.0) * 100.0,
                (by_tile / by_blocks - 1.0) * 100.0
            );
        }
        for tokens in [32_u32, 48, 64, 96, 128, 256, 512] {
            let gemm = GemmShape::new(format, tokens, rows, columns)
                .and_then(|shape| shape.with_group_shift(5))
                .expect("a shape");
            let tile = kernels.token_tile_of(gemm);
            let mut time = |set: &KernelSet| {
                let mut times = Vec::new();
                for pass in 0..=PASSES {
                    for weights in &layers {
                        let report = device
                            .run(&[set
                                .gemm_mpp_f16_tiled(gemm, tile, weights, &half, &mut output)
                                .expect("a dispatch")])
                            .expect("it runs");
                        if pass > 0 {
                            times.push(report.gpu_seconds);
                        }
                    }
                }
                median(&mut times)
            };
            let (steps, by_blocks) = (time(kernels), time(&blocks));
            eprintln!(
                "{format:?} {rows}x{columns} prompt {tokens} tokens (tile {tile}): steps {steps:.0} us ({:+.0} %), blocks {by_blocks:.0} us",
                (steps / by_blocks - 1.0) * 100.0
            );
        }
    }
}

/// **The decode tile in a chain**: `decode_tile_dram_speed` runs one product a command buffer, so its time carries the
/// launch of the buffer (about 10 us) and the whole ramp and drain. This one runs `LAYERS` products of the same shape
/// on distinct weights (a working set far past the system cache) as ONE run of dependent dispatches and reports the
/// time a product costs in the chain, in microseconds and GB/s of weights, for one token row. A diagnostic, not a check.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn decode_tile_chain_speed() {
    const LAYERS: usize = 48;
    // Many back-to-back runs: a burst of 2 ms runs at the GPU's low clock (the vision graphs' bimodality), a
    // step that follows another does not.
    const PASSES: usize = 60;
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.nax_decode_serves(BlockFormat::Q4K, 256) {
        eprintln!("the matrix-unit kernels did not compile on this device: skipped");
        return;
    }
    let mut numbers = Numbers(0x5eed_c4a1);
    for (format, rows, columns) in [
        (BlockFormat::Q4K, 1_024u32, 4_096u32),
        (BlockFormat::Q4K, 2_560, 4_096),
        (BlockFormat::Q4K, 4_096, 2_560),
        (BlockFormat::Q4K, 9_216, 2_560),
        (BlockFormat::Q4K, 2_560, 9_216),
        (BlockFormat::Q4K, 4_096, 4_096),
        (BlockFormat::Q4K, 11_264, 4_096),
        (BlockFormat::Q4K, 14_336, 4_096),
    ] {
        let shape = GemvShape::new(format, rows, columns).expect("a shape");
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        let layers: Vec<_> = (0..LAYERS).map(|_| filled(device, &matrix)).collect();
        let input: Vec<f32> = (0..columns).map(|_| numbers.signed_unit()).collect();
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; columns as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(columns, &source, &mut half)
                .expect("a conversion")])
            .expect("it converts");
        let mut outputs: Vec<_> = (0..LAYERS)
            .map(|_| filled(device, &f32_bytes(&vec![0.0; rows as usize])))
            .collect();
        let mut times = Vec::new();
        for pass in 0..=PASSES {
            let dispatches: Vec<_> = layers
                .iter()
                .zip(outputs.iter_mut())
                .map(|(weights, output)| {
                    kernels
                        .gemv_nax_decode(shape, 1, weights, &half, output)
                        .expect("a dispatch")
                })
                .collect();
            let report = device.run(&dispatches).expect("it runs");
            if pass >= PASSES / 2 {
                times.push(report.gpu_seconds);
            }
        }
        times.sort_by(f64::total_cmp);
        let each = times[0] / LAYERS as f64;
        let bytes = matrix.len() as f64;
        eprintln!(
            "{format:?} {rows}x{columns} chain of {LAYERS}: best {:.1} us a product, {:.0} GB/s of weights",
            each * 1e6,
            bytes / each / 1e9
        );
    }
}

/// **Prices concatenating the products that share an input** (q, k and v; gate and up) into one dispatch over the
/// stacked rows: per layer a group of products on the same half input, as the engine runs it (the first ordered, the
/// rest unordered in a concurrent batch) against ONE product of the summed rows, `LAYERS` groups on distinct weights in
/// one batch, warm clocks, best of the second half of the passes, us a group. Row sums are per row, so a stacked matrix
/// gives every row the bits of its own product (what a real fusion would have to hold by a test). A timing, not a check.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn decode_concat_speed() {
    const LAYERS: usize = 36;
    const PASSES: usize = 60;
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.nax_decode_serves(BlockFormat::Q4K, 256) {
        eprintln!("the matrix-unit kernels did not compile on this device: skipped");
        return;
    }
    let mut numbers = Numbers(0x5eed_c0c4);
    let groups: [(&str, u32, &[u32]); 4] = [
        ("4B q/k/v", 2_560, &[4_096, 1_024, 1_024]),
        ("4B gate/up", 2_560, &[9_216, 9_216]),
        ("Bielik q/k/v", 4_096, &[4_096, 1_024, 1_024]),
        ("Bielik gate/up", 4_096, &[11_264, 11_264]),
    ];
    for (label, columns, parts) in groups {
        let format = BlockFormat::Q4K;
        let total: u32 = parts.iter().sum();
        let separate: Vec<Vec<MetalBuffer>> = (0..LAYERS)
            .map(|_| {
                parts
                    .iter()
                    .map(|rows| filled(device, &block_matrix(&mut numbers, format, *rows, columns)))
                    .collect()
            })
            .collect();
        let stacked: Vec<MetalBuffer> = (0..LAYERS)
            .map(|_| filled(device, &block_matrix(&mut numbers, format, total, columns)))
            .collect();
        let input: Vec<f32> = (0..columns).map(|_| numbers.signed_unit()).collect();
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; columns as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(columns, &source, &mut half)
                .expect("a conversion")])
            .expect("it converts");
        let half_bytes: Vec<u8> = (0..columns).flat_map(|_| [0x00_u8, 0x3c]).collect();
        let shapes: Vec<GemvShape> = parts
            .iter()
            .map(|rows| GemvShape::new(format, *rows, columns).expect("a shape"))
            .collect();
        let whole = GemvShape::new(format, total, columns).expect("a shape");
        let mut results = [f64::MAX; 2];
        for (variant, result) in results.iter_mut().enumerate() {
            let mut times = Vec::new();
            for pass in 0..PASSES {
                // slot 0 the half input, slots 1.. one output a part, the last the stacked output
                let mut set = vec![filled(device, &half_bytes)];
                for rows in parts {
                    set.push(filled(device, &f32_bytes(&vec![0.0; *rows as usize])));
                }
                set.push(filled(device, &f32_bytes(&vec![0.0; total as usize])));
                let mut batch = device.batch_with(&mut set, true).expect("batch");
                for layer in 0..LAYERS {
                    if variant == 0 {
                        for (index, shape) in shapes.iter().enumerate() {
                            let weights = &separate[layer][index];
                            let shape = *shape;
                            if index == 0 {
                                batch
                                    .encode(move |set| {
                                        let ([copy], [output]) = set.slots([0], [1 + index])?;
                                        kernels.gemv_nax_decode(shape, 1, weights, copy, output)
                                    })
                                    .expect("encode");
                            } else {
                                batch
                                    .encode_unordered(move |set| {
                                        let ([copy], [output]) = set.slots([0], [1 + index])?;
                                        kernels.gemv_nax_decode(shape, 1, weights, copy, output)
                                    })
                                    .expect("encode");
                            }
                        }
                    } else {
                        let weights = &stacked[layer];
                        let out = 1 + parts.len();
                        batch
                            .encode(move |set| {
                                let ([copy], [output]) = set.slots([0], [out])?;
                                kernels.gemv_nax_decode(whole, 1, weights, copy, output)
                            })
                            .expect("encode");
                    }
                }
                let seconds = batch.finish().expect("ran").gpu_seconds;
                if pass >= PASSES / 2 {
                    times.push(seconds);
                }
            }
            times.sort_by(f64::total_cmp);
            *result = times[0] / LAYERS as f64;
        }
        eprintln!(
            "{label} ({columns} columns, rows {parts:?}): separate {:.1} us a layer, stacked {:.1} us ({:+.1} %)",
            results[0] * 1e6,
            results[1] * 1e6,
            (results[1] / results[0] - 1.0) * 100.0
        );
    }
}

/// A Q4_K matrix (row after row, 144-byte blocks) repacked for `vector_decode_probe_speed`: `chunk` false is ADR-0016's
/// block interleave of 32 rows (`group_shift` 5: block `b` of the 32 rows adjacent), true is the lane-contiguous layout
/// of the probe (chunk `i` of the 32 rows' block `b` adjacent: one 16-byte load of a simdgroup reads 512 contiguous bytes).
/// Where each lane's cooperative-tensor elements sit for the decode tile's 16 x 32 x 32 product:
/// the left operand (16 elements a lane), the right (32) and the result (16), as (reduction
/// position or column, row). A diagnostic to read on every Apple GPU family, not an assertion:
/// the kernels that read the maps (`NAXD_*`, attention) are written against what it prints.
#[test]
#[ignore = "a diagnostic: run by hand with --nocapture on each Apple GPU family"]
fn cooperative_tensor_layout_dump() {
    use crate::device::KernelOutput;
    const SOURCE: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void layout_dump(device int *out [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr auto descriptor = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    device int *row = out + lane * 128;
    for (uint e = 0; e < 16; ++e) {
        const auto i = ct_a.get_multidimensional_index(e);
        row[e * 2] = ct_a.is_valid_element(e) ? int(i[0]) : -1;
        row[e * 2 + 1] = ct_a.is_valid_element(e) ? int(i[1]) : -1;
    }
    for (uint e = 0; e < 32; ++e) {
        const auto i = ct_b.get_multidimensional_index(e);
        row[32 + e * 2] = ct_b.is_valid_element(e) ? int(i[0]) : -1;
        row[32 + e * 2 + 1] = ct_b.is_valid_element(e) ? int(i[1]) : -1;
    }
    for (uint e = 0; e < 16; ++e) {
        const auto i = ct_c.get_multidimensional_index(e);
        row[96 + e * 2] = ct_c.is_valid_element(e) ? int(i[0]) : -1;
        row[96 + e * 2 + 1] = ct_c.is_valid_element(e) ? int(i[1]) : -1;
    }
}
"#;
    let Opened { device, .. } = &open!();
    let library = device.compile(SOURCE).expect("the dump source compiles");
    let pipeline = device
        .pipeline(&library, "layout_dump")
        .expect("its kernel");
    let mut out = device.allocate(32 * 128 * 4).expect("the dump buffer");
    device
        .run(&[MetalDispatch::checked(
            &pipeline,
            vec![(&mut out).bind()],
            [1, 1, 1],
            [32, 1, 1],
        )])
        .expect("the dump runs");
    let words: Vec<i32> = out
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| i32::from_le_bytes(*word))
        .collect();
    let at = |a: i32, b: i32| {
        if a < 0 {
            "-".to_owned()
        } else {
            format!("({a},{b})")
        }
    };
    println!("device {}", device.identity().name);
    for lane in 0..32 {
        let row = &words[lane * 128..(lane + 1) * 128];
        let a: Vec<String> = (0..16).map(|e| at(row[e * 2], row[e * 2 + 1])).collect();
        let b: Vec<String> = (0..32)
            .map(|e| at(row[32 + e * 2], row[32 + e * 2 + 1]))
            .collect();
        let c: Vec<String> = (0..16)
            .map(|e| at(row[96 + e * 2], row[96 + e * 2 + 1]))
            .collect();
        println!("LAYOUT lane {lane:2} A {}", a.join(" "));
        println!("LAYOUT lane {lane:2} B {}", b.join(" "));
        println!("LAYOUT lane {lane:2} C {}", c.join(" "));
    }
}

/// A resident Q8 step matrix, row after row: each 256-wide step eight valid half scales and 256 values stored XOR 0x80.
fn q8_step_matrix(numbers: &mut Numbers, rows: u32, columns: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    for _ in 0..rows as usize * columns as usize / 256 {
        for _ in 0..8 {
            let scale = 0x2400_u16 + ((numbers.next() as u32) % 0x300) as u16;
            bytes.extend(scale.to_le_bytes());
        }
        for _ in 0..256 {
            bytes.push(((numbers.next() as u32) & 0xff) as u8);
        }
    }
    bytes
}

/// A row-major K-quant matrix in ADR-0016's block interleave of 32 rows (`group_shift` 5, `block_offset`), the last
/// group padded with zero rows.
fn interleaved_rows(matrix: &[u8], rows: u32, columns: u32) -> Vec<u8> {
    let (rows, blocks) = (rows as usize, (columns / 256) as usize);
    let block = matrix.len() / (rows * blocks);
    let mut out = vec![0_u8; rows.div_ceil(32) * 32 * blocks * block];
    for row in 0..rows {
        for b in 0..blocks {
            let at = (((row / 32) * blocks + b) * 32 + row % 32) * block;
            out[at..at + block].copy_from_slice(&matrix[(row * blocks + b) * block..][..block]);
        }
    }
    out
}

/// **The decode tile's SIMD-group spread moves no bit** (`decode_simd_groups`): every count of SIMD groups dividing the
/// matrix's K groups (8, 4, 2, 1) gives every output row of the one-group-a-SIMD-group tile bit for bit, for the K-quant formats
/// and `Q4_0` (Gemma 4's K of 6,144, 1,536 and 12,288: 24, 6 and 48 steps over sixteen groups, the last 4.4 MB, past
/// the rule's 4 MB) and the Q8 step (sixteen groups; 48 and 32 row tiles, so the engine's count, which follows a word's
/// threadgroups, is eight at one row on the first and sixteen at one and three rows and eight at seventeen on the
/// second), one, three and seventeen token rows, row after row and block-interleaved (`group_shift` 5, a resident model's
/// layout), on the Qwen3.5 4B widths (K of 2,560 and 9,216: ten and thirty-six blocks over eight groups, uneven) and
/// on 4,096. The spread the engine picks is one of these counts, so its rows are the prompt product's
/// (`the_prompt_product_and_the_decode_tile_sum_in_one_order`).
#[test]
#[ignore = "opens the Metal device"]
fn the_decode_tile_spread_moves_no_bit() {
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.nax_decode_serves(BlockFormat::Q4K, 256) {
        eprintln!("the matrix-unit kernels did not compile on this device: SKIPPED");
        return;
    }
    // the spread is the tile's: a set that never takes the step order's vector product (whose lanes do not spread)
    let tile = KernelSet::compile(device)
        .expect("a second set")
        .with_vector_rows_most(0);
    let mut numbers = Numbers(0x5eed_5b7e);
    for (format, rows, columns) in [
        (BlockFormat::Q4K, 96u32, 2_560u32),
        (BlockFormat::Q4K, 70, 9_216),
        (BlockFormat::Q5K, 64, 2_560),
        (BlockFormat::Q5K, 40, 4_096),
        (BlockFormat::Q6K, 64, 9_216),
        (BlockFormat::Q6K, 33, 2_560),
        (BlockFormat::Q40, 64, 6_144),
        (BlockFormat::Q40, 40, 1_536),
        (BlockFormat::Q40, 640, 12_288),
        // the Q8 step: 48 row tiles (eight SIMD groups at one row), 32 (sixteen at one and three rows, eight at 17)
        (BlockFormat::Q8Step, 1_536, 2_048),
        (BlockFormat::Q8Step, 1_000, 3_072),
    ] {
        let matrix = if format == BlockFormat::Q8Step {
            q8_step_matrix(&mut numbers, rows, columns)
        } else {
            block_matrix(&mut numbers, format, rows, columns)
        };
        let interleaved = interleaved_rows(&matrix, rows, columns);
        let split =
            kernels.product_split_of(GemvShape::new(format, rows, columns).expect("a shape"));
        for (shift, bytes) in [(0, &matrix), (5, &interleaved)] {
            let shape = GemvShape::new(format, rows, columns)
                .expect("a shape")
                .with_group_shift(shift)
                .expect("a shift");
            let weights = filled(device, bytes);
            for tokens in [1_u32, 3, 17] {
                let input: Vec<f32> = (0..tokens * columns)
                    .map(|_| numbers.signed_unit())
                    .collect();
                let source = filled(device, &f32_bytes(&input));
                let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
                device
                    .run(&[kernels
                        .convert_f16(tokens * columns, &source, &mut half)
                        .expect("a conversion")])
                    .expect("it converts");
                let run = |simd_groups: usize| {
                    let mut output = filled(
                        device,
                        &f32_bytes(&vec![f32::NAN; (tokens * rows) as usize]),
                    );
                    device
                        .run(&[tile
                            .gemv_nax_decode_spread(
                                shape,
                                tokens,
                                simd_groups,
                                &weights,
                                &half,
                                &mut output,
                            )
                            .expect("a dispatch")])
                        .expect("it runs");
                    read_f32s(&output)
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                };
                let reference = run(split);
                for simd_groups in (1..split).filter(|count| split.is_multiple_of(*count)) {
                    assert_eq!(
                        run(simd_groups),
                        reference,
                        "{format:?} {rows}x{columns} shift {shift} tokens {tokens}: {simd_groups} SIMD groups moved a bit"
                    );
                }
                let mut chosen = filled(
                    device,
                    &f32_bytes(&vec![f32::NAN; (tokens * rows) as usize]),
                );
                device
                    .run(&[kernels
                        .gemv_nax_decode(shape, tokens, &weights, &half, &mut chosen)
                        .expect("a dispatch")])
                    .expect("it runs");
                let chosen: Vec<u32> = read_f32s(&chosen).iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    chosen, reference,
                    "{format:?} {rows}x{columns}: the engine's choice moved a bit"
                );
            }
        }
    }
}

/// **Prices the decode tile's SIMD-group spread** (`decode_simd_groups`) per shape in DRAM mode (`decode_tile_dram_speed`'s
/// 64 copies), as one dispatch a command buffer and as a chain of 64 dependent dispatches in one command buffer (a step's
/// shape), the counts interleaved a pass; the source of `decode_simd_groups`. `SPREAD_ONLY=RxC,..` limits the shapes.
/// Run alone, with `--nocapture`.
#[test]
#[ignore = "a timing, not a check: run alone, with --nocapture"]
fn decode_tile_spread_speed() {
    const LAYERS: usize = 64;
    const PASSES: usize = 7;
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.nax_decode_serves(BlockFormat::Q4K, 256) {
        eprintln!("the matrix-unit kernels did not compile on this device: SKIPPED");
        return;
    }
    let only: Option<String> = None;
    // the tile alone: the step order's vector product (a one-row word on an ordered unit) does not spread
    let tile = KernelSet::compile(device)
        .expect("a second set")
        .with_vector_rows_most(0);
    let mut numbers = Numbers(0x5eed_d0d4);
    for (format, rows, columns) in [
        // Qwen3.5 4B
        (BlockFormat::Q4K, 9_216u32, 2_560u32),
        (BlockFormat::Q4K, 2_560, 9_216),
        (BlockFormat::Q6K, 2_560, 9_216),
        (BlockFormat::Q5K, 8_192, 2_560),
        (BlockFormat::Q5K, 2_560, 4_096),
        (BlockFormat::Q4K, 4_096, 2_560),
        (BlockFormat::Q4K, 8_192, 2_560),
        (BlockFormat::Q4K, 2_560, 4_096),
        (BlockFormat::Q6K, 9_216, 2_560),
        (BlockFormat::Q5K, 4_096, 2_560),
        (BlockFormat::Q6K, 248_320, 2_560),
        (BlockFormat::Q4K, 1_024, 2_560),
        (BlockFormat::Q6K, 1_024, 2_560),
        // Bielik 7B
        (BlockFormat::Q4K, 4_096, 4_096),
        (BlockFormat::Q4K, 11_264, 4_096),
        (BlockFormat::Q4K, 4_096, 11_264),
        (BlockFormat::Q4K, 1_024, 4_096),
        (BlockFormat::Q6K, 4_096, 11_264),
        (BlockFormat::Q6K, 1_024, 4_096),
        (BlockFormat::Q6K, 32_128, 4_096),
        // Qwen3.5 0.8B
        (BlockFormat::Q4K, 3_584, 1_024),
        (BlockFormat::Q4K, 1_024, 3_584),
        (BlockFormat::Q4K, 2_048, 1_024),
        (BlockFormat::Q4K, 4_096, 1_024),
        (BlockFormat::Q5K, 6_144, 1_024),
        (BlockFormat::Q6K, 248_320, 1_024),
    ] {
        let label = format!("{format:?}:{rows}x{columns}");
        if only
            .as_ref()
            .is_some_and(|o| !o.split(',').any(|x| x == label))
        {
            continue;
        }
        let shape = GemvShape::new(format, rows, columns).expect("a shape");
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        let split =
            kernels.product_split_of(GemvShape::new(format, rows, columns).expect("a shape"));
        let counts: Vec<usize> = [8, 4, 2, 1].into_iter().filter(|&c| c <= split).collect();
        let copies = if matrix.len() > 200_000_000 {
            8
        } else {
            LAYERS
        };
        let layers: Vec<_> = (0..copies).map(|_| filled(device, &matrix)).collect();
        let tokens = 1_u32;
        let input: Vec<f32> = (0..columns).map(|_| numbers.signed_unit()).collect();
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; columns as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(columns, &source, &mut half)
                .expect("a conversion")])
            .expect("it converts");
        let mut outputs: Vec<_> = (0..copies)
            .map(|_| filled(device, &f32_bytes(&vec![0.0; rows as usize])))
            .collect();
        let mut single: Vec<Vec<f64>> = vec![Vec::new(); counts.len()];
        let mut chain: Vec<Vec<f64>> = vec![Vec::new(); counts.len()];
        for pass in 0..=PASSES {
            for slot in 0..counts.len() {
                let c = (slot + pass) % counts.len();
                for (weights, output) in layers.iter().zip(outputs.iter_mut()) {
                    let report = device
                        .run(&[tile
                            .gemv_nax_decode_spread(
                                shape, tokens, counts[c], weights, &half, output,
                            )
                            .expect("a dispatch")])
                        .expect("it runs");
                    if pass > 0 {
                        single[c].push(report.gpu_seconds);
                    }
                }
                let dispatches: Vec<_> = layers
                    .iter()
                    .zip(outputs.iter_mut())
                    .map(|(weights, output)| {
                        tile.gemv_nax_decode_spread(
                            shape, tokens, counts[c], weights, &half, output,
                        )
                        .expect("a dispatch")
                    })
                    .collect();
                let report = device.run(&dispatches).expect("it runs");
                if pass > 0 {
                    chain[c].push(report.gpu_seconds / copies as f64);
                }
            }
        }
        let bytes = matrix.len() as f64;
        let chosen = kernels.decode_simd_groups(shape, tokens);
        for (c, count) in counts.iter().enumerate() {
            let median = |times: &mut Vec<f64>| {
                times.sort_by(f64::total_cmp);
                times[times.len() / 2]
            };
            let one = median(&mut single[c]);
            let chained = median(&mut chain[c]);
            eprintln!(
                "SPREAD {label} split {split} simd groups {count}{}: single {:.1} us {:.0} GB/s, chained {:.2} us {:.0} GB/s",
                if *count == chosen { " (chosen)" } else { "" },
                one * 1e6,
                bytes / one / 1e9,
                chained * 1e6,
                bytes / chained / 1e9
            );
        }
    }
}

/// **The decode tile on a matrix as large as a step's weights** (2.1 GB for 917,504 rows): the rate of the tile itself
/// with the per-dispatch ramp amortised, to set against `test-backend-ops perf -o MUL_MAT` in llama.cpp on the same
/// rows (588 GB/s on this machine). The first rows warm the clock; quote the later ones.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn decode_tile_big_matrix_speed() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_b16b);
    let columns = 4_096u32;
    let base = block_matrix(&mut numbers, BlockFormat::Q4K, 4_096, columns);
    for rows in [
        4_096u32, 4_096, 16_384, 65_536, 262_144, 917_504, 16_384, 4_096,
    ] {
        let reps = (rows / 4_096) as usize;
        let mut matrix = Vec::with_capacity(base.len() * reps);
        for _ in 0..reps {
            matrix.extend_from_slice(&base);
        }
        let weights = filled(device, &matrix);
        let shape = GemvShape::new(BlockFormat::Q4K, rows, columns).expect("a shape");
        let input: Vec<f32> = (0..columns).map(|_| numbers.signed_unit()).collect();
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; columns as usize * 2]);
        device
            .run(&[kernels.convert_f16(columns, &source, &mut half).expect("c")])
            .expect("c");
        let mut output = filled(device, &f32_bytes(&vec![0.0; rows as usize]));
        let groups_list: Vec<usize> = match kernels.decode_simd_groups(shape, 1) {
            4 => vec![1, 2, 4],
            8 => vec![2, 4, 8],
            other => vec![other],
        };
        for simd_groups in groups_list {
            let mut times = Vec::new();
            for _ in 0..1000 {
                let r = device
                    .run(&[kernels
                        .gemv_nax_decode_spread(shape, 1, simd_groups, &weights, &half, &mut output)
                        .expect("d")])
                    .expect("r");
                times.push(r.gpu_seconds);
            }
            times.sort_by(f64::total_cmp);
            let bytes = matrix.len() as f64;
            eprintln!(
                "BIG Q4K {rows}x{columns} groups={simd_groups}: best {:.1} us {:.0} GB/s, median {:.1} us {:.0} GB/s",
                times[0] * 1e6,
                bytes / times[0] / 1e9,
                times[500] * 1e6,
                bytes / times[500] / 1e9
            );
        }
    }
}

/// **The decode tile in a chain at the 27B's own shapes**, with every SIMD-group count the split admits (the count
/// moves no bit, `the_decode_tile_spread_moves_no_bit`): `LAYERS` products of one shape on distinct weights as one
/// run of dependent dispatches, best of the second half of the passes. A diagnostic, not a check.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn decode_chain_spread_at_the_27b_shapes() {
    decode_chain_spread(
        "27B",
        0x5eed_27b0,
        &[
            (BlockFormat::Q4K, 5_120, 5_120),
            (BlockFormat::Q4K, 17_408, 5_120),
            (BlockFormat::Q4K, 5_120, 17_408),
            (BlockFormat::Q6K, 5_120, 17_408),
            (BlockFormat::Q4K, 10_240, 5_120),
            (BlockFormat::Q6K, 10_240, 5_120),
            (BlockFormat::Q4K, 6_144, 5_120),
            (BlockFormat::Q4K, 5_120, 6_144),
            (BlockFormat::Q4K, 12_288, 5_120),
            (BlockFormat::Q4K, 1_024, 5_120),
        ],
        &[1],
    );
}

/// **The decode tile in a chain at Gemma 4 E2B's `Q4_0` shapes** ([`decode_chain_spread`]): the query, key and value,
/// output, gate and up, down, per-layer gate and projection products of a layer. A diagnostic, not a check.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn decode_chain_spread_at_the_gemma4_e2b_shapes() {
    decode_chain_spread(
        "E2B",
        0x5eed_e2b0,
        &[
            (BlockFormat::Q40, 2_048, 1_536),
            (BlockFormat::Q40, 256, 1_536),
            (BlockFormat::Q40, 1_536, 2_048),
            (BlockFormat::Q40, 6_144, 1_536),
            (BlockFormat::Q40, 1_536, 6_144),
            (BlockFormat::Q40, 1_536, 12_288),
            (BlockFormat::Q40, 12_288, 1_536),
            (BlockFormat::Q40, 1_536, 256),
        ],
        &[1, 8],
    );
}

/// **The decode tile in a chain at Gemma 4 E4B's `Q4_0` shapes** ([`decode_chain_spread`]): down, gate and up, the full
/// layers' query and output, the sliding layers' query and output, key, and the per-layer gate and projection. A
/// diagnostic, not a check.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn decode_chain_spread_at_the_gemma4_e4b_shapes() {
    decode_chain_spread(
        "E4B",
        0x5eed_e4b0,
        &[
            (BlockFormat::Q40, 2_560, 10_240),
            (BlockFormat::Q40, 10_240, 2_560),
            (BlockFormat::Q40, 4_096, 2_560),
            (BlockFormat::Q40, 2_560, 4_096),
            (BlockFormat::Q40, 2_048, 2_560),
            (BlockFormat::Q40, 2_560, 2_048),
            (BlockFormat::Q40, 512, 2_560),
            (BlockFormat::Q40, 256, 2_560),
            (BlockFormat::Q40, 2_560, 256),
        ],
        &[1, 8, 32, 520],
    );
}

/// **Gemma 4 E4B's one-row products, hot and cold** (a diagnostic, not a check): each `Q4_0` layer shape of its decode
/// graph, 24 one-row products of the engine's float-reading decode
/// tile as one run, first over one weight plane (hot: it stays in the cache, as `test-backend-ops perf` times llama.cpp's)
/// and then over 24 distinct planes (cold, as a served step reads them); the best of the second half of the passes, and
/// each shape's count in a step, so the step's products sum.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn gemma4_e4b_one_row_products_hot_and_cold() {
    const RUN: usize = 24;
    const PASSES: usize = 40;
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_e4b1);
    // (format, rows, columns, products a step), the counts of llama.cpp's decode graph of the same file
    let shapes = [
        (BlockFormat::Q40, 256_u32, 2_560_u32, 42_u32),
        (BlockFormat::Q40, 512, 2_560, 40),
        (BlockFormat::Q40, 1_024, 2_560, 8),
        (BlockFormat::Q40, 2_048, 2_560, 35),
        (BlockFormat::Q40, 2_560, 256, 42),
        (BlockFormat::Q40, 2_560, 2_048, 35),
        (BlockFormat::Q40, 2_560, 4_096, 7),
        (BlockFormat::Q40, 2_560, 10_240, 42),
        (BlockFormat::Q40, 4_096, 2_560, 7),
        (BlockFormat::Q40, 10_240, 2_560, 84),
    ];
    let (mut hot_sum, mut cold_sum) = (0.0, 0.0);
    for (format, rows, columns, count) in shapes {
        let shape = GemvShape::new(format, rows, columns).expect("a shape");
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        let distinct: Vec<_> = (0..RUN).map(|_| filled(device, &matrix)).collect();
        let input: Vec<f32> = (0..columns).map(|_| numbers.signed_unit()).collect();
        let source = filled(device, &f32_bytes(&input));
        let mut outputs: Vec<_> = (0..RUN)
            .map(|_| filled(device, &f32_bytes(&vec![0.0; rows as usize])))
            .collect();
        let mut time = |hot: bool| -> f64 {
            let mut times = Vec::new();
            for pass in 0..=PASSES {
                let dispatches: Vec<_> = outputs
                    .iter_mut()
                    .enumerate()
                    .map(|(at, output)| {
                        let weights = &distinct[if hot { 0 } else { at }];
                        kernels
                            .gemv_nax_decode_f32(shape, 1, weights, &source, output)
                            .expect("a dispatch")
                    })
                    .collect();
                let report = device.run(&dispatches).expect("it runs");
                if pass >= PASSES / 2 {
                    times.push(report.gpu_seconds);
                }
            }
            times.sort_by(f64::total_cmp);
            times[0] / RUN as f64
        };
        let hot = time(true);
        let cold = time(false);
        hot_sum += hot * f64::from(count);
        cold_sum += cold * f64::from(count);
        eprintln!(
            "E4B {format:?} {rows}x{columns} x{count}: hot {:.2} us ({:.0} GB/s), cold {:.2} us ({:.0} GB/s)",
            hot * 1e6,
            matrix.len() as f64 / hot / 1e9,
            cold * 1e6,
            matrix.len() as f64 / cold / 1e9
        );
    }
    eprintln!(
        "E4B a step's Q4_0 layer products: hot {:.3} ms, cold {:.3} ms",
        hot_sum * 1e3,
        cold_sum * 1e3
    );
}

/// `LAYERS` products of `tokens` rows of each `(format, rows, columns)` on distinct weights as one run of dependent
/// dispatches, at every SIMD-group count up to 16 the split admits, the best of the second half of the passes printed
/// under `label`.
fn decode_chain_spread(label: &str, seed: u64, shapes: &[(BlockFormat, u32, u32)], tokens: &[u32]) {
    const LAYERS: usize = 24;
    const PASSES: usize = 60;
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(seed);
    for (&(format, rows, columns), &tokens) in shapes
        .iter()
        .flat_map(|shape| tokens.iter().map(move |tokens| (shape, tokens)))
    {
        let shape = GemvShape::new(format, rows, columns).expect("a shape");
        let split = kernels.product_split_of(shape);
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        let layers: Vec<_> = (0..LAYERS).map(|_| filled(device, &matrix)).collect();
        let input: Vec<f32> = (0..tokens * columns)
            .map(|_| numbers.signed_unit())
            .collect();
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(tokens * columns, &source, &mut half)
                .expect("a conversion")])
            .expect("it converts");
        let mut outputs: Vec<_> = (0..LAYERS)
            .map(|_| filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize])))
            .collect();
        let default_groups = kernels.decode_simd_groups(shape, tokens);
        let mut groups_list: Vec<usize> = (0..=4)
            .map(|p| 1usize << p)
            .filter(|g| *g <= split && split % g == 0)
            .collect();
        groups_list.sort_unstable();
        for groups in groups_list {
            let mut times = Vec::new();
            for pass in 0..=PASSES {
                let dispatches: Vec<_> = layers
                    .iter()
                    .zip(outputs.iter_mut())
                    .map(|(weights, output)| {
                        kernels
                            .gemv_nax_decode_spread(shape, tokens, groups, weights, &half, output)
                            .expect("a dispatch")
                    })
                    .collect();
                let report = device.run(&dispatches).expect("it runs");
                if pass >= PASSES / 2 {
                    times.push(report.gpu_seconds);
                }
            }
            times.sort_by(f64::total_cmp);
            let each = times[0] / LAYERS as f64;
            eprintln!(
                "{label} {format:?} {rows}x{columns} tokens={tokens} split={split} groups={groups}{}: {:.1} us a product, {:.0} GB/s",
                if groups == default_groups {
                    " (default)"
                } else {
                    ""
                },
                each * 1e6,
                matrix.len() as f64 / each / 1e9
            );
        }
    }
}

/// Inputs of the width-128 delta rule for the column-cut tests: `tokens` rows of 16 key heads and 48 value heads, a
/// half-precision state, as the 27B's delta layers run it, the value heads read in `order` (llama.cpp's tiling, or the
/// checkpoint's grouping, Qwen4's).
fn delta_inputs(
    numbers: &mut Numbers,
    tokens: usize,
    order: crate::shape::ValueHeadOrder,
) -> (DeltaShape, [Vec<f32>; 5], Vec<u8>) {
    delta_inputs_of(numbers, tokens, order, 48)
}

/// [`delta_inputs`] over `value_heads` value heads (a multiple of 16).
fn delta_inputs_of(
    numbers: &mut Numbers,
    tokens: usize,
    order: crate::shape::ValueHeadOrder,
    value_heads: usize,
) -> (DeltaShape, [Vec<f32>; 5], Vec<u8>) {
    let (key_heads, width) = (16usize, 128usize);
    let shape = DeltaShape::new(
        tokens as u32,
        key_heads as u32,
        value_heads as u32,
        width as u32,
        1.0 / (width as f32).sqrt(),
    )
    .expect("a shape")
    .with_order(order)
    .expect("an order");
    let channels = shape.channels() as usize;
    let mut mixed: Vec<f32> = (0..tokens * channels)
        .map(|_| numbers.signed_unit())
        .collect();
    for token in 0..tokens {
        for block in 0..2 * key_heads {
            let start = token * channels + block * width;
            l2_norm(&mut mixed[start..start + width], 1e-6);
        }
    }
    let gates = tokens * value_heads;
    let alpha: Vec<f32> = (0..gates).map(|_| numbers.signed_unit() * 3.0).collect();
    let beta: Vec<f32> = (0..gates).map(|_| numbers.signed_unit() * 3.0).collect();
    let dt_bias: Vec<f32> = (0..value_heads).map(|_| numbers.signed_unit()).collect();
    let decay: Vec<f32> = (0..value_heads)
        .map(|_| -0.5 * (1.0 + numbers.signed_unit().abs()))
        .collect();
    let state: Vec<u8> = (0..value_heads * width * width)
        .flat_map(|_| tenta_quant::f32_to_fp16(numbers.signed_unit() * 0.5).to_le_bytes())
        .collect();
    (shape, [mixed, alpha, beta, dt_bias, decay], state)
}

/// A half state's bytes widened exactly to `f32` ones (the same values, the `f32` state's buffer).
fn half_state_widened(state: &[u8]) -> Vec<u8> {
    state
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|word| fp16_to_f32(u16::from_le_bytes(*word)).to_le_bytes())
        .collect()
}

/// **Cutting a pass or a head's columns moves no bit.** A column of the width-128 delta rule's state is summed from that
/// column and the head's shared scalars alone, in one order per token, so the pipelined kernel (`gated_delta_lanes`, a
/// head's columns over eight threadgroups), the parts kernel (`gated_delta_parts`, a column's parts on SIMD groups, the
/// kernel of a pass of at most `DELTA_PARTS_MOST_TOKENS` rows), the same rows as single steps, and the rows cut in two
/// passes inside and at the edges of a staged block all write the same output rows and state bytes, over one token
/// (decode), verify-sized runs, a block and a half and a prompt chunk, in both value-head orders (llama.cpp's tiling and
/// Qwen4's grouping), the state in half and in `f32`. A longer run's rows bound four bytes into their buffer
/// (`gated_delta_f32` admits any four-byte view) give the same bytes.
///
/// **Mutation.** Meet the parts' partials as `((p0 + p1) + p2) + p3`, meet a full block's four tokens in another tree
/// than the lanes' (`delta_met_four`), or round the half state only at the call's end: the parts kernel's or the single
/// steps' bytes differ.
#[test]
#[ignore = "opens the Metal device"]
#[allow(clippy::too_many_lines)]
fn the_delta_rule_column_cut_moves_no_bit() {
    let Opened {
        device,
        mut kernels,
        ..
    } = open!();
    let device = &device;
    let mut numbers = Numbers(0x0d17_a000);
    for half in [true, false] {
        kernels.set_recurrent_state_half(half);
        let kernels = &kernels;
        for (order, tokens) in [
            crate::shape::ValueHeadOrder::Tiled,
            crate::shape::ValueHeadOrder::Grouped,
        ]
        .into_iter()
        .flat_map(|order| [1usize, 2, 5, 16, 17, 25, 64, 300].map(|tokens| (order, tokens)))
        {
            let (shape, inputs, state) = delta_inputs(&mut numbers, tokens, order);
            let state = if half {
                state
            } else {
                half_state_widened(&state)
            };
            let buffers = inputs
                .each_ref()
                .map(|values| filled(device, &f32_bytes(values)));
            let value_heads = shape.value_heads() as usize;
            let channels = shape.channels() as usize;
            let mut reference: Option<(Vec<u8>, Vec<u8>)> = None;
            let mut check = |got: (Vec<u8>, Vec<u8>), what: &str| match &reference {
                None => {
                    // a fingerprint of the bytes, to compare builds (FNV-1a over output then state)
                    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
                    for byte in got.0.iter().chain(&got.1) {
                        hash = (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3);
                    }
                    eprintln!("DELTA-BYTES half={half} {order:?} tokens={tokens} fnv={hash:016x}");
                    reference = Some(got);
                }
                Some(first) => assert!(
                    *first == got,
                    "half={half} {order:?}: {what} differs over {tokens} tokens"
                ),
            };
            {
                // the rows from `first` in passes of `cuts` tokens on the pipelined kernel or the parts kernel
                let passes = |cuts: &[usize], parts: bool| -> (Vec<u8>, Vec<u8>) {
                    let mut state_buffer = filled(device, &state);
                    let mut output = filled(device, &f32_bytes(&vec![0.0; tokens * 48 * 128]));
                    let mut first = 0;
                    for &cut in cuts {
                        let pass = DeltaShape::new(
                            cut as u32,
                            shape.key_heads(),
                            shape.value_heads(),
                            128,
                            shape.query_scale(),
                        )
                        .and_then(|pass| pass.with_order(order))
                        .expect("a pass");
                        let view = |buffer, row: usize| {
                            crate::device::MetalView::new(buffer, first * row * 4, cut * row * 4)
                                .expect("a view")
                        };
                        let out = crate::device::MetalViewMut::new(
                            &mut output,
                            first * value_heads * 128 * 4,
                            cut * value_heads * 128 * 4,
                        )
                        .expect("a view");
                        let operands = (
                            view(&buffers[0], channels),
                            view(&buffers[1], value_heads),
                            view(&buffers[2], value_heads),
                        );
                        let dispatch = if parts {
                            kernels.gated_delta_parts(
                                pass,
                                operands.0,
                                operands.1,
                                operands.2,
                                &buffers[3],
                                &buffers[4],
                                &mut state_buffer,
                                out,
                            )
                        } else {
                            kernels.gated_delta_lanes(
                                pass,
                                operands.0,
                                operands.1,
                                operands.2,
                                &buffers[3],
                                &buffers[4],
                                &mut state_buffer,
                                out,
                            )
                        };
                        device
                            .run(&[dispatch.expect("a dispatch")])
                            .expect("it runs");
                        first += cut;
                    }
                    (output.as_bytes().to_vec(), state_buffer.as_bytes().to_vec())
                };
                check(passes(&[tokens], false), "the pipelined kernel");
                check(passes(&[tokens], true), "the parts kernel");
                check(passes(&vec![1; tokens], true), "single steps");
                for cut in [1usize, 4, 15, 16, 17] {
                    if cut < tokens {
                        check(
                            passes(&[cut, tokens - cut], false),
                            &format!("passes cut at {cut}"),
                        );
                    }
                }
            }
            // the rows bound four bytes into their buffer (a view the pipelined kernels admit): their four-float copies
            // read them unaligned, the same bits
            if tokens > crate::kernels::DELTA_PARTS_MOST_TOKENS as usize {
                let rows = f32_bytes(&inputs[0]);
                let shifted = filled(device, &[&[0_u8; 4][..], &rows].concat());
                let mut state_buffer = filled(device, &state);
                let mut output = filled(device, &f32_bytes(&vec![0.0; tokens * 48 * 128]));
                let dispatch = kernels.gated_delta_f32(
                    shape,
                    crate::device::MetalView::new(&shifted, 4, rows.len()).expect("a view"),
                    &buffers[1],
                    &buffers[2],
                    &buffers[3],
                    &buffers[4],
                    &mut state_buffer,
                    &mut output,
                );
                device
                    .run(&[dispatch.expect("a dispatch")])
                    .expect("it runs");
                check(
                    (output.as_bytes().to_vec(), state_buffer.as_bytes().to_vec()),
                    "the rows four bytes into their buffer",
                );
            }
        }
    }
}

/// **The eight-lane order is no less accurate than the four-lane one it replaced** at Qwen4-35B-A3B's shape (16 key and
/// 32 value heads of 128, grouped) over 256 tokens: the pipelined kernel's output rows and final state against the
/// recurrence in `f64` from the same `f32` operands (the half state rounded to half after every token there too), the
/// worst and the RMS error printed (`DELTA-ACCURACY`) and held at or under the four-lane kernel's on these inputs
/// (`FOUR_LANE`, measured on the M5 Max 2026-12-13 before it was deleted).
#[test]
#[ignore = "opens the Metal device"]
#[allow(clippy::too_many_lines)]
fn the_eight_lane_delta_rule_is_no_less_accurate() {
    let Opened {
        device,
        mut kernels,
        ..
    } = open!();
    let device = &device;
    let tokens = 256_usize;
    let mut numbers = Numbers(0x0d17_acc0);
    let (shape, inputs, state) = delta_inputs_of(
        &mut numbers,
        tokens,
        crate::shape::ValueHeadOrder::Grouped,
        32,
    );
    let [mixed, alpha, beta_raw, dt_bias, decay_scale] = &inputs;
    let (key_heads, value_heads, width) = (16_usize, 32_usize, 128_usize);
    let channels = shape.channels() as usize;
    let key_span = key_heads * width;
    let scale = f64::from(shape.query_scale());
    let half_values: Vec<f32> = state
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| fp16_to_f32(u16::from_le_bytes(*word)))
        .collect();
    // the recurrence in f64, `round` applied to the state after every token
    let exact = |round: &dyn Fn(f64) -> f64| -> (Vec<f64>, Vec<f64>) {
        let mut s: Vec<f64> = half_values.iter().map(|v| f64::from(*v)).collect();
        let mut out = vec![0.0_f64; tokens * value_heads * width];
        for t in 0..tokens {
            let row = &mixed[t * channels..(t + 1) * channels];
            for h in 0..value_heads {
                let kh = h / (value_heads / key_heads);
                let q = &row[kh * width..(kh + 1) * width];
                let k = &row[key_span + kh * width..key_span + (kh + 1) * width];
                let v = &row[2 * key_span + h * width..2 * key_span + (h + 1) * width];
                let a = f64::from(alpha[t * value_heads + h]) + f64::from(dt_bias[h]);
                let softplus = if a > 20.0 { a } else { (1.0 + a.exp()).ln() };
                let decay = (softplus * f64::from(decay_scale[h])).exp();
                let beta = 1.0 / (1.0 + (-f64::from(beta_raw[t * value_heads + h])).exp());
                let head = &mut s[h * width * width..(h + 1) * width * width];
                for j in 0..width {
                    let mut read = 0.0;
                    for i in 0..width {
                        head[i * width + j] *= decay;
                        read += head[i * width + j] * f64::from(k[i]);
                    }
                    let delta = beta * (f64::from(v[j]) - read);
                    let mut o = 0.0;
                    for i in 0..width {
                        head[i * width + j] += f64::from(k[i]) * delta;
                        o += head[i * width + j] * f64::from(q[i]) * scale;
                        head[i * width + j] = round(head[i * width + j]);
                    }
                    out[(t * value_heads + h) * width + j] = o;
                }
            }
        }
        (out, s)
    };
    let errors = |got: &[f32], want: &[f64]| -> (f64, f64) {
        let mut worst = 0.0_f64;
        let mut squares = 0.0_f64;
        for (g, w) in got.iter().zip(want) {
            let d = (f64::from(*g) - w).abs();
            worst = worst.max(d);
            squares += d * d;
        }
        (worst, (squares / want.len() as f64).sqrt())
    };
    let buffers = inputs
        .each_ref()
        .map(|values| filled(device, &f32_bytes(values)));
    // (state, output worst, output RMS, state worst, state RMS) of the four-lane kernel, each rounded up in its last digit
    const FOUR_LANE: [(&str, f64, f64, f64, f64); 2] = [
        ("f32", 1.597e-8, 5.364e-10, 6.494e-8, 3.433e-9),
        ("half", 4.467e-6, 2.904e-8, 1.222e-4, 4.820e-7),
    ];
    for half in [false, true] {
        kernels.set_recurrent_state_half(half);
        let (want_out, want_state) = if half {
            exact(&|x| f64::from(fp16_to_f32(tenta_quant::f32_to_fp16(x as f32))))
        } else {
            exact(&|x| x)
        };
        let mut state_buffer = filled(
            device,
            &if half {
                state.clone()
            } else {
                half_state_widened(&state)
            },
        );
        let mut output = filled(device, &f32_bytes(&vec![0.0; tokens * value_heads * width]));
        let dispatch = kernels.gated_delta_lanes(
            shape,
            &buffers[0],
            &buffers[1],
            &buffers[2],
            &buffers[3],
            &buffers[4],
            &mut state_buffer,
            &mut output,
        );
        device
            .run(&[dispatch.expect("a dispatch")])
            .expect("it runs");
        let got_state: Vec<f32> = if half {
            state_buffer
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|word| fp16_to_f32(u16::from_le_bytes(*word)))
                .collect()
        } else {
            read_f32s(&state_buffer)
        };
        let out = errors(&read_f32s(&output), &want_out);
        let st = errors(&got_state, &want_state);
        let name = if half { "half" } else { "f32" };
        eprintln!(
            "DELTA-ACCURACY state={name}: output worst {:.3e} rms {:.3e}, state worst {:.3e} rms {:.3e}",
            out.0, out.1, st.0, st.1
        );
        let (_, out_worst, out_rms, state_worst, state_rms) = FOUR_LANE[usize::from(half)];
        assert!(
            out.0 <= out_worst && out.1 <= out_rms && st.0 <= state_worst && st.1 <= state_rms,
            "{name} state: the eight-lane order's error is past the four-lane kernel's"
        );
    }
}

/// **Diagnostic: the delta rule's device time at Qwen4-35B-A3B's shape** (16 key and 32 value heads of 128, grouped;
/// ignored, prints `DELTA`): one row, 16 rows and a 2,048-row prompt pass, the state in half and in `f32`, over `f32`
/// rows (the dispatcher's kernel for the pass) and, on the `f32` state, bf16 rows (the bf16 road's prompt kernel). Each
/// figure the best of 300 runs.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn delta_rule_column_cut_speed() {
    let Opened {
        device,
        mut kernels,
        ..
    } = open!();
    let mut numbers = Numbers(0x0d17_a001);
    for (half, road) in [
        (true, "f32 rows"),
        (false, "f32 rows"),
        (false, "bf16 rows"),
    ] {
        kernels.set_recurrent_state_half(half);
        for tokens in [1usize, 16, 2_048] {
            let (shape, inputs, state) = delta_inputs_of(
                &mut numbers,
                tokens,
                crate::shape::ValueHeadOrder::Grouped,
                32,
            );
            let state = if half {
                state
            } else {
                half_state_widened(&state)
            };
            let buffers = inputs
                .each_ref()
                .map(|values| filled(&device, &f32_bytes(values)));
            let bf16 = |values: &[f32]| -> Vec<u8> {
                values
                    .iter()
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect()
            };
            let bf16_buffers =
                [&inputs[0], &inputs[1], &inputs[2]].map(|v| filled(&device, &bf16(v)));
            let mut state_buffer = filled(&device, &state);
            let mut output = filled(&device, &f32_bytes(&vec![0.0; tokens * 32 * 128]));
            let mut best = f64::MAX;
            for _ in 0..300 {
                let dispatch = match road {
                    "bf16 rows" => kernels.gated_delta_bf16(
                        shape,
                        &bf16_buffers[0],
                        &bf16_buffers[1],
                        &bf16_buffers[2],
                        &buffers[3],
                        &buffers[4],
                        &mut state_buffer,
                        &mut output,
                    ),
                    _ => kernels.gated_delta_f32(
                        shape,
                        &buffers[0],
                        &buffers[1],
                        &buffers[2],
                        &buffers[3],
                        &buffers[4],
                        &mut state_buffer,
                        &mut output,
                    ),
                };
                let report = device
                    .run(&[dispatch.expect("a dispatch")])
                    .expect("it runs");
                best = best.min(report.gpu_seconds);
            }
            eprintln!(
                "DELTA state={} {road} tokens={tokens}: {:.1} us",
                if half { "half" } else { "f32" },
                best * 1e6
            );
        }
    }
}

/// **The matrix-vector Q4_K product against the matrix-unit tile at the 27B's shapes**, in a chain of distinct matrices, for
/// 1, 4, 8 and 16 rows; the rows of the pass are checked equal to the same rows alone. A diagnostic, not a check.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn vec_mv_chain_at_the_27b_shapes() {
    const LAYERS: usize = 24;
    const PASSES: usize = 60;
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_3a1d);
    for (rows, columns) in [
        (5_120u32, 5_120u32),
        (17_408, 5_120),
        (5_120, 17_408),
        (10_240, 5_120),
        (1_024, 5_120),
    ] {
        let format = BlockFormat::Q4K;
        let shape = GemvShape::new(format, rows, columns).expect("a shape");
        let matrix = block_matrix(&mut numbers, format, rows, columns);
        let layers: Vec<_> = (0..LAYERS).map(|_| filled(device, &matrix)).collect();
        for tokens in [1u32, 4, 8, 16] {
            let input: Vec<f32> = (0..tokens * columns)
                .map(|_| numbers.signed_unit())
                .collect();
            let source = filled(device, &f32_bytes(&input));
            let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
            device
                .run(&[kernels
                    .convert_f16(tokens * columns, &source, &mut half)
                    .expect("c")])
                .expect("c");
            let mut outputs: Vec<_> = (0..LAYERS)
                .map(|_| filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize])))
                .collect();
            let mut tile_time = f64::MAX;
            for pass in 0..=PASSES {
                let dispatches: Vec<_> = layers
                    .iter()
                    .zip(outputs.iter_mut())
                    .map(|(weights, output)| {
                        kernels
                            .gemv_nax_decode(shape, tokens, weights, &half, output)
                            .expect("d")
                    })
                    .collect();
                let report = device.run(&dispatches).expect("r");
                if pass >= PASSES / 2 {
                    tile_time = tile_time.min(report.gpu_seconds);
                }
            }
            let mut vector_time = f64::MAX;
            for pass in 0..=PASSES {
                let dispatches: Vec<_> = layers
                    .iter()
                    .zip(outputs.iter_mut())
                    .map(|(weights, output)| {
                        kernels
                            .gemv_vec_mv(tokens, tokens as usize, shape, weights, &half, output)
                            .expect("d")
                    })
                    .collect();
                let report = device.run(&dispatches).expect("r");
                if pass >= PASSES / 2 {
                    vector_time = vector_time.min(report.gpu_seconds);
                }
            }
            eprintln!(
                "VM {rows}x{columns} rows={tokens}: tile {:.1} us, vector {:.1} us ({:+.0} %)",
                tile_time / LAYERS as f64 * 1e6,
                vector_time / LAYERS as f64 * 1e6,
                (vector_time / tile_time - 1.0) * 100.0
            );
        }
    }
}

/// **Whether one 16x32x32 matrix op sums as two 16x32x16 ops accumulated** (a question for the attention: its value
/// product runs K = 16 steps). One SIMD group a trial, both in the tensor layout of the prompt product (K contiguous,
/// the right operand transposed, relaxed precision as the attention asks), over random rows of halves with large and
/// tiny terms mixed. Prints how many of the trials' outputs differ in any bit. A diagnostic.
#[test]
#[ignore = "a probe of the device, not a check: run alone with --nocapture"]
fn one_k32_op_against_two_k16_ops() {
    // Trial t: A is 32 x 64 halves (rows x K), B is 32 x 64 (columns x K, K contiguous). Four results of the 16 x 32 block
    // of rows 0..15 and, for the M probe, rows 16..31: K=64 in one op, in two K=32 ops, in four K=16 ops, and a 32-row
    // op over K=16 steps against the 16-row one.
    const SOURCE: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
template <uint M, uint K>
inline void steps(device half *a, device half *b, device float *c, uint rows_at) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> ta(a + rows_at * 64, dextents<int32_t, 2>(64, M),
                                                                array<int32_t, 2>{1, 64});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tb(b, dextents<int32_t, 2>(64, 32),
                                                                array<int32_t, 2>{1, 64});
    constexpr auto d = matmul2d_descriptor(M, 32, K, false, true, true,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroup> op;
    auto a0 = ta.slice(0, 0);
    auto b0 = tb.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (uint i = 0; i < acc.get_capacity(); ++i) { acc[i] = 0.0f; }
    for (uint k = 0; k < 64; k += K) {
        auto ak = ta.slice(k, 0);
        auto bk = tb.slice(k, 0);
        op.run(ak, bk, acc);
    }
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tc(c, dextents<int32_t, 2>(32, M),
                                                                 array<int32_t, 2>{1, 32});
    acc.store(tc);
}
kernel void k_split_probe(device half *a [[buffer(0)]], device half *b [[buffer(1)]],
                          device float *out [[buffer(2)]], uint trial [[threadgroup_position_in_grid]]) {
    device half *at = a + trial * 32 * 64;
    device half *bt = b + trial * 32 * 64;
    device float *o = out + trial * 5 * 32 * 32;
    steps<16, 64>(at, bt, o + 0 * 1024, 0);
    steps<16, 32>(at, bt, o + 1 * 1024, 0);
    steps<16, 16>(at, bt, o + 2 * 1024, 0);
    steps<32, 16>(at, bt, o + 3 * 1024, 0);
    steps<16, 16>(at, bt, o + 4 * 1024, 16);
}
"#;
    let Opened { device, .. } = &open!();
    let library = match device.compile(SOURCE) {
        Ok(library) => library,
        Err(error) => {
            eprintln!("the probe did not compile: {error:?}");
            return;
        }
    };
    let pipeline = device
        .pipeline(&library, "k_split_probe")
        .expect("a pipeline");
    const TRIALS: usize = 4_096;
    let mut numbers = Numbers(0x0e32_1616);
    for (label, spread) in [
        ("uniform", 0u32),
        ("mixed magnitudes", 1),
        ("one large term a row", 2),
    ] {
        let mut a = Vec::with_capacity(TRIALS * 32 * 64);
        for index in 0..TRIALS * 32 * 64 {
            let unit = numbers.signed_unit();
            let value = match spread {
                0 => unit,
                1 => unit * [1.0e-3, 1.0, 64.0, 2.0e-2][index % 4],
                _ => {
                    if index % 32 == (index / 512) % 32 {
                        unit * 900.0
                    } else {
                        unit * 1.0e-2
                    }
                }
            };
            a.push(tenta_quant::f32_to_fp16(value));
        }
        let b: Vec<u16> = (0..TRIALS * 32 * 64)
            .map(|_| tenta_quant::f32_to_fp16(numbers.signed_unit()))
            .collect();
        let a_buffer = filled(
            device,
            &a.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>(),
        );
        let b_buffer = filled(
            device,
            &b.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>(),
        );
        let mut out = filled(device, &vec![0u8; TRIALS * 5 * 1024 * 4]);
        device
            .run(&[crate::device::MetalDispatch::checked(
                &pipeline,
                vec![
                    crate::device::KernelInput::bind(&a_buffer),
                    crate::device::KernelInput::bind(&b_buffer),
                    crate::device::KernelOutput::bind(&mut out),
                ],
                [TRIALS, 1, 1],
                [32, 1, 1],
            )])
            .expect("it runs");
        let got = read_f32s(&out);
        let block = |trial: usize, which: usize| {
            &got[(trial * 5 + which) * 1024..(trial * 5 + which + 1) * 1024]
        };
        let (mut k64, mut k32, mut m32_low, mut m32_high) = (0usize, 0usize, 0usize, 0usize);
        for trial in 0..TRIALS {
            let k16 = block(trial, 2);
            let differ = |x: &[f32], y: &[f32]| {
                x.iter()
                    .zip(y)
                    .filter(|(p, q)| p.to_bits() != q.to_bits())
                    .count()
            };
            k64 += differ(&block(trial, 0)[..512], &k16[..512]);
            k32 += differ(&block(trial, 1)[..512], &k16[..512]);
            m32_low += differ(&block(trial, 3)[..512], &k16[..512]);
            m32_high += differ(&block(trial, 3)[512..], &block(trial, 4)[..512]);
        }
        let exact: f64 = (0..64)
            .map(|k| f64::from(fp16_to_f32(a[k])) * f64::from(fp16_to_f32(b[k])))
            .sum();
        eprintln!(
            "K-SPLIT {label}: of {} outputs, K=64 one op {k64}, K=32 two ops {k32}, 32 rows (first 16) {m32_low}, \
             32 rows (last 16) {m32_high} differ from K=16 steps; c[0][0] {} against f64 {exact}",
            TRIALS * 512,
            block(0, 2)[0]
        );
    }
}

/// **A lone decode row's `Q4_0` product is its definition, bit for bit** (`vec_decode_q40_lone_row`, the owner's exception
/// of 2026-12-05, ADR-0050 amendment of 2026-12-05): every output of the kernel equals
/// [`crate::test_support::lone_row_product_oracle`]'s over E4B's and E2B's `Q4_0` shapes, a row count that is no whole
/// number of the kernel's eight rows a threadgroup, and the resident layout's row groups, under activations from 1e-3 to
/// 30 in size and of both signs; and every output is within 2^-16 of the sum of its terms' sizes of the exact product
/// (the bound the batch's tile keeps, which rounds each activation to half, is far wider).
///
/// **Mutation caught (2026-12-05):** the xor tree's distances in reverse order, the high nibbles' scales 2^-4 and 2^-12
/// swapped, `sumy` adding the high half's activations before the low half's: each fails here (165, 256 and 214 of the
/// first shape's 256 outputs differ).
#[test]
#[ignore = "runs on the Apple GPU"]
fn a_lone_rows_q40_product_is_its_definition_bit_for_bit() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_1e40);
    let cases = [
        (256_u32, 2_560_u32, 0_u32),
        (2_048, 2_560, 0),
        (2_560, 256, 0),
        (2_560, 2_048, 0),
        (2_560, 10_240, 0),
        (10_240, 2_560, 0),
        (1_536, 12_288, 0),
        (101, 512, 0),
        (2_560, 2_048, 2),
        (1_024, 2_560, 4),
    ];
    for (rows, columns, shift) in cases {
        let shape = GemvShape::new(BlockFormat::Q40, rows, columns)
            .and_then(|shape| shape.with_group_shift(shift))
            .expect("a shape");
        let padded = rows.next_multiple_of(1 << shift);
        let matrix = block_matrix(&mut numbers, BlockFormat::Q40, padded, columns);
        assert_eq!(matrix.len(), shape.weight_bytes());
        let weights = filled(device, &matrix);
        for trial in 0..3 {
            let size = [1e-3_f32, 1.0, 30.0][trial];
            let mut input: Vec<f32> = (0..columns).map(|_| numbers.signed_unit() * size).collect();
            // a negative zero leads a half block: its sum keeps the sign
            input[0] = -0.0;
            input[1] = -0.0;
            let source = filled(device, &f32_bytes(&input));
            let mut output = filled(device, &vec![0xee_u8; rows as usize * 4]);
            device
                .run(&[kernels
                    .gemv_lone_row(shape, &weights, &source, &mut output)
                    .expect("a dispatch")])
                .expect("it runs");
            let answer = read_f32s(&output);
            let oracle = crate::test_support::lone_row_product_oracle(
                &matrix,
                rows as usize,
                columns as usize,
                shift,
                &input,
            );
            let differ = answer
                .iter()
                .zip(&oracle)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                differ, 0,
                "{rows}x{columns} shift {shift} size {size}: {differ} of {rows} differ from the definition"
            );
            // within the bound of the exact product
            let exact = q40_exact_rows(&matrix, rows as usize, columns as usize, shift, &input);
            for (row, (got, (value, magnitude))) in answer.iter().zip(&exact).enumerate() {
                let error = (f64::from(*got) - value).abs();
                assert!(
                    error <= magnitude * f64::powi(2.0, -16),
                    "{rows}x{columns} row {row}: {got} against {value} (sizes {magnitude})"
                );
            }
        }
    }
}

/// **The drafter head's mask writes out exactly the words a draft never proposes** (`dflash_mask_words_f32`, ADR-0016
/// amendment of 2026-12-16): over 5 rows of 262,144 logits (Gemma 4's vocabulary) and the 15 words of a list that
/// begins at word 0 and ends at the last, each listed word of every row is negative infinity and every other logit keeps
/// its bits, a row with a NaN included; a row of nothing but NaN stays so, its listed words too, and names no token; the
/// other rows' greedy picks never name a listed word.
#[test]
#[ignore = "runs on the Apple GPU"]
fn the_drafter_heads_mask_writes_out_only_the_never_proposed_words() {
    let opened = &open!();
    let Opened {
        device, kernels, ..
    } = opened;
    let mut numbers = Numbers(0x6d61_736b);
    let (rows, vocabulary) = (7_usize, 262_144_usize);
    let list: Vec<u32> = (0..15_u32)
        .map(|i| match i {
            0 => 0,
            14 => vocabulary as u32 - 1,
            _ => 1_000 + i * 17_389,
        })
        .collect();
    let mut logits: Vec<f32> = (0..rows * vocabulary)
        .map(|_| numbers.signed_unit() * 8.0)
        .collect();
    // each listed word the largest logit of row 0, one NaN in row 3
    for word in &list {
        logits[*word as usize] = 1e30;
    }
    logits[3 * vocabulary + 77] = f32::NAN;
    // row 4 holds no number; rows 5 and 6 hold only the listed word 0 beside NaN (row 5) or `-inf` (row 6): once it
    // is masked, nothing is above negative infinity
    for logit in &mut logits[4 * vocabulary..6 * vocabulary] {
        *logit = f32::NAN;
    }
    for logit in &mut logits[6 * vocabulary..] {
        *logit = f32::NEG_INFINITY;
    }
    logits[5 * vocabulary] = 3.0;
    logits[6 * vocabulary] = 3.0;
    let mut buffer = filled(device, &f32_bytes(&logits));
    let words: Vec<u8> = list.iter().flat_map(|word| word.to_le_bytes()).collect();
    let list_buffer = filled(device, &words);
    device
        .run(&[kernels
            .picks
            .dflash_mask_words_f32(
                (rows as u32, vocabulary as u32, list.len() as u32),
                &list_buffer,
                &mut buffer,
            )
            .expect("a dispatch")])
        .expect("it runs");
    let answer = read_f32s(&buffer);
    for row in 0..rows {
        for column in 0..vocabulary {
            let (got, was) = (
                answer[row * vocabulary + column],
                logits[row * vocabulary + column],
            );
            if list.contains(&(column as u32)) && !was.is_nan() {
                assert_eq!(
                    got,
                    f32::NEG_INFINITY,
                    "row {row} word {column} is not written out"
                );
            } else {
                assert_eq!(
                    got.to_bits(),
                    was.to_bits(),
                    "row {row} logit {column} moved"
                );
            }
        }
        let best = (0..vocabulary)
            .filter(|column| !answer[row * vocabulary + column].is_nan())
            .max_by(|a, b| answer[row * vocabulary + a].total_cmp(&answer[row * vocabulary + b]));
        match best {
            Some(best) if row < 5 => assert!(
                !list.contains(&(best as u32)),
                "row {row} picks listed word {best}"
            ),
            Some(_) => {}
            None => assert!(row == 4 || row == 5, "row {row} lost its numbers"),
        }
    }
    // the draft's own pick over the masked rows (the whole record): rows 0 to 3 propose an unlisted word, and rows 4 to
    // 6 (no number; the masked word 0 beside NaN; beside `-inf`) end a draft, proposing nothing
    let masked: Vec<Vec<f32>> = answer
        .chunks_exact(vocabulary)
        .map(<[f32]>::to_vec)
        .collect();
    let order: Vec<u32> = (0..rows as u32).collect();
    let records = device_picks(opened, &masked, &order, PickRecord::Whole);
    for (row, record) in records.iter().enumerate() {
        let proposed = crate::hybrid::dflash_proposals_of(record, 1, 1);
        if row < 4 {
            assert_eq!(proposed[0].len(), 1, "row {row} proposes nothing");
            assert!(
                !list.contains(&proposed[0][0]),
                "row {row} proposes listed word {}",
                proposed[0][0]
            );
        } else {
            assert_eq!(
                proposed,
                vec![Vec::<u32>::new()],
                "row {row} proposes a word"
            );
        }
    }
}

/// **A lone decode row's affine product is its definition, bit for bit** (`vec_decode_affine_lone_row_b<bits>`, the
/// exception of 2026-12-05 widened to the MLX affine step on 2026-12-07): every output of the kernel equals
/// [`crate::test_support::lone_row_affine_oracle_over`]'s at each count of partial sums a shape may be given (8, 16 and
/// 32, `kernels::lone_affine_partials`) and every MLX width and group, over the 31B's shapes and a row count
/// that is no whole number of the 32-row groups, under activations from 1e-3 to 30 in size and of both signs, with its
/// steps' headers `f32` and, at the groups of 32 and 64, a release's own `BF16` and `F16` (the native-format rule); and
/// every output is within 2^-16 of the sum of its terms' sizes (a scaled code's and a bias's apart) of the exact product.
#[test]
#[ignore = "runs on the Apple GPU"]
fn a_lone_rows_affine_product_is_its_definition_bit_for_bit() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_aff1);
    let mut cases = vec![
        (5_376_u32, 5_376_u32, 4_u32, 64_usize),
        (21_504, 5_376, 4, 64),
        (5_376, 21_504, 4, 64),
        (8_192, 5_376, 8, 64),
        (5_376, 21_504, 8, 64),
        (101, 512, 4, 64),
    ];
    for bits in tenta_execution_artifact::AFFINE_BITS {
        for group in tenta_execution_artifact::AFFINE_GROUPS {
            cases.push((96, 1_024, bits, group));
        }
    }
    let headers = [
        tenta_execution_artifact::AffineScaleEncoding::F32,
        tenta_execution_artifact::AffineScaleEncoding::Bf16,
        tenta_execution_artifact::AffineScaleEncoding::F16,
    ];
    for ((rows, columns, bits, group), header) in cases.into_iter().flat_map(|case| {
        headers
            .into_iter()
            .filter(move |header| {
                case.3 <= 64 || *header == tenta_execution_artifact::AffineScaleEncoding::F32
            })
            .map(move |header| (case, header))
    }) {
        let setting = tenta_execution_artifact::AffineResident::new(bits, group)
            .expect("a setting")
            .with_header(header);
        let shape = GemvShape::new(BlockFormat::Affine(setting), rows, columns)
            .and_then(|shape| shape.with_group_shift(5))
            .expect("a shape");
        // codes of every value, then each step's header a finite scale and bias
        let mut matrix = vec![0_u8; shape.weight_bytes()];
        numbers.bytes(&mut matrix);
        let step = setting.step_bytes();
        let pairs = 128 / group;
        for at in (0..matrix.len()).step_by(step) {
            for pair in 0..pairs {
                let values = (numbers.signed_unit() * 0.05, numbers.signed_unit() * 0.5);
                crate::test_support::write_affine_pair(
                    setting,
                    &mut matrix[at..at + step],
                    pair,
                    values,
                );
            }
        }
        let weights = filled(device, &matrix);
        for size in [1e-3_f32, 1.0, 30.0] {
            let mut input: Vec<f32> = (0..columns).map(|_| numbers.signed_unit() * size).collect();
            input[0] = -0.0;
            let source = filled(device, &f32_bytes(&input));
            // every count of partial sums a shape may be given, each against the definition at that count
            for partials in [8_u32, 16, 32] {
                let mut output = filled(device, &vec![0xee_u8; rows as usize * 4]);
                device
                    .run(&[kernels
                        .gemv_lone_row_over(partials, shape, &weights, &source, &mut output)
                        .expect("a dispatch")])
                    .expect("it runs");
                let answer = read_f32s(&output);
                let oracle = crate::test_support::lone_row_affine_oracle_over(
                    partials as usize,
                    &matrix,
                    rows as usize,
                    columns as usize,
                    setting,
                    &input,
                );
                let differ = answer
                    .iter()
                    .zip(&oracle)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    differ, 0,
                    "{rows}x{columns} {bits}-bit group {group} {header:?} size {size} over {partials} sums: {differ} of {rows} differ from the definition"
                );
                for (row, got) in answer.iter().enumerate() {
                    let (value, magnitude) =
                        affine_exact_row(&matrix, row, columns as usize, setting, &input);
                    let error = (f64::from(*got) - value).abs();
                    assert!(
                        error <= magnitude * f64::powi(2.0, -16),
                        "{rows}x{columns} {bits}-bit row {row} over {partials} sums: {got} against {value} (sizes {magnitude})"
                    );
                }
            }
        }
    }
}

/// **One affine plane in two header widths**: `rows × columns` of random codes in `setting`'s `f32`-header layout and
/// in `header`'s, each step's pairs values `header` holds exactly, so the two layouts name the same weights.
fn affine_twins(
    numbers: &mut Numbers,
    setting: tenta_execution_artifact::AffineResident,
    header: tenta_execution_artifact::AffineScaleEncoding,
    rows: u32,
    columns: u32,
) -> (Vec<u8>, Vec<u8>) {
    let wide = setting.with_header(tenta_execution_artifact::AffineScaleEncoding::F32);
    let narrow = setting.with_header(header);
    let steps = (rows as usize).div_ceil(32) * 32 * columns as usize / 128;
    let (mut w, mut n) = (
        vec![0_u8; steps * wide.step_bytes()],
        vec![0_u8; steps * narrow.step_bytes()],
    );
    let mut codes = vec![0_u8; setting.code_bytes()];
    for step in 0..steps {
        let (ws, ns) = (
            &mut w[step * wide.step_bytes()..(step + 1) * wide.step_bytes()],
            &mut n[step * narrow.step_bytes()..(step + 1) * narrow.step_bytes()],
        );
        for g in 0..128 / setting.group() {
            let pair = (numbers.signed_unit() * 0.05, numbers.signed_unit() * 0.5);
            let kept = crate::test_support::write_affine_pair(narrow, ns, g, pair);
            crate::test_support::write_affine_pair(wide, ws, g, kept);
        }
        numbers.bytes(&mut codes);
        ws[wide.header_bytes()..].copy_from_slice(&codes);
        ns[narrow.header_bytes()..].copy_from_slice(&codes);
    }
    (w, n)
}

/// **A release's own header width moves no bit** (the native-format rule: an MLX affine plane keeps its pairs `BF16` or
/// `F16` as the release stores them and every kernel widens them exactly): over one plane laid out with `f32` pairs and
/// with the same values in `BF16` and `F16` pairs, the lone decode row, the decode tile at 3 and 16 rows, the prompt
/// product at 37 rows, the gather and the W8A8 block product answer the same bits, at 4 and 8 bits, groups of 32 and 64,
/// a matrix of each split the decode tile takes.
#[test]
#[ignore = "runs on the Apple GPU"]
fn an_affine_planes_header_width_moves_no_bit() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_b16f);
    let tokens = 37_u32;
    for (bits, group, rows, columns) in [
        (8_u32, 64_usize, 101_u32, 1_024_u32),
        (4, 32, 96, 2_048),
        (8, 64, 6_000, 8_192),
        (8, 64, 2_050, 16_384),
        (4, 64, 2_070, 28_672),
    ] {
        for header in [
            tenta_execution_artifact::AffineScaleEncoding::Bf16,
            tenta_execution_artifact::AffineScaleEncoding::F16,
        ] {
            let setting =
                tenta_execution_artifact::AffineResident::new(bits, group).expect("a setting");
            let (wide, narrow) = affine_twins(&mut numbers, setting, header, rows, columns);
            let input: Vec<f32> = (0..tokens * columns)
                .map(|_| numbers.signed_unit())
                .collect();
            let source = filled(device, &f32_bytes(&input));
            let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
            device
                .run(&[kernels
                    .convert_f16(tokens * columns, &source, &mut half)
                    .expect("converted")])
                .expect("ran");
            let answers = |layout: tenta_execution_artifact::AffineResident, bytes: &[u8]| {
                let format = BlockFormat::Affine(layout);
                let weights = filled(device, bytes);
                let gemv = GemvShape::new(format, rows, columns)
                    .and_then(|shape| shape.with_group_shift(5))
                    .expect("a shape");
                let mut all = Vec::new();
                let mut lone = filled(device, &vec![0xee_u8; rows as usize * 4]);
                device
                    .run(&[kernels
                        .gemv_lone_row(gemv, &weights, &source, &mut lone)
                        .expect("the lone row")])
                    .expect("ran");
                all.push(read_f32s(&lone));
                for count in [3_u32, 16] {
                    let mut tile = filled(device, &vec![0xee_u8; (count * rows) as usize * 4]);
                    device
                        .run(&[kernels
                            .gemv_nax_decode(gemv, count, &weights, &half, &mut tile)
                            .expect("the decode tile")])
                        .expect("ran");
                    all.push(read_f32s(&tile));
                }
                let mut prompt = filled(device, &vec![0xee_u8; (tokens * rows) as usize * 4]);
                let gemm = GemmShape::new(format, tokens, rows, columns)
                    .and_then(|shape| shape.with_group_shift(5))
                    .expect("a shape");
                device
                    .run(&[kernels
                        .gemm_mpp_f16(gemm, &weights, &half, &mut prompt)
                        .expect("the prompt product")])
                    .expect("ran");
                all.push(read_f32s(&prompt));
                let picked = [0_u32, rows - 1, 7, 7];
                let gather = GatherShape::new(format, rows, columns, picked.len() as u32)
                    .and_then(|shape| shape.with_group_shift(5))
                    .expect("a gather");
                let ids = filled(
                    device,
                    &picked
                        .iter()
                        .flat_map(|id| id.to_le_bytes())
                        .collect::<Vec<_>>(),
                );
                let mut rows_out = device.allocate(gather.output_bytes()).expect("a buffer");
                device
                    .run(&[kernels
                        .gather_rows_f32(gather, &weights, &ids, &mut rows_out)
                        .expect("the gather")])
                    .expect("ran");
                all.push(read_f32s(&rows_out));
                if kernels.i8_serves(format, columns) {
                    let count = (tokens * columns) as usize;
                    let blocks = count / 32;
                    let mut codes = filled(device, &vec![0_u8; count]);
                    let mut scales = filled(device, &vec![0_u8; blocks * 4]);
                    let mut sums = filled(device, &vec![0_u8; blocks * 4]);
                    let mut block = filled(device, &vec![0xee_u8; (tokens * rows) as usize * 4]);
                    device
                        .run(&[kernels
                            .quantize_act_q8_blocks(
                                (tokens, columns),
                                &source,
                                &mut codes,
                                &mut scales,
                                &mut sums,
                            )
                            .expect("the codes")])
                        .expect("ran");
                    device
                        .run(&[kernels
                            .i8_block_gemm(
                                gemv, tokens, &weights, &codes, &scales, &sums, &mut block,
                            )
                            .expect("the block product")])
                        .expect("ran");
                    all.push(read_f32s(&block));
                }
                all
            };
            let want = answers(setting, &wide);
            let got = answers(setting.with_header(header), &narrow);
            for (at, (got, want)) in got.iter().zip(&want).enumerate() {
                let differ = got
                    .iter()
                    .zip(want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    differ, 0,
                    "{rows}x{columns} {bits}-bit group {group} {header:?}: product {at} differs in {differ} words"
                );
            }
        }
    }
}

/// The exact product of one row of affine weights in the resident layout against `input` in `f64`, and the sum of its
/// terms' sizes.
fn affine_exact_row(
    weights: &[u8],
    row: usize,
    columns: usize,
    setting: tenta_execution_artifact::AffineResident,
    input: &[f32],
) -> (f64, f64) {
    let (bits, group) = (setting.bits(), setting.group());
    let steps = columns / 128;
    let header = setting.header_bytes();
    let width = setting.header().width();
    let step_bytes = setting.step_bytes();
    let word = |at: usize| {
        f64::from(crate::test_support::affine_header_value(
            setting,
            &weights[at..at + width],
        ))
    };
    let (mut value, mut magnitude) = (0.0_f64, 0.0_f64);
    for step in 0..steps {
        let at = (((row >> 5) * steps + step) * 32 + (row & 31)) * step_bytes;
        for column in 0..128 {
            let chunk = column / 8;
            let from = at + header + ((chunk % 2) * 8 + chunk / 2) * bits as usize;
            let packed = weights[from..from + bits as usize]
                .iter()
                .rev()
                .fold(0_u64, |total, byte| total << 8 | u64::from(*byte));
            let code = ((packed >> ((column % 8) as u32 * bits)) & ((1 << bits) - 1)) as f64;
            let pair = at + 2 * width * (column / group);
            let x = f64::from(input[step * 128 + column]);
            // the product sums the scaled codes and the biases apart, so each is a term of its own size
            let (scaled, bias) = (word(pair) * code * x, word(pair + width) * x);
            value += scaled + bias;
            magnitude += scaled.abs() + bias.abs();
        }
    }
    (value, magnitude)
}

/// The exact product of `Q4_0` weights in the resident layout against `input` in `f64`, and the sum of its terms' sizes,
/// row by row.
fn q40_exact_rows(
    weights: &[u8],
    rows: usize,
    columns: usize,
    shift: u32,
    input: &[f32],
) -> Vec<(f64, f64)> {
    let steps = columns / 256;
    let per_group = 1_usize << shift;
    (0..rows)
        .map(|row| {
            let (mut value, mut magnitude) = (0.0_f64, 0.0_f64);
            for block in 0..columns / 32 {
                let step = block / 8;
                let at = (((row >> shift) * steps + step) * per_group + (row & (per_group - 1)))
                    * 144
                    + 18 * (block % 8);
                let d = f64::from(fp16_to_f32(u16::from_le_bytes([
                    weights[at],
                    weights[at + 1],
                ])));
                for j in 0..16 {
                    let byte = weights[at + 2 + j];
                    for (element, code) in [(j, byte & 0xF), (16 + j, byte >> 4)] {
                        let term =
                            d * (f64::from(code) - 8.0) * f64::from(input[block * 32 + element]);
                        value += term;
                        magnitude += term.abs();
                    }
                }
            }
            (value, magnitude)
        })
        .collect()
}

/// **Diagnostic: Qwen4-35B-A3B's 8-bit affine products, each order the engine has** (ignored; prints `Q4PRODUCT`): each
/// matrix the Stream program runs per layer (the stream's `[down | inject]` and `up`, the Gated DeltaNet's and the
/// attention's projections, the shared expert's), its pairs in the release's bf16 header, summed in eight K groups and
/// with one accumulator: the prompt product at 2,048 and 512 rows (`f32` road, half operand and `f32` sums written) and
/// the bf16 road's at 2,048 rows, and the decode tile at 2, 4, 8 and 16 rows. Each figure the best of nine runs, the two
/// orders alternated run by run after a warm-up. FLOPs: `2 M N K`.
#[test]
#[ignore = "a timing diagnostic"]
fn diagnostic_qwen4_affine_products() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_4a4b);
    let most = 2_048_u32;
    for (label, rows, columns, group) in [
        ("warm", 8_192_u32, 2_048_u32, 64_usize),
        ("qkv", 8_192, 2_048, 64),
        ("z", 4_096, 2_048, 64),
        ("delta out", 2_048, 4_096, 64),
        ("k", 512, 2_048, 64),
        ("index", 640, 2_048, 64),
        ("alpha", 32, 2_048, 64),
        ("down|inject", 260, 8_192, 64),
        ("up", 8_192, 256, 64),
        ("shared gate", 512, 2_048, 128),
        ("shared down", 2_048, 512, 128),
    ] {
        let header = if group <= 64 {
            tenta_execution_artifact::AffineScaleEncoding::Bf16
        } else {
            tenta_execution_artifact::AffineScaleEncoding::F32
        };
        let setting = tenta_execution_artifact::AffineResident::new(8, group)
            .expect("a setting")
            .with_header(header);
        let format = BlockFormat::Affine(setting);
        let gemv = GemvShape::new(format, rows, columns)
            .and_then(|shape| shape.with_group_shift(5))
            .expect("a shape");
        let mut matrix = vec![0_u8; gemv.weight_bytes()];
        numbers.bytes(&mut matrix);
        let width = header.width();
        for at in (0..matrix.len()).step_by(setting.step_bytes()) {
            for pair in 0..128 / group {
                let (scale, bias) = (numbers.signed_unit() * 0.05, numbers.signed_unit() * 0.5);
                let at = at + 2 * width * pair;
                if width == 2 {
                    matrix[at..at + 2]
                        .copy_from_slice(&((scale.to_bits() >> 16) as u16).to_le_bytes());
                    matrix[at + 2..at + 4]
                        .copy_from_slice(&((bias.to_bits() >> 16) as u16).to_le_bytes());
                } else {
                    matrix[at..at + 4].copy_from_slice(&scale.to_le_bytes());
                    matrix[at + 4..at + 8].copy_from_slice(&bias.to_le_bytes());
                }
            }
        }
        let weights = filled(device, &matrix);
        let input: Vec<f32> = (0..most * columns).map(|_| numbers.signed_unit()).collect();
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; (most * columns) as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(most * columns, &source, &mut half)
                .expect("c")])
            .expect("c");
        let bf16: Vec<u8> = input
            .iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let bf16 = filled(device, &bf16);
        let mut output = filled(device, &f32_bytes(&vec![0.0; (most * rows) as usize]));
        let table = kernels.product_split_of(gemv);
        let mut timed = |what: &str, tokens: u32, run: &dyn Fn(&mut MetalBuffer) -> f64| {
            let mut best = [f64::MAX; 2];
            for _ in 0..9 {
                for (at, split) in [8, 1].into_iter().enumerate() {
                    kernels.force_affine_split(Some(split));
                    best[at] = best[at].min(run(&mut output));
                }
            }
            kernels.force_affine_split(None);
            let flops = 2.0 * f64::from(tokens) * f64::from(rows) * f64::from(columns);
            eprintln!(
                "Q4PRODUCT {label} {what} {tokens}x{rows}x{columns} g{group} (the table's split {table}): split 8 {:.1} us ({:.1} TFLOPS), one {:.1} us ({:.1} TFLOPS)",
                best[0] * 1e6,
                flops / best[0] / 1e12,
                best[1] * 1e6,
                flops / best[1] / 1e12,
            );
        };
        for tokens in [most, 512] {
            let shape = GemmShape::new(format, tokens, rows, columns)
                .and_then(|shape| shape.with_group_shift(5))
                .expect("s");
            timed("prompt", tokens, &|output| {
                device
                    .run(&[kernels
                        .gemm_mpp_f16(shape, &weights, &half, output)
                        .expect("d")])
                    .expect("r")
                    .gpu_seconds
            });
        }
        let shape = GemmShape::new(format, most, rows, columns)
            .and_then(|shape| shape.with_group_shift(5))
            .expect("s");
        timed("bf16", most, &|output| {
            device
                .run(&[kernels
                    .gemm_affine_bf16(shape, &weights, &bf16, output)
                    .expect("d")])
                .expect("r")
                .gpu_seconds
        });
        for tokens in [2_u32, 4, 8, 16] {
            timed("decode", tokens, &|output| {
                device
                    .run(&[kernels
                        .gemv_nax_decode(gemv, tokens, &weights, &half, output)
                        .expect("d")])
                    .expect("r")
                    .gpu_seconds
            });
        }
    }
}

/// The worst and mean |d| against the `f64` sum of the stored weights (`code · scale + bias`, the pairs as their bf16
/// words hold them) and the `f32` activations of [`widening_products_hold_their_accuracy_and_each_rows_bits`]'s matrices
/// over its sampled rows, as the split of eight wrote them before the one accumulator replaced it (measured once,
/// 2026-12-13, M5 Max, each figure rounded up in its last printed digit): `(label, f32 road worst, mean, bf16 road
/// worst, mean)`. The one accumulator measured then: `qkv` 6.306409e-2 and 1.000781e-2, 1.158066 and 1.272938e-1; `z`
/// 7.133516e-2 and 9.997550e-3, 1.206340 and 1.309367e-1.
const WIDENING_SPLIT_EIGHT_ERRORS: [(&str, f64, f64, f64, f64); 2] = [
    ("qkv", 6.307364e-2, 1.000783e-2, 1.158067, 1.272942e-1),
    ("z", 7.135806e-2, 9.997510e-3, 1.206341, 1.309400e-1),
];

/// How far a mean |d| may stand past [`WIDENING_SPLIT_EIGHT_ERRORS`]'s, as a part of it: the summation order's own
/// noise under the operands' rounding (`z`'s `f32` road measured 9.997550e-3 under one accumulator against 9.997509e-3
/// under the split of eight, four parts in a million; every other mean and every worst is the split's or under it).
const WIDENING_MEAN_SLACK: f64 = 1e-5;

/// **Qwen4-35B-A3B's widening 8-bit products, summed with one accumulator, are no less accurate than the split of
/// eight they replace, and each row's bits are its own** (`AFFINE_ONE_ACCUMULATOR`'s `Widening` row: `qkv` and the
/// query 8192 x 2048, `z` 4096 x 2048, their pairs in the release's bf16 header). Over a 2,048-row prompt product on
/// the `f32` road (half operands, `f32` sums written) and on the bf16 road (`nax_affine_gemm_one_bf16_*`):
/// - the worst and the mean |d| against the `f64` sum of the stored weights and the `f32` activations, over every 32nd
///   row, are no larger than [`WIDENING_SPLIT_EIGHT_ERRORS`] (the split of eight's, measured once; a mean within
///   [`WIDENING_MEAN_SLACK`] of it);
/// - every row of the 2,048-row launch has the bits it has in launches of 256 and 512 rows (the first of each, and the
///   last 512 rows on their own), and a row alone (rows 0, 63, 64, 1,000 and 2,047, the prompt product of one row and,
///   on the `f32` road, the decode tile) has its bits in the 2,048-row launch.
#[test]
#[ignore = "opens the Metal device"]
#[allow(clippy::too_many_lines)]
fn widening_products_hold_their_accuracy_and_each_rows_bits() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_9a7e);
    let tokens = 2_048_u32;
    for (label, rows, columns) in [("qkv", 8_192_u32, 2_048_u32), ("z", 4_096, 2_048)] {
        let header = tenta_execution_artifact::AffineScaleEncoding::Bf16;
        let setting = tenta_execution_artifact::AffineResident::new(8, 64)
            .expect("a setting")
            .with_header(header);
        let format = BlockFormat::Affine(setting);
        let gemv = GemvShape::new(format, rows, columns)
            .and_then(|shape| shape.with_group_shift(5))
            .expect("a shape");
        assert_eq!(
            kernels.product_split_of(gemv),
            1,
            "{label}: one accumulator"
        );
        let mut matrix = vec![0_u8; gemv.weight_bytes()];
        numbers.bytes(&mut matrix);
        let step_bytes = setting.step_bytes();
        let header_bytes = setting.header_bytes();
        let bf16 = |value: f32| (value.to_bits() >> 16) as u16;
        for at in (0..matrix.len()).step_by(step_bytes) {
            for pair in 0..2 {
                let scale = bf16(numbers.signed_unit() * 0.02);
                let bias = bf16(numbers.signed_unit() * 0.5);
                matrix[at + 4 * pair..at + 4 * pair + 2].copy_from_slice(&scale.to_le_bytes());
                matrix[at + 4 * pair + 2..at + 4 * pair + 4].copy_from_slice(&bias.to_le_bytes());
            }
        }
        // the stored weights row by row, as `f64` (`code · scale + bias`, the chunks' even-before-odd order undone)
        let steps = columns as usize / 128;
        let widen =
            |word: [u8; 2]| f64::from(f32::from_bits(u32::from(u16::from_le_bytes(word)) << 16));
        let stored: Vec<f64> = (0..rows as usize)
            .flat_map(|row| (0..columns as usize).map(move |column| (row, column)))
            .map(|(row, column)| {
                let at = (((row >> 5) * steps + column / 128) * 32 + (row & 31)) * step_bytes;
                let within = column % 128;
                let pair = at + 4 * (within / 64);
                let chunk = within / 8;
                let code =
                    matrix[at + header_bytes + ((chunk % 2) * 8 + chunk / 2) * 8 + within % 8];
                f64::from(code) * widen([matrix[pair], matrix[pair + 1]])
                    + widen([matrix[pair + 2], matrix[pair + 3]])
            })
            .collect();
        let weights = filled(device, &matrix);
        let input: Vec<f32> = (0..tokens * columns)
            .map(|_| numbers.signed_unit())
            .collect();
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(tokens * columns, &source, &mut half)
                .expect("a conversion")])
            .expect("it runs");
        let half_bytes = half.as_bytes().to_vec();
        let bf16_bytes: Vec<u8> = input.iter().flat_map(|x| bf16(*x).to_le_bytes()).collect();
        let sampled: Vec<usize> = (0..tokens as usize).step_by(32).collect();
        let reference: Vec<f64> = sampled
            .iter()
            .flat_map(|token| {
                let x = &input[token * columns as usize..(token + 1) * columns as usize];
                let stored = &stored;
                (0..rows as usize).map(move |row| {
                    let w = &stored[row * columns as usize..(row + 1) * columns as usize];
                    x.iter().zip(w).map(|(x, w)| f64::from(*x) * w).sum::<f64>()
                })
            })
            .collect();
        for road in ["f32", "bf16"] {
            let operand = if road == "f32" {
                &half_bytes
            } else {
                &bf16_bytes
            };
            // the product of `count` rows from `first` as `f32` words (the bf16 road's widened)
            let run = |first: u32, count: u32| -> Vec<u32> {
                let at = (first * columns) as usize * 2;
                let operand = filled(device, &operand[at..at + (count * columns) as usize * 2]);
                let mut output = filled(device, &vec![0xff_u8; (count * rows) as usize * 4]);
                let shape = GemmShape::new(format, count, rows, columns)
                    .and_then(|shape| shape.with_group_shift(5))
                    .expect("a shape");
                let dispatch = if road == "f32" {
                    kernels.gemm_mpp_f16(shape, &weights, &operand, &mut output)
                } else {
                    kernels.gemm_affine_bf16(shape, &weights, &operand, &mut output)
                };
                device
                    .run(&[dispatch.expect("a dispatch")])
                    .expect("it runs");
                let bytes = output.as_bytes();
                if road == "f32" {
                    bytes[..(count * rows) as usize * 4]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|word| u32::from_le_bytes(*word))
                        .collect()
                } else {
                    bytes[..(count * rows) as usize * 2]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|word| u32::from(u16::from_le_bytes(*word)) << 16)
                        .collect()
                }
            };
            let measure = |whole: &[u32]| -> (f64, f64) {
                let (mut worst, mut total) = (0.0_f64, 0.0_f64);
                for (at, token) in sampled.iter().enumerate() {
                    for row in 0..rows as usize {
                        let got = f64::from(f32::from_bits(whole[token * rows as usize + row]));
                        let d = (got - reference[at * rows as usize + row]).abs();
                        worst = worst.max(d);
                        total += d;
                    }
                }
                (worst, total / (sampled.len() * rows as usize) as f64)
            };
            kernels.force_affine_split(Some(8));
            let (split_worst, split_mean) = measure(&run(0, tokens));
            kernels.force_affine_split(None);
            let whole = run(0, tokens);
            let (worst, mean) = measure(&whole);
            let (_, f32_worst, f32_mean, bf16_worst, bf16_mean) = WIDENING_SPLIT_EIGHT_ERRORS
                .iter()
                .find(|entry| entry.0 == label)
                .copied()
                .expect("a measured entry");
            let (bound_worst, bound_mean) = if road == "f32" {
                (f32_worst, f32_mean)
            } else {
                (bf16_worst, bf16_mean)
            };
            eprintln!(
                "WIDENING {label} {road}: one accumulator worst {worst:.6e} mean {mean:.6e}; split of eight here worst {split_worst:.6e} mean {split_mean:.6e}, kept {bound_worst:.6e} {bound_mean:.6e}"
            );
            assert!(
                worst <= bound_worst && mean <= bound_mean * (1.0 + WIDENING_MEAN_SLACK),
                "{label} {road}: worst {worst:e} mean {mean:e} against the split of eight's {bound_worst:e} {bound_mean:e}"
            );
            let rows_of = |first: usize, count: usize| {
                &whole[first * rows as usize..(first + count) * rows as usize]
            };
            for (first, count) in [(0_u32, 256_u32), (0, 512), (1_536, 512)] {
                assert!(
                    run(first, count) == rows_of(first as usize, count as usize),
                    "{label} {road}: a launch of {count} rows from {first} against the 2,048-row launch"
                );
            }
            for row in [0_u32, 63, 64, 1_000, 2_047] {
                assert!(
                    run(row, 1) == rows_of(row as usize, 1),
                    "{label} {road}: row {row} alone against the 2,048-row launch"
                );
                if road == "f32" {
                    let at = (row * columns) as usize * 2;
                    let operand = filled(device, &half_bytes[at..at + columns as usize * 2]);
                    let mut alone = filled(device, &vec![0xff_u8; rows as usize * 4]);
                    device
                        .run(&[kernels
                            .gemv_nax_decode(gemv, 1, &weights, &operand, &mut alone)
                            .expect("a dispatch")])
                        .expect("it runs");
                    let alone: Vec<u32> = alone
                        .as_bytes()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|word| u32::from_le_bytes(*word))
                        .collect();
                    assert!(
                        alone[..rows as usize] == *rows_of(row as usize, 1),
                        "{label}: row {row}'s decode tile against the 2,048-row launch"
                    );
                }
            }
            eprintln!(
                "WIDENING {label} {road}: every row's bits its own at 1, 256, 512 and 2,048 rows"
            );
        }
    }
}

/// **The fused Gated DeltaNet prework is the convolution and the l2 norms word for word** (`gdn_prework_f32` against
/// `causal_conv_silu_f32` then `l2_norm_f32` over every row's query and key heads, as the Stream program ran them): the
/// outputs and the carried window, bit for bit, at Qwen4-35B-A3B's shape (16 key heads, 32 value heads of 128, a
/// kernel of 4) over a 2,048-token pass, over one token, fewer tokens than the window, a short last block, and over
/// every compiled (taps, columns) pair the switches reach: heads of 32, 64, 96 and 128, kernels of 2 to 8.
///
/// **Mutation.** Sum a token's squares across the SIMD group before its lane's columns (`simd_sum` per column): the
/// norms' bits move and the assertion fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_fused_gdn_prework_is_the_convolution_and_the_norms_bit_for_bit() {
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_0dd1);
    let named = [
        (2048_u32, 16_u32, 32_u32, 128_u32, 4_u32),
        (1, 16, 32, 128, 4),
        (2, 2, 4, 128, 4),
        (9, 2, 4, 128, 4),
        (37, 1, 2, 64, 2),
        (21, 2, 2, 32, 8),
        // three columns a lane (width 96) and the kernels of 3, 5, 6 and 7 over other head counts and short runs
        (19, 2, 3, 96, 3),
        (40, 1, 2, 96, 5),
        (3, 1, 1, 96, 7),
        (11, 2, 2, 64, 6),
        (25, 2, 4, 128, 7),
        (17, 1, 3, 32, 5),
    ];
    // and every compiled (taps, columns) pair the switches reach: heads of 32, 64, 96 and 128 by kernels of 2 to 8
    let every = [32_u32, 64, 96, 128].into_iter().flat_map(|width| {
        (2_u32..=8).map(move |kernel| (11 + 3 * kernel, 2_u32, 3_u32, width, kernel))
    });
    for (tokens, key_heads, value_heads, width, kernel) in named.into_iter().chain(every) {
        let channels = (2 * key_heads + value_heads) * width;
        let conv = ConvShape::new(tokens, channels, kernel).expect("a shape");
        let prework = PreworkShape::new(conv, width, 2 * key_heads, 1e-6).expect("a prework shape");
        let l2 = L2NormShape::new(tokens * 2 * key_heads, width, 1e-6)
            .and_then(|l2| l2.grouped(2 * key_heads, channels))
            .expect("an l2 shape");
        let (rows, taps) = ((tokens * channels) as usize, kernel as usize);
        let input: Vec<f32> = (0..rows).map(|_| numbers.signed_unit() * 3.0).collect();
        let weight: Vec<f32> = (0..channels as usize * taps)
            .map(|_| numbers.signed_unit())
            .collect();
        let history: Vec<f32> = (0..(taps - 1) * channels as usize)
            .map(|_| numbers.signed_unit() * 3.0)
            .collect();
        let input_buffer = filled(device, &f32_bytes(&input));
        let weight_buffer = filled(device, &f32_bytes(&weight));
        let run = |fused: bool| -> (Vec<u32>, Vec<u32>) {
            let mut history_buffer = filled(device, &f32_bytes(&history));
            let mut output = filled(device, &f32_bytes(&vec![sentinel(); rows + TAIL]));
            if fused {
                device
                    .run(&[kernels
                        .gdn_prework_f32(
                            prework,
                            &input_buffer,
                            &weight_buffer,
                            &mut history_buffer,
                            &mut output,
                        )
                        .expect("a dispatch")])
                    .expect("it runs");
            } else {
                device
                    .run(&[kernels
                        .causal_conv_silu_f32(
                            conv,
                            &input_buffer,
                            &weight_buffer,
                            &mut history_buffer,
                            &mut output,
                        )
                        .expect("a dispatch")])
                    .expect("it runs");
                device
                    .run(&[kernels.l2_norm_f32(l2, &mut output).expect("a dispatch")])
                    .expect("it runs");
            }
            let values = read_f32s(&output);
            assert_tail_untouched(&values, rows);
            (
                values[..rows].iter().map(|v| v.to_bits()).collect(),
                read_f32s(&history_buffer)[..(taps - 1) * channels as usize]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect(),
            )
        };
        let (apart, fused) = (run(false), run(true));
        assert!(
            apart.0 == fused.0,
            "{tokens} tokens, {key_heads}/{value_heads} heads of {width}, kernel {kernel}: the outputs"
        );
        assert!(
            apart.1 == fused.1,
            "{tokens} tokens, {key_heads}/{value_heads} heads of {width}, kernel {kernel}: the window"
        );
    }
}

/// **The Q8 step's decode tile at VoxCPM2's shapes and row counts** (a diagnostic, never a gate): the base LM's
/// matrices at one row, the local DiT's and encoder's at the 11 to 32 rows a guided pass of one to sixteen streams
/// gives, over a working set past the system cache (`decode_tile_dram_speed`'s rotation). Median of `PASSES` rotations.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn vox_q8step_tile_scan() {
    const SET_BYTES: usize = 1_200_000_000;
    const PASSES: usize = 5;
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.nax_decode_serves(BlockFormat::Q8Step, 1_024) {
        eprintln!("the matrix-unit kernels did not compile on this device: skipped");
        return;
    }
    let mut numbers = Numbers(0x5eed_7c0c);
    let format = BlockFormat::Q8Step;
    for (rows, columns) in [
        (2_048_u32, 2_048_u32),
        (6_144, 2_048),
        (2_048, 6_144),
        (1_024, 1_024),
        (4_096, 1_024),
        (1_024, 4_096),
    ] {
        let shape = GemvShape::new(format, rows, columns).expect("a shape");
        let mut bytes = vec![0_u8; rows as usize * (columns / 256) as usize * format.block_bytes()];
        numbers.bytes(&mut bytes);
        let copies = (SET_BYTES / bytes.len()).max(4);
        let layers: Vec<_> = (0..copies).map(|_| filled(device, &bytes)).collect();
        let mut line = format!(
            "Q8Step {rows}x{columns} ({:.1} MB):",
            bytes.len() as f64 / 1e6
        );
        for tokens in [1_u32, 2, 8, 11, 16, 17, 22, 32, 44] {
            let input: Vec<f32> = (0..tokens * columns)
                .map(|_| numbers.signed_unit())
                .collect();
            let source = filled(device, &f32_bytes(&input));
            let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
            device
                .run(&[kernels
                    .convert_f16(tokens * columns, &source, &mut half)
                    .expect("a conversion")])
                .expect("it converts");
            let mut output = filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize]));
            let mut times = Vec::new();
            for pass in 0..=PASSES {
                for weights in &layers {
                    let report = device
                        .run(&[kernels
                            .gemv_nax_decode(shape, tokens, weights, &half, &mut output)
                            .expect("a dispatch")])
                        .expect("it runs");
                    if pass > 0 {
                        times.push(report.gpu_seconds);
                    }
                }
            }
            times.sort_by(f64::total_cmp);
            let median = times[times.len() / 2];
            line.push_str(&format!(
                " {tokens}:{:.1}us/{:.0}GB/s",
                median * 1e6,
                bytes.len() as f64 / median / 1e9
            ));
        }
        eprintln!("{line}");
    }
}

/// **The Q8 step's decode tile against its prompt product at VoxCPM2's local shapes** (`DECODE_TILE_VALUES`, a
/// diagnostic): at the rows of two to sixteen guided streams, the tile at the engine's SIMD groups and the prompt
/// product's 64- and 128-token tiles, dispatches one after another in one command buffer, each over its own copy of the
/// weights (800 MB in all, past the system cache), four warm runs and eight timed, the median a dispatch in us.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn vox_q8step_gemm_scan() {
    const SET_BYTES: usize = 800_000_000;
    let Opened {
        device, kernels, ..
    } = &open!();
    let mut numbers = Numbers(0x5eed_7c0d);
    let format = BlockFormat::Q8Step;
    for (rows, columns) in [
        (8_192_u32, 1_024_u32),
        (2_560, 1_024),
        (1_024, 4_096),
        (1_024, 2_048),
        (2_048, 2_048),
        (2_560, 2_048),
        (1_280, 1_024),
    ] {
        let mut bytes = vec![0_u8; rows as usize * (columns / 256) as usize * format.block_bytes()];
        numbers.bytes(&mut bytes);
        let copies = (SET_BYTES / bytes.len()).clamp(4, 256);
        let layers: Vec<_> = (0..copies).map(|_| filled(device, &bytes)).collect();
        for tokens in [44_u32, 64, 88, 132, 176, 264, 352] {
            let input: Vec<f32> = (0..tokens * columns)
                .map(|_| numbers.signed_unit())
                .collect();
            let source = filled(device, &f32_bytes(&input));
            let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
            device
                .run(&[kernels
                    .convert_f16(tokens * columns, &source, &mut half)
                    .expect("a conversion")])
                .expect("it converts");
            let mut outputs: Vec<_> = (0..copies)
                .map(|_| filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize])))
                .collect();
            let gemv = GemvShape::new(format, rows, columns).expect("a shape");
            let shape = GemmShape::new(format, tokens, rows, columns).expect("a shape");
            let mut line = format!(
                "Q8Step {rows}x{columns} at {tokens} rows ({} values): tile, prompt 64, prompt 128:",
                tokens * rows
            );
            for road in 0..3 {
                let mut times = Vec::new();
                for pass in 0..12 {
                    let dispatches: Vec<_> = layers
                        .iter()
                        .zip(outputs.iter_mut())
                        .map(|(weights, output)| {
                            match road {
                                0 => kernels.gemv_nax_decode(gemv, tokens, weights, &half, output),
                                1 => kernels.gemm_mpp_f16_tiled(shape, 64, weights, &half, output),
                                _ => kernels.gemm_mpp_f16_tiled(shape, 128, weights, &half, output),
                            }
                            .expect("a dispatch")
                        })
                        .collect();
                    let report = device.run(&dispatches).expect("it runs");
                    if pass > 3 {
                        times.push(report.gpu_seconds / copies as f64);
                    }
                }
                times.sort_by(f64::total_cmp);
                line.push_str(&format!(" {:.1}", times[times.len() / 2] * 1e6));
            }
            eprintln!("{line}");
        }
    }
}

/// **Prices the Q8 step decode tile's spread** (`Q8_STEP_SPREAD_THREADGROUPS`, `decode_simd_groups`), the source of the
/// bound: each matrix split sixteen ways at the row counts of VoxCPM2's local words (eight streams' eight rows, one and
/// eight streams' guided 22 and 176 rows) and of a small text model's decode, sixteen and eight SIMD groups, a run of
/// dispatches one after another in one command buffer, each over its own copy of the weights (800 MB in all, past the
/// system cache), four warm runs and eight timed, the median a dispatch. A timing, not a check: run alone, with
/// `--nocapture`.
#[test]
#[ignore = "a timing, not a check: run alone, with --nocapture"]
fn q8_step_spread_speed() {
    const SET_BYTES: usize = 800_000_000;
    let Opened {
        device, kernels, ..
    } = &open!();
    if !kernels.nax_decode_serves(BlockFormat::Q8Step, 1_024) {
        eprintln!("the matrix-unit kernels did not compile on this device: SKIPPED");
        return;
    }
    let mut numbers = Numbers(0x5eed_7c0d);
    let format = BlockFormat::Q8Step;
    for (rows, columns, tokens) in [
        (12_288_u32, 2_048_u32, 8_u32),
        (2_048, 6_144, 8),
        (2_560, 2_048, 8),
        (2_048, 2_048, 8),
        (8_192, 1_024, 22),
        (1_024, 4_096, 22),
        (1_024, 2_048, 22),
        (1_024, 4_096, 176),
        (1_024, 2_048, 176),
        (4_096, 4_096, 1),
        (8_192, 2_048, 1),
        (1_536, 4_096, 1),
        (1_024, 4_096, 17),
        (1_024, 4_096, 8),
        (1_024, 3_072, 8),
        (1_024, 1_024, 8),
    ] {
        let bytes_len = rows as usize * (columns / 256) as usize * format.block_bytes();
        let mut bytes = vec![0_u8; bytes_len];
        numbers.bytes(&mut bytes);
        let copies = (SET_BYTES / bytes.len()).clamp(4, 256);
        let layers: Vec<_> = (0..copies).map(|_| filled(device, &bytes)).collect();
        let input: Vec<f32> = (0..tokens * columns)
            .map(|_| numbers.signed_unit())
            .collect();
        let source = filled(device, &f32_bytes(&input));
        let mut half = filled(device, &vec![0_u8; (tokens * columns) as usize * 2]);
        device
            .run(&[kernels
                .convert_f16(tokens * columns, &source, &mut half)
                .expect("a conversion")])
            .expect("it converts");
        let mut outputs: Vec<_> = (0..copies)
            .map(|_| filled(device, &f32_bytes(&vec![0.0; (tokens * rows) as usize])))
            .collect();
        let gemv = GemvShape::new(format, rows, columns).expect("a shape");
        let chosen = kernels.decode_simd_groups(gemv, tokens);
        let mut line = format!("Q8Step {rows}x{columns} at {tokens} rows (chosen {chosen}):");
        for simd_groups in [16_usize, 8] {
            let mut times = Vec::new();
            for pass in 0..12 {
                let dispatches: Vec<_> = layers
                    .iter()
                    .zip(outputs.iter_mut())
                    .map(|(weights, output)| {
                        kernels
                            .gemv_nax_decode_spread(
                                gemv,
                                tokens,
                                simd_groups,
                                weights,
                                &half,
                                output,
                            )
                            .expect("a dispatch")
                    })
                    .collect();
                let report = device.run(&dispatches).expect("it runs");
                if pass > 3 {
                    times.push(report.gpu_seconds / copies as f64);
                }
            }
            times.sort_by(f64::total_cmp);
            let median = times[times.len() / 2];
            line.push_str(&format!(
                " {simd_groups}: {:.1} us ({:.0} GB/s)",
                median * 1e6,
                bytes_len as f64 / median / 1e9
            ));
        }
        eprintln!("{line}");
    }
}

#[test]
#[ignore = "opens the Metal device"]
fn nano_three_corrections_preserve_state_across_chunks() {
    use tenta_reference::nemochonk::delta_step;
    let Opened { device, .. } = &open!();
    let kernels = crate::kernels::NanoDelta::compile(device).unwrap();
    let a = filled(device, &[0; 704 * 4]);
    let b = filled(device, &[0; 16]);
    let mut c = device.allocate(64 * 128 * 4).unwrap();
    let mut d = device.allocate(64 * 4).unwrap();
    let short = filled(device, &[0; 4]);
    let mut small = device.allocate(4).unwrap();
    for (n, h) in [(0, 1), (1, 0), (1, 25), (1048576, 24)] {
        assert!(
            kernels
                .nano_delta_f32(n, h, &a, &b, &mut c, &mut d)
                .is_err()
        );
    }
    assert!(
        kernels
            .nano_delta_f32(1, 1, &short, &b, &mut c, &mut d)
            .is_err()
    );
    assert!(
        kernels
            .nano_delta_f32(1, 1, &a, &short, &mut c, &mut d)
            .is_err()
    );
    assert!(
        kernels
            .nano_delta_f32(1, 1, &a, &b, &mut small, &mut d)
            .is_err()
    );
    assert!(
        kernels
            .nano_delta_f32(1, 1, &a, &b, &mut c, &mut small)
            .is_err()
    );
    for heads in [4usize, 8, 24] {
        let n = 7;
        let sample = |i: usize| ((i * 2797 + 251) % 193) as f32 / 1024. - 0.09375;
        let x = (0..n * heads * 704).map(sample).collect::<Vec<_>>();
        let r = (0..n * heads * 4)
            .map(|i| {
                if i % (4 * heads) < heads {
                    -0.03 + sample(i) * 0.25
                } else {
                    0.5 + sample(i) * 4.
                }
            })
            .collect::<Vec<_>>();
        let start = (0..heads * 64 * 128)
            .map(|i| sample(i + 123))
            .collect::<Vec<_>>();
        let mut state = vec![[[0.; 128]; 64]; heads];
        for (v, &s) in state.iter_mut().flatten().flatten().zip(&start) {
            *v = f64::from(s);
        }
        let mut out = Vec::new();
        for t in 0..n {
            let at = t * heads * 704;
            let rate = t * heads * 4;
            for (h, cell) in state.iter_mut().enumerate() {
                let key = |a: usize| std::array::from_fn(|i| f64::from(x[at + a * 128 + i]));
                let keys = std::array::from_fn(|j| key((j + 1) * heads + h));
                let values = std::array::from_fn(|j| {
                    std::array::from_fn(|i| {
                        f64::from(x[at + heads * 512 + (j * heads + h) * 64 + i])
                    })
                });
                let beta = std::array::from_fn(|j| f64::from(r[rate + (j + 1) * heads + h]));
                out.extend(delta_step(
                    cell,
                    &key(h),
                    &keys,
                    &values,
                    f64::from(r[rate + h]),
                    beta,
                ));
            }
        }
        let mut previous = None;
        for cuts in [&[7usize][..], &[1, 4, 2][..]] {
            let mut s = filled(device, &f32_bytes(&start));
            let mut results = Vec::new();
            let mut first = 0;
            for &count in cuts {
                let end = first + count;
                let mixed = filled(
                    device,
                    &f32_bytes(&x[first * heads * 704..end * heads * 704]),
                );
                let rates = filled(device, &f32_bytes(&r[first * heads * 4..end * heads * 4]));
                let mut y = device.allocate(count * heads * 64 * 4).unwrap();
                assert!(
                    kernels
                        .nano_delta_f32(
                            count as u32 + 1,
                            heads as u32,
                            &mixed,
                            &rates,
                            &mut s,
                            &mut y
                        )
                        .is_err()
                );
                device
                    .run(&[kernels
                        .nano_delta_f32(count as u32, heads as u32, &mixed, &rates, &mut s, &mut y)
                        .unwrap()])
                    .unwrap();
                results.extend(read_f32s(&y));
                first = end;
            }
            results.extend(read_f32s(&s));
            assert_eq!(results.len(), out.len() + start.len());
            let mut peak = 0f64;
            for (got, reference) in results
                .iter()
                .zip(out.iter().chain(state.iter().flatten().flatten()))
            {
                let error = (f64::from(*got) - reference).abs();
                assert!(error < 2e-6, "{error}");
                peak = peak.max(error);
            }
            eprintln!("heads={heads} cuts={cuts:?} max_error={peak}");
            let words = results.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            if let Some(prior) = previous {
                assert_eq!(words, prior);
            }
            previous = Some(words);
        }
    }
}

fn check_nano_up(actual: &[f32], raw: &[f32]) {
    assert_eq!(actual.len(), raw.len());
    for (&value, &x) in actual.iter().zip(raw) {
        let expected = (16.0 * (x.max(0.0) / 16.0).tanh()).powi(2);
        assert!(value.is_finite() && (0.0..=256.0).contains(&value));
        if x <= 0.0 {
            assert_eq!(value.to_bits(), 0);
        } else {
            assert!(
                (value - expected).abs() <= 2e-6 * expected.max(1.0),
                "{value} vs {expected} for {x}"
            );
        }
    }
}

#[test]
#[ignore = "opens the Metal device"]
fn nano_products_read_only_the_requested_matrix() {
    let Opened { device, .. } = &open!();
    let kernel = crate::kernels::NanoProduct::compile(device).unwrap();
    let mut output = device.allocate(8).unwrap();
    for code in [0, 8, 30, 39] {
        let mut bytes = vec![0xff; 4];
        let mut expected = Vec::new();
        for block in 0..4 {
            let scale = if block < 2 { 1.0_f32 } else { 0.25 };
            let digit = |lane: usize| (lane * 3 + lane / 16 + block) & 15;
            match code {
                8 => bytes.extend_from_slice(
                    &(if block < 2 { 0x3c00_u16 } else { 0x3400 }).to_le_bytes(),
                ),
                39 => {
                    bytes.push(if block < 2 { 127 } else { 125 });
                    bytes.extend((0..16).map(|i| (digit(i) | digit(i + 16) << 4) as u8));
                }
                _ => {}
            }
            for i in 0..32 {
                let d = digit(i);
                let q = d as i8 - 8;
                let v = if code == 39 {
                    [0., 0.5, 1., 1.5, 2., 3., 4., 6.][d % 8] * if d < 8 { scale } else { -scale }
                } else {
                    f32::from(q) * scale
                };
                match code {
                    0 => bytes.extend_from_slice(&v.to_le_bytes()),
                    30 => bytes.extend_from_slice(&v.to_le_bytes()[2..]),
                    8 => bytes.push(q as u8),
                    _ => {}
                }
                expected.push(v);
            }
        }
        let weights = filled(device, &bytes);
        for col in 0..=64 {
            let x = (0..64)
                .map(|i| {
                    if col == 64 {
                        (i % 5) as f32 - 2.
                    } else {
                        f32::from(i == col)
                    }
                })
                .collect::<Vec<_>>();
            let input = filled(device, &f32_bytes(&x));
            device
                .run(&[kernel
                    .product(code, [64, 2], 4, &weights, &input, &mut output)
                    .unwrap()])
                .unwrap();
            let wanted = expected
                .as_chunks::<64>()
                .0
                .iter()
                .map(|row| row.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>())
                .collect::<Vec<_>>();
            assert_eq!(read_f32s(&output), wanted, "code={code} col={col}");
            device
                .run(&[kernel
                    .up(code, [64, 2], 4, &weights, &input, &mut output)
                    .unwrap()])
                .unwrap();
            check_nano_up(&read_f32s(&output), &wanted);
        }
        let x = filled(device, &[0; 256]);
        for (c, dims, offset) in [
            (code, [64, 2], 5),
            (code, [0, 1], 4),
            (code, [33, 1], 4),
            (code, [32, 0], 4),
            (42, [32, 1], 4),
            (code | (1 << 31), [64, 2], 4),
            (code, [32, 1], usize::MAX),
            (code, [64, u32::MAX], 4),
        ] {
            assert!(
                kernel
                    .product(c, dims, offset, &weights, &x, &mut output)
                    .is_err()
            );
        }
    }
}

#[test]
#[ignore = "opens the Metal device"]
fn nano_indexed_products_preserve_block_scales_and_literal_books() {
    let Opened { device, .. } = &open!();
    let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
    let formats = [
        (12, 144),
        (13, 176),
        (14, 210),
        (16, 66),
        (17, 74),
        (18, 98),
        (19, 50),
        (21, 110),
        (22, 82),
        (23, 136),
    ];
    let kernel = crate::kernels::NanoProduct::compile_mixed(
        device,
        &registry,
        &formats.map(|(code, _)| code),
    )
    .unwrap();
    let mut output = device.allocate(16).unwrap();
    let mut order_sensitive = false;
    for (code, stride) in formats {
        let mut data = vec![0; stride * 8];
        let mut seed = code;
        for (i, block) in data.chunks_exact_mut(stride).enumerate() {
            for b in &mut *block {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (seed >> 24) as u8;
            }
            let scale = if code == 14 { 208 } else { 0 };
            let d = [
                0x3000u16, 0xb400, 0x3800, 0xbc00, 0x3400, 0xb800, 0x3c00, 0xb000,
            ][i];
            block[scale..scale + 2].copy_from_slice(&d.to_le_bytes());
            if code == 12 || code == 13 {
                block[2..4].copy_from_slice(&(d ^ 0x8400).to_le_bytes());
            }
        }
        let matrix = filled(device, &data);
        let mut decoded = vec![0.; 512 * 4];
        tenta_reference::nemochonk::decode_weight_row(&registry, code, &data, &mut decoded)
            .unwrap();
        for col in (0..512).step_by(13).chain([255, 256, 511, 512, 513]) {
            let x = (0..512)
                .map(|i| {
                    if col == 513 {
                        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                        sign * (((i * 13 + 19) % 97) as f32 / 37.0 + 1.0)
                    } else if col == 512 {
                        (i % 5) as f32 - 2.
                    } else {
                        f32::from(i == col)
                    }
                })
                .collect::<Vec<_>>();
            let input = filled(device, &f32_bytes(&x));
            device
                .run(&[kernel
                    .product(code, [512, 4], 0, &matrix, &input, &mut output)
                    .unwrap()])
                .unwrap();
            let got = read_f32s(&output);
            if col >= 512 {
                device
                    .run(&[kernel
                        .up(code, [512, 4], 0, &matrix, &input, &mut output)
                        .unwrap()])
                    .unwrap();
                check_nano_up(&read_f32s(&output), &got);
            }
            for (row, values) in decoded.as_chunks::<512>().0.iter().enumerate() {
                // Match the wave's FMA chain, then combine the two halves at each XOR distance.
                let mut lanes = [0f32; 32];
                for (i, (&a, &b)) in values.iter().zip(&x).enumerate() {
                    lanes[i % 32] = a.mul_add(b, lanes[i % 32]);
                }
                for distance in [16, 8, 4, 2, 1] {
                    for i in 0..distance {
                        lanes[i] += lanes[i + distance];
                    }
                }
                let expected = lanes[0];
                if col == 513 {
                    let sequential = values.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>();
                    order_sensitive |= sequential != expected;
                }
                assert_eq!(got[row], expected, "type={code} row={row} col={col}");
            }
        }
    }
    assert!(
        order_sensitive,
        "fixture must distinguish the reduction order"
    );
}

#[test]
#[ignore = "opens the Metal device"]
fn nano_index_checks_each_score_and_excludes_the_tail() {
    use tenta_numerics::nvfp4::e4m3_value;
    let Opened { device: card, .. } = &open!();
    let pipe = crate::kernels::NanoIndex::compile(card).unwrap();
    let keys = card.allocate(128).unwrap();
    let queries = card.allocate(2048).unwrap();
    let weights = card.allocate(16).unwrap();
    let short = card.allocate(4).unwrap();
    let mut scores = card.allocate(8).unwrap();
    for count in [0, 2, (1 << 20) + 1] {
        assert!(
            pipe.score(count, &keys, &queries, &weights, &mut scores)
                .is_err()
        );
    }
    for (k, q, w) in [
        (&short, &queries, &weights),
        (&keys, &short, &weights),
        (&keys, &queries, &short),
    ] {
        assert!(pipe.score(1, k, q, w, &mut scores).is_err());
    }
    let mut small = card.allocate(4).unwrap();
    let pair = card.allocate(256).unwrap();
    assert!(
        pipe.score(2, &pair, &queries, &weights, &mut small)
            .is_err()
    );
    let q: [f32; 512] = std::array::from_fn(|i| ((i * 37 % 97) as f32 - 48.) / 47.);
    let weights = [-1.25f32, 0.875, -0.5, 1.];
    let bytes = |x: &[f32]| x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let mut keys = vec![[0u8; 128]; 8193];
    let mut seed = 17u32;
    for key in &mut keys {
        for b in key {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (seed >> 24) as u8;
            if *b & 127 == 127 {
                *b -= 1;
            }
        }
    }
    let mut all = Vec::new();
    for key in &keys {
        let mut sum = 0f32;
        for (h, &w) in weights.iter().enumerate() {
            let mut warp = [0f32; 32];
            for (lane, t) in warp.iter_mut().enumerate() {
                for i in lane * 4..lane * 4 + 4 {
                    let a = q[h * 128 + i];
                    let b = e4m3_value(key[i]);
                    *t = if i % 4 == 0 { a * b } else { a.mul_add(b, *t) };
                }
            }
            for d in [16, 8, 4, 2, 1] {
                let prev = warp;
                for i in 0..32 {
                    warp[i] += prev[i ^ d];
                }
            }
            sum = warp[0].max(0.).mul_add(w * 512f32.sqrt().recip(), sum);
        }
        all.push(sum);
    }
    for visible in [1, 15, 16, 17, 63, 64, 65, 2047, 2048, 2049, 8193] {
        let n = visible;
        let input = keys[..n]
            .iter()
            .chain([&[127; 128]])
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let upload = |data: &[u8]| {
            let mut b = card.allocate(data.len()).unwrap();
            b.write(data).unwrap();
            b
        };
        let b = upload(&input);
        let v = upload(&bytes(&q));
        let w = upload(&bytes(&weights));
        let run = |count: usize| {
            assert!((1..=n + 1).contains(&count));
            assert_eq!(input.len(), (n + 1) * 128);
            let mut y = card.allocate((n + 1) * 4).unwrap();
            y.as_bytes_mut().fill(if count == n { 255 } else { 0 });
            let dispatch = pipe.score(count as u32, &b, &v, &w, &mut y).unwrap();
            card.run(&[dispatch]).unwrap();
            y.as_bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| f32::from_le_bytes(*p))
                .collect::<Vec<_>>()
        };
        let result = run(n);
        assert_eq!(result[n].to_bits(), u32::MAX);
        for (id, value) in result.iter().take(n).enumerate() {
            assert_eq!(value.to_bits(), all[id].to_bits(), "id={id}");
        }
        if visible == 8193 {
            assert!(run(n + 1)[n].is_nan());
        }
    }
}

#[test]
#[ignore = "opens the Metal device"]
fn nano_attention_matches_selected_rows_in_both_formats() {
    use tenta_numerics::nano_cache::{mtp_row, read_mtp, read_target, target_row};
    let Opened { device: d, .. } = &open!();
    let pipe = crate::kernels::NanoIndex::compile(d).unwrap();
    let upload = |data: &[u8]| {
        let mut b = d.allocate(data.len()).unwrap();
        b.write(data).unwrap();
        b
    };
    let bytes = |xs: &[u32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let mut seed = 99u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 8) as f32 / 8388608.0 - 1.) * 2.
    };
    let q: Vec<_> = (0..4096).map(|_| next()).collect();
    let query = upload(&q.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    for half in [false, true] {
        let mut keys = vec![];
        let mut values = vec![];
        let mut wide = vec![];
        let cap = 4111u32;
        for _ in 0..cap {
            let row = std::array::from_fn(|_| next());
            if half {
                let stored = mtp_row(&row).unwrap();
                wide.push(read_mtp(&stored).unwrap());
                keys.extend_from_slice(&stored[..512]);
                values.extend_from_slice(&stored[512..1024]);
            } else {
                let stored = target_row(&row).unwrap();
                wide.push(read_target(&stored).unwrap());
                keys.extend_from_slice(&stored[..256]);
                values.extend_from_slice(&stored[256..512]);
            }
        }
        let k = upload(&keys);
        let v = upload(&values);
        for n in [1, 15, 16, 17, 31, 32, 33, 255, 256, 257, 2047, 2048] {
            let mut selected = (0..n).map(|i| i * 2 + i % 2).collect::<Vec<u32>>();
            *selected.last_mut().unwrap() = cap - 1;
            let ids = upload(&bytes(&selected));
            let mut logits = d.allocate(16 * n as usize * 4).unwrap();
            let mut output = d.allocate(16 * 258 * 4).unwrap();
            output.as_bytes_mut().fill(255);
            if n == 1 {
                for outside in [cap, u32::MAX] {
                    let bad = upload(&bytes(&[outside]));
                    logits.as_bytes_mut().fill(0);
                    output.as_bytes_mut().fill(0);
                    d.run(&[pipe
                        .logits([1, cap], half, &k, &query, &bad, &mut logits)
                        .unwrap()])
                        .unwrap();
                    assert!(read_f32s(&logits).iter().all(|v| !v.is_finite()));
                    // Valid scores isolate the value pass's own row check.
                    logits.as_bytes_mut().fill(0);
                    d.run(&[pipe
                        .partial([1, cap], half, &v, &logits, &bad, &mut output)
                        .unwrap()])
                        .unwrap();
                    assert!(
                        read_f32s(&output)
                            .as_chunks::<258>()
                            .0
                            .iter()
                            .all(|row| row[257].is_nan())
                    );
                }
                for invalid in [
                    [0, cap],
                    [1, 0],
                    [1, cap + 1],
                    [2049, cap],
                    [2, 1],
                    [1, (1 << 20) + 1],
                ] {
                    assert!(
                        pipe.logits(invalid, half, &k, &query, &ids, &mut logits)
                            .is_err()
                    );
                    assert!(
                        pipe.partial(invalid, half, &v, &logits, &ids, &mut output)
                            .is_err()
                    );
                }
            }
            d.run(&[pipe
                .logits([n, cap], half, &k, &query, &ids, &mut logits)
                .unwrap()])
                .unwrap();
            d.run(&[pipe
                .partial([n, cap], half, &v, &logits, &ids, &mut output)
                .unwrap()])
                .unwrap();
            let mut max_error = 0f64;
            for (head, raw) in q
                .as_chunks::<256>()
                .0
                .iter()
                .zip(output.as_bytes().as_chunks::<{ 258 * 4 }>().0.iter())
            {
                let ys = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b) as f64)
                    .collect::<Vec<_>>();
                assert!(ys.iter().all(|v| v.is_finite()) && ys[257] >= 1.);
                let scores = selected
                    .iter()
                    .map(|&i| {
                        head.iter()
                            .zip(&wide[i as usize])
                            .map(|(&x, &y)| x as f64 * y as f64)
                            .sum::<f64>()
                            / 16.
                    })
                    .collect::<Vec<_>>();
                let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut sums = [0f64; 256];
                let mut total = 0.;
                for (&i, z) in selected.iter().zip(scores) {
                    let p = (z - peak).exp();
                    total += p;
                    for (dst, &x) in sums.iter_mut().zip(&wide[i as usize][256..512]) {
                        *dst += p * x as f64;
                    }
                }
                assert!((ys[256] - peak).abs() < 1e-5 && (ys[257] / total - 1.).abs() < 1e-5);
                for (j, &x) in sums.iter().enumerate() {
                    max_error = max_error.max((x / total - ys[j] / ys[257]).abs());
                }
            }
            eprintln!("half={half} selected={n} max_error={max_error}");
            assert!(max_error < 1e-5);
        }
    }
}
