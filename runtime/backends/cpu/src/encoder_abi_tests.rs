// =============================================================================
// File: encoder_abi_tests.rs
// Description: Raw native CPU encoder admission controls preserve caller canaries and resident seat ownership across malformed batches, aliases, held seats and lifecycle refusal.
// Example: cargo test -p tenta-backend-cpu plugin::encoder_abi_tests
// =============================================================================

use super::*;
use crate::encoder_load::tests::{CpuResidentFixture, admitted, fixture, free, sealed};
use crate::host;
use std::sync::Arc;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::error::ActiveResource;
use tenta_device::plugin::repr::{
    ENCODE_OUTPUT_FIRST_HIDDEN, ENCODE_OUTPUT_HIDDEN, ENCODE_OUTPUT_MEAN_HIDDEN,
    ENCODE_OUTPUT_SELECTED_LOGITS, ExecutionBufferRepr, OperationAttemptKeyRepr,
};
use tenta_execution_artifact::{COMPONENT_CONSTANTS, chunk_hash};

struct NativeBinding {
    fixture: CpuResidentFixture,
    load: ModelLoadHandle,
    executable: ExecutableHandle,
    seat: SeatContextRepr,
    output_allocation: u64,
}

fn bound() -> NativeBinding {
    let fixture = fixture(&mut executor::backend());
    bound_fixture(fixture)
}

fn bound_fixture(fixture: CpuResidentFixture) -> NativeBinding {
    let mut backend = executor::backend();
    let (pair, model) = sealed(&mut backend, &fixture);
    let executable =
        encoder_runtime::compile(&mut backend, fixture.device).expect("native compile");
    let input = backend.alloc(fixture.device, 16).expect("bound input");
    let output = backend.alloc(fixture.device, 1024).expect("bound output");
    backend
        .copy_from_host(fixture.device, output, 0, &[0xa5; 1024])
        .expect("allocation canary");
    let rows = [
        ExecutionBufferRepr {
            allocation: input,
            offset: 0,
            length: 16,
            slot: 0,
            access: ExecutionBufferRepr::ACCESS_READ,
        },
        ExecutionBufferRepr {
            allocation: output,
            offset: 0,
            length: 1024,
            slot: 1,
            access: ExecutionBufferRepr::ACCESS_WRITE,
        },
    ];
    let info = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: ProfileRefRepr::new(
            "decoder",
            1,
            ContentHashRepr::ZERO,
            ContentHashRepr::ZERO,
        )
        .expect("binding profile"),
        carries_exact_requirement: 0,
        security: fixture.context.security,
        allocations: SliceRepr::empty(),
    };
    encoder_runtime::bind(&mut backend, executable, &info, &rows).expect("stable bind");
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: fixture.context.security,
        device_incarnation: fixture.context.device_incarnation,
        model,
        workspace: pair.workspace,
        slot: 0,
        reserved: 0,
    };
    encoder_runtime::bind_model(&mut backend, executable, &seat).expect("original model pair");
    NativeBinding {
        fixture,
        load: pair.load,
        executable,
        seat,
        output_allocation: output,
    }
}

#[derive(Debug, PartialEq, Eq)]
struct NativeCanary {
    held: Vec<usize>,
    promises: Vec<usize>,
    occupancy: Vec<u64>,
    claimed: Vec<bool>,
    scratch_present: Vec<bool>,
    free: Option<u64>,
    model_reserved: u64,
    workspace_reserved: u64,
    model_backed: u64,
    workspace_backed: u64,
    requests: usize,
    allocation: Vec<u8>,
}

fn canary(binding: &NativeBinding) -> NativeCanary {
    let mut backend = executor::backend();
    let available = if backend.phase() == LifecyclePhase::Active {
        Some(free(&mut backend, binding.fixture.device))
    } else {
        None
    };
    let row = &backend.residents().loads[&binding.load.0.raw];
    NativeCanary {
        held: row.held.clone(),
        promises: row.promises.clone(),
        occupancy: row.occupancy.clone(),
        claimed: row.claimed.clone(),
        scratch_present: vec![true; row.scratches.len()],
        free: available,
        model_reserved: row.model_reserved,
        workspace_reserved: row.workspace_reserved,
        model_backed: row.model_backed,
        workspace_backed: row.workspace_backed,
        requests: backend.held(ActiveResource::Request),
        allocation: backend
            .allocation_bytes(binding.output_allocation)
            .expect("bound allocation remains live"),
    }
}

fn row(tokens: &[u32], output: u32, selected: &[u32]) -> EncodeInputRepr {
    EncodeInputRepr {
        struct_size: std::mem::size_of::<EncodeInputRepr>(),
        tokens: SliceRepr::of(tokens),
        output,
        reserved: 0,
        select: SliceRepr::of(selected),
    }
}

fn successful_mean(binding: &NativeBinding) {
    let tokens = [0, 1];
    let inputs = [row(&tokens, ENCODE_OUTPUT_MEAN_HIDDEN, &[])];
    let mut result = [f32::from_bits(0x7fc12345); 256];
    let outputs = [MutSliceRepr::of(&mut result)];
    let before = canary(binding);
    let mut written = u64::MAX;
    assert_eq!(
        encode(
            binding.executable,
            &binding.seat,
            SliceRepr::of(&inputs),
            SliceRepr::of(&outputs),
            &mut written,
        ),
        Status::OK
    );
    assert_eq!(written, 1);
    let expected = 1.0_f32 / (1.0_f32 + 1e-5).sqrt();
    assert!(
        result.iter().all(|x| (*x - expected).abs() < 2e-6),
        "expected {expected}, actual first row values {:?}",
        &result[..8]
    );
    let after = canary(binding);
    assert_eq!(after.held, [0]);
    assert_eq!(after.promises, [0]);
    assert_eq!(after.occupancy, [u64::MAX]);
    assert_eq!(after.claimed, [false]);
    assert_eq!(after.scratch_present, [true]);
    assert_eq!(after.free, before.free);
    assert_eq!(after.requests, 0);
    assert_eq!(after.allocation, before.allocation);
}

#[test]
fn a_reservation_shortfall_reports_requested_blocks_and_preserves_the_previous_promise() {
    let _lock = host::plugin_lock();
    host::reset();
    let binding = bound();
    let mut answer = SeatReservationRepr {
        struct_size: std::mem::size_of::<SeatReservationRepr>(),
        granted: u32::MAX,
        prompt_word: u32::MAX,
        blocks_wanted: u64::MAX,
        blocks_available: u64::MAX,
    };
    assert_eq!(reserve_seat(&binding.seat, 16, &mut answer), Status::OK);
    assert_eq!(
        (
            answer.granted,
            answer.blocks_wanted,
            answer.blocks_available
        ),
        (1, 1, 1)
    );
    let before = canary(&binding);
    assert_eq!(before.promises, [1]);
    assert_eq!(reserve_seat(&binding.seat, 17, &mut answer), Status::OK);
    assert_eq!(
        (
            answer.granted,
            answer.blocks_wanted,
            answer.blocks_available
        ),
        (0, 2, 1)
    );
    assert_eq!(canary(&binding), before);
    successful_mean(&binding);
    host::reset();
}

#[test]
fn late_malformed_batch_rows_leave_every_answer_and_resident_promise_untouched() {
    let _lock = host::plugin_lock();
    host::reset();
    let binding = bound();
    {
        let mut backend = executor::backend();
        let load = backend
            .residents_mut()
            .loads
            .get_mut(&binding.load.0.raw)
            .expect("load");
        load.promises[0] = 1;
        load.occupancy[0] = 17;
    }
    let before = canary(&binding);
    let tokens = [0, 1];
    let invalid_id = [128];
    let too_long = [0, 1, 2];
    let valid = row(&tokens, ENCODE_OUTPUT_HIDDEN, &[]);
    let mut reserved = valid;
    reserved.reserved = 1;
    let mut short = valid;
    short.struct_size -= 1;
    let malformed = [
        row(&invalid_id, ENCODE_OUTPUT_HIDDEN, &[]),
        row(&too_long, ENCODE_OUTPUT_HIDDEN, &[]),
        row(&tokens, ENCODE_OUTPUT_SELECTED_LOGITS, &invalid_id),
        row(&[], ENCODE_OUTPUT_HIDDEN, &[]),
        row(&tokens, 5, &[]),
        reserved,
        short,
    ];
    for input in malformed {
        let inputs = [valid, input];
        let mut first = [f32::from_bits(0x7fa54321); 256];
        let mut last = [f32::from_bits(0xffc54321); 256];
        let last_width = if input.output == ENCODE_OUTPUT_SELECTED_LOGITS {
            1
        } else {
            256
        };
        let outputs = [
            MutSliceRepr::of(&mut first),
            MutSliceRepr::of(&mut last[..last_width]),
        ];
        let mut written = 91;
        assert_eq!(
            encode(
                binding.executable,
                &binding.seat,
                SliceRepr::of(&inputs),
                SliceRepr::of(&outputs),
                &mut written
            ),
            Status::INVALID
        );
        assert_eq!(written, 91);
        assert!(first.iter().all(|x| x.to_bits() == 0x7fa54321));
        assert!(last.iter().all(|x| x.to_bits() == 0xffc54321));
        assert_eq!(canary(&binding), before);
    }
    let inputs = [valid, valid];
    let mut first = [f32::from_bits(0x7fa54321); 256];
    let mut last = [f32::from_bits(0xffc54321); 255];
    let outputs = [MutSliceRepr::of(&mut first), MutSliceRepr::of(&mut last)];
    let mut written = 91;
    assert_eq!(
        encode(
            binding.executable,
            &binding.seat,
            SliceRepr::of(&inputs),
            SliceRepr::of(&outputs),
            &mut written
        ),
        Status::INVALID
    );
    assert_eq!(written, 91);
    assert!(first.iter().all(|x| x.to_bits() == 0x7fa54321));
    assert!(last.iter().all(|x| x.to_bits() == 0xffc54321));
    assert_eq!(canary(&binding), before);
    successful_mean(&binding);
    host::reset();
}

#[test]
fn outputs_cannot_alias_each_other_tokens_ids_descriptors_or_the_count() {
    let _lock = host::plugin_lock();
    host::reset();
    let binding = bound();
    let before = canary(&binding);
    let mut tokens = [0_u32; 256];
    tokens[1] = 1;
    let inputs = [row(&tokens[..2], ENCODE_OUTPUT_HIDDEN, &[]); 32];
    let mut words = [0x7fc123457fc12345_u64; 256];
    let output = MutSliceRepr {
        ptr: words.as_mut_ptr().cast::<f32>(),
        len: 256,
    };
    let mut written = 91;
    let outputs = [output, output];
    assert_eq!(
        encode(
            binding.executable,
            &binding.seat,
            SliceRepr::of(&inputs[..2]),
            SliceRepr::of(&outputs),
            &mut written
        ),
        Status::INVALID
    );
    assert_eq!(written, 91);
    assert_eq!(words, [0x7fc123457fc12345; 256]);
    assert_eq!(canary(&binding), before);

    let outputs = [MutSliceRepr {
        ptr: tokens.as_mut_ptr().cast::<f32>(),
        len: 256,
    }];
    assert_eq!(
        encode(
            binding.executable,
            &binding.seat,
            SliceRepr::of(&inputs[..1]),
            SliceRepr::of(&outputs),
            &mut written
        ),
        Status::INVALID
    );
    assert_eq!(tokens[0..2], [0, 1]);
    assert!(tokens[2..].iter().all(|x| *x == 0));
    assert_eq!(written, 91);
    assert_eq!(canary(&binding), before);

    let mut selected = [0_u32; 256];
    let selected_inputs = [
        inputs[0],
        row(&tokens[..2], ENCODE_OUTPUT_SELECTED_LOGITS, &selected[..1]),
    ];
    let outputs = [
        MutSliceRepr {
            ptr: selected.as_mut_ptr().cast::<f32>(),
            len: 256,
        },
        MutSliceRepr {
            ptr: words.as_mut_ptr().cast::<f32>(),
            len: 1,
        },
    ];
    assert_eq!(
        encode(
            binding.executable,
            &binding.seat,
            SliceRepr::of(&selected_inputs),
            SliceRepr::of(&outputs),
            &mut written
        ),
        Status::INVALID
    );
    assert_eq!(selected, [0; 256]);
    assert_eq!(words, [0x7fc123457fc12345; 256]);
    assert_eq!(canary(&binding), before);

    let mut descriptors = inputs;
    let outputs = [MutSliceRepr {
        ptr: descriptors.as_mut_ptr().cast::<f32>(),
        len: 256,
    }];
    assert_eq!(
        encode(
            binding.executable,
            &binding.seat,
            SliceRepr::of(&descriptors[..1]),
            SliceRepr::of(&outputs),
            &mut written
        ),
        Status::INVALID
    );
    assert!(
        descriptors
            .iter()
            .all(|x| x.struct_size == std::mem::size_of::<EncodeInputRepr>()
                && x.output == ENCODE_OUTPUT_HIDDEN
                && x.reserved == 0)
    );
    assert_eq!(written, 91);
    assert_eq!(canary(&binding), before);

    let mut outputs = [output; 64];
    outputs[0].ptr = outputs.as_mut_ptr().cast::<f32>();
    assert_eq!(
        encode(
            binding.executable,
            &binding.seat,
            SliceRepr::of(&inputs[..1]),
            SliceRepr::of(&outputs[..1]),
            &mut written
        ),
        Status::INVALID
    );
    assert_eq!(outputs[0].len, 256);
    assert_eq!(words, [0x7fc123457fc12345; 256]);
    assert_eq!(canary(&binding), before);

    let outputs = [output];
    assert_eq!(
        encode(
            binding.executable,
            &binding.seat,
            SliceRepr::of(&inputs[..1]),
            SliceRepr::of(&outputs),
            words.as_mut_ptr()
        ),
        Status::INVALID
    );
    assert_eq!(words, [0x7fc123457fc12345; 256]);
    assert_eq!(canary(&binding), before);
    successful_mean(&binding);
    host::reset();
}

#[test]
fn a_held_or_foreign_seat_is_refused_without_claiming_scratch_and_remains_usable() {
    let _lock = host::plugin_lock();
    host::reset();
    let binding = bound();
    let tokens = [0, 1];
    let inputs = [row(&tokens, ENCODE_OUTPUT_MEAN_HIDDEN, &[])];
    let mut result = [f32::from_bits(0x7fc12345); 256];
    let outputs = [MutSliceRepr::of(&mut result)];
    let mut written = 91;
    {
        let mut backend = executor::backend();
        let row = backend
            .residents_mut()
            .loads
            .get_mut(&binding.load.0.raw)
            .expect("load");
        row.held[0] = 1;
        row.promises[0] = 1;
        row.occupancy[0] = 19;
    }
    let held = canary(&binding);
    // a stale memory record of an earlier word never stands for the held seat's `BUSY`: the host reads a memory record as
    // the device's room (429 and room asked of the other models) and anything else as a held seat (the next seat tried)
    note_refusal(&"an earlier word's memory shortfall");
    assert_eq!(
        encode(
            binding.executable,
            &binding.seat,
            SliceRepr::of(&inputs),
            SliceRepr::of(&outputs),
            &mut written
        ),
        Status::BUSY
    );
    let last = read_record();
    assert_eq!(
        last.code,
        RefusalReasonRepr::OTHER,
        "the held seat's own record: {:?}",
        last.text()
    );
    assert_eq!(written, 91);
    assert!(result.iter().all(|x| x.to_bits() == 0x7fc12345));
    assert_eq!(canary(&binding), held);
    assert_eq!(
        encoder_runtime::clear(
            &mut executor::backend(),
            &binding.seat,
            GroupFunction::ReleaseSeat,
            0
        )
        .expect("held positions released"),
        0
    );
    let before = canary(&binding);
    let mut foreign = binding.seat;
    foreign.security.tenant += 1;
    assert_eq!(
        encode(
            binding.executable,
            &foreign,
            SliceRepr::of(&inputs),
            SliceRepr::of(&outputs),
            &mut written
        ),
        Status::INVALID
    );
    assert_eq!(written, 91);
    assert!(result.iter().all(|x| x.to_bits() == 0x7fc12345));
    assert_eq!(canary(&binding), before);
    successful_mean(&binding);
    host::reset();
}

#[test]
fn no_vocabulary_head_refuses_selected_and_generation_before_effects_then_encodes_mean() {
    let _lock = host::plugin_lock();
    host::reset();
    let binding = bound();
    {
        let mut backend = executor::backend();
        let program = backend
            .residents_mut()
            .loads
            .get_mut(&binding.load.0.raw)
            .expect("load")
            .program
            .as_mut()
            .expect("program");
        Arc::get_mut(program)
            .expect("unclaimed single program")
            .has_vocabulary_head = false;
        assert_eq!(
            encoder_runtime::reserve(&mut backend, &binding.seat, 2)
                .expect("legal scratch promise before selected refusal")
                .blocks_wanted,
            1
        );
    }
    let tokens = [0, 1];
    let selected = [0];
    let inputs = [row(&tokens, ENCODE_OUTPUT_SELECTED_LOGITS, &selected)];
    let mut result = [f32::from_bits(0x7fc12345)];
    let outputs = [MutSliceRepr::of(&mut result)];
    let before = canary(&binding);
    let mut written = 91;
    assert_eq!(
        encode(
            binding.executable,
            &binding.seat,
            SliceRepr::of(&inputs),
            SliceRepr::of(&outputs),
            &mut written
        ),
        Status::INVALID
    );
    assert_eq!(written, 91);
    assert_eq!(result[0].to_bits(), 0x7fc12345);
    assert_eq!(canary(&binding), before);
    let error = encoder_runtime::generation_refusal(&executor::backend(), binding.executable);
    assert_eq!(error.status(), Status::INVALID);
    assert_eq!(
        error.reason,
        "this embedding schedule has no vocabulary head"
    );
    let info = execute_info(binding.seat.security);
    let mut answer = ExecuteResultRepr::unwritten();
    let original_answer = answer;
    assert_eq!(
        execute(binding.executable, &info, &mut answer),
        Status::INVALID
    );
    assert_eq!(answer, original_answer);
    let rows = [BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot: 0,
        token: 1,
        position: 0,
    }];
    let mut bytes = [0xa5; 16];
    assert_eq!(
        decode_batched(
            binding.executable,
            &binding.seat,
            SliceRepr::of(&rows),
            MutSliceRepr::of(&mut bytes),
            &mut written
        ),
        Status::INVALID
    );
    assert_eq!(bytes, [0xa5; 16]);
    assert_eq!(written, 91);
    assert_eq!(canary(&binding), before);
    successful_mean(&binding);
    host::reset();
}

/// **A text encoder lays out no first position** (ABI 68): the device declares `model-encode-first` for its post-norm
/// encoder, and a text encoder's seat answers the code `UNSUPPORTED` with nothing written, claimed or charged, alone or
/// beside an input it could answer; the seat then encodes as before.
///
/// **Mutation caught.** Letting the code fall through to the text encoder's last-position answer turns the refusal
/// into `OK`.
#[test]
fn a_text_encoder_refuses_the_first_position_unsupported_before_any_work() {
    let _lock = host::plugin_lock();
    host::reset();
    let binding = bound();
    let tokens = [0, 1];
    for inputs in [
        vec![row(&tokens, ENCODE_OUTPUT_FIRST_HIDDEN, &[])],
        vec![
            row(&tokens, ENCODE_OUTPUT_HIDDEN, &[]),
            row(&tokens, ENCODE_OUTPUT_FIRST_HIDDEN, &[]),
        ],
    ] {
        let mut results = vec![[f32::from_bits(0x7fc12345); 256]; inputs.len()];
        let outputs: Vec<MutSliceRepr<f32>> =
            results.iter_mut().map(|r| MutSliceRepr::of(r)).collect();
        let before = canary(&binding);
        let mut written = 91;
        assert_eq!(
            encode(
                binding.executable,
                &binding.seat,
                SliceRepr::of(&inputs),
                SliceRepr::of(&outputs),
                &mut written
            ),
            Status::UNSUPPORTED
        );
        assert_eq!(written, 91);
        assert!(
            results
                .iter()
                .flatten()
                .all(|value| value.to_bits() == 0x7fc12345)
        );
        assert_eq!(canary(&binding), before);
    }
    successful_mean(&binding);
    host::reset();
}

fn execute_info(security: SecurityEnvelope) -> ExecuteInfoRepr {
    ExecuteInfoRepr {
        struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
        identity: BackendSubmitIdentity {
            struct_size: std::mem::size_of::<BackendSubmitIdentity>(),
            submission_intent: 7,
            snapshot_hash: ContentHashRepr::ZERO,
            attempt: OperationAttemptKeyRepr {
                operation_kind: 1,
                sequence: 1,
                incarnation: 1,
                recovery_domain: 1,
                portable_identity: ContentHashRepr::ZERO,
            },
            state_read_lease_ids: SliceRepr::empty(),
            security,
        },
        exact_preconditions: SliceRepr::empty(),
        publication_contracts: SliceRepr::empty(),
        inputs: SliceRepr::empty(),
        outputs: SliceRepr::empty(),
    }
}

#[test]
fn native_generation_and_draining_refusals_leave_events_answers_and_seats_unchanged() {
    let _lock = host::plugin_lock();
    host::reset();
    let binding = bound();
    let error = encoder_runtime::generation_refusal(&executor::backend(), binding.executable);
    assert_eq!(error.status(), Status::INVALID);
    assert_eq!(
        error.reason,
        "CPU resident encoder computes embeddings and selected head rows, not generation"
    );
    let before = canary(&binding);
    let info = execute_info(binding.seat.security);
    let mut answer = ExecuteResultRepr::unwritten();
    let original_answer = answer;
    assert_eq!(
        execute(binding.executable, &info, &mut answer),
        Status::INVALID
    );
    assert_eq!(answer, original_answer);
    assert_eq!(canary(&binding), before);
    successful_mean(&binding);
    executor::backend().begin_draining().expect("draining");
    let before = canary(&binding);
    assert_eq!(
        compile_region(
            binding.fixture.device,
            std::ptr::null(),
            std::ptr::null_mut()
        ),
        Status::DRAINING
    );
    assert_eq!(bind(binding.executable, std::ptr::null()), Status::DRAINING);
    assert_eq!(
        execute(binding.executable, std::ptr::null(), std::ptr::null_mut()),
        Status::DRAINING
    );
    assert_eq!(
        execute(binding.executable, &info, &mut answer),
        Status::DRAINING
    );
    assert_eq!(answer, original_answer);
    assert_eq!(
        encode(
            binding.executable,
            std::ptr::null(),
            SliceRepr::empty(),
            SliceRepr::empty(),
            std::ptr::null_mut()
        ),
        Status::DRAINING
    );
    assert_eq!(
        decode_batched(
            binding.executable,
            std::ptr::null(),
            SliceRepr::empty(),
            MutSliceRepr::empty(),
            std::ptr::null_mut()
        ),
        Status::DRAINING
    );
    assert_eq!(
        begin_model_load(
            binding.fixture.device,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut()
        ),
        Status::DRAINING
    );
    assert_eq!(canary(&binding), before);
    assert_eq!(host::phase(), LifecyclePhase::Draining);
    host::reset();
}

/// **The scratch is charged for the requests that run at once, not for the seats** (ADR-0016 amendment of 2026-11-05, permanent): a load of three seats holds two request
/// scratches; two seats encode at once from the same pool, a third seat's request finds none and is refused `BUSY` with nothing taken, and once one is given back the third proceeds.
/// The ledger and the reservation are the two scratches', whatever the seat count.
///
/// **Mutation caught:** a scratch per seat (a third claim succeeding), a claim that leaves a request admitted when it is refused, a restore that does not return the scratch.
#[test]
fn two_requests_run_at_once_and_a_third_waits_for_a_request_scratch() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut fixture = fixture(&mut executor::backend());
    fixture.policy.seats = 3;
    let binding = bound_fixture(fixture);
    let seat = |slot: u32| SeatContextRepr {
        slot,
        ..binding.seat
    };
    let (backed, reserved) = {
        let backend = executor::backend();
        let load = backend.residents().models[&binding.seat.model.0.raw];
        let row = &backend.residents().loads[&load];
        assert_eq!(
            row.scratches.len(),
            2,
            "two request scratches for three seats"
        );
        (row.workspace_backed, row.workspace_reserved)
    };
    let first = encoder_runtime::claim(&mut executor::backend(), binding.executable, &seat(0))
        .expect("the first request");
    let second = encoder_runtime::claim(&mut executor::backend(), binding.executable, &seat(1))
        .expect("the second request");
    let requests_before = canary(&binding).requests;
    let refusal =
        match encoder_runtime::claim(&mut executor::backend(), binding.executable, &seat(2)) {
            Err(refusal) => refusal,
            Ok(_) => panic!("a third request found a scratch"),
        };
    assert_eq!(refusal.status(), Status::BUSY);
    assert_eq!(
        canary(&binding).requests,
        requests_before,
        "a refused claim leaves no request admitted"
    );
    encoder_runtime::restore(&mut executor::backend(), first).expect("the first returned");
    let third = encoder_runtime::claim(&mut executor::backend(), binding.executable, &seat(2))
        .expect("the third takes the returned scratch");
    encoder_runtime::restore(&mut executor::backend(), second).expect("the second returned");
    encoder_runtime::restore(&mut executor::backend(), third).expect("the third returned");
    let backend = executor::backend();
    let load = backend.residents().models[&binding.seat.model.0.raw];
    let row = &backend.residents().loads[&load];
    assert_eq!(row.scratches.len(), 2);
    assert_eq!(
        (row.workspace_backed, row.workspace_reserved),
        (backed, reserved)
    );
    drop(backend);
    assert_eq!(
        release_workspace(binding.seat.workspace, &binding.fixture.context),
        Status::OK
    );
    assert_eq!(
        release_model(binding.seat.model, &binding.fixture.context),
        Status::OK
    );
}

#[test]
fn a_claimed_forward_pins_both_owners_through_drain_until_scratch_is_restored() {
    let _lock = host::plugin_lock();
    host::reset();
    let binding = bound();
    let before = canary(&binding);
    let claim = encoder_runtime::claim(&mut executor::backend(), binding.executable, &binding.seat)
        .expect("vacant scratch claimed");
    let claimed = canary(&binding);
    // the one request scratch of a one-seat load is out with the claim
    assert!(claimed.scratch_present.is_empty());
    assert_eq!(claimed.claimed, [true]);
    assert_eq!(claimed.requests, 1);
    assert_eq!(claimed.free, before.free);
    assert_eq!(unload_region(binding.executable), Status::BUSY);
    assert_eq!(canary(&binding), claimed);
    assert_eq!(
        release_model(binding.seat.model, &binding.fixture.context),
        Status::BUSY
    );
    assert_eq!(
        release_workspace(binding.seat.workspace, &binding.fixture.context),
        Status::BUSY
    );
    assert_eq!(canary(&binding), claimed);
    executor::backend().begin_draining().expect("draining");
    let mut claimed = claimed;
    claimed.free = None;
    assert!(
        executor::backend().quiesce().is_err(),
        "the actual request still holds the backend"
    );
    assert_eq!(
        release_model(binding.seat.model, &binding.fixture.context),
        Status::BUSY
    );
    assert_eq!(
        release_workspace(binding.seat.workspace, &binding.fixture.context),
        Status::BUSY
    );
    assert_eq!(canary(&binding), claimed);
    encoder_runtime::restore(&mut executor::backend(), claim).expect("drain allows completion");
    let mut before = before;
    before.free = None;
    before.occupancy.fill(u64::MAX);
    assert_eq!(canary(&binding), before);
    assert_eq!(
        release_workspace(binding.seat.workspace, &binding.fixture.context),
        Status::OK
    );
    assert_eq!(
        release_model(binding.seat.model, &binding.fixture.context),
        Status::OK
    );
    let pinned = canary(&binding);
    assert_eq!(
        pinned, before,
        "the bound executable still owns both arenas"
    );
    assert_eq!(unload_region(binding.executable), Status::OK);
    assert!(
        !executor::backend()
            .residents()
            .loads
            .contains_key(&binding.load.0.raw)
    );
    assert_eq!(
        release_model(binding.seat.model, &binding.fixture.context),
        Status::ALREADY_RELEASED
    );
    assert_eq!(
        release_workspace(binding.seat.workspace, &binding.fixture.context),
        Status::ALREADY_RELEASED
    );
    host::reset();
}

fn flat_write(
    fixture: &CpuResidentFixture,
    pair: ModelLoadWorkspacePairRepr,
    offset: usize,
    bytes: &[u8],
) -> Status {
    let hash =
        ContentHashRepr::of(&chunk_hash(bytes).expect("flat content hash")).expect("hash repr");
    write_model_chunk(
        pair.load,
        &fixture.context,
        COMPONENT_CONSTANTS,
        offset as u64,
        SliceRepr::of(bytes),
        hash,
    )
}

#[test]
fn thousands_of_single_byte_uploads_and_exact_replays_fit_the_original_bookkeeping_promise() {
    let _lock = host::plugin_lock();
    host::reset();
    let fixture = fixture(&mut executor::backend());
    let before = free(&mut executor::backend(), fixture.device);
    let pair = admitted(&mut executor::backend(), &fixture);
    let held = free(&mut executor::backend(), fixture.device);
    for offset in 0..fixture.constants.len() {
        assert_eq!(
            flat_write(
                &fixture,
                pair,
                offset,
                &fixture.constants[offset..offset + 1]
            ),
            Status::OK
        );
    }
    let bookkeeping = {
        let backend = executor::backend();
        let record = &backend.residents().loads[&pair.load.0.raw];
        record.model_reserved - record.arena_charge
    };
    let history =
        crate::encoder_load::tests::upload_history_lower_bound(&executor::backend(), &pair);
    eprintln!(
        "single-byte uploads: {} B; admitted bookkeeping {bookkeeping} B; retained history lower bound {history} B",
        fixture.constants.len()
    );
    assert!(
        history as u64 <= bookkeeping,
        "retained upload entries need at least {history} B, but the entire admitted bookkeeping promise is {bookkeeping} B"
    );
    for offset in 0..fixture.constants.len() {
        assert_eq!(
            flat_write(
                &fixture,
                pair,
                offset,
                &fixture.constants[offset..offset + 1]
            ),
            Status::OK
        );
    }
    assert_eq!(
        crate::encoder_load::tests::upload_history_lower_bound(&executor::backend(), &pair),
        history
    );
    assert_eq!(free(&mut executor::backend(), fixture.device), held);
    assert_eq!(
        abort_model_load(pair.load, pair.workspace, &fixture.context),
        Status::OK
    );
    let returned = free(&mut executor::backend(), fixture.device);
    assert_eq!(before - returned, crate::placement::page_bytes());
    assert_eq!(
        abort_model_load(pair.load, pair.workspace, &fixture.context),
        Status::OK
    );
    assert_eq!(free(&mut executor::backend(), fixture.device), returned);
    host::reset();
}

#[test]
fn combining_or_splitting_an_original_flat_upload_poison_only_that_load_then_abort_once() {
    let _lock = host::plugin_lock();
    host::reset();
    let fixture = fixture(&mut executor::backend());
    for combine in [true, false] {
        let before = free(&mut executor::backend(), fixture.device);
        let pair = admitted(&mut executor::backend(), &fixture);
        if combine {
            assert_eq!(
                flat_write(&fixture, pair, 0, &fixture.constants[..1]),
                Status::OK
            );
            assert_eq!(
                flat_write(&fixture, pair, 1, &fixture.constants[1..2]),
                Status::OK
            );
            assert_eq!(
                flat_write(&fixture, pair, 0, &fixture.constants[..2]),
                Status::INVALID
            );
        } else {
            assert_eq!(
                flat_write(&fixture, pair, 0, &fixture.constants[..4]),
                Status::OK
            );
            assert_eq!(
                flat_write(&fixture, pair, 0, &fixture.constants[..2]),
                Status::INVALID
            );
        }
        {
            let backend = executor::backend();
            let record = &backend.residents().loads[&pair.load.0.raw];
            assert!(record.weights.is_empty());
            assert_eq!(record.constants.capacity(), 0);
            assert_eq!(record.model_backed, 0);
        }
        assert_eq!(
            flat_write(&fixture, pair, 0, &fixture.constants[..1]),
            Status::INVALID
        );
        assert_eq!(
            abort_model_load(pair.load, pair.workspace, &fixture.context),
            Status::OK
        );
        let returned = free(&mut executor::backend(), fixture.device);
        assert_eq!(before - returned, crate::placement::page_bytes());
        assert_eq!(
            abort_model_load(pair.load, pair.workspace, &fixture.context),
            Status::OK
        );
        assert_eq!(free(&mut executor::backend(), fixture.device), returned);
    }
    successful_mean(&bound_fixture(fixture));
    host::reset();
}

#[test]
fn invalidation_keeps_native_bindings_pinned_but_a_separate_executable_can_still_encode() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut binding = bound();
    let second = {
        let mut backend = executor::backend();
        let rows = backend.residents().executables[&binding.executable.0.raw]
            .buffers
            .expect("bound rows");
        let second = encoder_runtime::compile(&mut backend, binding.fixture.device)
            .expect("another native executable");
        let info = BindInfoRepr {
            struct_size: std::mem::size_of::<BindInfoRepr>(),
            constraint_profile: ProfileRefRepr::new(
                "decoder",
                1,
                ContentHashRepr::ZERO,
                ContentHashRepr::ZERO,
            )
            .expect("decoder profile"),
            carries_exact_requirement: 0,
            security: binding.seat.security,
            allocations: SliceRepr::empty(),
        };
        encoder_runtime::bind(&mut backend, second, &info, &rows).expect("second stable bind");
        encoder_runtime::bind_model(&mut backend, second, &binding.seat).expect("same actual pair");
        second
    };
    let before = canary(&binding);
    let first = binding.executable;
    assert_eq!(invalidate_executable(first), Status::OK);
    assert_eq!(invalidate_executable(first), Status::OK);
    assert_eq!(canary(&binding), before);
    let tokens = [0, 1];
    let inputs = [row(&tokens, ENCODE_OUTPUT_MEAN_HIDDEN, &[])];
    let mut result = [f32::from_bits(0x7fc12345); 256];
    let outputs = [MutSliceRepr::of(&mut result)];
    let mut written = 91;
    assert_eq!(
        encode(
            first,
            &binding.seat,
            SliceRepr::of(&inputs),
            SliceRepr::of(&outputs),
            &mut written
        ),
        Status::INVALID
    );
    assert_eq!(written, 91);
    assert!(result.iter().all(|x| x.to_bits() == 0x7fc12345));
    assert_eq!(canary(&binding), before);
    assert_eq!(bind_model(first, &binding.seat), Status::INVALID);
    assert_eq!(canary(&binding), before);
    binding.executable = second;
    successful_mean(&binding);
    assert_eq!(unload_region(first), Status::OK);
    successful_mean(&binding);
    host::reset();
}

#[test]
fn attaching_another_workspace_refuses_without_replacing_the_original_atomic_workspace() {
    let _lock = host::plugin_lock();
    host::reset();
    let binding = bound();
    let before = canary(&binding);
    let original = WorkspaceHandle::new(0xa5a5, binding.seat.workspace.generation());
    let mut answer = original;
    let mut policy = binding.fixture.policy;
    policy.seats = 2;
    assert_eq!(
        attach_workspace(
            binding.seat.model,
            &binding.fixture.context,
            &policy,
            &mut answer
        ),
        Status::UNSUPPORTED
    );
    assert_eq!(answer, original);
    assert_eq!(canary(&binding), before);
    let mut foreign = binding.fixture.context;
    foreign.security.tenant += 1;
    assert_eq!(
        attach_workspace(binding.seat.model, &foreign, &policy, &mut answer),
        Status::DENIED
    );
    assert_eq!(answer, original);
    assert_eq!(canary(&binding), before);
    successful_mean(&binding);
    host::reset();
}

#[test]
fn a_native_compile_accepts_equal_schemas_and_refuses_mixed_schemas_before_issuing_an_executable() {
    let _lock = host::plugin_lock();
    host::reset();
    let fixture = fixture(&mut executor::backend());
    sealed(&mut executor::backend(), &fixture);
    let (second_pair, second_model) = sealed(&mut executor::backend(), &fixture);
    let executable = encoder_runtime::compile(&mut executor::backend(), fixture.device)
        .expect("equal schemas share one native executable binding");
    assert!(
        executor::backend()
            .residents()
            .executables
            .contains_key(&executable.0.raw)
    );
    executor::backend()
        .residents_mut()
        .loads
        .get_mut(&second_pair.load.0.raw)
        .expect("synthetic installed second resident")
        .manifest
        .binding_schema_hash = ContentHash::new(
        SchemaId::new("cpu-native-fixture-binding", 1).expect("schema"),
        [8; 32],
    );
    let before = free(&mut executor::backend(), fixture.device);
    let count = executor::backend().residents().executables.len();
    let error = encoder_runtime::compile(&mut executor::backend(), fixture.device)
        .expect_err("mixed binding schemas refuse before executable allocation");
    assert_eq!(error.status(), Status::INVALID);
    assert_eq!(
        error.reason,
        "CPU native executable requires one binding schema per opened device"
    );
    assert_eq!(executor::backend().residents().executables.len(), count);
    assert_eq!(free(&mut executor::backend(), fixture.device), before);
    assert_eq!(release_model(second_model, &fixture.context), Status::OK);
    assert_eq!(
        release_workspace(second_pair.workspace, &fixture.context),
        Status::OK
    );
    let another = encoder_runtime::compile(&mut executor::backend(), fixture.device)
        .expect("same schema residents still admit after the foreign schema retires");
    assert_ne!(another, executable);
    host::reset();
}

#[test]
fn a_foreign_binding_identity_is_refused_before_arenas_handles_or_parser_promises_survive() {
    let _lock = host::plugin_lock();
    host::reset();
    let fixture = fixture(&mut executor::backend());
    assert_eq!(fixture.manifest.binding_schema_id, "decode-v1");
    assert_eq!(fixture.manifest.binding_schema_version, 1);
    // Empty binding-schema/v1 canonical bytes have this independently computed SHA-256.
    assert_eq!(
        fixture.manifest.binding_schema_hash,
        ContentHash::new(
            SchemaId::new("binding-schema", 1).expect("binding domain"),
            [
                0x1c, 0x47, 0x86, 0xab, 0x8c, 0xb0, 0x57, 0xff, 0x65, 0xe3, 0xc0, 0x13, 0xba, 0x62,
                0xc6, 0xea, 0x4b, 0x98, 0xf5, 0x0e, 0x42, 0x0b, 0x31, 0x78, 0x88, 0x99, 0x09, 0xcb,
                0xf8, 0xca, 0x9e, 0x1e,
            ],
        )
    );
    let before = free(&mut executor::backend(), fixture.device);
    for field in ["id", "version", "hash"] {
        let mut manifest = fixture.manifest.clone();
        match field {
            "id" => manifest.binding_schema_id = "foreign-decode".to_owned(),
            "version" => manifest.binding_schema_version += 1,
            _ => {
                manifest.binding_schema_hash = ContentHash::new(
                    SchemaId::new("cpu-native-foreign-binding", 1).expect("schema"),
                    [8; 32],
                )
            }
        }
        manifest = manifest
            .with_derived_hashes()
            .expect("canonical foreign manifest");
        let bytes = manifest.encode().expect("manifest bytes");
        let address = ContentHashRepr::of(&manifest.content_address().expect("manifest address"))
            .expect("address repr");
        let artifact = ArtifactRepr::of(address, &bytes);
        let original = ModelLoadWorkspacePairRepr {
            struct_size: 17,
            load: ModelLoadHandle::new(0xa5a5, fixture.device.generation()),
            workspace: WorkspaceHandle::new(0x5a5a, fixture.device.generation()),
        };
        let mut answer = original;
        assert_eq!(
            begin_model_load(
                fixture.device,
                &fixture.context,
                &artifact,
                &fixture.snapshot,
                &fixture.policy,
                &mut answer
            ),
            Status::INVALID
        );
        assert_eq!(answer, original);
        let error = encoder_load::begin(
            &mut executor::backend(),
            fixture.device,
            &fixture.context,
            &fixture.snapshot,
            &fixture.policy,
            &address,
            &bytes,
        )
        .expect_err("exact foreign binding refusal");
        assert_eq!(error.status(), Status::INVALID);
        assert_eq!(
            error.reason,
            "CPU resident consumer supports only canonical decode-v1/v1 binding schema"
        );
        assert_eq!(free(&mut executor::backend(), fixture.device), before);
        let backend = executor::backend();
        assert!(backend.residents().loads.is_empty());
        assert!(backend.residents().models.is_empty());
        assert!(backend.residents().workspaces.is_empty());
        assert!(backend.residents().retired.is_empty());
        assert!(backend.residents().executables.is_empty());
    }
    successful_mean(&bound_fixture(fixture));
    host::reset();
}

fn plan_of(entries: &[(u32, u32, u32)]) -> Vec<tenta_device::plugin::repr::PrecisionRoleRepr> {
    use tenta_device::plugin::repr::PrecisionRoleRepr as Role;
    entries
        .iter()
        .map(|(role, requirement, encoding)| Role::request(*role, *requirement, *encoding, [0; 4]))
        .collect()
}

/// A compute-precision plan (ADR-0050) is set once, before the first chunk; a required role the
/// backend does not compute is refused with nothing stored; the answer is held to the request.
#[test]
fn a_precision_plan_is_set_once_before_the_first_chunk_and_a_required_unknown_role_changes_nothing()
{
    use crate::precision::{F32_ROW_MAJOR, Q8_BLOCKS};
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let _lock = host::plugin_lock();
    host::reset();
    let fixture = fixture(&mut executor::backend());
    let pair = admitted(&mut executor::backend(), &fixture);
    let refused = plan_of(&[(role::KV_CACHE_KEY, Role::REQUIRED, 72)]);
    let error = encoder_load::set_precision_plan(
        &mut executor::backend(),
        pair.load,
        &fixture.context,
        &refused,
    )
    .expect_err("an FP8 cache is not computed");
    assert_eq!(error.status(), Status::UNSUPPORTED);
    assert!(
        executor::backend().residents().loads[&pair.load.0.raw]
            .precision
            .is_none(),
        "a refusal stores nothing"
    );
    let plan = plan_of(&[
        (role::PROMPT_ACTIVATION, Role::REQUIRED, F32_ROW_MAJOR),
        (role::DECODE_ACTIVATION, Role::REQUIRED, F32_ROW_MAJOR),
        (
            role::TENSOR_PARALLEL_EXCHANGE,
            Role::PREFERRED,
            Role::NATIVE,
        ),
    ]);
    let answers = encoder_load::set_precision_plan(
        &mut executor::backend(),
        pair.load,
        &fixture.context,
        &plan,
    )
    .expect("the exact product is computed");
    assert_eq!(answers.len(), plan.len());
    assert_eq!(answers[2].reason, Role::REASON_SINGLE_DEVICE);
    let again = encoder_load::set_precision_plan(
        &mut executor::backend(),
        pair.load,
        &fixture.context,
        &plan_of(&[(role::PROMPT_ACTIVATION, Role::PREFERRED, Q8_BLOCKS)]),
    )
    .expect_err("the plan is set once");
    assert_eq!(again.status(), Status::BUSY);
}

/// The effective plan of a sealed encoder says what its products compute.
#[test]
fn the_effective_plan_of_a_sealed_encoder_names_the_activation_format() {
    use crate::precision::Q8_BLOCKS;
    use tenta_device::plugin::repr::precision_role as role;
    let _lock = host::plugin_lock();
    host::reset();
    let binding = bound();
    let effective = encoder_load::get_precision_plan(&executor::backend(), &binding.seat)
        .expect("a sealed model's plan");
    assert!(effective.len() >= 7);
    for entry in &effective {
        if matches!(
            entry.role,
            role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION
        ) {
            assert_eq!(entry.encoding, Q8_BLOCKS, "the integer path is the default");
        }
    }
}

/// **Group 46 sets a load's disk directory once, before the first chunk** (ABI 66, ADR-0013 amendment of 2026-11-22):
/// the word on a load nobody began is refused `INVALID`, a directory in which no unnamed file can be made is refused
/// `INVALID` by name with nothing stored, a directory that takes one is kept, and a second word is refused `INVALID`
/// with the first kept.
///
/// **Mutation caught:** a directory set on a load that does not exist, a directory kept without its probe, a second
/// directory replacing the first.
#[test]
fn a_disk_directory_is_set_once_on_a_begun_load_and_must_take_an_unnamed_file() {
    use tenta_device::plugin::repr::DiskDirectoryRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let fixture = fixture(&mut executor::backend());
    let directory = std::env::temp_dir();
    let repr = DiskDirectoryRepr::of(directory.to_str().expect("a UTF-8 directory"))
        .expect("an absolute directory");
    let nobody = encoder_load::set_disk_directory(
        &mut executor::backend(),
        tenta_device::plugin::repr::ModelLoadHandle::new(u64::MAX - 7, 0),
        &fixture.context,
        &repr,
    )
    .expect_err("a load nobody began");
    assert_eq!(nobody.status(), Status::INVALID);
    let pair = admitted(&mut executor::backend(), &fixture);
    let missing = DiskDirectoryRepr::of("/nonexistent-tenta-disk-directory/kv").expect("absolute");
    let refused = encoder_load::set_disk_directory(
        &mut executor::backend(),
        pair.load,
        &fixture.context,
        &missing,
    )
    .expect_err("no unnamed file there");
    assert_eq!(refused.status(), Status::INVALID);
    assert!(
        refused.reason.contains("no unnamed file can be made"),
        "{}",
        refused.reason
    );
    assert!(
        executor::backend().residents().loads[&pair.load.0.raw]
            .disk_directory
            .is_none(),
        "a refusal stores nothing"
    );
    encoder_load::set_disk_directory(&mut executor::backend(), pair.load, &fixture.context, &repr)
        .expect("a directory that takes an unnamed file");
    let again = encoder_load::set_disk_directory(
        &mut executor::backend(),
        pair.load,
        &fixture.context,
        &repr,
    )
    .expect_err("set once");
    assert_eq!(again.status(), Status::INVALID);
    assert_eq!(
        executor::backend().residents().loads[&pair.load.0.raw]
            .disk_directory
            .as_deref(),
        Some(directory.as_path()),
        "the first directory is kept"
    );
}

/// **Role 21 `kv-disk-store` is a pool's**: the qwen35-hybrid and the dense decoder take it (ADR-0069's amendment of
/// 2026-11-25: a seat that rewinds is cut and filled before its step), and a model with no pool is refused by name.
///
/// **Mutation caught:** a model with no pool taking the role; a dense decoder refused it.
#[test]
fn a_disk_store_is_a_decoders_with_a_pool() {
    assert_eq!(encoder_load::disk_store_refusal(true, false), None);
    assert_eq!(encoder_load::disk_store_refusal(false, true), None);
    let none = encoder_load::disk_store_refusal(false, false).expect("no pool, no store");
    assert!(none.contains("holds no key/value pool"), "{none}");
}

/// **A plan that names no key/value disk store is owed the whole window by the plan word** (decision 9 of ADR-0069's
/// amendment of 2026-11-23 on the CPU: the begin held `P` to the tier's floor, the plan arrives after it): a load
/// whose begin recorded the window's refusal answers a plan without role 21 `UNSUPPORTED` in the begin's own words,
/// nothing stored, and takes the same plan once nothing is owed.
///
/// **Mutation caught:** the owed refusal dropped at the plan word (a model that can serve no request loads every
/// chunk before its seal refuses it), or the plan stored beside the refusal.
#[test]
fn a_plan_with_no_disk_store_is_owed_the_whole_window() {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let _lock = host::plugin_lock();
    host::reset();
    let fixture = fixture(&mut executor::backend());
    let pair = admitted(&mut executor::backend(), &fixture);
    let owed = "one seat's record, 8192 bytes, exceeds the one byte budget P = 4096 bytes";
    executor::backend()
        .residents_mut()
        .loads
        .get_mut(&pair.load.0.raw)
        .expect("the load")
        .window_owed = Some(owed.to_owned());
    let plan = [Role::request(
        role::PROMPT_ACTIVATION,
        Role::PREFERRED,
        Role::NATIVE,
        [0, 0, 0, 0],
    )];
    let set = || {
        encoder_load::set_precision_plan(
            &mut executor::backend(),
            pair.load,
            &fixture.context,
            &plan,
        )
    };
    let refused = set().expect_err("the window is owed");
    assert_eq!(refused.status(), Status::UNSUPPORTED);
    assert_eq!(refused.reason, owed);
    assert!(
        executor::backend().residents().loads[&pair.load.0.raw]
            .precision
            .is_none(),
        "nothing stored"
    );
    executor::backend()
        .residents_mut()
        .loads
        .get_mut(&pair.load.0.raw)
        .expect("the load")
        .window_owed = None;
    set().expect("nothing owed, the plan is taken");
}

/// **Role 21 `kv-disk-store` is a pool's**: an encoder, which holds no key/value pool, is refused it `UNSUPPORTED` with
/// nothing stored (ABI 66).
///
/// **Mutation caught:** a disk store accepted for a model with nothing to keep on disk.
#[test]
fn a_disk_store_is_refused_for_a_model_without_a_key_value_pool() {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let _lock = host::plugin_lock();
    host::reset();
    let fixture = fixture(&mut executor::backend());
    let pair = admitted(&mut executor::backend(), &fixture);
    let plan = [Role::request(
        role::KV_DISK_STORE,
        Role::REQUIRED,
        Role::NATIVE,
        [1 << 30, 0, 0, 0],
    )];
    let error = encoder_load::set_precision_plan(
        &mut executor::backend(),
        pair.load,
        &fixture.context,
        &plan,
    )
    .expect_err("an encoder holds no pool");
    assert_eq!(error.status(), Status::UNSUPPORTED);
    assert!(
        executor::backend().residents().loads[&pair.load.0.raw]
            .precision
            .is_none()
    );
}
