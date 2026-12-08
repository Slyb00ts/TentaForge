// =============================================================================
// File: hybrid_words_tests.rs
// Description: The CPU hybrid's plugin words (TF-P02-104 slice 3) held to the engine's own bits through the plugin's C entry points: a seat's prefill and decode, three seats with interleaved prompt chunks and batched decodes, a whole seat parked and brought back, the seat words of a seat that cannot rewind, and the refusals by name — on a synthetic hybrid installed where a seal puts one. The real Qwen3.5 files run through the host's adapters, in process and over the worker bridge, by hand (`real`).
// Example: cargo test --release -p tenta-backend-cpu --lib hybrid_words_tests
// =============================================================================

//! **What is compared.** Every row a word answers is compared bit for bit with
//! [`HybridProgram::step`] on a fresh seat of the same synthetic program (`tiny_program`): the
//! prompt whole, then one token a step. The synthetic model has no artifact the host would admit
//! (admission takes pinned files only), so its words are called through the very function tables
//! the host registers ([`crate::plugin::tables`]), every argument a C representation; the host's
//! adapters, in process and over the worker bridge, are exercised on the real files.

use crate::hybrid_engine::HybridProgram;
use crate::hybrid_step_tests::{Rng, TINY, tiny_program};
use crate::matrix::CpuWorld;
use crate::{executor, host, hosting};
use tenta_device::plugin::api::{BindInfoRepr, ExecuteInfoRepr, ExecuteResultRepr};
use tenta_device::plugin::conformance::{self, ConformanceWorld};
use tenta_device::plugin::hosting::BackendAdapter;
use tenta_device::plugin::repr::{
    BatchedStepRepr, ContentHashRepr, DeviceHandle, ExecutableHandle, ExecutionBufferRepr,
    ModelHandle, MutSliceRepr, PlacementReportRepr, PrefillChunkInput, PrefixContextRepr,
    ProfileRefRepr, STEP_PAYLOAD_SEAT_MAGIC, SeatCapacityRepr, SeatContextRepr,
    SeatReservationRepr, SliceRepr, WorkspaceHandle,
};
use tenta_device::plugin::status::Status;

/// The seats and the window of the installed hybrid.
const SEATS: u32 = 4;
const WINDOW: usize = 320;

/// The prompts of the three seats and their continuations.
fn prompts() -> ([Vec<u32>; 3], [Vec<u32>; 3]) {
    let mut rng = Rng(23);
    let mut prompt = |length: usize| -> Vec<u32> {
        (0..length)
            .map(|_| (rng.next() % TINY.vocabulary as u64) as u32)
            .collect()
    };
    (
        [prompt(300), prompt(37), prompt(5)],
        [prompt(5), prompt(5), prompt(5)],
    )
}

/// **Each prompt's rows stepped alone in the engine**: the prompt's row, then one row a token.
fn solo(prompts: &[Vec<u32>], continuations: &[Vec<u32>]) -> Vec<Vec<Vec<f32>>> {
    let (program, weights) = tiny_program();
    prompts
        .iter()
        .zip(continuations)
        .map(|(prompt, continuation)| {
            let mut seat = program.seat(WINDOW).expect("a seat");
            let mut row = vec![0.0_f32; TINY.vocabulary];
            program
                .step(&weights, &mut seat, prompt, 0, Some(&mut row))
                .expect("a prompt");
            let mut rows = vec![row.clone()];
            for (index, token) in continuation.iter().enumerate() {
                program
                    .step(
                        &weights,
                        &mut seat,
                        &[*token],
                        prompt.len() + index,
                        Some(&mut row),
                    )
                    .expect("a token");
                rows.push(row.clone());
            }
            rows
        })
        .collect()
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Calls a word whose answer goes through an out pointer to `slot`: the answer on `OK`, the
/// status else.
fn answered<T>(mut slot: T, word: impl FnOnce(*mut T) -> Status) -> Result<T, Status> {
    let status = word(&raw mut slot);
    if status.is_ok() {
        Ok(slot)
    } else {
        Err(status)
    }
}

fn reservation() -> SeatReservationRepr {
    SeatReservationRepr {
        struct_size: 0,
        granted: 0,
        prompt_word: 0,
        blocks_wanted: 0,
        blocks_available: 0,
    }
}

fn capacity() -> SeatCapacityRepr {
    SeatCapacityRepr {
        struct_size: 0,
        held_blocks: 0,
        pool_blocks: 0,
        minimum_prefill_chunk: 0,
        prefix_bytes_per_block: 0,
        prefix_block_positions: 0,
        parked_prefix_capacity: 0,
        widest_parked_prefix_bytes: 0,
    }
}

fn placement() -> PlacementReportRepr {
    PlacementReportRepr {
        struct_size: 0,
        blocks: 0,
        free: 0,
        cache_bytes: 0,
        asked_kind: 0,
        asked_reserved: 0,
        asked_value: 0,
        fitted_present: 0,
        card_free_present: 0,
        kfd_available: 0,
        card_free: 0,
        fitted_to_present: 0,
        reserved: 0,
        fitted_to: 0,
        store_blocks: 0,
        store_free: 0,
        leaving: 0,
    }
}

fn status(status: Status) -> Result<(), Status> {
    if status.is_ok() { Ok(()) } else { Err(status) }
}

/// One installed hybrid, bound, with the buffers `execute` reads and writes, and the plugin's own
/// function tables.
struct Served {
    _adapter: tenta_device::plugin::hosting::InProcessAdapter,
    tables: tenta_device::plugin::api::PluginTables,
    world: ConformanceWorld,
    device: DeviceHandle,
    executable: ExecutableHandle,
    model: ModelHandle,
    workspace: WorkspaceHandle,
    input: u64,
    output: u64,
    intent: u64,
}

impl Served {
    fn open() -> Self {
        Self::open_with(|_| {})
    }

    /// [`Served::open`] over the tiny program as `shape` leaves it (a test's own products).
    fn open_with(shape: impl FnOnce(&mut HybridProgram)) -> Self {
        let cpu = CpuWorld::fixed();
        let mut adapter = hosting::in_process_adapter(1).expect("an adapter");
        let backend = adapter.create(cpu.create_info(1)).expect("the backend");
        let device = adapter
            .open_device(backend, cpu.physical_device, cpu.security)
            .expect("the device");
        let (mut program, weights): (HybridProgram, Vec<u8>) = tiny_program();
        shape(&mut program);
        let mut held = executor::backend();
        let (model, workspace) = crate::encoder_load::install_hybrid_for_test(
            &mut held, device, program, weights, SEATS, WINDOW,
        )
        .expect("installed");
        let executable = crate::encoder_runtime::compile(&mut held, device).expect("compiled");
        let input_bytes = 24 + 4 * 512;
        let row_bytes = (TINY.vocabulary * 4) as u64;
        let input = held.alloc(device, input_bytes).expect("an input");
        let output = held.alloc(device, row_bytes).expect("an output");
        let buffers = [
            ExecutionBufferRepr::new(input, 0, input_bytes, 0, ExecutionBufferRepr::ACCESS_READ),
            ExecutionBufferRepr::new(output, 0, row_bytes, 1, ExecutionBufferRepr::ACCESS_WRITE),
        ];
        let info = BindInfoRepr {
            struct_size: std::mem::size_of::<BindInfoRepr>(),
            constraint_profile: ProfileRefRepr::new(
                "decoder",
                1,
                ContentHashRepr::ZERO,
                ContentHashRepr::ZERO,
            )
            .expect("the decoder profile"),
            carries_exact_requirement: 0,
            security: cpu.security,
            allocations: SliceRepr::empty(),
        };
        crate::encoder_runtime::bind(&mut held, executable, &info, &buffers).expect("bound");
        drop(held);
        let served = Self {
            _adapter: adapter,
            tables: crate::plugin::tables(),
            world: ConformanceWorld {
                security: cpu.security,
                ..ConformanceWorld::fixed()
            },
            device,
            executable,
            model,
            workspace,
            input,
            output,
            intent: 1,
        };
        let bind = served.state().bind_model.expect("bind_model");
        status(bind(executable, &served.seat(0))).expect("the executable bound to the hybrid");
        served
    }

    fn state(&self) -> tenta_device::plugin::api::ModelExecutionStateApi {
        self.tables.model_execution_state.table
    }

    fn seat(&self, slot: u32) -> SeatContextRepr {
        SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: self.world.security,
            device_incarnation: self.device.generation(),
            model: self.model,
            workspace: self.workspace,
            slot,
            reserved: 0,
        }
    }

    fn prefix(&self, slot: u32, handle: u64, positions: u64) -> PrefixContextRepr {
        PrefixContextRepr {
            struct_size: std::mem::size_of::<PrefixContextRepr>(),
            security: self.world.security,
            device_incarnation: self.device.generation(),
            model: self.model,
            workspace: self.workspace,
            slot,
            reserved: 0,
            handle,
            positions,
            was_at: 0,
            at: 0,
        }
    }

    fn reserve(&self, slot: u32, positions: u64) -> Result<(), Status> {
        let word = self.state().reserve_seat.expect("reserve_seat");
        answered(reservation(), |out| word(&self.seat(slot), positions, out)).map(|_| ())
    }

    /// `reserve_seat`: whether the promise was granted.
    fn promised(&self, slot: u32, positions: u64) -> bool {
        let word = self.state().reserve_seat.expect("reserve_seat");
        answered(reservation(), |out| word(&self.seat(slot), positions, out))
            .expect("a reservation")
            .granted
            == 1
    }

    fn truncate(&self, slot: u32, positions: u64) -> Result<u64, Status> {
        let word = self.state().truncate_seat.expect("truncate_seat");
        answered(0, |out| word(&self.seat(slot), positions, out))
    }

    fn release(&self, slot: u32) -> Result<(), Status> {
        let word = self.state().release_seat.expect("release_seat");
        status(word(&self.seat(slot)))
    }

    fn held_blocks(&self, slot: u32) -> u64 {
        let word = self.state().get_seat_capacity.expect("get_seat_capacity");
        let mut placement = placement();
        answered(capacity(), |out| {
            word(&self.seat(slot), out, &raw mut placement)
        })
        .expect("a capacity")
        .held_blocks
    }

    fn placement_report(&self, slot: u32) -> PlacementReportRepr {
        let word = self.state().get_seat_capacity.expect("get_seat_capacity");
        let mut placement = placement();
        answered(capacity(), |out| {
            word(&self.seat(slot), out, &raw mut placement)
        })
        .expect("a capacity");
        placement
    }

    fn park(&self, prefix: &PrefixContextRepr) -> Result<u32, Status> {
        let word = self.state().park_prefix.expect("park_prefix");
        answered(0, |out| word(prefix, out))
    }

    fn unpark(&self, prefix: &PrefixContextRepr) -> Result<u64, Status> {
        let word = self.state().unpark_prefix.expect("unpark_prefix");
        answered(0, |out| word(prefix, out))
    }

    fn drop_parked(&self, prefix: &PrefixContextRepr) -> Result<u32, Status> {
        let word = self.state().drop_parked_prefix.expect("drop_parked_prefix");
        answered(0, |out| word(prefix, out))
    }

    fn budget(&self, bytes: u64) -> Result<(), Status> {
        let word = self
            .tables
            .serving_support
            .table
            .set_prefix_store_budget
            .expect("set_prefix_store_budget");
        status(word(&self.seat(0), bytes))
    }

    fn decode_batched(&self, steps: &[BatchedStepRepr]) -> Result<u64, Status> {
        let word = self.state().decode_batched.expect("decode_batched");
        let mut presence = vec![0_u8; steps.len()];
        answered(0, |out| {
            word(
                self.executable,
                &self.seat(0),
                SliceRepr::of(steps),
                MutSliceRepr::of(&mut presence),
                out,
            )
        })
    }

    /// `step_rows` of one token on each `(slot, token, position)`, every row `width` wide.
    fn step_wide(
        &self,
        steps: &[(u32, u32, usize)],
        width: usize,
    ) -> Result<Vec<Vec<f32>>, Status> {
        let steps: Vec<BatchedStepRepr> = steps
            .iter()
            .map(|(slot, token, position)| BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot: *slot,
                token: *token,
                position: *position as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; width]; steps.len()];
        let mut presence = vec![0_u8; steps.len()];
        let word = self
            .tables
            .model_step_rows
            .table
            .step_rows
            .expect("step_rows");
        let written = {
            let destinations: Vec<MutSliceRepr<f32>> =
                rows.iter_mut().map(|row| MutSliceRepr::of(row)).collect();
            answered(0, |out| {
                word(
                    self.executable,
                    &self.seat(0),
                    SliceRepr::of(&steps),
                    SliceRepr::of(&destinations),
                    MutSliceRepr::of(&mut presence),
                    out,
                )
            })?
        };
        assert_eq!(written, steps.len() as u64);
        assert!(presence.iter().all(|mark| *mark == 1));
        Ok(rows)
    }

    fn step(&self, steps: &[(u32, u32, usize)]) -> Result<Vec<Vec<f32>>, Status> {
        self.step_wide(steps, TINY.vocabulary)
    }

    /// `prefill_rows` of `(slot, decides, first, tokens)` chunks; the deciding chunks' rows.
    fn prefill(&self, chunks: &[(u32, bool, usize, &[u32])]) -> Result<Vec<Vec<f32>>, Status> {
        let reprs: Vec<_> = chunks
            .iter()
            .map(|(slot, decides, first, tokens)| {
                PrefillChunkInput {
                    slot: *slot,
                    decides: *decides,
                    decode_row: false,
                    first_position: *first as u64,
                    tokens,
                    prompt_end: *first as u64 + tokens.len() as u64,
                }
                .repr()
            })
            .collect();
        let deciding = chunks.iter().filter(|chunk| chunk.1).count();
        let mut rows = vec![vec![0.0_f32; TINY.vocabulary]; deciding];
        let word = self
            .tables
            .batched_prefill
            .table
            .prefill_rows
            .expect("prefill_rows");
        let written = {
            let destinations: Vec<MutSliceRepr<f32>> =
                rows.iter_mut().map(|row| MutSliceRepr::of(row)).collect();
            answered(0, |out| {
                word(
                    self.executable,
                    &self.seat(0),
                    SliceRepr::of(&reprs),
                    if destinations.is_empty() {
                        SliceRepr::empty()
                    } else {
                        SliceRepr::of(&destinations)
                    },
                    out,
                )
            })?
        };
        assert_eq!(written, deciding as u64);
        Ok(rows)
    }

    /// `execute` with the seat step payload of `tokens` at `first` on `slot`: the row it writes.
    fn execute(&mut self, slot: u32, first: usize, tokens: &[u32]) -> Result<Vec<f32>, Status> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&STEP_PAYLOAD_SEAT_MAGIC.to_le_bytes());
        payload.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        payload.extend_from_slice(&(first as u64).to_le_bytes());
        payload.extend_from_slice(&slot.to_le_bytes());
        payload.extend_from_slice(&0_u32.to_le_bytes());
        for token in tokens {
            payload.extend_from_slice(&token.to_le_bytes());
        }
        executor::backend()
            .copy_from_host(self.device, self.input, 0, &payload)
            .expect("the payload copied");
        self.intent += 1;
        let row_bytes = TINY.vocabulary * 4;
        let inputs = [ExecutionBufferRepr::new(
            self.input,
            0,
            payload.len() as u64,
            0,
            ExecutionBufferRepr::ACCESS_READ,
        )];
        let outputs = [ExecutionBufferRepr::new(
            self.output,
            0,
            row_bytes as u64,
            1,
            ExecutionBufferRepr::ACCESS_WRITE,
        )];
        let preconditions = [conformance::requirement_for(2)];
        let contracts = [conformance::region_address()];
        let info = ExecuteInfoRepr {
            struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
            identity: conformance::identity_for(&self.world, self.intent),
            exact_preconditions: SliceRepr::of(&preconditions),
            publication_contracts: SliceRepr::of(&contracts),
            inputs: SliceRepr::of(&inputs),
            outputs: SliceRepr::of(&outputs),
        };
        let word = self.tables.executable.table.execute.expect("execute");
        answered(ExecuteResultRepr::unwritten(), |out| {
            word(self.executable, &info, out)
        })?;
        let mut row = vec![0_u8; row_bytes];
        executor::backend()
            .copy_to_host(self.device, self.output, 0, &mut row)
            .expect("the row copied");
        Ok(row
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect())
    }
}

/// **Every check of this file**, through the plugin's entry points.
#[allow(clippy::too_many_lines)]
fn exercise() {
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts, &continuations);
    let mut served = Served::open();
    let vocabulary = TINY.vocabulary;

    // (a) one seat: its prompt through `execute`, decoded through `step_rows`, then the same seat
    // started over and its prompt through `prefill_rows` in two chunks, decoded through `execute`
    let row = served.execute(0, 0, &prompts[0]).expect("a prompt");
    assert!(same_bits(&row, &solo[0][0]), "execute's prompt row");
    for (index, token) in continuations[0].iter().enumerate() {
        let rows = served
            .step(&[(0, *token, prompts[0].len() + index)])
            .expect("a step");
        assert!(
            same_bits(&rows[0], &solo[0][index + 1]),
            "step_rows row {index}"
        );
    }
    assert_eq!(
        served.truncate(0, 0).expect("cut to nothing"),
        305_u64.div_ceil(16)
    );
    let rows = served
        .prefill(&[(0, false, 0, &prompts[0][..100])])
        .expect("a first chunk");
    assert!(rows.is_empty());
    let rows = served
        .prefill(&[(0, true, 100, &prompts[0][100..])])
        .expect("the last chunk");
    assert!(same_bits(&rows[0], &solo[0][0]), "prefill_rows' prompt row");
    for (index, token) in continuations[0].iter().enumerate() {
        let row = served
            .execute(0, prompts[0].len() + index, &[*token])
            .expect("a step");
        assert!(
            same_bits(&row, &solo[0][index + 1]),
            "execute's row {index}"
        );
    }

    // (b) three seats: interleaved prompt chunks in one call, then batched decodes, each row its
    // solo bits
    for slot in 1..=3 {
        served.reserve(slot, WINDOW as u64).expect("reserved");
    }
    let rows = served
        .prefill(&[
            (1, false, 0, &prompts[0][..120]),
            (2, true, 0, &prompts[1]),
            (3, true, 0, &prompts[2]),
        ])
        .expect("the first chunks of three seats");
    assert!(same_bits(&rows[0], &solo[1][0]) && same_bits(&rows[1], &solo[2][0]));
    let rows = served
        .prefill(&[(1, true, 120, &prompts[0][120..])])
        .expect("the rest");
    assert!(same_bits(&rows[0], &solo[0][0]));
    for step in 0..4 {
        let steps: Vec<(u32, u32, usize)> = (0..3)
            .map(|seat| {
                (
                    seat as u32 + 1,
                    continuations[seat][step],
                    prompts[seat].len() + step,
                )
            })
            .collect();
        let rows = served.step(&steps).expect("a batched decode");
        for seat in 0..3 {
            assert!(
                same_bits(&rows[seat], &solo[seat][step + 1]),
                "seat {seat}, step {step}: not the solo bits"
            );
        }
    }
    assert_eq!(served.held_blocks(2), 41_u64.div_ceil(16));

    // (c) a whole seat parked and brought back into another seat steps on to the solo bits: seat 2
    // (the 37-token prompt, three of its tokens decoded) parked at 40, released, unparked into seat
    // 0, its last token decoded there
    let at = prompts[1].len() + 3;
    for slot in [2, 0] {
        served.truncate(slot, 0).expect("cut");
    }
    let rows = served
        .prefill(&[(2, true, 0, &prompts[1])])
        .expect("seat 2's prompt again");
    assert!(same_bits(&rows[0], &solo[1][0]));
    for (step, token) in continuations[1].iter().take(3).enumerate() {
        served
            .step(&[(2, *token, prompts[1].len() + step)])
            .expect("a step");
    }
    // no budget, a wrong count, then the park that lands
    let parked = served.prefix(2, 7, at as u64);
    assert_eq!(served.park(&parked).expect("a miss"), 0);
    served.budget(1 << 30).expect("a budget");
    assert_eq!(
        served
            .park(&served.prefix(2, 7, at as u64 - 1))
            .expect("a miss"),
        0
    );
    assert_eq!(served.park(&parked).expect("parked"), 1);
    assert!(
        served.budget(0).is_err(),
        "a budget changes only while nothing is parked"
    );
    served.release(2).expect("released");
    // an unpark into a seat that holds positions is refused; a handle nobody parked is a miss
    assert!(served.unpark(&served.prefix(3, 7, 0)).is_err());
    assert_eq!(served.unpark(&served.prefix(0, 8, 0)).expect("a miss"), 0);
    assert_eq!(
        served.unpark(&served.prefix(0, 7, 0)).expect("unparked"),
        at as u64
    );
    assert_eq!(
        served
            .drop_parked(&served.prefix(0, 7, 0))
            .expect("dropped"),
        1
    );
    let rows = served
        .step(&[(0, continuations[1][3], at)])
        .expect("the parked seat steps on");
    assert!(
        same_bits(&rows[0], &solo[1][4]),
        "the seat brought back is not the seat parked"
    );

    // (d) refusals by name, each moving nothing
    let held: usize = 304;
    for cut in [1, 100, held as u64 - 1] {
        assert!(
            served.truncate(1, cut) == Err(Status::INVALID),
            "a recurrent seat cut to {cut}"
        );
    }
    assert_eq!(served.truncate(1, held as u64).expect("no-op"), 0);
    assert!(served.step(&[(1, 1, held - 1)]).is_err(), "a rewound step");
    assert!(
        served.step(&[(1, vocabulary as u32, held)]).is_err(),
        "a token"
    );
    assert!(
        served.step(&[(1, 1, held), (1, 2, held)]).is_err(),
        "one seat twice"
    );
    assert!(
        served.step(&[(1, 1, WINDOW)]).is_err(),
        "a step past the window"
    );
    // a refused batch moves none of its seats: seat 3 good, seat 1 not
    assert!(
        served
            .step(&[(3, continuations[2][4], prompts[2].len() + 4), (1, 1, 5)])
            .is_err()
    );
    let rows = served
        .step(&[(3, continuations[2][4], prompts[2].len() + 4)])
        .expect("seat 3 did not move");
    assert!(same_bits(&rows[0], &solo[2][5]));
    assert_eq!(
        served.step_wide(&[(1, 1, held)], vocabulary - 1),
        Err(Status::INVALID),
        "a row one value short"
    );
    let step = BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot: 1,
        token: 1,
        position: held as u64,
    };
    assert_eq!(
        served.decode_batched(&[step]),
        Err(Status::INVALID),
        "decode_batched is not a hybrid's word"
    );
    // a parked handle the store does not hold drops nothing
    assert_eq!(served.drop_parked(&served.prefix(0, 7, 0)), Ok(0));
    // seat 1 is still where it stood: its next token is the solo row
    let rows = served
        .step(&[(1, continuations[0][4], held)])
        .expect("seat 1 steps on");
    assert!(same_bits(&rows[0], &solo[0][5]));
}

/// **The step words read a decode token in the program's `decode_compute`** (owner decision of 2026-11-25): a program whose decode is the integer product, its prompt
/// through `prefill_rows` (the prompt's exact product, the head integer), then its continuation through `step_rows` and through `execute`, every row held to the engine
/// stepping it alone in the same two products.
///
/// **Mutation caught:** a step word that passes the exact product, a prompt word that passes the decode's.
#[test]
fn the_step_words_read_a_decode_token_in_the_programs_decode_product() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let (mut program, weights) = tiny_program();
    program.decode_compute = crate::encoder_int::Compute::Int;
    let mut seat = program.seat(WINDOW).expect("a seat");
    let mut row = vec![0.0_f32; TINY.vocabulary];
    program
        .step_with(
            crate::hybrid_step::StepOptions::configured(),
            &weights,
            &mut seat,
            &prompts[1],
            0,
            Some(&mut row),
            &mut |_, _, _| {},
        )
        .expect("a prompt");
    let mut solo = vec![row.clone()];
    for (index, token) in continuations[1].iter().enumerate() {
        program
            .step_with(
                crate::hybrid_step::StepOptions {
                    compute: crate::encoder_int::Compute::Int,
                    ..crate::hybrid_step::StepOptions::configured()
                },
                &weights,
                &mut seat,
                &[*token],
                prompts[1].len() + index,
                Some(&mut row),
                &mut |_, _, _| {},
            )
            .expect("a token");
        solo.push(row.clone());
    }
    let mut served = Served::open_with(|program| {
        program.decode_compute = crate::encoder_int::Compute::Int;
    });
    let rows = served
        .prefill(&[(0, true, 0, &prompts[1][..])])
        .expect("a prompt");
    assert!(same_bits(&rows[0], &solo[0]), "prefill_rows' prompt row");
    let at = prompts[1].len();
    for (index, token) in continuations[1].iter().enumerate().take(3) {
        let rows = served.step(&[(0, *token, at + index)]).expect("a step");
        assert!(
            same_bits(&rows[0], &solo[index + 1]),
            "step_rows row {index}"
        );
    }
    for (index, token) in continuations[1].iter().enumerate().skip(3) {
        let row = served.execute(0, at + index, &[*token]).expect("a step");
        assert!(same_bits(&row, &solo[index + 1]), "execute's row {index}");
    }
    drop(served);
    host::reset();
}

/// **The hybrid's words answer the engine's bits** (TF-P02-104 slice 3).
///
/// **Mutations caught:** a step word that steps a seat other than the one named, a row written to
/// another step's destination, a batch whose rows are not their single steps', a park that keeps
/// the cache but not the recurrent state or window (the step after the unpark diverges), an
/// unpark into a seat that holds positions, a truncation into a recurrent seat's middle, a refused
/// batch that moved one of its seats.
#[test]
fn the_hybrid_words_answer_the_engines_bits() {
    let _lock = host::plugin_lock();
    host::reset();
    exercise();
    host::reset();
}

/// **The real Qwen3.5 files through the host's adapter** (run by hand): loaded through the words,
/// two seats served side by side — interleaved prompt chunks, then greedy batched decodes — every
/// row held to the engine stepping that seat alone, the answers printed with the words' speed.
mod real {
    use super::same_bits;
    use crate::encoder_int::Compute;
    use crate::hybrid_engine::HybridProgram;
    use crate::hybrid_load_tests::{model_path, no_source_authority, snapshot_repr};
    use crate::hybrid_step::StepOptions;
    use crate::hybrid_step_tests::real::{LARGE, SMALL, encode};
    use crate::matrix::CpuWorld;
    use crate::{executor, host, hosting};
    use std::sync::Arc;
    use std::time::Instant;
    use tenta_device::plugin::api::BindInfoRepr;
    use tenta_device::plugin::hosting::{
        BackendAdapter, InProcessAdapter, SourceParentInstallReply, TrustedModelTransport,
    };
    use tenta_device::plugin::repr::{
        ArtifactRepr, BatchedStepRepr, ContentHashRepr, ExecutableHandle, ExecutionBufferRepr,
        ModelLoadContextRepr, PrefillChunkInput, ProfileRefRepr, SeatContextRepr, SliceRepr,
        SourceOperationContext, SourceParentEndpoint, WorkspacePolicyRepr,
    };
    use tenta_device::plugin::status::Status;
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::producer::ManifestProducer;

    /// The two prompts: a long instruction (over 500 tokens with its framing) and a short question.
    fn prompts() -> [String; 2] {
        let long = format!(
            "<|im_start|>user\nRead the notes below and then write a careful, well organised \
             explanation of how a hybrid language model that mixes gated delta-rule recurrent \
             layers with full attention layers keeps its state while generating text, what a \
             serving engine must store for each request, and why such a model cannot simply cut \
             its state back to an earlier position the way a pure attention model can.\n\nNotes:\n{}\
             <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            [
                "- Every fourth layer is full attention with a key and value cache per position.",
                "- The other layers run a gated delta rule over a fixed-size matrix state per head.",
                "- A short causal convolution keeps the last three rows of every channel.",
                "- The recurrent state folds every token it has seen; nothing in it is per position.",
                "- Prefix caching on such a model needs a snapshot of the state at a chosen point.",
                "- Swapping a request out means copying the cache prefix, the states and windows.",
                "- Batched decoding streams every weight once for all requests in the batch.",
                "- A step's numbers must not depend on how many requests share the batch.",
            ]
            .repeat(6)
            .join("\n")
        );
        let short = "<|im_start|>user\nName three rivers of Poland and say in one sentence \
                     where each one flows.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            .to_owned();
        [long, short]
    }

    fn argmax(row: &[f32]) -> u32 {
        crate::hybrid_step_tests::real::argmax(row) as u32
    }

    /// One real file loaded through the in-process adapter, bound, with the program and weights it
    /// sealed (for the engine's own rows).
    struct Real {
        adapter: InProcessAdapter,
        device: tenta_device::plugin::repr::DeviceHandle,
        executable: ExecutableHandle,
        seat: SeatContextRepr,
        /// The hybrid program the load sealed (`None` for a dense decoder).
        program: Option<Arc<HybridProgram>>,
        weights: Arc<Vec<u8>>,
        model: std::rc::Rc<AdmittedModel>,
    }

    fn open(file: (&str, &str), seats: u32, positions: u64) -> Real {
        open_with(
            file,
            seats,
            positions,
            (WorkspacePolicyRepr::POOL_WHOLE, 0),
            &[],
        )
    }

    /// [`open`] under the pool kind and value `pool` and the precision plan `plan` (none when
    /// empty), set between the begin and the first chunk.
    fn open_with(
        (variable, file): (&str, &str),
        seats: u32,
        positions: u64,
        pool: (u32, u64),
        plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    ) -> Real {
        let path = model_path(variable, file);
        let mut original = ModelAdmissionBody::prepare();
        assert!(AdmittedModel::admit(&mut original, &path), "admitted");
        let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
        let snapshot = snapshot_repr(&model.snapshot().expect("a snapshot"));
        let schema = tenta_plan::BindingSchema::seal(
            tenta_plan::BindingSchemaId::new("decode-v1").expect("an id"),
            tenta_plan::BindingSchemaVersion::new(1),
            Vec::new(),
            Vec::new(),
        )
        .expect("a schema");
        let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
        let world = CpuWorld::fixed();
        let mut adapter = hosting::in_process_adapter(1).expect("an adapter");
        let backend = adapter.create(world.create_info(1)).expect("the backend");
        let device = adapter
            .open_device(backend, world.physical_device, world.security)
            .expect("the device");
        let installation = SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 93,
            parent_incarnation: 1,
            row_id: 0,
            row_incarnation: 0,
            transport_incarnation: adapter.generation(),
            operation_nonce: 0,
        };
        static PARENT: u8 = 1;
        let endpoint = SourceParentEndpoint {
            struct_size: std::mem::size_of::<SourceParentEndpoint>(),
            revision: 1,
            reserved: 0,
            context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
            callback: Some(no_source_authority),
        };
        let mut installed = None;
        adapter
            .install_source_parent(device, &endpoint, &installation, &mut installed)
            .expect("installed");
        assert!(matches!(
            installed,
            Some(SourceParentInstallReply::Returned(Status::OK))
        ));
        let context = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: world.security,
            device_incarnation: device.generation(),
            source_operation: SourceOperationContext {
                row_id: 1,
                row_incarnation: 1,
                operation_nonce: 1,
                ..installation
            },
        };
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: pool.0,
            pool_reserved: 0,
            pool_value: pool.1,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats,
            seats_reserved: 0,
            selected_context: positions,
            prefill_chunk_tokens: 256,
        };
        let mut reply = None;
        let pair = adapter
            .begin_model_load(
                device,
                &context,
                &produced.manifest().encode().expect("encoded"),
                ContentHashRepr::of(produced.content_address()).expect("an address"),
                &snapshot,
                &policy,
                &mut reply,
            )
            .expect("begun");
        if !plan.is_empty() {
            let mut answer =
                vec![tenta_device::plugin::repr::PrecisionRoleRepr::UNWRITTEN; plan.len()];
            adapter
                .set_precision_plan(pair.load, &context, plan, &mut answer)
                .expect("the plan");
        }
        produced
            .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                adapter
                    .write_model_chunk(
                        pair.load,
                        &context,
                        chunk.component,
                        chunk.offset,
                        chunk.bytes,
                        ContentHashRepr::of(&chunk.hash)?,
                    )
                    .map_err(|refusal| format!("{refusal:?}"))?;
                Ok(())
            })
            .expect("every chunk written");
        let model_handle = adapter
            .seal_model(pair.load, pair.workspace, &context)
            .expect("sealed");
        let executable = adapter
            .compile_region(device, &ArtifactRepr::NULL)
            .expect("a resident executable");
        let input = adapter.alloc(device, 4096).expect("an input");
        let output = adapter.alloc(device, 4096).expect("an output");
        let buffers = [
            ExecutionBufferRepr::new(input, 0, 4096, 0, ExecutionBufferRepr::ACCESS_READ),
            ExecutionBufferRepr::new(output, 0, 4096, 1, ExecutionBufferRepr::ACCESS_WRITE),
        ];
        let info = BindInfoRepr {
            struct_size: std::mem::size_of::<BindInfoRepr>(),
            constraint_profile: ProfileRefRepr::new(
                "decoder",
                1,
                ContentHashRepr::ZERO,
                ContentHashRepr::ZERO,
            )
            .expect("the decoder profile"),
            carries_exact_requirement: 0,
            security: world.security,
            allocations: SliceRepr::empty(),
        };
        adapter.bind(executable, &info, &buffers).expect("bound");
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation(),
            model: model_handle,
            workspace: pair.workspace,
            slot: 0,
            reserved: 0,
        };
        adapter
            .bind_model(executable, &seat)
            .expect("bound to the model");
        let (program, weights) = {
            let backend = executor::backend();
            let load = backend.residents().models[&model_handle.0.raw];
            let row = &backend.residents().loads[&load];
            (row.hybrid.clone(), Arc::clone(&row.weights))
        };
        Real {
            adapter,
            device,
            executable,
            seat,
            program,
            weights,
            model,
        }
    }

    impl Real {
        fn seat(&self, slot: u32) -> SeatContextRepr {
            SeatContextRepr { slot, ..self.seat }
        }

        fn hybrid(&self) -> &Arc<HybridProgram> {
            self.program.as_ref().expect("a hybrid program")
        }

        fn text(&self, tokens: &[u32]) -> String {
            let bytes: Vec<u8> = tokens
                .iter()
                .flat_map(|token| self.model.token_bytes(*token).expect("a token's bytes"))
                .collect();
            String::from_utf8_lossy(&bytes).into_owned()
        }
    }

    /// **Two seats through the words, every row the engine's solo bits**, then one seat alone for
    /// the words' single-stream speed.
    #[allow(clippy::too_many_lines)]
    fn serve_two_seats(file: (&str, &str), answer: usize) {
        let _lock = host::plugin_lock();
        host::reset();
        let positions = 2048;
        let mut real = open(file, 2, positions);
        let vocabulary = real.hybrid().widths.vocabulary;
        // the end of a turn and of text, by their spellings
        let stops: Vec<u32> = (0..vocabulary as u32)
            .filter(|token| {
                real.model
                    .token_spelling(*token)
                    .is_ok_and(|spelling| spelling == "<|im_end|>" || spelling == "<|endoftext|>")
            })
            .collect();
        assert!(!stops.is_empty(), "the turn's end is a token");
        let [long, short] = prompts();
        let prompts = [encode(&real.model, &long), encode(&real.model, &short)];
        assert!(prompts[0].len() >= 500, "{} tokens", prompts[0].len());
        // the engine alone: each seat's own rows, computed as the words' tokens come
        let mut solo: Vec<_> = (0..2)
            .map(|_| real.hybrid().seat(positions as usize).expect("a seat"))
            .collect();
        let mut row = vec![0.0_f32; vocabulary];
        // a prompt token is read by the load's prompt product (the integer one by default since
        // 7ef3d76c0), a decode token by the exact one, as the words read them
        let prompt_compute = real.hybrid().prompt_compute;
        let program = Arc::clone(real.hybrid());
        let mut engine_row =
            |seat: usize, tokens: &[u32], first: usize, compute: Compute| -> Vec<f32> {
                program
                    .step_with(
                        StepOptions {
                            compute,
                            ..StepOptions::configured()
                        },
                        &real.weights,
                        &mut solo[seat],
                        tokens,
                        first,
                        Some(&mut row),
                        &mut |_, _, _| {},
                    )
                    .expect("the engine's step");
                row.clone()
            };
        for slot in 0..2 {
            real.adapter
                .reserve_seat(&real.seat(slot), positions)
                .expect("reserved");
        }
        // interleaved prompt chunks: the long prompt's first 256 tokens beside the whole short one,
        // then its rest
        let started = Instant::now();
        let mut rows = vec![vec![0.0_f32; vocabulary]; 1];
        let chunks = [
            PrefillChunkInput {
                slot: 0,
                decides: false,
                decode_row: false,
                first_position: 0,
                tokens: &prompts[0][..256],
                prompt_end: prompts[0][..256].len() as u64,
            },
            PrefillChunkInput {
                slot: 1,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: &prompts[1],
                prompt_end: prompts[1].len() as u64,
            },
        ];
        {
            let mut destinations: Vec<&mut [f32]> =
                rows.iter_mut().map(Vec::as_mut_slice).collect();
            real.adapter
                .prefill_rows(real.executable, &real.seat(0), &chunks, &mut destinations)
                .expect("two seats' first chunks");
        }
        let short_row = rows[0].clone();
        let chunks = [PrefillChunkInput {
            slot: 0,
            decides: true,
            decode_row: false,
            first_position: 256,
            tokens: &prompts[0][256..],
            prompt_end: 256 + prompts[0][256..].len() as u64,
        }];
        {
            let mut destinations: Vec<&mut [f32]> =
                rows.iter_mut().map(Vec::as_mut_slice).collect();
            real.adapter
                .prefill_rows(real.executable, &real.seat(0), &chunks, &mut destinations)
                .expect("the long prompt's rest");
        }
        let prefill = started.elapsed().as_secs_f64();
        let prompt_tokens = prompts[0].len() + prompts[1].len();
        assert!(
            same_bits(&rows[0], &engine_row(0, &prompts[0], 0, prompt_compute)),
            "the long prompt's row"
        );
        assert!(
            same_bits(&short_row, &engine_row(1, &prompts[1], 0, prompt_compute)),
            "the short prompt's row"
        );
        let mut next = [argmax(&rows[0]), argmax(&short_row)];
        let mut answers: [Vec<u32>; 2] = [vec![next[0]], vec![next[1]]];
        let mut live = [!stops.contains(&next[0]), !stops.contains(&next[1])];
        let mut decode = 0.0;
        let mut decoded = 0;
        for _ in 1..answer {
            let slots: Vec<usize> = (0..2).filter(|seat| live[*seat]).collect();
            if slots.is_empty() {
                break;
            }
            let steps: Vec<BatchedStepRepr> = slots
                .iter()
                .map(|seat| BatchedStepRepr {
                    struct_size: std::mem::size_of::<BatchedStepRepr>(),
                    slot: *seat as u32,
                    token: next[*seat],
                    position: (prompts[*seat].len() + answers[*seat].len() - 1) as u64,
                })
                .collect();
            let mut rows = vec![vec![0.0_f32; vocabulary]; steps.len()];
            let mut presence = vec![0_u8; steps.len()];
            let started = Instant::now();
            {
                let mut destinations: Vec<&mut [f32]> =
                    rows.iter_mut().map(Vec::as_mut_slice).collect();
                real.adapter
                    .step_rows(
                        real.executable,
                        &real.seat(0),
                        &steps,
                        &mut destinations,
                        &mut presence,
                    )
                    .expect("a batched decode");
            }
            decode += started.elapsed().as_secs_f64();
            decoded += steps.len();
            for ((seat, step), row) in slots.iter().zip(&steps).zip(&rows) {
                let alone =
                    engine_row(*seat, &[step.token], step.position as usize, Compute::Exact);
                assert!(
                    same_bits(row, &alone),
                    "seat {seat} at {}: the batched row is not the solo row",
                    step.position
                );
                next[*seat] = argmax(row);
                answers[*seat].push(next[*seat]);
                live[*seat] = !stops.contains(&next[*seat]);
            }
        }
        println!(
            "qwen35-cpu-words {} prompts={}+{} tokens prefill={:.1} tok/s (two seats, two \
             prefill_rows calls) batched-decode={:.1} tok/s over {} rows (two seats a step while \
             both run)",
            file.1,
            prompts[0].len(),
            prompts[1].len(),
            prompt_tokens as f64 / prefill,
            decoded as f64 / decode,
            decoded,
        );
        for (seat, answer) in answers.iter().enumerate() {
            println!(
                "--- seat {seat}: {} tokens ---\n{}\n",
                answer.len(),
                real.text(answer)
            );
        }
        // one seat alone: the words' single-stream decode
        real.adapter.release_seat(&real.seat(1)).expect("released");
        real.adapter
            .truncate_seat(&real.seat(0), 0)
            .expect("cut to nothing");
        let started = Instant::now();
        let mut rows = vec![vec![0.0_f32; vocabulary]; 1];
        let chunks = [PrefillChunkInput {
            slot: 0,
            decides: true,
            decode_row: false,
            first_position: 0,
            tokens: &prompts[0],
            prompt_end: prompts[0].len() as u64,
        }];
        {
            let mut destinations: Vec<&mut [f32]> =
                rows.iter_mut().map(Vec::as_mut_slice).collect();
            real.adapter
                .prefill_rows(real.executable, &real.seat(0), &chunks, &mut destinations)
                .expect("the long prompt alone");
        }
        let alone_prefill = started.elapsed().as_secs_f64();
        let mut token = argmax(&rows[0]);
        assert_eq!(token, answers[0][0], "the same first token alone");
        let steps_alone = 64.min(answers[0].len() - 1);
        let started = Instant::now();
        for index in 0..steps_alone {
            let step = BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot: 0,
                token,
                position: (prompts[0].len() + index) as u64,
            };
            let mut presence = [0_u8; 1];
            real.adapter
                .step_rows(
                    real.executable,
                    &real.seat(0),
                    &[step],
                    &mut [&mut rows[0][..]],
                    &mut presence,
                )
                .expect("a step alone");
            token = argmax(&rows[0]);
            assert_eq!(token, answers[0][index + 1], "the same greedy tokens alone");
        }
        println!(
            "qwen35-cpu-words {} one seat: prefill={:.1} tok/s ({} tokens) decode={:.1} tok/s ({} \
             steps)",
            file.1,
            prompts[0].len() as f64 / alone_prefill,
            prompts[0].len(),
            steps_alone as f64 / started.elapsed().as_secs_f64(),
            steps_alone,
        );
        drop(real);
        host::reset();
    }

    /// **Qwen3.5-0.8B served through the words**, two seats, 300-token answers.
    #[test]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B); release build"]
    fn qwen35_0_8b_serves_two_seats_through_the_words() {
        serve_two_seats(SMALL, 300);
    }

    /// **Qwen3.5-4B served through the words**, two seats, 300-token answers.
    #[test]
    #[ignore = "reads Qwen3.5-4B (TENTA_QWEN35_4B); release build"]
    fn qwen35_4b_serves_two_seats_through_the_words() {
        serve_two_seats(LARGE, 300);
    }

    /// **Qwen3.5-0.8B under one budget through the words** (ABI 50, the memory plan's A8 and A15):
    /// the planning word under `pool-accounting` answers the id-bound tables alone at one id and at
    /// 1,024 (no seat priced: every seat a record of `P`, C2.2), and without it ABI 14's figure;
    /// a `POOL_ONE_BUDGET` load of 32 ids under `P` of two seats and a half reserves the id tables at
    /// its begin, echoes the role in its
    /// effective plan, acquires two seats and answers the third with the exhausted `kv-blocks` pool
    /// and nothing taken; and a prompt on a record's seat answers the plain pool's row bit for bit.
    #[test]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B); release build"]
    #[allow(clippy::too_many_lines)]
    fn qwen35_0_8b_a_one_budget_workspace_draws_its_seats_from_p() {
        use crate::hybrid_load_tests::snapshot_repr;
        use tenta_device::plugin::repr::{
            PrecisionRoleRepr as Role, SeatAcquireRepr, precision_role as role,
        };
        let _lock = host::plugin_lock();
        host::reset();
        let positions = 2048;
        let accounting = [Role::request(
            role::POOL_ACCOUNTING,
            Role::REQUIRED,
            Role::NATIVE,
            [1, 0, 0, 0],
        )];
        let [_, short] = prompts();
        // the plain pool: the row, the seat's charge and the planning words
        let mut plain = open(SMALL, 2, positions);
        let prompt = encode(&plain.model, &short);
        let vocabulary = plain.hybrid().widths.vocabulary;
        let prefill = |real: &mut Real, slot: u32| -> Vec<f32> {
            real.adapter
                .reserve_seat(&real.seat(slot), positions)
                .expect("reserved");
            let mut row = vec![0.0_f32; vocabulary];
            let chunks = [PrefillChunkInput {
                slot,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: &prompt,
                prompt_end: prompt.len() as u64,
            }];
            {
                let mut destinations: Vec<&mut [f32]> = vec![row.as_mut_slice()];
                real.adapter
                    .prefill_rows(real.executable, &real.seat(0), &chunks, &mut destinations)
                    .expect("the prompt");
            }
            row
        };
        let plain_row = prefill(&mut plain, 0);
        let reserve = {
            let backend = executor::backend();
            let load = backend.residents().models[&plain.seat.model.0.raw];
            crate::hybrid_resident::seat_charges(&backend.residents().loads[&load])
                .expect("a seat's charge")
                .0
        };
        let shape = snapshot_repr(&plain.model.snapshot().expect("a snapshot")).shape;
        let planned = |real: &mut Real, ids: u64, plan: &[Role]| {
            real.adapter
                .plan_working_set(real.device, &shape, None, None, ids, positions, plan)
                .expect("a planned working set")
        };
        let one = planned(&mut plain, 1, &accounting);
        let many = planned(&mut plain, 1024, &accounting);
        let tables = |ids: u64| {
            crate::hybrid_resident::id_tables(ids, crate::placement::page_bytes())
                .expect("the id tables")
        };
        assert_eq!(
            (one.bytes, many.bytes),
            (tables(1), tables(1024)),
            "the id-bound tables, no seat (C2.2)"
        );
        assert!(one.bytes < reserve, "no seat priced");
        assert_eq!(one.host_held_bytes, 0);
        let abi14 = plain
            .adapter
            .working_set(plain.device, &shape, 1, positions, 256)
            .expect("ABI 14's working set");
        // a plan cannot be empty: the other accounting is a plan without the role
        let native = [Role::request(
            role::PROMPT_ACTIVATION,
            Role::PREFERRED,
            Role::NATIVE,
            [0; 4],
        )];
        assert_eq!(planned(&mut plain, 1, &native), abi14);
        assert_eq!(
            planned(&mut plain, 1024, &native).bytes,
            1024 * abi14.bytes,
            "the other accounting keeps its slope"
        );
        drop(plain);
        host::reset();
        // one budget: 32 ids, `P` two seats and a half, every seat a record (C2.2)
        let mut budgeted = open_with(
            SMALL,
            32,
            positions,
            (
                WorkspacePolicyRepr::POOL_ONE_BUDGET,
                2 * reserve + reserve / 2,
            ),
            &accounting,
        );
        {
            let backend = executor::backend();
            let load = backend.residents().models[&budgeted.seat.model.0.raw];
            assert_eq!(
                backend.residents().loads[&load].workspace_reserved,
                tables(32),
                "the begin reserves the id tables, no seat"
            );
        }
        let mut effective =
            vec![Role::UNWRITTEN; tenta_device::plugin::repr::PRECISION_PLAN_MAX_ROLES];
        let written = budgeted
            .adapter
            .get_precision_plan(&budgeted.seat(0), &mut effective)
            .expect("the effective plan");
        assert!(
            effective[..written as usize].iter().any(
                |entry| entry.role == role::POOL_ACCOUNTING && entry.parameters == [1, 0, 0, 0]
            ),
            "the role's echo"
        );
        let workspace = budgeted.seat(0);
        for expected in 0..2 {
            let taken = budgeted
                .adapter
                .acquire_seat(&workspace)
                .expect("acquire_seat");
            assert_eq!(
                (taken.seat, taken.exhausted),
                (expected, SeatAcquireRepr::EXHAUSTED_NONE)
            );
        }
        let held = || {
            let backend = executor::backend();
            let load = backend.residents().models[&workspace.model.0.raw];
            let row = &backend.residents().loads[&load];
            (
                row.workspace_reserved,
                row.workspace_backed,
                backend.memory_reserved(),
            )
        };
        let before = held();
        let refused = budgeted
            .adapter
            .acquire_seat(&workspace)
            .expect("acquire_seat");
        assert_eq!(
            (refused.seat, refused.exhausted),
            (SeatAcquireRepr::NO_SEAT, SeatAcquireRepr::EXHAUSTED_BLOCKS)
        );
        assert_eq!(held(), before, "nothing taken");
        let supply = budgeted
            .adapter
            .get_seat_supply(&workspace)
            .expect("get_seat_supply");
        assert_eq!((supply.free_seats, supply.id_bound), (0, 32));
        let row = prefill(&mut budgeted, 1);
        assert!(
            same_bits(&row, &plain_row),
            "a record's seat answers the plain pool's row"
        );
        println!(
            "qwen35-cpu-one-budget seat_record={reserve} p={} working_set={} ids=32 live=2",
            2 * reserve + reserve / 2,
            one.bytes
        );
        drop(budgeted);
        host::reset();
    }

    /// **What the ledger backs of made seats, the process has written** (the real Qwen3.5-0.8B, four seats of a
    /// 262,144-position window, a short prompt on each): a seat's 3.3 GB of buffers are filled when the seat is made,
    /// not as its positions land, so the process's resident memory rises by at least what the ledger backs
    /// (2026-11-19 on the GB10: backed 13,813,121,024 B, resident risen 14,001,111,040 B). The placement report (the
    /// first reading less what the ledger holds) therefore never falls below the live room through the backend's own
    /// holdings, and an admission needs no second bound.
    ///
    /// **Mutation caught:** a seat's cache made as a zeroed allocation the kernel faults in as positions are written.
    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B) and makes 13 GB of seats; release build"]
    fn qwen35_0_8b_what_the_ledger_backs_of_made_seats_is_written() {
        let _lock = host::plugin_lock();
        host::reset();
        let resident = || crate::placement::resident_bytes().expect("/proc/self/statm");
        let (seats, positions) = (4_u32, 262_144_u64);
        let before = (executor::backend().backed_memory(), resident());
        let mut real = open(SMALL, seats, positions);
        let loaded = (executor::backend().backed_memory(), resident());
        let [_, short] = prompts();
        let prompt = encode(&real.model, &short);
        let vocabulary = real.hybrid().widths.vocabulary;
        for slot in 0..seats {
            real.adapter
                .reserve_seat(&real.seat(slot), positions)
                .expect("reserved");
            let mut row = vec![0.0_f32; vocabulary];
            let chunks = [PrefillChunkInput {
                slot,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: &prompt,
                prompt_end: prompt.len() as u64,
            }];
            let mut destinations: Vec<&mut [f32]> = vec![row.as_mut_slice()];
            real.adapter
                .prefill_rows(real.executable, &real.seat(0), &chunks, &mut destinations)
                .expect("the prompt");
        }
        let served = (executor::backend().backed_memory(), resident());
        let seat = {
            let backend = executor::backend();
            let load = backend.residents().models[&real.seat.model.0.raw];
            crate::hybrid_resident::seat_charges(&backend.residents().loads[&load])
                .expect("a seat's charge")
        };
        let backed = served.0 - before.0;
        let touched = served.1.saturating_sub(before.1);
        eprintln!(
            "cpu backed_against_touched seats={seats} positions={positions} prompt_tokens={} seat_reserve={} \
             seat_backed={} ledger_backed_before={} after_load={} after_prompts={} resident_before={} after_load={} \
             after_prompts={} backed={backed} touched={touched} untouched={}",
            prompt.len(),
            seat.0,
            seat.1,
            before.0,
            loaded.0,
            served.0,
            before.1,
            loaded.1,
            served.1,
            backed.saturating_sub(touched)
        );
        assert!(
            touched >= backed,
            "the ledger backs {backed} bytes and the process has written only {touched}"
        );
        drop(real);
        host::reset();
    }

    /// **The memory contract's C6 on the real Qwen3.5-0.8B** (ABI 51): loaded through the words under one budget with 32 ids
    /// and `P` at one seat's record (the smallest its begin admits) and sealed, the CPU's ledger holds the model's charge (its
    /// weights arena and the vectors the seal copied out of the constants, page by page, the constants span given back: C1.1,
    /// C5) and the begin's id-bound tables, no seat
    /// (C2.2); the planning word under `pool-accounting` answers those tables as `code`, no pass scratch (a seat's working rows
    /// are its record's), no graphs, exchange or prepared tiles, nothing unattributed, and the parts add to the ledger within a
    /// page a part.
    ///
    /// **Mutation caught:** a part dropped or inflated, a begin that reserves the first seat, or a model charge past C1.1 (the
    /// constants span kept beside its copied vectors, or its charge not given back).
    #[test]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B); release build"]
    fn qwen35_0_8b_working_set_parts_are_what_its_ledger_holds_at_the_smallest_p() {
        use crate::hybrid_load_tests::snapshot_repr;
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        let _lock = host::plugin_lock();
        host::reset();
        let (ids, positions) = (32_u32, 4096_u64);
        let page = crate::placement::page_bytes();
        let accounting = [Role::request(
            role::POOL_ACCOUNTING,
            Role::REQUIRED,
            Role::NATIVE,
            [1, 0, 0, 0],
        )];
        let path = crate::hybrid_load_tests::model_path(SMALL.0, SMALL.1);
        let mut original = ModelAdmissionBody::prepare();
        assert!(AdmittedModel::admit(&mut original, &path), "admitted");
        let shape = snapshot_repr(
            &original
                .model()
                .expect("a model")
                .snapshot()
                .expect("a snapshot"),
        )
        .shape;
        let (widths, layers, attention) =
            crate::hybrid_resident::declared_shape(&shape).expect("a hybrid shape");
        let seat = crate::hybrid_resident::workspace_charge(
            &widths,
            layers,
            attention,
            positions as usize,
            1,
            page,
        )
        .expect("one seat's record");
        drop(original);
        let mut real = open_with(
            SMALL,
            ids,
            positions,
            (WorkspacePolicyRepr::POOL_ONE_BUDGET, seat),
            &accounting,
        );
        let planned = real
            .adapter
            .plan_working_set(
                real.device,
                &shape,
                None,
                None,
                u64::from(ids),
                positions,
                &accounting,
            )
            .expect("a planned working set");
        let (weights, held, backed) = {
            let backend = executor::backend();
            let load = backend.residents().models[&real.seat.model.0.raw];
            let row = &backend.residents().loads[&load];
            let charge = |bytes: u64| crate::memory_budget::charge(bytes, page).expect("a charge");
            let span = |ordinal: u32| {
                row.manifest
                    .spans
                    .iter()
                    .find(|span| span.ordinal == ordinal)
                    .expect("a span")
                    .length
            };
            let copied = row.hybrid.as_ref().expect("a hybrid").copied_bytes();
            println!(
                "tenta-cpu Qwen3.5-0.8B model_reserved={} model_backed={} bookkeeping_promise={} workspace_reserved={} \
                 weights_span={} constants_span={} copied={copied}",
                row.model_reserved,
                row.model_backed,
                row.model_reserved - row.model_backed,
                row.workspace_reserved,
                span(0),
                span(1)
            );
            // the constants are held once: the seal copied the vectors out of the span and gave the span back
            assert!(span(1) > 0);
            assert_eq!(
                (row.constants.capacity(), row.constant_written_capacity()),
                (0, 0),
                "the constants span is given back at the seal"
            );
            // what the ledger holds: the model's backing (the begin's bookkeeping promise past it is never backed) and the
            // workspace's charge (the id-bound tables, which the begin reserves and allocates beside the load)
            (
                charge(span(0)) + charge(copied),
                row.model_backed + row.workspace_reserved,
                row.workspace_backed,
            )
        };
        assert_eq!(backed, 0, "no seat made at the seal (C2.2)");
        crate::working_set_parts_tests::hold_the_parts_to_the_ledger(
            "Qwen3.5-0.8B",
            weights,
            &planned,
            crate::working_set_parts_tests::Named {
                code: crate::hybrid_resident::id_tables(u64::from(ids), page).expect("the tables"),
                ..crate::working_set_parts_tests::Named::default()
            },
            held,
        );
        drop(real);
        host::reset();
    }

    /// **Qwen3.5-0.8B and Bielik 7B through their real begins share the CPU's one budget** (ABI 50,
    /// the memory plan's A12): two loads, each on its own registration of the one backend (as the host
    /// loads every model on its own source row) and each joined to the device's budget at its begin under
    /// the same `P`, hold accounts of one budget; the dense decoder's seats are ids at `acquire_seat`, its
    /// promises held ahead, its prompts made from those holds, and a seat released to nothing (the dense
    /// clear) gives its record back while the hybrid's load holds its own.
    #[test]
    #[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B) and Bielik 7B (TENTA_BIELIK_7B); release build"]
    #[allow(clippy::too_many_lines)]
    fn qwen35_0_8b_and_bielik_7b_share_the_one_budget_through_their_real_begins() {
        use tenta_device::plugin::repr::{
            PrecisionRoleRepr as Role, SeatAcquireRepr, precision_role as role,
        };
        let _lock = host::plugin_lock();
        host::reset();
        let accounting = [Role::request(
            role::POOL_ACCOUNTING,
            Role::REQUIRED,
            Role::NATIVE,
            [1, 0, 0, 0],
        )];
        let p = 6_u64 << 30;
        let pool = (WorkspacePolicyRepr::POOL_ONE_BUDGET, p);
        let hybrid = open_with(SMALL, 8, 2048, pool, &accounting);
        let mut dense = open_with(
            ("TENTA_BIELIK_7B", "bielik-7b-Q4_K_M.gguf"),
            8,
            512,
            pool,
            &accounting,
        );
        assert!(dense.program.is_none(), "the dense decoder");
        let figures = |real: &Real| {
            let backend = executor::backend();
            let load = backend.residents().models[&real.seat.model.0.raw];
            let row = &backend.residents().loads[&load];
            let account = row.budget_account.as_ref().expect("joined at the begin");
            (
                account.own_mapped() + super::seat_unbacked(row),
                account.held_ahead(),
                account.shared(),
                account.p(),
                row.dense_seats.iter().filter(|seat| seat.is_some()).count(),
            )
        };
        let page = crate::placement::page_bytes();
        assert_eq!(figures(&hybrid).3, p / page * page);
        assert!(
            figures(&hybrid).2 && figures(&dense).2,
            "one budget, shared"
        );
        let (reserve, vocabulary) = {
            let backend = executor::backend();
            let load = backend.residents().models[&dense.seat.model.0.raw];
            let row = &backend.residents().loads[&load];
            (
                crate::dense_resident::seat_charges(row)
                    .expect("a dense seat's charge")
                    .0,
                usize::try_from(row.snapshot.shape.vocabulary).expect("a vocabulary"),
            )
        };
        // the dense decoder's seats: ids alone, promises held ahead, prompts made from the holds
        for expected in 0..2 {
            let taken = dense
                .adapter
                .acquire_seat(&dense.seat(0))
                .expect("acquire_seat");
            assert_eq!(
                (taken.seat, taken.exhausted),
                (expected, SeatAcquireRepr::EXHAUSTED_NONE)
            );
        }
        assert_eq!(figures(&dense).4, 0, "ids alone");
        for slot in 0..2 {
            dense
                .adapter
                .reserve_seat(&dense.seat(slot), 512)
                .expect("a promise");
        }
        assert_eq!(
            figures(&dense).1,
            2 * reserve,
            "two records held ahead, the first seat one (C2.2)"
        );
        let prompt = encode(&dense.model, "Name three rivers of Poland.");
        for slot in 0..2 {
            let mut row = vec![0.0_f32; vocabulary];
            let chunks = [PrefillChunkInput {
                slot,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: &prompt,
                prompt_end: prompt.len() as u64,
            }];
            {
                let mut destinations: Vec<&mut [f32]> = vec![row.as_mut_slice()];
                dense
                    .adapter
                    .prefill_rows(dense.executable, &dense.seat(0), &chunks, &mut destinations)
                    .expect("a prompt");
            }
            assert!(row.iter().all(|value| value.is_finite()));
        }
        assert_eq!(figures(&dense).4, 2);
        assert_eq!((figures(&dense).0, figures(&dense).1), (2 * reserve, 0));
        // the dense clear: a seat released to nothing gives its record back, its id kept
        dense
            .adapter
            .release_seat(&dense.seat(1))
            .expect("released");
        assert_eq!((figures(&dense).0, figures(&dense).4), (reserve, 1));
        // the hybrid's load holds its own account of the same budget
        assert_eq!(figures(&hybrid).0, 0);
        println!(
            "cpu-one-device-real p={p} dense_record={reserve} accounts=2 shared=true dense_made=1"
        );
        drop(dense);
        drop(hybrid);
        host::reset();
    }
}

/// **A hybrid seat costs memory only while it is acquired** (ABI 41 group 38, ADR-0067 step 3): the
/// lowest free id is taken, an exhausted id range is named, a retired seat gives its charge back to
/// the ledger and its id to the next acquire, a retire of a seat nobody holds is `INVALID` and of a
/// seat holding positions `BUSY`, and a seat no word acquired is acquired by its first step with the
/// engine's solo bits.
#[test]
fn hybrid_seats_are_acquired_on_demand_and_retire_with_their_memory() {
    use tenta_device::plugin::repr::{SeatAcquireRepr, SeatSupplyRepr};
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    // the installed seats are provisioned; make the load lazy as a seal leaves it: no seat
    // allocated, one seat's reservation held by the begin
    let (reserve, backed) = {
        let mut held = executor::backend();
        let load = held.residents().models[&served.model.0.raw];
        let row = held.residents().loads.get(&load).expect("the load");
        let (reserve, backed) = crate::hybrid_resident::seat_charges(row).expect("a seat's charge");
        held.reserve_memory(crate::memory_budget::ChargeClass::Fixed, reserve)
            .expect("the begin's reservation");
        let row = held.residents_mut().loads.get_mut(&load).expect("the load");
        row.acquired.fill(false);
        row.hybrid_seats.iter_mut().for_each(|seat| *seat = None);
        row.records = crate::seat_lifecycle::seat_records(row.acquired.len());
        row.workspace_reserved = reserve;
        row.workspace_backed = 0;
        (reserve, backed)
    };
    let api = served.tables.seat_lifecycle.table;
    let template = served.seat(0);
    let seat = |slot: u32| SeatContextRepr { slot, ..template };
    let model_raw = served.model.0.raw;
    let acquire = || -> SeatAcquireRepr {
        answered(SeatAcquireRepr::UNWRITTEN, |out| {
            (api.acquire_seat.unwrap())(&seat(0), out)
        })
        .expect("acquire_seat answers OK")
    };
    let supply = || -> SeatSupplyRepr {
        answered(SeatSupplyRepr::UNWRITTEN, |out| {
            (api.get_seat_supply.unwrap())(&seat(0), out)
        })
        .expect("get_seat_supply answers OK")
    };
    let figures = || {
        let held = executor::backend();
        let load = held.residents().models[&model_raw];
        let row = &held.residents().loads[&load];
        (
            row.workspace_reserved,
            row.workspace_backed,
            held.memory_reserved(),
        )
    };
    let before = supply();
    assert_eq!(
        (before.free_seats, before.id_bound),
        (u64::from(SEATS), u64::from(SEATS))
    );
    assert_eq!(before.seat_acquire_bytes, reserve);
    for expected in 0..SEATS {
        let taken = acquire();
        assert_eq!(
            (taken.seat, taken.exhausted),
            (expected, SeatAcquireRepr::EXHAUSTED_NONE)
        );
    }
    let full = acquire();
    assert_eq!(
        (full.seat, full.exhausted),
        (
            SeatAcquireRepr::NO_SEAT,
            SeatAcquireRepr::EXHAUSTED_SEAT_IDS
        )
    );
    assert_eq!(figures().0, u64::from(SEATS) * reserve);
    assert_eq!(figures().1, u64::from(SEATS) * backed);
    let ledger_full = figures().2;
    // give seat 2 back: its id is the next one taken, its charge left the ledger
    assert_eq!((api.retire_seat.unwrap())(&seat(2)), Status::OK);
    assert_eq!((api.retire_seat.unwrap())(&seat(2)), Status::INVALID);
    assert_eq!(figures().1, u64::from(SEATS - 1) * backed);
    assert_eq!(figures().2, ledger_full - reserve);
    assert_eq!(acquire().seat, 2);
    // a seat holding positions is not given back
    let row = served.execute(1, 0, &prompts[0]).expect("a prompt");
    assert!(
        same_bits(&row, &solo[0][0]),
        "the acquired seat answers the engine's bits"
    );
    assert_eq!((api.retire_seat.unwrap())(&seat(1)), Status::BUSY);
    served.truncate(1, 0).expect("cut to nothing");
    // every seat back: the last one keeps the begin's reservation
    for slot in 0..SEATS {
        assert_eq!(
            (api.retire_seat.unwrap())(&seat(slot)),
            Status::OK,
            "seat {slot}"
        );
    }
    assert_eq!((figures().0, figures().1), (reserve, 0));
    assert_eq!(supply().free_seats, u64::from(SEATS));
    // a seat no word acquired is acquired by its first step
    let row = served
        .execute(3, 0, &prompts[0])
        .expect("an implicit acquire");
    assert!(
        same_bits(&row, &solo[0][0]),
        "an implicitly acquired seat answers the engine's bits"
    );
    assert_eq!(figures().1, backed);
    host::reset();
}

/// **A greedy word answers the pick of the row the ordinary word answers** (ABI 32 group 33): two
/// seats prefilled and decoded with one entry flagged `1` (its record is `GreedyPickRepr::of_row`
/// of the solo row) and the other flagged `0` (its row is the solo row, bit for bit).
#[test]
fn greedy_words_answer_the_pick_of_the_ordinary_row() {
    use tenta_device::plugin::repr::GreedyPickRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts[1..3], &continuations[1..3]);
    let served = Served::open();
    for slot in 1..=2 {
        served.reserve(slot, WINDOW as u64).expect("reserved");
    }
    let api = served.tables.greedy_rows.table;
    // prefill: seat 1's chunk answers its pick, seat 2's its row
    let reprs: Vec<_> = [(1_u32, &prompts[1]), (2, &prompts[2])]
        .iter()
        .map(|(slot, tokens)| {
            PrefillChunkInput {
                slot: *slot,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens,
                prompt_end: tokens.len() as u64,
            }
            .repr()
        })
        .collect();
    let picks = [1_u8, 0];
    let mut row = vec![0.0_f32; TINY.vocabulary];
    let mut records = [GreedyPickRepr::default()];
    let written = {
        let destinations = [MutSliceRepr::of(&mut row)];
        answered(0, |out| {
            (api.prefill_greedy.unwrap())(
                served.executable,
                &served.seat(0),
                SliceRepr::of(&reprs),
                SliceRepr::of(&picks),
                SliceRepr::of(&destinations),
                MutSliceRepr::of(&mut records),
                out,
            )
        })
        .expect("prefill_greedy")
    };
    assert_eq!(written, 2);
    assert_eq!(
        records[0],
        GreedyPickRepr::of_row(&solo[0][0]),
        "the prompt's pick"
    );
    assert!(same_bits(&row, &solo[1][0]), "the unflagged chunk's row");
    // decode: seat 1 flagged 0 (a row), seat 2 flagged 1 (a pick)
    for step in 0..2 {
        let steps: Vec<BatchedStepRepr> = [(1_u32, 0), (2, 1)]
            .iter()
            .map(|(slot, index)| BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot: *slot,
                token: continuations[*index + 1][step],
                position: (prompts[*index + 1].len() + step) as u64,
            })
            .collect();
        let picks = [0_u8, 1];
        let mut row = vec![0.0_f32; TINY.vocabulary];
        let mut records = [GreedyPickRepr::default()];
        let mut presence = [0_u8; 2];
        let written = {
            let destinations = [MutSliceRepr::of(&mut row)];
            answered(0, |out| {
                (api.step_greedy.unwrap())(
                    served.executable,
                    &served.seat(0),
                    SliceRepr::of(&steps),
                    SliceRepr::of(&picks),
                    SliceRepr::of(&destinations),
                    MutSliceRepr::of(&mut records),
                    MutSliceRepr::of(&mut presence),
                    out,
                )
            })
            .expect("step_greedy")
        };
        assert_eq!(written, 2);
        assert_eq!(presence, [1, 1]);
        assert!(
            same_bits(&row, &solo[0][step + 1]),
            "step {step}: the unflagged row"
        );
        assert_eq!(
            records[0],
            GreedyPickRepr::of_row(&solo[1][step + 1]),
            "step {step}: the pick"
        );
    }
    host::reset();
}

/// **A published prefix above a freed extent answers the cold bits after the compaction moved its seat** (ADR-0069
/// step 4, `RelocationRule::RenumberBelow`): on extents of 32 blocks a plane, seat 0 holds blocks 0..20 and seat 1 the
/// next grain, 32..52, in the second extent; seat 1 writes 256 positions and publishes them; seat 0 retired gives its
/// record back and the give-back moves seat 1's blocks to 0..20 and gives the second extent back. The handle names no
/// block: a CPU publish (`hybrid_words::publish`) is a host copy of the seat's cells and state (`snapshot_of`), and the
/// table holds no prefix handle, so the table renames nothing (`take_renamed` is empty) and the moves are the rows'
/// alone. A dense CPU seat publishes nothing at all (`publish_prefix`, `attach_prefix`, `park_prefix` answer `0` before
/// reading the word on a seat that is not hybrid), and the CPU declares neither group 30, 43 nor 44, so no word of the
/// CPU names a block across a compaction. The hit attached to seat 2 and the moved publisher each answer the solo
/// run's rows for the rest of the prompt and the decodes, bit for bit.
///
/// **Mutation caught:** a compaction that renumbers a row without copying its cells (the publisher's rest differs), or
/// a give-back that leaves the second extent backed.
#[test]
#[allow(clippy::too_many_lines)]
fn a_published_prefix_above_a_freed_extent_answers_the_cold_bits_after_the_compaction() {
    use tenta_device::plugin::repr::{PrefixHoldingRepr, PrefixShareRepr};
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts[..1], &continuations[..1]);
    // extents of one grain: the 20-block windows of the test model span two extents with two seats
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let served = Served::open();
    drop(plane);
    let model = served.model.0.raw;
    {
        let mut held = executor::backend();
        let load = held.residents().models[&model];
        let row = held.residents_mut().loads.get_mut(&load).expect("the load");
        row.acquired.fill(false);
        row.hybrid_seats.iter_mut().for_each(|seat| *seat = None);
        row.records = crate::seat_lifecycle::seat_records(row.acquired.len());
    }
    // the pool's backed extents, its extent's blocks and seat `slot`'s blocks (its row read again, as its next pass
    // reads it); the table's renames taken
    let figures = |slot: usize| {
        let mut held = executor::backend();
        let load = held.residents().models[&model];
        let row = held.residents_mut().loads.get_mut(&load).expect("the load");
        if let Some(seat) = row.hybrid_seats[slot].as_mut() {
            seat.kv.refresh().expect("the row read again");
        }
        let pool = row.kv_pool.as_ref().expect("a pool");
        let renamed = pool
            .with_pool(|pool| pool.table.take_renamed())
            .expect("a table");
        (
            pool.backed_extents(),
            pool.extent_blocks(),
            row.hybrid_seats[slot]
                .as_ref()
                .map(|seat| seat.kv.blocks().to_vec()),
            renamed,
        )
    };
    let snapshots = served.tables.recurrent_snapshots.table;
    let sharing = served.tables.cache_sharing.table;
    status((snapshots.set_snapshot_budget.unwrap())(
        &served.seat(0),
        64 << 20,
    ))
    .expect("a budget");
    let share = |slot: u32| PrefixShareRepr {
        struct_size: std::mem::size_of::<PrefixShareRepr>(),
        security: served.world.security,
        device_incarnation: served.device.generation(),
        model: served.model,
        workspace: served.workspace,
        slot,
        scope: PrefixShareRepr::SCOPE_CONTEXT,
        handle: 7,
        positions: 256,
        owner_tenant: 1,
        owner_context: 5,
    };
    let window = (WINDOW as u32).div_ceil(16);
    for slot in 0..2 {
        served.reserve(slot, WINDOW as u64).expect("reserved");
    }
    served
        .prefill(&[(0, false, 0, &prompts[0][..16])])
        .expect("seat 0 written");
    served
        .prefill(&[(1, false, 0, &prompts[0][..256])])
        .expect("the publisher's 256 positions");
    let (extents, extent, publisher, _) = figures(1);
    assert_eq!(extent, 32, "an extent of one grain");
    let above = extent as u32..extent as u32 + window;
    assert_eq!(
        (extents, publisher),
        (2, Some(above.collect::<Vec<u32>>())),
        "the publisher in the second extent"
    );
    assert_eq!(
        answered(7_u32, |out| (sharing.publish_prefix.unwrap())(
            &share(1),
            out
        )),
        Ok(1)
    );
    // seat 0 retired: its record back, the publisher moved below and the second extent given back
    served.release(0).expect("released");
    assert_eq!(
        (served.tables.seat_lifecycle.table.retire_seat.unwrap())(&served.seat(0)),
        Status::OK
    );
    let (extents, _, publisher, renamed) = figures(1);
    assert_eq!(
        (extents, publisher),
        (1, Some((0..window).collect::<Vec<u32>>())),
        "the publisher renumbered into the first extent"
    );
    assert!(renamed.is_empty(), "no handle names a block: {renamed:?}");
    // the hit on seat 2 and the moved publisher: the cold rows, and the decodes after them
    served.reserve(2, WINDOW as u64).expect("reserved");
    assert_eq!(
        answered(7_u64, |out| (sharing.attach_prefix.unwrap())(
            &share(2),
            out
        )),
        Ok(256)
    );
    let holding = answered(PrefixHoldingRepr::UNWRITTEN, |out| {
        (sharing.get_prefix_holding.unwrap())(
            &PrefixShareRepr {
                positions: 0,
                ..share(2)
            },
            out,
        )
    })
    .expect("get_prefix_holding");
    assert_eq!(
        holding.handle_freeable, 0,
        "a host copy holds no pool block"
    );
    let hit = served
        .prefill(&[(2, true, 256, &prompts[0][256..])])
        .expect("the rest on the attached seat");
    let own_rest = served
        .prefill(&[(1, true, 256, &prompts[0][256..])])
        .expect("the rest on the moved publisher");
    assert!(
        same_bits(&hit[0], &solo[0][0]),
        "the hit's prompt row is the cold row"
    );
    assert!(
        same_bits(&own_rest[0], &solo[0][0]),
        "the moved publisher reads its cells where they went"
    );
    for (index, token) in continuations[0].iter().enumerate() {
        let rows = served
            .step(&[
                (1, *token, prompts[0].len() + index),
                (2, *token, prompts[0].len() + index),
            ])
            .expect("a decode of the publisher and the hit together");
        assert!(
            same_bits(&rows[0], &solo[0][index + 1]),
            "publisher step {index}"
        );
        assert!(same_bits(&rows[1], &solo[0][index + 1]), "hit step {index}");
    }
    host::reset();
}

/// **A published prefix is a hit that answers a cold run's bits** (ABI 26 group 28, ABI 27 group 29): the store is sized with no seat acquired, a prompt's first 256 positions
/// are published from one seat and attached to another, and the rest of the prompt and the decodes on the attached seat are the solo run's rows, bit for bit; the scope, the
/// positions, a live handle, a seat that holds positions and the budget each answer as the ABI says.
#[test]
fn a_published_prefix_attaches_and_answers_the_cold_bits() {
    use tenta_device::plugin::repr::{PrefixHoldingRepr, PrefixShareRepr, SnapshotStoreRepr};
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts[..1], &continuations[..1]);
    let served = Served::open();
    // the cold-first-burst lesson: the size queries need no seat of their own
    {
        let mut held = executor::backend();
        let load = held.residents().models[&served.model.0.raw];
        let row = held.residents_mut().loads.get_mut(&load).expect("the load");
        row.acquired.fill(false);
        row.hybrid_seats.iter_mut().for_each(|seat| *seat = None);
        row.records = crate::seat_lifecycle::seat_records(row.acquired.len());
    }
    let snapshots = served.tables.recurrent_snapshots.table;
    let sharing = served.tables.cache_sharing.table;
    let store = || -> SnapshotStoreRepr {
        answered(SnapshotStoreRepr::UNWRITTEN, |out| {
            (snapshots.get_snapshot_store.unwrap())(&served.seat(0), out)
        })
        .expect("get_snapshot_store")
    };
    assert_eq!(store().pages, 0, "the budget is off until the host sets it");
    status((snapshots.set_snapshot_budget.unwrap())(
        &served.seat(0),
        64 << 20,
    ))
    .expect("a budget");
    let shape = store();
    shape.admit().expect("an admissible answer");
    assert!(shape.pages >= 1 && shape.page_bytes > 0 && shape.held == 0);
    assert_eq!(shape.grid_positions, 256);
    assert_eq!(shape.residence, SnapshotStoreRepr::RESIDENCE_HOST);
    {
        let held = executor::backend();
        let load = held.residents().models[&served.model.0.raw];
        assert!(
            held.residents().loads[&load]
                .acquired
                .iter()
                .all(|live| !*live),
            "a size query acquired a seat"
        );
    }
    let share =
        |slot: u32, handle: u64, positions: u64, scope: u32, context: u64| PrefixShareRepr {
            struct_size: std::mem::size_of::<PrefixShareRepr>(),
            security: served.world.security,
            device_incarnation: served.device.generation(),
            model: served.model,
            workspace: served.workspace,
            slot,
            scope,
            handle,
            positions,
            owner_tenant: 1,
            owner_context: context,
        };
    served.reserve(1, WINDOW as u64).expect("reserved");
    served.reserve(2, WINDOW as u64).expect("reserved");
    // seat 1 writes 256 positions of the prompt, then publishes them
    served
        .prefill(&[(1, false, 0, &prompts[0][..256])])
        .expect("the first 256 positions");
    let publish = |word: &PrefixShareRepr| {
        answered(7_u32, |out| (sharing.publish_prefix.unwrap())(word, out))
    };
    let own = share(1, 7, 256, PrefixShareRepr::SCOPE_CONTEXT, 5);
    assert_eq!(publish(&own), Ok(1));
    assert_eq!(publish(&own), Err(Status::INVALID), "a live handle");
    assert_eq!(
        publish(&share(1, 8, 240, PrefixShareRepr::SCOPE_CONTEXT, 5)),
        Ok(0),
        "a seat standing elsewhere"
    );
    assert_eq!(store().held, 1);
    // attach to seat 2: the scope, the positions and a seat that holds something each refuse
    let attach =
        |word: &PrefixShareRepr| answered(7_u64, |out| (sharing.attach_prefix.unwrap())(word, out));
    assert_eq!(
        attach(&share(2, 7, 256, PrefixShareRepr::SCOPE_CONTEXT, 6)),
        Ok(0),
        "another context"
    );
    assert_eq!(
        attach(&share(2, 7, 240, PrefixShareRepr::SCOPE_CONTEXT, 5)),
        Ok(0),
        "other positions"
    );
    assert_eq!(
        attach(&share(2, 99, 256, PrefixShareRepr::SCOPE_CONTEXT, 5)),
        Ok(0),
        "an absent handle"
    );
    assert_eq!(
        attach(&share(1, 7, 256, PrefixShareRepr::SCOPE_CONTEXT, 5)),
        Err(Status::INVALID),
        "a seat that holds positions"
    );
    assert_eq!(
        attach(&share(2, 7, 256, PrefixShareRepr::SCOPE_CONTEXT, 5)),
        Ok(256)
    );
    // the rest of the prompt on the attached seat and on the publisher: the cold row, and the decodes after it
    let hit = served
        .prefill(&[(2, true, 256, &prompts[0][256..])])
        .expect("the rest on the attached seat");
    let own_rest = served
        .prefill(&[(1, true, 256, &prompts[0][256..])])
        .expect("the rest on the publisher");
    assert!(
        same_bits(&hit[0], &solo[0][0]),
        "the hit's prompt row is the cold row"
    );
    assert!(
        same_bits(&own_rest[0], &solo[0][0]),
        "the publisher is undisturbed"
    );
    for (index, token) in continuations[0].iter().enumerate() {
        let rows = served
            .step(&[
                (1, *token, prompts[0].len() + index),
                (2, *token, prompts[0].len() + index),
            ])
            .expect("a decode of the publisher and the hit together");
        assert!(
            same_bits(&rows[0], &solo[0][index + 1]),
            "publisher step {index}"
        );
        assert!(same_bits(&rows[1], &solo[0][index + 1]), "hit step {index}");
    }
    // holding, the budget and the drop
    let holding = answered(PrefixHoldingRepr::UNWRITTEN, |out| {
        (sharing.get_prefix_holding.unwrap())(
            &share(2, 7, 0, PrefixShareRepr::SCOPE_CONTEXT, 5),
            out,
        )
    })
    .expect("get_prefix_holding");
    assert_eq!(
        holding.handle_freeable, 0,
        "a host copy holds no pool block"
    );
    assert!(holding.seat_freeable > 0);
    assert_eq!(
        status((snapshots.set_snapshot_budget.unwrap())(&served.seat(0), 0)),
        Err(Status::BUSY),
        "the budget changes when none is held"
    );
    let dropped =
        |word: &PrefixShareRepr| answered(7_u32, |out| (sharing.drop_prefix.unwrap())(word, out));
    assert_eq!(
        dropped(&share(0, 7, 0, PrefixShareRepr::SCOPE_CONTEXT, 5)),
        Ok(1)
    );
    assert_eq!(
        dropped(&share(0, 7, 0, PrefixShareRepr::SCOPE_CONTEXT, 5)),
        Ok(0)
    );
    assert_eq!(store().held, 0);
    host::reset();
}

/// **Under one budget every live seat is a record of `P`, the first included; a published snapshot page
/// is not** (ABI 50, the memory plan's A15, the memory contract's C2.2): with `P` two seats and a half, a
/// first and a second seat
/// are acquired and a third answers the exhausted `kv-blocks` pool with nothing taken (the load's
/// reservation, its backing and the ledger unchanged); the supply says no more; a word naming a
/// seat `P` cannot hold is `BUSY` with nothing made; a retired seat's record comes back for the next
/// acquire; a page is published beside a full `P` (a host copy under the host's snapshot budget, as
/// on the Apple GPU) and neither its publication nor its drop moves the seats' room; every acquired
/// seat answers the engine's solo bits.
///
/// **Mutation caught:** the record check dropped from `acquire_seat` (the third seat is made), or a
/// page counted as a record (its publication beside a full `P` is a miss).
#[test]
#[allow(clippy::too_many_lines)]
fn under_one_budget_seats_are_records_of_p_and_snapshot_pages_are_not() {
    use tenta_device::plugin::repr::{
        PrefixShareRepr, SeatAcquireRepr, SeatSupplyRepr, WorkspacePolicyRepr,
    };
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    // a lazy one-budget load as a seal leaves it: no seat allocated, the begin's id-bound tables reserved and no seat
    // (every seat a record of `P`, C2.2), `P` two seats and a half
    let (reserve, backed, tables) = {
        let mut held = executor::backend();
        let load = held.residents().models[&served.model.0.raw];
        let row = held.residents().loads.get(&load).expect("the load");
        let (reserve, backed) = crate::hybrid_resident::seat_charges(row).expect("a seat's charge");
        let tables = crate::hybrid_resident::id_tables(
            u64::from(row.policy.seats),
            crate::placement::page_bytes(),
        )
        .expect("the id tables");
        held.reserve_memory(crate::memory_budget::ChargeClass::Fixed, tables)
            .expect("the begin's reservation");
        let row = held.residents_mut().loads.get_mut(&load).expect("the load");
        row.acquired.fill(false);
        row.hybrid_seats.iter_mut().for_each(|seat| *seat = None);
        row.records = crate::seat_lifecycle::seat_records(row.acquired.len());
        row.workspace_reserved = tables;
        row.workspace_backed = 0;
        row.policy.pool_kind = WorkspacePolicyRepr::POOL_ONE_BUDGET;
        row.policy.pool_value = 2 * reserve + reserve / 2;
        row.policy.pool_value +=
            beside_records(row.kv_pool.as_deref(), 1, row.policy.pool_value, reserve);
        // the workspace is an account of the device's one budget, as a one-budget begin makes it
        crate::seat_lifecycle::rejoin_device_budget(&mut held, load);
        (reserve, backed, tables)
    };
    let model_raw = served.model.0.raw;
    let set_p = |bytes: u64| {
        let mut held = executor::backend();
        let load = held.residents().models[&model_raw];
        let row = held.residents_mut().loads.get_mut(&load).expect("the load");
        row.policy.pool_value = bytes + beside_records(row.kv_pool.as_deref(), 1, bytes, reserve);
        crate::seat_lifecycle::rejoin_device_budget(&mut held, load);
    };
    let api = served.tables.seat_lifecycle.table;
    let template = served.seat(0);
    let seat = |slot: u32| SeatContextRepr { slot, ..template };
    let acquire = || -> SeatAcquireRepr {
        answered(SeatAcquireRepr::UNWRITTEN, |out| {
            (api.acquire_seat.unwrap())(&seat(0), out)
        })
        .expect("acquire_seat answers OK")
    };
    let supply = || -> SeatSupplyRepr {
        answered(SeatSupplyRepr::UNWRITTEN, |out| {
            (api.get_seat_supply.unwrap())(&seat(0), out)
        })
        .expect("get_seat_supply answers OK")
    };
    let figures = || {
        let held = executor::backend();
        let load = held.residents().models[&model_raw];
        let row = &held.residents().loads[&load];
        (
            row.workspace_reserved,
            row.workspace_backed,
            held.memory_reserved(),
            row.acquired.iter().filter(|live| **live).count(),
        )
    };
    let exhausted = (SeatAcquireRepr::NO_SEAT, SeatAcquireRepr::EXHAUSTED_BLOCKS);
    // a word naming three seats nobody acquired, of which `P` holds two, takes none: all or none
    let untouched = figures();
    assert_eq!(
        served.prefill(&[
            (1, true, 0, &prompts[0][..16]),
            (2, true, 0, &prompts[0][..16]),
            (3, true, 0, &prompts[0][..16]),
        ]),
        Err(Status::BUSY)
    );
    assert_eq!(
        figures(),
        untouched,
        "the seats acquired before the refusal given back"
    );
    assert_eq!(
        supply().free_seats,
        2,
        "two records, the first seat one (C2.2)"
    );
    assert_eq!(supply().seat_acquire_bytes, reserve);
    for expected in 0..2 {
        let taken = acquire();
        assert_eq!(
            (taken.seat, taken.exhausted),
            (expected, SeatAcquireRepr::EXHAUSTED_NONE)
        );
    }
    assert_eq!(supply().free_seats, 0);
    let before = figures();
    assert_eq!(
        (before.0, before.1, before.3),
        (tables + 2 * reserve, 2 * backed, 2)
    );
    let refused = acquire();
    assert_eq!((refused.seat, refused.exhausted), exhausted);
    assert_eq!(figures(), before, "a record P cannot hold takes nothing");
    // a word naming a seat P cannot hold is BUSY with nothing made
    assert_eq!(served.execute(3, 0, &prompts[0]), Err(Status::BUSY));
    assert_eq!(figures(), before);
    // a retired seat's record comes back
    assert_eq!((api.retire_seat.unwrap())(&seat(1)), Status::OK);
    assert_eq!(supply().free_seats, 1);
    assert_eq!(acquire().seat, 1);
    // the seats answer the engine's bits
    let row = served.execute(1, 0, &prompts[0]).expect("a prompt");
    assert!(
        same_bits(&row, &solo[0][0]),
        "a record's seat answers the engine's bits"
    );
    served.truncate(1, 0).expect("cut to nothing");
    // a published page is no record of `P` (a host copy under the host's snapshot budget): with `P`
    // full it is still published, the seats' room is unchanged, and a drop gives none back
    let snapshots = served.tables.recurrent_snapshots.table;
    let sharing = served.tables.cache_sharing.table;
    status((snapshots.set_snapshot_budget.unwrap())(
        &served.seat(0),
        64 << 20,
    ))
    .expect("a budget");
    let share = |handle: u64| PrefixShareRepr {
        struct_size: std::mem::size_of::<PrefixShareRepr>(),
        security: served.world.security,
        device_incarnation: served.device.generation(),
        model: served.model,
        workspace: served.workspace,
        slot: 1,
        scope: PrefixShareRepr::SCOPE_CONTEXT,
        handle,
        positions: 256,
        owner_tenant: 1,
        owner_context: 5,
    };
    let publish = |word: &PrefixShareRepr| {
        answered(7_u32, |out| (sharing.publish_prefix.unwrap())(word, out))
    };
    // a drop names the handle alone (no positions)
    let dropped = |handle: u64| {
        let word = PrefixShareRepr {
            positions: 0,
            ..share(handle)
        };
        answered(7_u32, |out| (sharing.drop_prefix.unwrap())(&word, out))
    };
    served.reserve(1, WINDOW as u64).expect("reserved");
    served
        .prefill(&[(1, false, 0, &prompts[0][..256])])
        .expect("the first 256 positions");
    let full = figures();
    assert_eq!(supply().free_seats, 0, "P holds no third seat");
    assert_eq!(publish(&share(7)), Ok(1), "a page beside a full P");
    assert_eq!(figures(), full);
    assert_eq!(supply().free_seats, 0);
    let refused = acquire();
    assert_eq!((refused.seat, refused.exhausted), exhausted);
    assert_eq!(dropped(7), Ok(1));
    let refused = acquire();
    assert_eq!(
        (refused.seat, refused.exhausted),
        exhausted,
        "a dropped page frees no room of P"
    );
    set_p(3 * reserve);
    assert_eq!(acquire().seat, 2, "a larger P holds the third seat");
    served
        .release(1)
        .expect("the seat's positions and promise given back");
    for slot in 0..3 {
        assert_eq!(
            (api.retire_seat.unwrap())(&seat(slot)),
            Status::OK,
            "seat {slot}"
        );
    }
    assert_eq!(
        (figures().0, figures().1),
        (tables, 0),
        "no seat held once every seat is retired: the begin's tables alone"
    );
    host::reset();
}

/// Tests: **turns the installed hybrid of `model` into a one-budget load as a seal under
/// `POOL_ONE_BUDGET` leaves it** (no seat made or acquired, the begin's id-bound tables reserved and no
/// seat: every seat is a record, C2.2), with `P` the figure `p` names of a seat's charge, joined to the
/// device's one budget as a begin joins it. Answers the seat's charge.
/// **What `model`'s key/value pool charges its account past `seats` whole records** (ADR-0069 step 4, ruling (a): the
/// extents are the account's as they are backed, a seat's record its blocks): the extents their blocks span, every arena,
/// less the records' blocks, from the pool's shape.
fn extents_past(model: u64, seats: usize) -> u64 {
    let held = executor::backend();
    let load = held.residents().models[&model];
    held.residents().loads[&load]
        .kv_pool
        .as_ref()
        .map_or(0, |pool| {
            pool.extents_past_records(seats, crate::placement::page_bytes())
        })
}

/// **What `seats` promised seats not made yet of `model` hold ahead** (ADR-0067, the review of 1d5006fae, Medium 1),
/// from the pool's shape: each seat's record less its window's blocks, and the extent of every arena the pool must
/// back for their windows where it backs none yet (one extent of the test model's pool holds every window).
fn promise_held(model: u64, seats: u64) -> u64 {
    promise_held_of(&executor::backend(), model, seats)
}

/// [`promise_held`] under a lock already held.
fn promise_held_of(held: &executor::CpuBackend, model: u64, seats: u64) -> u64 {
    let page = crate::placement::page_bytes();
    let load = held.residents().models[&model];
    let row = &held.residents().loads[&load];
    let (reserve, _) = crate::hybrid_resident::seat_charges(row).expect("a seat's charge");
    let pool = row.kv_pool.as_ref().expect("a pool");
    let extent = if seats > 0 && pool.backed_extents() == 0 {
        pool.partial_extent_charge(page)
    } else {
        0
    };
    seats * (reserve - pool.record_charge(page)) + extent
}

/// **What a `P` of `bytes` holds beside its records for `pools` pools of `row`'s shape** (ADR-0069 step 4, ruling (a)):
/// each pool's first extent of every arena, less the blocks of the whole records `bytes` counts in seats of `reserve`
/// (those blocks lie in the extents), so `P` holds exactly the records it was written for and the extents they span.
fn beside_records(
    pool: Option<&crate::kv_arena::CpuKvArenas>,
    pools: u64,
    bytes: u64,
    reserve: u64,
) -> u64 {
    let page = crate::placement::page_bytes();
    pool.map_or(0, |pool| {
        (pools * pool.partial_extent_charge(page))
            .saturating_sub(bytes / reserve.max(1) * pool.record_charge(page))
    })
}

/// **The one `P` `model`'s load was written** (every workspace of the device writes the same).
fn decoder_p(model: u64) -> u64 {
    let held = executor::backend();
    let load = held.residents().models[&model];
    held.residents().loads[&load].policy.pool_value
}

fn as_one_budget(model: u64, p: impl FnOnce(u64) -> u64) -> u64 {
    as_one_budget_of(model, 1, p)
}

/// [`as_one_budget`] on a device whose one `P` holds `pools` decoders' key/value pools: each pool's first extent beside
/// the seats' records (ruling (a): at most one partial extent an arena a pool), so every workspace writes the same `P`.
fn as_one_budget_of(model: u64, pools: u64, p: impl FnOnce(u64) -> u64) -> u64 {
    as_one_budget_written(model, |reserve, pool| {
        let bytes = p(reserve);
        bytes + beside_records(pool, pools, bytes, reserve)
    })
}

/// [`as_one_budget`] with `P` exactly as `p` writes it from one seat's reserve and the load's key/value pool (`None`
/// without one), for a test whose subject is an exact fit of the extents and the records.
fn as_one_budget_written(
    model: u64,
    p: impl FnOnce(u64, Option<&crate::kv_arena::CpuKvArenas>) -> u64,
) -> u64 {
    use tenta_device::plugin::repr::WorkspacePolicyRepr;
    let mut held = executor::backend();
    let load = held.residents().models[&model];
    let row = held.residents().loads.get(&load).expect("the load");
    let (reserve, _) = crate::hybrid_resident::seat_charges(row).expect("a seat's charge");
    let tables = crate::hybrid_resident::id_tables(
        u64::from(row.policy.seats),
        crate::placement::page_bytes(),
    )
    .expect("the id tables");
    held.reserve_memory(crate::memory_budget::ChargeClass::Fixed, tables)
        .expect("the begin's reservation");
    let row = held.residents_mut().loads.get_mut(&load).expect("the load");
    row.acquired.fill(false);
    row.hybrid_seats.iter_mut().for_each(|seat| *seat = None);
    row.records = crate::seat_lifecycle::seat_records(row.acquired.len());
    row.workspace_reserved = tables;
    row.workspace_backed = 0;
    row.policy.pool_kind = WorkspacePolicyRepr::POOL_ONE_BUDGET;
    row.policy.pool_value = p(reserve, row.kv_pool.as_deref());
    crate::seat_lifecycle::rejoin_device_budget(&mut held, load);
    reserve
}

/// **Two one-budget workspaces on the one CPU draw their records from the device's one `P`** (ABI 50,
/// the memory plan's A12): alone on the device a workspace makes its seat at `acquire_seat`, a record of
/// `P` as every seat is (C2.2), and its supply is what `P` still holds; once a second workspace joins, another `P` is refused by name, a decoder's
/// `acquire_seat` hands out the id alone, a promise holds its seat's record ahead (`hold_ahead`) so the
/// other workspace's promise past what the device leaves is not granted (nothing taken, its promise
/// back), a step makes the promised seat from that hold and answers the engine's bits, a promise given
/// back and a seat released to nothing give their records back to the device where the other
/// workspace's promise takes them, a step on a seat whose record the other holds is `BUSY` with
/// nothing made and runs once it is given back, and when the other workspace leaves the whole of `P`
/// is the first's again.
///
/// **Mutation caught:** a `P` per workspace (the second's promise is granted beside the first's
/// hold), the hold left out (the second takes the first's promised record), the release not giving
/// the record back (the second's third promise is refused), or a lazy seat made at `acquire_seat`.
#[test]
#[allow(clippy::too_many_lines)]
fn two_workspaces_on_the_cpu_draw_their_records_from_the_one_device_budget() {
    use tenta_device::plugin::repr::{SeatAcquireRepr, SeatSupplyRepr};
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let (b_model, b_workspace) = {
        let mut held = executor::backend();
        let (program, weights) = tiny_program();
        crate::encoder_load::install_hybrid_for_test(
            &mut held,
            served.device,
            program,
            weights,
            SEATS,
            WINDOW,
        )
        .expect("a second hybrid on the device")
    };
    let a_model = served.model.0.raw;
    // `P`: two records and a half (beside one pool's extent: the two workspaces' seats never stand past it together)
    let reserve = as_one_budget(a_model, |reserve| 2 * reserve + reserve / 2);
    let page = crate::placement::page_bytes();
    let p = decoder_p(a_model) / page * page;
    let api = served.tables.seat_lifecycle.table;
    let state = served.state();
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    let b = |slot: u32| SeatContextRepr {
        slot,
        model: b_model,
        workspace: b_workspace,
        ..template
    };
    let acquire = |seat: SeatContextRepr| -> u32 {
        let taken = answered(SeatAcquireRepr::UNWRITTEN, |out| {
            (api.acquire_seat.unwrap())(&seat, out)
        })
        .expect("acquire_seat answers OK");
        assert_eq!(taken.exhausted, SeatAcquireRepr::EXHAUSTED_NONE);
        taken.seat
    };
    let promise = |seat: SeatContextRepr, positions: u64| -> SeatReservationRepr {
        answered(reservation(), |out| {
            (state.reserve_seat.unwrap())(&seat, positions, out)
        })
        .expect("reserve_seat answers OK")
    };
    let supply = |seat: SeatContextRepr| -> u64 {
        answered(SeatSupplyRepr::UNWRITTEN, |out| {
            (api.get_seat_supply.unwrap())(&seat, out)
        })
        .expect("get_seat_supply answers OK")
        .free_seats
    };
    let made = made_seats;
    // (mapped, held ahead, shared, reserved in the load's ledger) of a model's account
    let ledger = |model: u64| -> (u64, u64, bool, u64) {
        let held = executor::backend();
        let load = held.residents().models[&model];
        let row = &held.residents().loads[&load];
        let account = row.budget_account.as_ref().expect("an account");
        (
            account.own_mapped() + seat_unbacked(row),
            account.held_ahead(),
            account.shared(),
            row.workspace_reserved,
        )
    };
    let promised = |model: u64, slot: usize| -> usize {
        let held = executor::backend();
        let load = held.residents().models[&model];
        held.residents().loads[&load].promises[slot]
    };
    // alone on the device: a seat is made at acquire_seat, a record of `P` (C2.2), and the supply is what `P` still holds
    assert_eq!(acquire(a(0)), 0);
    assert_eq!(made(a_model), 1, "alone, acquire_seat makes the seat");
    assert!(!ledger(a_model).2);
    assert_eq!(
        ledger(a_model).0,
        reserve + extents_past(a_model, 1),
        "the first seat is a record (and the pool's extent past it)"
    );
    assert_eq!(supply(a(0)), 1, "one more record in two and a half");
    assert_eq!((api.retire_seat.unwrap())(&a(0)), Status::OK);
    assert_eq!((made(a_model), ledger(a_model).0), (0, 0));
    // the second workspace joins the device's budget under the same `P`
    as_one_budget(b_model.0.raw, |reserve| 2 * reserve + reserve / 2);
    assert!(
        ledger(a_model).2 && ledger(b_model.0.raw).2,
        "one budget shared"
    );
    {
        let mut held = executor::backend();
        let load = held.residents().models[&a_model];
        let mut other = held.residents().loads[&load].policy;
        other.pool_value = p / 2;
        let refused = crate::seat_lifecycle::join_device_budget(&mut held, &other, 0)
            .expect_err("another P on the device");
        assert_eq!(refused.status(), Status::INVALID);
        assert!(
            refused.reason.contains("one P a device"),
            "{}",
            refused.reason
        );
    }
    // shared: ids alone at acquire_seat, nothing made or reserved
    let reserved = ledger(a_model).3;
    for expected in 0..3 {
        assert_eq!(acquire(a(0)), expected);
    }
    assert_eq!(
        made(a_model),
        0,
        "shared, acquire_seat hands out the id alone"
    );
    assert_eq!(ledger(a_model).3, reserved);
    // the first workspace promises two seats, two records held ahead; a third finds half a record
    for slot in 0..2 {
        assert_eq!(promise(a(slot), WINDOW as u64).granted, 1);
    }
    assert_eq!(
        ledger(a_model).1,
        promise_held(a_model, 2),
        "two records held ahead"
    );
    assert_eq!(promise(a(2), WINDOW as u64).granted, 0);
    // the second's first promise finds only half a record the first does not hold
    assert_eq!(acquire(b(0)), 0);
    let refused = promise(b(0), WINDOW as u64);
    assert_eq!(refused.granted, 0);
    assert_eq!(promised(b_model.0.raw, 0), 0, "the promise taken back");
    assert_eq!(ledger(b_model.0.raw).1, 0, "nothing held ahead");
    // the first steps its two seats, each a record drawn from its own hold
    for slot in 0..2 {
        let row = served.execute(slot, 0, &prompts[0]).expect("a prompt");
        assert!(
            same_bits(&row, &solo[0][0]),
            "seat {slot} answers the engine's bits"
        );
    }
    assert_eq!(made(a_model), 2);
    assert_eq!(
        (ledger(a_model).0, ledger(a_model).1),
        (2 * reserve + extents_past(a_model, 2), 0)
    );
    assert_eq!(
        promise(b(0), WINDOW as u64).granted,
        0,
        "still mapped by the first"
    );
    // a seat released to nothing keeps its record as the workspace's one spare, the id kept (ADR-0069 step 4; before, the
    // record went back on the device at the release), and the second's promise takes it back from the spare
    served.release(1).expect("released");
    assert_eq!(made(a_model), 2, "seat 0 and the spare");
    assert_eq!(
        ledger(a_model).0,
        2 * reserve + extents_past(a_model, 2),
        "the spare's record kept"
    );
    assert_eq!(promise(b(0), WINDOW as u64).granted, 1);
    assert_eq!(
        made(a_model),
        1,
        "the spare given back for the second's promise"
    );
    assert_eq!(
        ledger(a_model).0,
        reserve + extents_past(a_model, 1),
        "the record back on the device"
    );
    assert_eq!(ledger(b_model.0.raw).1, promise_held(b_model.0.raw, 1));
    // the first's step on its released seat finds the record the second holds: BUSY, nothing made
    let before = ledger(a_model);
    assert_eq!(served.execute(1, 0, &prompts[0]), Err(Status::BUSY));
    assert_eq!((made(a_model), ledger(a_model)), (1, before));
    // ... and runs once the second gives it back, with the engine's bits
    assert_eq!(promise(b(0), 0).granted, 1);
    let row = served
        .execute(1, 0, &prompts[0])
        .expect("the seat made again");
    assert!(
        same_bits(&row, &solo[0][0]),
        "a seat made again answers the engine's bits"
    );
    assert_eq!(ledger(a_model).0, 2 * reserve + extents_past(a_model, 2));
    // the second workspace leaves the device: the whole of `P` is the first's again
    {
        let mut held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        let row = held.residents_mut().loads.get_mut(&load).expect("the load");
        // its key/value pool holds the account no more either (a leaving workspace's seats are gone)
        if let Some(pool) = row.kv_pool.as_ref() {
            pool.adopt_account(None).expect("no account refuses");
        }
        row.budget_account = None;
        let load = held.residents().models[&a_model];
        let row = &held.residents().loads[&load];
        let account = row.budget_account.as_ref().expect("an account");
        assert!(!account.shared());
        assert_eq!(account.reach() + seat_unbacked(row), p);
    }
    host::reset();
}

/// Tests: **a second hybrid installed on the served hybrid's device**, as a seal leaves it.
fn second_hybrid(served: &Served) -> (ModelHandle, WorkspaceHandle) {
    let mut held = executor::backend();
    let (program, weights) = tiny_program();
    crate::encoder_load::install_hybrid_for_test(
        &mut held,
        served.device,
        program,
        weights,
        SEATS,
        WINDOW,
    )
    .expect("a second hybrid on the device")
}

/// Tests: the seats of `model`'s load made now.
fn made_seats(model: u64) -> usize {
    let held = executor::backend();
    let load = held.residents().models[&model];
    let row = &held.residents().loads[&load];
    // a spare record is a whole seat kept made (ADR-0069 step 4)
    row.hybrid_seats
        .iter()
        .filter(|seat| seat.is_some())
        .count()
        + row.spare_seats.len()
}

/// Tests: `(own records, held ahead, shared, reach)` of `model`'s account of the device's budget, and
/// `(workspace reserved, what its promises hold in the device's one ledger)` of its load, beside the ledger's reserved
/// bytes. A made seat's record is its mapped part and its unbacked part pending beside it (ADR-0069 step 2a): the
/// records and the reach count both, as the account's whole records.
fn budget_figures(model: u64) -> ((u64, u64, bool, u64), (u64, u64), u64) {
    let held = executor::backend();
    let load = held.residents().models[&model];
    let row = &held.residents().loads[&load];
    let account = row.budget_account.as_ref().expect("an account");
    let pending = seat_unbacked(row);
    (
        (
            account.own_mapped() + pending,
            account.held_ahead(),
            account.shared(),
            account.reach() + pending,
        ),
        (row.workspace_reserved, account.held_ahead()),
        held.memory_reserved(),
    )
}

/// Tests: the unbacked parts of a load's made one-budget seats, pending in `P` beside their mapped parts.
fn seat_unbacked(row: &crate::encoder_load::CpuResidentLoad) -> u64 {
    row.seat_unbacked
        .values()
        .map(crate::seat_lifecycle::HeldGrant::bytes)
        .sum::<u64>()
        + row
            .spare_seats
            .values()
            .map(crate::seat_lifecycle::SpareSeat::unbacked_bytes)
            .sum::<u64>()
}

/// Tests: the seat-lifecycle and promise words of one workspace, by context.
struct SeatWords {
    lifecycle: tenta_device::plugin::api::SeatLifecycleApi,
    state: tenta_device::plugin::api::ModelExecutionStateApi,
}

impl SeatWords {
    fn of(served: &Served) -> Self {
        Self {
            lifecycle: served.tables.seat_lifecycle.table,
            state: served.state(),
        }
    }

    fn acquire(&self, workspace: SeatContextRepr) -> u32 {
        let taken = answered(
            tenta_device::plugin::repr::SeatAcquireRepr::UNWRITTEN,
            |out| (self.lifecycle.acquire_seat.unwrap())(&workspace, out),
        )
        .expect("acquire_seat answers OK");
        assert_eq!(
            taken.exhausted,
            tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_NONE
        );
        taken.seat
    }

    fn promise(&self, seat: SeatContextRepr, positions: u64) -> SeatReservationRepr {
        answered(reservation(), |out| {
            (self.state.reserve_seat.unwrap())(&seat, positions, out)
        })
        .expect("reserve_seat answers OK")
    }
}

/// **A promise is a promise where the window leaves a partial extent** (ADR-0067; the review of 1d5006fae, Medium 1):
/// on extents of 32 blocks a plane, the test model's 320 positions are 20 blocks, so two windows reach two extents of
/// every arena where their blocks are 40. With `P` exactly what two promises hold (each seat's own part and the two
/// extents, counted from the shape), two seats are promised, a third is not granted, and both promised seats are made
/// and step with the engine's bits: no promised seat is refused at its make, and `P` is then exactly mapped. With `P`
/// two records' blocks alone, the second promise is refused at once, as a shortage (the group 39 MEMORY sentence
/// `records-short bytes=<N> need=state`, whole), and the first promised seat is made.
///
/// **Mutation caught:** a promise that holds a record's blocks alone (the second promise is granted on two records and
/// its make is `BUSY`; the hold short of `P` on the exact budget).
#[test]
fn a_promise_on_a_window_leaving_a_partial_extent_is_made_on_an_exactly_promised_budget() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    // `P`: two seats' own parts and the extents their 40 blocks reach, every arena
    let exact = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 32, "an extent of one grain");
        let window = (WINDOW as u64).div_ceil(16);
        let extents = (2 * window).div_ceil(32);
        assert_eq!(extents, 2, "two windows leave a partial extent");
        2 * (reserve - pool.record_charge(page)) + extents * pool.partial_extent_charge(page)
    };
    as_one_budget_written(a_model, exact);
    as_one_budget_written(b_model.0.raw, exact);
    assert!(budget_figures(a_model).0.2, "one budget shared");
    let p = decoder_p(a_model);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    for expected in 0..3 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    for slot in 0..2 {
        assert_eq!(
            words.promise(a(slot), WINDOW as u64).granted,
            1,
            "seat {slot}"
        );
    }
    assert_eq!(
        budget_figures(a_model).0.1,
        p,
        "the two promises hold all of P"
    );
    assert_eq!(
        words.promise(a(2), WINDOW as u64).granted,
        0,
        "nothing past the promises"
    );
    for slot in 0..2 {
        let row = served
            .execute(slot, 0, &prompts[0])
            .expect("a promised seat is made");
        assert!(same_bits(&row, &solo[0][0]), "seat {slot}");
    }
    assert_eq!(
        (budget_figures(a_model).0.0, budget_figures(a_model).0.1),
        (p, 0),
        "P mapped exactly, nothing held"
    );
    // `P` of two records' blocks alone: the second promise is refused at once (its make would back a second extent
    // past it), and the promised seat is made
    host::reset();
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    as_one_budget_written(a_model, |reserve, _| 2 * reserve);
    as_one_budget_written(b_model.0.raw, |reserve, _| 2 * reserve);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    for expected in 0..2 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    assert_eq!(words.promise(a(0), WINDOW as u64).granted, 1);
    assert_eq!(
        words.promise(a(1), WINDOW as u64).granted,
        0,
        "refused at the promise, never at the make"
    );
    // **the refused promise is a shortage**: the group 39 MEMORY sentence, its bytes what the raise lacks beside the
    // first's hold (two seats' extents past two records' blocks), from the shape
    let short = {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        let pool = held.residents().loads[&load]
            .kv_pool
            .as_ref()
            .expect("a pool");
        2 * (pool.partial_extent_charge(page) - pool.record_charge(page))
    };
    let record = crate::plugin::last_record();
    assert_eq!(
        (record.code, record.text()),
        (
            tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
            Some(format!("records-short bytes={short} need=state").as_str())
        ),
        "the whole sentence"
    );
    let row = served
        .execute(0, 0, &prompts[0])
        .expect("the promised seat is made");
    assert!(same_bits(&row, &solo[0][0]));
    host::reset();
}

/// **A promise counts the free blocks of the backed extents first, and a refused one is a shortage the settle cures**
/// (ruling (a) of 2026-11-23, the shared pool's rule, `SeatPool::store_promise_shortfall`'s; the review of 1d5006fae's
/// Medium 1): on extents of 64 blocks a plane, a seat nobody promised is made on 20 blocks of the first extent and
/// asks its own part and that extent; with `P` exactly two seats' own parts and one extent, a second seat's window fits
/// the 44 free blocks, so its promise holds its own part alone and is granted. A third is refused at its promise as
/// a shortage: code `MEMORY`, the whole sentence `records-short bytes=<N> need=state` with `N` its own part, the
/// sentence the host reads for what a seating was short of (`tenta-serving`'s
/// `a_refused_seat_acquires_record_is_read_only_as_its_own_sentence` and `a_words_record_is_the_one_it_wrote`). Once
/// the first seat is released and its load settled, the same promise is granted; a fourth, which `P` does not hold, is
/// still refused by the same sentence; both promised seats are made with the engine's bits, and `P` is mapped exactly.
///
/// **Mutation caught:** a hold counted past the table's limit whatever its free blocks (the second promise is refused
/// beside one extent mapped and 44 blocks free); a refused promise that writes no record.
#[test]
fn a_promise_counts_the_free_blocks_first_and_a_refused_one_is_a_shortage_the_settle_cures() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(256 << 10);
    let mut served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    // `P`: two seats' own parts and the one extent three windows' 60 blocks fit in, every arena
    let exact = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 64, "an extent of two grains");
        assert!(
            3 * (WINDOW as u64).div_ceil(16) <= 64,
            "three windows fit one extent"
        );
        2 * (reserve - pool.record_charge(page)) + pool.partial_extent_charge(page)
    };
    as_one_budget_written(a_model, exact);
    as_one_budget_written(b_model.0.raw, exact);
    let p = decoder_p(a_model);
    let (own, load) = {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        let pool = held.residents().loads[&load]
            .kv_pool
            .as_ref()
            .expect("a pool");
        let (reserve, _) = crate::hybrid_resident::seat_charges(&held.residents().loads[&load])
            .expect("a seat's charge");
        (reserve - pool.record_charge(page), load)
    };
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    for expected in 0..4 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    let row = served
        .execute(0, 0, &prompts[0])
        .expect("the unpromised seat is made");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(
        words.promise(a(1), WINDOW as u64).granted,
        1,
        "the window fits the backed extent's free blocks"
    );
    assert_eq!(budget_figures(a_model).0.1, own, "its own part alone held");
    let shortage = |slot: u32| {
        assert_eq!(
            words.promise(a(slot), WINDOW as u64).granted,
            0,
            "seat {slot}"
        );
        let record = crate::plugin::last_record();
        assert_eq!(
            (record.code, record.text()),
            (
                tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
                Some(format!("records-short bytes={own} need=state").as_str())
            ),
            "seat {slot}: the whole sentence"
        );
    };
    shortage(2);
    served.release(0).expect("the unpromised seat goes back");
    crate::seat_lifecycle::settle(&mut executor::backend(), load);
    assert_eq!(
        words.promise(a(2), WINDOW as u64).granted,
        1,
        "the same promise, after the settle"
    );
    shortage(3);
    for slot in 1..3 {
        let row = served
            .execute(slot, 0, &prompts[0])
            .expect("a promised seat is made");
        assert!(same_bits(&row, &solo[0][0]), "seat {slot}");
    }
    assert_eq!(
        (budget_figures(a_model).0.0, budget_figures(a_model).0.1),
        (p, 0),
        "P mapped exactly, nothing held"
    );
    host::reset();
}

/// **A seat nobody promised that takes the free blocks a promise counted asks the extent the promise then needs** (the
/// review of e6d4de788, its High; ADR-0067): on extents of 64 blocks, two seats nobody promised stand on 40 blocks of
/// the first extent, so a third window fits the 24 free blocks and its promise holds its own part alone. With `P` four
/// seats' own parts and one extent (an own part beside the holds), a fourth seat nobody promised, which would leave
/// the promise four free blocks, asks its own part and the extent the promise would then need, and is refused with
/// nothing taken; the promised seat is then made with the engine's bits in the free blocks, three seats and one extent
/// mapped.
///
/// **Mutation caught:** the seat nobody promised asking no more than its make (it is made on its own part, and the
/// promised seat is refused at its make).
#[test]
fn a_seat_nobody_promised_in_the_free_blocks_a_promise_counted_asks_its_extent() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(256 << 10);
    let mut served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    let exact = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 64, "an extent of two grains");
        let window = (WINDOW as u64).div_ceil(16);
        assert!(
            2 * window < 64 && 3 * window <= 64 && 4 * window > 64,
            "the third fits, the fourth does not"
        );
        let own = reserve - pool.record_charge(page);
        assert!(
            own >= pool.partial_extent_charge(page),
            "an own part no smaller than an extent"
        );
        4 * own + pool.partial_extent_charge(page)
    };
    as_one_budget_written(a_model, exact);
    as_one_budget_written(b_model.0.raw, exact);
    // three made seats and the one extent their 60 blocks fit, from the shape
    let made = {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        let row = &held.residents().loads[&load];
        let pool = row.kv_pool.as_ref().expect("a pool");
        let (reserve, _) = crate::hybrid_resident::seat_charges(row).expect("a seat's charge");
        3 * (reserve - pool.record_charge(page)) + pool.partial_extent_charge(page)
    };
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    for expected in 0..4 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    for slot in 0..2 {
        let row = served
            .execute(slot, 0, &prompts[0])
            .expect("a seat nobody promised");
        assert!(same_bits(&row, &solo[0][0]), "seat {slot}");
    }
    assert_eq!(
        words.promise(a(2), WINDOW as u64).granted,
        1,
        "in the free blocks"
    );
    let before = budget_figures(a_model).0;
    assert!(
        served.execute(3, 0, &prompts[0]).is_err(),
        "the fourth asks the extent the promise would need"
    );
    assert_eq!(
        (budget_figures(a_model).0.0, budget_figures(a_model).0.1),
        (before.0, before.1),
        "nothing taken"
    );
    let row = served
        .execute(2, 0, &prompts[0])
        .expect("the promised seat is made");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(
        (budget_figures(a_model).0.0, budget_figures(a_model).0.1),
        (made, 0),
        "three seats and one extent mapped, nothing held"
    );
    host::reset();
}

/// **A give-back that unmaps the free blocks a giver's promise counted keeps them for that promise** (the review of
/// ace4026af, its High): on extents of 64 blocks, the first model has an idle seat nobody promised on 20 blocks of its
/// one extent and a promise whose window fits the 44 free ones (its own part alone held). The second model's seat asks
/// its own part and an extent. The idle seat's release would unmap the extent, whose free blocks the promise counted,
/// so a give-back credits the asker only the seat's own part and raises the giver's hold by the extent in the same
/// step. With `P` two seats' own parts and one extent (nothing beside the holds), that credit is short: the second
/// model's seat is refused with nothing given back, and the promised seat is made with the engine's bits, `P` mapped
/// exactly. With one more extent in `P`, the give-back makes the second model's seat, the promise then holds its own
/// part and the extent, and the promised seat is made, `P` mapped exactly over both.
///
/// **Mutation caught:** a give-back credited the whole unmap (the second model's seat made on the extent the promise
/// counted, and the promised seat refused at its make).
#[test]
fn a_give_back_of_the_free_blocks_a_givers_promise_counted_keeps_them_for_it() {
    for spare_extents in 0..2 {
        promised_giver_under_a_full_budget(spare_extents);
    }
}

/// Tests: the case of [`a_give_back_of_the_free_blocks_a_givers_promise_counted_keeps_them_for_it`] with
/// `spare_extents` extents in `P` past the first model's seat, its promise and the second model's own part.
fn promised_giver_under_a_full_budget(spare_extents: u64) {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(256 << 10);
    let mut served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    let exact = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 64, "an extent of two grains");
        let own = reserve - pool.record_charge(page);
        assert!(
            own >= pool.partial_extent_charge(page),
            "an own part no smaller than an extent"
        );
        2 * own + (1 + spare_extents) * pool.partial_extent_charge(page)
    };
    as_one_budget_written(a_model, exact);
    as_one_budget_written(b_model.0.raw, exact);
    let p = decoder_p(a_model);
    let (own, extent) = {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        let row = &held.residents().loads[&load];
        let pool = row.kv_pool.as_ref().expect("a pool");
        let (reserve, _) = crate::hybrid_resident::seat_charges(row).expect("a seat's charge");
        (
            reserve - pool.record_charge(page),
            pool.partial_extent_charge(page),
        )
    };
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    for expected in 0..2 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    {
        let mut held = executor::backend();
        let load = held.residents().models[&a_model];
        crate::seat_lifecycle::ensure(&mut held, load, &[0]).expect("the idle seat made");
    }
    assert_eq!(words.promise(a(1), WINDOW as u64).granted, 1);
    assert_eq!(
        budget_figures(a_model).0.1,
        own,
        "the free blocks hold its window"
    );
    let b = SeatContextRepr {
        slot: 0,
        model: b_model,
        workspace: b_workspace,
        ..template
    };
    assert_eq!(words.acquire(b), 0);
    let made = {
        let mut held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        crate::seat_lifecycle::ensure(&mut held, load, &[0]).is_ok()
    };
    if spare_extents == 0 {
        assert!(!made, "the credit is the idle seat's own part alone");
        assert_eq!(
            (made_seats(a_model), budget_figures(a_model).0.1),
            (1, own),
            "nothing given back"
        );
    } else {
        assert!(made, "the give-back makes the second model's seat");
        assert_eq!(
            (made_seats(a_model), budget_figures(a_model).0.1),
            (0, own + extent),
            "the promise holds the extent the unmap took from its free blocks"
        );
    }
    let row = served
        .execute(1, 0, &prompts[0])
        .expect("the promised seat is made");
    assert!(
        same_bits(&row, &solo[0][0]),
        "{spare_extents} spare extents"
    );
    assert_eq!(
        budget_figures(a_model).0.0 + budget_figures(b_model.0.raw).0.0,
        p,
        "P mapped exactly over both"
    );
    host::reset();
}

/// **An owed give-back is collected before another model's ask counts** (the coordinator's ruling of 2026-11-23, the
/// shared `settle_ahead` shape): on extents of 32 blocks, the second model's pool holds two records, one extent each;
/// with a spill of the second record's blocks in flight the first's release unmaps nothing (the compaction refused,
/// the give-back owed), and the transfer then ends with no word of that load. With `P` exactly the first model's seat
/// and the one extent the second still needs, the first model's seat is made with the engine's bits: its word
/// collected the owed extent, which is unmapped, and `P` is mapped exactly.
///
/// **Mutation caught:** a give-back collected only at its own load's settle (the seat is `BUSY`, both extents mapped).
#[test]
fn an_owed_give_back_is_collected_before_another_models_ask_counts() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    // `P`: the first model's seat (its own part and an extent) and the extent the second's remaining record holds
    let exact = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 32, "an extent of one grain");
        reserve - pool.record_charge(page) + 2 * pool.partial_extent_charge(page)
    };
    as_one_budget_written(a_model, exact);
    as_one_budget_written(b_model.0.raw, exact);
    let p = decoder_p(a_model);
    let b_pool = {
        let held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        std::sync::Arc::clone(
            held.residents().loads[&load]
                .kv_pool
                .as_ref()
                .expect("a pool"),
        )
    };
    // the host store a spill moves to
    let _tier = crate::kv_tier::CpuKvTier::create(
        &b_pool,
        &std::env::temp_dir(),
        8 * b_pool.block_bytes() * 2,
    )
    .expect("the tier");
    let first = b_pool.record().expect("a record");
    let second = b_pool.record().expect("a record");
    assert_eq!(b_pool.backed_extents(), 2, "an extent a record");
    let plan = b_pool
        .with_pool(|pool| pool.table.plan_spill_in_order(&[(second.region(), 4)], 4))
        .expect("a table")
        .expect("a planned spill")
        .pop()
        .expect("a plan of the region");
    drop(first);
    assert_eq!(b_pool.backed_extents(), 2, "the give-back owed");
    b_pool
        .with_pool(|pool| pool.table.cancel_spill(plan))
        .expect("a table");
    assert_eq!(b_pool.backed_extents(), 2, "no word of that load yet");
    let words = SeatWords::of(&served);
    assert_eq!(words.acquire(served.seat(0)), 0);
    let row = served
        .execute(0, 0, &prompts[0])
        .expect("the seat is made beside the collected extent");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(b_pool.backed_extents(), 1, "the owed extent unmapped");
    assert_eq!(
        budget_figures(a_model).0.0 + budget_figures(b_model.0.raw).0.0,
        p,
        "P mapped exactly over both accounts"
    );
    drop(second);
    host::reset();
}

/// Tests: **a give-back owed on `model`'s pool where its promises counted the extent's free blocks** (the review of
/// 3237188c8, its High): on extents of 32 blocks, two raw records of 20 blocks back two extents; a spill of the
/// second's blocks in flight, the first's release leaves the compaction refused and the top extent owed (44 free
/// blocks then), and the spill is cancelled with no word of that load. `promise` runs once both records stand (its
/// window fits their extents' 24 free blocks). Answers the pool and the second record, which the caller keeps until the
/// end, and the tier.
fn owe_a_give_back(
    model: u64,
    promise: impl FnOnce(),
) -> (
    std::sync::Arc<crate::kv_arena::CpuKvArenas>,
    crate::kv_arena::KvRecord,
    crate::kv_tier::CpuKvTier,
) {
    let pool = {
        let held = executor::backend();
        let load = held.residents().models[&model];
        std::sync::Arc::clone(
            held.residents().loads[&load]
                .kv_pool
                .as_ref()
                .expect("a pool"),
        )
    };
    let tier =
        crate::kv_tier::CpuKvTier::create(&pool, &std::env::temp_dir(), 8 * pool.block_bytes() * 2)
            .expect("the tier");
    let first = pool.record().expect("a record");
    let second = pool.record().expect("a record");
    assert_eq!(pool.backed_extents(), 2, "two windows reach two extents");
    promise();
    let plan = pool
        .with_pool(|table| table.table.plan_spill_in_order(&[(second.region(), 4)], 4))
        .expect("a table")
        .expect("a planned spill")
        .pop()
        .expect("a plan of the region");
    drop(first);
    pool.with_pool(|table| table.table.cancel_spill(plan))
        .expect("a table");
    assert_eq!(pool.backed_extents(), 2, "the give-back owed");
    (pool, second, tier)
}

/// Tests: `model`'s one-budget figures, `(mapped, held ahead)`.
fn mapped_and_held(model: u64) -> (u64, u64) {
    let figures = budget_figures(model).0;
    (figures.0, figures.1)
}

/// Tests: `(own part, extent)` of `model`'s seat, from its pool's shape.
fn own_and_extent(model: u64) -> (u64, u64) {
    let held = executor::backend();
    let load = held.residents().models[&model];
    let row = &held.residents().loads[&load];
    let pool = row.kv_pool.as_ref().expect("a pool");
    let page = crate::placement::page_bytes();
    let (reserve, _) = crate::hybrid_resident::seat_charges(row).expect("a seat's charge");
    (
        reserve - pool.record_charge(page),
        pool.partial_extent_charge(page),
    )
}

/// Tests: makes seat 0 of `model` (acquired first) by `ensure`, outside any word.
fn ensure_seat(served: &Served, model: ModelHandle, workspace: WorkspaceHandle) -> bool {
    let words = SeatWords::of(served);
    assert_eq!(
        words.acquire(SeatContextRepr {
            slot: 0,
            model,
            workspace,
            ..served.seat(0)
        }),
        0
    );
    let mut held = executor::backend();
    let load = held.residents().models[&model.0.raw];
    crate::seat_lifecycle::ensure(&mut held, load, &[0]).is_ok()
}

/// **An owed give-back another model's ask collects keeps the giver's promise** (the review of 3237188c8, its High;
/// ADR-0067): the first model has a promise held at its own part (its window fits the owed extent's free blocks) and a
/// give-back owed ([`owe_a_give_back`]). With `P` two own parts and two extents, the second model's seat (its own part
/// and an extent) is asked outside any word of the first: the collection unmaps the owed extent, the first's hold
/// rises by that extent in the same step, so the second's seat is refused, and the promised seat is made with the
/// engine's bits, its own part and two extents mapped.
///
/// **Mutation caught:** a collection that keeps no promise (the second model's seat made on the extent, the promised
/// seat refused at its make).
#[test]
fn an_owed_give_back_another_models_ask_collects_keeps_the_givers_promise() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    let (own, extent) = own_and_extent(a_model);
    let page = crate::placement::page_bytes();
    let exact = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 32, "an extent of one grain");
        2 * (reserve - pool.record_charge(page)) + 2 * pool.partial_extent_charge(page)
    };
    as_one_budget_written(a_model, exact);
    as_one_budget_written(b_model.0.raw, exact);
    let words = SeatWords::of(&served);
    assert_eq!(words.acquire(served.seat(0)), 0);
    let (pool, second, tier) = owe_a_give_back(a_model, || {
        assert_eq!(words.promise(served.seat(0), WINDOW as u64).granted, 1);
    });
    assert_eq!(
        mapped_and_held(a_model),
        (2 * extent, own),
        "the free blocks hold its window"
    );
    assert!(
        !ensure_seat(&served, b_model, b_workspace),
        "the collected extent is the promise's"
    );
    assert_eq!(pool.backed_extents(), 1, "the owed extent unmapped");
    assert_eq!(
        mapped_and_held(a_model),
        (extent, own + extent),
        "the promise holds it"
    );
    let row = served
        .execute(0, 0, &prompts[0])
        .expect("the promised seat is made");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(mapped_and_held(a_model), (own + 2 * extent, 0));
    drop((second, tier));
    host::reset();
}

/// **A give-back kept under no room** (ruling (b) of 2026-11-23, `Account::hold_ahead_after_unmap`): the first model
/// has a promise held at its own part and a give-back owed ([`owe_a_give_back`]); with the device's live room at zero
/// (the CPU's `RoomRule::BeforeMap`), the collection unmaps the owed extent and the promise's hold is raised by it
/// all the same (the bytes the load just unmapped, nobody claimed since), and the promised seat is made from its hold
/// with the engine's bits.
///
/// **Mutation caught:** the raise asked of the room (`hold_ahead`: the rise refused, the promise held short and its
/// seat refused at its make).
#[test]
fn a_give_back_is_kept_under_no_room() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    let (own, extent) = own_and_extent(a_model);
    let page = crate::placement::page_bytes();
    let exact = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        let pool = pool.expect("a pool");
        2 * (reserve - pool.record_charge(page)) + 2 * pool.partial_extent_charge(page)
    };
    as_one_budget_written(a_model, exact);
    as_one_budget_written(b_model.0.raw, exact);
    let words = SeatWords::of(&served);
    assert_eq!(words.acquire(served.seat(0)), 0);
    let (pool, second, tier) = owe_a_give_back(a_model, || {
        assert_eq!(words.promise(served.seat(0), WINDOW as u64).granted, 1);
    });
    assert_eq!(mapped_and_held(a_model), (2 * extent, own));
    {
        let mut held = executor::backend();
        held.set_physical_room_for_test(Some(Some(0)));
        crate::seat_lifecycle::collect_owed_give_backs(&held);
    }
    assert_eq!(pool.backed_extents(), 1, "the owed extent unmapped");
    assert_eq!(
        mapped_and_held(a_model),
        (extent, own + extent),
        "the rise held under no room"
    );
    let row = served
        .execute(0, 0, &prompts[0])
        .expect("the promised seat is made from its hold");
    assert!(same_bits(&row, &solo[0][0]));
    drop((second, tier));
    host::reset();
}

/// **A make refused after its prepay keeps the load's promise** (the review of 3237188c8; ADR-0067): the first model
/// has a promise held at its own part and a give-back owed ([`owe_a_give_back`]); a second seat nobody promised is
/// asked by `ensure`. The make's own ask collects the owed extent first (its hold raised by the rise), and its record is
/// then refused after the prepay, so the failure road gives back what the make mapped under the same rule. With `P` two
/// own parts and two extents, the second model's seat is then refused, and the promised seat is made with the
/// engine's bits.
///
/// The failure road's own raise cannot be reached alone: every make collects at its ask's head, and what the road
/// unmaps is only what the refused make mapped, which no promise counted; it keeps the rule as every unmapping road
/// does.
#[test]
fn a_make_refused_after_its_prepay_keeps_the_loads_promise() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    let (own, extent) = own_and_extent(a_model);
    let page = crate::placement::page_bytes();
    let exact = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        let pool = pool.expect("a pool");
        2 * (reserve - pool.record_charge(page)) + 2 * pool.partial_extent_charge(page)
    };
    as_one_budget_written(a_model, exact);
    as_one_budget_written(b_model.0.raw, exact);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    for expected in 0..2 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    let (pool, second, tier) = owe_a_give_back(a_model, || {
        assert_eq!(words.promise(a(0), WINDOW as u64).granted, 1);
    });
    assert_eq!(
        mapped_and_held(a_model),
        (2 * extent, own),
        "the free blocks hold its window"
    );
    {
        let mut held = executor::backend();
        let load = held.residents().models[&a_model];
        crate::kv_arena::refuse_next_record_for_test();
        assert!(
            crate::seat_lifecycle::ensure(&mut held, load, &[1]).is_err(),
            "the record refused after the prepay"
        );
    }
    assert_eq!(
        pool.backed_extents(),
        1,
        "the failure road unmapped the owed extent"
    );
    // exactly the promise's need: its own part and the extent the unmap took from its free blocks
    assert_eq!(
        mapped_and_held(a_model),
        (extent, own + extent),
        "the promise holds the extent"
    );
    assert!(
        !ensure_seat(&served, b_model, b_workspace),
        "the extent is the promise's"
    );
    let row = served
        .execute(0, 0, &prompts[0])
        .expect("the promised seat is made");
    assert!(same_bits(&row, &solo[0][0]));
    drop((second, tier));
    host::reset();
}

/// **A make refused after its first maps leaves the promises' exact need held** (the review of 3237188c8, Medium (a)):
/// on extents of 32 blocks with nothing backed, the first model promises a seat (its own part and the extent its
/// window needs held); a second seat nobody promised asks its own part and the next extent, and its record is refused
/// at its second plane (after the first map of its extent). The failure road unmaps the partway extent and gives the
/// grant back, and the hold is then exactly the promise's need (its own part and one extent), nothing mapped; the
/// promised seat is made with the engine's bits.
///
/// **Mutation caught:** a failure road that sets no exact hold (the refused grant's draw back on top: two own parts
/// and two extents held); a refusal at the first plane (no plane mapped before it).
#[test]
fn a_make_refused_after_its_first_maps_leaves_the_promises_exact_need_held() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    let (own, extent) = own_and_extent(a_model);
    let page = crate::placement::page_bytes();
    let exact = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 32, "an extent of one grain");
        2 * (reserve - pool.record_charge(page)) + 2 * pool.partial_extent_charge(page)
    };
    as_one_budget_written(a_model, exact);
    as_one_budget_written(b_model.0.raw, exact);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    for expected in 0..2 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    assert_eq!(words.promise(a(0), WINDOW as u64).granted, 1);
    assert_eq!(mapped_and_held(a_model), (0, own + extent));
    {
        let mut held = executor::backend();
        let load = held.residents().models[&a_model];
        crate::kv_arena::refuse_plane_map_for_test(2);
        assert!(
            crate::seat_lifecycle::ensure(&mut held, load, &[1]).is_err(),
            "refused at its second plane"
        );
        assert!(
            crate::kv_arena::planes_mapped_for_test() >= 1,
            "its first plane was mapped before the refusal"
        );
        crate::kv_arena::refuse_plane_map_for_test(0);
    }
    assert_eq!(
        mapped_and_held(a_model),
        (0, own + extent),
        "the promise's exact need, nothing mapped"
    );
    let row = served
        .execute(0, 0, &prompts[0])
        .expect("the promised seat is made");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(mapped_and_held(a_model), (own + extent, 0));
    host::reset();
}

/// **A promised seat's make refused on an exactly full `P` asks its hold once, and the ledger never refuses it** (the
/// review of f20d11cc6): on extents of 32 blocks with nothing backed, `P` is exactly one promise's hold (its own part
/// and an extent); its make is refused from its second plane. The grant goes back (its draw on the hold) before the
/// exact hold is asked, so no pending grant is counted beside its own draw: no refused hold, the hold is the promise's
/// need, nothing mapped, and the promised seat is then made with the engine's bits.
///
/// **Mutation caught:** the exact hold asked with the grant still pending (its own part counted twice: one refused
/// hold named on stderr); a road that skips the shrink (no record of it).
#[test]
fn a_promised_seats_refused_make_on_an_exactly_full_budget_asks_its_hold_once() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    let (own, extent) = own_and_extent(a_model);
    let page = crate::placement::page_bytes();
    let exact = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 32, "an extent of one grain");
        reserve - pool.record_charge(page) + pool.partial_extent_charge(page)
    };
    as_one_budget_written(a_model, exact);
    as_one_budget_written(b_model.0.raw, exact);
    let words = SeatWords::of(&served);
    assert_eq!(words.acquire(served.seat(0)), 0);
    assert_eq!(words.promise(served.seat(0), WINDOW as u64).granted, 1);
    assert_eq!(mapped_and_held(a_model), (0, own + extent), "all of P held");
    let refused = crate::seat_lifecycle::refused_make_holds_for_test();
    {
        let mut held = executor::backend();
        let load = held.residents().models[&a_model];
        crate::kv_arena::refuse_plane_map_for_test(2);
        assert!(
            crate::seat_lifecycle::ensure(&mut held, load, &[0]).is_err(),
            "refused at its second plane"
        );
        assert!(
            crate::kv_arena::planes_mapped_for_test() >= 1,
            "after its first map"
        );
        crate::kv_arena::refuse_plane_map_for_test(0);
        // the shrink ran: the budget was told, by name, in the device's group 39 record
        let record = crate::plugin::last_record();
        assert!(
            record.text().is_some_and(|text| text.starts_with(
                "the CPU could not allocate a seat its device's one byte budget had granted: "
            )),
            "{:?}",
            record.text()
        );
    }
    assert_eq!(
        crate::seat_lifecycle::refused_make_holds_for_test(),
        refused,
        "the exact hold asked once and never refused"
    );
    assert_eq!(mapped_and_held(a_model), (0, own + extent));
    let row = served
        .execute(0, 0, &prompts[0])
        .expect("the promised seat is made");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(mapped_and_held(a_model), (own + extent, 0));
    host::reset();
}

/// **Two givers in one ask: the first's in-step raise sends the ask on to the second** (the review of 3237188c8; the
/// in-step raise of f1511b164): on extents of 64 blocks, the first model has an idle seat nobody promised and a promise
/// in its one extent's free blocks (its own part held), a third model an idle seat. The second model's seat asks its
/// own part and an extent with nothing beside the holds (`P` three own parts and two extents). The first's release
/// unmaps the extent its promise counted, so its hold is raised by it at once and the ask goes on to the third's seat;
/// the second model's seat is made, and the first model's promised seat is made with the engine's bits.
///
/// **Mutation caught:** the giver's hold raised only once the ask is answered (the ask stops at the first giver and
/// the promised seat is refused at its make).
#[test]
fn two_givers_in_one_ask_the_first_raises_its_hold_before_the_second_is_asked() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(256 << 10);
    let mut served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    let (c_model, c_workspace) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    let (own, extent) = own_and_extent(a_model);
    assert!(own >= extent, "an own part no smaller than an extent");
    let page = crate::placement::page_bytes();
    let exact = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 64, "an extent of two grains");
        3 * (reserve - pool.record_charge(page)) + 2 * pool.partial_extent_charge(page)
    };
    for model in [a_model, b_model.0.raw, c_model.0.raw] {
        as_one_budget_written(model, exact);
    }
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    for expected in 0..2 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    {
        let mut held = executor::backend();
        let load = held.residents().models[&a_model];
        crate::seat_lifecycle::ensure(&mut held, load, &[0]).expect("the first's idle seat");
    }
    assert_eq!(words.promise(a(1), WINDOW as u64).granted, 1);
    assert!(
        ensure_seat(&served, c_model, c_workspace),
        "the third's idle seat"
    );
    assert!(
        ensure_seat(&served, b_model, b_workspace),
        "the second's seat by both givers"
    );
    assert_eq!(
        (made_seats(a_model), made_seats(c_model.0.raw)),
        (0, 0),
        "both idle seats given back"
    );
    assert_eq!(
        mapped_and_held(a_model),
        (0, own + extent),
        "the promise holds the extent"
    );
    let row = served
        .execute(1, 0, &prompts[0])
        .expect("the promised seat is made");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(mapped_and_held(a_model), (own + extent, 0));
    host::reset();
}

/// **Under a shared budget a promise holds its seat against the device's room as it holds its record
/// in `P`** (ABI 50, the memory plan's A12; "a record must fit both" at the promise; ADR-0069 step 2a: the
/// hold is one, in `P`, and the device's one ledger holds it to the room): with `P` holding ten records and
/// the room stated at two seats and a half past the device's promises, two seats are promised (each holding
/// its record, the first included: C2.2), a third, which `P` would hold, is not granted with nothing taken
/// (the ledger and the hold as they were, its promise back), and both promised seats step without a `BUSY`,
/// the second drawing the hold its promise made, with the engine's bits.
///
/// **Mutation caught:** a promise that checks `P` alone (the third is granted and its step is `BUSY`),
/// or a step that asks the room again for what the promise holds.
#[test]
fn under_a_shared_budget_a_promise_holds_its_seat_against_the_devices_room_too() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    let reserve = as_one_budget_of(a_model, 2, |reserve| 10 * reserve);
    as_one_budget_of(b_model.0.raw, 2, |reserve| 10 * reserve);
    assert!(budget_figures(a_model).0.2, "one budget shared");
    {
        let mut held = executor::backend();
        let room = held.promised_memory() + 2 * reserve + reserve / 2;
        held.set_physical_room_for_test(Some(Some(room)));
    }
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    for expected in 0..3 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    assert_eq!(
        words.promise(a(0), WINDOW as u64).granted,
        1,
        "the first seat"
    );
    let (_, (_, promised), _) = budget_figures(a_model);
    assert_eq!(
        promised,
        promise_held(a_model, 1),
        "the first seat is a record too (C2.2)"
    );
    assert_eq!(
        words.promise(a(1), WINDOW as u64).granted,
        1,
        "one seat more"
    );
    let before = budget_figures(a_model);
    assert_eq!(
        ((before.0).1, (before.1).1),
        (promise_held(a_model, 2), promise_held(a_model, 2)),
        "held in P and the ledger"
    );
    let refused = words.promise(a(2), WINDOW as u64);
    // refused by the ledger, answered with the blocks `P` still holds for the load: eight records beside the hold
    assert_eq!(
        (refused.granted, refused.blocks_available),
        (0, 8 * (WINDOW as u64).div_ceil(16))
    );
    assert_eq!(budget_figures(a_model), before, "nothing taken");
    {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        assert_eq!(
            held.residents().loads[&load].promises[2],
            0,
            "the promise back"
        );
    }
    for slot in 0..2 {
        let row = served
            .execute(slot, 0, &prompts[0])
            .expect("a promised seat steps");
        assert!(same_bits(&row, &solo[0][0]), "seat {slot}");
    }
    let after = budget_figures(a_model);
    assert_eq!(after.2, before.2, "the step drew the promise's reservation");
    assert_eq!((after.1).1, 0);
    assert_eq!(
        (after.0).0,
        2 * reserve + extents_past(a_model, 2),
        "both records mapped"
    );
    host::reset();
}

/// **A word naming several seats makes all or none of them under a shared budget** (ABI 50, A12): with
/// `P` two records and a half, a prompt word over three ids acquired alone makes two records (every seat
/// one, C2.2) and cannot make the third; it is `BUSY`, and both seats it made are unmade again with
/// their ids kept, nothing left mapped, held or reserved; the same word over two seats then runs.
///
/// **Mutation caught:** a rollback that gives a seat acquired before back whole (its id lost), or one
/// that keeps a made seat.
#[test]
fn under_a_shared_budget_a_word_over_several_seats_makes_all_or_none() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    as_one_budget_of(a_model, 2, |reserve| 2 * reserve + reserve / 2);
    as_one_budget_of(b_model.0.raw, 2, |reserve| 2 * reserve + reserve / 2);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    for expected in 0..3 {
        assert_eq!(
            words.acquire(SeatContextRepr {
                slot: 0,
                ..template
            }),
            expected
        );
    }
    let before = budget_figures(a_model);
    let chunk = &prompts[0][..16];
    assert_eq!(
        served.prefill(&[
            (0, true, 0, chunk),
            (1, true, 0, chunk),
            (2, true, 0, chunk)
        ]),
        Err(Status::BUSY)
    );
    assert_eq!(made_seats(a_model), 0, "every seat it made unmade again");
    assert_eq!(
        budget_figures(a_model),
        before,
        "nothing mapped, held or reserved"
    );
    {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        assert_eq!(
            held.residents().loads[&load]
                .acquired
                .iter()
                .filter(|live| **live)
                .count(),
            3,
            "the ids kept"
        );
    }
    served
        .prefill(&[(0, true, 0, chunk), (1, true, 0, chunk)])
        .expect("two seats fit");
    assert_eq!(made_seats(a_model), 2);
    host::reset();
}

/// **The prefix words meet a seat whose record went back as an empty seat and give it back after a
/// miss** (ABI 50, A12): a seat released to nothing under a shared budget is a miss to park and to
/// publish; an attach and an unpark of a handle nobody holds make it, miss, and give it back; an attach
/// of a published prefix and an unpark of a parked seat make it and stand at their positions.
///
/// **Mutation caught:** a miss that leaves the seat made (its record lost to the other workspace), or a
/// park or publish that answers `BUSY` for the seat with no buffers.
#[test]
#[allow(clippy::too_many_lines)]
fn the_prefix_words_meet_a_trimmed_seat_and_give_it_back_after_a_miss() {
    use tenta_device::plugin::repr::PrefixShareRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let mut served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    let reserve = as_one_budget_of(a_model, 2, |reserve| 10 * reserve);
    as_one_budget_of(b_model.0.raw, 2, |reserve| 10 * reserve);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    for expected in 0..2 {
        assert_eq!(
            words.acquire(SeatContextRepr {
                slot: 0,
                ..template
            }),
            expected
        );
    }
    served
        .prefill(&[(0, false, 0, &prompts[0][..256])])
        .expect("seat 0 holds 256 positions");
    promised_whole(&served, 1);
    served
        .execute(1, 0, &prompts[0][..16])
        .expect("seat 1 made");
    served.release(1).expect("released");
    // **seat 1's record is the workspace's one spare** (ADR-0069 step 4; before, seat 1 gave its buffers and its record
    // back, seat 0 alone made with its record): seat 0 and the spare made, both records mapped; a miss gives the spare
    // back as a spare, and a word that stands seat 1 at positions takes it
    let trimmed = || {
        assert_eq!(made_seats(a_model), 2, "seat 0 and the spare");
        assert_eq!(
            budget_figures(a_model).0.0,
            2 * reserve + extents_past(a_model, 2),
            "seat 0's record and the spare's"
        );
    };
    trimmed();
    served.budget(1 << 30).expect("a park budget");
    assert_eq!(
        served.park(&served.prefix(1, 9, 16)),
        Ok(0),
        "nothing to park"
    );
    let snapshots = served.tables.recurrent_snapshots.table;
    status((snapshots.set_snapshot_budget.unwrap())(
        &served.seat(0),
        64 << 20,
    ))
    .expect("a snapshot budget");
    let sharing = served.tables.cache_sharing.table;
    let share = |slot: u32, handle: u64| PrefixShareRepr {
        struct_size: std::mem::size_of::<PrefixShareRepr>(),
        security: served.world.security,
        device_incarnation: served.device.generation(),
        model: served.model,
        workspace: served.workspace,
        slot,
        scope: PrefixShareRepr::SCOPE_CONTEXT,
        handle,
        positions: 256,
        owner_tenant: 1,
        owner_context: 5,
    };
    let publish = |word: &PrefixShareRepr| {
        answered(7_u32, |out| (sharing.publish_prefix.unwrap())(word, out))
    };
    let attach =
        |word: &PrefixShareRepr| answered(7_u64, |out| (sharing.attach_prefix.unwrap())(word, out));
    assert_eq!(publish(&share(1, 7)), Ok(0), "nothing to publish");
    trimmed();
    assert_eq!(publish(&share(0, 7)), Ok(1));
    assert_eq!(attach(&share(1, 99)), Ok(0), "a handle nobody holds");
    trimmed();
    assert_eq!(attach(&share(1, 7)), Ok(256));
    assert_eq!(made_seats(a_model), 2);
    assert_eq!(
        budget_figures(a_model).0.0,
        2 * reserve + extents_past(a_model, 2)
    );
    served.release(1).expect("released");
    trimmed();
    assert_eq!(
        served.park(&served.prefix(0, 11, 256)),
        Ok(1),
        "seat 0 parked"
    );
    assert_eq!(
        served.unpark(&served.prefix(1, 12, 0)),
        Ok(0),
        "a handle nobody parked"
    );
    trimmed();
    assert_eq!(served.unpark(&served.prefix(1, 11, 0)), Ok(256));
    assert_eq!(made_seats(a_model), 2);
    host::reset();
}

/// **A decoder and an encoder on the one CPU share its one budget** (ABI 50, A12; the host creates a
/// backend a source row, each a registration of the one incarnation): the decoder alone makes two seats
/// at `acquire_seat`; the encoder's begin under the same `P` joins the device's budget with its two
/// requests' caches and, the budget shared now, gives the decoder's empty seat back and keeps its last one
/// mapped (the join's sweep and its hysteresis; every seat a record, C2.2); the decoder's promise past what the caches leave is not granted; the encoder's
/// release (model and workspace, `collect_released`) gives every record back, the decoder alone again
/// with the whole of `P`.
///
/// **Mutation caught:** no sweep at the join (the decoder's empty seat keeps its record), the caches
/// left out of the device's budget (the decoder's promise is granted), or a released workspace that
/// keeps its account.
#[test]
#[allow(clippy::too_many_lines)]
fn a_decoder_and_an_encoder_on_the_cpu_share_its_one_budget() {
    use tenta_device::plugin::repr::WorkspacePolicyRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    // the encoder's fixture, a registration of the served hybrid's backend, and its caches under one budget
    let mut f = {
        let mut held = executor::backend();
        crate::encoder_load::tests::fixture(&mut held)
    };
    let caches =
        2 * crate::encoder_sizing::cache_charge(&f.snapshot.shape, f.policy.selected_context, page)
            .expect("a cache");
    // `P`: the caches, two records and a half
    let reserve = {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        crate::hybrid_resident::seat_charges(&held.residents().loads[&load])
            .expect("a seat's charge")
            .0
    };
    let p = caches + 2 * reserve + reserve / 2;
    as_one_budget(a_model, |_| p);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    // alone: two seats made at acquire_seat, two records (every seat one, C2.2), each promised its window and given
    // the promise back, as a served request leaves it: a whole record, the case the hysteresis is for
    for expected in 0..2 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    for slot in 0..2 {
        whole_and_idle(&words, a(slot));
    }
    assert_eq!(made_seats(a_model), 2);
    assert_eq!(
        budget_figures(a_model).0.0,
        2 * reserve + extents_past(a_model, 2)
    );
    // the encoder joins under the same `P`: the budget is shared and the decoder's empty record goes back
    f.policy.pool_kind = WorkspacePolicyRepr::POOL_ONE_BUDGET;
    f.policy.pool_value = decoder_p(a_model);
    let (pair, model) = {
        let mut held = executor::backend();
        crate::encoder_load::tests::sealed(&mut held, &f)
    };
    let encoder_mapped = || {
        let held = executor::backend();
        let row = &held.residents().loads[&pair.load.0.raw];
        row.budget_account
            .as_ref()
            .expect("an account")
            .own_mapped()
    };
    assert_eq!(encoder_mapped(), caches);
    assert!(budget_figures(a_model).0.2, "shared");
    assert_eq!(
        made_seats(a_model),
        1,
        "the join's sweep gave one empty seat back and kept the workspace's last (hysteresis)"
    );
    assert_eq!(
        budget_figures(a_model).0.0,
        reserve + extents_past(a_model, 1)
    );
    // the placement report reads the device's budget: the free blocks are what the kept seat and the record `P` still
    // holds for the decoder can hold (two windows of 20 blocks), the cache what its seats hold (the kept seat), and the
    // encoder's cache its two requests' caches
    let report = |seat: &SeatContextRepr| {
        crate::encoder_runtime::capacity(&executor::backend(), seat)
            .expect("get_seat_capacity")
            .1
    };
    let decoder = report(&a(0));
    let window = (WINDOW as u64).div_ceil(16);
    assert_eq!(
        (decoder.free, decoder.cache_bytes),
        (2 * window, reserve + extents_past(a_model, 1)),
        "the kept seat is what the decoder holds"
    );
    assert_eq!(
        decoder.blocks,
        window * u64::from(SEATS),
        "the address range"
    );
    let encoder_seat = SeatContextRepr {
        model,
        workspace: pair.workspace,
        device_incarnation: f.context.device_incarnation,
        security: f.context.security,
        ..a(0)
    };
    assert_eq!(report(&encoder_seat).cache_bytes, caches);
    // the decoder's promises: the kept seat, one record, and no third beside the caches
    assert_eq!(words.promise(a(0), WINDOW as u64).granted, 1);
    assert_eq!(words.promise(a(1), WINDOW as u64).granted, 1);
    assert_eq!(
        budget_figures(a_model).0.1,
        promise_held(a_model, 1),
        "one record held ahead beside the kept seat"
    );
    assert_eq!(words.acquire(a(0)), 2);
    assert_eq!(
        words.promise(a(2), WINDOW as u64).granted,
        0,
        "the caches hold the rest"
    );
    // the encoder leaves: every record goes back, and the decoder has the whole of `P`
    {
        let mut held = executor::backend();
        crate::encoder_load::release(
            &mut held,
            model.0.raw,
            &f.context,
            false,
            model.generation(),
        )
        .expect("the model released");
        crate::encoder_load::release(
            &mut held,
            pair.workspace.0.raw,
            &f.context,
            true,
            pair.workspace.generation(),
        )
        .expect("the workspace released");
    }
    let ((mapped, ahead, shared, reach), _, _) = budget_figures(a_model);
    assert!(!shared, "alone again");
    assert_eq!(reach, decoder_p(a_model) / page * page);
    assert_eq!(
        (mapped, ahead),
        (reserve + extents_past(a_model, 1), promise_held(a_model, 1))
    );
    assert_eq!(
        words.promise(a(2), WINDOW as u64).granted,
        1,
        "alone, the promise stands"
    );
    host::reset();
}

/// **The placement ledger counts the seats made, not the ids acquired** (ABI 50, A12): under a shared
/// budget `acquire_seat` hands out ids with no buffers, and `get_placement_ledger` answers (it had
/// answered `INVALID`, "CPU cache exceeds workspace backing", counting an id's cache that was never
/// allocated) with no cache for ids alone, then one seat's cache and two as the words make them.
///
/// **Mutation caught:** the cache counted over the acquired ids.
#[test]
fn under_a_shared_budget_the_placement_ledger_counts_the_seats_made() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let mut served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    as_one_budget_of(a_model, 2, |reserve| 10 * reserve);
    as_one_budget_of(b_model.0.raw, 2, |reserve| 10 * reserve);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    for expected in 0..2 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    let ledger = || {
        crate::encoder_runtime::ledger(&executor::backend(), &a(0))
            .expect("the placement ledger answers")
    };
    assert_eq!(ledger().cache, 0, "ids alone hold no cache");
    served
        .execute(0, 0, &prompts[0][..16])
        .expect("seat 0 made");
    let one = ledger().cache;
    assert!(one > 0);
    served
        .execute(1, 0, &prompts[0][..16])
        .expect("seat 1 made");
    assert_eq!(ledger().cache, 2 * one);
    host::reset();
}

/// **A step on a seat nobody promised takes no other seat's hold** (ABI 50, A12): with `P` four records
/// and both workspaces' promises holding all of it (each two records ahead, every seat one: C2.2), a step
/// on the first workspace's unpromised third seat is `BUSY` with nothing taken and its hold whole, and
/// the promised second seat then steps, drawing its own hold, with the engine's bits.
///
/// **Mutation caught:** an unpromised seat granted from the load's own hold (it steps, and the promised
/// seat's step is then `BUSY`).
#[test]
fn under_a_shared_budget_an_unpromised_step_takes_no_promised_hold() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    let reserve = as_one_budget_of(a_model, 2, |reserve| 4 * reserve);
    as_one_budget_of(b_model.0.raw, 2, |reserve| 4 * reserve);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    let b = |slot: u32| SeatContextRepr {
        slot,
        model: b_model,
        workspace: b_workspace,
        ..template
    };
    for expected in 0..3 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    for expected in 0..2 {
        assert_eq!(words.acquire(b(0)), expected);
    }
    for seat in [a(0), a(1), b(0), b(1)] {
        assert_eq!(words.promise(seat, WINDOW as u64).granted, 1);
    }
    assert_eq!(
        budget_figures(a_model).0.1,
        promise_held(a_model, 2),
        "the first's records held ahead"
    );
    served.execute(0, 0, &prompts[0]).expect("a promised seat");
    let before = budget_figures(a_model);
    assert_eq!(
        served.execute(2, 0, &prompts[0]),
        Err(Status::BUSY),
        "a seat nobody promised finds no room beside the holds"
    );
    assert_eq!(
        budget_figures(a_model),
        before,
        "nothing taken, the hold whole"
    );
    assert_eq!(made_seats(a_model), 1);
    let row = served
        .execute(1, 0, &prompts[0])
        .expect("the promised seat draws its own hold");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(
        (budget_figures(a_model).0.0, budget_figures(a_model).0.1),
        (2 * reserve + extents_past(a_model, 2), 0)
    );
    host::reset();
}

/// **Under a shared budget only a promise that raises the load's holds can be refused** (ABI 50, A12):
/// with the load's hold short of what its promises need and the device's room left at its unbacked promises (a
/// machine whose memory went elsewhere), a top-up of a made seat and of a seat already promised are granted as they
/// always were, and only a new promise on a seat with neither buffers nor a promise, which needs a new record held
/// against the room, is not granted, with nothing taken.
///
/// **Mutation caught:** a promise refused because the load's restated holds are short (the top-ups are
/// refused).
#[test]
fn under_a_shared_budget_only_a_promise_that_raises_the_holds_is_refused() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let mut served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    as_one_budget_of(a_model, 2, |reserve| 10 * reserve);
    as_one_budget_of(b_model.0.raw, 2, |reserve| 10 * reserve);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    for expected in 0..3 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    assert_eq!(words.promise(a(0), 64).granted, 1);
    assert_eq!(words.promise(a(1), 64).granted, 1);
    served
        .execute(0, 0, &prompts[0][..16])
        .expect("seat 0 made");
    // the load's hold goes short and the device's room is left at its unbacked promises (a machine whose memory went
    // elsewhere)
    {
        let mut held = executor::backend();
        let load = held.residents().models[&a_model];
        let account = held.residents().loads[&load]
            .budget_account
            .as_ref()
            .expect("an account");
        assert_eq!(account.held_ahead(), promise_held_of(&held, a_model, 1));
        // the load's hold goes short of what its promises need, and the room has nothing past the promises left
        account.hold_ahead(0).expect("a smaller hold");
        let promised = held.promised_memory();
        held.set_physical_room_for_test(Some(Some(promised)));
    }
    assert_eq!(
        words.promise(a(0), WINDOW as u64).granted,
        1,
        "a made seat's top-up"
    );
    assert_eq!(
        words.promise(a(1), WINDOW as u64).granted,
        1,
        "a promised seat's top-up"
    );
    let before = budget_figures(a_model);
    assert_eq!(
        words.promise(a(2), WINDOW as u64).granted,
        0,
        "a new seat the ledger cannot hold"
    );
    assert_eq!(budget_figures(a_model), before, "nothing taken");
    host::reset();
}

/// Tests: the served hybrid and a second one on its device, both one-budget under `P` (of a seat's
/// charge), with `a` promising `a_seats` seats and `b` promising `b_seats`, every id acquired alone.
/// Answers the seat's charge and the second's handles.
fn shared_with_promises(
    served: &Served,
    p: impl Fn(u64) -> u64 + Copy,
    a_ids: u32,
    a_promised: u32,
    b_promised: u32,
) -> (u64, ModelHandle, WorkspaceHandle) {
    let (b_model, b_workspace) = second_hybrid(served);
    let reserve = as_one_budget_of(served.model.0.raw, 2, p);
    as_one_budget_of(b_model.0.raw, 2, p);
    let words = SeatWords::of(served);
    let template = served.seat(0);
    for expected in 0..a_ids {
        assert_eq!(words.acquire(template), expected);
    }
    let b = SeatContextRepr {
        model: b_model,
        workspace: b_workspace,
        ..template
    };
    for expected in 0..b_promised {
        assert_eq!(words.acquire(b), expected);
    }
    for slot in 0..a_promised {
        assert_eq!(
            words
                .promise(SeatContextRepr { slot, ..template }, WINDOW as u64)
                .granted,
            1
        );
    }
    for slot in 0..b_promised {
        assert_eq!(
            words
                .promise(SeatContextRepr { slot, ..b }, WINDOW as u64)
                .granted,
            1
        );
    }
    (reserve, b_model, b_workspace)
}

/// **A step on a seat nobody promised leaves every promise its seat, the first one included** (ABI 50,
/// A12; the host attaches a prefix before it promises, and a joining decoder starts with no seat
/// made): with `P` four records and two seats promised on each workspace (every seat a record, C2.2),
/// the first workspace's unpromised third seat is `BUSY` with nothing taken even though no seat of it
/// is made, and both promised seats then step with the engine's bits; with `P` five records the
/// unpromised seat steps, and both promised seats still do.
///
/// **Mutation caught:** an unpromised seat granted from the promised seats' holds (a promised seat is
/// then `BUSY`).
#[test]
fn under_a_shared_budget_an_unpromised_first_make_leaves_the_promises_their_seats() {
    let _lock = host::plugin_lock();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    for (records, unpromised_steps) in [(4, false), (5, true)] {
        host::reset();
        let mut served = Served::open();
        let a_model = served.model.0.raw;
        shared_with_promises(&served, |reserve| records * reserve, 3, 2, 2);
        let before = budget_figures(a_model);
        let unpromised = served.execute(2, 0, &prompts[0]);
        if unpromised_steps {
            assert!(same_bits(&unpromised.expect("room for it"), &solo[0][0]));
        } else {
            assert_eq!(unpromised, Err(Status::BUSY), "no room beside the promises");
            assert_eq!(budget_figures(a_model), before, "nothing taken");
            assert_eq!(made_seats(a_model), 0);
        }
        for slot in 0..2 {
            let row = served
                .execute(slot, 0, &prompts[0])
                .expect("a promised seat steps");
            assert!(
                same_bits(&row, &solo[0][0]),
                "P {records} records, seat {slot}"
            );
        }
    }
    host::reset();
}

/// **A prefix word on a seat with no buffers under a shared budget answers a miss before it asks for a
/// record** (ABI 50, A12): with `P` held whole by the other workspace's promises, an attach of a handle
/// nobody holds, of one whose scope does not admit the request and of one that would attach, and an
/// unpark of a handle nobody parked and of one parked, all answer `0` (a miss, never `BUSY`, so the host
/// keeps its cached prefix and promises and gives room back as for any miss), nothing made; once a
/// record is free the attach answers its positions.
///
/// **Mutation caught:** the seat made before the handle is looked up, or a shortfall answered `BUSY`.
#[test]
#[allow(clippy::too_many_lines)]
fn under_a_shared_budget_a_prefix_word_answers_a_miss_before_it_asks_for_a_record() {
    use tenta_device::plugin::repr::PrefixShareRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let served = Served::open();
    let a_model = served.model.0.raw;
    // `P` four records: the other workspace's three promises hold three, seat 0 the fourth (every seat a record, C2.2)
    let (_, b_model, b_workspace) = shared_with_promises(&served, |reserve| 4 * reserve, 2, 0, 3);
    served
        .prefill(&[(0, false, 0, &prompts[0][..256])])
        .expect("seat 0 holds 256 positions");
    let snapshots = served.tables.recurrent_snapshots.table;
    status((snapshots.set_snapshot_budget.unwrap())(
        &served.seat(0),
        64 << 20,
    ))
    .expect("a snapshot budget");
    served.budget(1 << 30).expect("a park budget");
    let sharing = served.tables.cache_sharing.table;
    let share = |slot: u32, handle: u64, context: u64| PrefixShareRepr {
        struct_size: std::mem::size_of::<PrefixShareRepr>(),
        security: served.world.security,
        device_incarnation: served.device.generation(),
        model: served.model,
        workspace: served.workspace,
        slot,
        scope: PrefixShareRepr::SCOPE_CONTEXT,
        handle,
        positions: 256,
        owner_tenant: 1,
        owner_context: context,
    };
    let publish = |word: &PrefixShareRepr| {
        answered(7_u32, |out| (sharing.publish_prefix.unwrap())(word, out))
    };
    let attach =
        |word: &PrefixShareRepr| answered(7_u64, |out| (sharing.attach_prefix.unwrap())(word, out));
    assert_eq!(publish(&share(0, 7, 5)), Ok(1));
    assert_eq!(served.park(&served.prefix(0, 11, 256)), Ok(1));
    let before = budget_figures(a_model);
    assert_eq!(attach(&share(1, 99, 5)), Ok(0), "a handle nobody holds");
    assert_eq!(
        attach(&share(1, 7, 6)),
        Ok(0),
        "a scope that does not admit it"
    );
    assert_eq!(attach(&share(1, 7, 5)), Ok(0), "no record for it: a miss");
    assert_eq!(
        served.unpark(&served.prefix(1, 12, 0)),
        Ok(0),
        "nothing parked"
    );
    assert_eq!(
        served.unpark(&served.prefix(1, 11, 0)),
        Ok(0),
        "no record for it: a miss"
    );
    assert_eq!(made_seats(a_model), 1, "nothing made");
    assert_eq!(budget_figures(a_model), before, "nothing taken");
    // the other workspace gives a promise back: the attach has its record
    let words = SeatWords::of(&served);
    let b = SeatContextRepr {
        slot: 2,
        model: b_model,
        workspace: b_workspace,
        ..served.seat(0)
    };
    assert_eq!(words.promise(b, 0).granted, 1);
    // with a record free, a miss on a seat nobody acquired still makes and acquires nothing: the handle is looked up first
    assert_eq!(attach(&share(3, 99, 5)), Ok(0));
    assert_eq!(served.unpark(&served.prefix(3, 12, 0)), Ok(0));
    {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        assert!(
            !held.residents().loads[&load].acquired[3],
            "nothing acquired for a miss"
        );
    }
    assert_eq!(attach(&share(1, 7, 5)), Ok(256));
    assert_eq!(made_seats(a_model), 2);
    host::reset();
}

/// **A panic of a seat's allocation takes nothing** (ABI 50, A12): an injected fault in the allocation
/// of a seat nobody promised leaves the ledger, the account and the hold as they were, and in a word
/// over two seats the first, already made, is given back too (all or none on an unwind).
///
/// **Mutation caught:** the panic's ledger refund dropped, or the unwind skipping the rollback.
#[test]
fn a_panic_in_a_seat_allocation_takes_nothing() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let mut served = Served::open();
    let a_model = served.model.0.raw;
    shared_with_promises(&served, |reserve| 10 * reserve, 3, 0, 0);
    served
        .execute(0, 0, &prompts[0][..16])
        .expect("seat 0 made");
    let before = budget_figures(a_model);
    let fault = crate::seat_lifecycle::tests_fault::panic_at_allocation(1);
    assert!(
        served.execute(1, 0, &prompts[0][..16]).is_err(),
        "the fault answers"
    );
    assert_eq!(budget_figures(a_model), before, "the panic took nothing");
    assert_eq!(made_seats(a_model), 1);
    drop(fault);
    let fault = crate::seat_lifecycle::tests_fault::panic_at_allocation(2);
    let chunk = &prompts[0][..16];
    assert!(
        served
            .prefill(&[(1, true, 0, chunk), (2, true, 0, chunk)])
            .is_err()
    );
    assert_eq!(
        made_seats(a_model),
        1,
        "the seat made before the fault given back"
    );
    assert_eq!(budget_figures(a_model), before);
    drop(fault);
    host::reset();
}

/// **A grant the step does not map goes back to the device's budget** (ABI 50, A12): a seat nobody
/// promised is granted its record, then its allocation is refused; the step is `BUSY` and the
/// account's reach is what it was (the grant cancelled, not left pending).
///
/// **Mutation caught:** a dropped grant that is not cancelled (the reach falls by a record).
#[test]
fn a_grant_the_step_does_not_map_goes_back_to_the_device_budget() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let mut served = Served::open();
    let a_model = served.model.0.raw;
    shared_with_promises(&served, |reserve| 10 * reserve, 2, 0, 0);
    served
        .execute(0, 0, &prompts[0][..16])
        .expect("seat 0 made");
    let before = budget_figures(a_model);
    let refused = crate::seat_lifecycle::tests_fault::refuse_at_allocation(1);
    assert_eq!(served.execute(1, 0, &prompts[0][..16]), Err(Status::BUSY));
    drop(refused);
    assert_eq!(budget_figures(a_model), before, "the grant went back");
    host::reset();
}

/// **A release of a seat nobody acquired gives its promise back only under one budget** (ABI 50, A12):
/// under every other pool kind the word is what it was, the promise and the blocks it records kept; under
/// one budget the promise and its holds are given back.
///
/// **Mutation caught:** the one-budget give-back applied to every pool kind.
#[test]
fn a_release_of_a_seat_nobody_acquired_gives_its_promise_back_only_under_one_budget() {
    let _lock = host::plugin_lock();
    for one_budget in [false, true] {
        host::reset();
        let served = Served::open();
        let a_model = served.model.0.raw;
        if one_budget {
            as_one_budget(a_model, |reserve| 10 * reserve);
        }
        let figures = || {
            let held = executor::backend();
            let load = held.residents().models[&a_model];
            let row = &held.residents().loads[&load];
            (row.promises[1], row.held[1])
        };
        {
            let mut held = executor::backend();
            let load = held.residents().models[&a_model];
            let row = held.residents_mut().loads.get_mut(&load).expect("the load");
            row.acquired[1] = false;
            row.hybrid_seats[1] = None;
            row.promises[1] = 3;
        }
        served.release(1).expect("released");
        assert_eq!(
            figures(),
            if one_budget { (0, 0) } else { (3, 0) },
            "one budget {one_budget}"
        );
    }
    host::reset();
}

/// **The begin that shares the budget holds the promises made alone** (ABI 50, A12): a decoder alone
/// on the device promises a seat it has not made (its record held ahead in `P`, the device's one ledger,
/// ADR-0069 step 2a), its hold then standing short of it; an encoder's begin under the same `P` makes the budget
/// shared, and the sweep states the decoder's holds again, so the promised seat's record is held before anyone could
/// take it.
///
/// **Mutation caught:** the sweep trimming without settling (the promise keeps no hold).
#[test]
fn the_begin_that_shares_the_budget_holds_the_promises_made_alone() {
    use tenta_device::plugin::repr::WorkspacePolicyRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let a_model = served.model.0.raw;
    let mut f = {
        let mut held = executor::backend();
        crate::encoder_load::tests::fixture(&mut held)
    };
    as_one_budget(a_model, |reserve| 1 << 40 | reserve);
    let p = {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        held.residents().loads[&load].policy.pool_value
    };
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    assert_eq!(words.acquire(a(0)), 0, "alone: made at acquire");
    // seat 0 promised too, so it holds something and no spare record stands beside seat 2's promise when the budget is
    // shared (ADR-0069 step 4: a spare serves a promise with no hold of its own)
    assert_eq!(
        words.promise(a(0), WINDOW as u64).granted,
        1,
        "seat 0's own"
    );
    assert_eq!(
        words.promise(a(2), WINDOW as u64).granted,
        1,
        "a promise on a seat not made"
    );
    assert_eq!(
        budget_figures(a_model).1.1,
        promise_held(a_model, 1),
        "alone, its record held in P"
    );
    // its hold stands smaller than its promise needs (as one is where it could not be raised): the sweep of the begin
    // that shares the budget states it again
    {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        held.residents().loads[&load]
            .budget_account
            .as_ref()
            .expect("an account")
            .hold_ahead(0)
            .expect("a smaller hold");
    }
    assert_eq!(budget_figures(a_model).1.1, 0);
    f.policy.pool_kind = WorkspacePolicyRepr::POOL_ONE_BUDGET;
    f.policy.pool_value = p;
    let _sealed = {
        let mut held = executor::backend();
        crate::encoder_load::tests::sealed(&mut held, &f)
    };
    assert!(budget_figures(a_model).0.2, "shared");
    assert_eq!(
        budget_figures(a_model).1.1,
        promise_held(a_model, 1),
        "the promise's record held again by the sweep"
    );
    assert_eq!(
        budget_figures(a_model).0.1,
        promise_held(a_model, 1),
        "and its record in P"
    );
    host::reset();
}

/// **Under one budget a retired last seat leaves the begin's tables alone, and the next step moves the figures
/// by exactly one seat** (ABI 50, A12, the memory contract's C2.2): the begin reserved no seat, so retiring
/// the only made seat takes nothing back into the workspace's reservation (no seat is re-reserved as the
/// begin's), and the next step on a seat nobody promised reserves one whole seat, the ledger and the
/// load's figures moving together.
///
/// **Mutation caught:** a retire that reserves the begin's seat again under one budget, or a step whose
/// figures and ledger move by different amounts.
#[test]
fn under_one_budget_a_retired_last_seat_leaves_the_tables_and_a_step_moves_one_seat() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let mut served = Served::open();
    let a_model = served.model.0.raw;
    let reserve = shared_with_promises(&served, |reserve| 10 * reserve, 2, 0, 0).0;
    let tables =
        crate::hybrid_resident::id_tables(u64::from(SEATS), crate::placement::page_bytes())
            .expect("the id tables");
    promised_whole(&served, 0);
    served
        .execute(0, 0, &prompts[0][..16])
        .expect("seat 0 made");
    served.release(0).expect("released");
    let api = served.tables.seat_lifecycle.table;
    assert_eq!((api.retire_seat.unwrap())(&served.seat(0)), Status::OK);
    // **the released seat's record is the workspace's spare** (ADR-0069 step 4): its other acquired seats could take it,
    // so the retire keeps it (before: no seat made, the begin's tables alone), and nothing is re-reserved as the begin's
    let short = budget_figures(a_model);
    assert_eq!(made_seats(a_model), 1, "the spare kept");
    assert_eq!(
        (short.1).0,
        tables + reserve,
        "the begin's tables and the spare's record, no seat re-reserved"
    );
    // the next step on a seat nobody promised takes the spare: the ledger and the load's figures do not move (before:
    // they moved together by one whole seat, reserved and mapped in P)
    served
        .execute(1, 0, &prompts[0][..16])
        .expect("seat 1 made");
    let after = budget_figures(a_model);
    let workspace = (after.1).0 + (after.1).1 - (short.1).0 - (short.1).1;
    assert_eq!(
        after.2 - short.2,
        workspace,
        "the ledger moved by what the load's figures moved by"
    );
    assert_eq!(workspace, 0, "the spare taken, nothing reserved");
    assert_eq!(
        (after.0).0,
        reserve + extents_past(a_model, 1),
        "and its record mapped in P"
    );
    host::reset();
}

/// **A seat trimmed while the budget was shared answers a shortfall as a miss after the other
/// workspace leaves** (ABI 50, A12): the seat's record went back while shared; once alone, with `P`
/// held by the workspace's own promise, an attach of a handle that would attach and an unpark of a
/// parked one find no record for it and answer `0`, not `BUSY`.
///
/// **Mutation caught:** the miss road decided by the budget being shared now (the words answer `BUSY`).
#[test]
fn a_seat_trimmed_while_shared_answers_a_shortfall_as_a_miss_once_alone() {
    use tenta_device::plugin::repr::PrefixShareRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let mut served = Served::open();
    let a_model = served.model.0.raw;
    // `P` two records and a half: seat 0's and seat 2's promise, half a record left
    let (_, b_model, _) =
        shared_with_promises(&served, |reserve| 2 * reserve + reserve / 2, 3, 0, 0);
    served
        .prefill(&[(0, false, 0, &prompts[0][..256])])
        .expect("seat 0 holds 256 positions");
    promised_whole(&served, 1);
    served
        .execute(1, 0, &prompts[0][..16])
        .expect("seat 1 made");
    served
        .release(1)
        .expect("released: its record is the workspace's one spare");
    // (ADR-0069 step 4: the released seat's record kept as the one spare, seat 0 and it made; before, it went back and
    // seat 0 alone was made)
    assert_eq!(made_seats(a_model), 2);
    let words = SeatWords::of(&served);
    assert_eq!(
        words
            .promise(
                SeatContextRepr {
                    slot: 2,
                    ..served.seat(0)
                },
                WINDOW as u64
            )
            .granted,
        1,
        "seat 2's promise holds the record"
    );
    // the other workspace leaves: alone now
    {
        let mut held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        let row = held.residents_mut().loads.get_mut(&load).expect("the load");
        // its key/value pool holds the account no more either (a leaving workspace's seats are gone)
        if let Some(pool) = row.kv_pool.as_ref() {
            pool.adopt_account(None).expect("no account refuses");
        }
        row.budget_account = None;
    }
    assert!(!budget_figures(a_model).0.2, "alone");
    let snapshots = served.tables.recurrent_snapshots.table;
    status((snapshots.set_snapshot_budget.unwrap())(
        &served.seat(0),
        64 << 20,
    ))
    .expect("a snapshot budget");
    served.budget(1 << 30).expect("a park budget");
    let sharing = served.tables.cache_sharing.table;
    let share = |slot: u32| PrefixShareRepr {
        struct_size: std::mem::size_of::<PrefixShareRepr>(),
        security: served.world.security,
        device_incarnation: served.device.generation(),
        model: served.model,
        workspace: served.workspace,
        slot,
        scope: PrefixShareRepr::SCOPE_CONTEXT,
        handle: 7,
        positions: 256,
        owner_tenant: 1,
        owner_context: 5,
    };
    assert_eq!(
        answered(7_u32, |out| (sharing.publish_prefix.unwrap())(
            &share(0),
            out
        )),
        Ok(1)
    );
    assert_eq!(served.park(&served.prefix(0, 11, 256)), Ok(1));
    assert_eq!(
        answered(7_u64, |out| (sharing.attach_prefix.unwrap())(
            &share(1),
            out
        )),
        Ok(0),
        "no record for the trimmed seat: a miss"
    );
    assert_eq!(served.unpark(&served.prefix(1, 11, 0)), Ok(0), "a miss");
    // nothing made: seat 0 and the spare, which seat 2's promise holds (before: seat 0 alone)
    assert_eq!(made_seats(a_model), 2, "nothing made");
    host::reset();
}

/// Tests: `(pool_shrunk, P_effective, P, device mapped, held ahead)` of `model`'s account of the device's budget.
fn shrink_figures(model: u64) -> (u64, u64, u64, u64, u64) {
    let held = executor::backend();
    let load = held.residents().models[&model];
    let account = held.residents().loads[&load]
        .budget_account
        .as_ref()
        .expect("an account")
        .clone();
    // every made seat's record on the device, its mapped part and its unbacked part pending beside it
    let pending: u64 = held.residents().loads.values().map(seat_unbacked).sum();
    (
        account.pool_shrunk(),
        account.p_effective(),
        account.p(),
        account.device_mapped() + pending,
        account.held_ahead(),
    )
}

/// Tests: the ledger's unbacked promises now (`promised_memory`), read where no promise of a
/// one-budget load reserves anything, the part of them the device's figure takes off.
fn unbacked_now() -> u64 {
    executor::backend().promised_memory()
}

/// Tests: `bytes` in whole pages, as the budget counts what the device can give.
fn whole_pages(bytes: u64) -> u64 {
    let page = crate::placement::page_bytes();
    bytes / page * page
}

/// **A seat the CPU cannot allocate for want of memory shrinks the device's budget to what the device can
/// give, until memory frees** (ABI 50, A12; the Apple GPU's `refuse_map` and `recover`): the device is
/// stated a seat and a half of physical room; an allocation that fails answers `BUSY` with nothing taken,
/// `P_effective` falls to exactly the device's mapped bytes plus what it can still give, for every
/// workspace of the device, and group 39 names the `pool_shrunk=` line; an allocation refused for another
/// reason shrinks nothing. Once the room is there again the next record recovers the whole of `P` and the
/// seat steps with the engine's bits.
///
/// **Mutation caught:** a refused seat told as cancelled, a shrink on any refusal, a class ledger bounding
/// the device figure, or no recovery before the next record.
#[test]
fn a_seat_the_cpu_cannot_allocate_shrinks_the_device_budget_until_memory_frees() {
    use tenta_device::plugin::repr::RefusalReasonRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let a_model = served.model.0.raw;
    let (reserve, b_model, _) = shared_with_promises(&served, |reserve| 10 * reserve, 2, 0, 0);
    served.execute(0, 0, &prompts[0]).expect("seat 0 made");
    let p = shrink_figures(a_model).2;
    assert_eq!(shrink_figures(a_model).0, 0);
    // the unbacked promises are the begins' reservations alone here (no promise reserves anything); the stated room
    // leaves the device a seat and a half past them
    let unbacked = unbacked_now();
    let room = unbacked + reserve + reserve / 2;
    executor::backend().set_physical_room_for_test(Some(Some(room)));
    let before = budget_figures(a_model);
    // a seat refused for another reason than memory shrinks nothing: its grant is given back
    let other = crate::seat_lifecycle::tests_fault::refuse_at_allocation(1);
    assert_eq!(served.execute(1, 0, &prompts[0]), Err(Status::BUSY));
    drop(other);
    assert_eq!(
        shrink_figures(a_model).0,
        0,
        "no shrink for a refusal that is not memory"
    );
    assert_eq!(budget_figures(a_model), before);
    let fault = crate::seat_lifecycle::tests_fault::fail_at_allocation(1);
    assert_eq!(served.execute(1, 0, &prompts[0]), Err(Status::BUSY));
    drop(fault);
    let after = budget_figures(a_model);
    assert_eq!(
        (((after.0).0, (after.0).1), after.1, after.2),
        (((before.0).0, (before.0).1), before.1, before.2),
        "nothing taken (the reach falls with P_effective)"
    );
    let (shrunk, effective, _, mapped, _) = shrink_figures(a_model);
    assert_eq!(
        effective,
        mapped + whole_pages(room - unbacked),
        "exactly what the device can give"
    );
    assert_eq!(shrunk, p - effective);
    assert_eq!(
        shrink_figures(b_model.0.raw).1,
        effective,
        "for every workspace of the device"
    );
    let record = answered(RefusalReasonRepr::UNWRITTEN, |out| {
        (served
            .tables
            .refusal_reason
            .table
            .get_refusal_reason
            .unwrap())(served.device, out)
    })
    .expect("get_refusal_reason");
    assert!(
        record.text().unwrap_or_default().contains("pool_shrunk="),
        "{:?}",
        record.text()
    );
    // the memory is there again: the next record recovers the budget, and the seat steps
    executor::backend().set_physical_room_for_test(Some(Some(1 << 50)));
    let row = served.execute(1, 0, &prompts[0]).expect("the seat made");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(shrink_figures(a_model).1, p, "P_effective back");
    assert_eq!(shrink_figures(a_model).0, 0);
    executor::backend().set_physical_room_for_test(None);
    host::reset();
}

/// **A promised seat the CPU cannot allocate keeps its hold, and the shrink leaves the promises out of the
/// device's figure** (ABI 50, A12): a seat promised (its record held ahead in `P`, its seat reserved in the
/// ledger) fails its allocation; the step is `BUSY`, its promise, hold and ledger reservation stand as they
/// were, and `P_effective` is exactly the device's mapped bytes plus its physical room less every unbacked
/// promise but that reservation (which the budget already holds as the hold). Once the room is back the
/// promised seat steps from its hold.
///
/// **Mutation caught:** the promises' reservations counted against the device's figure as well (the budget
/// shrinks by the hold twice).
#[test]
fn a_promised_seat_the_cpu_cannot_allocate_keeps_its_hold_and_shrinks_the_budget_exactly() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let a_model = served.model.0.raw;
    let (reserve, _, _) = shared_with_promises(&served, |reserve| 10 * reserve, 2, 2, 0);
    served
        .execute(0, 0, &prompts[0])
        .expect("seat 0, the begin's");
    let before = budget_figures(a_model);
    assert_eq!(
        ((before.0).1, (before.1).1),
        (promise_held(a_model, 1), promise_held(a_model, 1)),
        "seat 1 promised"
    );
    // the unbacked promises past seat 1's reservation, which the budget holds as its hold
    let unbacked = unbacked_now() - promise_held(a_model, 1);
    let room = 4 * reserve;
    executor::backend().set_physical_room_for_test(Some(Some(room)));
    let fault = crate::seat_lifecycle::tests_fault::fail_at_allocation(1);
    assert_eq!(served.execute(1, 0, &prompts[0]), Err(Status::BUSY));
    drop(fault);
    let after = budget_figures(a_model);
    assert_eq!(
        (after.0).1,
        promise_held(a_model, 1),
        "the hold given back to its account"
    );
    assert_eq!(after.1, before.1, "the ledger reservation stands");
    let (_, effective, p, mapped, _) = shrink_figures(a_model);
    assert!(effective < p);
    assert_eq!(
        effective,
        mapped + whole_pages(room - unbacked),
        "the promises' reservations left out"
    );
    executor::backend().set_physical_room_for_test(Some(Some(1 << 50)));
    let row = served
        .execute(1, 0, &prompts[0])
        .expect("the promised seat steps");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(shrink_figures(a_model).1, p);
    executor::backend().set_physical_room_for_test(None);
    host::reset();
}

/// **Where the operating system does not say what the device can give, a refused seat shrinks nothing**
/// (ABI 50, A12): a seat whose allocation finds no memory answers the exhausted pool with nothing taken,
/// the grant is cancelled (never told against an unknown figure, which would wrap the budget's ceiling),
/// `P_effective` stays `P`, and group 39 says the budget was not shrunk; the next seat is made.
///
/// **Mutation caught:** an unknown figure told as "everything" (the refused make's shrink told `u64::MAX`).
#[test]
fn where_the_os_does_not_say_a_refused_seat_shrinks_nothing() {
    use tenta_device::plugin::repr::{RefusalReasonRepr, SeatAcquireRepr};
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let a_model = served.model.0.raw;
    as_one_budget(a_model, |reserve| 10 * reserve);
    let words = SeatWords::of(&served);
    assert_eq!(words.acquire(served.seat(0)), 0, "a first seat, a record");
    executor::backend().set_physical_room_for_test(Some(None));
    let before = budget_figures(a_model);
    let fault = crate::seat_lifecycle::tests_fault::fail_at_allocation(1);
    let taken = answered(SeatAcquireRepr::UNWRITTEN, |out| {
        (words.lifecycle.acquire_seat.unwrap())(&served.seat(0), out)
    })
    .expect("acquire_seat answers OK");
    drop(fault);
    assert_eq!(
        (taken.seat, taken.exhausted),
        (SeatAcquireRepr::NO_SEAT, SeatAcquireRepr::EXHAUSTED_BLOCKS)
    );
    assert_eq!(budget_figures(a_model), before, "nothing taken");
    let (shrunk, effective, p, _, _) = shrink_figures(a_model);
    assert_eq!((shrunk, effective), (0, p), "nothing shrinks");
    let record = answered(RefusalReasonRepr::UNWRITTEN, |out| {
        (served
            .tables
            .refusal_reason
            .table
            .get_refusal_reason
            .unwrap())(served.device, out)
    })
    .expect("get_refusal_reason");
    assert!(
        record.text().unwrap_or_default().contains("does not say"),
        "{:?}",
        record.text()
    );
    assert_eq!(words.acquire(served.seat(0)), 1, "the next seat is made");
    executor::backend().set_physical_room_for_test(None);
    host::reset();
}

/// **A begin that joins a shrunk budget recovers it before asking for its records** (ABI 50, A12): a
/// decoder's refused seat shrank the device's budget below an encoder's two caches; once the memory is
/// there again, the encoder's begin recovers the whole of `P` first and is granted its caches.
///
/// **Mutation caught:** the begin asking for its records against the shrunk budget (refused `BUSY`).
#[test]
fn a_begin_that_joins_a_shrunk_budget_recovers_it_before_asking_for_its_records() {
    use tenta_device::plugin::repr::{SeatAcquireRepr, WorkspacePolicyRepr};
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    let mut f = {
        let mut held = executor::backend();
        crate::encoder_load::tests::fixture(&mut held)
    };
    let caches =
        2 * crate::encoder_sizing::cache_charge(&f.snapshot.shape, f.policy.selected_context, page)
            .expect("a cache");
    as_one_budget(a_model, |reserve| caches + 3 * reserve);
    let p = shrink_figures(a_model).2;
    let words = SeatWords::of(&served);
    assert_eq!(words.acquire(served.seat(0)), 0, "a first seat, a record");
    // a refused seat with half the caches of room past the unbacked promises shrinks the budget below them
    let room = unbacked_now() + caches / 2;
    executor::backend().set_physical_room_for_test(Some(Some(room)));
    let fault = crate::seat_lifecycle::tests_fault::fail_at_allocation(1);
    let taken = answered(SeatAcquireRepr::UNWRITTEN, |out| {
        (words.lifecycle.acquire_seat.unwrap())(&served.seat(0), out)
    })
    .expect("acquire_seat answers OK");
    drop(fault);
    assert_eq!(taken.exhausted, SeatAcquireRepr::EXHAUSTED_BLOCKS);
    let (_, effective, _, mapped, _) = shrink_figures(a_model);
    assert!(
        effective - mapped < caches,
        "shrunk below the caches past what is mapped"
    );
    // the memory is there again: the encoder's begin recovers the budget first
    executor::backend().set_physical_room_for_test(Some(Some(1 << 50)));
    f.policy.pool_kind = WorkspacePolicyRepr::POOL_ONE_BUDGET;
    f.policy.pool_value = p;
    {
        let mut held = executor::backend();
        crate::encoder_load::tests::sealed(&mut held, &f);
    }
    assert_eq!(shrink_figures(a_model).1, p, "recovered at the join");
    executor::backend().set_physical_room_for_test(None);
    host::reset();
}

/// **The device remembers why it last refused** (ABI 42 group 39): nothing refused since it opened answers `NONE`; a refused word (a retire of a seat nobody holds) is the record,
/// with its reason as the detail, until the next refusal overwrites it.
#[test]
fn the_device_answers_why_it_last_refused() {
    use tenta_device::plugin::repr::RefusalReasonRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let ask = || -> RefusalReasonRepr {
        let word = served.tables.refusal_reason.table.get_refusal_reason;
        answered(RefusalReasonRepr::UNWRITTEN, |out| {
            (word.unwrap())(served.device, out)
        })
        .expect("get_refusal_reason")
    };
    let before = ask();
    before.admit().expect("an admissible record");
    assert_eq!(before.code, RefusalReasonRepr::NONE);
    {
        let held = executor::backend();
        let load = held.residents().models[&served.model.0.raw];
        assert!(
            held.residents().loads[&load]
                .acquired
                .iter()
                .all(|live| *live)
        );
    }
    let seats = served.tables.seat_lifecycle.table;
    // a seat id past the range nobody holds: the retire is refused and the reason is recorded
    assert_eq!(
        (seats.retire_seat.unwrap())(&served.seat(SEATS + 7)),
        Status::INVALID
    );
    let after = ask();
    after.admit().expect("an admissible record");
    assert_eq!(after.code, RefusalReasonRepr::OTHER);
    assert!(!after.text().unwrap_or_default().is_empty());
    host::reset();
}

/// **An asynchronous step completes inside the enqueue and collects as the synchronous word answers** (ABI 36 group 35): the rows of an enqueued step are `step_rows`' bits, a poll
/// answers `DONE` without retiring the ticket, a collect retires it, a live ticket is refused `INVALID` and a second ticket of the executable `BUSY`, over its
/// seats or any other.
#[test]
fn an_enqueued_step_collects_the_synchronous_rows() {
    use tenta_device::plugin::repr::{RefusalReasonRepr, STEP_STATE_DONE, StepStateRepr};
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts[1..3], &continuations[1..3]);
    let served = Served::open();
    for slot in 1..=2 {
        served.reserve(slot, WINDOW as u64).expect("reserved");
    }
    served
        .prefill(&[(1, true, 0, &prompts[1]), (2, true, 0, &prompts[2])])
        .expect("the prompts");
    let api = served.tables.async_step.table;
    let steps: Vec<BatchedStepRepr> = [(1_u32, 0_usize), (2, 1)]
        .iter()
        .map(|(slot, index)| BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot: *slot,
            token: continuations[*index + 1][0],
            position: prompts[*index + 1].len() as u64,
        })
        .collect();
    status((api.enqueue_step_rows.unwrap())(
        served.executable,
        &served.seat(0),
        SliceRepr::of(&steps),
        41,
    ))
    .expect("enqueued");
    assert_eq!(
        status((api.enqueue_step_rows.unwrap())(
            served.executable,
            &served.seat(0),
            SliceRepr::of(&steps),
            41,
        )),
        Err(Status::INVALID),
        "a live ticket"
    );
    assert_eq!(
        status((api.enqueue_step_rows.unwrap())(
            served.executable,
            &served.seat(0),
            SliceRepr::of(&steps),
            42,
        )),
        Err(Status::BUSY),
        "a seat with a live ticket"
    );
    // **its record is the wait's whole sentence, never the one that stood** (group 39): a MEMORY shortage left by an
    // earlier word is not read as this ticket's want for room (mutation: the bare status, the record cleared to NONE)
    crate::plugin::stand_record_for_test(
        RefusalReasonRepr::MEMORY,
        "records-short bytes=4096 need=state",
    );
    assert_eq!(
        status((api.enqueue_step_rows.unwrap())(
            served.executable,
            &served.seat(0),
            SliceRepr::of(&steps),
            44,
        )),
        Err(Status::BUSY),
        "a second ticket over a standing MEMORY record"
    );
    let waited = answered(RefusalReasonRepr::UNWRITTEN, |out| {
        (served
            .tables
            .refusal_reason
            .table
            .get_refusal_reason
            .unwrap())(served.device, out)
    })
    .expect("get_refusal_reason");
    assert_eq!(
        (waited.code, waited.text()),
        (
            RefusalReasonRepr::OTHER,
            Some("a step is in flight: a-step-in-flight")
        )
    );
    // **and over another seat** (the shared book, ADR-0069 step 5: one ticket an executable, the declared
    // `max_in_flight` 1; the CPU's own book had accepted it)
    let other = [BatchedStepRepr {
        slot: 3,
        ..steps[0]
    }];
    assert_eq!(
        status((api.enqueue_step_rows.unwrap())(
            served.executable,
            &served.seat(0),
            SliceRepr::of(&other),
            43,
        )),
        Err(Status::BUSY),
        "a second ticket of the executable over another seat"
    );
    let state = answered(StepStateRepr::UNWRITTEN, |out| {
        (api.poll_step.unwrap())(served.executable, 41, out)
    })
    .expect("poll");
    assert_eq!(state.state, STEP_STATE_DONE);
    let mut rows = vec![vec![0.0_f32; TINY.vocabulary]; 2];
    let mut presence = [0_u8; 2];
    let written = {
        let destinations: Vec<MutSliceRepr<f32>> =
            rows.iter_mut().map(|row| MutSliceRepr::of(row)).collect();
        answered(0_u64, |out| {
            (api.collect_step.unwrap())(
                served.executable,
                41,
                SliceRepr::of(&destinations),
                MutSliceRepr::of(&mut presence),
                out,
            )
        })
        .expect("collect")
    };
    assert_eq!(written, 2);
    assert_eq!(presence, [1, 1]);
    assert!(same_bits(&rows[0], &solo[0][1]), "seat 1's step row");
    assert!(same_bits(&rows[1], &solo[1][1]), "seat 2's step row");
    let again = answered(StepStateRepr::UNWRITTEN, |out| {
        (api.poll_step.unwrap())(served.executable, 41, out)
    });
    assert_eq!(again, Err(Status::INVALID), "a collected ticket is retired");
    host::reset();
}

/// **A workspace keeps its last empty seat mapped across its requests, and another workspace's shortfall takes it
/// back** (ABI 50, A12; the memory contract's C2: "given back, or kept mapped with hysteresis", and "a give-back takes
/// only what the asking record needs"): under a shared budget of two records and a half, the first workspace's seat,
/// released to nothing, stays made with its record mapped, and its next request steps it without making a seat again;
/// the second workspace's first promise fits beside it, so nothing is freed; its second promise does not, so the first
/// workspace's idle seat goes back and the promise is granted. Then, the other way round, the first workspace's step on
/// a seat nobody promised finds no record beside the second's holds until the second's idle seat goes back, and steps
/// with the engine's bits.
///
/// **Mutation caught:** a trim that frees a workspace's last seat (it is made again at every request), a give-back that
/// frees while nobody is short, or a promise or a step that does not ask the other workspaces' idle seats before it is
/// refused.
#[test]
#[allow(clippy::too_many_lines)]
fn an_idle_last_seat_stays_mapped_until_another_workspace_is_short() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    let reserve = as_one_budget_of(a_model, 2, |reserve| 2 * reserve + reserve / 2);
    as_one_budget_of(b_model.0.raw, 2, |reserve| 2 * reserve + reserve / 2);
    assert!(budget_figures(a_model).0.2, "one budget shared");
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    let b = |slot: u32| SeatContextRepr {
        slot,
        model: b_model,
        workspace: b_workspace,
        ..template
    };
    for expected in 0..2 {
        assert_eq!(words.acquire(a(0)), expected);
        assert_eq!(words.acquire(b(0)), expected);
    }
    let seat_address = |model: u64, slot: usize| -> Option<usize> {
        let held = executor::backend();
        let load = held.residents().models[&model];
        // the seat's own buffers (a spare moves the seat, never its buffers: ADR-0069 step 4; its record's row of blocks
        // is read again as it grows, so the recurrent state's allocation names the seat)
        held.residents().loads[&load].hybrid_seats[slot]
            .as_ref()
            .map(|seat| seat.states.as_ptr() as usize)
    };
    // the first workspace's request: its seat made, then released to nothing, and kept mapped as the workspace's one
    // spare record (before: kept at its id)
    promised_whole(&served, 0);
    let row = served.execute(0, 0, &prompts[0]).expect("a prompt");
    assert!(same_bits(&row, &solo[0][0]));
    let kept = seat_address(a_model, 0).expect("the made seat");
    served.release(0).expect("released");
    assert_eq!(made_seats(a_model), 1, "the last seat stays made, a spare");
    assert_eq!(
        budget_figures(a_model).0.0,
        reserve + extents_past(a_model, 1),
        "its record mapped"
    );
    // its next request steps the kept seat: nothing made, nothing granted
    let row = served
        .execute(0, 0, &prompts[0])
        .expect("the kept seat steps");
    assert!(
        same_bits(&row, &solo[0][0]),
        "the kept seat answers the engine's bits"
    );
    assert_eq!(
        seat_address(a_model, 0),
        Some(kept),
        "the same seat's buffers"
    );
    assert_eq!(
        budget_figures(a_model).0.0,
        reserve + extents_past(a_model, 1)
    );
    served.release(0).expect("released");
    // the second's first promise fits beside the kept seat: nothing is freed
    assert_eq!(words.promise(b(0), WINDOW as u64).granted, 1);
    assert_eq!(made_seats(a_model), 1, "nobody short, nothing given back");
    assert_eq!(
        budget_figures(a_model).0.0,
        reserve + extents_past(a_model, 1)
    );
    // its second does not: the first's idle seat goes back, and the promise stands
    assert_eq!(words.promise(b(1), WINDOW as u64).granted, 1);
    assert_eq!(made_seats(a_model), 0, "the idle seat given back");
    assert_eq!(budget_figures(a_model).0.0, 0);
    assert_eq!(
        budget_figures(b_model.0.raw).0.1,
        promise_held(b_model.0.raw, 2)
    );
    // the other way round: the second gives its promises back and keeps one seat made and empty
    assert_eq!(words.promise(b(0), 0).granted, 1);
    assert_eq!(words.promise(b(1), 0).granted, 1);
    {
        let mut held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        crate::seat_lifecycle::ensure(&mut held, load, &[0]).expect("the second's seat made");
    }
    assert_eq!(made_seats(b_model.0.raw), 1);
    // the first promises one seat (a record held ahead), leaving half a record beside the holds
    assert_eq!(words.promise(a(0), WINDOW as u64).granted, 1);
    assert_eq!(made_seats(b_model.0.raw), 1, "nobody short yet");
    // a step on seat 1, which nobody promised, finds no record beside the holds until the second's idle seat goes back
    let row = served
        .execute(1, 0, &prompts[0])
        .expect("the step finds the record the idle seat gave back");
    assert!(
        same_bits(&row, &solo[0][0]),
        "and answers the engine's bits"
    );
    assert_eq!(
        made_seats(b_model.0.raw),
        0,
        "the second's idle seat given back"
    );
    assert_eq!(made_seats(a_model), 1);
    host::reset();
}

/// **A step that fits gives back nobody's idle seat** (the memory contract's C2: a give-back only for a record that
/// falls short): under a shared budget of two records and a half, with the second workspace's seat made and empty, the
/// first workspace's step on a seat nobody promised fits beside it, and the second's seat stays made with its record.
///
/// **Mutation caught:** a give-back that frees the other workspaces' idle seats before it asks whether the record fits.
#[test]
fn a_step_that_fits_gives_back_no_idle_seat() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let mut served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    let reserve = as_one_budget_of(a_model, 2, |reserve| 2 * reserve + reserve / 2);
    as_one_budget_of(b_model.0.raw, 2, |reserve| 2 * reserve + reserve / 2);
    {
        let mut held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        crate::seat_lifecycle::ensure(&mut held, load, &[0]).expect("the second's seat made");
    }
    served.execute(0, 0, &prompts[0]).expect("a step that fits");
    assert_eq!(
        made_seats(b_model.0.raw),
        1,
        "nobody short, nothing given back"
    );
    assert_eq!(
        budget_figures(b_model.0.raw).0.0,
        reserve + extents_past(b_model.0.raw, 1)
    );
    assert_eq!(made_seats(a_model), 1);
    host::reset();
}

/// **A begin whose fixed records fall short takes back the idle seats other workspaces keep** (the memory contract's
/// C2): a decoder alone maps every record of a `P` of as many records as an encoder's caches take and one more; the
/// encoder's begin under the same `P` finds no room for its caches, so the decoder's idle seats go back, one at a time
/// and only as many as the caches need, and the encoder joins, the decoder keeping its last seat.
///
/// **Mutation caught:** a join that refuses its fixed records without asking the other workspaces' idle seats.
#[test]
fn a_joining_encoder_short_of_its_caches_takes_back_an_idle_seat() {
    use tenta_device::plugin::repr::WorkspacePolicyRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    let mut f = {
        let mut held = executor::backend();
        crate::encoder_load::tests::fixture(&mut held)
    };
    let caches =
        2 * crate::encoder_sizing::cache_charge(&f.snapshot.shape, f.policy.selected_context, page)
            .expect("a cache");
    let reserve = {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        crate::hybrid_resident::seat_charges(&held.residents().loads[&load])
            .expect("a seat's charge")
            .0
    };
    // `P`: as many records as the caches take, and one more; the decoder alone maps them all
    let records = caches.div_ceil(reserve) + 1;
    assert!(
        records <= u64::from(SEATS),
        "{records} records past the ids"
    );
    let p = records * reserve;
    as_one_budget(a_model, |_| p);
    let words = SeatWords::of(&served);
    for expected in 0..records {
        assert_eq!(u64::from(words.acquire(served.seat(0))), expected);
    }
    // each promised its window and given it back, as a served request leaves its seat (whole, the hysteresis' case)
    for slot in 0..records as u32 {
        whole_and_idle(&words, served.seat(slot));
    }
    assert_eq!(
        budget_figures(a_model).0.0,
        records * reserve + extents_past(a_model, records as usize)
    );
    f.policy.pool_kind = WorkspacePolicyRepr::POOL_ONE_BUDGET;
    f.policy.pool_value = decoder_p(a_model);
    // the join itself frees nothing: records that fit only with idle seats given back are answered deferred (the begin
    // maps them once it can no longer be refused), and records that do not fit even so are refused with nothing freed
    {
        let mut held = executor::backend();
        let joined = crate::seat_lifecycle::join_device_budget(&mut held, &f.policy, caches)
            .expect("joined")
            .expect("an account");
        assert_eq!(joined.deferred, caches, "deferred to the begin's end");
        assert!(joined.granted.is_none());
        assert_eq!(joined.account.own_mapped(), 0);
        drop(joined);
        let refused = crate::seat_lifecycle::join_device_budget(&mut held, &f.policy, p + reserve)
            .expect_err("past what P and every idle seat hold");
        assert_eq!(refused.status(), Status::BUSY);
    }
    assert_eq!(
        (made_seats(a_model), budget_figures(a_model).0.0),
        (
            records as usize,
            records * reserve + extents_past(a_model, records as usize)
        ),
        "nothing freed by a join"
    );

    let (pair, _) = {
        let mut held = executor::backend();
        crate::encoder_load::tests::sealed(&mut held, &f)
    };
    {
        let held = executor::backend();
        let encoder = held.residents().loads[&pair.load.0.raw]
            .budget_account
            .as_ref()
            .expect("an account")
            .own_mapped();
        assert_eq!(
            encoder, caches,
            "the deferred caches mapped at the begin's end"
        );
    }
    assert_eq!(
        made_seats(a_model),
        1,
        "the idle seats the caches need given back, the last kept"
    );
    assert_eq!(
        budget_figures(a_model).0.0,
        reserve + extents_past(a_model, 1)
    );
    host::reset();
}

/// **A deferred begin's give-back frees what `P` and the room both need** (ABI 50, the memory contract's C2; ADR-0069
/// step 2a): an encoder's caches fit `P` once one of the decoder's two idle seats goes back, and the device's room once
/// both seats' unbacked parts are back; the deferred grant takes both seats back and is granted.
///
/// **Mutation caught:** a deferred give-back that stops once `P` holds the caches (one seat freed, the grant then refused
/// by the room, another workspace changed for nothing).
#[test]
fn a_deferred_begins_give_back_frees_what_p_and_the_room_both_need() {
    use tenta_device::plugin::repr::WorkspacePolicyRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    let mut f = {
        let mut held = executor::backend();
        crate::encoder_load::tests::fixture(&mut held)
    };
    let caches =
        2 * crate::encoder_sizing::cache_charge(&f.snapshot.shape, f.policy.selected_context, page)
            .expect("a cache");
    let (reserve, backed) = {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        crate::hybrid_resident::seat_charges(&held.residents().loads[&load]).expect("a seat")
    };
    let unbacked = reserve - backed;
    assert!(unbacked > 0 && caches > page);
    // two seats and the caches less a page: one seat back holds the caches in `P`
    let p = 2 * reserve + caches - page;
    as_one_budget(a_model, |_| p);
    let words = SeatWords::of(&served);
    for expected in 0..2 {
        assert_eq!(words.acquire(served.seat(0)), expected);
    }
    assert_eq!(made_seats(a_model), 2);
    f.policy.pool_kind = WorkspacePolicyRepr::POOL_ONE_BUDGET;
    f.policy.pool_value = decoder_p(a_model);
    let mut held = executor::backend();
    let joined = crate::seat_lifecycle::join_device_budget(&mut held, &f.policy, caches)
        .expect("joined")
        .expect("an account");
    assert_eq!(joined.deferred, caches);
    // the room holds the caches once both seats' unbacked parts are back, not one
    let room = (held.promised_memory() + caches).saturating_sub(2 * unbacked);
    held.set_physical_room_for_test(Some(Some(room)));
    let granted = crate::seat_lifecycle::map_deferred(&mut held, &joined.account, caches)
        .expect("granted once both seats are back")
        .expect("a grant");
    assert_eq!(granted.bytes(), caches);
    drop(granted);
    drop(joined);
    drop(held);
    assert_eq!(made_seats(a_model), 0, "both idle seats given back");
    host::reset();
}

/// **Joining the device's budget again moves a one-budget encoder's records across** (a test helper's rule,
/// `seat_lifecycle::rejoin_device_budget`): a sealed text encoder's caches, mapped records of `P`, are mapped on the new
/// account as they stood.
///
/// **Mutation caught:** a rejoin that counts only seats (it refuses the encoder, or drops its caches' records).
#[test]
fn a_rejoin_moves_a_one_budget_encoders_records_across() {
    use tenta_device::plugin::repr::WorkspacePolicyRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let page = crate::placement::page_bytes();
    let mut held = executor::backend();
    let mut f = crate::encoder_load::tests::fixture(&mut held);
    let caches =
        2 * crate::encoder_sizing::cache_charge(&f.snapshot.shape, f.policy.selected_context, page)
            .expect("a cache");
    f.policy.pool_kind = WorkspacePolicyRepr::POOL_ONE_BUDGET;
    f.policy.pool_value = 2 * caches;
    let (pair, _) = crate::encoder_load::tests::sealed(&mut held, &f);
    let load = pair.load.0.raw;
    crate::seat_lifecycle::rejoin_device_budget(&mut held, load);
    let row = &held.residents().loads[&load];
    let account = row.budget_account.as_ref().expect("an account");
    assert_eq!(
        (account.own_mapped(), row.pool_reserved),
        (caches, caches),
        "the caches mapped on the new account"
    );
    drop(held);
    host::reset();
}

/// **A begin whose records fit `P` but not the device's room defers them to the give-back** (ABI 50, the memory
/// contract's C2; ADR-0069 step 2a): `P` holds an encoder's caches beside the decoder's idle seat, the device's room
/// holds them only once that seat's unbacked part is back; the join answers them deferred (not refused), and the
/// deferred grant takes the seat back and is granted.
///
/// **Mutation caught:** a join that asks the record at once where `P` holds it (refused `BUSY` by the room, no give-back
/// tried).
#[test]
fn a_begin_short_of_room_alone_defers_its_records_to_the_give_back() {
    use tenta_device::plugin::repr::WorkspacePolicyRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    let mut f = {
        let mut held = executor::backend();
        crate::encoder_load::tests::fixture(&mut held)
    };
    let caches =
        2 * crate::encoder_sizing::cache_charge(&f.snapshot.shape, f.policy.selected_context, page)
            .expect("a cache");
    let (reserve, backed) = {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        crate::hybrid_resident::seat_charges(&held.residents().loads[&load]).expect("a seat")
    };
    let unbacked = reserve - backed;
    assert!(unbacked > 0);
    let p = 10 * reserve + caches;
    as_one_budget(a_model, |_| p);
    let words = SeatWords::of(&served);
    assert_eq!(words.acquire(served.seat(0)), 0);
    assert_eq!(made_seats(a_model), 1);
    f.policy.pool_kind = WorkspacePolicyRepr::POOL_ONE_BUDGET;
    f.policy.pool_value = decoder_p(a_model);
    let mut held = executor::backend();
    // the room holds the caches once the idle seat's unbacked part is back, not before
    let room = (held.promised_memory() + caches).saturating_sub(unbacked);
    held.set_physical_room_for_test(Some(Some(room)));
    let joined = crate::seat_lifecycle::join_device_budget(&mut held, &f.policy, caches)
        .expect("joined, the records deferred")
        .expect("an account");
    assert_eq!((joined.deferred, joined.granted.is_none()), (caches, true));
    let granted = crate::seat_lifecycle::map_deferred(&mut held, &joined.account, caches)
        .expect("granted once the seat is back")
        .expect("a grant");
    assert_eq!(granted.bytes(), caches);
    drop(granted);
    drop(joined);
    drop(held);
    assert_eq!(made_seats(a_model), 0, "the idle seat given back");
    host::reset();
}

/// **Joining the device's budget again keeps the plan's cap** (a test helper's rule, `seat_lifecycle::rejoin_device_budget`,
/// as the seal puts it on the account): a load capped at two records reaches two records on the new account.
///
/// **Mutation caught:** a rejoin that opens the new account without the cap (it reaches the whole of `P`).
#[test]
fn a_rejoin_keeps_the_plans_cap() {
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let a_model = served.model.0.raw;
    let reserve = as_one_budget(a_model, |reserve| 10 * reserve);
    cap_model(a_model, 2 * reserve).expect("a cap that holds a record");
    let mut held = executor::backend();
    let load = held.residents().models[&a_model];
    crate::seat_lifecycle::rejoin_device_budget(&mut held, load);
    let account = held.residents().loads[&load]
        .budget_account
        .as_ref()
        .expect("an account");
    assert_eq!(account.reach(), 2 * reserve, "capped as the plan says");
    drop(held);
    host::reset();
}

/// **A deferred begin the device's room would refuse changes no other workspace** (ABI 50, the memory contract's C2;
/// ADR-0069 step 2a): an encoder's caches fit `P` only once the decoder's idle seats go back, so the join defers them;
/// with the device's room stated so that even what those seats' give-back frees of the promises would not hold the
/// caches, the deferred grant is refused `BUSY` by name before any seat is given back.
///
/// **Mutation caught:** a deferred grant that gives the idle seats back before it asks the room (the seats are freed
/// and the begin is refused anyway).
#[test]
fn a_deferred_begin_the_room_would_refuse_changes_no_other_workspace() {
    use tenta_device::plugin::repr::WorkspacePolicyRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    let mut f = {
        let mut held = executor::backend();
        crate::encoder_load::tests::fixture(&mut held)
    };
    let caches =
        2 * crate::encoder_sizing::cache_charge(&f.snapshot.shape, f.policy.selected_context, page)
            .expect("a cache");
    let (reserve, backed) = {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        crate::hybrid_resident::seat_charges(&held.residents().loads[&load]).expect("a seat")
    };
    let records = caches.div_ceil(reserve) + 1;
    assert!(records <= u64::from(SEATS));
    let p = records * reserve;
    as_one_budget(a_model, |_| p);
    let words = SeatWords::of(&served);
    for expected in 0..records {
        assert_eq!(u64::from(words.acquire(served.seat(0))), expected);
    }
    f.policy.pool_kind = WorkspacePolicyRepr::POOL_ONE_BUDGET;
    f.policy.pool_value = decoder_p(a_model);
    let mut held = executor::backend();
    let joined = crate::seat_lifecycle::join_device_budget(&mut held, &f.policy, caches)
        .expect("joined")
        .expect("an account");
    assert_eq!(joined.deferred, caches);
    // the room left past the promises is nothing even once every idle seat's unbacked part is given back
    let freeable = records * (reserve - backed);
    let promised = held.promised_memory();
    held.set_physical_room_for_test(Some(Some(promised.saturating_sub(freeable))));
    let refused = crate::seat_lifecycle::map_deferred(&mut held, &joined.account, caches)
        .expect_err("the room does not hold the caches");
    assert_eq!(refused.status(), Status::BUSY);
    assert!(refused.reason.contains("room"), "{}", refused.reason);
    drop(joined);
    drop(held);
    assert_eq!(
        made_seats(a_model) as u64,
        records,
        "no seat given back for a begin the room refuses"
    );
    host::reset();
}

/// **A promised seat whose hold is not whole asks the other workspaces' idle seats before its grant is refused** (the
/// memory contract's C2): under a shared budget of two records and a half, the first workspace's promise stands
/// without its hold (as one stated when its hold could not be raised), the second workspace keeps one seat made and
/// empty and holds a record ahead, so the first's step finds half a record; the second's idle seat goes back, the grant
/// is asked once more and the step answers the engine's bits.
///
/// **Mutation caught:** a refused grant that is not asked again after the give-back.
#[test]
fn a_promised_step_short_of_its_grant_takes_back_an_idle_seat() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    as_one_budget_of(a_model, 2, |reserve| 2 * reserve + reserve / 2);
    as_one_budget_of(b_model.0.raw, 2, |reserve| 2 * reserve + reserve / 2);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let b = |slot: u32| SeatContextRepr {
        slot,
        model: b_model,
        workspace: b_workspace,
        ..template
    };
    for expected in 0..2 {
        assert_eq!(words.acquire(b(0)), expected);
    }
    {
        let mut held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        crate::seat_lifecycle::ensure(&mut held, load, &[0]).expect("the second's seat made");
    }
    assert_eq!(words.acquire(template), 0);
    assert_eq!(words.promise(template, WINDOW as u64).granted, 1);
    // the promise stands without its hold
    {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        held.residents().loads[&load]
            .budget_account
            .as_ref()
            .expect("an account")
            .hold_ahead(0)
            .expect("a smaller hold");
    }
    assert_eq!(words.promise(b(1), WINDOW as u64).granted, 1);
    assert_eq!(made_seats(b_model.0.raw), 1);
    let row = served
        .execute(0, 0, &prompts[0])
        .expect("the grant asked again after the give-back");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(
        made_seats(b_model.0.raw),
        0,
        "the second's idle seat given back"
    );
    host::reset();
}

/// **An idle seat made from a promise gives its whole record back** (ABI 50, A12; ADR-0069 step 2a): the second
/// workspace's seat is made from its promise's hold and then left idle with the promise given back; its record is its
/// backed part mapped and its unbacked part pending in `P`. Under a `P` of one record and half that unbacked part, the
/// first workspace's step on a seat nobody promised takes the second's idle seat back and is granted: the unbacked
/// part goes back to `P`, not to the second's hold, which its promise no longer has.
///
/// **Mutation caught:** a seat's unbacked part that still draws on its promise's hold (`keep_pending` not called):
/// freed, it becomes the second's hold again, the first's grant is short by it and the step is `BUSY` with the seat
/// freed for nothing.
#[test]
fn an_idle_seat_made_from_a_promise_gives_its_whole_record_back() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    let (reserve, backed) = {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        crate::hybrid_resident::seat_charges(&held.residents().loads[&load]).expect("a seat")
    };
    let unbacked = reserve - backed;
    assert!(unbacked > 0, "a hybrid seat carries an unbacked part");
    let p = reserve + unbacked / 2;
    as_one_budget_of(a_model, 2, |_| p);
    as_one_budget_of(b_model.0.raw, 2, |_| p);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let b = SeatContextRepr {
        slot: 0,
        model: b_model,
        workspace: b_workspace,
        ..template
    };
    assert_eq!(words.acquire(b), 0);
    assert_eq!(words.promise(b, WINDOW as u64).granted, 1);
    {
        let mut held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        crate::seat_lifecycle::ensure(&mut held, load, &[0]).expect("made from its promise");
    }
    assert_eq!(words.promise(b, 0).granted, 1, "the promise given back");
    assert_eq!(made_seats(b_model.0.raw), 1, "the last seat kept, idle");
    assert_eq!(budget_figures(b_model.0.raw).0.1, 0, "no hold left");
    assert_eq!(words.acquire(template), 0);
    let row = served
        .execute(0, 0, &prompts[0])
        .expect("granted once the idle seat's whole record is back");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(made_seats(b_model.0.raw), 0, "the idle seat given back");
    assert_eq!(
        budget_figures(b_model.0.raw).0.1,
        0,
        "and no hold made of it"
    );
    host::reset();
}

/// **A seats-mode seat short of the device's room asks one-budget workspaces for their idle seats too** (the memory
/// contract's C2; ADR-0069 step 2a): the served hybrid's workspace is cut in seats, its next seat a charge of the device's
/// `Fixed` account; a second, one-budget hybrid keeps one seat made and idle (its unbacked part pending in `P`). With
/// the device's room stated half that unbacked part short of a seat past its promises, the first workspace's step takes
/// the second's idle seat back and runs with the engine's bits.
///
/// **Mutation caught:** a `Fixed` room shortfall that asks no idle seat back (the step is `BUSY`).
#[test]
fn a_seats_mode_seat_short_of_room_takes_back_a_one_budget_idle_seat() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    // the served load lazy as a seal leaves it: no seat allocated, one seat's reservation held by the begin
    let (reserve, backed) = {
        let mut held = executor::backend();
        let load = held.residents().models[&served.model.0.raw];
        let row = held.residents().loads.get(&load).expect("the load");
        let (reserve, backed) = crate::hybrid_resident::seat_charges(row).expect("a seat's charge");
        held.reserve_memory(crate::memory_budget::ChargeClass::Fixed, reserve)
            .expect("the begin's reservation");
        let row = held.residents_mut().loads.get_mut(&load).expect("the load");
        row.acquired.fill(false);
        row.hybrid_seats.iter_mut().for_each(|seat| *seat = None);
        row.records = crate::seat_lifecycle::seat_records(row.acquired.len());
        row.workspace_reserved = reserve;
        row.workspace_backed = 0;
        (reserve, backed)
    };
    let (b_model, b_workspace) = second_hybrid(&served);
    as_one_budget(b_model.0.raw, |reserve| 10 * reserve);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    assert_eq!(words.acquire(template), 0, "the begin's seat");
    assert_eq!(
        words.acquire(SeatContextRepr {
            slot: 0,
            model: b_model,
            workspace: b_workspace,
            ..template
        }),
        0,
        "the second's seat, made at acquire and idle"
    );
    assert_eq!(made_seats(b_model.0.raw), 1);
    {
        let mut held = executor::backend();
        let promised = held.promised_memory();
        held.set_physical_room_for_test(Some(Some(promised + reserve - (reserve - backed) / 2)));
    }
    let row = served
        .execute(1, 0, &prompts[0])
        .expect("the seat made once the idle seat is back");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(made_seats(b_model.0.raw), 0, "the idle seat given back");
    host::reset();
}

/// **A seat nobody promised cannot take the room a promised seat holds** (ABI 50, A12; ADR-0069 step 2a): a load
/// holds one promised, unmade seat's record ahead and the device's room has half a seat past its promises; a step on a
/// seat nobody promised is `BUSY` (one more seat beside every hold, its own load's included, in the room as in `P`),
/// and the promised seat then steps from its hold with the engine's bits.
///
/// **Mutation caught:** an unpromised seat whose room is checked only past the hold its request draws (it takes the
/// promised seat's room, and that seat's hold cannot be raised again).
#[test]
fn a_seat_nobody_promised_cannot_take_the_room_a_promised_seat_holds() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let a_model = served.model.0.raw;
    let (reserve, _, _) = shared_with_promises(&served, |reserve| 10 * reserve, 2, 1, 0);
    assert_eq!(
        budget_figures(a_model).0.1,
        promise_held(a_model, 1),
        "seat 0 promised"
    );
    {
        let mut held = executor::backend();
        let room = held.promised_memory() + reserve / 2;
        held.set_physical_room_for_test(Some(Some(room)));
    }
    assert_eq!(
        served.execute(1, 0, &prompts[0]),
        Err(Status::BUSY),
        "a seat nobody promised"
    );
    let row = served
        .execute(0, 0, &prompts[0])
        .expect("the promised seat steps from its hold");
    assert!(same_bits(&row, &solo[0][0]));
    host::reset();
}

/// **A seat nobody promised short of the room beside the holds takes back an idle seat first** (the memory contract's
/// C2; ADR-0069 step 2a): a load holds one promised, unmade seat's record ahead; the second workspace keeps one seat made
/// and idle; the device's room is half that seat's unbacked part short of one more record beside every hold. A step on a
/// seat nobody promised takes the idle seat back and runs with the engine's bits, and the promised seat's hold stands.
///
/// **Mutation caught:** an unpromised seat whose room is asked only past the hold its request draws (no give-back is
/// tried; the grant takes the hold, cannot state it again and is refused `BUSY`).
#[test]
fn a_seat_nobody_promised_short_of_room_beside_the_holds_takes_back_an_idle_seat() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let a_model = served.model.0.raw;
    let (reserve, b_model, b_workspace) =
        shared_with_promises(&served, |reserve| 10 * reserve, 2, 1, 0);
    let words = SeatWords::of(&served);
    let b = SeatContextRepr {
        slot: 0,
        model: b_model,
        workspace: b_workspace,
        ..served.seat(0)
    };
    assert_eq!(words.acquire(b), 0);
    let unbacked = {
        let mut held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        crate::seat_lifecycle::ensure(&mut held, load, &[0]).expect("the second's seat made");
        let (seat_reserve, seat_backed) =
            crate::hybrid_resident::seat_charges(&held.residents().loads[&load]).expect("a seat");
        seat_reserve - seat_backed
    };
    assert!(unbacked > 0);
    assert_eq!(made_seats(b_model.0.raw), 1);
    {
        let mut held = executor::backend();
        let room = held.promised_memory() + reserve - unbacked / 2;
        held.set_physical_room_for_test(Some(Some(room)));
    }
    let row = served
        .execute(1, 0, &prompts[0])
        .expect("granted once the idle seat is back");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(made_seats(b_model.0.raw), 0, "the idle seat given back");
    assert_eq!(
        budget_figures(a_model).0.1,
        promise_held(a_model, 1),
        "the promised seat's hold stands"
    );
    host::reset();
}

/// **A seat nobody promised states its load's hold again before it is allocated** (ABI 50, A12; ADR-0069 step 2a): a
/// load holds one promised, unmade seat's record ahead; a step on a seat nobody promised draws that hold with its
/// grant, and the device's room falls to the promises while the seat is allocated (a live `MemAvailable` that fell as its
/// pages were zeroed). The promised seat's hold stands, and that seat then steps from it with the engine's bits.
///
/// **Mutation caught:** a hold stated again only after the allocation (the fallen room refuses it, the promised seat is
/// left without its hold and its step is `BUSY`).
#[test]
fn a_seat_nobody_promised_states_its_loads_hold_again_before_it_is_allocated() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let a_model = served.model.0.raw;
    shared_with_promises(&served, |reserve| 10 * reserve, 2, 1, 0);
    assert_eq!(
        budget_figures(a_model).0.1,
        promise_held(a_model, 1),
        "seat 0 promised"
    );
    let promised = executor::backend().promised_memory();
    let falls = crate::seat_lifecycle::tests_fault::room_falls_at_allocation(promised);
    served
        .execute(1, 0, &prompts[0])
        .expect("a seat nobody promised");
    drop(falls);
    assert_eq!(
        budget_figures(a_model).0.1,
        promise_held(a_model, 1),
        "the promised seat's hold stands"
    );
    let row = served
        .execute(0, 0, &prompts[0])
        .expect("the promised seat steps from its hold");
    assert!(same_bits(&row, &solo[0][0]));
    executor::backend().set_physical_room_for_test(None);
    host::reset();
}

/// **A record short of `P` and of the room takes back what both need** (the memory contract's C2; ADR-0069 step 2a):
/// the second workspace keeps two seats made and idle, each with an unbacked part; `P` is one record short of the first
/// workspace's step, and the device's room closes only once both idle seats' unbacked parts are back. The step takes
/// both seats back and runs with the engine's bits.
///
/// **Mutation caught:** a give-back that stops once `P` holds the record (one seat freed, the grant then refused by the
/// room).
#[test]
fn a_record_short_of_p_and_of_the_room_takes_back_what_both_need() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    let (reserve, backed) = {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        crate::hybrid_resident::seat_charges(&held.residents().loads[&load]).expect("a seat")
    };
    let unbacked = reserve - backed;
    assert!(unbacked > 0, "a hybrid seat carries an unbacked part");
    // a page short of the three records and the extents past them: the second's two seats' in its pool, the step's one
    // in the first's (both pools of one shape)
    let short = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        3 * reserve - page
            + pool.map_or(0, |pool| {
                pool.extents_past_records(2, page) + pool.extents_past_records(1, page)
            })
    };
    as_one_budget_written(a_model, short);
    as_one_budget_written(b_model.0.raw, short);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let b = SeatContextRepr {
        slot: 0,
        model: b_model,
        workspace: b_workspace,
        ..template
    };
    for expected in 0..2 {
        assert_eq!(words.acquire(b), expected);
    }
    {
        let mut held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        crate::seat_lifecycle::ensure(&mut held, load, &[0, 1]).expect("the second's seats made");
    }
    assert_eq!(made_seats(b_model.0.raw), 2);
    assert_eq!(words.acquire(template), 0);
    // the step's record and its pool's extent past it
    let step = reserve + extents_past(a_model, 1);
    {
        let mut held = executor::backend();
        let room = held.promised_memory() + step - 2 * unbacked;
        held.set_physical_room_for_test(Some(Some(room)));
    }
    let row = served
        .execute(0, 0, &prompts[0])
        .expect("granted once both idle seats are back");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(made_seats(b_model.0.raw), 0, "both idle seats given back");
    host::reset();
}

/// **A shortfall of the device's room takes the same give-back road, and a give-back that would not close the gap frees
/// nothing** (the memory contract's C2; ADR-0069 step 2a): two workspaces share a budget of ten records, the second
/// keeping one seat made and empty (its record's backed part mapped, its unbacked part pending in `P`, a promise against
/// the device's room). With the room stated half that unbacked part short of a seat past the device's promises, the
/// first workspace's promise and its step on a seat nobody promised each find the room short, take the second's idle
/// seat back (its unbacked part closes the gap) and stand; with no room past the promises, the same promise and step are
/// refused and the second's seat stays made, since even its unbacked part would not close the gap.
///
/// **Mutation caught:** a room refusal that asks no idle seat back, or a give-back that frees seats when even all of them
/// would leave the ask short.
#[test]
#[allow(clippy::too_many_lines)]
fn a_room_shortfall_takes_back_an_idle_seat_and_a_hopeless_one_frees_nothing() {
    let _lock = host::plugin_lock();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    for (word, closes) in [
        ("promise", true),
        ("step", true),
        ("promise", false),
        ("step", false),
    ] {
        host::reset();
        let mut served = Served::open();
        let (b_model, b_workspace) = second_hybrid(&served);
        let a_model = served.model.0.raw;
        let reserve = as_one_budget_of(a_model, 2, |reserve| 10 * reserve);
        as_one_budget_of(b_model.0.raw, 2, |reserve| 10 * reserve);
        let words = SeatWords::of(&served);
        let template = served.seat(0);
        let b = |slot: u32| SeatContextRepr {
            slot,
            model: b_model,
            workspace: b_workspace,
            ..template
        };
        assert_eq!(words.acquire(b(0)), 0);
        {
            let mut held = executor::backend();
            let load = held.residents().models[&b_model.0.raw];
            crate::seat_lifecycle::ensure(&mut held, load, &[0]).expect("the second's seat made");
        }
        assert_eq!(made_seats(b_model.0.raw), 1);
        {
            let mut held = executor::backend();
            let load = held.residents().models[&b_model.0.raw];
            let (seat_reserve, seat_backed) =
                crate::hybrid_resident::seat_charges(&held.residents().loads[&load])
                    .expect("a seat");
            let unbacked = seat_reserve - seat_backed;
            assert!(unbacked > 0, "a hybrid seat carries an unbacked part");
            let promised = held.promised_memory();
            held.set_physical_room_for_test(Some(Some(if closes {
                promised + reserve - unbacked / 2
            } else {
                promised
            })));
        }
        let stood = if word == "promise" {
            assert_eq!(words.acquire(template), 0);
            words.promise(template, WINDOW as u64).granted == 1
        } else {
            match served.execute(0, 0, &prompts[0]) {
                Ok(row) => {
                    assert!(same_bits(&row, &solo[0][0]), "{word}: the engine's bits");
                    true
                }
                Err(status) => {
                    assert_eq!(status, Status::BUSY, "{word}");
                    false
                }
            }
        };
        assert_eq!(stood, closes, "{word}, closes {closes}");
        assert_eq!(
            made_seats(b_model.0.raw),
            usize::from(!closes),
            "{word}, closes {closes}: the idle seat given back only where it closes the gap"
        );
    }
    host::reset();
}

/// **A give-back's freed bytes go to the ask that freed them, not back to the giver** (the memory contract's C2): under
/// a shared budget of two records and a half, the second workspace keeps one seat made and empty and carries a promise
/// whose hold stands smaller than it needs (as one stated when its hold could not be raised); the first workspace holds a
/// promise, so its step on a seat nobody promised finds half a record beside the holds. The second's idle seat goes back
/// and the step is granted: the giver's holds are stated again only once the ask is answered, so its promise cannot take
/// the freed record first. The giver's hold then stands as far as the budget lets it.
///
/// **Mutation caught:** a give-back that states each giver's holds as it frees its seat (the giver's promise takes the
/// record back and the step is `BUSY` with the seat freed for nothing).
#[test]
fn a_givers_short_hold_does_not_take_back_what_it_gave() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    let reserve = as_one_budget_of(a_model, 2, |reserve| 2 * reserve + reserve / 2);
    as_one_budget_of(b_model.0.raw, 2, |reserve| 2 * reserve + reserve / 2);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let b = |slot: u32| SeatContextRepr {
        slot,
        model: b_model,
        workspace: b_workspace,
        ..template
    };
    for expected in 0..2 {
        assert_eq!(words.acquire(b(0)), expected);
    }
    {
        let mut held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        crate::seat_lifecycle::ensure(&mut held, load, &[0]).expect("the second's seat made");
    }
    // the second's promise stands without its hold
    assert_eq!(words.promise(b(1), WINDOW as u64).granted, 1);
    let b_account = {
        let held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        std::sync::Arc::clone(
            held.residents().loads[&load]
                .budget_account
                .as_ref()
                .expect("an account"),
        )
    };
    b_account.hold_ahead(0).expect("a smaller hold");
    // the first holds a record ahead: half a record beside the holds and the second's mapped seat
    for expected in 0..2 {
        assert_eq!(words.acquire(template), expected);
    }
    assert_eq!(words.promise(template, WINDOW as u64).granted, 1);
    assert_eq!(made_seats(b_model.0.raw), 1);
    let row = served
        .execute(1, 0, &prompts[0])
        .expect("the freed record goes to the step that asked");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(made_seats(b_model.0.raw), 0, "the idle seat given back");
    assert_eq!(
        budget_figures(a_model).0.0,
        reserve + extents_past(a_model, 1),
        "the step's record mapped"
    );
    host::reset();
}

/// **A room ask counts and frees only the idle seats that move it** (the memory contract's C2; one ledger since the
/// ADR-0016 amendment of 2026-11-17 and ADR-0069 step 2a): another workspace's idle decoder seat is reclaimable for an
/// ask of records of `P`, and for one the device's room refuses only by the unbacked promise it carries (a backed seat's
/// pages are not counted available before they are); a seat that moves nothing of the ask is neither counted nor freed.
///
/// **Mutation caught:** a give-back that counts and frees every idle seat for an ask the device's room refuses.
#[test]
fn a_room_ask_counts_only_the_idle_seats_that_move_it() {
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    let reserve = as_one_budget_of(a_model, 2, |reserve| 10 * reserve);
    as_one_budget_of(b_model.0.raw, 2, |reserve| 10 * reserve);
    let words = SeatWords::of(&served);
    assert_eq!(
        words.acquire(SeatContextRepr {
            slot: 0,
            model: b_model,
            workspace: b_workspace,
            ..served.seat(0)
        }),
        0
    );
    let held = {
        let mut held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        crate::seat_lifecycle::ensure(&mut held, load, &[0]).expect("the second's seat made");
        held
    };
    let load = held.residents().models[&a_model];
    let (seat_reserve, seat_backed) = {
        let b_load = held.residents().models[&b_model.0.raw];
        crate::hybrid_resident::seat_charges(&held.residents().loads[&b_load]).expect("a seat")
    };
    assert_eq!(seat_reserve, reserve);
    // the seat's record and the extent its release unmaps (the second's pool holds that seat alone)
    let unmaps = {
        let b_load = held.residents().models[&b_model.0.raw];
        held.residents().loads[&b_load]
            .kv_pool
            .as_ref()
            .expect("a pool")
            .extents_past_records(1, crate::placement::page_bytes())
    };
    let counted = |room| crate::seat_lifecycle::reclaimable_records(&held, load, room);
    assert_eq!(counted(false), reserve + unmaps, "a record of P");
    assert_eq!(
        counted(true),
        if seat_reserve > seat_backed {
            reserve + unmaps
        } else {
            0
        },
        "the device's room only by the seat's unbacked promise"
    );
    drop(held);
    host::reset();
}

/// Tests: **puts a plan's `@budget` on `model`'s load as `set_precision_plan` takes it and on its account as the seal does**
/// (ABI 52, `seat_lifecycle::cap_account`), zero for a plan that names none; the seal's refusal where the cap does not
/// hold the model's records.
/// **A cap of `records` seats' records on `model`'s account**: their reserve and the pool's extents past their blocks,
/// from the pool's shape (ADR-0069 step 4: the extents are charged on the account as backed).
fn records_cap(model: u64, records: u64, reserve: u64) -> u64 {
    records * reserve + extents_past(model, records as usize)
}

fn cap_model(model: u64, cap: u64) -> Result<(), crate::encoder_load::CpuResidentError> {
    let mut held = executor::backend();
    let load = held.residents().models[&model];
    let row = held.residents_mut().loads.get_mut(&load).expect("the load");
    row.precision = Some(crate::precision::EncoderPrecision {
        one_budget: true,
        account_cap: cap,
        ..Default::default()
    });
    crate::seat_lifecycle::cap_account(row)
}

/// **Under a plan that names the key/value disk store a model's `@budget` is held to the seat at the tier's floor**
/// (`CpuResidentLoad::served_seat_record`). The fixture's window of 20 blocks lies within the one extent the floor's 17
/// blocks are backed in, so there the tiered record is the whole one, and it is no less than what the made pool
/// charges for a seat at the floor (the seat's own part and that extent, the whole record at most). Read at a window
/// of eight such extents the tiered record is the smaller: a cap between the two is refused for a plan with no store
/// and taken for a tiered one, and a cap below the floor seat is refused for both.
///
/// **Mutation caught:** a tiered plan's cap held to the whole window (a `@budget` the tier serves under is refused),
/// a plan with no store held to the floor (it starts and serves no request), or a floor seat below what a made seat
/// draws (its window's own parts or its extent left out).
#[test]
fn a_tiered_plans_budget_is_held_to_the_floor_seat() {
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let model = served.model.0.raw;
    let whole = as_one_budget(model, |reserve| 4 * reserve);
    let page = crate::placement::page_bytes();
    let mut held = executor::backend();
    let load = held.residents().models[&model];
    {
        let row = &held.residents().loads[&load];
        assert_eq!(row.served_seat_record(false).expect("the window"), whole);
        let pool = row.kv_pool.as_ref().expect("a pool");
        let drawn = whole - pool.record_charge(page) + pool.partial_extent_charge(page);
        assert_eq!(
            row.served_seat_record(true).expect("the floor seat"),
            whole.min(drawn),
            "a window within the floor's extent is its own record"
        );
    }
    let row = held.residents_mut().loads.get_mut(&load).expect("the load");
    let kv = row.hybrid.as_ref().expect("a program").widths.kv();
    row.positions = 8 * crate::kv_arena::extent_positions_for(kv, 17);
    let row = &held.residents().loads[&load];
    let whole = row.served_seat_record(false).expect("the window");
    let floor = row.served_seat_record(true).expect("the floor seat");
    assert!(floor < whole, "{floor} of {whole}");
    let fixed = row
        .budget_account
        .as_ref()
        .expect("an account")
        .own_mapped();
    let cap = fixed + (floor + whole) / 2 / page * page;
    assert!(crate::seat_lifecycle::admit_account_cap(row, cap, true).is_ok());
    let refused = crate::seat_lifecycle::admit_account_cap(row, cap, false)
        .expect_err("a plan with no store is owed one whole record");
    assert_eq!(refused.status(), Status::UNSUPPORTED);
    let refused = crate::seat_lifecycle::admit_account_cap(row, fixed + floor - page, true)
        .expect_err("short of the floor seat");
    assert!(refused.reason.contains("@budget"), "{}", refused.reason);
    drop(held);
    host::reset();
}

/// **A model's `@budget` caps its own account and its records stop there** (ABI 52, ADR-0050 amendment of 2026-11-16):
/// a load with no account of the device's budget cannot carry a cap (`INVALID`: a cap comes only with the one-budget
/// accounting); one seat's record as the begin reads it is the record a made seat draws; under a `P` of four records and a
/// half, a cap below one record is refused `UNSUPPORTED` by name with nothing put on the account, a cap of two records and
/// a half is put on it and echoed by `get_precision_plan` as `[1, cap, 0, 0]`, two seats are made and the third is
/// answered as the exhausted key/value pool with nothing taken while the device's budget still holds two records, and the
/// supply answers no seat more.
///
/// **Mutation caught:** the cap not put on the account (the third seat is made), the echo answered without it, a cap below
/// one record admitted, or a seat's record read off another figure than the one a made seat draws.
#[test]
fn a_models_budget_caps_its_account_and_its_records_stop_there() {
    use tenta_device::plugin::repr::{SeatAcquireRepr, SeatSupplyRepr, precision_role};
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let a_model = served.model.0.raw;
    let refused = cap_model(a_model, 1 << 30).expect_err("no account, no cap");
    assert_eq!(refused.status(), Status::INVALID, "{}", refused.reason);
    let reserve = as_one_budget(a_model, |reserve| 4 * reserve + reserve / 2);
    let page = crate::placement::page_bytes();
    {
        let held = executor::backend();
        let row = &held.residents().loads[&held.residents().models[&a_model]];
        assert_eq!(
            row.one_seat_record().expect("the begin's figure"),
            reserve,
            "one seat's record before the seal is the record a made seat draws"
        );
    }
    let refused = cap_model(a_model, reserve - page).expect_err("short of one record");
    assert_eq!(refused.status(), Status::UNSUPPORTED);
    assert!(refused.reason.contains("@budget"), "{}", refused.reason);
    let cap = 2 * reserve + reserve / 2;
    cap_model(a_model, cap).expect("a cap of two records and a half");
    let api = served.tables.seat_lifecycle.table;
    let template = served.seat(0);
    let acquire = || {
        answered(SeatAcquireRepr::UNWRITTEN, |out| {
            (api.acquire_seat.unwrap())(&template, out)
        })
        .expect("acquire_seat answers OK")
    };
    let figures = || {
        let held = executor::backend();
        let row = &held.residents().loads[&held.residents().models[&a_model]];
        let account = row.budget_account.as_ref().expect("an account");
        (
            account.own_mapped() + seat_unbacked(row),
            account.free(),
            row.acquired.iter().filter(|live| **live).count(),
        )
    };
    {
        let held = executor::backend();
        let plan = crate::encoder_load::get_precision_plan(&held, &template).expect("a plan");
        let entry = plan
            .iter()
            .find(|entry| entry.role == precision_role::POOL_ACCOUNTING)
            .expect("the accounting");
        assert_eq!(entry.parameters, [1, cap, 0, 0], "the cap echoed");
    }
    for expected in 0..2 {
        let taken = acquire();
        assert_eq!(
            (taken.seat, taken.exhausted),
            (expected, SeatAcquireRepr::EXHAUSTED_NONE)
        );
    }
    let before = figures();
    assert_eq!(
        before.0,
        2 * reserve + extents_past(a_model, 2),
        "two records under the cap"
    );
    assert!(
        before.1 >= 2 * reserve,
        "the device still holds two records"
    );
    let short = acquire();
    assert_eq!(
        (short.seat, short.exhausted),
        (SeatAcquireRepr::NO_SEAT, SeatAcquireRepr::EXHAUSTED_BLOCKS),
        "the third record passes the cap"
    );
    assert_eq!(figures(), before, "nothing taken");
    let supply = answered(SeatSupplyRepr::UNWRITTEN, |out| {
        (api.get_seat_supply.unwrap())(&template, out)
    })
    .expect("get_seat_supply answers OK");
    assert_eq!(supply.free_seats, 0, "no seat more under the cap");
    host::reset();
}

/// **A plan's zero is no cap** (ABI 52): under the same `P` of four records and a half, a load whose plan names
/// `[1, 0, 0, 0]` makes four seats, the fifth refused by `P` alone, exactly as a load whose plan names no cap at all, and
/// its effective plan echoes zero.
///
/// **Mutation caught:** a zero cap put on the account as a cap of nothing (no seat is made).
#[test]
fn a_plans_zero_puts_no_cap_on_the_account() {
    use tenta_device::plugin::repr::{SeatAcquireRepr, precision_role};
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let a_model = served.model.0.raw;
    let reserve = as_one_budget(a_model, |reserve| 4 * reserve + reserve / 2);
    cap_model(a_model, 0).expect("no cap");
    let api = served.tables.seat_lifecycle.table;
    let template = served.seat(0);
    let acquire = || {
        answered(SeatAcquireRepr::UNWRITTEN, |out| {
            (api.acquire_seat.unwrap())(&template, out)
        })
        .expect("acquire_seat answers OK")
    };
    for expected in 0..4 {
        assert_eq!(acquire().seat, expected, "seat {expected} under P alone");
    }
    {
        let held = executor::backend();
        let row = &held.residents().loads[&held.residents().models[&a_model]];
        let account = row.budget_account.as_ref().expect("an account");
        assert_eq!(
            account.own_mapped() + seat_unbacked(row),
            4 * reserve
                + row.kv_pool.as_ref().map_or(0, |pool| {
                    pool.extents_past_records(4, crate::placement::page_bytes())
                })
        );
        let plan = crate::encoder_load::get_precision_plan(&held, &template).expect("a plan");
        let entry = plan
            .iter()
            .find(|entry| entry.role == precision_role::POOL_ACCOUNTING)
            .expect("the accounting");
        assert_eq!(entry.parameters, [1, 0, 0, 0], "zero echoed");
    }
    host::reset();
}

/// **Two models with different caps on one budget, and a cap is a ceiling, never a claim on another model's seats**
/// (ABI 52): under a shared `P` of five records and a half, the first model capped at one record and the second at three,
/// the first's second promise is refused with nothing taken while the device's budget holds four records more, the
/// second's three promises are held and its fourth refused by its own cap with a record and a half free beside every
/// hold; once the second gives its promises back and keeps one idle seat made, the first's promised seat steps under its
/// cap with the engine's bits, and its step on a seat nobody promised is `BUSY` with the second's idle seat left made and
/// mapped: giving it back could not raise the first's cap.
///
/// **Mutation caught:** a cap left off one account (its next promise is granted), one cap for both (the second's third
/// promise is refused), or a give-back that counts another workspace's idle seat toward an account short of its own cap
/// (the second's idle seat is given back for nothing).
#[test]
#[allow(clippy::too_many_lines)]
fn two_models_with_different_caps_share_one_budget_and_take_no_seat_past_their_own_cap() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    let reserve = as_one_budget_of(a_model, 2, |reserve| 5 * reserve + reserve / 2);
    as_one_budget_of(b_model.0.raw, 2, |reserve| 5 * reserve + reserve / 2);
    assert!(budget_figures(a_model).0.2, "one budget shared");
    cap_model(a_model, records_cap(a_model, 1, reserve)).expect("the first's cap");
    cap_model(b_model.0.raw, records_cap(b_model.0.raw, 3, reserve)).expect("the second's cap");
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    let b = |slot: u32| SeatContextRepr {
        slot,
        model: b_model,
        workspace: b_workspace,
        ..template
    };
    for expected in 0..SEATS {
        assert_eq!(words.acquire(a(0)), expected);
        assert_eq!(words.acquire(b(0)), expected);
    }
    let device_free = || {
        let held = executor::backend();
        let row = &held.residents().loads[&held.residents().models[&a_model]];
        row.budget_account.as_ref().expect("an account").free()
    };
    // the first: one record held ahead, the second refused by its cap with four records free beside the hold
    assert_eq!(words.promise(a(0), WINDOW as u64).granted, 1);
    let before = budget_figures(a_model);
    assert_eq!((before.0).1, promise_held(a_model, 1));
    assert!(device_free() >= 4 * reserve, "the device holds four more");
    assert_eq!(
        words.promise(a(1), WINDOW as u64).granted,
        0,
        "past its cap"
    );
    assert_eq!(budget_figures(a_model), before, "nothing taken");
    // the second: three records held ahead, the fourth refused by its own cap with a record and a half free
    for slot in 0..3 {
        assert_eq!(words.promise(b(slot), WINDOW as u64).granted, 1, "{slot}");
    }
    assert_eq!(
        budget_figures(b_model.0.raw).0.1,
        promise_held(b_model.0.raw, 3)
    );
    assert!(device_free() >= reserve, "a record free beside every hold");
    let before = budget_figures(b_model.0.raw);
    assert_eq!(
        words.promise(b(3), WINDOW as u64).granted,
        0,
        "past its cap"
    );
    assert_eq!(budget_figures(b_model.0.raw), before, "nothing taken");
    // the second gives its promises back and keeps one seat made and idle
    for slot in 0..3 {
        assert_eq!(words.promise(b(slot), 0).granted, 1);
    }
    {
        let mut held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        crate::seat_lifecycle::ensure(&mut held, load, &[0]).expect("the second's seat made");
    }
    assert_eq!(made_seats(b_model.0.raw), 1);
    assert_eq!(
        budget_figures(b_model.0.raw).0.0,
        reserve + extents_past(b_model.0.raw, 1)
    );
    // the first's promised seat steps from its hold, at its cap
    let row = served.execute(0, 0, &prompts[0]).expect("a prompt");
    assert!(same_bits(&row, &solo[0][0]), "the engine's bits");
    assert_eq!(
        budget_figures(a_model).0.0,
        records_cap(a_model, 1, reserve),
        "at its cap"
    );
    // its step on a seat nobody promised: past its cap, BUSY, and the second's idle seat stays
    let other = budget_figures(b_model.0.raw);
    assert_eq!(served.execute(1, 0, &prompts[0]), Err(Status::BUSY));
    assert_eq!(made_seats(a_model), 1);
    assert_eq!(
        made_seats(b_model.0.raw),
        1,
        "no seat given back for nothing"
    );
    assert_eq!(budget_figures(b_model.0.raw), other);
    host::reset();
}

/// **A capped account short of the device, not of its cap, still takes back another model's idle seat** (ABI 52; the
/// memory contract's C2): under a shared `P` of two records and a half, the first model capped at two records holds one
/// promised and made seat and the second keeps one idle seat; the first's step on a seat nobody promised finds half a
/// record beside every hold and a record under its cap, so the second's idle seat goes back and the step answers the
/// engine's bits, the first now at its cap.
///
/// **Mutation caught:** a give-back predicate that stops at the cap's room before the device's (the step is `BUSY`), or
/// one that takes the device's room past the cap's.
#[test]
fn a_capped_account_short_of_the_device_takes_back_an_idle_seat_under_its_cap() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    let reserve = as_one_budget_of(a_model, 2, |reserve| 2 * reserve + reserve / 2);
    as_one_budget_of(b_model.0.raw, 2, |reserve| 2 * reserve + reserve / 2);
    cap_model(a_model, records_cap(a_model, 2, reserve)).expect("the first's cap");
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    let b = |slot: u32| SeatContextRepr {
        slot,
        model: b_model,
        workspace: b_workspace,
        ..template
    };
    // both acquire their ids (shared: ids alone)
    for expected in 0..2 {
        assert_eq!(words.acquire(a(0)), expected);
        assert_eq!(words.acquire(b(0)), expected);
    }
    {
        let mut held = executor::backend();
        let load = held.residents().models[&b_model.0.raw];
        crate::seat_lifecycle::ensure(&mut held, load, &[0]).expect("the second's seat made");
    }
    assert_eq!(words.promise(a(0), WINDOW as u64).granted, 1);
    served
        .execute(0, 0, &prompts[0])
        .expect("the promised seat");
    assert_eq!(made_seats(b_model.0.raw), 1, "nobody short yet");
    let row = served
        .execute(1, 0, &prompts[0])
        .expect("the step finds the record the idle seat gave back");
    assert!(same_bits(&row, &solo[0][0]), "the engine's bits");
    assert_eq!(made_seats(b_model.0.raw), 0, "the idle seat given back");
    assert_eq!(
        budget_figures(a_model).0.0,
        records_cap(a_model, 2, reserve),
        "at its cap"
    );
    host::reset();
}

/// **A seat that holds positions is never a spare; one that holds nothing is** (ADR-0069 step 4, the coordinator's
/// condition of 2026-11-22): a trim of a seat standing at 256 positions, with a prefix published from it, leaves it made
/// at its id and makes no spare; once a cut to nothing leaves it empty, its record is the workspace's spare (alone on
/// the device, kept), its buffers off the id, and the published prefix stands, a host copy of its own on the CPU, not
/// the seat's buffers. The next step takes the spare back, zeroed, with the engine's bits.
///
/// **Mutation (run).** Trim without the emptiness check: the first trim makes a spare of the seat holding positions.
#[test]
fn a_seat_holding_positions_is_never_a_spare() {
    use tenta_device::plugin::repr::PrefixShareRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let mut served = Served::open();
    let model = served.model.0.raw;
    let spares = || {
        let held = executor::backend();
        let load = held.residents().models[&model];
        let row = &held.residents().loads[&load];
        (row.spare_seats.len(), row.hybrid_seats[0].is_some())
    };
    let trim = || {
        let mut held = executor::backend();
        let load = held.residents().models[&model];
        crate::seat_lifecycle::trim(&mut held, load, 0).expect("a trim");
    };
    served
        .prefill(&[(0, false, 0, &prompts[0][..256])])
        .expect("seat 0 holds 256 positions");
    let snapshots = served.tables.recurrent_snapshots.table;
    status((snapshots.set_snapshot_budget.unwrap())(
        &served.seat(0),
        64 << 20,
    ))
    .expect("a snapshot budget");
    let sharing = served.tables.cache_sharing.table;
    let share = PrefixShareRepr {
        struct_size: std::mem::size_of::<PrefixShareRepr>(),
        security: served.world.security,
        device_incarnation: served.device.generation(),
        model: served.model,
        workspace: served.workspace,
        slot: 0,
        scope: PrefixShareRepr::SCOPE_CONTEXT,
        handle: 7,
        positions: 256,
        owner_tenant: 1,
        owner_context: 5,
    };
    assert_eq!(
        answered(7_u32, |out| (sharing.publish_prefix.unwrap())(&share, out)),
        Ok(1),
        "a prefix published from the seat"
    );
    trim();
    assert_eq!(spares(), (0, true), "a seat holding positions is no spare");
    served.truncate(0, 0).expect("cut to nothing");
    trim();
    assert_eq!(spares(), (1, false), "an empty seat's record is the spare");
    {
        let held = executor::backend();
        let load = held.residents().models[&model];
        assert!(
            held.residents().loads[&load]
                .hybrid_published
                .contains_key(&7),
            "the published prefix stands"
        );
    }
    // the next step on the seat takes the spare back, zeroed
    let row = served.execute(0, 0, &prompts[0]).expect("a prompt");
    assert!(
        same_bits(&row, &solo[0][0]),
        "the spare zeroed: the engine's bits"
    );
    host::reset();
}

/// **A slot the record pools hold backed with no buffers behind it is refused, the slot given back** (the review of
/// 3e82513dd, its Medium): seat 3's buffers taken away behind the pools' back (its slot still held and backed), a word
/// that makes it is refused by name and the seat holds no slot after, never answered as a seat made with nothing in it.
///
/// **Mutation (run).** Answer the disagreement as an allocated seat: the word is not refused.
#[test]
fn a_backed_slot_with_no_buffers_is_refused_and_given_back() {
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let model = served.model.0.raw;
    let load = {
        let mut held = executor::backend();
        let load = held.residents().models[&model];
        let row = held.residents_mut().loads.get_mut(&load).expect("the load");
        assert!(row.records.backed(tenta_pool_runtime::RecordKind::State, 3));
        drop(row.hybrid_seats[3].take());
        load
    };
    let refused = {
        let mut held = executor::backend();
        crate::seat_lifecycle::ensure(&mut held, load, &[3]).expect_err("a disagreement")
    };
    assert!(
        refused
            .reason
            .contains("a spare record with no seat's buffers"),
        "{}",
        refused.reason
    );
    let held = executor::backend();
    let row = &held.residents().loads[&load];
    assert_eq!(
        row.records.slot(tenta_pool_runtime::RecordKind::State, 3),
        None,
        "the slot given back"
    );
    assert!(row.hybrid_seats[3].is_none());
    drop(held);
    host::reset();
}

/// **The placement report states the key/value disk tier's slots, its free slots and its leaving blocks** (ABI 62/66,
/// ADR-0069 B3 step 2): zero on a load with no tier; on one given a tier of eight slots, eight and eight and none
/// leaving.
///
/// **Mutation caught:** the report's store figures left at zero beside a tier, or another load's.
#[test]
fn the_placement_report_states_the_disk_tiers_store() {
    let _lock = host::plugin_lock();
    host::reset();
    let served = Served::open();
    let report = served.placement_report(0);
    assert_eq!(
        (report.store_blocks, report.store_free, report.leaving),
        (0, 0, 0)
    );
    {
        let mut held = executor::backend();
        let load = held.residents().models[&served.model.0.raw];
        let row = held.residents_mut().loads.get_mut(&load).expect("the load");
        let pool = row.kv_pool.clone().expect("the hybrid's pool");
        let bytes = 8 * pool.block_bytes() * 2 * pool.layers() as u64;
        row.kv_tier = Some(
            crate::kv_tier::CpuKvTier::create(&pool, &std::env::temp_dir(), bytes)
                .expect("the tier"),
        );
    }
    let report = served.placement_report(0);
    assert_eq!(
        (report.store_blocks, report.store_free, report.leaving),
        (8, 8, 0)
    );
}

/// **A made seat's growth that takes the free blocks a promise counted is a MEMORY shortage with no effect** (ADR-0069
/// step 4, the coordinator's ruling Q1 of 2026-11-23: `map_keeping_promises`; ADR-0067): on extents of 32 blocks with `P`
/// two own parts and one extent, a seat nobody promised steps a 37-position prompt (three blocks) and a promise of a
/// whole window (20 blocks) fits the 29 free blocks, so it holds its own part alone. The first seat's next chunk would
/// grow it to 15 blocks, leaving the promise 17: its grant draws the hold, the hold stated again to the promise's need
/// (its own part and an extent) is refused by `P`, so the growth is unmapped whole and the step answers `BUSY` with the
/// group 39 sentence `records-short bytes=<extent> need=state`, every figure as before; the promised seat is then made
/// with the engine's bits.
///
/// **Mutation caught:** a growth whose hold is not stated again (the chunk grows on the promise's blocks, and the
/// promised seat is refused at its make); a refused restatement that keeps the growth (the figures move).
#[test]
fn a_growth_that_takes_the_free_blocks_a_promise_counted_is_a_memory_shortage_with_no_effect() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    // (a second model shares the device's budget, so a promise holds its record ahead)
    let (b_model, _) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    let exact = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 32, "an extent of one grain");
        2 * (reserve - pool.record_charge(page)) + pool.partial_extent_charge(page)
    };
    as_one_budget_written(a_model, exact);
    as_one_budget_written(b_model.0.raw, exact);
    let (own, extent) = own_and_extent(a_model);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    for expected in 0..2 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    served
        .execute(0, 0, &prompts[1])
        .expect("a seat nobody promised");
    assert_eq!(
        mapped_and_held(a_model),
        (own + extent, 0),
        "three blocks of one extent"
    );
    assert_eq!(words.promise(a(1), WINDOW as u64).granted, 1);
    assert_eq!(
        mapped_and_held(a_model),
        (own + extent, own),
        "the promise in the free blocks"
    );
    let before = budget_figures(a_model);
    let blocks = |model: u64| {
        let held = executor::backend();
        let load = held.residents().models[&model];
        held.residents().loads[&load].hybrid_seats[0]
            .as_ref()
            .map(|seat| (seat.kv.blocks().len(), seat.held))
    };
    assert_eq!(blocks(a_model), Some((3, 37)));
    assert_eq!(
        served.execute(0, 37, &prompts[0][..200]),
        Err(Status::BUSY),
        "the growth would take the promise's blocks"
    );
    let record = crate::plugin::last_record();
    assert_eq!(
        (record.code, record.text()),
        (
            tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
            Some(format!("records-short bytes={extent} need=state").as_str())
        ),
        "the whole sentence"
    );
    assert_eq!(budget_figures(a_model), before, "every figure as before");
    assert_eq!(blocks(a_model), Some((3, 37)), "the seat as it stood");
    let row = served
        .execute(1, 0, &prompts[0])
        .expect("the promised seat is made");
    assert!(same_bits(&row, &solo[0][0]));
    host::reset();
}

/// **A growth `P` cannot back is a MEMORY shortage the word waits on, and the same word steps once a seat goes back**
/// (ADR-0069 step 4, block-by-block growth; ADR-0067: no `429` while a give-back can free a block): on extents of 32
/// blocks with `P` two own parts and one extent, two seats nobody promised are made at their first block; the first
/// prefills 300 positions (19 blocks), so the second's 300-position prompt would need an extent `P` does not hold. The
/// word answers `BUSY` with the whole group 39 sentence `records-short bytes=<extent> need=state`, every figure and the
/// seat as they were; the first seat released and retired, the same word steps with the engine's bits.
///
/// **Mutation caught:** a growth refused as anything but the `BUSY` MEMORY shortage (an `INVALID` refusal).
#[test]
fn a_growth_under_a_full_budget_is_a_shortage_the_word_waits_on() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    drop(plane);
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    as_one_budget_written(a_model, |reserve, pool| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 32, "an extent of one grain");
        2 * (reserve - pool.record_charge(page)) + pool.partial_extent_charge(page)
    });
    let (_, extent) = own_and_extent(a_model);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    for expected in 0..2 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    let row = served.execute(0, 0, &prompts[0]).expect("the first seat");
    assert!(same_bits(&row, &solo[0][0]));
    let before = budget_figures(a_model);
    let named = crate::seat_lifecycle::growth_refusals_named_for_test();
    assert_eq!(
        served.execute(1, 0, &prompts[0]),
        Err(Status::BUSY),
        "the second seat's growth needs an extent P does not hold"
    );
    assert_eq!(
        crate::seat_lifecycle::growth_refusals_named_for_test(),
        named + 1,
        "a growth nothing served names its backing's refusal on stderr, once"
    );
    let record = crate::plugin::last_record();
    assert_eq!(
        (record.code, record.text()),
        (
            tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
            Some(format!("records-short bytes={extent} need=state").as_str())
        ),
        "the whole sentence"
    );
    assert_eq!(budget_figures(a_model), before, "every figure as before");
    served.release(0).expect("released");
    assert_eq!(
        (words.lifecycle.retire_seat.expect("retire_seat"))(&a(0)),
        Status::OK
    );
    let row = served
        .execute(1, 0, &prompts[0])
        .expect("the same word steps once a seat went back");
    assert!(same_bits(&row, &solo[0][0]));
    host::reset();
}

/// **A promise on a made seat a growth mapped partway maps its window at once, so another seat's growth never takes its
/// blocks** (ADR-0069 step 4: a promise is its whole window in this step, and a made seat's growth is held by nobody;
/// ADR-0067: a promise is a promise): alone on the device (so `acquire_seat` makes each seat at its first block), on
/// extents of 32 blocks with `P` two own parts and one extent, seat 1's promise of a whole window grows it to its 20
/// blocks in the one extent; seat 0's 300-position prompt would then need an extent `P` does not hold and waits as the
/// MEMORY shortage, and the promised seat steps the same prompt with the engine's bits on the blocks its promise mapped.
///
/// **Mutation caught:** a promise on a made seat that maps nothing (seat 0 grows on the promise's blocks, and the promised
/// seat waits instead).
#[test]
fn a_promise_on_a_made_seat_maps_its_window_before_another_seat_grows() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    drop(plane);
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    as_one_budget_written(a_model, |reserve, pool| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 32, "an extent of one grain");
        2 * (reserve - pool.record_charge(page)) + pool.partial_extent_charge(page)
    });
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    for expected in 0..2 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    let blocks = |slot: usize| {
        let held = executor::backend();
        let load = held.residents().models[&a_model];
        held.residents().loads[&load].hybrid_seats[slot]
            .as_ref()
            .map(|seat| seat.kv.blocks().len())
    };
    assert_eq!(
        (blocks(0), blocks(1)),
        (Some(1), Some(1)),
        "made at their first block"
    );
    assert_eq!(words.promise(a(1), WINDOW as u64).granted, 1);
    assert_eq!(
        blocks(1),
        Some(WINDOW.div_ceil(16)),
        "the promise's window mapped"
    );
    assert_eq!(
        served.execute(0, 0, &prompts[0]),
        Err(Status::BUSY),
        "seat 0 waits: the free blocks are the promise's"
    );
    let row = served
        .execute(1, 0, &prompts[0])
        .expect("the promised seat steps");
    assert!(same_bits(&row, &solo[0][0]));
    host::reset();
}

/// **A growth `P` cannot give asks another workspace's idle seats first, as a make does, and then fits** (ADR-0069 step
/// 4, gap 1 of commit A's review; ADR-0067's give rule): two models share the device on extents of 32 blocks, `P` three
/// own parts and two extents. The second model's seat is made and idle (its own part and an extent). The first model's seat 0 prefills 300 positions (19 blocks of its extent), and its seat 1 is
/// made at its first block beside it (its own part, the last of `P`); seat 1's 300-position prompt then needs a second
/// extent of the first model's pool, which `P` holds only once the second model's spare goes back: the growth gives it
/// back and steps with the engine's bits, the idle seat freed.
///
/// **Mutation caught:** a growth that answers short without asking the idle seats (the prompt is refused `BUSY`, the
/// idle seat kept).
#[test]
fn a_growth_short_of_p_takes_back_another_workspaces_idle_seat_and_fits() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let solo = solo(&prompts[..1], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    let exact = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 32, "an extent of one grain");
        3 * (reserve - pool.record_charge(page)) + 2 * pool.partial_extent_charge(page)
    };
    as_one_budget_written(a_model, exact);
    as_one_budget_written(b_model.0.raw, exact);
    let words = SeatWords::of(&served);
    let template = served.seat(0);
    let a = |slot: u32| SeatContextRepr { slot, ..template };
    assert!(
        ensure_seat(&served, b_model, b_workspace),
        "the second model's seat made"
    );
    assert_eq!(
        made_seats(b_model.0.raw),
        1,
        "an idle seat of the second model"
    );
    for expected in 0..2 {
        assert_eq!(words.acquire(a(0)), expected);
    }
    let row = served.execute(0, 0, &prompts[0]).expect("seat 0");
    assert!(same_bits(&row, &solo[0][0]));
    let row = served
        .execute(1, 0, &prompts[0])
        .expect("seat 1 grows once the idle seat went back");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(made_seats(b_model.0.raw), 0, "the idle seat given back");
    host::reset();
}

/// Tests: promises seat `slot` of the served model its window, as a served request opens on it (its record whole).
fn promised_whole(served: &Served, slot: u32) {
    let words = SeatWords::of(served);
    assert_eq!(words.promise(served.seat(slot), WINDOW as u64).granted, 1);
}

/// Tests: promises `seat` its window and gives the promise back, as a served request leaves its seat: its record grown
/// whole, the seat idle (a spare once trimmed, ADR-0069 step 4's hysteresis).
fn whole_and_idle(words: &SeatWords, seat: SeatContextRepr) {
    assert_eq!(words.promise(seat, WINDOW as u64).granted, 1);
    assert_eq!(words.promise(seat, 0).granted, 1);
}

/// Tests: attaches a key/value store of `blocks` slots to `model`'s pool, the load's tier as `kv_tier_of` gives it.
fn attach_a_store(model: u64, blocks: u64) {
    let mut held = executor::backend();
    let load = held.residents().models[&model];
    let row = held.residents_mut().loads.get_mut(&load).expect("the load");
    let pool = std::sync::Arc::clone(row.kv_pool.as_ref().expect("a pool"));
    let tier = crate::kv_tier::CpuKvTier::create(
        &pool,
        &std::env::temp_dir(),
        blocks * pool.block_bytes() * 2 * pool.layers() as u64,
    )
    .expect("the tier");
    row.kv_tier = Some(tier);
}

/// Tests: `(blocks mapped, blocks on the store)` of seat `slot` of `model` at its id.
fn seat_blocks(model: u64, slot: usize) -> (usize, usize) {
    let held = executor::backend();
    let load = held.residents().models[&model];
    let row = &held.residents().loads[&load];
    let kv = &row.hybrid_seats[slot].as_ref().expect("a made seat").kv;
    let region = kv.region();
    row.kv_pool
        .as_ref()
        .expect("a pool")
        .with_pool(|pool| {
            let mapped = pool.table.held(region).expect("its blocks");
            let on_card = pool
                .table
                .card_blocks_in_tail(region, mapped)
                .expect("its card blocks");
            (mapped, mapped - on_card)
        })
        .expect("a table")
}

/// Tests: a served hybrid on extents of 32 blocks under one budget of `seats` own parts and one extent, a store of 16
/// slots attached; its model.
fn served_over_a_store(seats: u64) -> (Served, u64) {
    served_over_a_store_of(seats, 1)
}

/// [`served_over_a_store`] under a budget of `extents` extents.
fn served_over_a_store_of(seats: u64, extents: u64) -> (Served, u64) {
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let served = Served::open();
    drop(plane);
    let model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    as_one_budget_written(model, |reserve, pool| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 32, "an extent of one grain");
        seats * (reserve - pool.record_charge(page)) + extents * pool.partial_extent_charge(page)
    });
    attach_a_store(model, 16);
    (served, model)
}

/// Tests: says the card of `model`'s tier rule is `card` blocks (a device whose budget backs fewer blocks than the
/// test model's window of 20: the fixture's smallest extent is 32), the floor the tier's.
fn say_the_card(model: u64, card: usize) {
    let held = executor::backend();
    let load = held.residents().models[&model];
    let row = &held.residents().loads[&load];
    let floor = row.kv_tier.as_ref().expect("a tier").floor_blocks();
    row.kv_pool
        .as_ref()
        .expect("a pool")
        .hold_the_store_for_one_region(card, floor)
        .expect("the rule set");
}

/// Tests: the region the table of `model`'s pool promises the tier, as a seat slot of the load.
fn tiered_seat(model: u64) -> Option<usize> {
    let held = executor::backend();
    let load = held.residents().models[&model];
    let row = &held.residents().loads[&load];
    let region = row.kv_pool.as_ref().expect("a pool").tiered_region()?;
    row.hybrid_seats
        .iter()
        .position(|seat| seat.as_ref().is_some_and(|seat| seat.kv.region() == region))
}

/// **Over a disk tier the store is promised to one request at a time, the one whose window passes what the budget
/// backs** (decision 9 of ADR-0069's amendment of 2026-11-23, the table's rule): a card said to back 18 blocks under a
/// window of 20, `P` three own parts and one extent of 32 blocks, a store of 16 slots, and an idle seat 2 nobody
/// promised holding 14 blocks. Seat 0's promise is the tier's: it writes its prompt of 300 positions in two chunks (19 blocks
/// where 18 are left, its own oldest blocks moving to the store), the prompt's last row and the next token the engine's
/// bits. Seat 1's promise beside it is not granted (a request waits in its queue: no second request rotates through
/// the disk) and moves nothing. Seat 0 released, the tier is free, no slot of the store is held, and seat 1's promise
/// is the tier's.
///
/// **Mutation caught:** a promise that never asks the table (seat 1 is granted beside seat 0); a release that keeps
/// the table's promise (seat 1 is refused after it); a window mapped at the promise (seat 0's is refused: 20 blocks
/// where 18 are left).
#[test]
fn over_a_disk_tier_the_store_is_promised_to_one_request_at_a_time() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts[..1], &continuations[..1]);
    let (mut served, model) = served_over_a_store(3);
    say_the_card(model, 18);
    let words = SeatWords::of(&served);
    for expected in 0..3 {
        assert_eq!(words.acquire(served.seat(0)), expected);
    }
    served
        .execute(2, 0, &prompts[0][..220])
        .expect("the idle seat's fourteen blocks");
    assert!(served.promised(0, 300), "the request past the card");
    assert_eq!(tiered_seat(model), Some(0));
    assert!(!served.promised(1, 37), "one request at a time");
    assert_eq!(tiered_seat(model), Some(0));
    served
        .execute(0, 0, &prompts[0][..256])
        .expect("seat 0's first chunk");
    let row = served
        .execute(0, 256, &prompts[0][256..])
        .expect("seat 0's last chunk over its own spill");
    assert!(same_bits(&row, &solo[0][0]), "the prompt's last row");
    let (mapped, on_tier) = seat_blocks(model, 0);
    assert_eq!(mapped, 19);
    assert!(on_tier >= 1, "18 blocks are left it: {on_tier}");
    assert_eq!(seat_blocks(model, 2), (14, 0), "nothing below a keep tail");
    assert!(!served.promised(1, 37), "still one");
    assert_eq!(
        seat_blocks(model, 0),
        (mapped, on_tier),
        "nothing moved for it"
    );
    let row = served
        .execute(0, prompts[0].len(), &continuations[0][..1])
        .expect("seat 0 decodes on");
    assert!(same_bits(&row, &solo[0][1]));
    served.release(0).expect("seat 0 released");
    assert_eq!(tiered_seat(model), None);
    assert_eq!(store_slots(model), (16, 16), "no slot kept");
    assert!(served.promised(1, 37), "the tier is the next request's");
    assert_eq!(tiered_seat(model), Some(1));
    host::reset();
}

/// Tests: spills the first `count` blocks of seat `slot` of `model` to its tier, as a room road's spill would.
fn spill_first_blocks(model: u64, slot: usize, count: usize) {
    let mut held = executor::backend();
    let load = held.residents().models[&model];
    let row = held.residents_mut().loads.get_mut(&load).expect("the load");
    let region = row.hybrid_seats[slot]
        .as_ref()
        .expect("a made seat")
        .kv
        .region();
    let mut tier = row.kv_tier.take().expect("a tier");
    let spilled = tier.spill(&held, region, count, count);
    held.residents_mut()
        .loads
        .get_mut(&load)
        .expect("the load")
        .kv_tier = Some(tier);
    assert_eq!(spilled.expect("spilled"), count);
}

/// **A promised seat's blocks on the disk tier come back before its step** (`seat_lifecycle::grow_claimed` asks
/// `CpuKvTier::fill_ahead`, the shared fill-back, after the write's word): `P` one own part and three extents of 32
/// blocks, a window of 20. Seat 0 is promised and writes 300 positions (19 blocks), its first four blocks leave for
/// the tier, and its next step finds the card with room past the free-room mark once an extent more is backed: the
/// four come back before the step, whose row is the engine's bits, and no slot of the store is held.
///
/// **Mutation caught:** a growth that asks no fill (the four blocks stay on the tier through the step).
#[test]
fn over_a_disk_tier_a_promised_seats_blocks_come_back_before_its_step() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts[..1], &continuations[..1]);
    let (mut served, model) = served_over_a_store_of(1, 3);
    let words = SeatWords::of(&served);
    assert_eq!(words.acquire(served.seat(0)), 0);
    assert!(served.promised(0, 300));
    let row = served.execute(0, 0, &prompts[0]).expect("seat 0's prompt");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(seat_blocks(model, 0), (19, 0));
    spill_first_blocks(model, 0, 4);
    assert_eq!(seat_blocks(model, 0), (19, 4));
    assert_eq!(store_slots(model), (16, 12));
    let row = served
        .execute(0, prompts[0].len(), &continuations[0][..1])
        .expect("seat 0 decodes on");
    assert!(same_bits(&row, &solo[0][1]));
    assert_eq!(seat_blocks(model, 0), (19, 0), "its blocks came back");
    assert_eq!(store_slots(model), (16, 16), "no slot kept");
    host::reset();
}

/// **A request the card holds is promised from the card alone, and one more that the card cannot hold beside it waits:
/// no live request's blocks move to the disk for it** (the owner's decision of 2026-11-23: requests that together pass
/// the device wait in the queue). `P` two own parts and one extent of 32 blocks, a window of 20. Seat 0 is promised
/// and writes 300 positions (19 blocks); seat 1's promise (20 blocks where 12 are free) is not granted and nothing of
/// seat 0 is on the store; seat 0 released, seat 1 is promised and writes its prompt with the engine's bits.
///
/// **Mutation caught:** a promise granted by what a spill of a live seat could free (seat 0's blocks move); the
/// table's promise kept past a release.
#[test]
fn over_a_disk_tier_a_request_the_card_cannot_hold_beside_a_live_one_waits() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts[..2], &continuations[..2]);
    let (mut served, model) = served_over_a_store(2);
    let words = SeatWords::of(&served);
    for expected in 0..2 {
        assert_eq!(words.acquire(served.seat(0)), expected);
    }
    assert!(served.promised(0, 300));
    assert_eq!(tiered_seat(model), None, "the card holds its window");
    let row = served.execute(0, 0, &prompts[0]).expect("seat 0's prompt");
    assert!(same_bits(&row, &solo[0][0]));
    assert!(!served.promised(1, 37), "the card holds one window");
    assert_eq!(seat_blocks(model, 0), (19, 0), "no live block moved");
    assert_eq!(store_slots(model), (16, 16));
    let row = served
        .execute(0, prompts[0].len(), &continuations[0][..1])
        .expect("seat 0 decodes on");
    assert!(same_bits(&row, &solo[0][1]));
    served.release(0).expect("seat 0 released");
    assert!(served.promised(1, 37));
    let row = served.execute(1, 0, &prompts[1]).expect("seat 1's prompt");
    assert!(same_bits(&row, &solo[1][0]));
    host::reset();
}

/// **Two requests the card holds are both promised over a disk tier, and neither touches it**: `P` two own parts and two
/// extents of 32 blocks, a window of 20. Both promises are granted (the second's blocks are backed past the first's,
/// which the table keeps for it), both prompts are written with the engine's bits, and no block is on the store.
///
/// **Mutation caught:** a promise's backing that counts the pool's free blocks without the other promises' (the
/// second promise finds 30 free blocks, 19 of them the first's, and is refused).
#[test]
fn over_a_disk_tier_two_requests_the_card_holds_are_both_promised() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts[..2], &continuations[..2]);
    let (mut served, model) = served_over_a_store_of(2, 2);
    let words = SeatWords::of(&served);
    for expected in 0..2 {
        assert_eq!(words.acquire(served.seat(0)), expected);
    }
    assert!(served.promised(0, 300));
    assert!(served.promised(1, 37), "the card holds both windows");
    assert_eq!(tiered_seat(model), None);
    let row = served.execute(1, 0, &prompts[1]).expect("seat 1's prompt");
    assert!(same_bits(&row, &solo[1][0]));
    let row = served.execute(0, 0, &prompts[0]).expect("seat 0's prompt");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(seat_blocks(model, 0), (19, 0));
    assert_eq!(store_slots(model), (16, 16));
    host::reset();
}

/// **A promised request maps its window after a give-back unmapped the extent its blocks lay in** (a promise's bytes
/// are held in the device's budget, not its extents): `P` three own parts and two extents of 32 blocks. Three requests
/// are promised (57 blocks still to map over two extents); the third writes a prompt and is released, and the cut of
/// what it mapped gives the second extent back (three blocks are in use). Seat 0 then writes 300 positions (18 more blocks where 30 are free and 19 of them
/// are seat 1's): the pool is backed past seat 1's blocks and both prompts are the engine's bits, nothing on the store.
///
/// **Mutation caught:** a growth that counts the pool's free blocks without the other promises' (seat 0's prompt is
/// refused `BUSY` on 11 blocks of room).
#[test]
fn over_a_disk_tier_a_promised_request_maps_its_window_after_a_give_back() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts[..2], &continuations[..2]);
    let (mut served, model) = served_over_a_store_of(3, 2);
    let words = SeatWords::of(&served);
    for expected in 0..3 {
        assert_eq!(words.acquire(served.seat(0)), expected);
    }
    for slot in 0..3 {
        assert!(served.promised(slot, 300), "seat {slot}");
    }
    assert_eq!(backed_extents(model), 2);
    served.execute(2, 0, &prompts[1]).expect("seat 2's prompt");
    served.release(2).expect("seat 2 released");
    assert_eq!(backed_extents(model), 1, "the give-back's unmap");
    let row = served.execute(0, 0, &prompts[0]).expect("seat 0's prompt");
    assert!(same_bits(&row, &solo[0][0]));
    let row = served.execute(1, 0, &prompts[1]).expect("seat 1's prompt");
    assert!(same_bits(&row, &solo[1][0]));
    assert_eq!(store_slots(model), (16, 16));
    host::reset();
}

/// Tests: the extents `model`'s pool holds backed.
fn backed_extents(model: u64) -> usize {
    let held = executor::backend();
    let load = held.residents().models[&model];
    held.residents().loads[&load]
        .kv_pool
        .as_ref()
        .expect("a pool")
        .backed_extents()
}

/// **A growth `P` cannot back moves an idle seat's oldest written blocks to the disk tier and maps the blocks they
/// left** (ADR-0069 B3: the shared room road, asked once `P` cannot back the growth): `P` three own parts and one
/// extent of 32 blocks. Seat 0, promised nothing, writes 300 positions (19 blocks, two below its keep tail); seat 1
/// writes 187 (12 blocks, none below its keep tail); one block is free. Seat 2's prompt of 37 positions needs three:
/// seat 0's two oldest blocks move to the store, seat 2 writes its prompt with the engine's bits, seat 1 keeps every
/// block on the card, and seat 0 decodes on through the stream window with the engine's bits.
///
/// **Mutation caught:** a growth that never asks the room road (seat 2's prompt is refused `BUSY`); a road told the
/// members' mapped blocks instead of their written positions; a spilled seat that steps without the stream window.
#[test]
fn a_growth_p_cannot_back_moves_an_idle_seats_oldest_blocks_to_the_disk_tier() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts[..2], &continuations[..2]);
    let (mut served, model) = served_over_a_store(3);
    let words = SeatWords::of(&served);
    for expected in 0..3 {
        assert_eq!(words.acquire(served.seat(0)), expected);
    }
    let row = served.execute(0, 0, &prompts[0]).expect("seat 0's prompt");
    assert!(same_bits(&row, &solo[0][0]));
    served
        .execute(1, 0, &prompts[0][..187])
        .expect("seat 1's twelve blocks");
    assert_eq!(
        (seat_blocks(model, 0), seat_blocks(model, 1)),
        ((19, 0), (12, 0))
    );
    let figures = mapped_and_held(model);
    let named = crate::seat_lifecycle::growth_refusals_named_for_test();
    let row = served
        .execute(2, 0, &prompts[1])
        .expect("seat 2's prompt on the blocks seat 0's spill left");
    assert!(same_bits(&row, &solo[1][0]), "seat 2's bits");
    // (the line was printed before every step's spill: 8 to 13 times a served tier run)
    assert_eq!(
        crate::seat_lifecycle::growth_refusals_named_for_test(),
        named,
        "a growth the room road served is no refusal and names none on stderr"
    );
    // the counter stands where the line is printed, and the line is printed nowhere else (the code alone is read:
    // a print put back into a try would pass the count above)
    let code = include_str!("seat_lifecycle.rs");
    assert_eq!(
        (
            code.matches("\"tenta-backend-cpu kv_growth_refused")
                .count(),
            code.matches(".line()").count(),
            code.matches("GROWTH_REFUSALS_NAMED_FOR_TEST.with(|count| count.set")
                .count(),
        ),
        (1, 1, 1),
        "the growth's refusal has one sentence, one print and one count"
    );
    assert_eq!(seat_blocks(model, 0), (19, 2), "seat 0's two oldest blocks");
    assert_eq!(seat_blocks(model, 1), (12, 0), "no block below a keep tail");
    assert_eq!(seat_blocks(model, 2), (3, 0));
    assert_eq!(store_slots(model), (16, 14));
    assert_eq!(mapped_and_held(model), figures, "`P` backs what it backed");
    let row = served
        .execute(0, prompts[0].len(), &continuations[0][..1])
        .expect("seat 0 decodes on over the stream window");
    assert!(same_bits(&row, &solo[0][1]), "the spilled seat's bits");
    host::reset();
}

/// **A member of the step gives only blocks below the position its own step writes from** (the road's `writes`): `P`
/// three own parts and one extent. Seat 0 holds 300 positions (19 blocks), seat 1 187 (12 blocks), one block free. One
/// word steps seat 0's next token (it writes from position 300) and seat 2's prompt of 37 positions (three blocks):
/// seat 0, a member of the step, gives its two oldest blocks, both rows are the engine's bits.
///
/// **Mutation caught:** the step's members stated as writing from position zero (seat 0 gives nothing and the word is
/// refused `BUSY`).
#[test]
fn a_member_of_the_step_gives_the_blocks_below_its_own_write() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts[..2], &continuations[..2]);
    let (mut served, model) = served_over_a_store(3);
    let words = SeatWords::of(&served);
    for expected in 0..3 {
        assert_eq!(words.acquire(served.seat(0)), expected);
    }
    served.execute(0, 0, &prompts[0]).expect("seat 0's prompt");
    served
        .execute(1, 0, &prompts[0][..187])
        .expect("seat 1's twelve blocks");
    let rows = served
        .prefill(&[
            (2, true, 0, &prompts[1]),
            (0, true, prompts[0].len(), &continuations[0][..1]),
        ])
        .expect("one word over both seats");
    assert!(same_bits(&rows[0], &solo[1][0]), "seat 2's prompt");
    assert!(same_bits(&rows[1], &solo[0][1]), "seat 0's token");
    assert_eq!(seat_blocks(model, 0), (19, 2));
    assert_eq!(seat_blocks(model, 1), (12, 0));
    host::reset();
}

/// **A growth past what the tier can make room for is the shortage it was** (the growth's own sentence, `BUSY`,
/// retryable): `P` two own parts and one extent. Seat 0 writes 300 positions (19 blocks, two below its keep tail); seat
/// 1 writes 5 (one block), and its 300 more positions need 19 blocks where 12 are free: the two blocks the road can
/// move are moved, seven are still missing, the step is `BUSY`, seat 1 as it was and the budget's figures as they were,
/// and seat 0 decodes on with the engine's bits.
///
/// **Mutation caught:** a growth kept partway after a road that was short (seat 1 maps more than its first block); a
/// refusal that is not the retryable shortage.
#[test]
fn a_growth_past_what_the_tier_can_make_room_for_is_a_shortage() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts[..1], &continuations[..1]);
    let (mut served, model) = served_over_a_store(2);
    let words = SeatWords::of(&served);
    for expected in 0..2 {
        assert_eq!(words.acquire(served.seat(0)), expected);
    }
    let row = served.execute(0, 0, &prompts[0]).expect("seat 0's prompt");
    assert!(same_bits(&row, &solo[0][0]));
    served
        .execute(1, 0, &prompts[2])
        .expect("seat 1's first block");
    assert_eq!(seat_blocks(model, 0), (19, 0));
    let figures = mapped_and_held(model);
    assert_eq!(
        served.execute(1, prompts[2].len(), &prompts[0]),
        Err(Status::BUSY),
        "the growth is the shortage"
    );
    assert_eq!(seat_blocks(model, 0), (19, 2), "what the road could move");
    assert_eq!(seat_blocks(model, 1), (1, 0), "seat 1 as it was");
    assert_eq!(mapped_and_held(model), figures, "the budget as it was");
    let row = served
        .execute(0, prompts[0].len(), &continuations[0][..1])
        .expect("seat 0 decodes on");
    assert!(same_bits(&row, &solo[0][1]));
    host::reset();
}

/// **A seat whose own prompt outgrows the card moves its own oldest blocks to the disk tier and goes on** (the road's
/// second class: the asker's own blocks below the block its step writes): `P` two own parts and one extent. Seat 0
/// writes 220 positions (14 blocks, none below its keep tail); seat 1 writes the first 256 positions of its prompt (16
/// blocks; two are free) and then the last 44, which need three: its own sixteen blocks below the one its step writes
/// move to the store (the asker moves at least a spill's quantum, the shared road's rule, so a long prompt does not
/// spill at every chunk), the chunk is written over the stream window, and the prompt's last row and the token after
/// it are the engine's bits.
///
/// **Mutation caught:** a road that names the step's member as an idle seat (a block it is about to write moves); a
/// pass that reads a streamed seat's tier blocks in place.
#[test]
fn a_seat_whose_own_prompt_outgrows_the_card_moves_its_own_oldest_blocks() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts[..1], &continuations[..1]);
    let (mut served, model) = served_over_a_store(2);
    let words = SeatWords::of(&served);
    for expected in 0..2 {
        assert_eq!(words.acquire(served.seat(0)), expected);
    }
    served
        .execute(0, 0, &prompts[0][..220])
        .expect("seat 0's fourteen blocks");
    served
        .execute(1, 0, &prompts[0][..256])
        .expect("seat 1's first chunk");
    assert_eq!(
        (seat_blocks(model, 0), seat_blocks(model, 1)),
        ((14, 0), (16, 0))
    );
    let row = served
        .execute(1, 256, &prompts[0][256..])
        .expect("seat 1's last chunk over its own spill");
    assert!(same_bits(&row, &solo[0][0]), "the prompt's last row");
    let (mapped, on_tier) = seat_blocks(model, 1);
    assert_eq!(mapped, 19);
    assert_eq!(
        on_tier, 16,
        "every block below the one its step writes (the asker moves at least a spill's quantum)"
    );
    assert_eq!(seat_blocks(model, 0), (14, 0), "seat 0 gives nothing");
    let row = served
        .execute(1, prompts[0].len(), &continuations[0][..1])
        .expect("seat 1 decodes on");
    assert!(same_bits(&row, &solo[0][1]));
    host::reset();
}

/// Tests: spills `count` of seat `slot`'s blocks below its block `before` to `model`'s tier, as another seat's room
/// would (the tier lent out of the load's row for the word), answering the blocks committed.
fn spill_to_the_store(model: u64, slot: usize, before: usize, count: usize) -> usize {
    let mut held = executor::backend();
    let load = held.residents().models[&model];
    let row = held.residents_mut().loads.get_mut(&load).expect("the load");
    let region = row.hybrid_seats[slot]
        .as_ref()
        .expect("a made seat")
        .kv
        .region();
    let mut tier = row.kv_tier.take().expect("a tier");
    let spilled = tier.spill(&held, region, before, count);
    held.residents_mut()
        .loads
        .get_mut(&load)
        .expect("the load")
        .kv_tier = Some(tier);
    spilled.expect("spilled")
}

/// Tests: the store's `(slots, free slots)` of `model`'s tier.
fn store_slots(model: u64) -> (u64, u64) {
    let held = executor::backend();
    let load = held.residents().models[&model];
    let (slots, free, _) = held.residents().loads[&load]
        .kv_tier
        .as_ref()
        .expect("a tier")
        .figures();
    (slots, free)
}

/// **A seat cut to nothing keeps no block on the disk tier, and its next prompt answers the engine's bits** (ADR-0069
/// B3): extents of 32 blocks under one budget, a store of 16 slots. Seat 0 writes 300 positions (19 blocks) and four of
/// its oldest blocks are spilled; it decodes one token through the stream window with the engine's bits. Cut to zero
/// with its seat kept, it maps nothing and the store is whole again; its prompt from position zero is written on card
/// blocks and answers the engine's bits. The same after a second spill and a release that follows it with no step
/// between (the record has not read its moved row).
///
/// **Mutation caught:** a cut that leaves the record as it was (the next prompt writes a block on the tier and is
/// refused for good); a cut that keeps the record's first block, which is the first one spilled; a cut that reads the
/// record's own flag, stale since another word's spill.
#[test]
fn a_seat_cut_to_nothing_keeps_no_block_on_the_disk_tier() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, continuations) = prompts();
    let solo = solo(&prompts[..1], &continuations[..1]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    drop(plane);
    let model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    as_one_budget_written(model, |reserve, pool| {
        let pool = pool.expect("a pool");
        2 * (reserve - pool.record_charge(page)) + pool.partial_extent_charge(page)
    });
    attach_a_store(model, 16);
    let words = SeatWords::of(&served);
    assert_eq!(words.acquire(served.seat(0)), 0);
    for cut in [false, true] {
        let row = served.execute(0, 0, &prompts[0]).expect("seat 0's prompt");
        assert!(
            same_bits(&row, &solo[0][0]),
            "the prompt's bits (release: {cut})"
        );
        assert_eq!(seat_blocks(model, 0), (19, 0));
        assert_eq!(spill_to_the_store(model, 0, 4, 4), 4);
        assert_eq!(seat_blocks(model, 0), (19, 4));
        assert_eq!(store_slots(model), (16, 12));
        // (the release follows the spill at once: the record has not read its moved row since)
        if !cut {
            let row = served
                .execute(0, prompts[0].len(), &continuations[0][..1])
                .expect("a token over the stream window");
            assert!(same_bits(&row, &solo[0][1]), "the streamed token's bits");
        }
        if cut {
            served.release(0).expect("released");
        } else {
            assert_eq!(served.truncate(0, 0), Ok(19));
        }
        assert_eq!(
            seat_blocks(model, 0),
            (0, 0),
            "nothing mapped, nothing on the tier"
        );
        assert_eq!(store_slots(model), (16, 16), "the store is whole again");
    }
    let row = served.execute(0, 0, &prompts[0]).expect("the prompt again");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(seat_blocks(model, 0), (19, 0));
    host::reset();
}

/// **An idle seat kept at its id maps no block it has not written** (the review of 74e53aeef, High): the load alone on
/// extents of 32 blocks under one budget. Seat 0 writes 300 positions (19 blocks) and is released: kept at its id (it does not map its
/// window), its record maps only its first block.
///
/// **Mutation caught:** a release that keeps the seat's unwritten blocks (it maps 19).
#[test]
fn a_release_unmaps_what_the_seat_did_not_write() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    drop(plane);
    let model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    as_one_budget_written(model, |reserve, pool| {
        let pool = pool.expect("a pool");
        2 * (reserve - pool.record_charge(page)) + pool.partial_extent_charge(page)
    });
    let words = SeatWords::of(&served);
    assert_eq!(words.acquire(served.seat(0)), 0);
    served.execute(0, 0, &prompts[0]).expect("seat 0's prompt");
    assert_eq!(seat_blocks(model, 0), (19, 0));
    served.release(0).expect("released");
    assert_eq!(
        seat_blocks(model, 0),
        (1, 0),
        "a released seat maps its first block alone"
    );
    host::reset();
}

/// **A load's own spare that serves no promise goes back for its own seat's growth** (the review of 74e53aeef, Medium
/// 1): extents of 32 blocks, `P` two own parts and one extent, the load alone. Seat 1, promised nothing, writes 5
/// positions (its first block); seat 0 is promised its window (20 blocks), writes its prompt and is released into a
/// whole spare. Seat 1's 300 more positions need 19 blocks where 11 are free and `P` backs no second extent: the spare
/// goes back and seat 1 grows, with the engine's bits.
///
/// **Mutation caught:** a growth that never frees its own load's spares (the prompt is refused `BUSY`, the spare kept).
#[test]
fn a_loads_own_spare_goes_back_for_its_own_seats_growth() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let joined: Vec<u32> = prompts[2].iter().chain(&prompts[0]).copied().collect();
    let solo = solo(&[joined], &[vec![]]);
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    drop(plane);
    let model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    as_one_budget_written(model, |reserve, pool| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 32, "an extent of one grain");
        2 * (reserve - pool.record_charge(page)) + pool.partial_extent_charge(page)
    });
    let words = SeatWords::of(&served);
    for expected in 0..2 {
        assert_eq!(words.acquire(served.seat(0)), expected);
    }
    served
        .execute(1, 0, &prompts[2])
        .expect("seat 1's first block");
    assert_eq!(words.promise(served.seat(0), WINDOW as u64).granted, 1);
    served.execute(0, 0, &prompts[1]).expect("seat 0's prompt");
    served.release(0).expect("released");
    assert_eq!(made_seats(model), 2, "seat 1 and the whole spare");
    let row = served
        .execute(1, prompts[2].len(), &prompts[0])
        .expect("seat 1 grows once its load's spare went back");
    assert!(same_bits(&row, &solo[0][0]));
    assert_eq!(made_seats(model), 1, "the spare given back");
    host::reset();
}

/// Tests: the address of seat `slot`'s recurrent state of `model` at its id (a spare moves the seat, never its buffers).
fn seat_buffers(model: u64, slot: usize) -> Option<usize> {
    let held = executor::backend();
    let load = held.residents().models[&model];
    held.residents().loads[&load].hybrid_seats[slot]
        .as_ref()
        .map(|seat| seat.states.as_ptr() as usize)
}

/// **A released partial seat is grown into a spare only for a promised seat that waits for one** (the coordinator's
/// ruling of 2026-11-23 on 74e53aeef's Medium 3): two models share the device. The first model's seat 2 writes 16
/// positions (its first block) and is released with no promise waiting: it goes back. Seat 0 does the same while seat 1
/// is promised its window and not made: seat 0 is grown whole into the spare seat 1 waits for, and seat 1's request takes
/// it, with seat 0's buffers and nothing made.
///
/// **Mutation caught:** a trim that never grows the spare (seat 0 goes back and seat 1 is made anew); one that grows it
/// for nobody (seat 2 stays as a spare).
#[test]
fn a_released_partial_seat_becomes_the_whole_spare_a_waiting_promise_takes() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let mut served = Served::open();
    let (b_model, _) = second_hybrid(&served);
    let a_model = served.model.0.raw;
    as_one_budget_of(a_model, 2, |reserve| 10 * reserve);
    as_one_budget_of(b_model.0.raw, 2, |reserve| 10 * reserve);
    assert!(budget_figures(a_model).0.2, "one budget shared");
    let words = SeatWords::of(&served);
    for expected in 0..3 {
        assert_eq!(words.acquire(served.seat(0)), expected);
    }
    served
        .execute(2, 0, &prompts[0][..16])
        .expect("seat 2's block");
    served.release(2).expect("released");
    assert_eq!(made_seats(a_model), 0, "no promise waits: seat 2 went back");
    served
        .execute(0, 0, &prompts[0][..16])
        .expect("seat 0's block");
    let buffers = seat_buffers(a_model, 0).expect("seat 0 made");
    assert_eq!(words.promise(served.seat(1), WINDOW as u64).granted, 1);
    served.release(0).expect("released");
    assert_eq!(made_seats(a_model), 1, "the spare seat 1 waits for");
    served
        .execute(1, 0, &prompts[0][..16])
        .expect("seat 1 takes the spare");
    assert_eq!(made_seats(a_model), 1, "nothing made anew");
    assert_eq!(seat_buffers(a_model, 1), Some(buffers), "seat 0's buffers");
    host::reset();
}

/// **A word that answered a growth shortage leaves `P` as it was, its trim growing no spare** (the coordinator's ruling
/// of 2026-11-23 on 74e53aeef's Medium 3): two models share the device on extents of 32 blocks, the first model's `P`
/// four own parts and two extents. Seat 0 writes 176 positions (11 blocks), seat 1 is promised its window and not made
/// (its own part and the second extent held ahead), 21 blocks free. One prefill taking seat 0 to 300 positions and
/// making seats 2 and 3 for 300 each needs 46 blocks: the word is `BUSY`, and its trim, though a promised seat waits and
/// seat 2's window would fit the free blocks, grows no spare: the seats it made go back and the budget's figures are as
/// they were.
///
/// **Mutation caught:** a claim's restore that lets its trim grow a spare after the shortage (seat 2 grown whole into
/// the spare).
#[test]
fn a_word_short_of_its_growth_grows_no_spare_in_its_trim() {
    let _lock = host::plugin_lock();
    host::reset();
    let (prompts, _) = prompts();
    let plane = crate::kv_arena::ExtentPlaneForTest::of(64 << 10);
    let mut served = Served::open();
    let (b_model, b_workspace) = second_hybrid(&served);
    drop(plane);
    let a_model = served.model.0.raw;
    let page = crate::placement::page_bytes();
    let p = |reserve: u64, pool: Option<&crate::kv_arena::CpuKvArenas>| {
        let pool = pool.expect("a pool");
        assert_eq!(pool.extent_blocks(), 32, "an extent of one grain");
        4 * (reserve - pool.record_charge(page)) + 2 * pool.partial_extent_charge(page)
    };
    as_one_budget_written(a_model, p);
    as_one_budget_written(b_model.0.raw, p);
    assert!(
        ensure_seat(&served, b_model, b_workspace),
        "the device shared"
    );
    let words = SeatWords::of(&served);
    for expected in 0..4 {
        assert_eq!(words.acquire(served.seat(0)), expected);
    }
    served
        .execute(0, 0, &prompts[0][..176])
        .expect("seat 0's 11 blocks");
    assert_eq!(words.promise(served.seat(1), WINDOW as u64).granted, 1);
    let before = (made_seats(a_model), mapped_and_held(a_model));
    assert_eq!(
        served.prefill(&[
            (0, false, 176, &prompts[0][176..]),
            (2, false, 0, &prompts[0][..]),
            (3, false, 0, &prompts[0][..]),
        ]),
        Err(Status::BUSY),
        "the growth is short"
    );
    assert_eq!(
        (made_seats(a_model), mapped_and_held(a_model)),
        before,
        "P as it was"
    );
    host::reset();
}
