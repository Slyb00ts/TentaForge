// =============================================================================
// File: stream_chunk_run_card_tests.rs
// Description: The permanent card tests of the Stream engine's prompt chunk run (ABI 72 group 48, part C of the Stream
//              series) and of its decode graph: Qwen4-35B-A3B admitted, produced, uploaded and sealed through the
//              in-process adapter as the host loads it; one prompt run on one seat as joined wide passes of up to 2,048
//              rows and on another as one `prefill_rows` word a chunk, every state the prompt leaves and every row it
//              answers compared bit for bit; one seat decoding through its replayed graph and another through plain
//              launches, every logits row compared bit for bit; verify passes (group 22) against plain decode steps,
//              alone and batched, their commits' pages against the plain steps' and the next step after each commit.
//              Hardware, run by hand.
// Example: cargo test -p tenta-backend-nvidia --lib --features nvidia stream_chunk_run_card_tests -- --ignored --nocapture
// =============================================================================

use crate::plugin::serving::PrefillChunkIn;
use crate::plugin::serving::chunk_run::JOINED_PASSES;
use crate::plugin::{executor, hosting};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::hosting::{
    BackendAdapter, SourceModelBeginReply, SourceParentInstallReply, TrustedModelTransport,
};
use tenta_device::plugin::repr::{
    BatchedStepRepr, ContentHashRepr, ModelLoadContextRepr, PrecisionRoleRepr as Role,
    SeatContextRepr, SecurityEnvelope, SideRowKey, SourceOperationContext, SourceParentEndpoint,
    SourceParentReply, SourceParentRequest, WorkspacePolicyRepr, precision_role as role,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
use tenta_serving::producer::ManifestProducer;

const SECURITY: SecurityEnvelope = SecurityEnvelope {
    security_context: 1,
    tenant: 1,
};
/// The served window, the id bound and the prompt pass of the workspace.
const POSITIONS: u64 = 4_096;
const SEATS: u64 = 4;
const CHUNK: u64 = 128;
/// The one byte budget: the two seats' blocks and pages and the pass scratch's 2,048 rows.
const P: u64 = 8 << 30;
/// The decode steps after the prompt.
const STEPS: usize = 2;

/// The source parent's endpoint: this backend never calls it; the ABI requires a callable one.
extern "C" fn source_parent(
    _context: *mut core::ffi::c_void,
    _request: *const SourceParentRequest,
    _reply: *mut SourceParentReply,
) -> Status {
    Status::INVALID
}

fn source_context(row: u64) -> SourceOperationContext {
    SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 1,
        parent_incarnation: 1,
        row_id: row,
        row_incarnation: row,
        transport_incarnation: 1,
        operation_nonce: row,
    }
}

/// `count` token ids of the fixed request, a function of `seed` alone.
pub(super) fn tokens(seed: u64, count: usize, vocabulary: u64) -> Vec<u32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (1_000 + (state >> 33) % (vocabulary - 2_000)) as u32
        })
        .collect()
}

/// The chunks of the prompt: run A, eight chunks of the host's 128 rows ending at position 1,024, a snapshot point; run
/// B, fourteen more, one of 256 (two passes of its own), one of 128 and a deciding tail of 200 (a pass of 128 and one of
/// 72), so the run's first wide pass is 2,048 rows and its second 328.
pub(super) fn chunk_lengths() -> (Vec<usize>, Vec<usize>) {
    let a = vec![128; 8];
    let mut b = vec![128; 14];
    b.extend([256, 128, 200]);
    (a, b)
}

/// `lengths` cut into words of the floor's rows ([`CHUNK`]): each its own pass, the reference of every wide one.
pub(super) fn floor_words(lengths: &[usize]) -> Vec<usize> {
    let floor = CHUNK as usize;
    lengths
        .iter()
        .flat_map(|&len| (0..len).step_by(floor).map(move |at| floor.min(len - at)))
        .collect()
}

/// `chunks` of `lengths` from position `first` over `text`, the last deciding where `decides`.
pub(super) fn chunks_of(
    slot: u32,
    text: &[u32],
    first: usize,
    lengths: &[usize],
    decides: bool,
    end: usize,
) -> Vec<PrefillChunkIn> {
    let mut at = first;
    lengths
        .iter()
        .enumerate()
        .map(|(index, &len)| {
            let chunk = PrefillChunkIn {
                slot,
                decides: decides && index + 1 == lengths.len(),
                decode_row: false,
                first: at as u64,
                tokens: text[at..at + len].to_vec(),
                prompt_end: end as u64,
            };
            at += len;
            chunk
        })
        .collect()
}

/// The side-row keys of a chunk.
pub(super) fn keys_of(chunk: &PrefillChunkIn) -> Vec<SideRowKey> {
    chunk
        .tokens
        .iter()
        .zip(chunk.first..)
        .map(|(&token, position)| SideRowKey {
            slot: chunk.slot,
            token,
            position,
        })
        .collect()
}

/// The count of values two rows differ in.
pub(super) fn differing(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
}

/// **Card 0 with Qwen4-35B-A3B (`qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf` under the test-models directory) admitted,
/// produced, uploaded and sealed as the host loads it** under one byte budget of [`P`], `seats` seats and a window of
/// `positions`, with a host key/value store of `host_store` bytes (plan role 19; zero: none); `body` on the served
/// model, the admitted model and the vocabulary, then everything released. `None` (said) where the file is not here.
pub(super) fn with_sealed_qwen4<T>(
    (positions, seats, host_store): (u64, u64, u64),
    body: impl FnOnce(&crate::plugin::models::SharedServed, &AdmittedModel, usize) -> T,
) -> Option<T> {
    with_sealed_qwen4_on((positions, seats, host_store), Spread::One, body)
}

/// **How a test's model is laid over the process's cards**: on card 0, spanned by layers (each stage's layer end), or as
/// a tensor group of so many ranks.
#[derive(Clone, Copy, Debug)]
pub(super) enum Spread<'a> {
    One,
    Layers(&'a [u32]),
    Tensor(usize),
}

/// [`with_sealed_qwen4`], or, where `spread` names layer ends, **the model spanned by layers** (group 23) over cards 0, 1, ...
/// of the process (one a stage, the last end the model's layer count), or, where it names ranks, **the model as a tensor
/// group** (group 25) over cards 0, 1, ... (one a rank); either outside the one budget: a pool of every seat's whole
/// window (`POOL_POSITIONS`), as a span start's.
pub(super) fn with_sealed_qwen4_on<T>(
    (positions, seats, host_store): (u64, u64, u64),
    spread: Spread<'_>,
    body: impl FnOnce(&crate::plugin::models::SharedServed, &AdmittedModel, usize) -> T,
) -> Option<T> {
    let path = PathBuf::from(tenta_test_models::path(
        "qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf",
    ));
    if !path.exists() {
        skipped!("{} is not here", path.display());
        return None;
    }
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut admission = ModelAdmissionBody::prepare();
    assert!(AdmittedModel::admit(&mut admission, &path), "admitted");
    let model = admission.model().expect("the admitted model");
    let schema = ManifestProducer::decoder_binding_schema().expect("the binding schema");
    let produced = ManifestProducer::produce(model, &schema).expect("the manifest");
    // a qwen4exp file's load snapshot is its resident metadata's, as the host's session takes it
    let snapshot =
        tenta_serving::qwen4exp_artifact::qwen4exp_load_snapshot(model).expect("the snapshot");
    let vocabulary = snapshot.shape.vocabulary as usize;

    let mut adapter = hosting::in_process_adapter(1).expect("the adapter builds");
    let backend = adapter
        .create(BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: u32::try_from(adapter.generation()).expect("small"),
            security: SECURITY,
        })
        .expect("created");
    let device = adapter
        .open_device(backend, 1, SECURITY)
        .expect("card 0 opens");
    let one = matches!(spread, Spread::One);
    let cards = match spread {
        Spread::One => 1,
        Spread::Layers(ends) => ends.len(),
        Spread::Tensor(ranks) => ranks,
    };
    let others: Vec<_> = (1..cards as u64)
        .map(|card| {
            adapter
                .open_device(backend, card + 1, SECURITY)
                .expect("a stage's card opens")
        })
        .collect();
    let mut plan = if one {
        vec![Role::request(
            role::POOL_ACCOUNTING,
            Role::REQUIRED,
            Role::NATIVE,
            [1, 0, 0, 0],
        )]
    } else if let Spread::Layers(_) = spread {
        // a span verifies nothing: no lanes
        vec![Role::request(
            role::VERIFY_LANES,
            Role::REQUIRED,
            Role::NATIVE,
            [0, 0, 0, 0],
        )]
    } else {
        // a group's load names no lanes: the seal holds none all the same (checked below)
        Vec::new()
    };
    if host_store > 0 {
        plan.push(Role::request(
            role::KV_HOST_STORE,
            Role::REQUIRED,
            Role::NATIVE,
            [host_store, 0, 0, 0],
        ));
    }
    let manifest_bytes = produced.manifest().encode().expect("encoded");
    let artifact_hash = ContentHashRepr::of(produced.content_address()).expect("a hash");

    static PARENT: u8 = 1;
    let endpoint = SourceParentEndpoint {
        struct_size: std::mem::size_of::<SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
        callback: Some(source_parent),
    };
    let installation = SourceOperationContext {
        row_id: 0,
        row_incarnation: 0,
        operation_nonce: 0,
        ..source_context(1)
    };
    let mut install_reply: Option<SourceParentInstallReply> = None;
    adapter
        .install_source_parent(device, &endpoint, &installation, &mut install_reply)
        .expect("installed");
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: SECURITY,
        device_incarnation: device.generation(),
        source_operation: source_context(4),
    };
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: if one {
            WorkspacePolicyRepr::POOL_ONE_BUDGET
        } else {
            WorkspacePolicyRepr::POOL_POSITIONS
        },
        pool_reserved: 0,
        pool_value: if one { P } else { positions * seats },
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: seats as u32,
        seats_reserved: 0,
        selected_context: positions,
        prefill_chunk_tokens: CHUNK,
    };
    let mut reply: Option<SourceModelBeginReply> = None;
    let pair = adapter
        .begin_model_load(
            device,
            &context,
            &manifest_bytes,
            artifact_hash,
            &snapshot,
            &policy,
            &mut reply,
        )
        .expect("begun");
    if let Spread::Layers(span) = spread {
        let stages: Vec<_> = std::iter::once(device)
            .chain(others.iter().copied())
            .zip(span)
            .map(|(card, end)| tenta_device::plugin::repr::DeviceStageRepr::new(card, *end))
            .collect();
        adapter
            .span_model(pair.load, &context, &stages)
            .expect("the span");
    }
    if let Spread::Tensor(_) = spread {
        let ranks: Vec<_> = std::iter::once(device)
            .chain(others.iter().copied())
            .map(tenta_device::plugin::repr::TensorRankRepr::new)
            .collect();
        adapter
            .span_tensor(pair.load, &context, &ranks)
            .expect("the group");
    }
    // a group's load is told no plan (a plan of no entry is no word)
    if !plan.is_empty() {
        let mut answer = vec![Role::UNWRITTEN; plan.len()];
        adapter
            .set_precision_plan(pair.load, &context, &plan, &mut answer)
            .expect("the plan");
    }
    produced
        .upload::<tenta_serving::ServingRefusal>(model, |chunk| {
            adapter
                .write_model_chunk(
                    pair.load,
                    &context,
                    chunk.component,
                    chunk.offset,
                    chunk.bytes,
                    ContentHashRepr::of(&chunk.hash).expect("a hash"),
                )
                .expect("a chunk written");
            Ok(())
        })
        .expect("the upload");
    let sealed = adapter
        .seal_model(pair.load, pair.workspace, &context)
        .expect("sealed");
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: SECURITY,
        device_incarnation: device.generation(),
        model: sealed,
        workspace: pair.workspace,
        slot: 0,
        reserved: 0,
    };
    if let Spread::Tensor(_) = spread {
        // the group holds no verify lanes though its plan named none, and its effective plan answers `verify-lanes 0`
        let mut effective =
            vec![Role::UNWRITTEN; tenta_device::plugin::repr::PRECISION_PLAN_MAX_ROLES];
        let count = adapter
            .get_precision_plan(&seat, &mut effective)
            .expect("the effective plan");
        let lanes = effective[..usize::try_from(count).expect("a count")]
            .iter()
            .find(|entry| entry.role == role::VERIFY_LANES)
            .expect("the verify-lanes entry");
        assert_eq!(lanes.parameters[0], 0, "a group holds no verify lanes");
    }

    // the bodies of the words, on the sealed model
    let served = {
        let mut state = crate::plugin::models::models();
        let dev = state.device_of_model(seat.model).expect("the device");
        state
            .served(&dev, &seat, GroupFunction::PrefillRows)
            .expect("the served model")
    };
    let answer = body(&served, model, vocabulary);
    drop(served);
    adapter
        .release_workspace(seat.workspace, &context)
        .expect("the workspace released");
    adapter
        .release_model(seat.model, &context)
        .expect("the model released");
    for other in others {
        adapter.close_device(other).expect("a stage's card closes");
    }
    adapter.close_device(device).expect("the device closes");
    adapter.destroy(backend).expect("the backend goes");
    Some(answer)
}

/// **A prompt run as joined wide passes leaves every state and answers every row bit for bit as its chunks' own words**
/// (ABI 72 group 48 on the Stream engine; part C of the Stream series).
///
/// Qwen4-35B-A3B (`qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf` under the test-models directory) is loaded as the host loads
/// it, under one byte budget with the pass scratch. One prompt of 3,400 tokens is written three times: seat 0 by two chunk
/// runs ([`ServedModel::prefill_chunk_run`]: run A of eight 128-row chunks, headless, joined into one pass of 1,024 rows;
/// run B of seventeen chunks, joined into passes of 2,048 and 328 rows), seat 1 by `prefill_rows` words of 128 rows
/// at most, each a pass of the floor (the reference), seat 2 by one such word a chunk, its chunks of 256 and 200 rows one wide
/// pass each. Each word's side rows are staged as the host stages them (one payload a run, one a word).
/// Then two decode steps on the three seats.
///
/// **Held bit for bit:** at position 1,024, the end of run A and a snapshot point the host's `publishes_at` names on
/// the chunk grid, the snapshot of the pages of seats 0 and 2 against seat 1's (every GDN state, convolution window, n-gram
/// history and the indexer's ring); at the prompt's end every block the prompt wrote in every arena (each QSA layer's
/// keys and values and its indexer lane) and the page again; the deciding row of the prompt's last chunk; each decode
/// step's row. The joined road is proven taken (three wide passes of the runs and two of seat 2's words counted).
///
/// **Mutations caught** (each run on the GB10, 2026-12-09): the GDN layers' pieces run in reverse order, so the state is
/// not carried piece after piece (the snapshot at 1,024 differs in 34,484,928 of 35,704,832 bytes); every piece's
/// attention handed the wide pass's first position instead of its own (`qsa_piece`'s `pass_firsts`; 29,184,368 bytes
/// differ). Both are in `stream::step`.
#[test]
#[ignore = "a GPU process: opens card 0 and loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB)"]
fn a_joined_chunk_run_answers_its_chunks_own_words_bit_for_bit() {
    let (a, b) = chunk_lengths();
    let prompt: usize = a.iter().sum::<usize>() + b.iter().sum::<usize>();
    let split: usize = a.iter().sum();
    let Some((snapshots, states, prompt_rows, decode_rows, vocabulary)) =
        with_sealed_qwen4((POSITIONS, SEATS, 0), |served, model, vocabulary| {
            let mut side = tenta_serving::side_rows::side_rows_of(model, None)
                .expect("the side rows")
                .expect("a qwen4exp model reads side rows");
            let text = tokens(90_210, prompt + STEPS, vocabulary as u64);
            let window = (prompt + STEPS) as u64;
            JOINED_PASSES.store(0, Ordering::Relaxed);
            let (snapshots, states, prompt_rows, decode_rows) = served
                .with(|model| {
                    for _ in 0..3 {
                        let acquired = model.acquire_seat()?;
                        assert_eq!(acquired.exhausted, 0, "a seat id is free");
                        model.reserve_seat(acquired.seat, window)?;
                    }
                    let mut prompt_rows = vec![vec![0.0_f32; vocabulary]; 3];
                    let mut snapshots = Vec::new();
                    // seat 0: two chunk runs, each staged as one payload
                    for (first, lengths, decides) in [(0, &a, false), (split, &b, true)] {
                        let chunks = chunks_of(0, &text, first, lengths, decides, prompt);
                        let keys: Vec<Vec<SideRowKey>> = chunks.iter().map(keys_of).collect();
                        let staged = side
                            .stage_run(&keys.iter().map(Vec::as_slice).collect::<Vec<_>>())
                            .expect("the run's side rows");
                        model.stage_side_rows(0, staged.rows.clone())?;
                        let (completed, stopped) = if decides {
                            model.prefill_chunk_run(&chunks, &mut [prompt_rows[0].as_mut_slice()])
                        } else {
                            model.prefill_chunk_run(&chunks, &mut [])
                        };
                        assert!(stopped.is_none(), "the run answers OK: {stopped:?}");
                        assert_eq!(completed as usize, chunks.len(), "every chunk written");
                        side.commit(staged.through(chunks.len()));
                        if !decides {
                            snapshots.push(
                                model
                                    .stream_seat_state(0, 0, split)
                                    .pop()
                                    .expect("the page"),
                            );
                        }
                    }
                    // seat 1: words of the floor's rows, the reference; seat 2: one word a chunk
                    for (slot, at) in [(1_u32, 1_usize), (2, 2)] {
                        for (first, lengths, decides) in [(0, &a, false), (split, &b, true)] {
                            let words = if at == 1 {
                                floor_words(lengths)
                            } else {
                                lengths.clone()
                            };
                            for chunk in &chunks_of(slot, &text, first, &words, decides, prompt) {
                                let staged =
                                    side.stage(&keys_of(chunk)).expect("the word's side rows");
                                model.stage_side_rows(0, staged.rows)?;
                                let one = std::slice::from_ref(chunk);
                                let mut into: Vec<&mut [f32]> = Vec::new();
                                if chunk.decides {
                                    into.push(prompt_rows[at].as_mut_slice());
                                }
                                model.prefill_rows(one, &mut into)?;
                                side.commit(staged.histories);
                            }
                            if !decides {
                                snapshots.push(
                                    model
                                        .stream_seat_state(at, 0, split)
                                        .pop()
                                        .expect("the page"),
                                );
                            }
                        }
                    }
                    let states = [0, 1, 2].map(|seat| model.stream_seat_state(seat, 0, prompt));
                    let mut decode_rows = vec![vec![vec![0.0_f32; vocabulary]; 3]; STEPS];
                    for (at, rows) in decode_rows.iter_mut().enumerate() {
                        let steps: Vec<BatchedStepRepr> = (0..3)
                            .map(|slot| BatchedStepRepr {
                                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                                slot,
                                token: text[prompt + at],
                                position: (prompt + at) as u64,
                            })
                            .collect();
                        let keys: Vec<SideRowKey> = steps
                            .iter()
                            .map(|step| SideRowKey {
                                slot: step.slot,
                                token: step.token,
                                position: step.position,
                            })
                            .collect();
                        let staged = side.stage(&keys).expect("the step's side rows");
                        model.stage_side_rows(0, staged.rows)?;
                        let mut presence = vec![0_u8; 3];
                        let mut into: Vec<&mut [f32]> =
                            rows.iter_mut().map(Vec::as_mut_slice).collect();
                        model.decode_rows(&steps, &mut presence, &mut into)?;
                        assert!(presence.iter().all(|mark| *mark == 1), "every row answered");
                        side.commit(staged.histories);
                    }
                    Ok((snapshots, states, prompt_rows, decode_rows))
                })
                .expect("the prompt runs");
            (snapshots, states, prompt_rows, decode_rows, vocabulary)
        })
    else {
        return;
    };

    let joined = JOINED_PASSES.load(Ordering::Relaxed);
    assert_eq!(
        joined, 5,
        "run A one wide pass of 1,024 rows, run B one of 2,048 and one of 328, seat 2's words of 256 and 200 rows one each"
    );
    let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
    assert!(
        prompt_rows[1].iter().all(|v| v.is_finite()),
        "a finite deciding row"
    );
    for (seat, road) in [(0, "the chunk runs"), (2, "a word a chunk")] {
        let snapshot = differing(&snapshots[seat], &snapshots[1]);
        eprintln!(
            "stream chunk run: {road}: snapshot at {split}: {} bytes, {snapshot} differ",
            snapshots[seat].len()
        );
        assert_eq!(snapshot, 0, "{road}: the snapshot at {split} differs");
        assert_eq!(states[seat].len(), states[1].len());
        let mut entries_differing = 0;
        for (index, (x, y)) in states[seat].iter().zip(&states[1]).enumerate() {
            let count = differing(x, y);
            if count > 0 {
                entries_differing += 1;
                eprintln!(
                    "{road}: state entry {index} of {} differs in {count} of {} bytes",
                    states[1].len(),
                    x.len()
                );
            }
        }
        eprintln!(
            "stream chunk run: {road}: {} state entries ({} bytes) compared at {prompt}",
            states[seat].len(),
            states[seat].iter().map(Vec::len).sum::<usize>()
        );
        assert_eq!(entries_differing, 0, "{road}: the seat states differ");
        let rows_differ = bits(&prompt_rows[seat])
            .iter()
            .zip(bits(&prompt_rows[1]))
            .filter(|(x, y)| **x != *y)
            .count();
        assert_eq!(
            rows_differ, 0,
            "{road}: the deciding row differs in {rows_differ} of {vocabulary}"
        );
        for (at, rows) in decode_rows.iter().enumerate() {
            assert_eq!(
                bits(&rows[seat]),
                bits(&rows[1]),
                "{road}: decode step {at} differs"
            );
        }
    }
}

/// The decode graph test's prompt: seven chunks of 128 and a deciding tail of 104, so its decode starts at position 1,000.
const GRAPH_PROMPT: [usize; 8] = [128, 128, 128, 128, 128, 128, 128, 104];
/// The decode graph test's steps: from position 1,000 past 1,024, where a row's reach doubles (64 to 128 pool blocks).
const GRAPH_STEPS: usize = 40;
/// The decode graph test's seats, a group a decode pass: one seat replayed and one plain, two seats replayed and two
/// plain.
const GRAPH_GROUPS: [(&[u32], bool); 4] = [
    (&[0], true),
    (&[1], false),
    (&[2, 3], true),
    (&[4, 5], false),
];

/// **A decode step replayed from its recorded graph answers the plain step's logits bit for bit** (TF-P02-140, the
/// Stream engine's decode graph, `stream::graph`).
///
/// Qwen4-35B-A3B is loaded as the host loads it (the seal records the decode graphs of 1 to 6 rows ahead, at the least
/// reach). One prompt of 1,000 tokens is written on six seats, one `prefill_rows` word a chunk. Then four groups decode the
/// same 40 tokens (fed, not picked), a decode pass of the group's seats a step: seat 0 alone through the replayed graph of
/// one row, seat 1 alone with the engine's graphs off (every step its kernels launched directly), seats 2 and 3 through
/// the graph of two rows, seats 4 and 5 with the graphs off. The steps cross position 1,024, where a row's reach (the seat
/// table's stride and the indexer's score chunks) doubles, so each graph is retargeted once in place.
///
/// **Held:** every logits row of a replayed group equals its plain group's bit for bit at every step; the replayed groups
/// launched no step directly and both graphs stand at the reach of 128 blocks; a captured graph has no more nodes than the
/// working set priced it at (`decode_graph_nodes`).
///
/// **The mutation it is written to catch** (reasoned, not run): the retarget dropped, so past position 1,024 the graph of
/// two rows replays the stride of 64 over a table uploaded at 128 and its second row reads the first row's table past
/// block 64. One row alone does not catch it (its table row is at offset zero at any stride, and below 2,051 positions
/// the selection reads no score), hence the pair.
#[test]
#[ignore = "a GPU process: opens card 0 and loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB)"]
fn a_replayed_stream_decode_step_answers_the_plain_steps_bits() {
    let prompt: usize = GRAPH_PROMPT.iter().sum();
    let seats = GRAPH_GROUPS
        .iter()
        .map(|(group, _)| group.len())
        .sum::<usize>();
    let Some((rows, figures, eager)) = with_sealed_qwen4(
        (4_096, seats as u64, 0),
        |served, model, vocabulary| {
            let mut side = tenta_serving::side_rows::side_rows_of(model, None)
                .expect("the side rows")
                .expect("a qwen4exp model reads side rows");
            let text = tokens(31_337, prompt + GRAPH_STEPS, vocabulary as u64);
            served
                .with(|model| {
                    let ahead = model.stream_engine().decode_graph_figures(2);
                    eprintln!(
                        "stream decode graphs after the seal: {ahead:?}, measured (nodes, card bytes) {:?}",
                        model.stream_engine().decode_graphs_measured()
                    );
                    assert!(
                        ahead.0 >= 2,
                        "the seal recorded the graphs of one and two rows"
                    );
                    for slot in 0..seats as u32 {
                        let acquired = model.acquire_seat()?;
                        assert_eq!(acquired.exhausted, 0, "a seat id is free");
                        model.reserve_seat(acquired.seat, (prompt + GRAPH_STEPS) as u64)?;
                        let mut deciding = vec![0.0_f32; vocabulary];
                        for chunk in &chunks_of(slot, &text, 0, &GRAPH_PROMPT, true, prompt) {
                            let staged = side.stage(&keys_of(chunk)).expect("the word's side rows");
                            model.stage_side_rows(0, staged.rows)?;
                            if chunk.decides {
                                model.prefill_rows(
                                    std::slice::from_ref(chunk),
                                    &mut [deciding.as_mut_slice()],
                                )?;
                            } else {
                                model.prefill_rows(std::slice::from_ref(chunk), &mut [])?;
                            }
                            side.commit(staged.histories);
                        }
                    }
                    // rows[group][step][row of the group]
                    let mut rows = Vec::new();
                    let (mut figures, mut eager) = (Vec::new(), Vec::new());
                    for (group, replayed) in GRAPH_GROUPS {
                        let m = group.len() as u32;
                        model.stream_engine().set_decode_graphs(replayed);
                        let before = model.stream_engine().decode_graph_figures(m).1;
                        let mut steps_rows =
                            vec![vec![vec![0.0_f32; vocabulary]; group.len()]; GRAPH_STEPS];
                        for (at, step_rows) in steps_rows.iter_mut().enumerate() {
                            let steps: Vec<BatchedStepRepr> = group
                                .iter()
                                .map(|&slot| BatchedStepRepr {
                                    struct_size: std::mem::size_of::<BatchedStepRepr>(),
                                    slot,
                                    token: text[prompt + at],
                                    position: (prompt + at) as u64,
                                })
                                .collect();
                            let keys: Vec<SideRowKey> = steps
                                .iter()
                                .map(|step| SideRowKey {
                                    slot: step.slot,
                                    token: step.token,
                                    position: step.position,
                                })
                                .collect();
                            let staged = side.stage(&keys).expect("the step's side rows");
                            model.stage_side_rows(0, staged.rows)?;
                            let mut presence = vec![0_u8; group.len()];
                            let mut into: Vec<&mut [f32]> =
                                step_rows.iter_mut().map(Vec::as_mut_slice).collect();
                            model.decode_rows(&steps, &mut presence, &mut into)?;
                            assert!(presence.iter().all(|mark| *mark == 1), "every row answered");
                            side.commit(staged.histories);
                        }
                        let after = model.stream_engine().decode_graph_figures(m);
                        eager.push(after.1 - before);
                        figures.push(after);
                        rows.push(steps_rows);
                    }
                    model.stream_engine().set_decode_graphs(true);
                    Ok((rows, figures, eager))
                })
                .expect("the decode runs")
        },
    ) else {
        return;
    };
    eprintln!("stream decode graph: steps launched directly by group {eager:?}");
    let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
    for (replayed, plain) in [(0, 1), (2, 3)] {
        let (recorded, _, reach, nodes, priced, card_bytes) = figures[replayed];
        eprintln!(
            "group {replayed}: {recorded} graphs recorded, its graph at reach {reach:?}, {nodes} nodes captured against \
             {priced} priced, the last graph instantiated took {card_bytes} card bytes"
        );
        assert_eq!(
            eager[replayed], 0,
            "every step of group {replayed} replayed its graph"
        );
        assert_eq!(
            reach,
            Some(128),
            "the graph was retargeted where the reach doubled"
        );
        assert!(
            nodes > 0 && nodes as u64 <= priced,
            "{nodes} nodes captured, {priced} priced"
        );
        for (at, (a, b)) in rows[replayed].iter().zip(&rows[plain]).enumerate() {
            for (row, (x, y)) in a.iter().zip(b).enumerate() {
                assert!(x.iter().all(|v| v.is_finite()), "a finite row at step {at}");
                let differ = bits(x)
                    .iter()
                    .zip(bits(y))
                    .filter(|(p, q)| **p != *q)
                    .count();
                assert_eq!(
                    differ,
                    0,
                    "group {replayed} step {at} (position {}) row {row} differs in {differ} values",
                    prompt + at
                );
            }
        }
    }
}

/// **A diagnostic, not a gate: the decode graph's launch timed** (TF-P02-140). Qwen4-35B-A3B sealed as the host loads it;
/// two seats written with a prompt of 1,000 tokens; then for one row and for two, four decode steps (the step buffers then
/// hold a decode pass of that many rows) and the pass's graph retargeted and replayed 40 times, with and without
/// `cuGraphUpload` after the update: the launch's host time, launch to the card's wait returned and the card's time of one
/// replay queued behind another (its kernels alone), each a median; the first launch after the update apart; the upload
/// call; the plain pass's launches. Printed, nothing held.
#[test]
#[ignore = "a GPU process, a diagnostic: opens card 0 and loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB)"]
fn stream_decode_graph_launch_timing() {
    const PROMPT: [usize; 8] = [128, 128, 128, 128, 128, 128, 128, 104];
    const SEATS: usize = 2;
    let prompt: usize = PROMPT.iter().sum();
    with_sealed_qwen4((4_096, SEATS as u64, 0), |served, model, vocabulary| {
        let mut side = tenta_serving::side_rows::side_rows_of(model, None)
            .expect("the side rows")
            .expect("a qwen4exp model reads side rows");
        let text = tokens(4_242, prompt + 16, vocabulary as u64);
        served
            .with(|model| {
                for slot in 0..SEATS as u32 {
                    let acquired = model.acquire_seat()?;
                    model.reserve_seat(acquired.seat, (prompt + 16) as u64)?;
                    let mut deciding = vec![0.0_f32; vocabulary];
                    for chunk in &chunks_of(slot, &text, 0, &PROMPT, true, prompt) {
                        let staged = side.stage(&keys_of(chunk)).expect("the word's side rows");
                        model.stage_side_rows(0, staged.rows)?;
                        if chunk.decides {
                            model.prefill_rows(
                                std::slice::from_ref(chunk),
                                &mut [deciding.as_mut_slice()],
                            )?;
                        } else {
                            model.prefill_rows(std::slice::from_ref(chunk), &mut [])?;
                        }
                        side.commit(staged.histories);
                    }
                }
                let mut next = [prompt; SEATS];
                for m in [1_usize, 2] {
                    for _ in 0..4 {
                        let steps: Vec<BatchedStepRepr> = (0..m as u32)
                            .map(|slot| {
                                let at = next[slot as usize];
                                next[slot as usize] += 1;
                                BatchedStepRepr {
                                    struct_size: std::mem::size_of::<BatchedStepRepr>(),
                                    slot,
                                    token: text[at],
                                    position: at as u64,
                                }
                            })
                            .collect();
                        let keys: Vec<SideRowKey> = steps
                            .iter()
                            .map(|step| SideRowKey {
                                slot: step.slot,
                                token: step.token,
                                position: step.position,
                            })
                            .collect();
                        let staged = side.stage(&keys).expect("the step's side rows");
                        model.stage_side_rows(0, staged.rows)?;
                        let mut presence = vec![0_u8; m];
                        let mut rows = vec![vec![0.0_f32; vocabulary]; m];
                        let mut into: Vec<&mut [f32]> =
                            rows.iter_mut().map(Vec::as_mut_slice).collect();
                        model.decode_rows(&steps, &mut presence, &mut into)?;
                        side.commit(staged.histories);
                    }
                    for upload in [false, true] {
                        let [first_host, first_wall, host, wall, card, upload_us, plain_host, plain_wall] = model
                            .stream_engine()
                            .time_decode_replays(m as u32, 40, upload)
                            .expect("the replays");
                        eprintln!(
                            "decode graph timing m={m} upload={upload}: launch host {host:.0} us, launch to waited \
                             {wall:.0} us, card {card:.0} us, waited less card {:.0} us; first after the update: host \
                             {first_host:.0} us, waited {first_wall:.0} us; the upload call {upload_us:.0} us; the plain \
                             launches host {plain_host:.0} us, waited {plain_wall:.0} us",
                            wall - card
                        );
                    }
                }
                Ok(())
            })
            .expect("the timing runs");
    });
}

/// The verify test's prompt: seven chunks of 128 and a deciding tail of 106, so its runs start at position 1,002 and a
/// run of eight crosses two indexer blocks (1,004 and 1,008) and a pool block (1,008).
const VERIFY_PROMPT: [usize; 8] = [128, 128, 128, 128, 128, 128, 128, 106];
/// The longest run the verify test proposes.
const VERIFY_RUN: usize = 8;
/// The verify test's batched pass: runs of three, one and five rows, each on a seat of its own.
const VERIFY_BATCH: [(usize, usize); 3] = [(3, 2), (1, 1), (5, 5)];

/// **A seat's page with the dead slots of its indexer rings cleared**: of each QSA layer's ring (the page's tail,
/// `rings` of `ring_bytes`, four slots of a position each) only the slots of the open block's positions before
/// `positions` are read again; a closed block's slots hold what the road that wrote them left.
fn live_page(mut page: Vec<u8>, positions: usize, (rings, ring_bytes): (usize, usize)) -> Vec<u8> {
    let slot = ring_bytes / 4;
    let open = positions / 4 * 4;
    let tail = page.len() - rings * ring_bytes;
    for ring in page[tail..].chunks_mut(ring_bytes) {
        for (at, bytes) in ring.chunks_mut(slot).enumerate() {
            if !(open..positions).any(|q| q % 4 == at) {
                bytes.fill(0);
            }
        }
    }
    page
}

/// **A verify pass answers the plain decode steps' rows bit for bit, and its commit leaves the plain steps' page**
/// (group 22 on the Stream engine, `stream::verify`).
///
/// Qwen4-35B-A3B is loaded as the host loads it. One prompt of 1,002 tokens is written on thirteen seats, one
/// `prefill_rows` word a chunk. Seat 0 decodes the next eight tokens one plain step at a time: its rows and its page after
/// each step are the reference. Seats 1 to 9 each verify those eight tokens in one pass alone (a pass of eight rows, the
/// sliced products) and commit `j = 0..=8` of them (zero keeps the page, eight adopts the shadow, the rest replay), then
/// step token `j` plainly. Seats 10 to 12 verify runs of three, one and five rows in one pass (nine rows, the tiled
/// products) and commit two, one and five. Every word's side rows are staged as the host stages them
/// (`NgramSideRows::stage_verify`, `commit_kept`).
///
/// **Held bit for bit:** every verify row against the plain step of its position, alone (each lone run after the first
/// replaying the verify graph the first recorded) and batched (runs of three lengths: launched directly); each committed page
/// against the plain page after as many steps (the rings' closed-block slots aside, `live_page`); the step after each
/// commit against the plain step of its position; each seat's host record where the plain steps leave it.
///
/// **Mutations it is written to catch** (reasoned, not run): the run's later rows reading the seat's page instead of what
/// the run wrote (`slots_in` for every row: the second row onward differs); the replay over the pass's step buffers
/// instead of the saved set (a second pass overwrote them: the batched seats' pages differ); the indexer's opening by the
/// whole pass instead of its run groups (the batch's rows past the first run differ); the ring adopted where the open
/// block began before the run (a later step pools a block from slots the shadow never held).
#[test]
#[ignore = "a GPU process: opens card 0 and loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB)"]
#[allow(clippy::too_many_lines)]
fn a_stream_verify_answers_the_plain_steps_and_commits_their_page() {
    let prompt: usize = VERIFY_PROMPT.iter().sum();
    let seats = 1 + (VERIFY_RUN + 1) + VERIFY_BATCH.len();
    let window = (prompt + VERIFY_RUN + 2) as u64;
    let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
    let Some(()) =
        with_sealed_qwen4((4_096, seats as u64, 0), |served, model, vocabulary| {
            let mut side = tenta_serving::side_rows::side_rows_of(model, None)
                .expect("the side rows")
                .expect("a qwen4exp model reads side rows");
            let text = tokens(77_001, prompt + VERIFY_RUN + 1, vocabulary as u64);
            served
            .with(|model| {
                let rings = {
                    let engine = model.stream_engine();
                    (
                        engine.shape.engine.attention_layers(),
                        engine.shape.index_ring_bytes() as usize,
                    )
                };
                for slot in 0..seats as u32 {
                    let acquired = model.acquire_seat()?;
                    assert_eq!(acquired.exhausted, 0, "a seat id is free");
                    model.reserve_seat(acquired.seat, window)?;
                    let mut deciding = vec![0.0_f32; vocabulary];
                    for chunk in &chunks_of(slot, &text, 0, &VERIFY_PROMPT, true, prompt) {
                        let staged = side.stage(&keys_of(chunk)).expect("the word's side rows");
                        model.stage_side_rows(0, staged.rows)?;
                        if chunk.decides {
                            model.prefill_rows(
                                std::slice::from_ref(chunk),
                                &mut [deciding.as_mut_slice()],
                            )?;
                        } else {
                            model.prefill_rows(std::slice::from_ref(chunk), &mut [])?;
                        }
                        side.commit(staged.histories);
                    }
                }
                // one plain decode step of `slot` at `at` (token `at` of the text), its row
                let plain = |model: &mut crate::plugin::serving::ServedModel<_>,
                             side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
                             slot: u32,
                             at: usize|
                 -> crate::plugin::error::NvidiaResult<Vec<f32>> {
                    let step = BatchedStepRepr {
                        struct_size: std::mem::size_of::<BatchedStepRepr>(),
                        slot,
                        token: text[at],
                        position: at as u64,
                    };
                    let staged = side
                        .stage(&[SideRowKey {
                            slot,
                            token: step.token,
                            position: step.position,
                        }])
                        .expect("the step's side rows");
                    model.stage_side_rows(0, staged.rows)?;
                    let mut row = vec![0.0_f32; vocabulary];
                    let mut presence = [0_u8];
                    model.decode_rows(&[step], &mut presence, &mut [row.as_mut_slice()])?;
                    assert_eq!(presence, [1], "the row answered");
                    side.commit(staged.histories);
                    Ok(row)
                };
                // the reference: seat 0's plain steps, their rows and the page before each and after the last
                let mut pages = vec![live_page(
                    model.stream_seat_state(0, 0, prompt).pop().expect("the page"),
                    prompt,
                    rings,
                )];
                let mut reference = Vec::with_capacity(VERIFY_RUN + 1);
                for at in prompt..=prompt + VERIFY_RUN {
                    reference.push(plain(model, &mut side, 0, at)?);
                    pages.push(live_page(
                        model.stream_seat_state(0, 0, at + 1).pop().expect("the page"),
                        at + 1,
                        rings,
                    ));
                }
                let history_at = |side: &tenta_pool_runtime::side_rows::NgramSideRows, slot| {
                    side.history(slot).map(|history| history.next)
                };
                // a verify of `runs` (`(slot, rows)`), its rows, the side rows staged as the host stages them
                let verify = |model: &mut crate::plugin::serving::ServedModel<_>,
                              side: &mut tenta_pool_runtime::side_rows::NgramSideRows,
                              runs: &[(u32, usize)]|
                 -> crate::plugin::error::NvidiaResult<Vec<f32>> {
                    let inputs: Vec<crate::plugin::serving::RunIn> = runs
                        .iter()
                        .map(|&(slot, len)| crate::plugin::serving::RunIn {
                            slot,
                            first: prompt as u64,
                            tokens: text[prompt..prompt + len].to_vec(),
                        })
                        .collect();
                    let keys: Vec<SideRowKey> = inputs
                        .iter()
                        .flat_map(|run| {
                            run.tokens
                                .iter()
                                .zip(run.first..)
                                .map(|(&token, position)| SideRowKey {
                                    slot: run.slot,
                                    token,
                                    position,
                                })
                        })
                        .collect();
                    let rows = side.stage_verify(&keys).expect("the verify's side rows");
                    model.stage_side_rows(0, rows)?;
                    let total: usize = runs.iter().map(|(_, len)| len).sum();
                    model.verify_rows(&inputs, total * vocabulary * 4)
                };
                // seats 1 to 9: a pass of eight rows alone, `j` kept, then the plain step of token `j`
                for kept in 0..=VERIFY_RUN {
                    let slot = 1 + kept as u32;
                    let rows = verify(model, &mut side, &[(slot, VERIFY_RUN)])?;
                    for (row, (got, want)) in rows.chunks(vocabulary).zip(&reference).enumerate() {
                        assert!(got.iter().all(|v| v.is_finite()), "a finite verify row");
                        assert_eq!(
                            bits(got),
                            bits(want),
                            "seat {slot}: verify row {row} (position {}) is not the plain step's",
                            prompt + row
                        );
                    }
                    model.commit_verified(&[(slot, kept as u64)])?;
                    side.commit_kept(slot, kept);
                    assert_eq!(history_at(&side, slot), Some((prompt + kept) as u64));
                    let page = live_page(
                        model
                            .stream_seat_state(slot as usize, 0, prompt + kept)
                            .pop()
                            .expect("the page"),
                        prompt + kept,
                        rings,
                    );
                    let differ = differing(&page, &pages[kept]);
                    eprintln!("stream verify: seat {slot} kept {kept}: page {differ} bytes differ");
                    assert_eq!(differ, 0, "seat {slot}: the page after {kept} kept rows");
                    let next = plain(model, &mut side, slot, prompt + kept)?;
                    assert_eq!(
                        bits(&next),
                        bits(&reference[kept]),
                        "seat {slot}: the step after {kept} kept rows"
                    );
                }
                // the lone runs replayed one recorded verify graph (the first recorded it), and launched nothing directly
                if crate::engine::graphs::graphs_enabled() {
                    assert_eq!(
                        model.stream_engine().verify_graph_figures(),
                        (1, 0),
                        "one verify graph, every lone run replayed it"
                    );
                    // the recorded graph within the nodes the working set priced it at
                    let (recorded, priced) = model.stream_engine().verify_graph_nodes_figures();
                    assert!(
                        recorded > 0 && recorded <= priced,
                        "a verify graph of {recorded} nodes, priced at {priced}"
                    );
                }
                // seats 10 to 12: one pass of runs of three, one and five rows
                let first_seat = 1 + VERIFY_RUN as u32 + 1;
                let runs: Vec<(u32, usize)> = VERIFY_BATCH
                    .iter()
                    .zip(first_seat..)
                    .map(|(&(len, _), slot)| (slot, len))
                    .collect();
                let rows = verify(model, &mut side, &runs)?;
                let mut at = 0;
                for &(slot, len) in &runs {
                    for (row, want) in reference.iter().take(len).enumerate() {
                        let got = &rows[at * vocabulary..(at + 1) * vocabulary];
                        assert_eq!(
                            bits(got),
                            bits(want),
                            "seat {slot}: batched verify row {row} is not the plain step's"
                        );
                        at += 1;
                    }
                }
                let commits: Vec<(u32, u64)> = VERIFY_BATCH
                    .iter()
                    .zip(first_seat..)
                    .map(|(&(_, kept), slot)| (slot, kept as u64))
                    .collect();
                model.commit_verified(&commits)?;
                for &(slot, kept) in &commits {
                    let kept = kept as usize;
                    side.commit_kept(slot, kept);
                    let page = live_page(
                        model
                            .stream_seat_state(slot as usize, 0, prompt + kept)
                            .pop()
                            .expect("the page"),
                        prompt + kept,
                        rings,
                    );
                    let differ = differing(&page, &pages[kept]);
                    eprintln!(
                        "stream verify: batched seat {slot} kept {kept}: page {differ} bytes differ"
                    );
                    assert_eq!(
                        differ, 0,
                        "batched seat {slot}: the page after {kept} kept rows"
                    );
                    let next = plain(model, &mut side, slot, prompt + kept)?;
                    assert_eq!(
                        bits(&next),
                        bits(&reference[kept]),
                        "batched seat {slot}: the step after {kept} kept rows"
                    );
                }
                Ok(())
            })
            .expect("the verify runs");
        })
    else {
        return;
    };
}
