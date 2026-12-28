// =============================================================================
// File: seat_images.rs
// Description: ABI 49 group 43 (seat images) through the adapter executor over the fixture plugin: a seat that
//              cannot rewind leaves whole in windows and comes back into another seat, which then steps the pick
//              of the seat that never left; a foreign image is a miss and a dry pool takes nothing. No card.
// =============================================================================

use super::*;
use crate::execute::{DecodedRow, PrefixImageSink, SeatImageImport};
use tenta_device::plugin::fixture::{FIXTURE_SEAT_IMAGE_HEADER_BYTES, fixture_seat_image_bytes};

const VOCAB: u32 = 8;

/// A sink that keeps every window in order, and how many windows it was handed.
#[derive(Default)]
struct Collecting {
    announced: u64,
    bytes: Vec<u8>,
    windows: usize,
}

impl PrefixImageSink for Collecting {
    fn begin(&mut self, image_bytes: u64) -> bool {
        self.announced = image_bytes;
        true
    }

    fn window(&mut self, bytes: &[u8]) -> bool {
        self.bytes.extend_from_slice(bytes);
        self.windows += 1;
        true
    }
}

/// A bound executor over a fixture whose seats cannot rewind, with two seats acquired.
fn imaging(
    behaviour: Behaviour,
) -> (
    ConformingFixture,
    AdapterModelStepExecutor,
    [RequestSlotId; 2],
) {
    let mut behaviour = behaviour;
    behaviour.seats_never_rewind = true;
    let (fixture, mut executor, _binding, port, workspace) =
        create_model_bound_parts_seated(VOCAB, behaviour, conforming_tables(), 2, &|_| {});
    std::mem::forget((port, workspace));
    executor.set_rewinds(false);
    // Unchained, so a seat stands exactly where its last step left it (a chained one stands a step ahead).
    executor.set_chained_greedy(false);
    let first = executor.acquire_seat().expect("a seat");
    let second = executor.acquire_seat().expect("another seat");
    (fixture, executor, [first, second])
}

/// Steps `slot` from position zero to `positions`, each step fed the token the one before picked, so the fixture's
/// seat stands there; answers the token its next step is fed.
fn stand_at(executor: &mut AdapterModelStepExecutor, slot: RequestSlotId, positions: u64) -> u32 {
    open_marked(executor, slot);
    let mut token = 1;
    for position in 0..positions {
        token = pick_bits(executor, slot, token, position).0;
    }
    token
}

/// Opens a request that does not draft on `slot`, marked for the argmax.
fn open_marked(executor: &mut AdapterModelStepExecutor, slot: RequestSlotId) {
    executor.open_request(slot, false);
    executor.select_row_argmax(slot, true);
}

/// One greedy step's pick as bits.
fn pick_bits(
    executor: &mut AdapterModelStepExecutor,
    slot: RequestSlotId,
    token: u32,
    position: u64,
) -> (u32, u32, u32) {
    match executor
        .decode_greedy(slot, token, position)
        .expect("a greedy step")
    {
        DecodedRow::Pick(pick) => (pick.token, pick.candidates, pick.value.to_bits()),
        DecodedRow::Sampled(_) | DecodedRow::Row(_) => panic!("a marked seat was answered no pick"),
    }
}

/// **A seat that cannot rewind leaves whole through `export_seat` and comes back through `import_seat` into the
/// emptied seat, which then steps the pick it would have stepped had it never left** (ABI 49 group 43). The image is
/// the fixture's for the seat's whole range, handed to the sink before any byte is read, and a range the seat does
/// not stand at is a miss with nothing read.
///
/// **Mutation caught.** Exporting from `start` past zero or a length other than where the seat stands (the fixture
/// answers the named range miss), importing into a seat that holds positions (refused), or reading an import's
/// answer of zero as landed.
#[test]
fn a_seat_image_leaves_and_comes_back_through_the_plugin_words() {
    let stands = 4_usize;
    let never_left = {
        let (mut fixture, mut executor, [first, _]) = imaging(Behaviour::conforming());
        let next = stand_at(&mut executor, first, stands as u64);
        let pick = pick_bits(&mut executor, first, next, stands as u64);
        executor.release_seat(first).expect("released");
        fixture.shutdown();
        pick
    };
    let (mut fixture, mut executor, [first, _]) = imaging(Behaviour::conforming());
    let limits = executor
        .seat_image_limits()
        .expect("the fixture declares group 43 for seats that cannot rewind");
    assert!(limits.host_tier_reachable && !limits.carries_drafter);
    let next = stand_at(&mut executor, first, stands as u64);
    let mut sink = Collecting::default();
    assert!(
        executor
            .export_seat_image(first, stands, false, &mut sink)
            .expect("exported")
    );
    let length = fixture_seat_image_bytes(stands as u64, true);
    assert_eq!((sink.announced, sink.bytes.len() as u64), (length, length));
    assert!(length > FIXTURE_SEAT_IMAGE_HEADER_BYTES);
    // A range the seat does not stand at is a miss, nothing read.
    let mut short = Collecting::default();
    assert!(
        !executor
            .export_seat_image(first, stands - 1, false, &mut short)
            .expect("a miss")
    );
    assert_eq!(short.windows, 0);
    executor.release_seat(first).expect("the seat is emptied");
    assert_eq!(
        executor
            .import_seat_image(
                first,
                stands,
                &crate::prefix_cache::TierBytes::heap(sink.bytes.clone()),
            )
            .expect("imported"),
        SeatImageImport::Landed
    );
    open_marked(&mut executor, first);
    let returned = pick_bits(&mut executor, first, next, stands as u64);
    assert_eq!(
        returned, never_left,
        "the imported seat steps the row of a seat that never left"
    );
    executor.release_seat(first).expect("released");
    fixture.shutdown();
}

/// **A foreign image is a miss, and a pool that cannot give takes nothing** (ABI 49 group 43): the seat stays
/// empty either way and a later import of the true image lands.
///
/// **Mutation caught.** Reading a dry pool's answer as a miss (or as landed), or leaving the seat holding
/// positions after either.
#[test]
fn a_foreign_seat_image_misses_and_a_dry_pool_takes_nothing() {
    let (mut fixture, mut executor, [first, second]) = imaging(Behaviour::conforming());
    let _next = stand_at(&mut executor, first, 3);
    let mut sink = Collecting::default();
    assert!(
        executor
            .export_seat_image(first, 3, false, &mut sink)
            .expect("exported")
    );
    let mut foreign = sink.bytes.clone();
    if let Some(byte) = foreign.last_mut() {
        *byte ^= 0x40;
    }
    assert_eq!(
        executor
            .import_seat_image(
                second,
                3,
                &crate::prefix_cache::TierBytes::heap(foreign.clone()),
            )
            .expect("answered"),
        SeatImageImport::Missed
    );
    tenta_device::plugin::fixture::force_seat_image_pool_dry(
        tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_STATE_PAGES,
    );
    assert_eq!(
        executor
            .import_seat_image(
                second,
                3,
                &crate::prefix_cache::TierBytes::heap(sink.bytes.clone()),
            )
            .expect("answered"),
        SeatImageImport::Exhausted(crate::ports::ExhaustedSeatPool::StatePages)
    );
    tenta_device::plugin::fixture::force_seat_image_pool_dry(
        tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_NONE,
    );
    assert_eq!(
        executor
            .import_seat_image(
                second,
                3,
                &crate::prefix_cache::TierBytes::heap(sink.bytes.clone()),
            )
            .expect("imported"),
        SeatImageImport::Landed,
        "nothing was taken by the miss or the dry pool: the seat still stood at zero"
    );
    executor.release_seat(first).expect("released");
    executor.release_seat(second).expect("released");
    fixture.shutdown();
}

/// A bound executor as [`imaging`] with a move pool of `chunks` chunks reserved, so its moves are asynchronous.
fn moving(
    chunks: u64,
) -> (
    ConformingFixture,
    AdapterModelStepExecutor,
    [RequestSlotId; 2],
) {
    let (fixture, executor, seats, _model) = moving_model(chunks);
    (fixture, executor, seats)
}

/// [`moving`], and the model's handle.
fn moving_model(
    chunks: u64,
) -> (
    ConformingFixture,
    AdapterModelStepExecutor,
    [RequestSlotId; 2],
    tenta_device::plugin::repr::ModelHandle,
) {
    let mut behaviour = Behaviour::conforming();
    behaviour.seats_never_rewind = true;
    let (fixture, mut executor, binding, port, workspace) =
        create_model_bound_parts_seated(VOCAB, behaviour, conforming_tables(), 2, &|_| {});
    std::mem::forget((port, workspace));
    executor.set_rewinds(false);
    executor.set_chained_greedy(false);
    let seats = [
        executor.acquire_seat().expect("a seat"),
        executor.acquire_seat().expect("another seat"),
    ];
    let pool = executor
        .reserve_move_pool(chunks * crate::tier_moves::MOVE_CHUNK_BYTES)
        .expect("the reservation")
        .expect("a backend that moves asynchronously");
    assert_eq!(pool.chunks as u64, chunks, "the pool: {pool:?}");
    assert!(executor.moves_asynchronously());
    (fixture, executor, seats, binding.model)
}

/// **A model without a host store spills no seat, whatever its backend declares** (ABI 56): the backend takes the word for every
/// model of its own, and the placement report says whether this one's pool holds a store. NemoChonk Nano on AMD holds none: a
/// request short of room waited for a spill that answered zero at every ask.
///
/// **Mutation (run).** Answer the backend's declaration alone: the model without a store says that it spills.
#[test]
fn a_model_without_a_store_spills_no_seat_beside_a_backend_that_declares_it() {
    for (store, spills) in [((0, 0), false), ((64, 0), true)] {
        let mut behaviour = Behaviour::conforming();
        behaviour.placement_store = store;
        let (mut fixture, mut executor, [first, second]) = imaging(behaviour);
        assert!(!executor.spills_seats(), "a backend without the word");
        executor.declare_seat_spill();
        assert_eq!(executor.spills_seats(), spills, "a store of {store:?}");
        assert_eq!(executor.spill_seat(first, 8).expect("an answer"), 0);
        for seat in [first, second] {
            executor.release_seat(seat).expect("released");
        }
        fixture.shutdown();
    }
}

/// Enqueues the export of `slot`'s whole context at `positions`.
fn enqueue_whole(executor: &mut AdapterModelStepExecutor, slot: RequestSlotId, positions: u64) {
    assert!(
        executor
            .enqueue_seat_export(
                slot,
                positions as usize,
                false,
                crate::tier_moves::MoveClass::Request,
                &mut |_| true,
            )
            .expect("the enqueue"),
        "the export is enqueued"
    );
}

/// **A seat export whose ticket the backend no longer knows ends, not landed** (the review of a87b09f15, through
/// the real adapter): the fixture forgets every ticket after the enqueue, so the poll answers `INVALID`; the collect
/// reports the export with no image, the move pool's chunk is free again, and neither the executor nor the adapter
/// holds the seat as moving: a step of it answers and the same export is taken again and lands. The `move_lost` line goes to stderr and is not read here.
///
/// **Mutation.** Leave an `INVALID` ticket in flight (`continue` where the collect pushes to `moves_lost`): the
/// collect answers nothing and the chunk stays taken.
#[test]
fn a_seat_export_whose_ticket_the_backend_forgot_ends_not_landed() {
    let (_fixture, mut executor, [seat, _]) = moving(1);
    stand_at(&mut executor, seat, 5);
    let free = executor.free_move_bytes();
    enqueue_whole(&mut executor, seat, 5);
    assert!(executor.free_move_bytes() < free, "the export took a chunk");
    fixture::force_transfer_ticket_forgotten(true);
    let finished = executor.collect_moves().expect("the collect");
    assert_eq!(finished.len(), 1, "{finished:?}");
    match &finished[0] {
        crate::tier_moves::FinishedMove::SeatExported {
            slot,
            positions,
            image,
            ..
        } => {
            assert_eq!(*slot, seat.get());
            assert_eq!(*positions, 5);
            assert!(image.is_none(), "a lost export carries no image");
        }
        other => panic!("not a seat export: {other:?}"),
    }
    assert_eq!(executor.free_move_bytes(), free, "its chunk is free again");
    assert!(
        executor
            .collect_moves()
            .expect("a second collect")
            .is_empty(),
        "nothing is in flight"
    );
    // the adapter forgot the ticket with the backend (e597c18e5): the seat is not held pending, a word naming it
    // answers, and the same export is taken again and lands
    fixture::force_transfer_ticket_forgotten(false);
    let next = pick_bits(&mut executor, seat, 1, 5);
    assert_ne!(next.0, u32::MAX, "a step of the seat answers");
    enqueue_whole(&mut executor, seat, 6);
    let finished = executor.collect_moves().expect("the collect");
    match &finished[..] {
        [crate::tier_moves::FinishedMove::SeatExported { image, .. }] => {
            assert!(image.is_some(), "the second export landed");
        }
        other => panic!("not one seat export: {other:?}"),
    }
}

/// **A move whose poll keeps being refused, neither `BUSY` nor `INVALID`, is cancelled once and stays in flight**
/// (the review of 0582f2261, through the real adapter): nine collects over a poll the fixture refuses report
/// nothing, the chunk stays taken (the backend may still write it), and once the poll answers again the move is
/// collected, not landed, with its chunk given back. The `move_stuck` line goes to stderr and is not read here.
///
/// **Mutation.** Give the chunks back at the eighth refusal (`finish` the ticket there): the chunk is free after
/// the nine collects.
#[test]
fn a_move_whose_poll_keeps_being_refused_stays_in_flight_with_its_chunks() {
    let (_fixture, mut executor, [seat, _]) = moving(1);
    stand_at(&mut executor, seat, 5);
    let free = executor.free_move_bytes();
    enqueue_whole(&mut executor, seat, 5);
    let taken = executor.free_move_bytes();
    assert!(taken < free);
    fixture::refuse_model_with(
        tenta_device::plugin::groups::GroupFunction::PollTransfer,
        Status::UNSUPPORTED,
        None,
    );
    for call in 0..=crate::execute::MOVE_WORD_REFUSALS {
        let finished = executor
            .collect_moves()
            .expect("a collect over a refused poll");
        assert!(finished.is_empty(), "call {call}: {finished:?}");
        assert_eq!(
            executor.free_move_bytes(),
            taken,
            "call {call}: the chunk stays taken"
        );
    }
    // the poll answers again: the cancelled move is collected, not landed, and its chunk comes back
    fixture::refuse_only(None);
    let finished = executor.collect_moves().expect("the collect");
    assert_eq!(finished.len(), 1, "{finished:?}");
    match &finished[0] {
        crate::tier_moves::FinishedMove::SeatExported { slot, image, .. } => {
            assert_eq!(*slot, seat.get());
            assert!(image.is_none(), "a cancelled export did not land");
        }
        other => panic!("not a seat export: {other:?}"),
    }
    assert_eq!(executor.free_move_bytes(), free);
}

/// One window of a prefix image written into a chunk the move pool lends, as a read from the disk tier leaves it.
fn window_in_a_chunk(
    executor: &mut AdapterModelStepExecutor,
    bytes: &[u8],
) -> std::sync::Arc<crate::prefix_cache::TierBytes> {
    let mut writers = executor
        .lend_chunks(bytes.len() as u64)
        .expect("the loan")
        .expect("a free chunk");
    assert_eq!(writers.len(), 1, "a window is one chunk");
    let mut writer = writers.pop().expect("the chunk");
    writer.bytes_mut()[..bytes.len()].copy_from_slice(bytes);
    std::sync::Arc::new(
        crate::prefix_cache::TierBytes::in_regions(vec![writer.into_shared()], bytes.len())
            .expect("the window in its chunk"),
    )
}

/// **A chain's two import windows behind an export are collected in the order they were enqueued** (the review of
/// 0582f2261, through the real adapter, which refuses an out-of-order collect `INVALID` before the backend): a seat
/// export and the windows W0 and W1 of a prefix image into another seat are in flight together; one collect ends
/// all three: the export landed with its image, W0 a window short of the end, then the import standing at the
/// image's positions. No move is lost and nothing stays in flight.
///
/// **Mutation.** Walk the tickets newest first (`in_flight.into_iter().rev()` with the earlier-window wait
/// removed): W1 is collected first, refused `INVALID` by the adapter and ended as lost; the import never lands.
#[test]
fn a_chains_two_windows_behind_an_export_land_in_order() {
    use crate::tier_moves::FinishedMove;
    const POSITIONS: u64 = 128;
    let (_fixture, mut executor, [exported, imported], model) = moving_model(3);
    stand_at(&mut executor, exported, 5);
    // the fixture's transfer image of a prefix: the model, the positions, the prefix's bytes
    let mut image = Vec::new();
    image.extend_from_slice(&model.0.raw.to_le_bytes());
    image.extend_from_slice(&POSITIONS.to_le_bytes());
    image.extend_from_slice(&tenta_device::plugin::fixture::parked_prefix_bytes(
        0, POSITIONS,
    ));
    let total = image.len() as u64;
    assert!(
        total > 4096,
        "two windows at the fixture's alignment: {total}"
    );
    assert!(
        executor.import_windows() >= 2,
        "the fixture states two windows"
    );
    let first = window_in_a_chunk(&mut executor, &image[..4096]);
    let second = window_in_a_chunk(&mut executor, &image[4096..]);
    enqueue_whole(&mut executor, exported, 5);
    assert!(
        executor
            .enqueue_import_window(imported, POSITIONS as usize, 7, (0, total), &first)
            .expect("the first window"),
        "W0 is enqueued"
    );
    assert!(
        executor
            .enqueue_import_window(imported, POSITIONS as usize, 7, (4096, total), &second)
            .expect("the second window"),
        "W1 is enqueued"
    );
    assert!(executor.importing(imported));
    let finished = executor.collect_moves().expect("the collect");
    assert_eq!(finished.len(), 3, "{finished:?}");
    match &finished[0] {
        FinishedMove::SeatExported { slot, image, .. } => {
            assert_eq!(*slot, exported.get());
            assert!(image.is_some(), "the export landed");
        }
        other => panic!("not the export first: {other:?}"),
    }
    match &finished[1] {
        FinishedMove::ImportWindow {
            slot,
            offset,
            landed,
            ..
        } => {
            assert_eq!((*slot, *offset, *landed), (imported.get(), 0, true));
        }
        other => panic!("not the first window second: {other:?}"),
    }
    match &finished[2] {
        FinishedMove::Imported {
            slot, positions, ..
        } => {
            assert_eq!(*slot, imported.get());
            assert_eq!(
                *positions as u64, POSITIONS,
                "the seat stands at the image's positions"
            );
        }
        other => panic!("not the import last: {other:?}"),
    }
    assert!(!executor.importing(imported));
    assert!(
        executor
            .collect_moves()
            .expect("a second collect")
            .is_empty()
    );
}

/// **An exhausted acquire's record is the one read at its answer, whatever a later word leaves on the device, and
/// a seat acquired clears it** (ad42c097c, through the real adapter): the fixture answers an acquire exhausted with a
/// state page's sentence; the device's record is then replaced, by none and by another word's sentence, as a word
/// refused bare or with its own text between the acquire and the room road would leave it; `seat_short` and
/// `seat_acquire_wait` still answer the acquire's own. The same for a slot sentence. After an acquire that
/// succeeds the kept copy is gone and the device's record is read again.
///
/// **Mutation.** Read the device at `seat_short` (drop the kept copy in `record_of_the_exhausted_answer`): the
/// state page's bytes are lost as soon as the record is replaced.
#[test]
fn an_exhausted_acquires_record_outlives_the_words_after_it() {
    use crate::execute::{AcquireWait, BusyShort};
    use tenta_device::plugin::repr::{RefusalReasonRepr, SeatAcquireRepr};
    let (_fixture, mut executor, [_, spare]) = imaging(Behaviour::conforming());
    // an id is free, so the acquires below are exhausted only where the fixture is told to answer so
    executor.retire_seat(spare).expect("the spare seat retired");
    let short =
        |executor: &AdapterModelStepExecutor| ModelStepExecutor::seat_short(executor, "state");
    let wait = |executor: &AdapterModelStepExecutor| ModelStepExecutor::seat_acquire_wait(executor);
    let state_page = Some(BusyShort {
        bytes: 41_943_040,
        records: true,
        lane: false,
    });
    // a shortage: the state pool short of a record
    fixture::force_seat_pool_exhausted(SeatAcquireRepr::EXHAUSTED_STATE_PAGES);
    fixture::set_last_refusal(Some((
        RefusalReasonRepr::MEMORY,
        "records-short bytes=41943040 need=state",
    )));
    assert!(executor.acquire_seat().is_err(), "the pool is exhausted");
    for later in [
        None,
        Some((RefusalReasonRepr::OTHER, "the fixture refused retire_seat")),
        Some((
            RefusalReasonRepr::MEMORY,
            "records-short bytes=143654912 need=ring",
        )),
    ] {
        fixture::set_last_refusal(later);
        assert_eq!(short(&executor), state_page, "after {later:?}");
        assert_eq!(wait(&executor), None, "a shortage is no wait ({later:?})");
    }
    // a wait on a slot
    fixture::set_last_refusal(Some((
        RefusalReasonRepr::OTHER,
        "seat-ids: every id of the range is acquired",
    )));
    fixture::force_seat_pool_exhausted(SeatAcquireRepr::EXHAUSTED_SEAT_IDS);
    assert!(executor.acquire_seat().is_err(), "the range is full");
    fixture::set_last_refusal(None);
    assert_eq!(wait(&executor), Some(AcquireWait::Slot));
    assert_eq!(short(&executor), None, "a slot's sentence names no bytes");
    // an acquire that succeeds clears the copy: the device's own record is read again
    fixture::force_seat_pool_exhausted(SeatAcquireRepr::EXHAUSTED_NONE);
    let _third = executor.acquire_seat().expect("a seat");
    assert_eq!(
        wait(&executor),
        None,
        "the kept sentence outlived a seat acquired"
    );
    fixture::set_last_refusal(Some((
        RefusalReasonRepr::MEMORY,
        "records-short bytes=4096 need=state",
    )));
    assert_eq!(
        short(&executor),
        Some(BusyShort {
            bytes: 4096,
            records: true,
            lane: false
        }),
        "the device's record is not read once the copy is cleared"
    );
    fixture::set_last_refusal(None);
}

/// **An `INVALID` that is not the unknown-ticket sentence keeps the move** (d77914bca, through the real adapter): a
/// collect refused `INVALID` with the out-of-order record, and a poll refused `INVALID` with another word's record,
/// each leave the ticket in flight: the collect reports nothing, the chunk stays taken and the adapter still holds
/// the seat (its synchronous export is refused); when the backend answers again the export is collected, landed,
/// and the seat is free. (The fixture's refusal always writes a record, so an `INVALID` with no record at all is
/// not given here.)
///
/// **Mutation.** End a move on any `INVALID` (drop the sentence check in the collect loop): the first collect
/// reports the export lost and the chunk is free.
#[test]
fn an_invalid_that_does_not_name_an_unknown_ticket_keeps_the_move() {
    use tenta_device::plugin::groups::GroupFunction;
    let (_fixture, mut executor, [seat, _]) = moving(1);
    stand_at(&mut executor, seat, 5);
    let free = executor.free_move_bytes();
    enqueue_whole(&mut executor, seat, 5);
    let taken = executor.free_move_bytes();
    assert!(taken < free);
    let held = |executor: &mut AdapterModelStepExecutor| {
        executor
            .export_seat_image(seat, 5, false, &mut Collecting::default())
            .is_err()
    };
    // the collect refused as a window out of order: the ticket is live
    fixture::force_transfer_collect_out_of_order(true);
    for call in 0..3 {
        let finished = executor
            .collect_moves()
            .expect("a collect refused out of order");
        assert!(finished.is_empty(), "call {call}: {finished:?}");
        assert_eq!(executor.free_move_bytes(), taken, "call {call}");
    }
    assert!(
        held(&mut executor),
        "the adapter still holds the seat pending"
    );
    fixture::force_transfer_collect_out_of_order(false);
    // the poll refused INVALID with a record that is not the unknown-ticket sentence
    fixture::refuse_model_with(GroupFunction::PollTransfer, Status::INVALID, None);
    for call in 0..3 {
        let finished = executor
            .collect_moves()
            .expect("a collect over a refused poll");
        assert!(finished.is_empty(), "call {call}: {finished:?}");
        assert_eq!(executor.free_move_bytes(), taken, "call {call}");
    }
    assert!(
        held(&mut executor),
        "the adapter still holds the seat pending"
    );
    fixture::refuse_only(None);
    let finished = executor.collect_moves().expect("the collect");
    match &finished[..] {
        [crate::tier_moves::FinishedMove::SeatExported { image, .. }] => {
            assert!(image.is_some(), "the export landed");
        }
        other => panic!("not one seat export: {other:?}"),
    }
    assert_eq!(
        executor.free_move_bytes(),
        taken,
        "the image holds its chunk"
    );
    assert!(!held(&mut executor), "the seat is free of the move");
}

/// **A bare `INVALID` for a live ticket keeps it, whatever unknown-ticket sentence an earlier word left**
/// (4b2c4eba2's number rule, through the real adapter): the device's record names another ticket unknown
/// (`transfer-unknown-ticket: ticket=5`, standing from an earlier word), then the poll of the live export is refused
/// `INVALID` with no record of its own: the ticket is not this one, so the adapter keeps it and the host's loop
/// counts a refusal: nothing reported, the chunk still taken, the seat still held. Once the poll answers, the export
/// is collected and lands. The `move_lost` line, which must not appear, goes to stderr and is not read here.
///
/// **Mutation.** Read any unknown-ticket sentence as this ticket's (drop the number's comparison): the first collect
/// reports the export lost.
#[test]
fn a_bare_invalid_beside_another_tickets_sentence_keeps_the_move() {
    use tenta_device::plugin::groups::GroupFunction;
    use tenta_device::plugin::repr::RefusalReasonRepr;
    let (_fixture, mut executor, [seat, _]) = moving(1);
    stand_at(&mut executor, seat, 5);
    enqueue_whole(&mut executor, seat, 5);
    let taken = executor.free_move_bytes();
    fixture::set_last_refusal(Some((
        RefusalReasonRepr::OTHER,
        "transfer-unknown-ticket: ticket=5",
    )));
    fixture::refuse_model_with(GroupFunction::PollTransfer, Status::INVALID, None);
    fixture::force_refusal_without_record(true);
    for call in 0..3 {
        let finished = executor
            .collect_moves()
            .expect("a collect over a bare refusal");
        assert!(finished.is_empty(), "call {call}: {finished:?}");
        assert_eq!(
            executor.free_move_bytes(),
            taken,
            "call {call}: the chunk stays taken"
        );
    }
    assert!(
        executor
            .export_seat_image(seat, 5, false, &mut Collecting::default())
            .is_err(),
        "the adapter still holds the seat pending"
    );
    fixture::force_refusal_without_record(false);
    fixture::refuse_only(None);
    fixture::set_last_refusal(None);
    let finished = executor.collect_moves().expect("the collect");
    match &finished[..] {
        [crate::tier_moves::FinishedMove::SeatExported { image, .. }] => {
            assert!(image.is_some(), "the export landed");
        }
        other => panic!("not one seat export: {other:?}"),
    }
}
