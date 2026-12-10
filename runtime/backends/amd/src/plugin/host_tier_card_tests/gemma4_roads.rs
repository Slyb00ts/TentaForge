// =============================================================================
// File: gemma4_roads.rs
// Description: Gemma 4's text program on the dense engine's shared roads, on card 1 (ADR-0016 amendment of 2026-12-02,
//              row 5): a seat's prefix image (group 30) out in windows and back into the same seat steps the row of a
//              twin seat that never moved, its image the twin's over every ring lane, and group 43 answers the
//              dense engine's named miss; a published prefix moved by group 30's windows and by group 44 imports into
//              other seats with the cold run's rows; a prefix-cache hit on the chunk grid
//              answers its prompt and its steps as the cold run bit for bit; and two Gemma 4 pools on one card under
//              one byte budget share it, the first's backed tail given back at its release (`trim_shared_tail`) so the
//              second is promised its whole window.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::host_tier_card_tests::gemma4_roads -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::*;
use crate::plugin::async_card_tests::SealRefused;
use tenta_device::plugin::repr::{
    PrecisionRoleRepr, SeatImageRepr, WorkspacePolicyRepr, precision_role as role,
};

/// The Gemma 4 E2B file the program's card tests read.
const MODEL: &str = "bench/gemma-4-E2B_q4_0-it.gguf";

/// The prompt pass the loads name (the dense engine's, `prompt-pass=native:256`), and the prompt every road writes:
/// four passes, on the chunk grid.
const PASS: usize = 256;
const PROMPT: usize = 1_024;

/// The steps each seat takes after its prompt, its import or its attach.
const STEPS: usize = 8;

/// The elements of a cache row of Gemma 4 E2B.
const ROW_ELEMENTS: usize = 512;

/// **Gemma 4 E2B loaded through the words on the host's card**: the manifest Gemma 4's producer writes and the snapshot
/// its session plans with (`gemma4_artifact::gemma4_load_snapshot`). Answers the model and its vocabulary.
pub(in crate::plugin) fn load_gemma4(
    host: &mut Host,
    seats: u32,
    context: u64,
) -> Result<(Resident, usize), SealRefused> {
    load_gemma4_file(host, MODEL, seats, context)
}

/// [`load_gemma4`] of the Gemma 4 file `model` names under the test-models directory.
pub(in crate::plugin) fn load_gemma4_file(
    host: &mut Host,
    model: &str,
    seats: u32,
    context: u64,
) -> Result<(Resident, usize), SealRefused> {
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::producer::ManifestProducer;
    let file = tenta_test_models::path(model);
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, std::path::Path::new(file)),
        "{:?}",
        original.refusal()
    );
    let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
    let snapshot =
        tenta_serving::gemma4_artifact::gemma4_load_snapshot(&model).expect("the load snapshot");
    let vocabulary = snapshot.shape.vocabulary as usize;
    let schema = ManifestProducer::decoder_binding_schema().expect("the schema");
    let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
    let text = host.try_load_spanning(
        produced.manifest(),
        &snapshot,
        context,
        vocabulary as u64 * 4,
        seats,
        PASS as u64,
        false,
        |write| {
            produced
                .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                    write(chunk.component, chunk.offset, chunk.bytes, chunk.hash)
                        .map_err(|error| format!("{error:?}"))?;
                    Ok(())
                })
                .expect("every chunk was written");
            Ok(())
        },
    )?;
    Ok((text, vocabulary))
}

/// `count` tokens of the vocabulary from `seed`, below the tokens the file reserves at its top.
fn tokens(count: usize, seed: u64) -> Vec<u32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            1_000 + (state % 200_000) as u32
        })
        .collect()
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

fn rows_equal(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| bits(a) == bits(b))
}

/// The host opened on card 1 with every seat of a fresh Gemma 4 load acquired.
fn opened(seats: u32, context: u64) -> (Host, Resident, usize) {
    let mut host = Host::open_card(crate::discovery::Device::Second);
    let (text, vocabulary) = load_gemma4(&mut host, seats, context)
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    for slot in 0..seats {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    (host, text, vocabulary)
}

/// The prefix of [`PROMPT`] positions published from `slot` under `handle`, read in group 30's windows.
fn export_windows(host: &mut Host, text: &Resident, (slot, handle): (u32, u64)) -> Vec<u8> {
    let exported = share(host, text, slot, handle, PROMPT as u64);
    let size = host
        .adapter
        .export_prefix(&transfer(exported, 0, 0), &mut [])
        .expect("the size query");
    assert!(size > 0, "the prefix exports");
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let mut image = vec![0_u8; size as usize];
    let mut offset = 0;
    while offset < size {
        let length = window.min(size - offset);
        host.adapter
            .export_prefix(
                &transfer(exported, offset, size),
                &mut image[offset as usize..(offset + length) as usize],
            )
            .expect("an export window");
        offset += length;
    }
    image
}

/// `image` ([`PROMPT`] positions) imported into the empty `slot` under `handle` in group 30's windows; answers the
/// positions it lands at.
fn import_windows(
    host: &mut Host,
    text: &Resident,
    (slot, handle): (u32, u64),
    image: &[u8],
) -> u64 {
    let imported = share(host, text, slot, handle, PROMPT as u64);
    let size = image.len() as u64;
    let window = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;
    let mut offset = 0;
    let mut answered = 0;
    while offset < size {
        let length = window.min(size - offset);
        answered = host
            .adapter
            .import_prefix(
                &transfer(imported, offset, size),
                &image[offset as usize..(offset + length) as usize],
            )
            .expect("an import window");
        offset += length;
    }
    answered
}

/// The bytes of a prefix image of `positions` on E2B's ring lanes: every lane's blocks from its head
/// (`SeatLanes::image_blocks`), each block a lane's slots, keys and values in half precision, behind the image's header.
fn ring_image_bytes(positions: usize) -> usize {
    let block = crate::kernels::chunk::KV_BLOCK_POSITIONS;
    let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
        .expect("the closed shapes")
        .remove(0);
    let lanes = tenta_pool_runtime::KvRows::of(&shape)
        .expect("rows")
        .lanes();
    let seat_lanes = tenta_pool_runtime::SeatLanes::of(&lanes, block, 1, PASS).expect("lanes");
    seat_lanes.image_blocks(positions) * lanes.width() * block * ROW_ELEMENTS * 2 * 2
}

/// **A Gemma 4 seat out and back as a prefix image** (the dense engine's image road, group 30): seats 0 and 1 write
/// one prompt; seat 0's prefix, published and read in windows, is its twin's image byte for byte and carries every
/// lane's blocks from its head, each block every slot of the lane; seat 0 is cut to nothing and imports its image back window by window, and its steps (in
/// a batch beside the twin and alone) are the twin's rows bit for bit. A seat image (group 43) is the dense engine's
/// named miss for Gemma 4 as for every dense model (`seat-image-none: no-state-page`): a dense seat moves as its
/// prefix.
///
/// **Mutation.** Leave one slot out of the dense engine's image (`transfer_block_bytes` answering one
/// layer fewer): the image's size and the imported seat's rows differ.
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs gemma-4-E2B_q4_0-it.gguf"]
fn a_gemma4_seat_moves_out_and_back_as_its_prefix_image_with_the_never_moved_rows() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let (mut host, text, vocabulary) = opened(2, 4_096);
    let prompt = tokens(PROMPT, 5);
    let mut answered = Vec::new();
    for slot in 0..2 {
        host.fresh_seat(&text, slot, PROMPT as u64 + 64);
        answered.push(
            host.prompt(&text, slot, &prompt, PASS, vocabulary)
                .expect("a prompt"),
        );
    }
    assert!(
        rows_equal(&answered[..1], &answered[1..]),
        "the twins' prompts"
    );
    // group 43 is the dense engine's named miss
    let query = SeatImageRepr {
        struct_size: std::mem::size_of::<SeatImageRepr>(),
        seat: host.seat(&text, 0),
        start: 0,
        len: PROMPT as u64,
        offset: 0,
        image_bytes: 0,
        flags: 0,
        reserved: 0,
    };
    assert_eq!(host.adapter.export_seat(&query, &mut []).expect("asked"), 0);
    assert_eq!(
        last_record(&mut host),
        (
            RefusalReasonRepr::OTHER,
            "seat-image-none: no-state-page".to_owned()
        )
    );
    for slot in 0..2 {
        assert_eq!(
            host.adapter
                .publish_prefix(&share(
                    &host,
                    &text,
                    slot,
                    1 + u64::from(slot),
                    PROMPT as u64
                ))
                .expect("publish_prefix"),
            1
        );
    }
    let image = export_windows(&mut host, &text, (0, 1));
    assert!(
        image == export_windows(&mut host, &text, (1, 2)),
        "the twins' images"
    );
    let cache = ring_image_bytes(PROMPT);
    assert!(
        image.len() >= cache && image.len() - cache <= 4_096,
        "an image of {} bytes for {cache} bytes of the ring lanes",
        image.len()
    );
    for handle in [1, 2] {
        host.adapter
            .drop_prefix(&share(&host, &text, 0, handle, 0))
            .expect("drop_prefix");
    }
    host.adapter
        .release_seat(&host.seat(&text, 0))
        .expect("released");
    host.adapter
        .truncate_seat(&host.seat(&text, 0), 0)
        .expect("cut to nothing");
    assert_eq!(
        import_windows(&mut host, &text, (0, 3), &image),
        PROMPT as u64,
        "the seat stands where it left"
    );
    host.adapter
        .reserve_seat(&host.seat(&text, 0), PROMPT as u64 + 64)
        .expect("the promise");
    let mut next = argmax(&answered[0]);
    let mut at = PROMPT as u64;
    for _ in 0..STEPS {
        let stepped = steps(
            &mut host,
            &text,
            &[(0, next, at), (1, next, at)],
            vocabulary,
        );
        assert_eq!(
            bits(&stepped[0]),
            bits(&stepped[1]),
            "an imported seat steps the row of a seat that never moved, in a batch"
        );
        next = argmax(&stepped[0]);
        at += 1;
    }
    let alone = steps(&mut host, &text, &[(0, next, at)], vocabulary);
    let twin = steps(&mut host, &text, &[(1, next, at)], vocabulary);
    assert_eq!(bits(&alone[0]), bits(&twin[0]), "and alone");
    eprintln!(
        "gemma4 seat out and back: an image of {} bytes at {PROMPT} positions, rows bit for bit",
        image.len()
    );
    drop(host);
    executor::reset();
}

/// **A Gemma 4 prefix moved and attached** (groups 30 and 44, and the prefix cache's attach): seat 2 writes a prompt
/// of two passes, publishes it and steps the cold run; the prefix exported by group 30's windows is the image group 44
/// exports; group 44 imports it into seat 2 and group 30's windows into seat 3, and both step the cold run's rows. A
/// prefix-cache hit on the chunk grid then answers as a cold run: seat 0 attaches the published prefix and writes a
/// tail past it, seat 1 writes the whole prompt cold, and the tail's row and the steps after it are seat 1's bit for
/// bit.
///
/// **Mutation.** Attach at a position off the chunk grid (the published prefix one block short): the attach misses or
/// the rows differ.
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs gemma-4-E2B_q4_0-it.gguf"]
fn a_gemma4_prefix_moves_by_windows_and_asynchronously_and_attaches_with_the_cold_rows() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let (mut host, text, vocabulary) = opened(4, 4_096);
    let prompt = tokens(PROMPT, 7);
    host.fresh_seat(&text, 2, PROMPT as u64 + 64);
    let row = host
        .prompt(&text, 2, &prompt, PASS, vocabulary)
        .expect("the prompt");
    let first = (argmax(&row), PROMPT as u64);
    let published = host
        .adapter
        .publish_prefix(&share(&host, &text, 2, 1, PROMPT as u64))
        .expect("publish_prefix");
    assert_eq!(published, 1, "the prefix publishes");
    let cold = walk(&mut host, &text, 2, first, vocabulary, STEPS);
    host.adapter
        .release_seat(&host.seat(&text, 2))
        .expect("the request ends");
    host.adapter
        .truncate_seat(&host.seat(&text, 2), 0)
        .expect("cut to nothing");
    // group 30's windows
    let windows = export_windows(&mut host, &text, (2, 1));
    let size = windows.len();
    let cache = ring_image_bytes(PROMPT);
    assert!(
        size >= cache && size - cache <= 4_096,
        "an image of {size} bytes for {cache} bytes of the ring lanes"
    );
    // group 44
    let image = async_export_and_check(&mut host, &text, (2, 1), PROMPT as u64);
    assert!(image == windows, "the async image is group 30's");
    host.adapter
        .drop_prefix(&share(&host, &text, 0, 1, 0))
        .expect("drop_prefix");
    async_import(&mut host, &text, (2, 2), PROMPT as u64, &image, None);
    host.adapter
        .reserve_seat(&host.seat(&text, 2), PROMPT as u64 + 64)
        .expect("the promise");
    let moved = walk(&mut host, &text, 2, first, vocabulary, STEPS);
    assert!(
        rows_equal(&moved, &cold),
        "the async import steps the cold rows"
    );
    // group 30's windows into seat 3
    host.fresh_seat(&text, 3, PROMPT as u64 + 64);
    assert_eq!(
        import_windows(&mut host, &text, (3, 3), &image),
        PROMPT as u64,
        "the import lands at the prefix's positions"
    );
    let windowed = walk(&mut host, &text, 3, first, vocabulary, STEPS);
    assert!(
        rows_equal(&windowed, &cold),
        "group 30's import steps the cold rows"
    );
    // **a prefix-cache hit on the chunk grid**: the prefix seat 3 imported, published under handle 4, is attached by
    // seat 0, which writes a tail past it; seat 1 writes the whole prompt cold
    let published = host
        .adapter
        .publish_prefix(&share(&host, &text, 3, 4, PROMPT as u64))
        .expect("publish_prefix");
    assert_eq!(
        published,
        1,
        "the imported prefix publishes: {:?}",
        last_record(&mut host)
    );
    host.adapter
        .release_seat(&host.seat(&text, 3))
        .expect("the request ends");
    let tail = tokens(200, 11);
    let whole: Vec<u32> = prompt.iter().chain(&tail).copied().collect();
    host.fresh_seat(&text, 1, whole.len() as u64 + 64);
    let cold_row = host
        .prompt(&text, 1, &whole, PASS, vocabulary)
        .expect("the cold prompt");
    let next = (argmax(&cold_row), whole.len() as u64);
    let cold = walk(&mut host, &text, 1, next, vocabulary, STEPS);
    host.fresh_seat(&text, 0, whole.len() as u64 + 64);
    assert_eq!(
        host.adapter
            .attach_prefix(&share(&host, &text, 0, 4, PROMPT as u64))
            .expect("the attach"),
        PROMPT as u64,
        "the hit attaches the prefix: {:?}",
        last_record(&mut host)
    );
    let hit_row = host
        .prefill(&text, 0, PROMPT as u64, &tail, true, vocabulary)
        .expect("the tail")
        .expect("its row");
    assert_eq!(
        bits(&hit_row),
        bits(&cold_row),
        "the hit's prompt row is the cold run's"
    );
    let hit = walk(&mut host, &text, 0, next, vocabulary, STEPS);
    assert!(rows_equal(&hit, &cold), "the hit steps the cold run's rows");
    eprintln!(
        "gemma4 prefix: an image of {size} bytes, imported both ways and attached, rows bit for bit"
    );
    drop(host);
    executor::reset();
}

/// The one byte budget's `P` of the two-pools test: past one whole window of [`SHARED_WINDOW`] (its blocks over the
/// ring lanes, 120 MiB), short of two.
const SHARED_BUDGET: u64 = 200 << 20;
const SHARED_WINDOW: u64 = 16_384;

/// **Two Gemma 4 pools on one card share its one byte budget** (`trim_shared_tail`): two loads under one `P` on card 1
/// both seal, a pool whole on its card backing nothing at its cut; the first's whole window is granted within `P`, the
/// second's is not beside it while a prompt's promise is, and the two pools answer one prompt and its steps alike. Once
/// the first releases its seat its backed tail goes back to the card, and the second is promised its whole window.
///
/// **Mutation.** Leave the dense engine out of `trim_shared_tails`: the first's cache stays after its release and the
/// second's window is refused.
#[test]
#[ignore = "opens /dev/kfd on card 1 and needs gemma-4-E2B_q4_0-it.gguf"]
fn two_gemma4_pools_on_one_card_share_its_one_budget_and_trim_at_a_release() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open_card(crate::discovery::Device::Second);
    host.plan = Some(vec![PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    )]);
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, SHARED_BUDGET));
    let load = |host: &mut Host, which: &str| match load_gemma4(host, 4, SHARED_WINDOW) {
        Ok(loaded) => loaded,
        Err((refusal, detail)) => panic!("the {which} sealed: {refusal:?}: {detail}"),
    };
    let (first, vocabulary) = load(&mut host, "first");
    let (second, _) = load(&mut host, "second");
    for model in [&first, &second] {
        let workspace = host.seat(model, 0);
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            0
        );
    }
    let cache = |host: &mut Host, model: &Resident| {
        let seat = host.seat(model, 0);
        host.adapter
            .get_placement_ledger(&seat)
            .expect("the ledger")
            .cache
    };
    let promise = |host: &mut Host, model: &Resident, positions: u64| {
        let seat = host.seat(model, 0);
        host.adapter
            .reserve_seat(&seat, positions)
            .expect("an answer")
            .granted
            == 1
    };
    assert_eq!(
        (cache(&mut host, &first), cache(&mut host, &second)),
        (0, 0),
        "a pool whole on its card backs nothing at its cut"
    );
    assert!(
        promise(&mut host, &first, SHARED_WINDOW),
        "the first's whole window"
    );
    let held = cache(&mut host, &first);
    eprintln!("gemma4 pools: the first's window mapped cache={held} p={SHARED_BUDGET}");
    assert!(held > 0 && held <= SHARED_BUDGET, "a grant within P");
    assert!(
        !promise(&mut host, &second, SHARED_WINDOW),
        "a second whole window was promised beside the first's under one P"
    );
    assert!(
        promise(&mut host, &second, (PROMPT + STEPS + 16) as u64),
        "a prompt's promise beside the first's window"
    );
    let both = cache(&mut host, &first) + cache(&mut host, &second);
    assert!(
        both <= SHARED_BUDGET,
        "the two pools within the card's one P: {both}"
    );
    let prompt = tokens(PROMPT, 13);
    let mut answers = Vec::new();
    for model in [&first, &second] {
        let row = host
            .prompt(model, 0, &prompt, PASS, vocabulary)
            .expect("the prompt");
        let mut rows = vec![row];
        rows.extend(walk(
            &mut host,
            model,
            0,
            (argmax(&rows[0]), PROMPT as u64),
            vocabulary,
            STEPS,
        ));
        answers.push(rows);
    }
    assert!(
        rows_equal(&answers[0], &answers[1]),
        "the two pools step the same rows"
    );
    host.adapter
        .release_seat(&host.seat(&first, 0))
        .expect("released");
    let after = cache(&mut host, &first);
    eprintln!("gemma4 pools: the first released, cache {held} -> {after}");
    assert!(
        after < held,
        "the first's backed tail went back to the card"
    );
    assert!(
        promise(&mut host, &second, SHARED_WINDOW),
        "the second's whole window, once the first gave its tail back"
    );
    drop(host);
    executor::reset();
}

/// The prompt a ring handle is published at: past every closed shape's sliding window (512 on E2B and E4B, 1,024 on
/// the 12B and the 31B), on the block grid (a handle is published at a block's end, as the host's chunks land) and off
/// the prompt pass's grid, since a ring's handle attaches at its own end and nowhere else.
const RING_PROMPT: usize = 2_288;

/// The position a ring seat is parked at: past every sliding window and inside a block (a swap parks a seat exactly
/// where it stands).
const RING_PARK: usize = 2_300;

/// The tail written past the attached handle: several prompt passes, the last a part one.
const RING_TAIL: usize = 700;

/// The four closed Gemma 4 files and the card each ring test runs on (one GPU process a card).
const RING_MODELS: [(&str, crate::discovery::Device); 4] = [
    (MODEL, crate::discovery::Device::Second),
    (
        "bench/gemma-4-E4B_q4_0-it.gguf",
        crate::discovery::Device::First,
    ),
    (
        "bench/gemma-4-12b-it-qat-q4_0.gguf",
        crate::discovery::Device::Second,
    ),
    (
        "bench/gemma-4-31B_q4_0-it.gguf",
        crate::discovery::Device::First,
    ),
];

/// `model` loaded on `device` with four seats of `context` positions, every seat acquired; the rings on.
fn ring_opened(
    model: &str,
    device: crate::discovery::Device,
    context: u64,
) -> (Host, Resident, usize) {
    const {
        assert!(
            crate::kernels::gemma4::GEMMA4_RINGS,
            "the card set of the rings runs with them on"
        );
    }
    let mut host = Host::open_card(device);
    let (text, vocabulary) = load_gemma4_file(&mut host, model, 4, context)
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    for slot in 0..4 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    (host, text, vocabulary)
}

/// `count` steps of the seats of `slots` in one batch each, all from `next`: each seat's rows.
fn walk_batched(
    host: &mut Host,
    text: &Resident,
    slots: &[u32],
    (token, mut position): (u32, u64),
    vocabulary: usize,
    count: usize,
) -> Vec<Vec<Vec<f32>>> {
    let mut rows = vec![Vec::new(); slots.len()];
    let mut next = vec![token; slots.len()];
    for _ in 0..count {
        let asks: Vec<(u32, u32, u64)> = slots
            .iter()
            .zip(&next)
            .map(|(slot, token)| (*slot, *token, position))
            .collect();
        for (index, row) in steps(host, text, &asks, vocabulary).into_iter().enumerate() {
            next[index] = argmax(&row);
            rows[index].push(row);
        }
        position += 1;
    }
    rows
}

/// **A seat attached from a ring handle steps the bits of a cold run** (the switch's card set, ADR-0069 amendment of
/// 2026-12-05): seat 0 writes a prompt past the sliding window, off the block grid, and publishes it at its own end
/// (its handle keeps of each sliding lane only the window behind that end, `prefix-at-own-end`); seat 1 writes the
/// prompt and a tail cold. An attach one position short of the end attaches nothing. Seat 2 attaches the handle, writes
/// the tail in prompt passes and steps alone; seats 0 and 3 attach it again, write the tail and step in one batch.
/// Every tail row and every step's row is the cold run's bit for bit, past the window and past the handle's end.
///
/// **Mutation.** Read a sliding lane of the attached seat from its row's first block instead of its head, or attach
/// the handle short of its end: the rows differ or the attach is refused.
fn ring_handle_attaches_as_a_cold_run(model: &str, device: crate::discovery::Device) {
    let _lock = executor::plugin_lock();
    executor::reset();
    if !std::path::Path::new(tenta_test_models::path(model)).exists() {
        eprintln!("SKIPPED: {model} is absent");
        return;
    }
    let context = (RING_PROMPT + RING_TAIL + 256) as u64;
    let (mut host, text, vocabulary) = ring_opened(model, device, context);
    let prompt = tokens(RING_PROMPT, 41);
    let tail = tokens(RING_TAIL, 43);
    let whole: Vec<u32> = prompt.iter().chain(&tail).copied().collect();
    // the handle, at the prompt's own end
    host.fresh_seat(&text, 0, context);
    host.prompt(&text, 0, &prompt, PASS, vocabulary)
        .expect("the handle's prompt");
    assert_eq!(
        host.adapter
            .publish_prefix(&share(&host, &text, 0, 1, RING_PROMPT as u64))
            .expect("publish_prefix"),
        1,
        "the prompt publishes at its own end: {:?}",
        last_record(&mut host)
    );
    host.adapter
        .release_seat(&host.seat(&text, 0))
        .expect("the request ends");
    // the cold run
    host.fresh_seat(&text, 1, context);
    let cold_row = host
        .prompt(&text, 1, &whole, PASS, vocabulary)
        .expect("the cold prompt");
    let next = (argmax(&cold_row), whole.len() as u64);
    let cold = walk(&mut host, &text, 1, next, vocabulary, STEPS);
    // an attach one position short of the handle's end attaches nothing
    host.fresh_seat(&text, 2, context);
    let short = host
        .adapter
        .attach_prefix(&share(&host, &text, 2, 1, RING_PROMPT as u64 - 1));
    assert!(
        short.as_ref().map_or(true, |at| *at == 0),
        "a ring handle attaches only at its end: {short:?}"
    );
    // attached, the tail written over prompt passes
    let attached = |host: &mut Host, slot: u32| {
        host.fresh_seat(&text, slot, context);
        assert_eq!(
            host.adapter
                .attach_prefix(&share(host, &text, slot, 1, RING_PROMPT as u64))
                .expect("the attach"),
            RING_PROMPT as u64,
            "seat {slot} attaches the handle at its end: {:?}",
            last_record(host)
        );
        let mut row = None;
        let mut first = RING_PROMPT;
        for piece in tail.chunks(PASS) {
            let decides = first + piece.len() == whole.len();
            row = host
                .prefill(&text, slot, first as u64, piece, decides, vocabulary)
                .expect("a tail pass");
            first += piece.len();
        }
        assert_eq!(
            bits(&row.expect("the tail's row")),
            bits(&cold_row),
            "seat {slot}'s tail row is the cold run's"
        );
    };
    attached(&mut host, 2);
    let alone = walk(&mut host, &text, 2, next, vocabulary, STEPS);
    assert!(rows_equal(&alone, &cold), "alone: the cold run's rows");
    attached(&mut host, 0);
    attached(&mut host, 3);
    for (slot, rows) in [0, 3].iter().zip(walk_batched(
        &mut host,
        &text,
        &[0, 3],
        next,
        vocabulary,
        STEPS,
    )) {
        assert!(
            rows_equal(&rows, &cold),
            "seat {slot} in a batch: the cold run's rows"
        );
    }
    eprintln!(
        "{model}: a ring handle at {RING_PROMPT} attached alone and in a batch, a tail of {RING_TAIL} over prompt \
         passes and {STEPS} steps, every row the cold run's"
    );
    drop(host);
    executor::reset();
}

/// **A ring seat parked at `P` off the block grid comes back with the rows of its twin** (road 4 of ADR-0069's
/// amendment of 2026-12-05, the swap's road): seats 0 and 1 write one prompt past the sliding window to a `P` inside a
/// block; seat 0 is parked at exactly `P` (group 16, its image over every lane from its head), given back whole and
/// brought back into its empty seat, standing at `P` again; then seat 0 steps beside its never-parked twin in a batch
/// and alone, every row the twin's bit for bit.
///
/// **Mutation.** Park at `P` rounded up to the block (the host's rounding kept for a ring seat): the seat comes back
/// past `P` and its rows differ, or the park is refused.
fn ring_seat_parks_at_its_own_end(model: &str, device: crate::discovery::Device) {
    use tenta_device::plugin::repr::PrefixContextRepr;
    let _lock = executor::plugin_lock();
    executor::reset();
    if !std::path::Path::new(tenta_test_models::path(model)).exists() {
        eprintln!("SKIPPED: {model} is absent");
        return;
    }
    let context = (RING_PARK + 256) as u64;
    let (mut host, text, vocabulary) = ring_opened(model, device, context);
    let prompt = tokens(RING_PARK, 47);
    let mut next = None;
    for slot in [0, 1] {
        host.fresh_seat(&text, slot, context);
        let row = host
            .prompt(&text, slot, &prompt, PASS, vocabulary)
            .expect("the prompt");
        next = Some((argmax(&row), RING_PARK as u64));
    }
    let next = next.expect("a row");
    let context_of = |host: &Host, slot: u32| {
        let seat = host.seat(&text, slot);
        PrefixContextRepr {
            struct_size: std::mem::size_of::<PrefixContextRepr>(),
            security: seat.security,
            device_incarnation: seat.device_incarnation,
            model: seat.model,
            workspace: seat.workspace,
            slot,
            reserved: 0,
            handle: 9,
            positions: RING_PARK as u64,
            was_at: 0,
            at: 0,
        }
    };
    // (the workspace's parked store, the swap's, as the serving core opens it at composition)
    host.adapter
        .set_prefix_store_budget(&host.seat(&text, 0), 4 << 30)
        .expect("the parked store");
    let parked = host.adapter.park_prefix(&context_of(&host, 0));
    let parked = parked
        .unwrap_or_else(|refusal| panic!("the park: {refusal:?}: {:?}", last_record(&mut host)));
    assert_eq!(
        parked,
        1,
        "the seat parks at {RING_PARK}: {:?}",
        last_record(&mut host)
    );
    host.adapter
        .release_seat(&host.seat(&text, 0))
        .expect("given back");
    host.fresh_seat(&text, 0, context);
    assert_eq!(
        host.adapter
            .unpark_prefix(&context_of(&host, 0))
            .expect("the unpark"),
        RING_PARK as u64,
        "the seat comes back standing at {RING_PARK}"
    );
    let rows = walk_batched(&mut host, &text, &[0, 1], next, vocabulary, STEPS);
    assert!(
        rows_equal(&rows[0], &rows[1]),
        "the parked seat steps its twin's rows in a batch"
    );
    eprintln!("{model}: a ring seat parked at {RING_PARK} and back steps its twin's rows");
    drop(host);
    executor::reset();
}

#[test]
#[ignore = "opens /dev/kfd on card 1 and needs gemma-4-E2B_q4_0-it.gguf"]
fn a_gemma4_e2b_seat_attached_from_a_ring_handle_steps_the_cold_runs_bits() {
    ring_handle_attaches_as_a_cold_run(RING_MODELS[0].0, RING_MODELS[0].1);
}

#[test]
#[ignore = "opens /dev/kfd on card 0 and needs gemma-4-E4B_q4_0-it.gguf"]
fn a_gemma4_e4b_seat_attached_from_a_ring_handle_steps_the_cold_runs_bits() {
    ring_handle_attaches_as_a_cold_run(RING_MODELS[1].0, RING_MODELS[1].1);
}

#[test]
#[ignore = "opens /dev/kfd on card 1 and needs gemma-4-12b-it-qat-q4_0.gguf"]
fn a_gemma4_12b_seat_attached_from_a_ring_handle_steps_the_cold_runs_bits() {
    ring_handle_attaches_as_a_cold_run(RING_MODELS[2].0, RING_MODELS[2].1);
}

#[test]
#[ignore = "opens /dev/kfd on card 0 and needs gemma-4-31B_q4_0-it.gguf"]
fn a_gemma4_31b_seat_attached_from_a_ring_handle_steps_the_cold_runs_bits() {
    ring_handle_attaches_as_a_cold_run(RING_MODELS[3].0, RING_MODELS[3].1);
}

#[test]
#[ignore = "opens /dev/kfd on card 1 and needs gemma-4-E2B_q4_0-it.gguf"]
fn a_gemma4_e2b_ring_seat_parked_off_the_block_grid_steps_its_twins_bits() {
    ring_seat_parks_at_its_own_end(RING_MODELS[0].0, RING_MODELS[0].1);
}

#[test]
#[ignore = "opens /dev/kfd on card 0 and needs gemma-4-E4B_q4_0-it.gguf"]
fn a_gemma4_e4b_ring_seat_parked_off_the_block_grid_steps_its_twins_bits() {
    ring_seat_parks_at_its_own_end(RING_MODELS[1].0, RING_MODELS[1].1);
}

#[test]
#[ignore = "opens /dev/kfd on card 1 and needs gemma-4-12b-it-qat-q4_0.gguf"]
fn a_gemma4_12b_ring_seat_parked_off_the_block_grid_steps_its_twins_bits() {
    ring_seat_parks_at_its_own_end(RING_MODELS[2].0, RING_MODELS[2].1);
}

#[test]
#[ignore = "opens /dev/kfd on card 0 and needs gemma-4-31B_q4_0-it.gguf"]
fn a_gemma4_31b_ring_seat_parked_off_the_block_grid_steps_its_twins_bits() {
    ring_seat_parks_at_its_own_end(RING_MODELS[3].0, RING_MODELS[3].1);
}

/// The cut state of the resident Gemma 4 program on the host's card: (the program holds a cut, its engine holds one).
fn cut_held(text: &Resident) -> (bool, bool) {
    let mut backend = executor::backend();
    let model = backend
        .resident_model(text.model.0.raw)
        .expect("the model is resident");
    match &model.engine {
        crate::plugin::resident::ResidentEngine::Dense(engine) => engine.gemma4_holds_cut(),
        _ => panic!("Gemma 4 runs on the dense engine"),
    }
}

/// **A Gemma 4 prompt pass cut by its layers, then refused before its program ran, keeps its cut; a release gives the
/// program's and the engine's records up; the seat's next cut call over another prefix answers the uncut bits**
/// (ABI 80, the program-level road: `NativePrefillEngine::gemma4_step_drawn` and the plugin's `drop_prompt_cut`).
///
/// Seat 1 writes prefix B and then the chunk whole: the row to hold. Seat 0 writes prefix A and the chunk under a
/// budget of one millisecond, which the program cuts. The same call is then rehearsed on the program (the ordinary
/// `BUSY` contract's road, refused after the program took its cut and before the engine ran): both records stay. Seat
/// 0's request is released (both records go; the seat stays acquired), and it writes prefix B and the chunk cut by its layers until it answers.
///
/// **Mutation caught:** the program's record taken and lost by a refusal while the engine's stayed, and a release that
/// cleared only a record the program held (review Medium of 2026-12-10): the next cut call of the same seat, first
/// position and tokens went on from the engine's layer over the residual rows of prefix A.
#[test]
#[ignore = "opens /dev/kfd on card 0 and needs gemma-4-E2B_q4_0-it.gguf"]
fn a_gemma4_cut_refused_before_its_program_ran_is_kept_and_a_release_gives_it_up() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    let (text, vocabulary) = load_gemma4(&mut host, 2, 2_048)
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    for slot in 0..2 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    let (prefix_a, prefix_b, chunk) = (tokens(200, 41), tokens(200, 59), tokens(200, 43));
    let first = prefix_b.len() as u64;
    host.fresh_seat(&text, 1, 1_024);
    host.prefill(&text, 1, 0, &prefix_b, false, vocabulary)
        .expect("prefix B");
    let whole = host
        .prefill(&text, 1, first, &chunk, true, vocabulary)
        .expect("the chunk whole")
        .expect("its row");
    host.fresh_seat(&text, 0, 1_024);
    host.prefill(&text, 0, 0, &prefix_a, false, vocabulary)
        .expect("prefix A");
    assert!(
        host.prefill_cut(&text, 0, first, &chunk, 1, vocabulary)
            .is_none(),
        "a budget of a millisecond cuts the pass"
    );
    assert_eq!(cut_held(&text), (true, true), "the cut, held");
    // the same call, rehearsed: the program takes its cut and is refused before the engine runs
    {
        let mut backend = executor::backend();
        let model = backend
            .resident_model(text.model.0.raw)
            .expect("the model is resident");
        let crate::plugin::resident::ResidentEngine::Dense(engine) = &mut model.engine else {
            panic!("Gemma 4 runs on the dense engine");
        };
        engine.set_prompt_cut(Some(std::time::Duration::from_millis(1)));
        engine
            .set_sequence(crate::kernels::chunk::Seat::admitted(0))
            .expect("the seat");
        engine
            .rehearse(|engine| engine.prefill_span(&chunk, first as usize, true))
            .expect("a rehearsal");
        engine.set_prompt_cut(None);
    }
    assert_eq!(
        cut_held(&text),
        (true, true),
        "a refused step keeps the cut"
    );
    host.adapter
        .release_seat(&host.seat(&text, 0))
        .expect("released");
    assert_eq!(
        cut_held(&text),
        (false, false),
        "a release gives the cut up"
    );
    host.fresh_seat(&text, 0, 1_024);
    host.prefill(&text, 0, 0, &prefix_b, false, vocabulary)
        .expect("prefix B");
    let mut segments = 0;
    let cut = loop {
        match host.prefill_cut(&text, 0, first, &chunk, 1, vocabulary) {
            Some(row) => break row,
            None => segments += 1,
        }
    };
    let differing = bits(&whole)
        .iter()
        .zip(bits(&cut))
        .filter(|(a, b)| **a != *b)
        .count();
    println!("gemma4_program_cut segments={segments} differing={differing}");
    assert!(segments > 0, "the chunk was cut");
    assert_eq!(differing, 0, "the cut chunk's row against the whole one's");
    drop(host);
    executor::reset();
}
