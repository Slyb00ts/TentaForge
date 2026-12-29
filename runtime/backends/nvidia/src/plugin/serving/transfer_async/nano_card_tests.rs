// =============================================================================
// File: transfer_async/nano_card_tests.rs
// Description: The permanent card test of a NemoChonk Nano tensor group's cached prefixes in host memory (group 44): a prefix that
//              left the cards and came back, whole and in windows, beside a seat that writes, answers the cold prompt's bits, and
//              one that did not come whole leaves its seat empty; and how an image lies over two, three and four cards. Hardware, run
//              by hand.
// Example: cargo test -p tenta-backend-nvidia --lib --features nvidia transfer_async::nano_card_tests -- --ignored
// =============================================================================

use super::ServedModel;
use super::card_tests::{Region, collect_landed, share_of, transfer_of};
use crate::engine::EngineLimits;
use crate::engine::pool_device::{NvidiaResolve, PoolEngine};
use crate::engine::transfer::{CardLender, TransferJobs};
use crate::engine::transfer_ranks::CardLenders;
use crate::nano_group::tests::{sealed, seats_of, text};
use crate::plugin::nano::{CudaNanoEngine, engine_shape};
use crate::plugin::stream_chunk_run_card_tests::chunks_of;
use tenta_device::plugin::repr::{BatchedStepRepr, ModelShapeRepr, TRANSFER_PENDING};
use tenta_pool_runtime::transfer::{CopyDirection, HostSpan, TransferCards as _};
use tenta_pool_runtime::{HostRegions as _, JobProgress, JobState};

type Served = ServedModel<CudaNanoEngine>;

const RANKS: usize = 4;
/// The seat that publishes, the one that the images land in and the one that writes beside them.
const SEATS: usize = 3;
const WINDOW: usize = 32_768;
/// The host's prompt word, the tokens behind a prefix and the steps behind the prompt.
const WORD: usize = 1_024;
const REST: usize = 57;
const STEPS: usize = 6;
/// A window of an image that comes in pieces: no block's and no record's edge falls on it.
const PIECE: usize = (5 << 20) + 3 * 4096;

fn served() -> Served {
    let places = seats_of(RANKS, SEATS, WINDOW);
    let limits = EngineLimits {
        seats: SEATS,
        pool_blocks: places.blocks,
        // counted in the blocks of one card
        max_blocks: places.window * RANKS,
        max_rows: WORD,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let engine = CudaNanoEngine::of_group(sealed(RANKS, places), limits);
    assert_eq!(engine.pool_block_size() as u64, BLOCK);
    let shape = engine_shape(&ModelShapeRepr::nemochonk_nano()).expect("the shape");
    let mut served = ServedModel::new(engine, &shape, &limits).expect("served");
    served
        .set_snapshot_budget(0, 1 << 30)
        .expect("a budget for the pages");
    served
}

/// `ids[from..]` into a seat that stands at `from`, in words of the host's size; the row behind the last where it `decides`.
fn write(served: &mut Served, slot: u32, (ids, from): (&[u32], usize), decides: bool) -> Vec<f32> {
    let mut lengths = vec![WORD; (ids.len() - from) / WORD];
    lengths.extend(Some((ids.len() - from) % WORD).filter(|&rest| rest > 0));
    let mut row = vec![0.0; served.row_bytes() / 4];
    for chunk in chunks_of(slot, ids, from, &lengths, decides, ids.len()) {
        let chunk = std::slice::from_ref(&chunk);
        let ran = if chunk[0].decides {
            served.prefill_rows(chunk, &mut [row.as_mut_slice()])
        } else {
            served.prefill_rows(chunk, &mut [])
        };
        ran.expect("a word of the prompt");
    }
    row
}

fn best(row: &[f32]) -> u32 {
    assert!(row.iter().all(|value| value.is_finite()), "a finite row");
    let best = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
    best.expect("a row").0 as u32
}

fn step(served: &mut Served, slot: u32, token: u32, position: usize) -> Vec<f32> {
    let step = BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot,
        token,
        position: position as u64,
    };
    let bytes = served.row_bytes();
    let row = served.decode_batched(&[step], &mut [0], bytes);
    row.expect("a step").to_vec()
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

/// The rest of the prompt behind the `kept` positions that a seat holds, and the greedy steps: the bits of every row.
fn go_on(served: &mut Served, slot: u32, ids: &[u32], kept: usize) -> Vec<Vec<u32>> {
    let mut row = write(served, slot, (ids, kept), true);
    let mut rows = vec![bits(&row)];
    for at in 0..STEPS {
        row = step(served, slot, best(&row), ids.len() + at);
        rows.push(bits(&row));
    }
    rows
}

/// An empty seat with room for the whole window.
fn fresh(served: &mut Served, slot: u32) {
    served.truncate_seat(slot, 0).expect("an empty seat");
    let promise = served.reserve_seat(slot, WINDOW as u64);
    assert_eq!(promise.expect("a promise").granted, 1);
}

/// A seat that writes one word after another beside a move.
struct Writer {
    ids: Vec<u32>,
    rows: Vec<Vec<u32>>,
    last: u32,
}

impl Writer {
    const SLOT: u32 = 2;

    fn new(served: &mut Served, ids: &[u32]) -> Self {
        fresh(served, Self::SLOT);
        let row = write(served, Self::SLOT, (ids, 0), true);
        Self {
            ids: ids.to_vec(),
            last: best(&row),
            rows: Vec::new(),
        }
    }

    fn step(&mut self, served: &mut Served) {
        let row = step(
            served,
            Self::SLOT,
            self.last,
            self.ids.len() + self.rows.len(),
        );
        self.last = best(&row);
        self.rows.push(bits(&row));
    }
}

/// The image of a handle, moved out in one piece.
fn export(served: &mut Served, handle: u64, kept: usize, ticket: u64) -> Vec<u8> {
    let share = share_of(0, handle, kept as u64);
    let size = served
        .export_prefix(&transfer_of(share, 0, 0), &mut [])
        .expect("the image's length");
    assert!(size > 0, "{kept} positions have no image");
    let region = Region::register(served, size as usize);
    let segments = [region.segment(0, size as usize)];
    let began = std::time::Instant::now();
    served
        .enqueue_export_prefix(&transfer_of(share, 0, size), &segments, ticket)
        .expect("the export");
    assert!(
        served.drop_prefix(&share).is_err(),
        "a handle being copied went"
    );
    collect_landed(served, ticket, size);
    eprintln!(
        "{kept} positions out: {size} bytes in {:.1} ms",
        began.elapsed().as_secs_f64() * 1e3
    );
    let image = region.read(served, 0, size as usize);
    region.unregister(served);
    image
}

/// `image` into the emptied seat `slot`, in windows of `piece` bytes with the writer's steps beside them: the positions it
/// landed with, zero where it did not.
fn import(
    served: &mut Served,
    (slot, positions): (u32, usize),
    (image, piece): (&[u8], usize),
    (ticket, cut): (&mut u64, bool),
    mut beside: Option<&mut Writer>,
) -> u64 {
    served.truncate_seat(slot, 0).expect("an empty seat");
    let share = share_of(slot, 77, positions as u64);
    let region = Region::register(served, image.len());
    region.write(served, 0, image);
    let began = std::time::Instant::now();
    let mut landed = 0;
    for first in (0..image.len()).step_by(piece) {
        let bytes = piece.min(image.len() - first);
        *ticket += 1;
        let window = transfer_of(share, first as u64, image.len() as u64);
        let asked = served.enqueue_import_prefix(&window, &[region.segment(first, bytes)], *ticket);
        if asked.is_err() {
            break;
        }
        if cut {
            served.cancel_transfer(*ticket).expect("a cancel");
        }
        while served.poll_transfer(*ticket).expect("a poll").0.state == TRANSFER_PENDING {
            if let Some(writer) = &mut beside {
                writer.step(served);
            }
        }
        let (answer, _) = served.collect_transfer(*ticket).expect("a collect");
        landed = answer.positions;
        if answer.landed == 0 {
            break;
        }
    }
    if landed > 0 {
        eprintln!(
            "{positions} positions in, windows of {piece}: {} bytes in {:.1} ms",
            image.len(),
            began.elapsed().as_secs_f64() * 1e3
        );
    }
    region.unregister(served);
    landed
}

/// The first window has already overwritten part of an empty seat's recurrent record. End the
/// chain before the last window. The next prompt is unrelated and must start on a clean record.
///
/// **Mutation.** Return only the blocks at rollback. A seat that already stood at position zero
/// would then keep state from the other request even though no import landed.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn an_abandoned_page_leaves_a_cold_seat_at_zero() {
    let mut served = served();
    for slot in 0..2 {
        assert_eq!(served.acquire_seat().expect("a seat").seat, slot);
        fresh(&mut served, slot);
    }
    let (words, _) = text();
    let ids: Vec<_> = words
        .iter()
        .copied()
        .cycle()
        .take(2 * WORD + REST)
        .collect();
    let cold = go_on(&mut served, 0, &ids[WORD..], 0);
    fresh(&mut served, 0);
    write(&mut served, 0, (&ids[..WORD], 0), false);
    let share = share_of(0, 100, WORD as u64);
    assert_eq!(served.publish_prefix(&share), Ok(1));
    let image = export(&mut served, 100, WORD, 1);
    served.drop_prefix(&share).expect("the handle goes");
    let layout = tenta_pool_runtime::transfer::ImageLayout::parse(&image).unwrap();
    let before_page = layout.header_bytes() + layout.cards[0].kv_bytes as usize;
    let alignment = super::BOOK_LIMITS.alignment as usize;
    let middle = before_page + layout.cards[0].state_bytes as usize / 2;
    let first = middle / alignment * alignment;
    assert!(before_page < first && first < image.len());
    let region = Region::register(&mut served, image.len());
    region.write(&mut served, 0, &image);
    let to = share_of(1, 77, WORD as u64);
    let window = transfer_of(to, 0, image.len() as u64);
    served
        .enqueue_import_prefix(&window, &[region.segment(0, first)], 2)
        .unwrap();
    assert_eq!(collect_landed(&mut served, 2, first as u64).positions, 0);
    tenta_pool_runtime::transfer::abandon_import_chain(&mut served, 1).unwrap();
    region.unregister(&mut served);
    assert_eq!(served.seats.held(1), 0);
    assert_eq!(served.reserve_seat(1, WINDOW as u64).unwrap().granted, 1);
    assert!(
        go_on(&mut served, 1, &ids[WORD..], 0) == cold,
        "imported state reached the next prompt"
    );
}

/// **A prefix that went to host memory and came back answers as the cold prompt does, bit for bit**: one block of positions, a
/// length behind a wide pass, 8K and 30K; attached on the cards, brought back whole beside a seat that writes, and in windows.
/// The seat it came back into gives the same image again, and the writer's rows are those it has alone. An image cut on its
/// way, one of another length and one for other positions leave the seat empty, and the seat then takes the cold prompt.
///
/// **Mutations** (reasoned). Give every rank the first range of the page: the heads of the others go on from another's state. Give
/// every rank the first rank's pieces of the cache: the others attend over positions that are not theirs.
#[test]
#[ignore = "opens the first four cards and reads the whole MXFP4 model"]
fn a_prefix_back_from_host_memory_answers_as_the_cold_prompt() {
    let mut served = served();
    let (words, _) = text();
    let words: Vec<u32> = words.iter().copied().cycle().take(WINDOW).collect();
    for slot in 0..SEATS as u32 {
        assert_eq!(served.acquire_seat().expect("a seat").seat, slot);
        fresh(&mut served, slot);
    }
    let mut ticket = 0;
    for (at, kept) in [64_usize, 4_160, 8_192, 29_952].into_iter().enumerate() {
        // a text of its own for every length
        let ids = &words[at..at + kept + REST];
        let handle = 100 + at as u64;
        fresh(&mut served, 0);
        write(&mut served, 0, (&ids[..kept], 0), false);
        let cold = go_on(&mut served, 0, ids, kept);
        fresh(&mut served, 0);
        write(&mut served, 0, (&ids[..kept], 0), false);
        let share = share_of(0, handle, kept as u64);
        assert_eq!(served.publish_prefix(&share), Ok(1), "a handle");
        fresh(&mut served, 1);
        let taken = share_of(1, handle, kept as u64);
        assert_eq!(served.attach_prefix(&taken), Ok(kept as u64));
        assert!(
            go_on(&mut served, 1, ids, kept) == cold,
            "{kept}: on the cards"
        );
        ticket += 1;
        let image = export(&mut served, handle, kept, ticket);
        served.drop_prefix(&share).expect("the handle goes");
        served.truncate_seat(0, 0).expect("an empty seat");

        // cut behind its ask, for other positions, and too short: the seat stays empty
        let place = (1, kept);
        // The size in bytes of the whole range and its page do not identify
        // the group. Two ranks interleave their blocks in a different order.
        if at == 0 {
            let mut other = tenta_pool_runtime::transfer::ImageLayout::parse(&image).unwrap();
            assert_eq!(u64::from(other.cards[0].key_block), BLOCK * RANKS as u64);
            other.cards[0].key_block = (BLOCK * 2) as u32;
            let mut foreign = image.clone();
            foreign[..other.header_bytes()].copy_from_slice(&other.header());
            assert_eq!(
                import(
                    &mut served,
                    place,
                    (&foreign, foreign.len()),
                    (&mut ticket, false),
                    None
                ),
                0
            );
            assert_eq!(served.seats.held(1), 0);
        }
        let whole = (&image[..], image.len());
        assert_eq!(
            import(&mut served, place, whole, (&mut ticket, true), None),
            0
        );
        let other = (1, kept + 64);
        assert_eq!(
            import(&mut served, other, whole, (&mut ticket, false), None),
            0
        );
        let short = (&image[..image.len() - 4096], image.len());
        assert_eq!(
            import(&mut served, place, short, (&mut ticket, false), None),
            0
        );
        fresh(&mut served, 1);
        write(&mut served, 1, (&ids[..kept], 0), false);
        assert!(
            go_on(&mut served, 1, ids, kept) == cold,
            "{kept}: the cold prompt behind the images that did not land"
        );

        for piece in [image.len(), PIECE] {
            let mut writer = Writer::new(&mut served, &words[900..1_200]);
            let landed = import(
                &mut served,
                place,
                (&image, piece),
                (&mut ticket, false),
                Some(&mut writer),
            );
            assert_eq!(landed, kept as u64);
            let beside = writer.rows;
            let mut alone = Writer::new(&mut served, &words[900..1_200]);
            for _ in 0..beside.len() {
                alone.step(&mut served);
            }
            assert!(
                alone.rows == beside,
                "{kept}: the writer beside {} steps",
                beside.len()
            );
            let promise = served.reserve_seat(1, WINDOW as u64);
            assert_eq!(promise.expect("a promise").granted, 1);
            let again = share_of(1, handle, kept as u64);
            assert_eq!(served.publish_prefix(&again), Ok(1), "a handle");
            ticket += 1;
            assert!(
                export(&mut served, handle, kept, ticket) == image,
                "{kept}: another image of the same prefix"
            );
            served
                .drop_prefix(&share_of(0, handle, kept as u64))
                .expect("the handle goes");
            assert!(
                go_on(&mut served, 1, ids, kept) == cold,
                "{kept}: brought back in windows of {piece}"
            );
        }
    }
}

/// Give the cards one move and wait for its end.
fn moved(
    cards: &mut CardLenders<'_>,
    (ticket, toward): (u64, CopyDirection),
    parts: (&[u32], &[(u64, u64)]),
    window: (&[HostSpan], (usize, usize)),
) -> JobProgress {
    cards
        .enqueue_part((ticket, toward), (0, (BLOCK, 0)), parts, window)
        .unwrap();
    loop {
        cards.advance();
        let answer = cards.retire(ticket).unwrap();
        if answer.state != JobState::Pending {
            return answer;
        }
    }
}

const BLOCK: u64 = 81_920;

/// The image of a prefix over two and more cards has the pieces of eight blocks of every card behind one another, then those of the
/// next eight, and behind them the parts of the page. An image that comes back whole or in windows leaves every card its own
/// pieces and its own part of the page. Nothing beside them changes. No model is read.
///
/// **Mutation** (met on the cards, in one run of five of this test without its many zeros). Take the job's order behind the compute stream out of
/// `CardLender::enqueue`: the zeros that the card still has to write fall on the image.
#[test]
#[ignore = "opens the first two, three and four cards"]
fn an_image_lies_over_the_ranks_as_they_have_it() {
    const RECORD: usize = 7_913_472;
    const BLOCKS: usize = 700;
    const ZEROS: usize = 200;
    let driver = crate::driver::Driver::load().unwrap();
    for count in 2..=driver.device_count().unwrap().min(4) as usize {
        let cards: Vec<_> = (0..count).map(|n| driver.open(n as u32).unwrap()).collect();
        let mut random = 0x9e37_79b9_7f4a_7c15_u64;
        let mut bytes = |count: usize| -> Vec<u8> {
            let words = (0..count.div_ceil(8)).flat_map(|_| {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                random.to_le_bytes()
            });
            words.take(count).collect()
        };
        let caches: Vec<_> = (0..count).map(|_| bytes(BLOCKS * BLOCK as usize)).collect();
        let page = bytes(count * RECORD);
        let (mut held, mut own) = (Vec::new(), Vec::new());
        for (card, cache) in cards.iter().zip(&caches) {
            let blocks = card.alloc(cache.len()).unwrap();
            blocks.write(cache).unwrap();
            let records = card.alloc(3 * RECORD).unwrap();
            records.fill(0).unwrap();
            let stream = card
                .create_stream(crate::driver::StreamKind::blocking())
                .unwrap();
            let jobs = TransferJobs::new(card, false).unwrap();
            held.push((jobs, stream));
            own.push((blocks, records));
        }
        let mut host = cards[0].alloc_pinned(page.len()).unwrap();
        host.as_mut_slice().copy_from_slice(&page);
        let size = count * 603 * BLOCK as usize + page.len();
        let range = {
            let length = size.next_multiple_of(4096);
            let raw: &'static mut [u8] = Box::leak(vec![0_u8; length + 4096].into_boxed_slice());
            let start = raw.as_ptr().align_offset(4096);
            let region = tenta_device::plugin::repr::MutSliceRepr {
                ptr: raw[start..].as_mut_ptr(),
                len: length,
            };
            crate::plugin::ffi::region_range(region).unwrap()
        };
        let places: Vec<_> = own
            .iter()
            .map(|(cache, records)| (cache.address(), records.address()))
            .collect();
        let lenders = held.iter_mut().zip(&cards).zip(&places);
        let lenders = lenders.map(|(((transfer, compute), card), place)| CardLender {
            transfer,
            card,
            compute,
            resolve: NvidiaResolve {
                pools: vec![place.0],
                block_bytes: BLOCK,
                arena_block_bytes: Vec::new(),
                resident: BLOCKS as u32,
                store: None,
                pages: Vec::new(),
                mapped: BLOCKS as u32,
                disk: None,
            },
        });
        let mut lenders = CardLenders::of(lenders.collect()).unwrap();
        let region = lenders.regions().unwrap().register(range).unwrap();
        let spans = |from: usize, bytes: usize| HostSpan {
            region,
            offset: from as u64,
            bytes,
        };

        // 603 blocks out, in an order of their own
        let out: Vec<u32> = (0..603).map(|at| (at * 11 + 3) % BLOCKS as u32).collect();
        let from = [(host.as_slice().as_ptr() as u64, page.len() as u64)];
        let whole = (0, size);
        let ran = moved(
            &mut lenders,
            (1, CopyDirection::Out),
            (&out, &from),
            (&[spans(0, size)], whole),
        );
        assert_eq!((ran.state, ran.bytes_moved), (JobState::Done, size as u64));
        let mut expected = Vec::with_capacity(size);
        for together in out.chunks(8) {
            for cache in &caches {
                for &block in together {
                    let first = block as usize * BLOCK as usize;
                    expected.extend_from_slice(&cache[first..first + BLOCK as usize]);
                }
            }
        }
        expected.extend_from_slice(&page);
        {
            let mut regions = lenders.regions().unwrap();
            let image = regions.host_slice(region, 0..size as u64).unwrap();
            assert!(*image == expected[..], "{count} cards: the image");
        }

        // back whole, then in windows whose edges are nobody's, to other blocks and the second record
        let into: Vec<u32> = (0..603).map(|at| (at * 13 + 5) % BLOCKS as u32).collect();
        let record: Vec<_> = places
            .iter()
            .map(|place| (place.1 + RECORD as u64, RECORD as u64))
            .collect();
        for piece in [size, (5 << 20) + 3 * 4096 + 1] {
            for (cache, records) in &own {
                // the card is still at its zeros when the image comes
                for _ in 0..ZEROS {
                    cache.fill(0).unwrap();
                    records.fill(0).unwrap();
                }
            }
            for (ticket, first) in (2..).zip((0..size).step_by(piece)) {
                let last = (first + piece).min(size);
                let spans = [spans(first, last - first)];
                let ran = moved(
                    &mut lenders,
                    (ticket, CopyDirection::In),
                    (&into, &record),
                    (&spans, (first, last)),
                );
                assert_eq!(ran.state, JobState::Done);
            }
            for (rank, (cache, records)) in own.iter().enumerate() {
                // the block that lies where another did before has the bytes of that one
                let mut blocks = vec![0_u8; cache.len()];
                for (&from, &to) in out.iter().zip(&into) {
                    let [from, to] = [from, to].map(|n| n as usize * BLOCK as usize);
                    blocks[to..to + BLOCK as usize]
                        .copy_from_slice(&caches[rank][from..from + BLOCK as usize]);
                }
                let mut seen = vec![0; blocks.len()];
                cache.read(&mut seen).unwrap();
                assert!(
                    seen == blocks,
                    "{count} cards, {piece}: card {rank}'s blocks"
                );
                let mut seen = vec![0; 3 * RECORD];
                records.read(&mut seen).unwrap();
                let part = &page[rank * RECORD..][..RECORD];
                assert!(
                    seen[RECORD..2 * RECORD] == *part
                        && seen[..RECORD].iter().all(|&byte| byte == 0)
                        && seen[2 * RECORD..].iter().all(|&byte| byte == 0),
                    "{count} cards, {piece}: card {rank}'s record"
                );
            }
        }
        lenders.regions().unwrap().unregister(region).unwrap();
    }
}
