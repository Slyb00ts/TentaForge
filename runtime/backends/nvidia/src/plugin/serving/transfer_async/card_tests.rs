// =============================================================================
// File: transfer_async/card_tests.rs
// Description: Group 44's card tests on NVIDIA (AMD's host_tier_card_tests.rs in NVIDIA's own form): a published prefix
//              and a seat moved asynchronously between card 0 and host regions the test registered, held to group 30's
//              and group 43's synchronous images and to the T=0 rows of a seat that never left.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 cargo test -p tenta-backend-nvidia --features nvidia --lib -- --ignored card_tests
// =============================================================================

use super::super::{ServedModel, StepEngine};
use crate::engine::{Engine, EngineLimits};
use std::time::{Duration, Instant};
use tenta_device::plugin::repr::{
    BatchedStepRepr, ModelHandle, MutSliceRepr, PREFIX_TRANSFER_WINDOW_BYTES, PrefixShareRepr,
    PrefixTransferRepr, SeatAcquireRepr, SeatContextRepr, SeatImageRepr, SecurityEnvelope,
    TRANSFER_DONE, TRANSFER_KIND_EXPORT, TRANSFER_KIND_IMPORT, TRANSFER_PENDING,
    TransferAnswerRepr, TransferSegmentRepr, WorkspaceHandle,
};
use tenta_pool_runtime::{HostRegionId, HostRegions};

/// The bench's Qwen 3.8 27B MXFP4 file.
fn model_file() -> &'static str {
    tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf")
}

/// A host page: a region's address and length are whole pages (the book's alignment).
const PAGE: usize = 4096;

/// The owner tenant every share of these tests names.
const TENANT: u64 = 5;

/// **One host page of a region**, aligned to the page so a run of them is whole pages at a page boundary.
#[derive(Clone)]
#[repr(C, align(4096))]
struct Page([u8; PAGE]);

/// **A registered region holding `bytes` from one page in**: zeroed host pages, never freed, handed over as the host's
/// region rule asks (no reference of the test's reaches them past the registration); the test reads and writes them
/// through the registration's own host slice, which refuses a range a copy in flight names.
pub(super) struct Region {
    id: u64,
}

impl Region {
    pub(super) fn register<E: StepEngine>(served: &mut ServedModel<E>, bytes: usize) -> Self {
        let pages = (bytes + 2 * PAGE).div_ceil(PAGE);
        let leaked: &'static mut [Page] =
            Box::leak(vec![Page([0; PAGE]); pages].into_boxed_slice());
        let region = MutSliceRepr {
            ptr: leaked.as_mut_ptr().cast::<u8>(),
            len: pages * PAGE,
        };
        let range = crate::plugin::ffi::region_range(region).expect("whole pages");
        let id = served
            .register_region((region.ptr as u64, region.len as u64, range))
            .expect("a region registered");
        Self { id }
    }

    /// The segment of `length` bytes at `at` past the region's first page.
    pub(super) fn segment(&self, at: usize, length: usize) -> TransferSegmentRepr {
        TransferSegmentRepr {
            region: self.id,
            offset: (PAGE + at) as u64,
            length: length as u64,
        }
    }

    /// The registration's bytes `[PAGE + at, PAGE + at + length)` handed to `body`.
    fn with_bytes<E: StepEngine, R>(
        &self,
        served: &mut ServedModel<E>,
        (at, length): (usize, usize),
        body: impl FnOnce(&mut [u8]) -> R,
    ) -> R {
        let from = (PAGE + at) as u64;
        let mut cards =
            StepEngine::card_transfers(&mut served.engine).expect("an engine that moves images");
        let mut regions = cards.regions().expect("a card");
        let bytes = regions
            .host_slice(HostRegionId(self.id), from..from + length as u64)
            .expect("the region's bytes, no copy naming them");
        body(bytes)
    }

    /// The `length` bytes at `at` past the first page.
    pub(super) fn read<E: StepEngine>(
        &self,
        served: &mut ServedModel<E>,
        at: usize,
        length: usize,
    ) -> Vec<u8> {
        self.with_bytes(served, (at, length), |bytes| bytes.to_vec())
    }

    pub(super) fn write<E: StepEngine>(
        &self,
        served: &mut ServedModel<E>,
        at: usize,
        source: &[u8],
    ) {
        self.with_bytes(served, (at, source.len()), |bytes| {
            bytes.copy_from_slice(source);
        });
    }

    pub(super) fn unregister<E: StepEngine>(self, served: &mut ServedModel<E>) {
        served
            .unregister_region(self.id)
            .expect("the region given back");
    }
}

/// **A registered region of `bytes` whole pages lent to the test as the host's sink lends its own span**: zeroed pages,
/// page aligned inside a leaked buffer, never freed; the test hands its bytes to a synchronous export as the window
/// (a span `Book::span_of` finds), never reads them through the registration. Answers the region's id and its bytes.
fn lent_region(served: &mut ServedModel<Engine>, bytes: usize) -> (u64, &'static mut [u8]) {
    let length = bytes.div_ceil(PAGE) * PAGE;
    let raw: &'static mut [u8] = Box::leak(vec![0_u8; length + PAGE].into_boxed_slice());
    let start = raw.as_ptr().align_offset(PAGE);
    let lent = &mut raw[start..start + length];
    let region = MutSliceRepr {
        ptr: lent.as_mut_ptr(),
        len: length,
    };
    let range = crate::plugin::ffi::region_range(region).expect("whole pages");
    let id = served
        .register_region((region.ptr as u64, region.len as u64, range))
        .expect("a region registered");
    (id, lent)
}

/// **Card 0 of the process with `layers` of the 27B loaded** (all of them for `None`) and the model served over it.
fn served_model(
    layers: Option<usize>,
) -> (std::sync::Arc<crate::driver::Card>, ServedModel<Engine>) {
    let card = crate::driver::Driver::load()
        .expect("the driver")
        .open(0)
        .expect("a card");
    let mut file = crate::loader::GgufFile::open(model_file()).expect("the model file");
    let shape = Engine::shape_of(&file).expect("a hybrid shape");
    let limits = EngineLimits {
        seats: 4,
        pool_blocks: 4 * 32,
        max_blocks: 32,
        max_rows: 256,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let engine = Engine::from_gguf(&card, &mut file, limits, layers).expect("the engine");
    let served = ServedModel::new(engine, &shape, &limits).expect("served");
    (card, served)
}

pub(super) fn share_of(slot: u32, handle: u64, positions: u64) -> PrefixShareRepr {
    PrefixShareRepr {
        struct_size: std::mem::size_of::<PrefixShareRepr>(),
        security: SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        device_incarnation: 1,
        model: ModelHandle::new(1, 1),
        workspace: WorkspaceHandle::new(1, 1),
        slot,
        scope: PrefixShareRepr::SCOPE_TENANT,
        handle,
        positions,
        owner_tenant: TENANT,
        owner_context: 9,
    }
}

pub(super) fn transfer_of(
    share: PrefixShareRepr,
    offset: u64,
    image_bytes: u64,
) -> PrefixTransferRepr {
    PrefixTransferRepr {
        struct_size: std::mem::size_of::<PrefixTransferRepr>(),
        share,
        offset,
        image_bytes,
    }
}

/// A seat image word over `slot`'s whole context of `len` positions.
pub(super) fn seat_image(
    slot: u32,
    len: u64,
    offset: u64,
    image_bytes: u64,
    flags: u32,
) -> SeatImageRepr {
    SeatImageRepr {
        struct_size: std::mem::size_of::<SeatImageRepr>(),
        seat: SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: SecurityEnvelope {
                security_context: 1,
                tenant: 1,
            },
            device_incarnation: 1,
            model: ModelHandle::new(1, 1),
            workspace: WorkspaceHandle::new(1, 1),
            slot,
            waiting: 0,
        },
        start: 0,
        len,
        offset,
        image_bytes,
        flags,
        reserved: 0,
    }
}

fn step(slot: u32, token: u32, position: u64) -> BatchedStepRepr {
    BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot,
        token,
        position,
    }
}

fn bits(rows: &[f32]) -> Vec<u32> {
    rows.iter().map(|value| value.to_bits()).collect()
}

/// A prompt of `len` tokens of the vocabulary's ordinary range.
fn prompt(len: u32) -> Vec<u32> {
    (0..len).map(|t| 1000 + (t * 131 + 17) % 4000).collect()
}

/// **Polls `ticket` until it is no longer pending** (at most two minutes) and asserts it is done, every poll's bytes
/// within the move's `bytes`.
fn wait_done<E: StepEngine>(served: &mut ServedModel<E>, ticket: u64, bytes: u64) {
    let started = Instant::now();
    loop {
        let (state, refusal) = served.poll_transfer(ticket).expect("a poll");
        assert!(state.bytes_moved <= bytes, "{state:?}");
        if state.state != TRANSFER_PENDING {
            assert_eq!(state.state, TRANSFER_DONE, "{state:?}: {refusal:?}");
            assert_eq!(state.bytes_moved, bytes, "every byte of the move moved");
            return;
        }
        assert!(
            started.elapsed() < Duration::from_secs(120),
            "transfer {ticket} still pending"
        );
        std::thread::yield_now();
    }
}

/// `ticket` waited out and collected, its answer landed.
pub(super) fn collect_landed<E: StepEngine>(
    served: &mut ServedModel<E>,
    ticket: u64,
    bytes: u64,
) -> TransferAnswerRepr {
    wait_done(served, ticket, bytes);
    let (answer, refusal) = served.collect_transfer(ticket).expect("a collect");
    assert_eq!(answer.landed, 1, "{answer:?}: {refusal:?}");
    answer
}

/// **Seat `slot`'s whole image (`len` positions) read by group 43's windows** after its query.
pub(super) fn seat_image_synchronously<E: StepEngine>(
    served: &mut ServedModel<E>,
    slot: u32,
    len: u64,
    flags: u32,
) -> Vec<u8> {
    let size = served
        .export_seat(&seat_image(slot, len, 0, 0, flags), &mut [])
        .expect("the seat image query");
    assert!(size > 0, "seat {slot} moves as an image");
    let mut image = vec![0_u8; size as usize];
    for (index, window) in image.chunks_mut(PREFIX_TRANSFER_WINDOW_BYTES).enumerate() {
        let read = seat_image(
            slot,
            len,
            (index * PREFIX_TRANSFER_WINDOW_BYTES) as u64,
            size,
            flags,
        );
        assert_eq!(served.export_seat(&read, window), Ok(size));
    }
    image
}

/// **Seat `slot`'s whole image of `size` bytes exported through group 44 under `ticket`** into a registered region;
/// answers the region's bytes once the move is collected.
pub(super) fn seat_image_asynchronously<E: StepEngine>(
    served: &mut ServedModel<E>,
    (slot, len, flags): (u32, u64, u32),
    size: u64,
    ticket: u64,
) -> Vec<u8> {
    let region = Region::register(served, size as usize);
    served
        .enqueue_export_seat(
            &seat_image(slot, len, 0, size, flags),
            &[region.segment(0, size as usize)],
            ticket,
        )
        .expect("the seat export enqueued");
    let answer = collect_landed(served, ticket, size);
    assert_eq!(
        (
            answer.kind,
            answer.image_bytes,
            answer.offset,
            answer.length
        ),
        (TRANSFER_KIND_EXPORT, size, 0, size)
    );
    let image = region.read(served, 0, size as usize);
    region.unregister(served);
    image
}

/// **A long prefix moved asynchronously is group 30's image and imports with the cold rows** on the first 8 layers of
/// the bench's Qwen 3.8 27B MXFP4 on card 0 of the process (pin it with `CUDA_VISIBLE_DEVICES`). Seat 0 publishes its
/// 256-position prompt as a handle and seat 3 takes the same prompt cold. The handle exported through group 44 into
/// two registered regions (two segments at odd lengths, each a page into its region) is held while the move stands
/// (`drop_prefix` refused until its collect) and is group 30's `export_prefix` image byte for byte. The handle is then
/// dropped and the image imported through group 44 into a freshly acquired seat, which is not released while the move
/// stands and lands at the image's 256 positions. The imported seat's next T=0 row is seat 3's bit for bit, alone
/// and inside a batch of the three seats, as is the exporting seat's.
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
fn a_prefix_moved_asynchronously_is_group_30s_image_and_imports_with_the_cold_rows() {
    let (_card, mut served) = served_model(Some(8));
    let row = served.row_bytes();
    let tokens = prompt(256);
    let len = tokens.len() as u64;
    // seat 0 publishes; seat 3 takes the same prompt and never leaves
    for slot in [0, 3] {
        served.prefill(slot, 0, &tokens, row).expect("a prompt");
    }
    let page = served.snapshot_store(0).expect("the store").page_bytes;
    assert!(page > 0, "a hybrid model keeps a page a handle");
    served
        .set_snapshot_budget(0, 2 * page)
        .expect("the snapshot budget");
    let share = share_of(0, 7, len);
    assert_eq!(served.publish_prefix(&share), Ok(1), "the handle published");

    // group 30's image of the handle, in its windows
    let size = served
        .export_prefix(&transfer_of(share, 0, 0), &mut [])
        .expect("the size query");
    assert!(size > 0, "the prefix exports");
    let mut windows = vec![0_u8; size as usize];
    for (index, window) in windows.chunks_mut(PREFIX_TRANSFER_WINDOW_BYTES).enumerate() {
        let read = transfer_of(share, (index * PREFIX_TRANSFER_WINDOW_BYTES) as u64, size);
        assert_eq!(served.export_prefix(&read, window), Ok(size));
    }

    // group 44's export of the same handle, over two segments in two regions
    let whole = size as usize;
    let first = (whole / 2 + 1000).min(whole - 1);
    let regions = [
        Region::register(&mut served, first),
        Region::register(&mut served, whole - first),
    ];
    let segments = [
        regions[0].segment(0, first),
        regions[1].segment(0, whole - first),
    ];
    served
        .enqueue_export_prefix(&transfer_of(share, 0, size), &segments, 11)
        .expect("the export enqueued");
    assert!(
        served.drop_prefix(&share).is_err(),
        "a handle being exported is held"
    );
    let answer = collect_landed(&mut served, 11, size);
    assert_eq!(
        (
            answer.kind,
            answer.image_bytes,
            answer.offset,
            answer.length
        ),
        (TRANSFER_KIND_EXPORT, size, 0, size)
    );
    let mut moved = regions[0].read(&mut served, 0, first);
    moved.extend(regions[1].read(&mut served, 0, whole - first));
    let differing = moved.iter().zip(&windows).position(|(a, b)| a != b);
    assert!(
        moved.len() == windows.len() && differing.is_none(),
        "the async image is group 30's from byte {differing:?}"
    );
    for region in regions {
        region.unregister(&mut served);
    }
    served.drop_prefix(&share).expect("the handle dropped");

    // the image imported asynchronously into a fresh seat
    let seat = served.acquire_seat().expect("a seat").seat;
    assert_ne!(seat, SeatAcquireRepr::NO_SEAT, "a seat");
    let regions = [
        Region::register(&mut served, first),
        Region::register(&mut served, whole - first),
    ];
    regions[0].write(&mut served, 0, &moved[..first]);
    regions[1].write(&mut served, 0, &moved[first..]);
    let segments = [
        regions[0].segment(0, first),
        regions[1].segment(0, whole - first),
    ];
    served
        .enqueue_import_prefix(&transfer_of(share_of(seat, 9, len), 0, size), &segments, 12)
        .expect("the import enqueued");
    assert!(
        served.release_seat(seat).is_err(),
        "an import-pending seat is not released"
    );
    let answer = collect_landed(&mut served, 12, size);
    assert_eq!(
        (answer.kind, answer.image_bytes, answer.positions),
        (TRANSFER_KIND_IMPORT, size, len),
        "the imported seat stands at the image's end"
    );
    for region in regions {
        region.unregister(&mut served);
    }

    let mut presence = [0_u8; 1];
    let token = 2024;
    let never_left = served
        .decode_batched(&[step(3, token, len)], &mut presence, row)
        .expect("the reference row");
    let imported = served
        .decode_batched(&[step(seat, token, len)], &mut presence, row)
        .expect("the imported seat's row");
    let exported = served
        .decode_batched(&[step(0, token, len)], &mut presence, row)
        .expect("the exporting seat's row");
    assert!(bits(&imported) == bits(&never_left), "alone");
    assert!(
        bits(&exported) == bits(&never_left),
        "the exporting seat is unchanged"
    );
    let mut presences = [0_u8; 3];
    let together = served
        .decode_batched(
            &[
                step(3, 77, len + 1),
                step(seat, 77, len + 1),
                step(0, 77, len + 1),
            ],
            &mut presences,
            3 * row,
        )
        .expect("a batch");
    let width = row / 4;
    assert!(
        bits(&together[width..2 * width]) == bits(&together[..width]),
        "the imported seat inside a batch"
    );
    assert!(
        bits(&together[2 * width..]) == bits(&together[..width]),
        "the exporting seat inside a batch"
    );
}

/// **A seat exported and imported in windows steps the rows of a seat that never left**, on the whole of the bench's
/// Qwen 3.8 27B MXFP4 with its pinned DFlash 2 drafter attached on card 0 of the process (pin it with
/// `CUDA_VISIBLE_DEVICES`): the drafter's target layers reach layer 61, so this test loads every layer. Seats 0 and 3
/// take the same 300-token prompt. Seat 0's whole context, with the drafter's section (`FLAG_WITH_DRAFTER`), exported
/// through group 44 into a registered region is group 43's synchronous image byte for byte. It is imported into a
/// freshly acquired seat in three windows, one in flight at a time: the chain spans three enqueues, the seat takes no
/// step between them, every window short of the end lands with no positions and the last lands the seat at 300. The
/// imported seat's re-export through group 44 is the same image; its next T=0 row is seat 3's bit for bit alone (as
/// is the exporting seat's), its drafter proposes seat 3's drafts (the section carried, not a drafter started afresh),
/// and its row inside a batch of the three seats is seat 3's.
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file and its DFlash 2 drafter"]
fn a_seat_exported_and_imported_in_windows_steps_the_rows_of_a_seat_that_never_left() {
    let drafter = {
        let dir = std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME"))
            .join(".cache/tentaforge/drafters/incoai-qwen3.8-27b-dflash2-fp8");
        let config = std::fs::read(dir.join("config.json")).expect("the drafter's config");
        let weights = std::fs::read(dir.join("model.safetensors")).expect("the drafter's weights");
        tenta_serving::dflash::DFlashImage::convert_dflash2(&config, &weights, 16)
            .expect("the drafter converts")
    };
    let (_card, mut served) = served_model(None);
    served
        .attach_drafter(
            &crate::plugin::model_load::DraftShape::DFlash(
                drafter.shape.clone(),
                tenta_execution_artifact::DFlashEncoding::Q8_0,
            ),
            &drafter.bytes,
        )
        .expect("the drafter attaches");
    drop(drafter);
    assert!(
        served.engine.dflash_context_bytes() > 0,
        "the engine carries a drafter context section"
    );
    let row = served.row_bytes();
    let tokens = prompt(300);
    let len = tokens.len() as u64;
    // seat 0 leaves; seat 3 takes the same prompt and never leaves
    for slot in [0, 3] {
        served.prefill(slot, 0, &tokens, row).expect("a prompt");
    }
    let flags = SeatImageRepr::FLAG_WITH_DRAFTER;
    let image = seat_image_synchronously(&mut served, 0, len, flags);
    let size = image.len() as u64;
    let moved = seat_image_asynchronously(&mut served, (0, len, flags), size, 21);
    let differing = moved.iter().zip(&image).position(|(a, b)| a != b);
    assert!(
        moved.len() == image.len() && differing.is_none(),
        "the async seat image is group 43's from byte {differing:?}"
    );

    // the image imported in windows into a fresh seat, one window in flight at a time
    let seat = served.acquire_seat().expect("a seat").seat;
    assert_ne!(seat, SeatAcquireRepr::NO_SEAT, "a seat");
    let whole = size as usize;
    let window = whole.div_ceil(3).next_multiple_of(PAGE);
    assert!(window < whole, "the import spans several windows");
    let region = Region::register(&mut served, whole);
    region.write(&mut served, 0, &moved);
    let (mut offset, mut ticket, mut enqueued) = (0, 22, 0);
    while offset < whole {
        let length = window.min(whole - offset);
        served
            .enqueue_import_seat(
                &seat_image(seat, len, offset as u64, size, flags),
                &[region.segment(offset, length)],
                ticket,
            )
            .expect("an import window enqueued");
        enqueued += 1;
        let answer = collect_landed(&mut served, ticket, length as u64);
        assert_eq!(
            (answer.kind, answer.offset, answer.length),
            (TRANSFER_KIND_IMPORT, offset as u64, length as u64)
        );
        offset += length;
        if offset < whole {
            assert_eq!(
                answer.positions, 0,
                "a window short of the end lands no positions"
            );
            let mut presence = [0_u8; 1];
            assert!(
                served
                    .decode_batched(&[step(seat, 2024, len)], &mut presence, row)
                    .is_err(),
                "a seat its chain holds takes no step between windows"
            );
        } else {
            assert_eq!(
                answer.positions, len,
                "the last window lands the seat at the image's end"
            );
        }
        ticket += 1;
    }
    assert!(enqueued > 1, "the chain spans several enqueues");
    region.unregister(&mut served);
    let again = seat_image_asynchronously(&mut served, (seat, len, flags), size, 31);
    assert!(again == image, "the imported seat exports the same image");

    let mut presence = [0_u8; 1];
    let token = 2024;
    let never_left = served
        .decode_batched(&[step(3, token, len)], &mut presence, row)
        .expect("the reference row");
    let imported = served
        .decode_batched(&[step(seat, token, len)], &mut presence, row)
        .expect("the imported seat's row");
    let exported = served
        .decode_batched(&[step(0, token, len)], &mut presence, row)
        .expect("the exporting seat's row");
    assert!(bits(&imported) == bits(&never_left), "alone");
    assert!(
        bits(&exported) == bits(&never_left),
        "the exporting seat is unchanged"
    );
    let mut reference = [0_u32; 16];
    let mut drafts = [0_u32; 16];
    let proposed = served
        .draft(3, 77, &mut reference)
        .expect("the reference drafts");
    assert!(proposed > 0, "the seat that never left drafts");
    assert_eq!(
        served.draft(seat, 77, &mut drafts),
        Ok(proposed),
        "the imported seat drafts as many"
    );
    assert_eq!(
        drafts, reference,
        "the imported seat's drafter carried its context"
    );
    let mut presences = [0_u8; 3];
    let together = served
        .decode_batched(
            &[
                step(3, 77, len + 1),
                step(seat, 77, len + 1),
                step(0, 77, len + 1),
            ],
            &mut presences,
            3 * row,
        )
        .expect("a batch");
    let width = row / 4;
    assert!(
        bits(&together[width..2 * width]) == bits(&together[..width]),
        "the imported seat inside a batch"
    );
    assert!(
        bits(&together[2 * width..]) == bits(&together[..width]),
        "the exporting seat inside a batch"
    );
}

/// **The bytes a second of `bytes` moved in `elapsed`, in GB/s.**
fn rate(bytes: usize, elapsed: Duration) -> f64 {
    bytes as f64 / elapsed.as_secs_f64() / 1e9
}

/// **Group 30's and group 43's synchronous words move a long seat at a measured rate and come back bit for bit**, on
/// the whole of the bench's Qwen 3.8 27B MXFP4 on card 0 of the process (pin it with `CUDA_VISIBLE_DEVICES`): the
/// permanent measure of the two words' export and import rates, in the plugin's 32 MiB windows. Seat 0 takes an
/// 8,192-token prompt and publishes it as a handle. Group 30's image of the handle is read twice (the second pass timed,
/// into host pages already touched, both the same bytes) and imported into a fresh seat (timed); group 43's image of seat 0 is read twice the same way and
/// imported into another fresh seat (timed). Both images' key/value parts are the bytes the engine's window copies read
/// (`export_blocks`, the park's road), group 43's image landed by the card straight into a registered region (the window
/// the host's sink lends, timed the same way) is the banks' byte for byte, each imported seat's group 43 image is seat
/// 0's byte for byte, and the next T=0 row of each is seat 0's. Each rate is printed as an `image-rate` line on stderr.
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
fn the_image_words_move_a_long_seat_at_a_measured_rate_bit_for_bit() {
    const POSITIONS: u32 = 8192;
    let card = crate::driver::Driver::load()
        .expect("the driver")
        .open(0)
        .expect("a card");
    let mut file = crate::loader::GgufFile::open(model_file()).expect("the model file");
    let shape = Engine::shape_of(&file).expect("a hybrid shape");
    // one block past the prompt, for the step after the import
    let seat_blocks = (POSITIONS / crate::engine::CUDA_POOL_BLOCK_POSITIONS) as usize + 1;
    let limits = EngineLimits {
        seats: 4,
        pool_blocks: 4 * seat_blocks,
        max_blocks: seat_blocks,
        max_rows: 256,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let engine = Engine::from_gguf(&card, &mut file, limits, None).expect("the engine");
    let mut served = ServedModel::new(engine, &shape, &limits).expect("served");
    let row = served.row_bytes();
    let tokens = prompt(POSITIONS);
    let len = tokens.len() as u64;
    served.prefill(0, 0, &tokens, row).expect("a prompt");
    let page = served.snapshot_store(0).expect("the store").page_bytes;
    served
        .set_snapshot_budget(0, 2 * page)
        .expect("the snapshot budget");
    let share = share_of(0, 7, len);
    assert_eq!(served.publish_prefix(&share), Ok(1), "the handle published");
    let line = |group: u32, way: &str, bytes: usize, elapsed: Duration| {
        eprintln!(
            "image-rate group={group} way={way} bytes={bytes} window={PREFIX_TRANSFER_WINDOW_BYTES} ms={:.1} gbps={:.2}",
            elapsed.as_secs_f64() * 1e3,
            rate(bytes, elapsed)
        );
    };

    // group 30: the handle's image read twice, the second pass timed, then imported into a fresh seat
    let size = served
        .export_prefix(&transfer_of(share, 0, 0), &mut [])
        .expect("the size query") as usize;
    let mut prefix = vec![0_u8; size];
    // the timed pass writes host pages already touched, as a tier's buffer is: no page fault is timed
    let mut again = vec![0xa5_u8; size];
    let mut elapsed = Duration::ZERO;
    for image in [&mut prefix, &mut again] {
        let started = Instant::now();
        assert_eq!(
            served.export_prefix(&transfer_of(share, 0, 0), &mut []),
            Ok(size as u64),
            "each pass begins with its query"
        );
        for (index, window) in image.chunks_mut(PREFIX_TRANSFER_WINDOW_BYTES).enumerate() {
            let read = transfer_of(
                share,
                (index * PREFIX_TRANSFER_WINDOW_BYTES) as u64,
                size as u64,
            );
            assert_eq!(served.export_prefix(&read, window), Ok(size as u64));
        }
        elapsed = started.elapsed();
    }
    assert!(
        again == prefix,
        "two passes of group 30's export are the same bytes"
    );
    line(30, "export", size, elapsed);
    // the key/value part, read by the window copies the engine parks with, is the image's from its 64-byte header on
    let blocks = served
        .seats()
        .blocks_of(
            0,
            (len / u64::from(crate::engine::CUDA_POOL_BLOCK_POSITIONS)) as usize,
        )
        .expect("seat 0's blocks");
    let mut kv = vec![0_u8; served.engine.kv_image_bytes(blocks.len()) as usize];
    served
        .engine
        .export_blocks(&blocks, 0, &mut kv)
        .expect("the window copies");
    assert!(
        prefix[64..64 + kv.len()] == kv[..],
        "group 30's key/value part is the window copies' bytes"
    );
    let by_prefix = served.acquire_seat().expect("a seat").seat;
    assert_ne!(by_prefix, SeatAcquireRepr::NO_SEAT, "a seat");
    let started = Instant::now();
    let mut landed = 0;
    for (index, window) in prefix.chunks(PREFIX_TRANSFER_WINDOW_BYTES).enumerate() {
        let write = transfer_of(
            share_of(by_prefix, 9, len),
            (index * PREFIX_TRANSFER_WINDOW_BYTES) as u64,
            size as u64,
        );
        landed = served
            .import_prefix(&write, window)
            .expect("an import window");
    }
    line(30, "import", size, started.elapsed());
    assert_eq!(landed, len, "the imported seat stands at the image's end");

    // group 43: seat 0's image read twice, the second pass timed, then imported into a fresh seat
    let size = served
        .export_seat(&seat_image(0, len, 0, 0, 0), &mut [])
        .expect("the seat image query") as usize;
    let mut image = vec![0_u8; size];
    let mut again = vec![0xa5_u8; size];
    for pass in [&mut image, &mut again] {
        let started = Instant::now();
        assert_eq!(
            served.export_seat(&seat_image(0, len, 0, 0, 0), &mut []),
            Ok(size as u64),
            "each pass begins with its query"
        );
        for (index, window) in pass.chunks_mut(PREFIX_TRANSFER_WINDOW_BYTES).enumerate() {
            let read = seat_image(
                0,
                len,
                (index * PREFIX_TRANSFER_WINDOW_BYTES) as u64,
                size as u64,
                0,
            );
            assert_eq!(served.export_seat(&read, window), Ok(size as u64));
        }
        elapsed = started.elapsed();
    }
    assert!(
        again == image,
        "two passes of group 43's export are the same bytes"
    );
    line(43, "export", size, elapsed);
    assert!(
        image[192..192 + kv.len()] == kv[..],
        "group 43's key/value part is the window copies' bytes"
    );
    // group 43's image landed by the card straight into a registered region, the window the host's sink lends (no
    // bank): the banks' bytes, read twice, the second pass timed
    let (lent_id, lent) = lent_region(&mut served, size);
    for _ in 0..2 {
        lent.fill(0xa5);
        let started = Instant::now();
        assert_eq!(
            served.export_seat(&seat_image(0, len, 0, 0, 0), &mut []),
            Ok(size as u64),
            "each pass begins with its query"
        );
        for (index, window) in lent[..size]
            .chunks_mut(PREFIX_TRANSFER_WINDOW_BYTES)
            .enumerate()
        {
            let read = seat_image(
                0,
                len,
                (index * PREFIX_TRANSFER_WINDOW_BYTES) as u64,
                size as u64,
                0,
            );
            assert_eq!(served.export_seat(&read, window), Ok(size as u64));
        }
        elapsed = started.elapsed();
    }
    let differing = lent[..size].iter().zip(&image).position(|(a, b)| a != b);
    assert!(
        differing.is_none(),
        "group 43's image landed in a region is the banks' from byte {differing:?}"
    );
    line(43, "export-landed", size, elapsed);
    served
        .unregister_region(lent_id)
        .expect("the region given back");
    let by_seat = served.acquire_seat().expect("a seat").seat;
    assert_ne!(by_seat, SeatAcquireRepr::NO_SEAT, "a seat");
    let started = Instant::now();
    let mut answer = None;
    for (index, window) in image.chunks(PREFIX_TRANSFER_WINDOW_BYTES).enumerate() {
        let write = seat_image(
            by_seat,
            len,
            (index * PREFIX_TRANSFER_WINDOW_BYTES) as u64,
            size as u64,
            0,
        );
        answer = Some(
            served
                .import_seat(&write, window)
                .expect("an import window"),
        );
    }
    line(43, "import", size, started.elapsed());
    assert_eq!(
        answer.map(|answer| answer.positions),
        Some(len),
        "the imported seat stands at the image's end"
    );

    // each imported seat exports seat 0's image and steps seat 0's row
    for seat in [by_prefix, by_seat] {
        assert_eq!(
            served.export_seat(&seat_image(seat, len, 0, 0, 0), &mut []),
            Ok(size as u64),
            "seat {seat}'s query"
        );
        let mut moved = vec![0_u8; size];
        for (index, window) in moved.chunks_mut(PREFIX_TRANSFER_WINDOW_BYTES).enumerate() {
            let read = seat_image(
                seat,
                len,
                (index * PREFIX_TRANSFER_WINDOW_BYTES) as u64,
                size as u64,
                0,
            );
            assert_eq!(served.export_seat(&read, window), Ok(size as u64));
        }
        let differing = moved.iter().zip(&image).position(|(a, b)| a != b);
        assert!(
            differing.is_none(),
            "seat {seat}'s image is seat 0's from byte {differing:?}"
        );
    }
    let mut presence = [0_u8; 1];
    let rows: Vec<Vec<u32>> = [by_prefix, by_seat, 0]
        .into_iter()
        .map(|seat| {
            bits(
                &served
                    .decode_batched(&[step(seat, 2024, len)], &mut presence, row)
                    .expect("a row"),
            )
        })
        .collect();
    assert!(
        rows[0] == rows[2],
        "the seat group 30 imported steps seat 0's row"
    );
    assert!(
        rows[1] == rows[2],
        "the seat group 43 imported steps seat 0's row"
    );
}
