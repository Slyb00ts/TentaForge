// =============================================================================
// File: vision_engine_tests.rs
// Description: The CPU vision tower's pure parts: the window admission (every refusal by name, the region's bound at its edge, the load's working set), the one row pool (first-fit ranges, reservations and their shortfalls, fragmentation, a window's plan and settlement, the host's flow order), the merge-group order and the position interpolation against the reference tower's, the rotary's sections, and the tanh GELU.
// Example: cargo test -p tenta-backend-cpu vision_engine
// =============================================================================

use super::*;
use tenta_device::plugin::repr::FEATURE_WINDOW_FLAG_IMAGE_PATCHES;

/// **The tower's `zeroed` writes every byte it makes** (the invariant the CPU's placement report rests on: what the ledger backs
/// is resident at once, so the report never falls below the live room through the backend's own holdings): 64 MiB
/// made raises the process's resident memory by at least 48 MiB.
///
/// **Mutation caught:** the helper answering a zeroed allocation the kernel has not faulted in.
#[test]
#[cfg(target_os = "linux")]
fn a_zeroed_tower_buffer_is_written_when_it_is_made() {
    const BYTES: u64 = 64 << 20;
    assert!(crate::placement::written_at_once(BYTES, || {
        zeroed((BYTES / 4) as usize).expect("a buffer")
    }));
}

/// The Qwen 3.8 tower's geometry.
fn qwen38() -> VisionShape {
    VisionShape {
        hidden: 1152,
        heads: 16,
        ffn: 4304,
        blocks: 27,
        patch_values: 768,
        position_side: 48,
        output: 5120,
        max_rows: 4096,
        epsilon: 1e-6,
        rope_theta: 10_000.0,
    }
}

/// A window of `w x h` patches of `bins` values under `flags`, its values zero.
fn window(flags: u32, bins: u32, w: u16, h: u16) -> (FeatureWindowInput<'static>, usize) {
    let values = usize::from(w) * usize::from(h) * bins as usize;
    let zeros: &'static [f32] = Vec::leak(vec![0.0; values]);
    (
        FeatureWindowInput {
            bins,
            frames: u32::from(w) * u32::from(h),
            values: zeros,
            flags,
            grid_width: w,
            grid_height: h,
        },
        values,
    )
}

fn admitted(
    (window, _): (FeatureWindowInput<'_>, usize),
    bound: usize,
    rows: usize,
) -> Result<usize, VisionRefusal> {
    admit_window(&window, &qwen38(), bound, rows)
}

fn refused_with(result: Result<usize, VisionRefusal>, name: &str) -> bool {
    matches!(result, Err(VisionRefusal::Invalid(why)) if why.contains(name))
}

/// **An image window adds a quarter of its patches as rows and appends up to the region's bound**:
/// 8 x 6 adds 12; after 8,180 rows it still fits, after 8,181 it is refused by name; two of the largest
/// windows, 128 x 128, are the whole region when the load's working set holds one.
///
/// **Mutation caught:** a bound checked with `>=`, rows counted as patches, the working set not
/// checked.
#[test]
fn an_image_window_adds_its_merged_rows_up_to_the_regions_bound() {
    let image = window(FEATURE_WINDOW_FLAG_IMAGE_PATCHES, 768, 8, 6);
    assert_eq!(admitted(image, 16_384, 0), Ok(12));
    assert_eq!(admitted(image, 16_384, 8180), Ok(12));
    assert!(matches!(
        admitted(image, 16_384, 8181),
        Err(VisionRefusal::RowsPastTheRegion(why)) if why.contains("image-rows-past-the-region")
    ));
    let largest = window(FEATURE_WINDOW_FLAG_IMAGE_PATCHES, 768, 128, 128);
    assert_eq!(admitted(largest, 16_384, 0), Ok(4096));
    assert_eq!(admitted(largest, 16_384, 4096), Ok(4096));
    assert!(refused_with(
        admitted(largest, 4096, 0),
        "image-window-past-the-working-set"
    ));
    assert_eq!(
        admitted(
            window(FEATURE_WINDOW_FLAG_IMAGE_PATCHES, 768, 64, 64),
            4096,
            0
        ),
        Ok(1024)
    );
}

/// **What the tower does not take is refused before any work**: a mel window, another patch
/// vector, an odd or empty side, a grid that does not multiply to the patches and a
/// buffer of another length.
#[test]
fn a_window_the_tower_does_not_take_is_refused() {
    let mel = vec![0.0_f32; 80 * 3000];
    assert!(refused_with(
        admit_window(
            &FeatureWindowInput::mel(80, 3000, &mel),
            &qwen38(),
            16_384,
            0
        ),
        "mel window"
    ));
    let image = |bins, w, h| window(FEATURE_WINDOW_FLAG_IMAGE_PATCHES, bins, w, h);
    assert!(refused_with(
        admitted(image(1024, 8, 6), 16_384, 0),
        "patch of 1024"
    ));
    // a side is as long as its patches allow
    for (w, h) in [(130, 2), (2, 130)] {
        assert_eq!(admitted(image(768, w, h), 16_384, 0), Ok(65), "{w} x {h}");
    }
    assert!(admitted(image(768, 130, 128), 16_384, 0).is_err());
    for (w, h) in [(7, 6), (8, 5), (0, 6)] {
        assert!(
            refused_with(admitted(image(768, w, h), 16_384, 0), "grid"),
            "{w} x {h}"
        );
    }
    let mut lying = image(768, 8, 6);
    lying.0.frames = 50;
    assert!(refused_with(admitted(lying, 16_384, 0), "grid"));
    let mut short = image(768, 8, 6);
    short.0.values = &short.0.values[1..];
    assert!(refused_with(admitted(short, 16_384, 0), "grid"));
}

/// **The merge-group order is the reference tower's** (and so `qwen-vl-patches` v1's): every patch
/// of 8 x 6 and 32 x 32 grids lands on the same grid cell.
#[test]
fn the_merge_order_is_the_reference_towers() {
    for (w, h) in [(8, 6), (32, 32), (2, 2), (128, 4)] {
        for index in 0..w * h {
            assert_eq!(
                merge_position(index, w),
                tenta_vision_tower::position::merge_group_position(index, w),
                "{w} x {h} patch {index}"
            );
        }
    }
}

/// **The interpolated position table is the reference tower's**, value for value after its one
/// rounding: aligned corners from a 5 x 5 table to grids smaller, larger and equal, and one row or
/// column wide.
#[test]
fn the_position_table_interpolates_as_the_reference_does() {
    let (side, hidden) = (5_usize, 3_usize);
    let table: Vec<f32> = (0..side * side * hidden)
        .map(|i| ((i * 37) % 23) as f32 / 7.0 - 1.5)
        .collect();
    for (w, h) in [(4, 4), (8, 6), (5, 5), (2, 12), (12, 2)] {
        let reference = tenta_vision_tower::position::interpolate_table(&table, side, hidden, w, h)
            .expect("the reference grid");
        let grid = PositionGrid::new(side, w, h);
        let mut row = vec![0.0_f32; hidden];
        for gy in 0..h {
            for gx in 0..w {
                grid.row(&table, hidden, gx, gy, &mut row);
                let at = (gy * w + gx) * hidden;
                for (o, value) in row.iter().enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        (reference[at + o] as f32).to_bits(),
                        "{w} x {h} cell ({gx}, {gy}) value {o}"
                    );
                }
            }
        }
    }
}

/// **The rotary turns the first half of the pairs by the grid row and the second by the column**,
/// each half from frequency one: at row 0 the row pairs stay, at column 0 the column pairs stay,
/// pair `j` couples channels `j` and `j + head/2`, and a quarter turn moves `x0` into `x1`.
#[test]
fn the_rotary_turns_rows_then_columns_in_two_sections() {
    let shape = VisionShape {
        hidden: 16,
        heads: 2,
        ..qwen38()
    };
    let rotary = Rotary::new(shape, 4, 4);
    let base: Vec<f32> = (0..8).map(|i| i as f32 + 1.0).collect();
    let mut head = base.clone();
    rotary.turn(&mut head, 0, 0);
    assert_eq!(head, base, "position (0, 0) turns nothing");
    let mut head = base.clone();
    rotary.turn(&mut head, 0, 3);
    // pairs 0 and 1 are (channel 0, 4) and (1, 5): the row section, untouched at row 0
    assert_eq!((head[0], head[4]), (base[0], base[4]));
    assert_eq!((head[1], head[5]), (base[1], base[5]));
    // pair 2 is the column section's first: frequency one, angle 3
    let (s, c) = 3.0_f64.sin_cos();
    let (x0, x1) = (f64::from(base[2]), f64::from(base[6]));
    assert!((f64::from(head[2]) - (x0 * c - x1 * s)).abs() < 1e-5);
    assert!((f64::from(head[6]) - (x0 * s + x1 * c)).abs() < 1e-5);
    let mut head = base.clone();
    rotary.turn(&mut head, 2, 0);
    assert_eq!(
        (head[2], head[6]),
        (base[2], base[6]),
        "column 0 turns nothing"
    );
    assert_ne!(head[0], base[0], "row 2 turns the row section");
}

/// The tanh GELU against its binary64 definition.
#[test]
fn gelu_is_the_tanh_form() {
    for x in [-6.0_f32, -2.5, -1.0, -0.1, 0.0, 0.3, 1.0, 2.0, 7.5] {
        let d = f64::from(x);
        let want =
            0.5 * d * (1.0 + (0.797_884_560_802_865_4 * d * (1.0 + 0.044_715 * d * d)).tanh());
        assert!(
            (f64::from(gelu(x)) - want).abs() <= 1e-6 * want.abs().max(1.0),
            "{x}"
        );
    }
}

/// **The working set is what the seal allocates**: the Qwen 3.8 tower's working buffers for 4,096
/// patches hold 4,096 x (3 x 1,152 + 16 heads x 80 padded channels + 4,304 + 4,352 banded) values,
/// a region holds at most 4,096 x 5,120 `f32` rows, the one pool two such regions and the one
/// working window the buffers and the staged rows of its largest window.
#[test]
fn the_store_charges_are_the_buffers() {
    let shape = qwen38();
    assert_eq!(shape.head_padded(), 80);
    // the band-major output pads the feed-forward's 4,304 rows to 68 bands of 64
    assert_eq!(
        shape.working_bytes(4096),
        4096 * (3 * 1152 + 16 * 80 + 4304 + 4352) * 4
    );
    let working = Working::new(&shape, 64).expect("a working set");
    let floats = working.x.len()
        + working.h.len()
        + working.wide.len()
        + working.banded.len()
        + working.keys.len()
        + working.values.len();
    assert_eq!(floats as u64 * 4, shape.working_bytes(64));
    assert_eq!(shape.region_bytes(), 4096 * 5120 * 4);
    assert_eq!(shape.max_patches(), 16_384);
    // the one pool (160 MiB) and the one working window of the whole block (917 MiB), whatever
    // the seats
    assert_eq!(shape.pool_rows(), 8192);
    assert_eq!(shape.pool_bytes(), 167_772_160);
    assert_eq!(shape.working_bytes(16_384), 877_658_112);
    assert_eq!(shape.window_bytes(16_384), 877_658_112 + 4096 * 5120 * 4);
    assert_eq!(
        shape.window_bytes(64),
        shape.working_bytes(64) + 16 * 5120 * 4
    );
    println!(
        "qwen38 tower: pool {} B, working window {} B (16,384 patches)",
        shape.pool_bytes(),
        shape.window_bytes(16_384)
    );
}

// ---- the one row pool ------------------------------------------------------------------------------

fn range(start: usize, len: usize) -> RowRange {
    RowRange { start, len }
}

/// **Ranges are carved first-fit and given back whole**: three ranges back to back, the middle one
/// freed leaves a hole the next range that fits takes (and one that does not fit goes past it); the
/// longest free run is answered; a full pool carves nothing; zero rows is no range.
///
/// **Mutation caught:** best-fit or last-fit in place of first-fit, a gap measured off by one, the
/// tail gap forgotten, a free of a range the allocator does not hold.
#[test]
fn ranges_are_carved_first_fit() {
    let mut pool = RowAllocator::new(100);
    assert_eq!(pool.carve(0), None);
    assert_eq!(pool.carve(30), Some(range(0, 30)));
    assert_eq!(pool.carve(20), Some(range(30, 20)));
    assert_eq!(pool.carve(25), Some(range(50, 25)));
    assert_eq!((pool.largest_free(), pool.free_rows()), (25, 25));
    pool.free(range(30, 20));
    assert_eq!((pool.largest_free(), pool.free_rows()), (25, 45));
    // a range that fits the hole takes it; one that does not goes to the tail
    assert_eq!(pool.carve(21), Some(range(75, 21)));
    assert_eq!(pool.carve(10), Some(range(30, 10)));
    assert_eq!(pool.largest_free(), 10);
    assert_eq!(pool.carve(11), None, "no run of 11");
    // a free of a range not held (another length) is nothing
    pool.free(range(30, 9));
    assert_eq!(pool.free_rows(), 14);
    assert_eq!(pool.carve(10), Some(range(40, 10)));
    assert_eq!(pool.carve(4), Some(range(96, 4)));
    assert_eq!((pool.largest_free(), pool.carve(1)), (0, None));
}

/// **A range grows where it stands only into free rows after it**, and is cut back in place.
#[test]
fn a_range_grows_where_it_stands() {
    let mut pool = RowAllocator::new(64);
    let a = pool.carve(8).expect("a");
    let b = pool.carve(8).expect("b");
    assert_eq!(pool.extend(a, 9), None, "b stands after a");
    let b = pool.extend(b, 48).expect("b to the end");
    assert_eq!(b, range(8, 48));
    assert_eq!(pool.extend(b, 57), None, "past the pool");
    pool.shrink(b, 4);
    assert_eq!(pool.largest_free(), 52);
    assert_eq!(pool.extend(range(8, 5), 6), None, "not the held length");
}

/// A tiny tower's geometry: rows 16 wide, a region of at most 32 rows, a pool of 64.
fn tiny() -> VisionShape {
    VisionShape {
        hidden: 16,
        heads: 1,
        ffn: 16,
        blocks: 1,
        patch_values: 16,
        position_side: 4,
        output: 16,
        max_rows: 32,
        epsilon: 1e-6,
        rope_theta: 10_000.0,
    }
}

/// An image window of `w x h` patches of the tiny tower's 16 values.
fn image(w: u16, h: u16) -> FeatureWindowInput<'static> {
    window(FEATURE_WINDOW_FLAG_IMAGE_PATCHES, 16, w, h).0
}

/// **`reserve_seat` carves exactly the rows asked now, or answers the shortfall**: a grant is the
/// seat's range; two maximal requests fill the pool and a third is answered `(wanted, longest free
/// run)` with nothing moved; a request larger than the pool is answered `(wanted, pool rows)`;
/// zero gives the range back; asking the same again moves nothing; the seats cost no bytes.
///
/// **Mutation caught:** a shortfall answered with the free total instead of the longest run, a
/// grant that leaves the range unset, zero that keeps the range, a request past the pool answered
/// as a fragmentation.
#[test]
fn a_reservation_is_the_seats_range_or_its_shortfall() {
    let shape = tiny();
    let mut store = VisionStore::new(&shape, 64).expect("a store");
    assert_eq!(store.allocator().rows(), 64);
    let mut seats: Vec<CpuVisionSeat> = (0..4).map(|_| CpuVisionSeat::default()).collect();
    assert_eq!(store.reserve(&mut seats[0], 32), None);
    assert_eq!(seats[0].range(), Some(range(0, 32)));
    assert_eq!(store.reserve(&mut seats[0], 32), None, "the same again");
    assert_eq!(seats[0].range(), Some(range(0, 32)));
    assert_eq!(store.reserve(&mut seats[1], 32), None);
    assert_eq!(
        store.reserve(&mut seats[2], 1),
        Some((1, 0)),
        "the pool is full"
    );
    assert_eq!(seats[2].range(), None);
    assert_eq!(
        store.reserve(&mut seats[2], 65),
        Some((65, 64)),
        "past the pool"
    );
    // fragmentation: 10 rows free in two runs of 5 cannot hold 6
    assert_eq!(store.reserve(&mut seats[0], 0), None);
    assert_eq!(seats[0].range(), None);
    assert_eq!(store.reserve(&mut seats[0], 5), None);
    assert_eq!(store.reserve(&mut seats[2], 22), None);
    assert_eq!(seats[2].range(), Some(range(5, 22)));
    assert_eq!(store.reserve(&mut seats[1], 0), None);
    assert_eq!(store.reserve(&mut seats[1], 32), None);
    assert_eq!(seats[1].range(), Some(range(27, 32)));
    assert_eq!(store.reserve(&mut seats[0], 0), None);
    assert_eq!(store.allocator().free_rows(), 10);
    assert_eq!(store.reserve(&mut seats[3], 6), Some((6, 5)));
    assert_eq!(seats[3].range(), None);
    assert_eq!(store.reserve(&mut seats[3], 5), None);
    assert_eq!(seats[3].range(), Some(range(0, 5)));
}

/// **The host's flow, in its order, on the pool's bookkeeping**: `drop_cross`, `reserve_seat(rows)`,
/// the windows planned in order land in place in the reserved range (no move, no carve), the
/// settlement adds their rows and grids, and `drop_cross` with `reserve_seat(0)` leaves the pool
/// whole. A window on a seat without the room carves a range of its own and moves the held rows;
/// with no range anywhere it is `BUSY` `tower-region-exhausted` and the seat is as it was; a window
/// that failed (not written) gives its carved range back.
///
/// **Mutation caught:** a reserved seat's window carving a new range, a plan that moves rows it does
/// not hold, a failed window keeping its range, a BUSY that changes the seat.
#[test]
fn the_hosts_flow_writes_in_place_and_gives_everything_back() {
    let shape = tiny();
    let mut store = VisionStore::new(&shape, 64).expect("a store");
    let mut seat = CpuVisionSeat::default();
    let (a, b) = (image(4, 4), image(8, 4)); // 4 and 8 rows
    store.release(&mut seat);
    assert_eq!(store.reserve(&mut seat, 12), None);
    let reserved = seat.range().expect("reserved");
    for (window, first) in [(&a, 0), (&b, 4)] {
        let plan = store.plan(&shape, &mut seat, window).expect("planned");
        assert_eq!(
            (plan.first, plan.destination, plan.moved, plan.carved),
            (first, reserved, None, false)
        );
        store.settle(
            &mut seat,
            plan,
            (window.grid_width, window.grid_height),
            true,
        );
    }
    assert_eq!(
        (seat.rows_held(), seat.windows()),
        (12, &[(4, 4), (8, 4)][..])
    );
    assert_eq!(seat.range(), Some(reserved));
    store.release(&mut seat);
    assert_eq!(store.reserve(&mut seat, 0), None);
    assert_eq!((store.allocator().free_rows(), seat.rows_held()), (64, 0));
    assert!(seat.windows().is_empty() && seat.range().is_none());

    // no reservation: the first window carves its own range, a second one too large for it grows
    // it in place (the rows after it are free)
    let plan = store.plan(&shape, &mut seat, &a).expect("planned");
    assert_eq!((plan.destination, plan.carved), (range(0, 4), true));
    store.settle(&mut seat, plan, (4, 4), true);
    let plan = store.plan(&shape, &mut seat, &b).expect("planned");
    assert_eq!(
        (plan.destination, plan.moved, plan.grown),
        (range(0, 12), None, Some(4))
    );
    // not written: the range is cut back
    store.settle(&mut seat, plan, (8, 4), false);
    assert_eq!((seat.range(), seat.rows_held()), (Some(range(0, 4)), 4));
    assert_eq!(store.allocator().free_rows(), 60);
    // another seat right after it: the next window moves the held rows to a new range
    let mut other = CpuVisionSeat::default();
    assert_eq!(store.reserve(&mut other, 8), None);
    assert_eq!(other.range(), Some(range(4, 8)));
    let plan = store.plan(&shape, &mut seat, &b).expect("planned");
    assert_eq!(
        (plan.first, plan.destination, plan.moved, plan.carved),
        (4, range(12, 12), Some(range(0, 4)), true)
    );
    store.settle(&mut seat, plan, (8, 4), true);
    assert_eq!((seat.range(), seat.rows_held()), (Some(range(12, 12)), 12));
    assert_eq!(store.allocator().free_rows(), 64 - 12 - 8);
    // a pool with no run for the window: BUSY by name, the seat as it was
    let mut third = CpuVisionSeat::default();
    assert_eq!(store.reserve(&mut third, 41), Some((41, 40)));
    assert_eq!(store.reserve(&mut third, 40), None);
    assert_eq!(third.range(), Some(range(24, 40)));
    let before = (seat.range(), seat.rows_held(), seat.windows().to_vec());
    let busy = store.plan(&shape, &mut seat, &a);
    assert!(
        matches!(&busy, Err(VisionRefusal::Busy(why)) if why.starts_with("tower-region-exhausted")),
        "{busy:?}"
    );
    assert_eq!(
        before,
        (seat.range(), seat.rows_held(), seat.windows().to_vec())
    );
    // a seat may take the whole pool; past it: INVALID by name, nothing carved
    for mut held in [seat, other, third] {
        store.release(&mut held);
    }
    let mut full = CpuVisionSeat::default();
    for _ in 0..8 {
        let plan = store.plan(&shape, &mut full, &b);
        match plan {
            Ok(plan) => store.settle(&mut full, plan, (8, 4), true),
            Err(error) => panic!("{error:?}"),
        }
    }
    assert!(matches!(
        store.plan(&shape, &mut full, &b),
        Err(VisionRefusal::RowsPastTheRegion(why)) if why.contains("image-rows-past-the-region")
    ));
    assert_eq!(full.range(), Some(range(0, 64)), "grown where it stands");
    assert_eq!(store.allocator().free_rows(), 0);
}

/// **A seat holding rows keeps them through `reserve_seat`**: its range grows only where it stands
/// (else the shortfall), and is cut back no further than its rows.
#[test]
fn a_reservation_never_moves_held_rows() {
    let shape = tiny();
    let mut store = VisionStore::new(&shape, 64).expect("a store");
    let (mut seat, mut next) = (CpuVisionSeat::default(), CpuVisionSeat::default());
    let plan = store
        .plan(&shape, &mut seat, &image(4, 4))
        .expect("planned");
    store.settle(&mut seat, plan, (4, 4), true);
    assert_eq!(store.reserve(&mut seat, 10), None);
    assert_eq!(seat.range(), Some(range(0, 10)));
    assert_eq!(store.reserve(&mut seat, 1), None, "cut back to its 4 rows");
    assert_eq!(seat.range(), Some(range(0, 4)));
    assert_eq!(store.reserve(&mut next, 4), None);
    assert_eq!(
        store.reserve(&mut seat, 6),
        Some((6, 56)),
        "next stands after it"
    );
    assert_eq!((seat.range(), seat.rows_held()), (Some(range(0, 4)), 4));
}

/// Prices the tower's product on its QKV and feed-forward planes (run by hand: `--release --ignored
/// --nocapture`).
#[test]
#[ignore = "a timing, run by hand in release"]
fn price_the_product() {
    let isa = Isa::detect();
    for (rows, columns) in [(3456_usize, 1152_usize), (4304, 1152), (1152, 4304)] {
        let plane: Vec<u8> = (0..rows * columns)
            .flat_map(|i| {
                (((i * 2_654_435_761) % 1000) as f32 / 1000.0)
                    .to_bits()
                    .to_le_bytes()[2..]
                    .to_vec()
            })
            .collect();
        for tokens in [48_usize, 1024] {
            let x: Vec<f32> = (0..tokens * columns)
                .map(|i| ((i * 40_503) % 1000) as f32 / 500.0 - 1.0)
                .collect();
            let mut out = vec![0.0_f32; tokens * banded(rows)];
            let mut lease = WorkerPool::global().lease_spanning(PARTICIPANTS);
            let weights = Product {
                stored: Stored::Bf16,
                plane: &plane,
                rows,
                columns,
                bias: &[],
                gelu: false,
            };
            product(&mut lease, isa, weights, &x, tokens, &mut out, None);
            let started = std::time::Instant::now();
            let repeats = 5;
            for _ in 0..repeats {
                product(&mut lease, isa, weights, &x, tokens, &mut out, None);
            }
            let seconds = started.elapsed().as_secs_f64() / f64::from(repeats);
            println!(
                "{rows}x{columns} tokens {tokens}: {:.2} ms, {:.1} GMAC/s ({} participants)",
                seconds * 1e3,
                (rows * columns * tokens) as f64 / seconds / 1e9,
                lease.participants()
            );
        }
    }
}

/// **Every instruction-set level answers the tower's product with the same bits** (owner rule of 2026-11-03: one path, one summation order): the scalar body,
/// the AVX2 body and the AVX-512 body (those the machine has) over a BF16 plane, ragged token counts and a bias, with and without the GELU.
///
/// **Mutation caught.** A vector level that fuses the multiply and the add: its last bits differ from the scalar body's two roundings.
#[test]
fn every_level_answers_the_towers_product_with_the_same_bits() {
    use tenta_cpu_simd::SimdLevel;
    let detected = Isa::detect();
    let levels: Vec<Isa> = [
        SimdLevel::Scalar,
        SimdLevel::Avx2,
        SimdLevel::Avx512,
        SimdLevel::Neon,
    ]
    .into_iter()
    .filter_map(|level| detected.restricted_to(level))
    .collect();
    assert!(!levels.is_empty());
    let (rows, columns) = (80_usize, 96_usize);
    let plane: Vec<u8> = (0..rows * columns)
        .flat_map(|i| {
            ((((i * 2_654_435_761) % 2000) as f32 / 1000.0 - 1.0)
                .to_bits()
                .to_le_bytes()[2..])
                .to_vec()
        })
        .collect();
    let bias: Vec<f32> = (0..rows).map(|i| (i % 7) as f32 / 9.0 - 0.3).collect();
    for tokens in [1_usize, 5, 17] {
        let x: Vec<f32> = (0..tokens * columns)
            .map(|i| ((i * 40_503) % 1000) as f32 / 333.0 - 1.5)
            .collect();
        for gelu in [false, true] {
            let mut answers: Vec<Vec<f32>> = Vec::new();
            for isa in &levels {
                let mut out = vec![0.0_f32; tokens * banded(rows)];
                let mut lease = WorkerPool::global().lease_spanning(PARTICIPANTS);
                let weights = Product {
                    stored: Stored::Bf16,
                    plane: &plane,
                    rows,
                    columns,
                    bias: &bias,
                    gelu,
                };
                product(&mut lease, *isa, weights, &x, tokens, &mut out, None);
                answers.push(out);
            }
            for other in &answers[1..] {
                assert!(
                    answers[0]
                        .iter()
                        .zip(other)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "tokens {tokens} gelu {gelu}"
                );
            }
            assert!(answers[0].iter().any(|v| *v != 0.0));
        }
    }
}
