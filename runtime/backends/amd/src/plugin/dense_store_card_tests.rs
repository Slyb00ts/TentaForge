// =============================================================================
// File: dense_store_card_tests.rs
// Description: A host key/value store under the dense engine's pool, on card 0 (ADR-0069 amendment of 2026-11-25, step 3): Bielik 7B's idle seat (and Gemma 4 E2B's, ADR-0016 amendment of 2026-12-02) gives its blocks to the store, is reused below what it holds, and answers the rows of a pool that spilled nothing.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib plugin::dense_store_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What the test holds** (decision 10 of the amendment: a cut and a fill move bytes and map
//! blocks; no kernel, order or split changes): the script of
//! [`super::rewinding_store_card_tests`] over the dense engine (`NativePrefillEngine`, every
//! model of which rewinds), whose pool is the shared one and asks the same words before a pass's
//! first row (`NativePrefillEngine::ready_rows`).
//!
//! Four seats of Bielik 7B on one card: seat 1 writes a prompt, decodes and goes idle with its
//! blocks; seats 2 and 3 write theirs. Seat 1 is then reused three times below what it holds: cut
//! by the host inside a block and stepped from there (the block fills back before the pass); then,
//! idle again and spilled again by seat 0's prompt, a prompt chunk at an earlier block boundary
//! with no truncation (the device cuts it to the chunk's base); and a step inside an earlier
//! block with no truncation. A promised seat's blocks fill back ahead of need while the card has
//! room, so the script reads where the blocks lie before it holds a count to them.
//!
//! It runs twice on fresh loads. The reference holds every block on the card (`P` of 4 GiB). The
//! streamed run is cut under `P` of 2 GiB, whose 767 blocks are fewer than the three prompts'
//! 939, with a host store below: seats 2 and 3 write only by what the idle seat 1 gives to the
//! store, and seat 0 by what every other seat gives. The dense pool backs its extents as its promises and mappings need them and is alone on
//! its card, so the card's room is `P`'s and no budget is held back by the test. Every row of the two runs is held equal bit for bit.

use super::async_card_tests::try_load_qwen_spanning;
use super::executor;
use super::rewinding_store_card_tests::{Waits, decode, tier, tokens_of, write};
use super::vision_card_tests::{Host, argmax};
use tenta_device::plugin::Status;
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::{
    PrecisionRoleRepr, RefusalReasonRepr, WorkspacePolicyRepr, precision_role as role,
};

/// The host store of the streamed run: room for far more than the script moves there.
const HOST_STORE_BYTES: u64 = 4 << 30;

/// `P` of the streamed run: 767 blocks of this model, fewer than three prompts hold.
const STREAMED_BUDGET: u64 = 2 << 30;

/// `P` of the reference: every block of the script on the card.
const RESIDENT_BUDGET: u64 = 4 << 30;

/// What lies below the card's pool in a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Below {
    /// Every block on the card (the reference).
    Nothing,
    /// A host store.
    Store,
    /// A smaller host store and a disk tier below it.
    Disk,
}

/// The host store above the disk tier: with the card's 767 blocks it holds every promise of the
/// wide script (about 1,020 blocks at most) and far fewer blocks than its seats hold (1,900).
const SHALLOW_STORE_BYTES: u64 = 1 << 30;

/// The disk tier below it: room for far more than the script sinks.
const DISK_STORE_BYTES: u64 = 8 << 30;

/// `P` of the wide script's reference: six seats' blocks on the card.
const WIDE_RESIDENT_BUDGET: u64 = 7 << 30;

/// **The seats that write a prompt and go idle beside seat 1 in the wide script** (the disk
/// tier's): their blocks are no promise's, so they sink where the card and the store are full.
const fn idle_writers(wide: bool) -> &'static [u32] {
    if wide { &[4, 5] } else { &[] }
}

const WINDOW: u64 = 8_192;

/// The dense engine's prompt pass.
const PASS: u64 = 256;

/// The positions of each seat's first prompt: 313 blocks.
const PROMPT: usize = 5_000;

/// A cache block's positions on this engine.
const BLOCK: usize = crate::kernels::chunk::KV_BLOCK_POSITIONS;

/// Where the host cuts seat 1 for its first reuse: inside block 62, no block boundary.
const HOST_CUT: usize = 1_000;

/// Where seat 1's second reuse writes a prompt chunk with no truncation: the start of block 31.
const CHUNK_BASE: usize = 31 * BLOCK;

/// Where seat 1's third reuse steps with no truncation: inside block 15.
const STEP_BASE: usize = 250;

/// The tokens the second reuse's chunks write from their base.
const TAIL: usize = 400;

/// The steps a reuse decodes.
const STEPS: usize = 24;

/// **The model a script runs**: Bielik 7B's file, or Gemma 4 E2B's (ADR-0016 amendment of 2026-12-02: kind 16 a
/// dense model like the others, the stores below its card the dense engine's roads).
#[derive(Clone, Copy, Debug)]
enum Model<'a> {
    Bielik(&'a std::path::Path),
    Gemma4,
}

impl Model<'_> {
    /// **A budget or a store of the script at this model's block** (the Bielik figures, which the script's block counts
    /// were written for, scaled by the bytes a block costs `P`): Bielik 7B's `P` of 2 GiB holds 767 blocks and Gemma 4
    /// E2B's (nine rows of 512 elements a position) holds 1,023 at 288 MiB, so its block costs 27/256 of Bielik's and
    /// the same `P` scaled by that holds the same blocks.
    const fn scaled(self, bytes: u64) -> u64 {
        match self {
            Self::Bielik(_) => bytes,
            Self::Gemma4 => bytes / 256 * 27,
        }
    }

    /// **The most blocks of seat 1 below the card after the second reuse's chunk and steps**, under the host store
    /// alone: Bielik's chunk is one pass wide enough for the card to hold its blocks, so none from the chunk's base
    /// leaves; Gemma 4's chunk of 400 tokens is two passes, and the second one's room road gives the seat's own oldest
    /// card blocks below the block it writes (`SeatPool::card_room_for`'s order), so the first pass's blocks may leave
    /// again, never a block at or past the second pass's base.
    const fn kept_below(self) -> usize {
        match self {
            Self::Bielik(_) => CHUNK_BASE / BLOCK,
            Self::Gemma4 => (CHUNK_BASE + crate::kernels::working::CHUNK_TOKENS) / BLOCK,
        }
    }

    /// **A host store of the script at this model's slot** (the Bielik figures scaled by the bytes a stored block
    /// holds): a store slot holds a block's rows alone, 9/64 of Bielik's for Gemma 4 E2B, so the store holds the same
    /// slots. (Scaled by the card's 27/256 instead, the shallow store holds 256 slots, fewer than one idle seat's 313
    /// blocks, and that seat's rise before its step never finds its slots.)
    const fn stored(self, bytes: u64) -> u64 {
        match self {
            Self::Bielik(_) => bytes,
            Self::Gemma4 => bytes / 64 * 9,
        }
    }

    /// The model's name in a line (never its file's path).
    const fn name(self) -> &'static str {
        match self {
            Self::Bielik(_) => "Bielik 7B",
            Self::Gemma4 => "Gemma 4 E2B",
        }
    }

    /// The model loaded through the words on `host`'s card, with its vocabulary.
    fn load(
        self,
        host: &mut Host,
        seats: u32,
    ) -> Result<(super::vision_card_tests::Resident, usize), super::async_card_tests::SealRefused>
    {
        match self {
            Self::Bielik(file) => try_load_qwen_spanning(host, file, seats, WINDOW, false, PASS)
                .map(|(text, vocabulary, _)| (text, vocabulary)),
            Self::Gemma4 => {
                super::host_tier_card_tests::gemma4_roads::load_gemma4(host, seats, WINDOW)
            }
        }
    }

    /// **The blocks a seat holds after the second reuse's chunk at `base` of `tokens`**: Bielik's dense pass is as
    /// wide as the next power of two of its tokens, so the chunk claims that many positions from its base; Gemma 4's
    /// program claims its tokens alone.
    const fn claimed(self, base: usize, tokens: usize) -> usize {
        match self {
            Self::Bielik(_) => (base + tokens.next_power_of_two()).div_ceil(BLOCK),
            Self::Gemma4 => (base + tokens).div_ceil(BLOCK),
        }
    }
}

/// What one run read and what its three reuses waited for.
struct Run {
    rows: Vec<Vec<f32>>,
    reuse: [Waits; 3],
}

/// `(seat's leading blocks in the disk tier, its blocks there)`; zeros with no tier.
fn deep(text: &super::vision_card_tests::Resident, seat: usize) -> (usize, usize) {
    (
        executor::deep_leading_for_a_test(text.model.0.raw, seat).expect("the card's pool"),
        executor::disk_tier_for_a_test(text.model.0.raw, seat)
            .expect("the card's pool")
            .2,
    )
}

/// **A budget or a store of the script under the cache it runs with**: half the bytes under the
/// FP8 cache (ADR-0050 amendment of 2026-11-27), whose block of a layer is 33,280 bytes where
/// half precision's is 65,536, so each run holds a few blocks fewer than its half-precision twin
/// and the script's counts stand.
const fn sized(bytes: u64, fp8: bool) -> u64 {
    if fp8 { bytes / 2 } else { bytes }
}

/// **One run of the script** (the module's doc): a run with anything `below` cuts the host store
/// (and the disk tier) under the smaller `P`; `wide` is the disk tier's script and its
/// reference's (six seats, two of them writing a prompt and going idle beside seat 1); `fp8`
/// requires the FP8 key and value cache of the plan.
fn script(model: Model<'_>, below: Below, wide: bool, fp8: bool) -> Run {
    let sized = |bytes: u64, fp8: bool| model.scaled(sized(bytes, fp8));
    let streamed = below != Below::Nothing;
    let seats: u32 = if wide { 6 } else { 4 };
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::kv_host_store_for_tests::set(match below {
        Below::Nothing => 0,
        Below::Store => model.stored(self::sized(HOST_STORE_BYTES, fp8)),
        Below::Disk => model.stored(self::sized(SHALLOW_STORE_BYTES, fp8)),
    });
    super::resident::kv_disk_store_for_tests::set(
        (below == Below::Disk).then_some((DISK_STORE_BYTES, false)),
    );
    let mut host = Host::open();
    if below == Below::Disk {
        // the build directory: a real disk under the checkout, and the tier's file has no name
        host.disk_directory =
            Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target"));
    }
    // (a plan's roles ascend: the cache's before the pool's accounting)
    let mut plan = Vec::new();
    if fp8 {
        plan.extend([role::KV_CACHE_KEY, role::KV_CACHE_VALUE].map(|cache| {
            PrecisionRoleRepr::request(
                cache,
                PrecisionRoleRepr::REQUIRED,
                tenta_core_types::encoding_code::PLAN_FP8_E4M3,
                [0; 4],
            )
        }));
    }
    plan.push(PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    ));
    host.plan = Some(plan);
    host.pool = Some((
        WorkspacePolicyRepr::POOL_ONE_BUDGET,
        sized(
            if streamed {
                STREAMED_BUDGET
            } else if wide {
                WIDE_RESIDENT_BUDGET
            } else {
                RESIDENT_BUDGET
            },
            fp8,
        ),
    ));
    let loaded = model.load(&mut host, seats);
    super::resident::kv_host_store_for_tests::set(0);
    super::resident::kv_disk_store_for_tests::set(None);
    let (text, vocabulary) = match loaded {
        Ok(loaded) => loaded,
        Err((refusal, detail)) => panic!("sealed: {refusal:?}: {detail}"),
    };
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
    let cards = executor::host_tier_for_a_test(text.model.0.raw, 1).expect("the card's pool");
    assert_eq!(
        cards[0].0.is_some(),
        streamed,
        "the dense pool cuts the host store it was granted, and none unasked: {:?}",
        cards[0].0
    );
    let card_blocks = executor::card_free_blocks_for_a_test(text.model.0.raw)[0];
    eprintln!(
        "dense store ({below:?}): the card's free blocks {card_blocks}, store {:?}, the tier's \
         (slots, free, seat 1's, shifted) {:?}",
        cards[0].0,
        executor::disk_tier_for_a_test(text.model.0.raw, 1).expect("the card's pool")
    );
    assert_eq!(
        executor::disk_tier_for_a_test(text.model.0.raw, 1)
            .expect("the card's pool")
            .0
            > 0,
        below == Below::Disk,
        "the dense pool cuts the disk tier it was granted, and none unasked"
    );
    if streamed {
        assert!(
            card_blocks < 3 * PROMPT.div_ceil(BLOCK),
            "the card holds fewer blocks than the three prompts: {card_blocks}"
        );
    }
    let promise = |host: &mut Host, slot: u32, positions: usize| {
        let seat = host.seat(&text, slot);
        let reservation = host
            .adapter
            .reserve_seat(&seat, positions as u64)
            .expect("the promise");
        assert_eq!(reservation.granted, 1, "the pool promises {positions}");
    };
    let mut rows = Vec::new();
    let mut counted = Waits::default();
    // seat 1: a prompt, a few steps, then idle with its blocks (no promise)
    host.fresh_seat(&text, 1, (PROMPT + 64) as u64);
    let first = tokens_of(1, PROMPT);
    let row = write(&mut host, &text, 1, 0, &first, vocabulary, &mut counted);
    let next = argmax(&row);
    rows.push(row);
    rows.extend(decode(
        &mut host,
        &text,
        1,
        (next, PROMPT),
        8,
        vocabulary,
        &mut counted,
    ));
    host.adapter
        .reserve_seat(&host.seat(&text, 1), 0)
        .expect("the promise released");
    // the wide script's two idle seats: a prompt each, then no promise
    for &slot in idle_writers(wide) {
        host.fresh_seat(&text, slot, (PROMPT + 64) as u64);
        let prompt = tokens_of(slot as usize, PROMPT);
        rows.push(write(
            &mut host,
            &text,
            slot,
            0,
            &prompt,
            vocabulary,
            &mut counted,
        ));
        host.adapter
            .reserve_seat(&host.seat(&text, slot), 0)
            .expect("the promise released");
    }
    // the seats beside it write theirs: past the card's blocks only by what seat 1 gives
    for slot in [2_u32, 3] {
        host.fresh_seat(&text, slot, (PROMPT + 64) as u64);
        let prompt = tokens_of(slot as usize, PROMPT);
        rows.push(write(
            &mut host,
            &text,
            slot,
            0,
            &prompt,
            vocabulary,
            &mut counted,
        ));
    }
    let (leading, in_store, blocks) = tier(&text, 1);
    let sunk = deep(&text, 1);
    eprintln!(
        "dense store ({below:?}): seat 1 idle holds {blocks} blocks, {in_store} below the card \
         ({leading} leading), {} in the disk tier ({} leading); waits so far {counted:?}",
        sunk.1, sunk.0
    );
    if below == Below::Disk {
        assert!(
            sunk.0 > HOST_CUT / BLOCK,
            "the idle seat's oldest blocks sank to the tier, past the block the host cuts \
             inside: {sunk:?}, block {}",
            HOST_CUT / BLOCK
        );
    } else {
        assert_eq!(sunk, (0, 0), "no tier, nothing sunk");
    }
    if streamed {
        assert!(
            leading > HOST_CUT / BLOCK && leading == in_store,
            "the idle seat's oldest blocks left for the store, past the block the host cuts \
             inside: {leading} leading of {in_store} below the card, block {}",
            HOST_CUT / BLOCK
        );
        assert_eq!(counted.fills, 0, "nothing fills before a seat is reused");
    } else {
        assert_eq!(in_store, 0, "a pool with no store spills nothing");
    }
    // 1. the host cuts seat 1 inside block 62 and steps from there
    let mut reuse = [Waits::default(); 3];
    host.adapter
        .truncate_seat(&host.seat(&text, 1), HOST_CUT as u64)
        .expect("the host's cut");
    promise(&mut host, 1, HOST_CUT + STEPS + 64);
    rows.extend(decode(
        &mut host,
        &text,
        1,
        (911, HOST_CUT),
        STEPS,
        vocabulary,
        &mut reuse[0],
    ));
    let (leading, in_store, blocks) = tier(&text, 1);
    eprintln!(
        "dense store ({below:?}): after the host's cut at {HOST_CUT} seat 1 holds {blocks} \
         blocks, {in_store} below the card ({leading} leading), {:?} in the disk tier; waits {:?}",
        deep(&text, 1),
        reuse[0]
    );
    assert_eq!(
        deep(&text, 1).1,
        0,
        "no block of a seat that stepped stays in the disk tier"
    );
    assert_eq!(blocks, (HOST_CUT + STEPS).div_ceil(BLOCK));
    if streamed {
        assert!(
            reuse[0].fills > 0,
            "the block the host's cut ends inside filled back before the pass: {:?}",
            reuse[0]
        );
        // (the seat is promised again, so the fill ahead brings its blocks below the cut back
        // as the card has room: at most they all stay in the store)
        assert!(
            leading == in_store && in_store <= HOST_CUT / BLOCK,
            "every block from the one the steps began inside is the card's: {leading} leading \
             of {in_store} below the card, block {}",
            HOST_CUT / BLOCK
        );
    }
    // seat 1 goes idle again and seat 0 writes a prompt: the card has no room for it beside the
    // others, so seat 1's blocks below its keep tail leave for the store again
    host.adapter
        .reserve_seat(&host.seat(&text, 1), 0)
        .expect("the promise released");
    host.fresh_seat(&text, 0, (PROMPT + 64) as u64);
    let prompt = tokens_of(7, PROMPT);
    rows.push(write(
        &mut host,
        &text,
        0,
        0,
        &prompt,
        vocabulary,
        &mut counted,
    ));
    let (leading, in_store, blocks) = tier(&text, 1);
    eprintln!(
        "dense store ({below:?}): seat 1 idle again holds {blocks} blocks, {in_store} \
         below the card ({leading} leading)"
    );
    if streamed {
        assert!(
            leading > CHUNK_BASE / BLOCK && leading == in_store,
            "the idle seat's blocks left for the store again, past the block the chunk begins \
             at: {leading} leading of {in_store} below the card, block {}",
            CHUNK_BASE / BLOCK
        );
    }
    // 2. a prompt chunk at the start of block 31, with no truncation: the device cuts
    promise(&mut host, 1, CHUNK_BASE + TAIL + STEPS + 64);
    let tail = tokens_of(11, TAIL);
    let row = write(
        &mut host,
        &text,
        1,
        CHUNK_BASE,
        &tail,
        vocabulary,
        &mut reuse[1],
    );
    let (_, _, cut_to) = tier(&text, 1);
    if streamed {
        // (Bielik's dense pass is as wide as the next power of two of its tokens, so the chunk
        // claims 512 positions from its base: 63 blocks, where the seat held 64 before the cut)
        assert_eq!(
            cut_to,
            model.claimed(CHUNK_BASE, TAIL),
            "the device cut the seat to the chunk's base before the pass (its blocks from there \
             lay in the store): it holds the blocks below the base and the pass's"
        );
    }
    let next = argmax(&row);
    rows.push(row);
    rows.extend(decode(
        &mut host,
        &text,
        1,
        (next, CHUNK_BASE + TAIL),
        STEPS,
        vocabulary,
        &mut reuse[1],
    ));
    let (leading, in_store, blocks) = tier(&text, 1);
    eprintln!(
        "dense store ({below:?}): after the chunk at {CHUNK_BASE} seat 1 holds \
         {blocks} blocks, {in_store} below the card ({leading} leading); waits {:?}",
        reuse[1]
    );
    if streamed {
        // (under the disk tier the card and the store are full of promised blocks, so the seat's
        // own blocks behind its keep tail leave again ahead of need while it decodes: there the
        // cut is read from `cut_to` above and the blocks below the card are its oldest)
        assert!(
            leading == in_store && (below == Below::Disk || in_store <= model.kept_below()),
            "the blocks from the chunk's base were cut and written on the card: {leading} \
             leading of {in_store} below the card, block {}",
            CHUNK_BASE / BLOCK
        );
    }
    // 3. a step inside block 15, with no truncation: the device cuts and the block fills back
    // where it still lies in the store
    let below_before = tier(&text, 1).0;
    rows.extend(decode(
        &mut host,
        &text,
        1,
        (922, STEP_BASE),
        STEPS,
        vocabulary,
        &mut reuse[2],
    ));
    let (leading, in_store, blocks) = tier(&text, 1);
    eprintln!(
        "dense store ({below:?}): after the step at {STEP_BASE} seat 1 holds {blocks} \
         blocks, {in_store} below the card ({leading} leading); waits {:?}",
        reuse[2]
    );
    if streamed {
        assert!(
            reuse[2].fills > 0 || below_before <= STEP_BASE / BLOCK,
            "the block the step began inside lay in the store ({below_before} leading) and \
             filled back before the pass: {:?}",
            reuse[2]
        );
        // (a seat whose blocks all filled back is cut by no word: it keeps the blocks past its
        // steps, as on a pool that spilled nothing)
        assert!(
            leading == in_store && in_store <= STEP_BASE / BLOCK,
            "every block from the one the steps began inside is the card's: {leading} leading \
             of {in_store} below the card, {blocks} blocks"
        );
        assert_eq!(
            deep(&text, 1).1,
            0,
            "no block of a seat that stepped stays in the disk tier"
        );
    }
    // the seats beside it still answer over what they hold (the wide script's idle seats rise
    // from the tier first)
    let sunk_idle: usize = idle_writers(wide)
        .iter()
        .map(|&slot| deep(&text, slot as usize).1)
        .sum();
    if below == Below::Disk {
        eprintln!("dense store ({below:?}): the idle seats hold {sunk_idle} blocks in the tier");
        assert!(sunk_idle > 0, "the idle seats' blocks sank to the tier");
    }
    for &slot in [0_u32, 2, 3].iter().chain(idle_writers(wide)) {
        rows.extend(decode(
            &mut host,
            &text,
            slot,
            (700 + slot, PROMPT),
            4,
            vocabulary,
            &mut counted,
        ));
    }
    if !streamed {
        assert_eq!(
            (counted, reuse),
            (Waits::default(), [Waits::default(); 3]),
            "a pool with no store waits for nothing"
        );
    }
    drop(host);
    executor::reset();
    Run { rows, reuse }
}

/// **A dense seat reused at a base inside a spilled block and stepped below what it holds answers
/// the rows of a pool that spilled nothing** (ADR-0069 amendment of 2026-11-25, step 3, decision
/// 10).
///
/// **Mutation (run on the card, 2026-11-25).** Return from `NativePrefillEngine::ready_rows`
/// before it asks the word and the room (`room_for_pass`): seats 2 and 3 still write, waiting on
/// `pool_room_short` for what the spills ahead of need free, and the first reuse counts no fill
/// (its pass wrote a block in the store in place), where the test fails.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); card 0 under its lock"]
fn a_dense_seat_reused_inside_a_spilled_block_answers_the_resident_rows() {
    let file = std::path::PathBuf::from(
        std::env::var("TENTA_DENSE")
            .unwrap_or_else(|_| tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").to_owned()),
    );
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    compare(Below::Store, false, false, &file);
}

/// **The same script over the dense engine's FP8 cache** (ADR-0050 amendment of 2026-11-27): a
/// spill and a fill move each stream's blocks of its own bytes (16,896 of scaled key codes,
/// 16,384 of value codes), so the rows of the run that spilled are the rows of the run that held
/// every block on the card, bit for bit. Both runs hold the FP8 cache: its rows are not half
/// precision's.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); card 0 under its lock"]
fn a_dense_fp8_seat_reused_inside_a_spilled_block_answers_the_resident_rows() {
    let file = std::path::PathBuf::from(
        std::env::var("TENTA_DENSE")
            .unwrap_or_else(|_| tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").to_owned()),
    );
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    compare(Below::Store, false, true, &file);
}

/// **And over a disk tier below a smaller host store**, the FP8 cache's blocks sunk and risen.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); card 0 under its lock"]
fn a_dense_fp8_seat_reused_inside_a_sunk_block_answers_the_resident_rows() {
    let file = std::path::PathBuf::from(
        std::env::var("TENTA_DENSE")
            .unwrap_or_else(|_| tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").to_owned()),
    );
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    compare(Below::Disk, true, true, &file);
}

/// `P` a rank of the group's streamed run: fewer blocks than the script's three prompts hold.
const GROUP_STREAMED_BUDGET: u64 = 1 << 30;

/// `P` a rank of the group's reference: every block of the script on the card.
const GROUP_RESIDENT_BUDGET: u64 = 4 << 30;

/// The whole group's host store in its streamed run (the plan's bytes, divided by the ranks).
const GROUP_STORE_BYTES: u64 = 4 << 30;

/// **One run of the group's script**: Bielik 7B as a tensor group over the pair, four seats. Seat
/// 1 writes a prompt, decodes and goes idle; seats 2 and 3 write theirs (past the card only by
/// what seat 1 gives the store, inside their words); then seat 1 is reused three times below
/// what it holds: cut by the host inside a block and stepped, a prompt chunk at an earlier block
/// boundary with no truncation after seat 0's prompt took its blocks again, and a step inside an
/// earlier block with no truncation. A rank fills nothing ahead of need, so every block below a
/// reuse's base stays in the store and only the block the base lies inside comes back, inside
/// the word. Answers every row read.
fn group_script(streamed: bool, file: &std::path::Path) -> Vec<Vec<f32>> {
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::kv_host_store_for_tests::set(if streamed { GROUP_STORE_BYTES } else { 0 });
    let mut host = Host::open_pair();
    host.plan = Some(vec![PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    )]);
    host.pool = Some((
        WorkspacePolicyRepr::POOL_ONE_BUDGET,
        if streamed {
            GROUP_STREAMED_BUDGET
        } else {
            GROUP_RESIDENT_BUDGET
        },
    ));
    let loaded = try_load_qwen_spanning(&mut host, file, 4, WINDOW, true, PASS);
    super::resident::kv_host_store_for_tests::set(0);
    let (text, vocabulary, _) = match loaded {
        Ok(loaded) => loaded,
        Err((refusal, detail)) => panic!("sealed: {refusal:?}: {detail}"),
    };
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
    let cards = executor::host_tier_for_a_test(text.model.0.raw, 1).expect("the cards' pools");
    assert_eq!(cards.len(), 2, "a rank a card");
    let stores: Vec<Option<usize>> = cards
        .iter()
        .map(|(store, ..)| store.map(|(_, slots, ..)| slots))
        .collect();
    let card_blocks = executor::card_free_blocks_for_a_test(text.model.0.raw);
    eprintln!(
        "dense group (streamed={streamed}): free card blocks by rank {card_blocks:?}, store \
         slots by rank {stores:?}"
    );
    assert!(
        stores.iter().all(|slots| slots.is_some() == streamed) && stores[0] == stores[1],
        "every rank cuts the one store the group was granted, and none unasked: {stores:?}"
    );
    if streamed {
        assert!(
            card_blocks
                .iter()
                .all(|&blocks| blocks < 3 * PROMPT.div_ceil(BLOCK)),
            "a rank's card holds fewer blocks than the three prompts: {card_blocks:?}"
        );
    }
    // both ranks hold a seat's blocks alike: the same count below the card, the same leading
    let tiers = |text: &super::vision_card_tests::Resident, seat: usize| {
        let cards = executor::host_tier_for_a_test(text.model.0.raw, seat).expect("the pools");
        assert_eq!(
            cards[0].1, cards[1].1,
            "the ranks moved seat {seat}'s blocks alike"
        );
        cards[0].1
    };
    let promise = |host: &mut Host, slot: u32, positions: usize| {
        let seat = host.seat(&text, slot);
        let reservation = host
            .adapter
            .reserve_seat(&seat, positions as u64)
            .expect("the promise");
        assert_eq!(reservation.granted, 1, "the pool promises {positions}");
    };
    let mut rows = Vec::new();
    let mut counted = Waits::default();
    host.fresh_seat(&text, 1, (PROMPT + 64) as u64);
    let row = write(
        &mut host,
        &text,
        1,
        0,
        &tokens_of(1, PROMPT),
        vocabulary,
        &mut counted,
    );
    let next = argmax(&row);
    rows.push(row);
    rows.extend(decode(
        &mut host,
        &text,
        1,
        (next, PROMPT),
        8,
        vocabulary,
        &mut counted,
    ));
    host.adapter
        .reserve_seat(&host.seat(&text, 1), 0)
        .expect("the promise released");
    for slot in [2_u32, 3] {
        host.fresh_seat(&text, slot, (PROMPT + 64) as u64);
        rows.push(write(
            &mut host,
            &text,
            slot,
            0,
            &tokens_of(slot as usize, PROMPT),
            vocabulary,
            &mut counted,
        ));
    }
    let (leading, in_store, blocks) = tiers(&text, 1);
    eprintln!(
        "dense group (streamed={streamed}): seat 1 idle holds {blocks} blocks, {in_store} below \
         the card ({leading} leading); waits {counted:?}"
    );
    if streamed {
        assert!(
            leading > HOST_CUT / BLOCK && leading == in_store,
            "the idle seat's oldest blocks left for the store past the block the host cuts \
             inside: {leading} leading of {in_store}"
        );
    } else {
        assert_eq!(in_store, 0, "a pool with no store spills nothing");
    }
    // 1. the host cuts seat 1 inside block 62 and steps from there
    host.adapter
        .truncate_seat(&host.seat(&text, 1), HOST_CUT as u64)
        .expect("the host's cut");
    promise(&mut host, 1, HOST_CUT + STEPS + 64);
    rows.extend(decode(
        &mut host,
        &text,
        1,
        (911, HOST_CUT),
        STEPS,
        vocabulary,
        &mut counted,
    ));
    let (leading, in_store, blocks) = tiers(&text, 1);
    eprintln!(
        "dense group (streamed={streamed}): after the host's cut at {HOST_CUT} seat 1 holds \
         {blocks} blocks, {in_store} below the card ({leading} leading)"
    );
    assert_eq!(blocks, (HOST_CUT + STEPS).div_ceil(BLOCK));
    if streamed {
        assert_eq!(
            (leading, in_store),
            (HOST_CUT / BLOCK, HOST_CUT / BLOCK),
            "the block the cut ends inside filled back inside the word, the blocks below it stay"
        );
    }
    // seat 1 idle again, seat 0's prompt takes its blocks below the keep tail again
    host.adapter
        .reserve_seat(&host.seat(&text, 1), 0)
        .expect("the promise released");
    host.fresh_seat(&text, 0, (PROMPT + 64) as u64);
    rows.push(write(
        &mut host,
        &text,
        0,
        0,
        &tokens_of(0, PROMPT),
        vocabulary,
        &mut counted,
    ));
    let (leading, in_store, _) = tiers(&text, 1);
    if streamed {
        assert!(
            leading > CHUNK_BASE / BLOCK && leading == in_store,
            "seat 1's blocks left again past the chunk's base: {leading} leading of {in_store}"
        );
    }
    // 2. a prompt chunk at the start of block 31, no truncation: the device cuts to its base
    promise(&mut host, 1, CHUNK_BASE + TAIL + STEPS + 64);
    let row = write(
        &mut host,
        &text,
        1,
        CHUNK_BASE,
        &tokens_of(5, TAIL),
        vocabulary,
        &mut counted,
    );
    let next = argmax(&row);
    rows.push(row);
    rows.extend(decode(
        &mut host,
        &text,
        1,
        (next, CHUNK_BASE + TAIL),
        STEPS,
        vocabulary,
        &mut counted,
    ));
    let (leading, in_store, blocks) = tiers(&text, 1);
    eprintln!(
        "dense group (streamed={streamed}): after the chunk at {CHUNK_BASE} seat 1 holds \
         {blocks} blocks, {in_store} below the card ({leading} leading)"
    );
    // (a pool that spilled nothing is not cut by the device: its blocks past the chunk stay)
    // (a dense pass is as wide as the next power of two of its tokens, so the chunk claimed 512
    // positions from its base)
    if streamed {
        assert_eq!(
            blocks,
            (CHUNK_BASE + TAIL.next_power_of_two()).div_ceil(BLOCK)
        );
        assert_eq!(
            (leading, in_store),
            (CHUNK_BASE / BLOCK, CHUNK_BASE / BLOCK),
            "every block from the chunk's base is the card's, the blocks below it stay"
        );
    }
    // 3. a step inside block 15, no truncation: the device cuts and fills inside the word
    rows.extend(decode(
        &mut host,
        &text,
        1,
        (733, STEP_BASE),
        STEPS,
        vocabulary,
        &mut counted,
    ));
    let (leading, in_store, blocks) = tiers(&text, 1);
    eprintln!(
        "dense group (streamed={streamed}): after the step at {STEP_BASE} seat 1 holds {blocks} \
         blocks, {in_store} below the card ({leading} leading); waits {counted:?}"
    );
    if streamed {
        assert_eq!(blocks, (STEP_BASE + STEPS).div_ceil(BLOCK));
        assert_eq!(
            (leading, in_store),
            (STEP_BASE / BLOCK, STEP_BASE / BLOCK),
            "the block the step begins inside filled back inside the word"
        );
        assert_eq!(
            counted.fills, 0,
            "a rank's fill is made inside the word: no step waits for a transfer"
        );
    }
    assert!(
        rows.iter().flatten().all(|value| value.is_finite()),
        "finite rows"
    );
    drop(host);
    executor::reset();
    rows
}

/// **A seat of a dense tensor group reused inside a spilled block answers the rows of a group
/// that spilled nothing** (ADR-0069 amendment of 2026-11-25, its note of 2026-11-26): Bielik 7B
/// over the pair, every rank with its share of one host store, the spills and the fills of the
/// blocks the reuses begin inside made inside the words, both ranks alike. Every row of the two
/// runs is held equal bit for bit.
///
/// **Mutation (run on the cards, 2026-11-26).** The shared word answering ready without its
/// copy (`fill_for_write_in_the_word`): the rows after the first reuse differ.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); both cards under their locks"]
fn a_dense_group_seat_reused_inside_a_spilled_block_answers_the_resident_rows() {
    let file = std::path::PathBuf::from(
        std::env::var("TENTA_DENSE")
            .unwrap_or_else(|_| tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").to_owned()),
    );
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    let resident = group_script(false, &file);
    let streamed = group_script(true, &file);
    assert_eq!(resident.len(), streamed.len());
    let differing: Vec<usize> = (0..resident.len())
        .filter(|&row| {
            resident[row]
                .iter()
                .zip(&streamed[row])
                .any(|(a, b)| a.to_bits() != b.to_bits())
        })
        .collect();
    println!(
        "dense group: {} rows, differing between the resident and the streamed run: {differing:?}",
        resident.len()
    );
    assert!(
        differing.is_empty(),
        "the streamed group answers the resident group's rows"
    );
}

/// The group's host store in the full-pool test: three store chunks a rank (383 slots each).
const GROUP_SMALL_STORE_BYTES: u64 = 2 * 3 * 167_772_160;

/// **A dense group's step that finds the card and the store both full is the group's ordinary
/// `BUSY`, and the group serves on** (ADR-0069 amendment of 2026-11-25, its note of 2026-11-26:
/// the dense ranks rehearse a pass's room before they meet, `rehearse_dense_cards`). Bielik 7B
/// over the pair with a small store; seat 1 writes a prompt and goes idle, seats 2 and 3 write
/// theirs, the host cuts seat 1 inside a block that left for the store, and seat 0 writes until
/// no block of the card or the store is free on either rank, every block of seat 1 in the
/// store. A step of seat 1 inside its last block needs that block on the card: the fill has no
/// card block and the spill it would make has no store slot. The seat's promise is refused
/// first (a live seat's keep tail must fit what the card can give), so a host never asks the
/// step; asked anyway, the step is refused with the room road's memory record, both ranks'
/// tables as they were and the model unfenced; once seat 0 gives its blocks back the same step
/// answers a finite row, and the next one too.
///
/// **Mutation (run on the cards, 2026-11-26).** `NativePrefillEngine::pass_takes_room` answering
/// that no pass takes room (no rehearsal): the first rank's refusal inside the word breaks the
/// group up and the step answers a fenced model, not `BUSY`.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); both cards under their locks"]
fn a_dense_group_short_of_room_refuses_the_step_and_serves_on() {
    let file = std::path::PathBuf::from(
        std::env::var("TENTA_DENSE")
            .unwrap_or_else(|_| tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").to_owned()),
    );
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::kv_host_store_for_tests::set(GROUP_SMALL_STORE_BYTES);
    let mut host = Host::open_pair();
    host.plan = Some(vec![PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    )]);
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, GROUP_STREAMED_BUDGET));
    let loaded = try_load_qwen_spanning(&mut host, &file, 4, WINDOW, true, PASS);
    super::resident::kv_host_store_for_tests::set(0);
    let (text, vocabulary, _) = match loaded {
        Ok(loaded) => loaded,
        Err((refusal, detail)) => panic!("sealed: {refusal:?}: {detail}"),
    };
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
    // (blocks held in the store, its slots) and the free card blocks, rank by rank
    let pools = |text: &super::vision_card_tests::Resident| {
        let stores: Vec<(usize, usize)> = executor::host_tier_for_a_test(text.model.0.raw, 1)
            .expect("the cards' pools")
            .iter()
            .map(|(store, ..)| store.map_or((0, 0), |(held, slots, ..)| (held, slots)))
            .collect();
        (
            stores,
            executor::card_free_blocks_for_a_test(text.model.0.raw),
        )
    };
    let tiers = |text: &super::vision_card_tests::Resident, seat: usize| {
        let cards = executor::host_tier_for_a_test(text.model.0.raw, seat).expect("the pools");
        assert_eq!(
            cards[0].1, cards[1].1,
            "the ranks hold seat {seat}'s blocks alike"
        );
        cards[0].1
    };
    let (stores, card) = pools(&text);
    assert!(
        stores[0].1 > 0 && stores[0] == stores[1] && card[0] == card[1],
        "the ranks cut one pool and one store: {stores:?}, {card:?}"
    );
    let total = card[0] + stores[0].1;
    let prompt_blocks = PROMPT.div_ceil(crate::kernels::working::CHUNK_TOKENS)
        * crate::kernels::working::CHUNK_TOKENS
        / BLOCK;
    // seat 1 after the host's cut, and what seat 0 writes so that no block is left: whole chunks,
    // then single steps
    let kept = HOST_CUT / BLOCK + 1;
    let rest = total
        .checked_sub(2 * prompt_blocks + kept)
        .expect("the pool holds two prompts and the cut seat");
    assert!(
        rest > BLOCK && ((rest * BLOCK) as u64) < WINDOW,
        "the pool of {total} blocks leaves seat 0 a prompt of its own inside its window: {rest} \
         blocks"
    );
    let mut counted = Waits::default();
    host.fresh_seat(&text, 1, (PROMPT + 64) as u64);
    let row = write(
        &mut host,
        &text,
        1,
        0,
        &tokens_of(1, PROMPT),
        vocabulary,
        &mut counted,
    );
    assert!(row.iter().all(|value| value.is_finite()));
    host.adapter
        .reserve_seat(&host.seat(&text, 1), 0)
        .expect("the promise released");
    for slot in [2_u32, 3] {
        host.fresh_seat(&text, slot, (PROMPT + 64) as u64);
        write(
            &mut host,
            &text,
            slot,
            0,
            &tokens_of(slot as usize, PROMPT),
            vocabulary,
            &mut counted,
        );
    }
    let (leading, in_store, _) = tiers(&text, 1);
    assert!(
        leading >= kept && leading == in_store,
        "the idle seat's oldest blocks left for the store past the block the host cuts inside: \
         {leading} leading of {in_store}"
    );
    host.adapter
        .truncate_seat(&host.seat(&text, 1), HOST_CUT as u64)
        .expect("the host's cut");
    host.fresh_seat(&text, 0, (rest * BLOCK) as u64);
    let chunks = rest * BLOCK / crate::kernels::working::CHUNK_TOKENS;
    let written = chunks * crate::kernels::working::CHUNK_TOKENS;
    let row = write(
        &mut host,
        &text,
        0,
        0,
        &tokens_of(9, written),
        vocabulary,
        &mut counted,
    );
    let (mut next, mut at) = (argmax(&row), written);
    while tiers(&text, 0).2 < rest {
        let rows = decode(&mut host, &text, 0, (next, at), 1, vocabulary, &mut counted);
        next = argmax(&rows[0]);
        at += 1;
    }
    let (stores, card) = pools(&text);
    let idle = tiers(&text, 1);
    eprintln!(
        "dense group full: {total} blocks a rank, stores {stores:?}, free card blocks {card:?}, \
         seat 1 {idle:?}, seat 0 wrote {at} positions; waits {counted:?}"
    );
    assert_eq!(card, vec![0, 0], "no card block is free");
    assert!(
        stores.iter().all(|&(held, slots)| held == slots),
        "no store slot is free: {stores:?}"
    );
    assert_eq!(
        idle,
        (kept, kept, kept),
        "every block of the idle seat lies in the store"
    );
    // a step where the host cut seat 1, inside its last block, whose write needs the block on
    // the card. The seat's promise is refused (the keep tail rule, `store_promise_shortfall`), so
    // a host never asks this step; asked anyway, it is the group's ordinary `BUSY`
    let position = HOST_CUT;
    let seat = host.seat(&text, 1);
    let reservation = host
        .adapter
        .reserve_seat(&seat, (kept * BLOCK) as u64)
        .expect("the promise");
    eprintln!("dense group full: the promise answers {reservation:?}");
    assert_eq!(
        (reservation.granted, reservation.blocks_available),
        (0, 0),
        "the promise is refused first: the card cannot give the seat's keep tail"
    );
    let refused = host
        .step(&text, 1, 911, position as u64, vocabulary)
        .expect_err("a full card and a full store refuse the step");
    let record = host
        .adapter
        .refusal_reason(host.device)
        .expect("the device's reason");
    let sentence = record.text().unwrap_or("").to_owned();
    eprintln!(
        "dense group full: the step answers {refused:?}, record {} {sentence:?}",
        record.code
    );
    assert_eq!(refused, Status::BUSY, "an ordinary refusal: {sentence}");
    assert!(
        record.code == RefusalReasonRepr::MEMORY && sentence.contains("pool_room_short"),
        "the room road's memory record: {} {sentence}",
        record.code
    );
    assert_eq!(
        tiers(&text, 1),
        idle,
        "the refused step moved no block of the seat"
    );
    assert_eq!(
        pools(&text),
        (stores, card),
        "nor of the pool, on either rank"
    );
    // seat 0 gives its blocks back: the same step answers, and the next
    host.adapter
        .reserve_seat(&host.seat(&text, 0), 0)
        .expect("the promise released");
    host.adapter
        .truncate_seat(&host.seat(&text, 0), 0)
        .expect("seat 0 cut to nothing");
    let rows = decode(
        &mut host,
        &text,
        1,
        (911, position),
        2,
        vocabulary,
        &mut counted,
    );
    assert!(
        rows.iter().flatten().all(|value| value.is_finite()),
        "the group serves on with finite rows"
    );
    let (leading, in_store, blocks) = tiers(&text, 1);
    eprintln!(
        "dense group full: after the give seat 1 holds {blocks} blocks, {in_store} below the \
         card ({leading} leading); waits {counted:?}"
    );
    assert_eq!(
        (leading, in_store, blocks),
        (kept - 1, kept - 1, kept),
        "the block the step begins inside filled back inside the word"
    );
    drop(host);
    executor::reset();
}

/// **The same seat over a disk tier below a smaller host store** (plan role 21, slice (f) of the
/// amendment's step 3): six seats, two of them idle beside seat 1, so the card and the store are
/// full of promised blocks and the idle seats' sink. Seat 1's oldest blocks sink past the block
/// the host cuts inside, rise before the pass of its reuse and answer the rows of a pool that
/// spilled nothing; no block of a seat that stepped stays in the tier, and the two idle seats
/// step from the tier at the end.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); card 0 under its lock"]
fn a_dense_seat_reused_inside_a_sunk_block_answers_the_resident_rows() {
    let file = std::path::PathBuf::from(
        std::env::var("TENTA_DENSE")
            .unwrap_or_else(|_| tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").to_owned()),
    );
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    compare(Below::Disk, true, false, &file);
}

/// The reference run against the run with `below` under the pool: every row bit for bit.
fn compare(below: Below, wide: bool, fp8: bool, file: &std::path::Path) {
    compare_model(Model::Bielik(file), below, wide, fp8);
}

/// [`compare`] over `model`.
fn compare_model(model: Model<'_>, below: Below, wide: bool, fp8: bool) {
    let resident = script(model, Below::Nothing, wide, fp8);
    let streamed = script(model, below, wide, fp8);
    assert_eq!(resident.rows.len(), streamed.rows.len());
    for (index, (a, b)) in resident.rows.iter().zip(&streamed.rows).enumerate() {
        assert!(
            a.iter().all(|value| value.is_finite()),
            "row {index} is finite"
        );
        assert!(
            a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()),
            "row {index} of the {below:?} run differs from the resident run's"
        );
    }
    eprintln!(
        "dense store ({}, {below:?}, fp8 {fp8}): {} rows equal; the run's reuses waited {:?}",
        model.name(),
        resident.rows.len(),
        streamed.reuse
    );
}

/// **A dense pool beside another model gives its backed tail back at a release whatever spill is
/// in flight** (the two-model cell of 2026-11-26): two Bielik 7B under one `P` of 2 GiB on card 0,
/// the first with a host store. Four seats of the first write a prompt of 313 blocks each, more
/// than the card's 767, so idle seats spill and the pool stands under its watermark; each seat is
/// left idle with its blocks, and the last writes on until a chunk leaves the card under its low
/// mark. Then every seat is cut to nothing, the host's give word, the last first. That cut's
/// word starts a spill ahead of need for the idle blocks it finds, and the cut that follows in
/// the same word frees blocks: that spill's reach kept the tail's extents mapped and its copies
/// kept the card's copy queue committed, so the first's `cache` stood charged until its next word
/// and the model beside it was promised nothing. The trim lands the spills in flight first
/// (`kernels::schedule::trim_shared_tail`): after each cut no spill is in flight, after the last
/// the first's `cache` is zero and the second is promised a whole window at once.
///
/// **Mutation (run on the card).** Take the landing out of the trim: a spill is in flight after
/// a cut and this fails.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf (TENTA_DENSE); card 0 under its lock"]
fn a_dense_pool_beside_another_gives_its_tail_back_whatever_spill_is_in_flight() {
    let file = std::path::PathBuf::from(
        std::env::var("TENTA_DENSE")
            .unwrap_or_else(|_| tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").to_owned()),
    );
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return;
    }
    const SEATS: u32 = 4;
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::kv_disk_store_for_tests::set(None);
    let mut host = Host::open();
    host.plan = Some(vec![PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    )]);
    host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, STREAMED_BUDGET));
    let load = |host: &mut Host, store: u64, which: &str| {
        super::resident::kv_host_store_for_tests::set(store);
        let loaded = try_load_qwen_spanning(host, &file, SEATS, WINDOW, false, PASS);
        super::resident::kv_host_store_for_tests::set(0);
        match loaded {
            Ok(loaded) => loaded,
            Err((refusal, detail)) => panic!("the {which} sealed: {refusal:?}: {detail}"),
        }
    };
    let (first, vocabulary, _) = load(&mut host, HOST_STORE_BYTES, "first");
    let (second, ..) = load(&mut host, 0, "second");
    for model in [&first, &second] {
        let workspace = host.seat(model, 0);
        for slot in 0..SEATS {
            assert_eq!(
                host.adapter
                    .acquire_seat(&workspace)
                    .expect("an answer")
                    .seat,
                slot
            );
        }
    }
    let cache = |host: &mut Host, model: &super::vision_card_tests::Resident| {
        let seat = host.seat(model, 0);
        host.adapter
            .get_placement_ledger(&seat)
            .expect("the ledger")
            .cache
    };
    let jobs = |model: &super::vision_card_tests::Resident| {
        executor::dense_spill_jobs_for_a_test(model.model.0.raw).expect("the dense pool")
    };
    let mut counted = Waits::default();
    for slot in 0..SEATS {
        host.fresh_seat(&first, slot, (PROMPT + 64) as u64);
        let prompt = tokens_of(slot as usize, PROMPT);
        let _ = write(
            &mut host,
            &first,
            slot,
            0,
            &prompt,
            vocabulary,
            &mut counted,
        );
        host.adapter
            .reserve_seat(&host.seat(&first, slot), 0)
            .expect("the promise released");
    }
    // the last seat writes on, a chunk a word, until a chunk leaves the card fewer free blocks
    // than a chunk takes: under the low mark, with no word after it to spill ahead
    let free = |model: &super::vision_card_tests::Resident| {
        executor::card_free_blocks_for_a_test(model.model.0.raw)[0]
    };
    let chunk = crate::kernels::working::CHUNK_TOKENS;
    let last = SEATS - 1;
    host.adapter
        .reserve_seat(&host.seat(&first, last), (PROMPT + 8 * chunk) as u64)
        .expect("the last seat's promise");
    let mut written = PROMPT;
    while free(&first) >= chunk.div_ceil(BLOCK) {
        assert!(
            written < PROMPT + 6 * chunk,
            "the card never stood under a chunk's blocks: free {}",
            free(&first)
        );
        let more = tokens_of(90 + written, chunk);
        let _ = write(
            &mut host,
            &first,
            last,
            written,
            &more,
            vocabulary,
            &mut counted,
        );
        written += chunk;
    }
    let held = cache(&mut host, &first);
    eprintln!(
        "dense tail: the card's free blocks {} after {written} positions on seat {last}",
        free(&first)
    );
    eprintln!(
        "dense tail: four prompts written, cache {held}, below the card {:?}, waits {counted:?}, \
         spills in flight {}",
        (0..SEATS as usize)
            .map(|seat| tier(&first, seat).1)
            .collect::<Vec<_>>(),
        jobs(&first)
    );
    assert!(
        (0..SEATS as usize).any(|seat| tier(&first, seat).1 > 0),
        "no block of the first went to its store: the script reaches no spill"
    );
    // the host's give word: a seat cut to nothing (`truncate_seat`), newest first, so the word
    // that cuts a seat finds the older idle seats' blocks to spill ahead
    for slot in (0..SEATS).rev() {
        let seat = host.seat(&first, slot);
        let recovered = host
            .adapter
            .truncate_seat(&seat, 0)
            .expect("cut to nothing");
        let flying = jobs(&first);
        eprintln!(
            "dense tail: seat {slot} cut to nothing, blocks {recovered}, cache {}, spills in \
             flight {flying}",
            cache(&mut host, &first)
        );
        assert_eq!(
            flying, 0,
            "a spill is still in flight after seat {slot}'s cut: its reach and its copies keep \
             the tail"
        );
    }
    let after = cache(&mut host, &first);
    eprintln!("dense tail: every seat released, cache {held} -> {after}");
    assert_eq!(
        after, 0,
        "the first's backed tail did not go back to the card"
    );
    let seat = host.seat(&second, 0);
    assert_eq!(
        host.adapter
            .reserve_seat(&seat, WINDOW)
            .expect("an answer")
            .granted,
        1,
        "the second's whole window, once the first gave its tail back"
    );
    drop(host);
    executor::reset();
}

/// **Gemma 4 E2B's idle seat gives its blocks to the host store and is reused below what it holds, answering the rows
/// of a pool that spilled nothing** (ADR-0016 amendment of 2026-12-02, slice 8: role 19 for kind 16 on the dense
/// engine's roads): the script of [`a_dense_seat_reused_inside_a_spilled_block_answers_the_resident_rows`] over the
/// Gemma 4 program, its budgets scaled to its block (`Model::scaled`). Its step asks the same words before its first
/// row (`NativePrefillEngine::gemma4_step` through `ready_rows`).
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-E2B_q4_0-it.gguf; card 0 under its lock"]
fn a_gemma4_seat_reused_inside_a_spilled_block_answers_the_resident_rows() {
    if !std::path::Path::new(tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf")).exists() {
        eprintln!("SKIPPED: Gemma 4 E2B's file is absent");
        return;
    }
    compare_model(Model::Gemma4, Below::Store, false, false);
}

/// **And over a disk tier below a smaller host store** (role 21): the wide script's idle seats sink to the tier and
/// rise before they step, the reused seat's blocks rising before its pass.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-E2B_q4_0-it.gguf; card 0 under its lock"]
fn a_gemma4_seat_reused_inside_a_sunk_block_answers_the_resident_rows() {
    if !std::path::Path::new(tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf")).exists() {
        eprintln!("SKIPPED: Gemma 4 E2B's file is absent");
        return;
    }
    compare_model(Model::Gemma4, Below::Disk, true, false);
}

/// **A staged Gemma 4 seat is refused by name before anything moves, and steps as any seat once its promise no longer
/// stages it** (the review of the stores commit, its High): Gemma 4's program runs no staged pass, so its step peeks at
/// the table's staged region before the room road, any mapping and any rise
/// (`kernels::chunk::gemma4_program::GEMMA4_STAGED_PASS_REFUSED`). Gemma 4 E2B under a `P` of 767 blocks with a host
/// store of 512 slots and a disk tier below: seat 0 is promised 1,500 blocks, past the card and the store, so the
/// table stages it; its prompt chunk is refused with the staged seat's sentence (`PARTIAL`, the prompt word's rule for
/// any refusal that is no `BUSY`), and the seat holds no block after it. Promised a window the card holds, it writes a prompt and steps, every row the bits of seat 1, which ran
/// the same script never staged.
///
/// SKIPPED (it prints so and passes) when the file is absent.
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-E2B_q4_0-it.gguf; card 0 under its lock"]
fn a_gemma4_staged_seat_is_refused_and_steps_once_unstaged() {
    if !std::path::Path::new(tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf")).exists() {
        eprintln!("SKIPPED: Gemma 4 E2B's file is absent");
        return;
    }
    let model = Model::Gemma4;
    let _lock = executor::plugin_lock();
    executor::reset();
    super::resident::kv_host_store_for_tests::set(model.stored(SHALLOW_STORE_BYTES));
    super::resident::kv_disk_store_for_tests::set(Some((DISK_STORE_BYTES, false)));
    let mut host = Host::open();
    host.disk_directory =
        Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target"));
    host.plan = Some(vec![PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    )]);
    host.pool = Some((
        WorkspacePolicyRepr::POOL_ONE_BUDGET,
        model.scaled(STREAMED_BUDGET),
    ));
    let loaded = super::host_tier_card_tests::gemma4_roads::load_gemma4(&mut host, 2, 28_672);
    super::resident::kv_host_store_for_tests::set(0);
    super::resident::kv_disk_store_for_tests::set(None);
    let (text, vocabulary) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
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
    let promise = |host: &mut Host, slot: u32, positions: u64| {
        let answered = host
            .adapter
            .reserve_seat(&host.seat(&text, slot), positions)
            .expect("an answer");
        assert_eq!(
            answered.granted, 1,
            "seat {slot} is promised {positions} positions: {} blocks wanted, {} available",
            answered.blocks_wanted, answered.blocks_available
        );
    };
    let prompt = tokens_of(5, 1_000);
    // staged: a promise past the card and the store
    promise(&mut host, 0, (1_500 * BLOCK) as u64);
    let refused = host
        .prefill(
            &text,
            0,
            0,
            &prompt[..crate::kernels::working::CHUNK_TOKENS],
            false,
            vocabulary,
        )
        .expect_err("a staged seat's pass is refused");
    let record = host
        .adapter
        .refusal_reason(host.device)
        .expect("the device's reason");
    // (the prompt word is `prefill_rows`, a word over parts: a refusal that is no `BUSY` crosses as `PARTIAL` even
    // before any part ran, ADR-0058's amendment, `prefill_rows_failure`; the device moved nothing, held below)
    assert_eq!(refused, Status::PARTIAL, "{:?}", record.text());
    assert_eq!(record.code, RefusalReasonRepr::OTHER);
    assert!(
        record
            .text()
            .is_some_and(|text| text.contains("the staged seat's pass refused")),
        "{:?}",
        record.text()
    );
    assert_eq!(tier(&text, 0).2, 0, "the refused pass mapped no block");
    // unstaged: the promise released, then one the card holds, and the same script on both seats
    host.adapter
        .reserve_seat(&host.seat(&text, 0), 0)
        .expect("the promise released");
    let mut rows = [Vec::new(), Vec::new()];
    for slot in 0..2_u32 {
        promise(&mut host, slot, 1_100);
        let mut counted = Waits::default();
        let row = write(&mut host, &text, slot, 0, &prompt, vocabulary, &mut counted);
        let next = argmax(&row);
        rows[slot as usize].push(row);
        rows[slot as usize].extend(decode(
            &mut host,
            &text,
            slot,
            (next, prompt.len()),
            4,
            vocabulary,
            &mut counted,
        ));
    }
    assert!(rows[0].iter().flatten().all(|value| value.is_finite()));
    assert!(
        rows[0]
            .iter()
            .flatten()
            .zip(rows[1].iter().flatten())
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the seat once staged answers the never-staged seat's rows"
    );
    drop(host);
    executor::reset();
    eprintln!(
        "gemma4 staged seat: refused {:?}, then {} rows equal to a seat never staged",
        record.text(),
        rows[0].len()
    );
}
