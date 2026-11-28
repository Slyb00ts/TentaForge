// =============================================================================
// File: pool-budget.rs
// Description: Cuts a cache for a declared pool rather than for every region, shows the device memory it saves, a claim the pool refuses without spending anything, and the same claim granted once another seat gives blocks back.
// Example: cargo run --release -p tenta-backend-amd --features amd --example pool-budget [whole|fit]
// =============================================================================
//
// A development example. It is not in the measured binary's dependency closure and no production
// path reaches it.
//
// **What it decides.** `TF-P02-054` stage two exists so that the key and value cache is a function
// of what is in flight, not of `regions × window`. Until this example every pool in the tree held
// every block of every region, so the refusal a smaller pool needs was unreachable and the memory
// never moved. Here the pool is declared — forty-eight blocks behind two regions of sixty-four — and
// three things are measured on the card: the device memory each cache takes, a claim the pool has
// no room for (refused by name, nothing spent, the card's table unchanged), and the same claim
// granted after the other seat gives blocks back, with the bytes making the round trip exact.
//
// **Two processes, not one.** The first version built the whole cache, dropped it and built the
// pool in the same process, and the second engine's queue refused its ring (`os error 22`). So
// `pool-budget whole` builds the whole product and reports its memory, and `pool-budget` builds the
// pool; the transcript runs both.
//
// **`pool-budget fit`** (`TF-P02-068`) asks for regions whose whole product is twice the card and
// lets the engine fit the pool: it must cut fewer blocks than the whole, and leave the card with
// its headroom and not much more — a fit that left gigabytes unused, or took the last byte, fails.

use std::io;
use tenta_backend_amd::kernels::chunk::{
    CacheExtent, DEVICE_ALLOCATION_GRANULE_BYTES, DRIVER_HEADROOM_BYTES, KV_BLOCK_POSITIONS,
    KV_ELEMENTS, KvPoolSize, NativePrefillEngine, ProgramShape, Seat, WeightsOnCard,
};
use tenta_backend_amd::memory::{MemoryBuffer, MemoryKind};
use tenta_backend_amd::submit::NativeContext;

/// Bielik's shape, so the geometry is a real one. Few layers: this is about the pool, not a model.
const LAYERS: usize = 4;
const HIDDEN: usize = 4096;
const QUERY_HEADS: usize = 32;
const FEED_FORWARD: usize = 14_336;
const RMS_EPSILON: f32 = 1.0e-5;

/// Two regions of a thousand and twenty-four positions: sixty-four blocks each, a hundred and
/// twenty-eight for the whole product.
const SEATS: usize = 2;
const WINDOW: usize = 1024;

/// The declared pool: seven hundred and sixty-eight positions, forty-eight blocks.
const POOL_POSITIONS: usize = 768;

/// The fitted run's regions: four of a million positions, whose whole product over four layers is
/// sixty-four gibibytes — more than any card this runs on, so the pool has to be fitted.
const FIT_SEATS: usize = 4;
const FIT_WINDOW: usize = 1 << 20;

/// How far below its headroom a fitted pool may leave the card: what the driver counts that this
/// example does not — page tables, the block table's own mapping. The first bound here was a
/// quarter of a gibibyte either way, and a fit that kept half the headroom passed it.
const FIT_UNDER_BYTES: u64 = 2 * 1024 * 1024;

/// What each seat claims: five hundred and twelve positions, thirty-two blocks. One seat's claim
/// fits in the pool; two do not.
const PREFIX: usize = 512;

/// Every card's used device memory, as the kernel driver reports it, in bytes.
fn vram_used() -> Vec<(String, u64)> {
    let mut cards = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return cards;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        if let Ok(text) = std::fs::read_to_string(entry.path().join("device/mem_info_vram_used"))
            && let Ok(bytes) = text.trim().parse::<u64>()
        {
            cards.push((name, bytes));
        }
    }
    cards.sort();
    cards
}

/// The largest per-card growth between two readings, in MiB, and the card it was on.
fn grown(before: &[(String, u64)], after: &[(String, u64)]) -> (String, f64) {
    after
        .iter()
        .filter_map(|(card, bytes)| {
            let was = before.iter().find(|(name, _)| name == card)?.1;
            Some((
                card.clone(),
                bytes.saturating_sub(was) as f64 / (1024.0 * 1024.0),
            ))
        })
        .max_by(|left, right| left.1.total_cmp(&right.1))
        .unwrap_or_else(|| ("none".to_owned(), 0.0))
}

fn table_agrees(engine: &NativePrefillEngine) -> io::Result<usize> {
    let (here, card) = engine.block_table_and_the_buffer_the_card_reads()?;
    Ok(here
        .as_chunks::<4>()
        .0
        .iter()
        .zip(card.as_chunks::<4>().0.iter())
        .filter(|(left, right)| left != right)
        .count())
}

fn main() -> io::Result<()> {
    let context = NativeContext::open_primary()?;
    let shape = ProgramShape {
        query_heads: QUERY_HEADS,
        hidden: HIDDEN,
        kv_elements: KV_ELEMENTS,
    };

    // **A pool fitted to the card**, in its own process.
    if std::env::args().nth(1).as_deref() == Some("fit") {
        let before = context.device_memory()?;
        let engine = NativePrefillEngine::with_pooled_cache(
            1 << 20,
            LAYERS,
            CacheExtent {
                regions: FIT_SEATS,
                positions: FIT_WINDOW,
                pool: KvPoolSize::FitDevice,
            },
            WeightsOnCard::Whole,
            0,
            RMS_EPSILON,
            FEED_FORWARD,
            shape,
            None,
        )?;
        let pool = engine.kv_pool();
        let after = context.device_memory()?;
        // **The descriptor's, not a fourth spelling of it.** This read
        // `FIT_SEATS * FIT_WINDOW / KV_BLOCK_POSITIONS` — the same product the two engines used to
        // derive for themselves, floored where the descriptor rounds up, in a diagnostic whose
        // whole job is to be compared against what the engine cut.
        let whole_blocks = tenta_cache::CacheGeometry::new(
            FIT_WINDOW,
            FIT_SEATS,
            tenta_backend_amd::kernels::chunk::KV_ELEMENTS,
            KV_BLOCK_POSITIONS,
        )
        .and_then(tenta_cache::CacheGeometry::whole_blocks)
        .expect("the geometry this example asked the engine for");
        let left = after.available();
        println!(
            "pool-budget fit whole_blocks={whole_blocks} blocks={} cache_bytes={} \
             before={before:?} fitted_from={:?} after={after:?} left_mib={:.1} headroom_mib={}",
            pool.blocks(),
            pool.bytes(),
            pool.fitted_from(),
            left as f64 / (1024.0 * 1024.0),
            DRIVER_HEADROOM_BYTES / (1024 * 1024)
        );
        if pool.fitted_from().is_none() {
            return Err(io::Error::other(
                "the pool does not say what it was fitted to",
            ));
        }
        if pool.blocks() >= whole_blocks {
            return Err(io::Error::other(
                "a pool asked to fit a product twice the card cut the whole product",
            ));
        }
        // Above the headroom by at most what one more block would have cost: one granule for every
        // buffer the driver rounds, and one block's rows over every layer.
        let buffers = 2 * LAYERS as u64;
        let over = buffers * DEVICE_ALLOCATION_GRANULE_BYTES
            + (2 * LAYERS * KV_BLOCK_POSITIONS * KV_ELEMENTS * 2) as u64;
        if left + FIT_UNDER_BYTES < DRIVER_HEADROOM_BYTES || left > DRIVER_HEADROOM_BYTES + over {
            return Err(io::Error::other(format!(
                "the fitted pool left {left} bytes on the card; the headroom is \
                 {DRIVER_HEADROOM_BYTES}, less {FIT_UNDER_BYTES} or more {over}"
            )));
        }
        println!("pool-budget fit PASS");
        return Ok(());
    }

    // **The memory the whole product takes**, in its own process.
    if std::env::args().nth(1).as_deref() == Some("whole") {
        let idle = vram_used();
        let whole = NativePrefillEngine::with_cache(
            1 << 20,
            LAYERS,
            SEATS,
            WINDOW,
            RMS_EPSILON,
            FEED_FORWARD,
            shape,
        )?;
        let pool = whole.kv_pool();
        let (card, grew) = grown(&idle, &vram_used());
        println!(
            "pool-budget whole blocks={} cache_bytes={} vram_grew_mib={grew:.1} on={card}",
            pool.blocks(),
            pool.bytes()
        );
        return Ok(());
    }

    // **The memory the pool takes.**
    let idle = vram_used();
    let mut engine = NativePrefillEngine::with_pooled_cache(
        1 << 20,
        LAYERS,
        CacheExtent {
            regions: SEATS,
            positions: WINDOW,
            pool: KvPoolSize::Positions(POOL_POSITIONS),
        },
        WeightsOnCard::Whole,
        0,
        RMS_EPSILON,
        FEED_FORWARD,
        shape,
        None,
    )?;
    let pool = engine.kv_pool();
    let (pool_card, pool_grew) = grown(&idle, &vram_used());
    println!(
        "pool-budget pooled blocks={} cache_bytes={} vram_grew_mib={pool_grew:.1} on={pool_card}",
        pool.blocks(),
        pool.bytes()
    );
    // Each layer's key buffer and value buffer are cut for the pool's positions and eight of slack,
    // at two bytes an element at most — less where a narrow cache stream is on. A buffer cut for the
    // whole product is well over this.
    let per_buffer = pool.bytes() / (LAYERS as u64 * 2);
    let at_most = ((POOL_POSITIONS + 8) * KV_ELEMENTS * 2) as u64;
    if pool.blocks() != POOL_POSITIONS / 16 || per_buffer > at_most {
        return Err(io::Error::other(format!(
            "a pool declared at {POOL_POSITIONS} positions holds {} blocks and cuts {per_buffer} \
             bytes a buffer, where its blocks need at most {at_most}",
            pool.blocks()
        )));
    }

    // **Both halves are there.** With half-precision streams the pool is exactly its key buffers and
    // its value buffers, every layer: a count that dropped either half would still pass the bound
    // above, which a critic showed by removing the value half from `kv_pool`.
    let streams = tenta_backend_amd::kernels::catalogue::CacheStreams::HALF;
    if !streams.int4_keys && !streams.fp8_values && pool.bytes() != LAYERS as u64 * 2 * at_most {
        return Err(io::Error::other(format!(
            "a half-precision pool of {} blocks over {LAYERS} layers cuts {} bytes, where its key \
             and value buffers are {}",
            pool.blocks(),
            pool.bytes(),
            LAYERS as u64 * 2 * at_most
        )));
    }

    // **One seat's claim fits; the second is refused and spends nothing.**
    let bytes = engine.prefix_bytes(PREFIX)?.to_allocate() as usize;
    let mut pattern = vec![0u8; bytes];
    for (index, chunk) in pattern.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let value = ((index as u32).wrapping_mul(2_654_435_761) >> 13) as u16;
        chunk.copy_from_slice(&value.to_le_bytes());
    }
    let mut staging = MemoryBuffer::allocate(&context, bytes as u64, MemoryKind::HostData)?;
    staging.write(0, &pattern)?;
    engine.set_sequence(Seat::admitted(1))?;
    let _moved = engine.restore_prefix(PREFIX, &staging)?;
    let free_before = engine.kv_pool().free();
    engine.set_sequence(Seat::admitted(0))?;
    let refused = engine.restore_prefix(PREFIX, &staging);
    let free_after = engine.kv_pool().free();
    let differing = table_agrees(&engine)?;
    match &refused {
        Ok(_) => {
            return Err(io::Error::other(format!(
                "a pool with {free_before} free blocks granted a claim of {} blocks",
                PREFIX / 16
            )));
        }
        Err(error) => println!(
            "pool-budget refused free_before={free_before} free_after={free_after} \
             table_differing={differing} error=\"{error}\""
        ),
    }
    if free_after != free_before || differing != 0 {
        return Err(io::Error::other(
            "a refused claim spent blocks or left the card's table different from the host's",
        ));
    }

    // **The other seat gives half back, and the same claim is granted.**
    let returned = engine.truncate_sequence(Seat::admitted(1), PREFIX / 2)?;
    engine.set_sequence(Seat::admitted(0))?;
    let _moved = engine.restore_prefix(PREFIX, &staging)?;
    let mut back = MemoryBuffer::allocate(&context, bytes as u64, MemoryKind::HostData)?;
    back.write(0, &vec![0xA5u8; bytes])?;
    let _moved = engine.capture_prefix(PREFIX, &back)?;
    let mut returned_bytes = vec![0u8; bytes];
    back.read(0, &mut returned_bytes)?;
    let exact = returned_bytes == pattern;
    let differing = table_agrees(&engine)?;
    println!(
        "pool-budget granted_after_give_back returned={returned} free={} round_trip={} \
         table_differing={differing}",
        engine.kv_pool().free(),
        if exact { "exact" } else { "WRONG" }
    );
    if !exact || differing != 0 {
        return Err(io::Error::other(
            "the claim granted after a give-back did not round-trip, or the card's table differs",
        ));
    }
    println!("pool-budget=exact");
    Ok(())
}
