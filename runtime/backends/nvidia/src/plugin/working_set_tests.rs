// =============================================================================
// File: working_set_tests.rs
// Description: The working set the placement words declare against the card memory the engine really takes: a hybrid
//              engine built at two seat counts, per seat and in all, in each width the recurrent state is stored in.
// Example: cargo test -p tenta-backend-nvidia --lib -- --ignored declared_working_set
// =============================================================================

use super::placement;
use crate::driver::Driver;
use crate::emitter::kernels::recurrence::StateFormat;
use crate::engine::{Engine, GgufSource};
use crate::loader::GgufFile;
use std::path::PathBuf;

/// The most layers of a model the test loads: the weights of the first layers keep the load short, and the shape it
/// prices is cut to the same layers.
const LAYERS: usize = 8;
/// Seat counts the engine is built at; both under the verify lane bound, so a seat adds a lane.
const FEWER: u64 = 2;
const MORE: u64 = 10;
/// What a seat's measured bytes may differ from its declared bytes by, beside the granule rounding of the arenas.
const SLOPE_TOLERANCE: f64 = 0.01;

fn models() -> Vec<PathBuf> {
    let home = PathBuf::from(std::env::var_os("HOME").expect("a home directory"));
    let named = |variable: &str, fallback: &str| {
        std::env::var_os(variable).map_or_else(|| home.join(fallback), PathBuf::from)
    };
    vec![
        named(
            "TENTA_QWEN35_08B",
            ".cache/tentaforge/models/qwen3.5-0.8b-q4km/Qwen3.5-0.8B-Q4_K_M.gguf",
        ),
        named(
            "TENTA_QWEN38_27B",
            ".cache/tentaforge/models/qwen3.8-27b-stock-q4km/Qwen3.8-27B-Q4_K_M.gguf",
        ),
    ]
}

/// The card memory the engine of `path` takes at `seats` seats in `format`, beside its constant KV pool, and the
/// bytes the placement words declare for the same limits.
fn built(
    card: &std::sync::Arc<crate::driver::Card>,
    path: &std::path::Path,
    seats: u64,
    format: StateFormat,
    lanes: Option<u64>,
) -> (u64, u64) {
    let mut file = GgufFile::open(path).expect("the model file");
    let mut shape = Engine::shape_of(&file).expect("a hybrid shape");
    shape.layers = shape.layers.min(LAYERS);
    let mut limits = placement::working_limits(
        &shape,
        (seats, 256, 256),
        lanes,
        Some(card.info().total_memory),
        Some(card.info().compute_capability),
    )
    .expect("limits");
    // the pool is the host's to size and does not move with the seats here: it is taken out of both figures
    limits.pool_blocks = 4 * limits.max_blocks;
    let pool = limits.pool_blocks as u64
        * shape.kv_block_bytes_per_layer()
        * shape.attention_layers() as u64;
    assert_eq!(limits.pages() as u64, seats, "the test needs a page a seat");
    let declared = shape.working_bytes_in(&limits, format.bytes());
    // the audit's reading: a discrete card's free memory, an integrated card's own entry in NVML (its free memory is
    // the host's, which moves under a build with the host process and the page cache)
    let integrated = card.info().integrated;
    let before = if integrated {
        card.audit_before().expect("the card's reading")
    } else {
        card.free_memory().expect("free memory")
    };
    let mut engine = Engine::from_source_in(
        card,
        &shape,
        &mut GgufSource(&mut file),
        limits,
        Some(LAYERS),
        format,
    )
    .expect("the engine");
    if limits.verify_lanes > 0 {
        engine
            .enable_verify(limits.verify_lanes)
            .expect("the lanes");
    }
    let taken = if integrated {
        card.audit_fall(before)
    } else {
        before.saturating_sub(card.free_memory().expect("free memory"))
    };
    drop(engine);
    (taken.saturating_sub(pool), declared)
}

/// **The working set the words declare is what a seat takes from the card, in every width the state is stored in**:
/// the engine of a model cut to eight layers is built at two and at ten seats, with the verify lanes the host asks
/// for by default and with none, and the card's free memory (`cuMemGetInfo`) before and after each build (on a card
/// that shares the host's memory, the GB10, the process's own card memory as NVML counts it instead), less the
/// constant pool, is held to the declared bytes of the same limits: the slope per seat within one percent
/// and the granule rounding of the arenas. The card's context is taken before the first reading and is the
/// placement report's driver headroom, not a part of the working set.
/// **Mutation caught:** a declared seat priced at `f32` pages or `f32` verify lanes while the engine stores two bytes
/// (the 4090 field figure: 158.86 MB declared against 83.4 MB taken).
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen3.5 0.8B and Qwen 3.8 27B files"]
fn declared_working_set_is_what_a_seat_takes_from_the_card() {
    let card = Driver::load().expect("the driver").open(0).expect("a card");
    let mut ran = 0;
    for path in models() {
        if !path.is_file() {
            eprintln!("SKIPPED: {} is absent", path.display());
            continue;
        }
        for format in [StateFormat::F16, StateFormat::F32] {
            for lanes in [Some(0), None] {
                let (few_taken, few_declared) = built(&card, &path, FEWER, format, lanes);
                let (many_taken, many_declared) = built(&card, &path, MORE, format, lanes);
                let seats = (MORE - FEWER) as f64;
                let taken = (many_taken as f64 - few_taken as f64) / seats;
                let declared = (many_declared as f64 - few_declared as f64) / seats;
                eprintln!(
                    "{} {format:?} lanes {lanes:?}: a seat takes {taken:.0} bytes, declared {declared:.0}; \
                     at {MORE} seats {many_taken} taken with the weights, {many_declared} declared",
                    path.file_name().unwrap().to_string_lossy()
                );
                // the arenas (and the verify shadows) of each delta layer are driver allocations rounded up to their granule
                let delta_layers = (LAYERS - LAYERS / 4) as f64;
                let slack = crate::engine::ALLOCATION_GRANULE as f64 * 4.0 * delta_layers / seats;
                assert!(
                    (taken - declared).abs() <= SLOPE_TOLERANCE * declared + slack,
                    "{} {format:?} lanes {lanes:?}: a seat takes {taken}, the words declare {declared}",
                    path.display()
                );
            }
        }
        ran += 1;
    }
    assert!(ran > 0, "no model file was present");
}
