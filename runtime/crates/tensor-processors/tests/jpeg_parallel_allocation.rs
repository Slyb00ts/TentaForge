// =============================================================================
// File: jpeg_parallel_allocation.rs
// Description: The proof that a JPEG decode on several participants allocates only on its calling thread (TF-P02-080 slice C): the pool's workers allocate nothing, so every byte of the decode is the caller's, within the demand the caller funded. This binary counts every allocation of the process.
// Example: cargo test -p tenta-tensor-processors --test jpeg_parallel_allocation
// =============================================================================

// Linux only: on macOS the parallel decode's per-step `Mutex` slots allocate their system lock at
// first use, on whichever thread locks first; the claim measured here is Linux's.
#![cfg(target_os = "linux")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

use tenta_cpu_simd::pool::{LoadSignal, PoolConfig};
use tenta_cpu_simd::{Isa, WorkerPool};
use tenta_tensor_processors::jpeg::{decode_prepare_leased, decode_rgb_at, decode_rgb_leased};
use tenta_tensor_processors::{Frame, FrameFormat, IMAGE_LIMITS, ImageHeader, YOLOX, YUNET};

static PROCESS_ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static MINE: Cell<u64> = const { Cell::new(0) };
}

struct Counting;

// SAFETY: every method forwards to `System` with the caller's own arguments and adds only an
// atomic increment and a thread-local one (read with `try_with`, so a call during thread teardown
// is still forwarded).
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        PROCESS_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        let _ = MINE.try_with(|m| m.set(m.get() + 1));
        // SAFETY: forwarded under `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        PROCESS_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        let _ = MINE.try_with(|m| m.set(m.get() + 1));
        // SAFETY: forwarded under `GlobalAlloc::alloc_zeroed`'s contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        PROCESS_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        let _ = MINE.try_with(|m| m.set(m.get() + 1));
        // SAFETY: `pointer` came from `System` through this allocator with `layout`.
        unsafe { System.realloc(pointer, layout, new_size) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: `pointer` came from `System` through this allocator with `layout`.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static PROCESS_COUNTING: Counting = Counting;

/// **The workers allocate nothing.** One test only (the counter is process-wide): the committed
/// JPEG fixtures of every decoding mode, each decoded on eight participants after a warm-up, then
/// prepared fused (TF-P02-080 slice D: YuNet's stretch upright, YOLOX's letterbox in a transposing
/// orientation, the file's own) and its decoded frame prepared by the engine on eight
/// participants; every allocation the process makes during them is the calling thread's.
///
/// **Mutation.** Allocate a participant's scratch inside its task (on the worker) instead of on
/// the caller before the step — a decoder participant's, a band's rows, or a transposed first-pass
/// row: the process-wide count exceeds the caller's.
#[test]
fn a_parallel_decode_allocates_only_on_its_calling_thread() {
    let pool = WorkerPool::new(PoolConfig {
        workers: Some(7),
        load: LoadSignal::Ignore,
        pin_to_domains: false,
        ..PoolConfig::default()
    });
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    let files: Vec<Vec<u8>> = [
        "gradient-1024-progressive.jpg",
        "tolstoy-orientation6.jpg",
        "tolstoy.jpg",
        "tolstoy-444.jpg",
        "tolstoy-gray.jpg",
        "tolstoy-progressive.jpg",
        "antietam.jpg",
    ]
    .iter()
    .map(|name| std::fs::read(dir.join(name)).expect("fixture"))
    .collect();
    let headers: Vec<ImageHeader> = files
        .iter()
        .map(|f| ImageHeader::read(f, &IMAGE_LIMITS).expect("header"))
        .collect();
    let references: Vec<Vec<u8>> = files
        .iter()
        .zip(&headers)
        .map(|(f, h)| decode_rgb_at(f, h, Isa::detect(), &mut ()).expect("decoded"))
        .collect();
    let decode_all = || {
        let mut lease = pool.lease(8);
        assert!(lease.participants() > 1);
        for ((file, header), reference) in files.iter().zip(&headers).zip(&references) {
            let rgb = decode_rgb_leased(file, header, Isa::detect(), &mut lease, &mut ())
                .expect("decoded");
            assert!(&rgb == reference);
            for profile in [&YUNET, &YOLOX] {
                decode_prepare_leased(file, header, profile, Isa::detect(), &mut lease)
                    .expect("prepared fused");
                let (w, h) = header.stored();
                let frame = Frame::new(FrameFormat::Rgb8, w, h, &rgb).expect("a frame");
                profile
                    .prepare_leased(
                        &frame,
                        tenta_tensor_processors::InputElement::F32,
                        Isa::detect(),
                        &mut lease,
                    )
                    .expect("prepared");
            }
        }
    };
    // Warm-up: the workers' first steps.
    decode_all();
    let before = (
        PROCESS_ALLOCATIONS.load(Ordering::SeqCst),
        MINE.with(Cell::get),
    );
    for _ in 0..5 {
        decode_all();
    }
    let all = PROCESS_ALLOCATIONS.load(Ordering::SeqCst) - before.0;
    let mine = MINE.with(Cell::get) - before.1;
    assert!(mine > 0, "the decodes allocate");
    assert_eq!(all, mine, "allocations off the calling thread");
}
