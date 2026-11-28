// =============================================================================
// File: prefix-spill-cost.rs
// Description: What it costs to put a key/value prefix on a persistent medium and take it back, through the store the persistent tier actually uses, so a decision about an NVMe tier is made against a measured number.
// Example: cargo run --release -p tenta-state --example prefix-spill-cost -- /var/tmp/tenta-spill
// =============================================================================
//
// A development example. It is not in the measured binary's dependency closure and no production
// path reaches it.
//
// **The question.** The RAM tier holds a bounded number of prefixes and gives up the one used
// longest ago. A persistent tier would catch what it gives up — but only if writing a prefix out
// and reading it back is cheaper than prefilling the tokens it holds, which for `bielik-7b` at 512
// positions is 80 MiB against roughly 70 ms. Under that, the tier is a loss and no policy makes it
// one.
//
// It goes through `FileBlockStore` — the store the persistent tier really publishes through, with
// its `fsync` and its atomic install — rather than through a bare `write`, because a number taken
// without the barriers is a number for an operation this tree does not perform.

use std::io;
use std::path::PathBuf;
use std::time::Instant;
use tenta_state::tiering::persistent::{BlockStore, FileBlockStore};

/// One seat's prefix for `bielik-7b` at 512 positions: forty layers, key and value, 1 MiB each.
const PREFIX_BYTES: usize = 40 * 2 * 512 * 1024 * 2;

/// Repeats, best of. The page cache warms, so the read is deliberately taken **after** a write of
/// the same size to a different name, and the honest caveat is printed with it.
const REPEATS: usize = 3;

fn rate(bytes: usize, nanos: u128) -> f64 {
    if nanos == 0 {
        return f64::INFINITY;
    }
    (bytes as f64) / (nanos as f64) * 1_000.0
}

fn main() -> io::Result<()> {
    let roots: Vec<PathBuf> = std::env::args()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    let roots = if roots.is_empty() {
        vec![PathBuf::from("/tmp/tenta-spill")]
    } else {
        roots
    };

    // **Incompressible, and that is not a detail.** The first version of this probe wrote
    // `(index % 251) as u8` — a repeating pattern — and `/mnt/d` is mounted `compress=zstd:3`, so it
    // measured the compressor rather than the medium and reported `3 674 MB/s`. A key and value
    // cache is half-precision activations and does not compress; a payload that does would make
    // every number here an answer about a workload nobody runs.
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let payload: Vec<u8> = (0..PREFIX_BYTES)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        })
        .collect();
    println!("prefix-spill-cost prefix_bytes={PREFIX_BYTES}");

    for root in roots {
        let mut store =
            FileBlockStore::open(&root).map_err(|error| io::Error::other(format!("{error:?}")))?;
        let mut publish = u128::MAX;
        let mut read = u128::MAX;
        for pass in 0..REPEATS {
            let name = format!("prefix-{pass}");
            let started = Instant::now();
            store
                .publish(&name, &payload)
                .map_err(|error| io::Error::other(format!("{error:?}")))?;
            store
                .barrier()
                .map_err(|error| io::Error::other(format!("{error:?}")))?;
            publish = publish.min(started.elapsed().as_nanos());

            let started = Instant::now();
            let back = store
                .read(&name)
                .map_err(|error| io::Error::other(format!("{error:?}")))?;
            read = read.min(started.elapsed().as_nanos());
            let back = back.ok_or_else(|| io::Error::other("the store lost what it published"))?;
            if back != payload {
                return Err(io::Error::other("the medium answered other bytes"));
            }
            store
                .remove(&name)
                .map_err(|error| io::Error::other(format!("{error:?}")))?;
        }
        println!(
            "prefix-spill-cost root={} medium={} publish={:.1}MB/s publish_ms={:.1} \
             read={:.1}MB/s read_ms={:.1} note=read-is-page-cache-warm",
            root.display(),
            store.description(),
            rate(PREFIX_BYTES, publish),
            publish as f64 / 1_000_000.0,
            rate(PREFIX_BYTES, read),
            read as f64 / 1_000_000.0,
        );
        let _ = std::fs::remove_dir_all(&root);
    }
    Ok(())
}
