// =============================================================================
// File: kv_stream_copy_probe.rs
// Description: Measures host-to-device bandwidth from registered (page-locked) host memory to a device ring, on one
//              card and on several at once, by copy size, and what that makes of the copy cost of one decode step of a
//              host-resident full-attention history.
// Example: cargo run --release -p tenta-backend-nvidia --example kv_stream_copy_probe -- --cards 3,4,5,6 --gib 2
// =============================================================================

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::driver::Driver;

    let mut cards: Vec<u32> = vec![0];
    let mut gib = 2.0_f64;
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--cards" => {
                cards = arguments
                    .next()
                    .ok_or("--cards wants a list")?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<_, _>>()?;
            }
            "--gib" => gib = arguments.next().ok_or("--gib wants a size")?.parse()?,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let history = (gib * f64::from(1u32 << 30)) as usize;
    // the ring one card holds: the history streams through it
    let ring_bytes = 512usize << 20;
    let driver = Driver::load()?;
    let sizes: [usize; 8] = [
        8 << 10,
        64 << 10,
        256 << 10,
        1 << 20,
        4 << 20,
        16 << 20,
        64 << 20,
        256 << 20,
    ];
    struct Lane {
        card: std::sync::Arc<tenta_backend_nvidia::driver::Card>,
        host: tenta_backend_nvidia::driver::PinnedBuffer,
        ring: tenta_backend_nvidia::driver::DeviceBuffer,
        stream: tenta_backend_nvidia::driver::Stream,
    }
    // SAFETY: each lane is used by one thread at a time; the driver API is callable from any thread.
    unsafe impl Sync for Lane {}
    let mut lanes = Vec::new();
    for ordinal in &cards {
        let card = driver.open(*ordinal)?;
        let started = Instant::now();
        let mut host = card.alloc_pinned(history)?;
        // distinct bytes so a copy that moves nothing is not mistaken for one that does
        let page: Vec<u8> = (0..(1usize << 20))
            .map(|i| (i * 31 + *ordinal as usize) as u8)
            .collect();
        for offset in (0..history).step_by(page.len()) {
            let end = (offset + page.len()).min(history);
            host.copy_in(offset, &page[..end - offset])?;
        }
        println!(
            "card {ordinal}: registered {:.2} GiB of host memory in {:.2} s",
            history as f64 / f64::from(1u32 << 30),
            started.elapsed().as_secs_f64()
        );
        let ring = card.alloc(ring_bytes)?;
        let stream = card.create_stream(tenta_backend_nvidia::driver::StreamKind::blocking())?;
        lanes.push(Lane {
            card,
            host,
            ring,
            stream,
        });
    }
    // one lane streams `bytes` of its history through its ring in copies of `chunk`, returns seconds on the device clock
    let run = |lane: &Lane, chunk: usize, bytes: usize| -> Result<f64, String> {
        let start = lane.card.create_event().map_err(|e| e.to_string())?;
        let end = lane.card.create_event().map_err(|e| e.to_string())?;
        start
            .record(Some(&lane.stream))
            .map_err(|e| e.to_string())?;
        let mut offset = 0;
        let mut slot = 0;
        while offset < bytes {
            let part = chunk.min(bytes - offset);
            lane.ring
                .view(slot, part)
                .and_then(|view| view.write_async(&lane.host, offset, &lane.stream))
                .map_err(|e| e.to_string())?;
            offset += part;
            slot = (slot + chunk) % (ring_bytes - ring_bytes % chunk.max(1)).max(chunk);
        }
        end.record(Some(&lane.stream)).map_err(|e| e.to_string())?;
        end.synchronize().map_err(|e| e.to_string())?;
        Ok(f64::from(end.elapsed_ms_since(&start).map_err(|e| e.to_string())?) / 1000.0)
    };
    println!(
        "chunk        | one card GB/s        | all {} cards at once, GB/s a card (sum)",
        lanes.len()
    );
    for chunk in sizes {
        // small copies move less: keep the call count bounded
        let bytes = history.min(chunk * 32768).max(chunk);
        // warm up
        run(&lanes[0], chunk, bytes.min(64 << 20))?;
        let mut singles = Vec::new();
        for lane in &lanes {
            singles.push(bytes as f64 / run(lane, chunk, bytes)?.max(1e-9) / 1e9);
        }
        let together: Vec<f64> = std::thread::scope(|scope| {
            let handles: Vec<_> = lanes
                .iter()
                .map(|lane| scope.spawn(|| run(lane, chunk, bytes)))
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .expect("a copy thread panicked")
                        .map(|seconds| bytes as f64 / seconds.max(1e-9) / 1e9)
                        .map_err(|error| error.to_string())
                })
                .collect::<Result<_, _>>()
        })?;
        let label = if chunk >= 1 << 20 {
            format!("{} MiB", chunk >> 20)
        } else {
            format!("{} KiB", chunk >> 10)
        };
        println!(
            "{label:>9}    | {} | {} (sum {:.1})",
            singles
                .iter()
                .map(|v| format!("{v:5.1}"))
                .collect::<Vec<_>>()
                .join(" "),
            together
                .iter()
                .map(|v| format!("{v:5.1}"))
                .collect::<Vec<_>>()
                .join(" "),
            together.iter().sum::<f64>()
        );
    }
    // the whole history in 16 MiB copies, as one step would stream it
    let chunk = 16 << 20;
    let seconds = run(&lanes[0], chunk, history)?;
    println!(
        "whole history ({:.2} GiB) on card {} in {} MiB copies: {:.1} ms ({:.1} GB/s)",
        history as f64 / f64::from(1u32 << 30),
        cards[0],
        chunk >> 20,
        seconds * 1e3,
        history as f64 / seconds / 1e9
    );
    let together: Vec<f64> = std::thread::scope(|scope| {
        let handles: Vec<_> = lanes
            .iter()
            .map(|lane| scope.spawn(|| run(lane, chunk, history)))
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .expect("a copy thread panicked")
                    .map_err(|error| error.to_string())
            })
            .collect::<Result<_, _>>()
    })?;
    println!(
        "whole history on {} cards at once: {}",
        lanes.len(),
        together
            .iter()
            .map(|seconds| format!("{:.1} ms", seconds * 1e3))
            .collect::<Vec<_>>()
            .join(" ")
    );
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
