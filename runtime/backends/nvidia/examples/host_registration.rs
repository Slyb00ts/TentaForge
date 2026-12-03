// =============================================================================
// File: host_registration.rs
// Description: What registering page-locked host memory costs the card (its page tables): the card's free memory (NVML) before
//              and after registrations of the plugin's two roads, `Card::alloc_pinned` (the engines' host buffers, the
//              host key/value store's 256 MiB chunks, the tier's sets) and `Card::register_host` over a host range (the move
//              pool's grants), in a fresh context, alone, in 256 MiB chunks, on top of a model's registrations, and as a
//              ladder of 64 MiB pieces that prints every fall, and across two cards (both contexts open, the registration
//              made on one, both cards' falls read). One process a measurement: a context is never reused.
// Example: cargo run --release -p tenta-backend-nvidia --example host_registration -- <alone|range|chunked|on-top|ladder> <MiB>
//          [ladder: <piece MiB> <range|pinned>] | cross <MiB> <card 0|1> <range|pinned>
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::sync::Arc;
    use tenta_backend_nvidia::driver::{
        Card, Driver, HostRange, HostRegistration, PinnedBuffer, nvml_free_memory,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    /// One mebibyte.
    const MIB: usize = 1 << 20;
    /// The card's allocation granule the falls are read in.
    const GRANULE: i128 = 2 << 20;
    /// The chunk the host key/value store and the move pool register in.
    const CHUNK: usize = 256 * MIB;
    /// The alignment of a registered host range: whole host pages at a page boundary.
    const RANGE_ALIGN: usize = 4096;

    /// A registration kept alive: a pinned buffer, or a host range and its registration (the range freed after it).
    enum Held {
        Pinned { _buffer: PinnedBuffer },
        Range(Option<HostRegistration>, *mut u8, std::alloc::Layout),
    }

    impl Drop for Held {
        fn drop(&mut self) {
            if let Self::Range(registration, pointer, layout) = self {
                // the registration goes first, then its pages
                drop(registration.take());
                // SAFETY: allocated below with `layout`, unregistered above.
                unsafe { std::alloc::dealloc(*pointer, *layout) };
            }
        }
    }

    /// `bytes` registered through `Card::register_host` over a page-aligned, touched host range (the move pool's road).
    fn range(card: &Arc<Card>, bytes: usize) -> R<Held> {
        let layout = std::alloc::Layout::from_size_align(bytes, RANGE_ALIGN)?;
        // SAFETY: a nonzero layout.
        let pointer = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!pointer.is_null(), "host memory");
        // SAFETY: the pages are live and stay allocated until `Held`'s drop, after the registration.
        let range = unsafe { HostRange::new(pointer, bytes) }?;
        Ok(Held::Range(
            Some(card.register_host(range)?),
            pointer,
            layout,
        ))
    }

    /// `bytes` registered through `Card::alloc_pinned` (the engines' buffers and the store's chunks).
    fn pinned(card: &Arc<Card>, bytes: usize) -> R<Held> {
        Ok(Held::Pinned {
            _buffer: card.alloc_pinned(bytes)?,
        })
    }

    /// The fall from `before` to `after`, in bytes and granules.
    fn fall(before: i128, after: i128) -> String {
        let fall = before - after;
        format!("fall={fall} granules={:.2}", fall as f64 / GRANULE as f64)
    }

    /// **A registration's cost on both cards of the process**: both contexts opened first, `bytes` registered on card `on`
    /// (0 or 1 of the visible cards) by one road, and both cards' free memory read before, after and after its release.
    fn cross(args: &[String], bytes: usize) -> R<()> {
        let on = args.get(3).map_or(Ok(0), |n| n.parse::<usize>())?;
        let road = args.get(4).map_or("pinned", String::as_str);
        let driver = Driver::load()?;
        let cards = [driver.open(0)?, driver.open(1)?];
        let frees = || -> R<[i128; 2]> {
            let mut frees = [0; 2];
            for (free, card) in frees.iter_mut().zip(&cards) {
                let info = card.info();
                *free = nvml_free_memory(info.pci_domain, info.pci_bus, info.pci_device)
                    .map(i128::from)
                    .ok_or("NVML's free memory")?;
            }
            Ok(frees)
        };
        let card = cards.get(on).ok_or("card 0 or 1")?;
        let start = frees()?;
        let held = match road {
            "range" => range(card, bytes)?,
            "pinned" => pinned(card, bytes)?,
            other => return Err(format!("no road `{other}`").into()),
        };
        let after = frees()?;
        println!(
            "host_registration mode=cross road={road} registered={bytes} on=card{on} card0_{} card1_{}",
            fall(start[0], after[0]),
            fall(start[1], after[1])
        );
        drop(held);
        let released = frees()?;
        println!(
            "host_registration mode=cross released card0_{} card1_{}",
            fall(start[0], released[0]),
            fall(start[1], released[1])
        );
        Ok(())
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = std::env::args().collect();
        let (mode, mib) = (
            args.get(1).map(String::as_str).unwrap_or("alone"),
            args.get(2).map_or(Ok(64), |n| n.parse::<usize>())?,
        );
        let bytes = mib * MIB;
        if mode == "cross" {
            return cross(&args, bytes);
        }
        let card = Driver::load()?.open(0)?;
        let info = card.info();
        let (domain, bus, slot) = (info.pci_domain, info.pci_bus, info.pci_device);
        let free = || {
            nvml_free_memory(domain, bus, slot)
                .map(i128::from)
                .ok_or("NVML's free memory")
        };
        let mut held = Vec::new();
        let start = free()?;
        match mode {
            "alone" | "range" => {
                held.push(if mode == "alone" {
                    pinned(&card, bytes)?
                } else {
                    range(&card, bytes)?
                });
                println!(
                    "host_registration mode={mode} registered={bytes} pieces=1 {}",
                    fall(start, free()?)
                );
            }
            "chunked" => {
                let mut left = bytes;
                let mut pieces = 0;
                while left > 0 {
                    held.push(range(&card, left.min(CHUNK))?);
                    left -= left.min(CHUNK);
                    pieces += 1;
                }
                println!(
                    "host_registration mode=chunked registered={bytes} pieces={pieces} {}",
                    fall(start, free()?)
                );
            }
            "on-top" => {
                // a model's registrations first: a 1.2 GB host buffer (E2B's logits block, the two picks and the two
                // row-staging regions) and a 4 GiB move pool in 16 chunks of 256 MiB
                held.push(pinned(&card, 1_224_780_288)?);
                for _ in 0..16 {
                    held.push(range(&card, CHUNK)?);
                }
                let base = free()?;
                println!(
                    "host_registration mode=on-top-base registered={} pieces=17 {}",
                    1_224_780_288 + 16 * CHUNK,
                    fall(start, base)
                );
                let mut left = bytes;
                let mut pieces = 0;
                while left > 0 {
                    held.push(pinned(&card, left.min(CHUNK))?);
                    left -= left.min(CHUNK);
                    pieces += 1;
                }
                println!(
                    "host_registration mode=on-top registered={bytes} pieces={pieces} {} total_{}",
                    fall(base, free()?),
                    fall(start, free()?)
                );
            }
            "ladder" => {
                // pieces of `piece` MiB (64 by default) up to `bytes` through one road, every change of the card's free
                // memory printed with the bytes and the pieces registered
                let piece = args.get(3).map_or(Ok(64), |n| n.parse::<usize>())? * MIB;
                let road = args.get(4).map_or("range", String::as_str);
                let mut last = start;
                let (mut registered, mut pieces) = (0, 0);
                while registered < bytes {
                    held.push(match road {
                        "range" => range(&card, piece)?,
                        "pinned" => pinned(&card, piece)?,
                        other => return Err(format!("no road `{other}`").into()),
                    });
                    registered += piece;
                    pieces += 1;
                    let now = free()?;
                    if now != last {
                        println!(
                            "host_registration mode=ladder road={road} piece={piece} registered={registered} pieces={pieces} \
                             step_{} total_{}",
                            fall(last, now),
                            fall(start, now)
                        );
                        last = now;
                    }
                }
                println!(
                    "host_registration mode=ladder road={road} piece={piece} registered={registered} pieces={pieces} end \
                     total_{}",
                    fall(start, free()?)
                );
            }
            other => return Err(format!("no mode `{other}`").into()),
        }
        drop(held);
        println!(
            "host_registration mode={mode} released {}",
            fall(start, free()?)
        );
        Ok(())
    }
}

fn main() {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    if let Err(error) = real::main() {
        eprintln!("host_registration: {error}");
        std::process::exit(1);
    }
}
