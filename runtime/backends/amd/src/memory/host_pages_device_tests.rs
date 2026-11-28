// =============================================================================
// File: host_pages_device_tests.rs
// Description: What registering registered-user-page chunks costs under fragmented host memory, phase by phase (mmap, the advice, the population, the lock, KFD's USERPTR alloc and map), for each set of hints, with /proc/vmstat's compaction counters around every phase: the served RAM cell's 91 s store registration of 2026-11-18.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib host_pages_device -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::{
    MADV_DONTFORK, MADV_HUGEPAGE, MADV_NOHUGEPAGE, MADV_POPULATE_WRITE, MAP_ANONYMOUS, MAP_PRIVATE,
    MemoryBuffer, PROT_READ, PROT_WRITE, madvise, mlock, mmap, munmap,
};
use std::ptr::{self, NonNull};
use std::time::Instant;

const MADV_DONTNEED: i32 = 4;
/// One store chunk as the test registers it, and how many make the lead (about 6 GB).
const CHUNK: usize = 256 << 20;
const CHUNKS: usize = 24;
/// The host memory the fragmenter touches, and the run it frees of every two (scattered).
const FRAGMENT: usize = 32 << 30;
const HOLE: usize = 64 << 10;

/// `/proc/vmstat`'s compaction and huge-page counters now.
fn vmstat() -> Vec<(String, u64)> {
    std::fs::read_to_string("/proc/vmstat")
        .unwrap_or_default()
        .lines()
        .filter_map(|line| {
            let (name, value) = line.split_once(' ')?;
            (name.starts_with("compact_") || name.starts_with("thp_fault"))
                .then(|| Some((name.to_owned(), value.trim().parse().ok()?)))
                .flatten()
        })
        .collect()
}

/// The counters that moved between `before` and `after`.
fn moved(before: &[(String, u64)], after: &[(String, u64)]) -> String {
    after
        .iter()
        .filter_map(|(name, value)| {
            let was = before.iter().find(|(other, _)| other == name)?.1;
            (*value > was).then(|| format!("{name}+{}", value - was))
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn meminfo() -> String {
    std::fs::read_to_string("/proc/meminfo")
        .unwrap_or_default()
        .lines()
        .filter(|line| {
            ["MemFree:", "MemAvailable:", "AnonHugePages:"]
                .iter()
                .any(|name| line.starts_with(name))
        })
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The hints a chunk's pages are made with.
#[derive(Clone, Copy, Debug)]
struct Hints {
    huge: bool,
    populate: bool,
    lock: bool,
}

/// One phase's time over every chunk, its worst chunk, and the counters that moved in it.
#[derive(Default)]
struct Phase {
    total: f64,
    most: f64,
    counters: Vec<(String, u64)>,
}

impl Phase {
    fn time<T>(&mut self, body: impl FnOnce() -> T) -> T {
        let before = vmstat();
        let at = Instant::now();
        let answer = body();
        let ms = at.elapsed().as_secs_f64() * 1e3;
        self.total += ms;
        self.most = self.most.max(ms);
        let after = vmstat();
        for (name, value) in &after {
            let was = before
                .iter()
                .find(|(other, _)| other == name)
                .map_or(*value, |(_, was)| *was);
            match self.counters.iter_mut().find(|(other, _)| other == name) {
                Some((_, sum)) => *sum += value.saturating_sub(was),
                None => self
                    .counters
                    .push((name.clone(), value.saturating_sub(was))),
            }
        }
        answer
    }

    fn line(&self, name: &str) -> String {
        let counters: Vec<String> = self
            .counters
            .iter()
            .filter(|(_, value)| *value > 0)
            .map(|(name, value)| format!("{name}+{value}"))
            .collect();
        format!(
            "{name}_ms={:.1} (chunk max {:.1}) [{}]",
            self.total,
            self.most,
            counters.join(" ")
        )
    }
}

/// **Makes and registers `CHUNKS` chunks with `hints`**, every phase timed, then gives them back.
fn register_with(context: &crate::submit::NativeContext, hints: Hints) {
    let (mut map, mut advise, mut populate, mut lock, mut register) = (
        Phase::default(),
        Phase::default(),
        Phase::default(),
        Phase::default(),
        Phase::default(),
    );
    let mut held = Vec::new();
    for _ in 0..CHUNKS {
        let address = map.time(|| unsafe {
            mmap(
                ptr::null_mut(),
                CHUNK,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        });
        assert_ne!(address as isize, -1, "a chunk mapped");
        advise.time(|| unsafe {
            assert_eq!(madvise(address, CHUNK, MADV_DONTFORK), 0);
            let _ = madvise(
                address,
                CHUNK,
                if hints.huge {
                    MADV_HUGEPAGE
                } else {
                    MADV_NOHUGEPAGE
                },
            );
        });
        if hints.populate {
            populate.time(|| unsafe { madvise(address, CHUNK, MADV_POPULATE_WRITE) });
        }
        if hints.lock {
            lock.time(|| unsafe { mlock(address, CHUNK) });
        }
        let pages = NonNull::new(address.cast::<u8>()).expect("a chunk");
        let buffer = register
            .time(|| unsafe { MemoryBuffer::register_host_pages(context, pages, CHUNK as u64) });
        held.push((address, buffer.expect("a registration")));
    }
    eprintln!(
        "host pages: hints={hints:?} chunks={CHUNKS}x{CHUNK} {} {} {} {} {}",
        map.line("mmap"),
        advise.line("advise"),
        populate.line("populate"),
        lock.line("mlock"),
        register.line("kfd_register"),
    );
    let addresses: Vec<_> = held
        .into_iter()
        .map(|(address, buffer)| {
            drop(buffer);
            address
        })
        .collect();
    let _ = context.retention().retire_parked();
    for address in addresses {
        unsafe { munmap(address, CHUNK) };
    }
}

/// **What a 6 GB store lead's registration costs under fragmented host memory, for each set of
/// hints** (the served RAM cell, 2026-11-18: 91.5 s): 32 GB of anonymous 4 KiB pages touched and
/// every other 64 KiB run of it freed, then 24 chunks of 256 MiB made and registered with the store's
/// hints (2 MiB pages, population, the lock), then without the huge-page advice, then without the
/// population, then without the lock, each phase timed and the compaction counters it moved named.
#[test]
#[ignore = "diagnostic: opens /dev/kfd and fragments 32 GB of host memory"]
fn diagnostic_registering_user_pages_under_fragmented_memory() {
    let context =
        crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0");
    eprintln!("host pages: before the fragmenter {}", meminfo());
    let at = Instant::now();
    let fragment = unsafe {
        mmap(
            ptr::null_mut(),
            FRAGMENT,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(fragment as isize, -1, "the fragmenter mapped");
    let base = fragment.cast::<u8>();
    unsafe {
        let _ = madvise(fragment, FRAGMENT, MADV_NOHUGEPAGE);
        for page in (0..FRAGMENT).step_by(4096) {
            ptr::write_volatile(base.add(page), 1);
        }
        for hole in (0..FRAGMENT).step_by(2 * HOLE) {
            let _ = madvise(base.add(hole).cast(), HOLE, MADV_DONTNEED);
        }
    }
    eprintln!(
        "host pages: fragmented {} GB in {:.1} s, {}",
        FRAGMENT >> 30,
        at.elapsed().as_secs_f64(),
        meminfo()
    );
    let start = vmstat();
    for hints in [
        Hints {
            huge: true,
            populate: true,
            lock: true,
        },
        Hints {
            huge: false,
            populate: true,
            lock: true,
        },
        Hints {
            huge: false,
            populate: false,
            lock: true,
        },
        Hints {
            huge: false,
            populate: false,
            lock: false,
        },
    ] {
        register_with(&context, hints);
    }
    eprintln!("host pages: over every run {}", moved(&start, &vmstat()));
    unsafe { munmap(fragment, FRAGMENT) };
}

/// **Registers one 256 MiB run of pages again and again on `cards` (in turn) until KFD refuses**:
/// answers the registrations made, this process's held figure when KFD refused, and the refusal.
/// Every registration is the same host pages at a card address of its own, so KFD's account grows
/// by 256 MiB each while the machine's RAM holds the run once. Everything is given back after.
fn register_until_refused(
    contexts: &[crate::submit::NativeContext],
    pages: NonNull<u8>,
) -> (usize, u64, std::io::Error) {
    let mut held = Vec::new();
    let refusal = loop {
        let context = &contexts[held.len() % contexts.len()];
        let before = super::system_bound::held();
        match unsafe { MemoryBuffer::register_host_pages(context, pages, CHUNK as u64) } {
            Ok(buffer) => held.push(buffer),
            Err(error) => break (held.len(), before, error),
        }
        assert!(
            held.len() < 4096,
            "KFD never refused (no system-memory bound?)"
        );
    };
    drop(held);
    for context in contexts {
        let _ = context.retention().retire_parked();
    }
    refusal
}

/// **KFD refuses registered user pages at or past the derived bound** (`memory::system_bound`:
/// 15/16 of `MemTotal`, less what this process holds), so the bound the store and group 44's regions
/// hold to never states room the kernel refuses: one 256 MiB run of pages registered on card 0 until
/// KFD refuses, then on both cards in turn (KFD's account is one for every device, so the refusal
/// comes at the same total), each refusal's total printed against the derived bound and against
/// `63/64 x MemTotal - 1.5 GiB` (the limit as other driver sources compute it).
#[test]
#[ignore = "card test: opens /dev/kfd on both cards and registers up to the machine's KFD bound"]
fn kfd_refuses_registered_pages_past_the_derived_bound() {
    let first =
        crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let second =
        crate::submit::NativeContext::open(crate::discovery::Device::Second).expect("card 1");
    let bound = super::system_bound::bound().expect("MemTotal read");
    let total = bound / 15 * 16;
    let other = total - total / 64 - (3 << 29);
    let address = unsafe {
        mmap(
            ptr::null_mut(),
            CHUNK,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(address as isize, -1, "the run mapped");
    unsafe {
        assert_eq!(madvise(address, CHUNK, MADV_DONTFORK), 0);
        let _ = madvise(address, CHUNK, MADV_POPULATE_WRITE);
    }
    let pages = NonNull::new(address.cast::<u8>()).expect("the run");
    let start = super::system_bound::held();
    eprintln!(
        "kfd bound: MemTotal={total} derived_bound={bound} other_formula={other} held_at_start={start} {}",
        meminfo()
    );
    let mut refused = 0;
    for (name, contexts) in [
        ("card0", vec![first.clone()]),
        ("both", vec![first.clone(), second.clone()]),
    ] {
        // a refused ALLOC stays charged in the ledger (fail-closed, F8), never in KFD's account
        let phantom = refused * CHUNK as u64;
        let (made, held, refusal) = register_until_refused(&contexts, pages);
        let held = held - phantom;
        refused += 1;
        let refused_at = held + CHUNK as u64;
        eprintln!(
            "kfd bound: {name} registrations={made} held_when_refused={held} refused_at={refused_at} \
             past_derived={} past_other={} errno={:?} refusal=\"{refusal}\"",
            refused_at as i128 - bound as i128,
            refused_at as i128 - other as i128,
            refusal.raw_os_error()
        );
        assert_eq!(refusal.raw_os_error(), Some(12), "KFD's refusal is ENOMEM");
        assert!(
            refused_at > bound,
            "{name}: KFD refused at {refused_at} B, under the derived bound {bound} B"
        );
        assert_eq!(
            super::system_bound::held(),
            start + refused * CHUNK as u64,
            "{name}: everything given back but the refused ALLOCs' charges"
        );
    }
    unsafe { munmap(address, CHUNK) };
}

/// **A registration whose pages are invalidated while KFD walks them lands, and leaves no record
/// behind** (the ADR-0032 amendment of 2026-11-22): a 256 MiB span placed and faulted in, then
/// registered while a second thread advises one of its pages away (`MADV_DONTNEED`, which moves the
/// span's MMU interval notifier) again and again for about 200 ms. KFD's `USERPTR` ALLOC answers
/// `EAGAIN` whenever the notifier moved during its walk, and unwinds that ALLOC wholly; before the
/// amendment the registration answered `os error 11` after 46 ms of tries and every try left an
/// `AllocEntered` record quarantined with its charge. Now the tries are inside ALLOC, to a budget of
/// one second a 64 MiB: the registration lands, no record is quarantined, and once it is given back
/// what KFD holds of the process (`kfd_host_memory`) and the card's host-memory ledger are where they
/// were.
#[test]
#[ignore = "card test: opens /dev/kfd and races a 256 MiB registration with MADV_DONTNEED"]
fn a_registration_raced_by_dontneed_lands_and_leaves_no_record() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    const RACE: std::time::Duration = std::time::Duration::from_millis(200);

    let context =
        crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let address = unsafe {
        mmap(
            ptr::null_mut(),
            CHUNK,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(address as isize, -1, "the span mapped");
    unsafe {
        assert_eq!(madvise(address, CHUNK, MADV_DONTFORK), 0);
        let _ = madvise(address, CHUNK, MADV_NOHUGEPAGE);
        let _ = madvise(address, CHUNK, MADV_POPULATE_WRITE);
    }
    let pages = NonNull::new(address.cast::<u8>()).expect("the span");
    let _ = context.retention().retire_parked();
    let quarantined = context.retention().snapshot().quarantined.len();
    let (kfd_before, host_before) = (
        context.resident().kfd_host_memory(),
        context.resident().in_host_memory(),
    );
    let (retries, retry_ms) = (
        super::system_bound::register_retries(),
        super::system_bound::register_retry_ms(),
    );

    // the racer advises one page in the middle of the span away, again and again
    let racing = Arc::new(AtomicBool::new(true));
    let page = address as usize + CHUNK / 2;
    let racer = {
        let racing = Arc::clone(&racing);
        std::thread::spawn(move || {
            let at = Instant::now();
            let mut advised = 0_u64;
            while racing.load(Ordering::Relaxed) && at.elapsed() < RACE {
                // Safety: one page of the span this test mapped and holds until the racer is joined
                let _ = unsafe { madvise(page as *mut _, 4096, MADV_DONTNEED) };
                advised += 1;
            }
            advised
        })
    };
    let at = Instant::now();
    let registered = unsafe { MemoryBuffer::register_host_pages(&context, pages, CHUNK as u64) };
    let register_ms = at.elapsed().as_secs_f64() * 1e3;
    racing.store(false, Ordering::Relaxed);
    let advised = racer.join().expect("the racer");
    eprintln!(
        "eagain race: advised={advised} register_ms={register_ms:.1} register_retries={} \
         register_retry_ms={:.1} answer={:?}",
        super::system_bound::register_retries() - retries,
        super::system_bound::register_retry_ms() - retry_ms,
        registered
            .as_ref()
            .map(|_| ())
            .map_err(|error| error.to_string()),
    );
    let buffer = registered.expect("the raced registration lands");
    assert_eq!(
        context.retention().snapshot().quarantined.len(),
        quarantined,
        "no try left a quarantined record"
    );
    assert_eq!(
        context.resident().kfd_host_memory(),
        kfd_before + CHUNK as u64,
        "KFD holds the one registration"
    );
    drop(buffer);
    let _ = context.retention().retire_parked();
    assert_eq!(
        (
            context.resident().kfd_host_memory(),
            context.resident().in_host_memory()
        ),
        (kfd_before, host_before),
        "everything given back, no phantom charge"
    );
    unsafe { munmap(address, CHUNK) };
}

/// **The pass that makes a card's free memory whole takes all the driver reports free but its
/// margin, and gives all of it back** ([`super::make_free_memory_whole`]): card 0's free memory
/// is read, the pass runs, and the card's free memory is back where it was (the driver frees a
/// piece once it has wiped it, so the figure is read until it returns, for ten seconds at most),
/// with nothing left parked. What the pass is for is not held here: a pool's pieces refused beside
/// a store's page tables need the pieces of an earlier process, and that sequence is the served
/// one of `evidence/TF-P02-104/amd-dense-fp8-cache-served-20261127.md`, section 8.
///
/// Mutations run, 2026-11-27: the pass asking nothing ("the pass took"); its pieces forgotten
/// instead of dropped ("free after the pass").
#[test]
#[ignore = "card test: opens /dev/kfd and takes nearly all of card 0's memory for a moment"]
fn the_whole_pass_takes_the_free_memory_and_gives_it_back() {
    let context =
        crate::submit::NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let free = || {
        context
            .device_memory()
            .expect("the card's memory")
            .available()
    };
    let before = free();
    let started = Instant::now();
    let taken = super::make_free_memory_whole(&context);
    let pass_ms = started.elapsed().as_secs_f64() * 1e3;
    let mut after = free();
    while after < before && started.elapsed().as_secs() < 10 {
        std::thread::sleep(std::time::Duration::from_millis(20));
        after = free();
    }
    eprintln!(
        "whole pass: free_before={before} taken={taken} pass_ms={pass_ms:.1} free_after={after} \
         back_after_ms={:.1}",
        started.elapsed().as_secs_f64() * 1e3
    );
    assert!(
        taken + super::WHOLE_MARGIN_BYTES + super::WHOLE_PIECE_BYTES >= before,
        "the pass took {taken} B of {before} B free"
    );
    assert_eq!(
        after, before,
        "free after the pass: {after} B, {before} B before it"
    );
    assert!(
        matches!(
            context.retention().retire_parked(),
            super::DrainOutcome::NothingParked
        ),
        "the pass left nothing parked"
    );
}
