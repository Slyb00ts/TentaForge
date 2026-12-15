// =============================================================================
// File: async_snapshot_check.rs
// Description: Device check of the asynchronous snapshot page: the page queued into page-locked memory
//              (`Engine::snapshot_slot_async` on one card, `TensorGroup::<Engine>::snapshot_slot_async` on a tensor group,
//              every rank copying its part of one page on its own stream) is byte for byte the synchronous page at the
//              call even though further steps of the same seat are queued behind it at once, and a seat restored from
//              that page continues exactly as the seat that was never copied (hit == cold, logits bit for bit), whether
//              the page is restored synchronously or queued back without waiting with steps right behind it. Runs on
//              the first layers of a hybrid model; `--cards a,b,..` runs the group, else card 0.
// Example: cargo run --release -p tenta-backend-nvidia --example async_snapshot_check -- <gguf> [layers] [--cards 0,4]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, sync::Arc};

    use tenta_backend_nvidia::{
        driver::{Card, Driver, Event, PinnedBuffer},
        engine::{Engine, EngineLimits, StepRow},
        loader::GgufFile,
        tp::{GroupSnapshotCopy, TensorGroup},
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    /// The engine under test: one card's, or a tensor group's.
    // a test engine held once: its variants size apart is no cost
    #[allow(clippy::large_enum_variant)]
    enum SnapshotEngine {
        One(Box<Engine>),
        Group(TensorGroup<Engine>),
    }

    /// An asynchronous copy in flight.
    enum Copy {
        One(Event),
        Group(GroupSnapshotCopy),
    }

    impl Copy {
        fn wait(&self) -> R<()> {
            match self {
                Self::One(event) => event.synchronize()?,
                Self::Group(copy) => copy.wait()?,
            }
            Ok(())
        }
    }

    impl SnapshotEngine {
        fn set_table_row(&mut self, slot: usize, row: &[u32]) -> R<()> {
            match self {
                Self::One(engine) => engine.set_table_row(slot, row)?,
                Self::Group(group) => group.set_table_row(slot, row)?,
            }
            Ok(())
        }

        fn reset_slot(&self, slot: usize) -> R<()> {
            match self {
                Self::One(engine) => engine.reset_slot(slot)?,
                Self::Group(group) => group.reset_slot(slot)?,
            }
            Ok(())
        }

        fn step(&mut self, rows: &[StepRow], per_seat: usize) -> R<()> {
            match self {
                Self::One(engine) => engine.step(rows, per_seat)?,
                Self::Group(group) => group.step(rows, per_seat)?,
            }
            Ok(())
        }

        fn logits(&self, row: usize) -> R<Vec<f32>> {
            Ok(match self {
                Self::One(engine) => engine.logits(row)?,
                Self::Group(group) => group.logits(row)?,
            })
        }

        fn page_bytes(&self) -> u64 {
            match self {
                Self::One(engine) => engine.snapshot_page_bytes(),
                Self::Group(group) => group.snapshot_page_bytes(),
            }
        }

        fn pinned_page(&self) -> R<PinnedBuffer> {
            Ok(match self {
                Self::One(engine) => {
                    engine.pinned_page(usize::try_from(engine.snapshot_page_bytes())?)?
                }
                Self::Group(group) => group.pinned_page()?,
            })
        }

        fn snapshot_slot(&self, slot: usize) -> R<Vec<u8>> {
            Ok(match self {
                Self::One(engine) => engine.snapshot_slot(slot)?,
                Self::Group(group) => group.snapshot_slot(slot)?,
            })
        }

        fn snapshot_slot_async(&self, slot: usize, pinned: &PinnedBuffer) -> R<Copy> {
            Ok(match self {
                Self::One(engine) => Copy::One(engine.snapshot_slot_async(slot, pinned, 0)?),
                Self::Group(group) => Copy::Group(group.snapshot_slot_async(slot, pinned)?),
            })
        }

        fn restore_slot_async(&self, slot: usize, pinned: &PinnedBuffer) -> R<Copy> {
            Ok(match self {
                Self::One(engine) => Copy::One(engine.restore_slot_async(slot, pinned, 0)?),
                Self::Group(group) => Copy::Group(group.restore_slot_async(slot, pinned)?),
            })
        }

        fn restore_slot(&self, slot: usize, page: &[u8]) -> R<()> {
            match self {
                Self::One(engine) => engine.restore_slot(slot, page)?,
                Self::Group(group) => group.restore_slot(slot, page)?,
            }
            Ok(())
        }
    }

    fn prompt(slot: u32, from: u32, count: u32, salt: u32) -> Vec<StepRow> {
        (0..count)
            .map(|i| StepRow {
                slot,
                token: 1000 + ((from + i) * 7 + salt) % 5000,
                position: from + i,
            })
            .collect()
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let mut layers = 8usize;
        let mut ordinals: Option<Vec<u32>> = None;
        let mut rest = args[2..].iter();
        while let Some(arg) = rest.next() {
            if arg == "--cards" {
                let list = rest.next().ok_or("--cards needs a list")?;
                ordinals = Some(
                    list.split(',')
                        .map(|c| c.trim().parse())
                        .collect::<Result<_, _>>()?,
                );
            } else {
                layers = arg.parse()?;
            }
        }
        let driver = Driver::load()?;
        let blocks_per_seat = 40usize;
        let seats = 3usize;
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * blocks_per_seat,
            max_blocks: blocks_per_seat,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = match &ordinals {
            Some(ordinals) => {
                let cards: Vec<Arc<Card>> = ordinals
                    .iter()
                    .map(|&o| driver.open(o))
                    .collect::<Result<_, _>>()?;
                println!("tensor group over cards {ordinals:?}");
                SnapshotEngine::Group(TensorGroup::<Engine>::load(
                    &cards,
                    std::path::Path::new(&args[1]),
                    limits,
                    Some(layers),
                )?)
            }
            None => {
                let card = driver.open(0)?;
                let mut file = GgufFile::open(&args[1])?;
                SnapshotEngine::One(Box::new(Engine::from_gguf(
                    &card,
                    &mut file,
                    limits,
                    Some(layers),
                )?))
            }
        };
        // seat 0 owns blocks 0..40, seat 1 shares its first 8 blocks (128 positions) and owns the rest of 40..80
        let table0: Vec<u32> = (0..blocks_per_seat as u32).collect();
        let mut table1: Vec<u32> = (0..8).collect();
        table1.extend(40..40 + (blocks_per_seat as u32 - 8));
        engine.set_table_row(0, &table0)?;
        engine.set_table_row(1, &table1)?;
        let page_bytes = usize::try_from(engine.page_bytes())?;
        let pinned = engine.pinned_page()?;
        let mut checks = 0;
        for (cut, then) in [(32u32, 32u32), (64, 64), (128, 16), (96, 100)] {
            engine.reset_slot(0)?;
            engine.reset_slot(1)?;
            engine.step(&prompt(0, 0, cut, 3), cut as usize)?;
            // the reference: the synchronous snapshot at the cut
            let sync = engine.snapshot_slot(0)?;
            // the page under test, queued without waiting
            let copy = engine.snapshot_slot_async(0, &pinned)?;
            // the seat moves on at once: a prompt chunk and decode steps ride behind the copy
            engine.step(&prompt(0, cut, then, 5), then as usize)?;
            for step in 0..4u32 {
                engine.step(
                    &[StepRow {
                        slot: 0,
                        token: 2000 + step,
                        position: cut + then + step,
                    }],
                    1,
                )?;
            }
            copy.wait()?;
            let differing = sync
                .iter()
                .zip(pinned.as_slice())
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(sync.len(), pinned.len());
            assert_eq!(
                differing, 0,
                "cut {cut}: the async page differs from the state at the call in {differing} bytes"
            );
            // hit == cold: seat 1 restored from the page, continuing from the cut, against a cold seat 0 that is
            // rebuilt to the same cut and continues with the same token
            engine.reset_slot(0)?;
            engine.reset_slot(1)?;
            engine.step(&prompt(0, 0, cut, 3), cut as usize)?;
            let cold_step = [StepRow {
                slot: 0,
                token: 4242,
                position: cut,
            }];
            // seat 0's blocks hold the prefix both seats read (seat 1 shares its first 8 blocks: cut <= 128)
            engine.restore_slot(1, pinned_state(&sync, pinned.as_slice())?)?;
            engine.step(&cold_step, 1)?;
            let cold = engine.logits(0)?;
            engine.step(
                &[StepRow {
                    slot: 1,
                    token: 4242,
                    position: cut,
                }],
                1,
            )?;
            let hit = engine.logits(0)?;
            let differing = cold
                .iter()
                .zip(&hit)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                differing, 0,
                "cut {cut}: hit logits differ from cold in {differing} values"
            );
            // the asynchronous restore: seat 1 is moved off the cut, the page queued back into it without waiting,
            // and its step and three decode steps queued right behind the copy answer what the synchronously
            // restored seat answered and what a cold seat answers after the same tokens
            let decode = |slot: u32, step: u32| StepRow {
                slot,
                token: 3000 + step,
                position: cut + 1 + step,
            };
            let mut synchronous = vec![hit];
            for step in 0..3 {
                engine.step(&[decode(1, step)], 1)?;
                synchronous.push(engine.logits(0)?);
            }
            let restore = engine.restore_slot_async(1, &pinned)?;
            let mut queued = Vec::new();
            for (i, row) in std::iter::once(StepRow {
                slot: 1,
                token: 4242,
                position: cut,
            })
            .chain((0..3).map(|step| decode(1, step)))
            .enumerate()
            {
                engine.step(&[row], 1)?;
                queued.push(engine.logits(0)?);
                if i == 0 {
                    restore.wait()?;
                }
            }
            let mut cold_decode = vec![cold.clone()];
            for step in 0..3 {
                engine.step(&[decode(0, step)], 1)?;
                cold_decode.push(engine.logits(0)?);
            }
            for (step, ((a, b), c)) in queued
                .iter()
                .zip(&synchronous)
                .zip(&cold_decode)
                .enumerate()
            {
                let differing = a
                    .iter()
                    .zip(b)
                    .zip(c)
                    .filter(|((a, b), c)| a.to_bits() != b.to_bits() || a.to_bits() != c.to_bits())
                    .count();
                assert_eq!(
                    differing, 0,
                    "cut {cut}, step {step}: the asynchronously restored seat answers other logits in {differing} values"
                );
            }
            checks += 1;
            println!(
                "cut {cut}: page equals the state at the call; hit == cold ({} logits); asynchronous restore == \
                 synchronous == cold over 4 steps",
                cold.len()
            );
        }
        // what a publication costs the caller: the synchronous page read against the queued asynchronous copy
        // (the call alone, and until its copy completes), over the page of the layers loaded
        let mut sync_ms = Vec::new();
        let mut enqueue_ms = Vec::new();
        let mut complete_ms = Vec::new();
        engine.reset_slot(0)?;
        engine.step(&prompt(0, 0, 256, 3), 256)?;
        for _ in 0..9 {
            let started = std::time::Instant::now();
            let page = engine.snapshot_slot(0)?;
            sync_ms.push(started.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(&page);
            let started = std::time::Instant::now();
            let copy = engine.snapshot_slot_async(0, &pinned)?;
            enqueue_ms.push(started.elapsed().as_secs_f64() * 1e3);
            copy.wait()?;
            complete_ms.push(started.elapsed().as_secs_f64() * 1e3);
        }
        // what an attach costs the caller: the synchronous restore from the page-locked page against the queued
        // asynchronous restore (the call alone, and until its copy completes)
        let mut restore_ms = Vec::new();
        let mut restore_enqueue_ms = Vec::new();
        let mut restore_complete_ms = Vec::new();
        for _ in 0..9 {
            let started = std::time::Instant::now();
            engine.restore_slot(1, pinned.as_slice())?;
            restore_ms.push(started.elapsed().as_secs_f64() * 1e3);
            let started = std::time::Instant::now();
            let copy = engine.restore_slot_async(1, &pinned)?;
            restore_enqueue_ms.push(started.elapsed().as_secs_f64() * 1e3);
            copy.wait()?;
            restore_complete_ms.push(started.elapsed().as_secs_f64() * 1e3);
        }
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        println!(
            "page {:.1} MB: synchronous read {:.1} ms; asynchronous enqueue {:.2} ms, complete after {:.1} ms (medians of 9)",
            page_bytes as f64 / 1e6,
            median(sync_ms),
            median(enqueue_ms),
            median(complete_ms)
        );
        println!(
            "page {:.1} MB: synchronous restore {:.1} ms; asynchronous restore enqueue {:.2} ms, complete after {:.1} ms \
             (medians of 9)",
            page_bytes as f64 / 1e6,
            median(restore_ms),
            median(restore_enqueue_ms),
            median(restore_complete_ms)
        );
        println!("async snapshot: {checks} cells, all equal");
        Ok(())
    }

    /// The page as bytes, after the copy is waited for (the same slice, checked against the synchronous one).
    fn pinned_state<'a>(sync: &[u8], pinned: &'a [u8]) -> R<&'a [u8]> {
        assert_eq!(sync, pinned);
        Ok(pinned)
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

/// These instruments drive an NVIDIA card through the driver layer.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux or Windows and an NVIDIA card");
}
