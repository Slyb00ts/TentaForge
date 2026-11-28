// =============================================================================
// File: snapshot_record_check.rs
// Description: Device check of the snapshot RECORD (plan memory-plan-no-seat-counts-20261114, S5): a seat's recurrent
//              page copied device to device into a record on the card (`Engine::snapshot_slot_record`) is byte for
//              byte the synchronous page at the call even though further steps of the seat are queued behind it, and a
//              seat restored from the record (`Engine::restore_slot_record`, queued, steps right behind it) continues
//              exactly as the seat that was never copied (hit == cold, logits bit for bit). No host byte is touched
//              by the copies. Runs on the first layers of a hybrid model.
// Example: cargo run --release -p tenta-backend-nvidia --example snapshot_record_check -- <gguf> [layers]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::env;

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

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
        let layers: usize = args.get(2).map_or(Ok(8), |a| a.parse())?;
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
        let card = driver.open(0)?;
        let mut file = GgufFile::open(&args[1])?;
        let mut engine = Engine::from_gguf(&card, &mut file, limits, Some(layers))?;
        let table0: Vec<u32> = (0..blocks_per_seat as u32).collect();
        let mut table1: Vec<u32> = (0..8).collect();
        table1.extend(40..40 + (blocks_per_seat as u32 - 8));
        engine.set_table_row(0, &table0)?;
        engine.set_table_row(1, &table1)?;
        let page_bytes = usize::try_from(engine.snapshot_page_bytes())?;
        let record = engine.record_page(page_bytes)?;
        let mut checks = 0;
        for (cut, then) in [(32u32, 32u32), (64, 64), (128, 16), (96, 100)] {
            engine.reset_slot(0)?;
            engine.reset_slot(1)?;
            engine.step(&prompt(0, 0, cut, 3), cut as usize)?;
            let sync = engine.snapshot_slot(0)?;
            // the record under test, queued without waiting, the seat moving on at once
            let copy = engine.snapshot_slot_record(0, &record, 0)?;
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
            copy.synchronize()?;
            let mut held = vec![0u8; page_bytes];
            record.read(&mut held)?;
            let differing = sync.iter().zip(&held).filter(|(a, b)| a != b).count();
            assert_eq!(sync.len(), held.len());
            assert_eq!(
                differing, 0,
                "cut {cut}: the record differs from the state at the call in {differing} bytes"
            );
            // hit == cold with the restore queued from the record and the seat's steps right behind it
            engine.reset_slot(0)?;
            engine.reset_slot(1)?;
            engine.step(&prompt(0, 0, cut, 3), cut as usize)?;
            let step_of = |slot: u32, step: u32| StepRow {
                slot,
                token: if step == 0 { 4242 } else { 3000 + step },
                position: cut + step,
            };
            let mut cold = Vec::new();
            for step in 0..4 {
                engine.step(&[step_of(0, step)], 1)?;
                cold.push(engine.logits(0)?);
            }
            engine.reset_slot(1)?;
            let restore = engine.restore_slot_record(1, &record, 0)?;
            let mut hit = Vec::new();
            for step in 0..4 {
                engine.step(&[step_of(1, step)], 1)?;
                hit.push(engine.logits(0)?);
                if step == 0 {
                    restore.synchronize()?;
                }
            }
            for (step, (a, b)) in cold.iter().zip(&hit).enumerate() {
                let differing = a
                    .iter()
                    .zip(b)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    differing, 0,
                    "cut {cut}, step {step}: the seat restored from the record answers other logits in {differing} values"
                );
            }
            // a record that is too small is refused with the stream drained
            let small = engine.record_page(page_bytes / 2)?;
            assert!(engine.snapshot_slot_record(0, &small, 0).is_err());
            assert!(engine.restore_slot_record(1, &small, 0).is_err());
            checks += 1;
            println!(
                "cut {cut}: record equals the state at the call; restore from the record == cold over 4 steps ({} logits)",
                cold[0].len()
            );
        }
        // what a publication and an attach cost: the synchronous read against the queued device copy
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        engine.reset_slot(0)?;
        engine.step(&prompt(0, 0, 256, 3), 256)?;
        let (mut sync_ms, mut enqueue_ms, mut complete_ms) = (Vec::new(), Vec::new(), Vec::new());
        let (mut back_enqueue_ms, mut back_complete_ms) = (Vec::new(), Vec::new());
        for _ in 0..9 {
            let started = std::time::Instant::now();
            std::hint::black_box(engine.snapshot_slot(0)?);
            sync_ms.push(started.elapsed().as_secs_f64() * 1e3);
            let started = std::time::Instant::now();
            let copy = engine.snapshot_slot_record(0, &record, 0)?;
            enqueue_ms.push(started.elapsed().as_secs_f64() * 1e3);
            copy.synchronize()?;
            complete_ms.push(started.elapsed().as_secs_f64() * 1e3);
            let started = std::time::Instant::now();
            let copy = engine.restore_slot_record(1, &record, 0)?;
            back_enqueue_ms.push(started.elapsed().as_secs_f64() * 1e3);
            copy.synchronize()?;
            back_complete_ms.push(started.elapsed().as_secs_f64() * 1e3);
        }
        println!(
            "page {:.1} MB: synchronous read {:.1} ms; record copy enqueue {:.2} ms, complete after {:.2} ms; restore from the record enqueue {:.2} ms, complete after {:.2} ms (medians of 9)",
            page_bytes as f64 / 1e6,
            median(sync_ms),
            median(enqueue_ms),
            median(complete_ms),
            median(back_enqueue_ms),
            median(back_complete_ms)
        );
        println!("snapshot record: {checks} cells, all equal");
        Ok(())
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
