// =============================================================================
// File: interior_snapshots.rs
// Description: Proof of the recurrent snapshots at the 256-row boundaries inside one wide prompt pass: seat A runs
//              rows (618, 1,000, 1,024, and 1,024 + 700 as two passes) as ONE pass per call; the page it keeps at
//              every 256 inside the last pass must equal, byte for byte, the state of a seat that ran that many
//              rows in passes of 256, and the final state and last-row logits must equal passes of 256 (the one-path rule:
//              the same bits whatever the pass width).
//              With a DFlash 2 drafter directory as the third argument the drafter is attached and its context
//              section at every boundary is compared the same way.
// Example: cargo run --release -p tenta-backend-nvidia --example interior_snapshots -- <gguf> [layers|0] [drafter dir]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::env;

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };

    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    fn logits_bytes(engine: &Engine, row: usize) -> Vec<u8> {
        engine
            .logits(row)
            .expect("logits")
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect()
    }

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<String> = env::args().collect();
        let layers = args
            .get(2)
            .map(|s| s.parse().unwrap())
            .filter(|layers| *layers > 0);
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let seats = 3usize;
        let blocks = 5120 / CUDA_POOL_BLOCK_POSITIONS as usize;
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * blocks,
            max_blocks: blocks,
            max_rows: 1024,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = Engine::from_gguf(&card, &mut file, limits, layers)?;
        for slot in 0..seats {
            let row: Vec<u32> = (0..blocks as u32)
                .map(|b| slot as u32 * blocks as u32 + b)
                .collect();
            engine.set_table_row(slot, &row)?;
        }
        let drafter = args.get(3).is_some();
        if let Some(dir) = args.get(3) {
            let config = std::fs::read(format!("{dir}/config.json"))?;
            let weights = std::fs::read(format!("{dir}/model.safetensors"))?;
            let image = tenta_serving::dflash::DFlashImage::convert_dflash2(&config, &weights, 16)
                .map_err(|e| format!("{e:?}"))?;
            engine.attach_dflash(&image.shape, &image.bytes)?;
            println!(
                "drafter attached, context section {} bytes",
                engine.dflash_context_bytes()
            );
        }
        let tokens: Vec<u32> = (0..5120u32)
            .map(|i| 1000 + (i.wrapping_mul(2_654_435_761) >> 12) % 20_000)
            .collect();
        let pass = |engine: &mut Engine, slot: u32, from: usize, to: usize| {
            let step: Vec<StepRow> = (from..to)
                .map(|p| StepRow {
                    slot,
                    token: tokens[p],
                    position: p as u32,
                })
                .collect();
            engine.step_prompt(&step, step.len(), false).expect("pass");
        };
        // the same rows as passes of 256 on seat 1, from a reset, up to `to`
        let reference = |engine: &mut Engine, to: usize| {
            engine.reset_slot(1).expect("reset");
            let mut from = 0;
            while from < to {
                let end = (from + 256).min(to);
                pass(engine, 1, from, end);
                from = end;
            }
        };
        let interior = engine.interior_snapshots();
        println!("interior snapshots available: {interior}");
        let mut failures = 0;
        // (passes of one seat in order): one short pass, one odd pass, a full pass then an odd tail, a full pass
        let cases: [&[(usize, usize)]; 5] = [
            &[(0, 618)],
            &[(0, 1000)],
            &[(0, 1024), (1024, 1724)],
            &[(0, 1024)],
            // the last pass slides the drafter's ring (4,096 positions) past its first 1,536
            &[
                (0, 1024),
                (1024, 2048),
                (2048, 3072),
                (3072, 4096),
                (4096, 5120),
            ],
        ];
        for passes in cases {
            engine.reset_slot(0)?;
            for &(from, to) in passes {
                pass(&mut engine, 0, from, to);
            }
            let (start, end) = *passes.last().unwrap();
            let logits_a = logits_bytes(&engine, end - start - 1);
            // the pages are taken before anything else runs on the card
            let mut pages = Vec::new();
            let mut contexts = Vec::new();
            if interior {
                let mut position = (start / 256 + 1) * 256;
                while position < end {
                    let rows = engine
                        .interior_rows(0, position as u64)
                        .expect("a boundary");
                    pages.push((position, engine.snapshot_interior(0, rows)?));
                    if drafter {
                        let started = std::time::Instant::now();
                        contexts.push(engine.dflash_context_export_at(0, position)?);
                        println!(
                            "  context section at {position} exported in {:.1} ms",
                            started.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    position += 256;
                }
                println!(
                    "  boundaries held: {:?}",
                    pages.iter().map(|p| p.0).collect::<Vec<_>>()
                );
            }
            let final_a = engine.snapshot_slot(0)?;
            let final_context = if drafter {
                engine.dflash_context_export(0)?
            } else {
                Vec::new()
            };
            println!(
                "passes {passes:?}: state hash {:016x} logits hash {:016x}",
                fnv(&final_a),
                fnv(&logits_a)
            );
            for (n, (position, page)) in pages.iter().enumerate() {
                reference(&mut engine, *position);
                let same = engine.snapshot_slot(1)? == *page;
                println!("  boundary {position}: interior page == passes of 256: {same}");
                failures += usize::from(!same);
                if drafter {
                    let same = engine.dflash_context_export(1)? == contexts[n];
                    println!("  boundary {position}: drafter context == passes of 256: {same}");
                    failures += usize::from(!same);
                }
            }
            reference(&mut engine, end);
            let last_rows = if end % 256 == 0 { 256 } else { end % 256 };
            let logits_b = logits_bytes(&engine, last_rows - 1);
            let state_same = final_a == engine.snapshot_slot(1)?;
            let logits_same = logits_a == logits_b;
            println!(
                "  final state == passes of 256: {state_same}; last-row logits equal: {logits_same}"
            );
            failures += usize::from(!state_same) + usize::from(!logits_same);
            if drafter {
                let same = final_context == engine.dflash_context_export(1)?;
                println!("  final drafter context == passes of 256: {same}");
                failures += usize::from(!same);
            }
        }
        if interior {
            // another seat's pass ends the staging, and so does the seat's own step
            engine.reset_slot(0)?;
            pass(&mut engine, 0, 0, 618);
            let before = engine.interior_rows(0, 512);
            let end_is_live = engine.interior_rows(0, 618);
            let other_seat = engine.interior_rows(1, 512);
            println!(
                "interior_rows 512 = {before:?}, at 618 = {end_is_live:?}, other seat = {other_seat:?}"
            );
            failures +=
                usize::from(before != Some(512) || end_is_live.is_some() || other_seat.is_some());
            engine.reset_slot(2)?;
            pass(&mut engine, 2, 0, 256);
            let stale = engine.interior_rows(0, 512).is_none();
            println!("staging forgotten after another seat's pass: {stale}");
            failures += usize::from(!stale);
            engine.reset_slot(0)?;
            pass(&mut engine, 0, 0, 618);
            engine.step(
                &[StepRow {
                    slot: 0,
                    token: 5,
                    position: 618,
                }],
                1,
            )?;
            let ended = engine.interior_rows(0, 512).is_none();
            println!("staging forgotten after the seat steps: {ended}");
            failures += usize::from(!ended);
        }
        if failures > 0 {
            return Err(format!("{failures} checks failed").into());
        }
        println!("all checks passed");
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

/// These instruments drive an NVIDIA card through the Linux driver layer.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
