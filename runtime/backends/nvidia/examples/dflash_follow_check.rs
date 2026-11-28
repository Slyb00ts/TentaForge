// =============================================================================
// File: dflash_follow_check.rs
// Description: The drafter's follow staged against the drafter's follow made at every step, bit for bit. One engine (the target and a drafter), four seats, one scripted
//              series of passes - prompt chunks of several lengths, rounds of decode steps over a changing set of seats, multi-row passes of one seat (a verify's shape),
//              a seat that starts a new sequence and a seat whose rows stop for a while - with drafts asked at scripted points, run twice from position zero: once with the
//              staging off (every pass projected at once) and once on. The proposals of every draft and the exported context of every seat at the end must be equal bytes.
// Example: cargo run --release -p tenta-backend-nvidia --example dflash_follow_check -- <gguf> <drafter dir with config.json and model.safetensors> [rounds] [seed]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, fs};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{DraftSeat, Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };
    use tenta_serving::dflash::DFlashImage;

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    /// A small deterministic generator.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    const SEATS: usize = 10;

    /// One series from position zero; the proposals asked for and the final exports are returned.
    #[allow(clippy::type_complexity)]
    fn series(engine: &mut Engine, rounds: usize, seed: u64) -> R<(Vec<Vec<u32>>, Vec<Vec<u8>>)> {
        let mut rng = Rng(seed);
        // a new sequence in every seat: the target's recurrent state restarts as well
        for slot in 0..SEATS {
            engine.reset_slot(slot)?;
        }
        let token = |rng: &mut Rng| 1 + rng.below(200_000) as u32;
        let mut position = [0usize; SEATS];
        let mut proposals: Vec<Vec<u32>> = Vec::new();
        // the prompts: a different length a seat, in chunks of up to 64
        for slot in 0..SEATS {
            let length = [70usize, 130, 33, 200][slot % 4] + 7 * (slot / 4);
            let mut done = 0;
            while done < length {
                let chunk = (length - done).min(64);
                let rows: Vec<StepRow> = (0..chunk)
                    .map(|i| StepRow {
                        slot: slot as u32,
                        token: token(&mut rng),
                        position: (done + i) as u32,
                    })
                    .collect();
                engine.step(&rows, rows.len())?;
                done += chunk;
            }
            position[slot] = length;
        }
        let mut live = [true; SEATS];
        for round in 0..rounds {
            // the seats of this round: a changing set (a seat may stop for several rounds, which leaves its context where it stood)
            if round % 7 == 3 {
                live[rng.below(SEATS as u64) as usize] ^= true;
                if !live.iter().any(|on| *on) {
                    live[0] = true;
                }
            }
            let seats: Vec<usize> = (0..SEATS).filter(|slot| live[*slot]).collect();
            // rounds 30..110 are decode steps alone, so the staging buffer fills and is flushed for want of room
            let stretch = (30..110).contains(&round);
            match if stretch { 5 } else { rng.below(10) } {
                // a verify's shape: several rows of one seat
                0 | 1 => {
                    let slot = seats[rng.below(seats.len() as u64) as usize];
                    let count = 2 + rng.below(6) as usize;
                    let rows: Vec<StepRow> = (0..count)
                        .map(|i| StepRow {
                            slot: slot as u32,
                            token: token(&mut rng),
                            position: (position[slot] + i) as u32,
                        })
                        .collect();
                    engine.step(&rows, rows.len())?;
                    position[slot] += count;
                }
                // a draft of the seats that can, then the decode step
                _ => {
                    if round % 5 == 2 && !stretch {
                        let asked: Vec<DraftSeat> = seats
                            .iter()
                            .filter(|slot| engine.dflash_can_draft(**slot, position[**slot]))
                            .map(|slot| DraftSeat {
                                slot: *slot as u32,
                                anchor: token(&mut rng),
                            })
                            .collect();
                        if !asked.is_empty() {
                            proposals.extend(engine.dflash_draft(&asked, 7)?);
                        }
                    }
                    let rows: Vec<StepRow> = seats
                        .iter()
                        .map(|slot| StepRow {
                            slot: *slot as u32,
                            token: token(&mut rng),
                            position: position[*slot] as u32,
                        })
                        .collect();
                    engine.step(&rows, 1)?;
                    for slot in &seats {
                        position[*slot] += 1;
                    }
                }
            }
        }
        let mut exports = Vec::new();
        for slot in 0..SEATS {
            exports.push(engine.dflash_context_export(slot)?);
        }
        Ok((proposals, exports))
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let mut file = GgufFile::open(&args[1])?;
        let config = fs::read(format!("{}/config.json", args[2]))?;
        let weights = fs::read(format!("{}/model.safetensors", args[2]))?;
        let rounds: usize = args.get(3).map_or(120, |s| s.parse().unwrap());
        let seed: u64 = args.get(4).map_or(7, |s| s.parse().unwrap());
        let image =
            DFlashImage::convert_dflash2(&config, &weights, 16).map_err(|e| format!("{e:?}"))?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let blocks = 48usize;
        let limits = EngineLimits {
            seats: SEATS,
            pool_blocks: SEATS * blocks,
            max_blocks: blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = Engine::from_gguf(&card, &mut file, limits, None)?;
        for slot in 0..SEATS {
            let row: Vec<u32> = (0..blocks as u32)
                .map(|b| slot as u32 * blocks as u32 + b)
                .collect();
            engine.set_table_row(slot, &row)?;
        }
        engine.attach_dflash(&image.shape, &image.bytes)?;
        for run in 0..3u64 {
            let seed = seed + run;
            engine.dflash_set_follow_deferral(false)?;
            let (reference_drafts, reference_exports) = series(&mut engine, rounds, seed)?;
            // the control: the same series again with the staging off must reproduce itself
            let (again_drafts, again_exports) = series(&mut engine, rounds, seed)?;
            println!(
                "control (staging off twice): proposals equal={}, contexts equal={}",
                reference_drafts == again_drafts,
                reference_exports == again_exports
            );
            for (slot, (x, y)) in reference_exports.iter().zip(&again_exports).enumerate() {
                let first = x.iter().zip(y).position(|(a, b)| a != b);
                let rows = u64::from_le_bytes(x[..8].try_into().unwrap());
                let end = u64::from_le_bytes(x[8..16].try_into().unwrap());
                let rows2 = u64::from_le_bytes(y[..8].try_into().unwrap());
                let end2 = u64::from_le_bytes(y[8..16].try_into().unwrap());
                println!(
                    "  seat {slot}: rows/end {rows}/{end} against {rows2}/{end2}, first differing byte {first:?}"
                );
            }
            engine.dflash_set_follow_deferral(true)?;
            let (staged_drafts, staged_exports) = series(&mut engine, rounds, seed)?;
            for (slot, (x, y)) in reference_exports.iter().zip(&staged_exports).enumerate() {
                let differing: Vec<usize> = x
                    .iter()
                    .zip(y)
                    .enumerate()
                    .filter(|(_, (a, b))| a != b)
                    .map(|(i, _)| i)
                    .collect();
                let row_bytes = 2048;
                let mut rows: Vec<usize> = differing
                    .iter()
                    .filter(|i| **i >= 16)
                    .map(|i| ((*i - 16) % (2048 * row_bytes)) / row_bytes)
                    .collect();
                rows.dedup();
                println!("  staged seat {slot}: positions differing (any plane) {rows:?}");
                println!(
                    "  staged seat {slot}: {} differing bytes, first {:?}, last {:?}",
                    differing.len(),
                    differing.first(),
                    differing.last()
                );
            }
            let drafts_equal = reference_drafts == staged_drafts;
            let exports_equal = reference_exports == staged_exports;
            println!(
                "seed {seed}: {} drafts, proposals equal={drafts_equal}; contexts of {} seats ({} bytes each) equal={exports_equal}",
                reference_drafts.len(),
                reference_exports.len(),
                reference_exports.first().map_or(0, Vec::len)
            );
            if !drafts_equal || !exports_equal {
                return Err("the staged follow differs from the follow made at every step".into());
            }
        }
        println!("equal");
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // the engine and the conversion are large: a thread with room (the main thread of a Windows process has one megabyte)
    std::thread::Builder::new()
        .stack_size(512 << 20)
        .spawn(|| real::main().map_err(|error| error.to_string()))?
        .join()
        .map_err(|_| "the check panicked")?
        .map_err(Into::into)
}

/// These instruments drive an NVIDIA card through the Linux driver layer.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
