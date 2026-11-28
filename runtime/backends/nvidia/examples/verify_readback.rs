// =============================================================================
// File: verify_readback.rs
// Description: Diagnostic: what reading back the logits of a verify pass costs. A hybrid engine (first layers of the model) steps
//              `rows` decode rows, and the rows are read one at a time into the host (`Engine::logits`, what the verify word
//              does for every row of a pass) and with the greedy pick on the card (`Engine::greedy`), timed over repeats.
// Example: cargo run --release -p tenta-backend-nvidia --example verify_readback -- <gguf> [rows] [layers]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, time::Instant};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<String> = env::args().collect();
        let rows: usize = args.get(2).map_or(17, |v| v.parse().unwrap());
        let layers: usize = args.get(3).map_or(4, |v| v.parse().unwrap());
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let limits = EngineLimits {
            seats: rows,
            pool_blocks: rows * 4,
            max_blocks: 4,
            max_rows: rows,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = Engine::from_gguf(&card, &mut file, limits, Some(layers))?;
        for slot in 0..rows {
            engine.set_table_row(
                slot,
                &(0..4).map(|b| (slot * 4 + b) as u32).collect::<Vec<_>>(),
            )?;
        }
        let step: Vec<StepRow> = (0..rows)
            .map(|slot| StepRow {
                slot: slot as u32,
                token: 100 + slot as u32,
                position: 0,
            })
            .collect();
        engine.step(&step, 1)?;
        for repeat in 0..3 {
            let t = Instant::now();
            let mut sum = 0.0f32;
            for row in 0..rows {
                sum += engine.logits(row)?[0];
            }
            let read = t.elapsed();
            // the step word's road: one page-locked copy of every row into caller-owned rows, then the host's scan of each
            let width = engine.logits(0)?.len();
            let mut store = vec![0.0f32; rows * width];
            let t = Instant::now();
            {
                let mut into: Vec<&mut [f32]> = store.chunks_mut(width).collect();
                engine.logits_into(&mut into, 8)?;
            }
            let copied = t.elapsed();
            let t = Instant::now();
            let scanned: u32 = store
                .chunks(width)
                .map(|row| tenta_device::plugin::repr::GreedyPickRepr::of_row(row).token)
                .fold(0, u32::wrapping_add);
            let scan = t.elapsed();
            println!(
                "          one page-locked copy {:.2} ms, the host's scan of the rows {:.2} ms [{scanned}]",
                copied.as_secs_f64() * 1e3,
                scan.as_secs_f64() * 1e3
            );
            let t = Instant::now();
            let picks = engine.greedy(rows)?;
            let pick = t.elapsed();
            println!(
                "repeat {repeat}: {rows} rows of logits read one at a time {:.2} ms ({:.2} MB, {:.1} GB/s), the greedy picks {:.3} ms ({} ids) [{sum}]",
                read.as_secs_f64() * 1e3,
                rows as f64 * engine_row_bytes(&engine) / 1e6,
                rows as f64 * engine_row_bytes(&engine) / read.as_secs_f64() / 1e9,
                pick.as_secs_f64() * 1e3,
                picks.len()
            );
        }
        // the card's picks are the host's scan of the rows, bit for bit (what `verify_greedy` answers)
        let records = engine.greedy_picks(rows)?;
        for (row, record) in records.iter().enumerate() {
            let whole = tenta_device::plugin::repr::GreedyPickRepr::of_row(&engine.logits(row)?);
            assert_eq!(
                [whole.token, whole.candidates, whole.value, whole.reserved],
                *record,
                "row {row}"
            );
        }
        println!(
            "{} picks on the card equal the host's scan of their rows",
            records.len()
        );
        Ok(())
    }

    fn engine_row_bytes(engine: &Engine) -> f64 {
        engine.logits(0).map_or(0.0, |row| row.len() as f64 * 4.0)
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux or Windows and an NVIDIA card");
}
