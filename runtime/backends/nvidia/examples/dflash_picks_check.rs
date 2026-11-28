// =============================================================================
// File: dflash_picks_check.rs
// Description: Checks that a decode step's greedy pick records survive the drafter: with the DFlash drafter attached
//              and four seats stepping together, `step_picks` answers, for every row, the record
//              `GreedyPickRepr::of_row` makes of that row's logits (the drafter's own argmax must not overwrite
//              the records the step reads back).
// Example: cargo run --release -p tenta-backend-nvidia --example dflash_picks_check -- <gguf> <drafter dir> <ids file>
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, fs};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };
    use tenta_device::plugin::repr::GreedyPickRepr;
    use tenta_serving::dflash::DFlashImage;

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    const SEATS: usize = 4;

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let mut file = GgufFile::open(&args[1])?;
        let config = fs::read(format!("{}/config.json", args[2]))?;
        let weights = fs::read(format!("{}/model.safetensors", args[2]))?;
        let image =
            DFlashImage::convert_dflash2(&config, &weights, 16).map_err(|e| format!("{e:?}"))?;
        let prompt: Vec<u32> = fs::read_to_string(&args[3])?
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .map(|t| t.parse().unwrap())
            .take(64)
            .collect();
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let blocks = 8usize;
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
                .map(|b| (slot * blocks) as u32 + b)
                .collect();
            engine.set_table_row(slot, &row)?;
        }
        engine.attach_dflash(&image.shape, &image.bytes)?;
        for slot in 0..SEATS {
            let rows: Vec<StepRow> = prompt
                .iter()
                .enumerate()
                .map(|(i, t)| StepRow {
                    slot: slot as u32,
                    token: *t,
                    position: i as u32,
                })
                .collect();
            engine.step(&rows, rows.len())?;
        }
        let decode: Vec<StepRow> = (0..SEATS)
            .map(|slot| StepRow {
                slot: slot as u32,
                token: prompt[slot],
                position: prompt.len() as u32,
            })
            .collect();
        for round in 0..4 {
            let picks = engine.step_picks(&decode)?;
            for (row, record) in picks.iter().enumerate() {
                let expected = GreedyPickRepr::of_row(&engine.logits(row)?);
                let got = GreedyPickRepr {
                    token: record[0],
                    candidates: record[1],
                    value: record[2],
                    reserved: record[3],
                };
                if got != expected {
                    return Err(format!(
                        "round {round} row {row}: pick record {got:?} is not the row's {expected:?}"
                    )
                    .into());
                }
            }
        }
        println!("pick records equal the rows' picks with the drafter attached, {SEATS} seats");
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
