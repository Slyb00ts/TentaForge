// =============================================================================
// File: dflash_capture_check.rs
// Description: Writes the residual rows rank 0 of a tensor group captures for the DFlash drafter over one prompt chunk
//              (`--out`), so that two runs can be compared byte for byte (the pass runs its reductions by rows
//              from 64 rows, and the residual rows are gathered to rank 0 after each captured layer). It then attaches a drafter
//              cut for another vocabulary, which must be refused with the group's drafter still working.
// Example: cargo run --release -p tenta-backend-nvidia --example dflash_capture_check -- <gguf> <drafter dir> <ids file> --cards 0,1 --out <file>
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, fs, path::Path};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, StepRow},
        tp::TensorGroup,
    };
    use tenta_serving::dflash::DFlashImage;

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let (mut cards, mut out) = (vec![0u32, 1], String::new());
        let mut it = args[4..].iter();
        while let Some(flag) = it.next() {
            let value = it.next().ok_or("a flag needs a value")?;
            match flag.as_str() {
                "--cards" => {
                    cards = value
                        .split(',')
                        .map(|s| s.trim().parse())
                        .collect::<Result<_, _>>()?
                }
                "--out" => out = value.clone(),
                other => return Err(format!("unknown argument {other}").into()),
            }
        }
        let config = fs::read(format!("{}/config.json", args[2]))?;
        let weights = fs::read(format!("{}/model.safetensors", args[2]))?;
        let image =
            DFlashImage::convert_dflash2(&config, &weights, 16).map_err(|e| format!("{e:?}"))?;
        let tokens: Vec<u32> = fs::read_to_string(&args[3])?
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .map(|t| t.parse().unwrap())
            .collect();
        let rows = tokens.len();
        let max_blocks = (rows + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: 2 * max_blocks,
            max_blocks,
            max_rows: rows.max(256),
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let driver = Driver::load()?;
        let opened = cards
            .iter()
            .map(|&o| driver.open(o))
            .collect::<Result<Vec<_>, _>>()?;
        let mut group = TensorGroup::<Engine>::load(&opened, Path::new(&args[1]), limits, None)?;
        for slot in 0..2 {
            let row: Vec<u32> = (0..max_blocks)
                .map(|b| (slot * max_blocks + b) as u32)
                .collect();
            group.set_table_row(slot, &row)?;
        }
        group.attach_dflash(&image.shape, &image.bytes)?;
        let steps: Vec<StepRow> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| StepRow {
                slot: 0,
                token: *t,
                position: i as u32,
            })
            .collect();
        group.step(&steps, rows)?;
        fs::write(&out, group.dflash_capture_read(rows)?)?;
        println!(
            "captured {rows} rows of {} layers into {out}",
            image.shape.target_layers.len()
        );
        // a refused attach has no effect: the drafter the group has keeps working
        let mut other = image.shape.clone();
        other.vocabulary += 1;
        if group.attach_dflash(&other, &image.bytes).is_ok() {
            return Err("a drafter cut for another vocabulary was attached".into());
        }
        if group.dflash_block() == 0 || !group.dflash_can_draft(0, rows) {
            return Err("a refused attach took the group's drafter away".into());
        }
        let drafted = group.dflash_draft_one(0, tokens[rows - 1], 7)?;
        println!(
            "a refused re-attach left the drafter working: {} proposals",
            drafted.len()
        );
        Ok(())
    }
}

/// These instruments drive NVIDIA cards through the Linux driver layer.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
