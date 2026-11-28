// =============================================================================
// File: dflash_head_split_check.rs
// Description: Checks that the drafter's candidates do not depend on how the target's head is cut: with the DFlash
//              drafter attached, the proposal rows of a draft are applied to the head whole and cut in 2, 4 and 8
//              blocks of rows (what the cards of a tensor group hold), and the merged sixteen candidates of every row
//              (indices and value bits) must be equal.
// Example: cargo run --release -p tenta-backend-nvidia --example dflash_head_split_check -- <gguf> <drafter dir>
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, fs};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{Engine, EngineLimits},
        loader::GgufFile,
    };
    use tenta_serving::dflash::DFlashImage;

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let mut file = GgufFile::open(&args[1])?;
        let config = fs::read(format!("{}/config.json", args[2]))?;
        let weights = fs::read(format!("{}/model.safetensors", args[2]))?;
        let image =
            DFlashImage::convert_dflash2(&config, &weights, 16).map_err(|e| format!("{e:?}"))?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let blocks = 8usize;
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: 2 * blocks,
            max_blocks: blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = Engine::from_gguf(&card, &mut file, limits, None)?;
        engine.attach_dflash(&image.shape, &image.bytes)?;
        let (rows, d) = (56usize, image.shape.model_dim);
        let mut state = 0x1234_5678_9ABC_DEF0_u64;
        for trial in 0..4 {
            let compact: Vec<u8> = (0..rows * d)
                .flat_map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let value = ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 6.0;
                    value.to_le_bytes()
                })
                .collect();
            let whole = engine.dflash_head_blocks(&compact, rows, 1)?;
            for cut in [2usize, 4, 8] {
                let cut_answer = engine.dflash_head_blocks(&compact, rows, cut)?;
                let same = whole.len() == cut_answer.len()
                    && whole
                        .iter()
                        .zip(&cut_answer)
                        .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits());
                if !same {
                    return Err(
                        format!("trial {trial}: {cut} blocks answer other candidates").into(),
                    );
                }
            }
        }
        println!(
            "the merged candidates equal the whole head's for 2, 4 and 8 blocks, {rows} rows, 4 trials"
        );
        Ok(())
    }
}

/// These instruments drive an NVIDIA card through the Linux driver layer.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
