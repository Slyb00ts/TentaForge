// =============================================================================
// File: dflash_engine.rs
// Description: Engine-level check of the DFlash 2 drafter: converts the pinned drafter, attaches it to the real target,
//              runs a prompt through the target (the drafter's context follows every pass), takes the target's own
//              greedy continuation as the truth, and measures how many of the drafter's proposals at each point
//              are the tokens the target chooses next.
// Example: cargo run --release -p tenta-backend-nvidia --example dflash_engine -- <gguf> <drafter dir> <ids file> [new tokens]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, fs, time::Instant};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };
    use tenta_serving::dflash::DFlashImage;

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    fn argmax(v: &[f32]) -> u32 {
        let mut best = 0;
        for (i, x) in v.iter().enumerate() {
            if *x > v[best] {
                best = i;
            }
        }
        best as u32
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let mut file = GgufFile::open(&args[1])?;
        let config = fs::read(format!("{}/config.json", args[2]))?;
        let weights = fs::read(format!("{}/model.safetensors", args[2]))?;
        let started = Instant::now();
        let image =
            DFlashImage::convert_dflash2(&config, &weights, 16).map_err(|e| format!("{e:?}"))?;
        println!(
            "drafter converted in {:.1} s ({} MB image)",
            started.elapsed().as_secs_f64(),
            image.bytes.len() >> 20
        );
        let prompt: Vec<u32> = fs::read_to_string(&args[3])?
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .map(|t| t.parse().unwrap())
            .collect();
        let new_tokens: usize = args.get(4).map_or(48, |s| s.parse().unwrap());
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let blocks = 80usize;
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
        for slot in 0..2 {
            let row: Vec<u32> = (0..blocks as u32)
                .map(|b| slot as u32 * blocks as u32 + b)
                .collect();
            engine.set_table_row(slot, &row)?;
        }
        engine.attach_dflash(&image.shape, &image.bytes)?;
        println!("block {} proposals", engine.dflash_block());
        // the prompt, in chunks of 256, then the target's own greedy continuation (slot 0)
        let mut position = 0usize;
        for chunk in prompt.chunks(256) {
            let rows: Vec<StepRow> = chunk
                .iter()
                .enumerate()
                .map(|(i, t)| StepRow {
                    slot: 0,
                    token: *t,
                    position: (position + i) as u32,
                })
                .collect();
            engine.step(&rows, rows.len())?;
            position += chunk.len();
        }
        let mut next =
            argmax(&engine.logits(prompt.chunks(256).last().map_or(0, <[u32]>::len) - 1)?);
        let mut truth = vec![next];
        for _ in 0..new_tokens {
            engine.step(
                &[StepRow {
                    slot: 0,
                    token: next,
                    position: position as u32,
                }],
                1,
            )?;
            position += 1;
            next = argmax(&engine.logits(0)?);
            truth.push(next);
        }
        // truth[i] is the target's choice after prompt + truth[..i]
        // Now a second seat replays: prompt, then each committed token, drafting before every step.
        let mut position = 0usize;
        for chunk in prompt.chunks(256) {
            let rows: Vec<StepRow> = chunk
                .iter()
                .enumerate()
                .map(|(i, t)| StepRow {
                    slot: 1,
                    token: *t,
                    position: (position + i) as u32,
                })
                .collect();
            engine.step(&rows, rows.len())?;
            position += chunk.len();
        }
        let mut matched = [0usize; 8];
        let mut rounds = 0usize;
        let mut draft_ms = 0.0;
        let mut i = 0usize;
        while i + 8 < truth.len() {
            // the anchor is truth[i] (the committed token not yet fed), the seat stands at `position`
            assert!(
                engine.dflash_can_draft(1, position),
                "the drafter lost the context at {position}"
            );
            let started = Instant::now();
            let proposals = engine.dflash_draft(
                &[tenta_backend_nvidia::engine::DraftSeat {
                    slot: 1,
                    anchor: truth[i],
                }],
                7,
            )?;
            draft_ms += started.elapsed().as_secs_f64() * 1e3;
            let p = &proposals[0];
            let mut ok = 0;
            while ok < p.len() && p[ok] == truth[i + 1 + ok] {
                ok += 1;
            }
            matched[ok] += 1;
            rounds += 1;
            if rounds <= 4 {
                println!(
                    "round {rounds}: anchor {} proposals {:?} truth {:?}",
                    truth[i],
                    p,
                    &truth[i + 1..i + 8]
                );
            }
            // feed the anchor and move one token (a plain step), so every position is drafted from
            engine.step(
                &[StepRow {
                    slot: 1,
                    token: truth[i],
                    position: position as u32,
                }],
                1,
            )?;
            position += 1;
            i += 1;
        }
        let total: usize = matched.iter().enumerate().map(|(k, c)| k * c).sum();
        println!(
            "{rounds} drafts, mean accepted proposals {:.2}, histogram {matched:?}, {:.1} ms a draft",
            total as f64 / rounds as f64,
            draft_ms / rounds as f64
        );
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
