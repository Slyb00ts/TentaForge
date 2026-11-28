// =============================================================================
// File: verify_check.rs
// Description: Device check of speculative verification on the engine: runs of proposed tokens on several seats
//              (one run of one token among them) verified in one pass answer, row for row, the logits of ordinary
//              single steps over the same tokens; after a commit that keeps a prefix of each run the seat answers
//              what ordinary steps over only the kept tokens answer, for the next two tokens (every bit).
// Example: [ENGINE_KV_E4M3=1] cargo run --release -p tenta-backend-nvidia --example verify_check -- <gguf> [layers]
// =============================================================================

#![allow(clippy::needless_range_loop)]
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {

    use std::env;

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, SpeculativeRun, StepRow},
        loader::GgufFile,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let layers = args.get(2).map_or(8, |s| s.parse().unwrap());
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let seats = 8usize;
        let per_seat_blocks = 8usize;
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * per_seat_blocks,
            max_blocks: per_seat_blocks,
            max_rows: 64,
            verify_lanes: 4,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = if env::var("ENGINE_KV_E4M3").is_ok_and(|v| v == "1") {
            // the E4M3 key/value cache: the same checks must hold over it
            let shape = Engine::shape_of(&file)?;
            tenta_backend_nvidia::engine::Engine::from_source_in_kv(
                &card,
                &shape,
                &mut tenta_backend_nvidia::engine::GgufSource(&mut file),
                limits,
                Some(layers),
                tenta_backend_nvidia::emitter::kernels::recurrence::StateFormat::F32,
                true,
            )?
        } else {
            Engine::from_gguf(&card, &mut file, limits, Some(layers))?
        };
        engine.enable_verify(limits.verify_lanes)?;
        for slot in 0..seats {
            let row: Vec<u32> = (0..per_seat_blocks as u32)
                .map(|b| slot as u32 * per_seat_blocks as u32 + b)
                .collect();
            engine.set_table_row(slot, &row)?;
        }
        let prompt = |slot: usize, n: usize| -> Vec<u32> {
            (0..n)
                .map(|i| 1000 + (slot as u32 * 131 + i as u32 * 17) % 4000)
                .collect()
        };
        let proposals: [Vec<u32>; 3] = [vec![7, 11, 13, 17], vec![23, 29, 31], vec![37]];
        // seats 0..3 are verified; seats 4..7 are the ordinary reference with the same prompts
        let lens = [9usize, 14, 5];
        for i in 0..3 {
            for slot in [i, i + 4] {
                engine.reset_slot(slot)?;
                let p = prompt(i, lens[i]);
                for (pos, token) in p.iter().enumerate() {
                    engine.step(
                        &[StepRow {
                            slot: slot as u32,
                            token: *token,
                            position: pos as u32,
                        }],
                        1,
                    )?;
                }
            }
        }
        // the ordinary reference logits, token by token, kept as bits
        let mut want: Vec<Vec<Vec<u32>>> = vec![Vec::new(); 3];
        for i in 0..3 {
            for (t, token) in proposals[i].iter().enumerate() {
                engine.step(
                    &[StepRow {
                        slot: (i + 4) as u32,
                        token: *token,
                        position: (lens[i] + t) as u32,
                    }],
                    1,
                )?;
                want[i].push(engine.logits(0)?.iter().map(|v| v.to_bits()).collect());
            }
        }
        let runs: Vec<SpeculativeRun> = (0..3)
            .map(|i| SpeculativeRun {
                slot: i as u32,
                first: lens[i] as u32,
                tokens: proposals[i].clone(),
            })
            .collect();
        engine.verify_step(&runs)?;
        let mut row = 0;
        let mut bad = 0;
        for i in 0..3 {
            for t in 0..proposals[i].len() {
                let got: Vec<u32> = engine.logits(row)?.iter().map(|v| v.to_bits()).collect();
                if got != want[i][t] {
                    bad += 1;
                }
                row += 1;
            }
        }
        println!("verify rows differing from ordinary single steps: {bad} of {row}");
        if bad != 0 {
            return Err(format!("{bad} of {row} verify rows differ from ordinary steps").into());
        }
        // keep 2 of 4, 3 of 3 (all), and the run of one is not pending
        let pending = [
            engine.verify_pending(0),
            engine.verify_pending(1),
            engine.verify_pending(2),
        ];
        println!("pending: {pending:?} (the run of one token must not be)");
        if pending != [true, true, false] {
            return Err(
                format!("verify-pending flags are {pending:?}, not [true, true, false]").into(),
            );
        }
        engine.commit_verified(&[(0, 2), (1, 3)])?;
        // ordinary continuation: seat 4 after only 2 of its 4 proposals is a fresh path
        engine.reset_slot(4)?;
        for (pos, token) in prompt(0, lens[0]).iter().enumerate() {
            engine.step(
                &[StepRow {
                    slot: 4,
                    token: *token,
                    position: pos as u32,
                }],
                1,
            )?;
        }
        for (t, token) in proposals[0].iter().take(2).enumerate() {
            engine.step(
                &[StepRow {
                    slot: 4,
                    token: *token,
                    position: (lens[0] + t) as u32,
                }],
                1,
            )?;
        }
        let mut bad_next = 0;
        for (t, token) in [41u32, 43].iter().enumerate() {
            let position = (lens[0] + 2 + t) as u32;
            engine.step(
                &[StepRow {
                    slot: 4,
                    token: *token,
                    position,
                }],
                1,
            )?;
            let reference: Vec<u32> = engine.logits(0)?.iter().map(|v| v.to_bits()).collect();
            engine.step(
                &[StepRow {
                    slot: 0,
                    token: *token,
                    position,
                }],
                1,
            )?;
            let got: Vec<u32> = engine.logits(0)?.iter().map(|v| v.to_bits()).collect();
            if got != reference {
                bad_next += 1;
            }
        }
        // seat 1 kept all three: its continuation equals the reference seat 5 which ran all three ordinarily
        for (t, token) in [47u32, 53].iter().enumerate() {
            let position = (lens[1] + 3 + t) as u32;
            engine.step(
                &[StepRow {
                    slot: 5,
                    token: *token,
                    position,
                }],
                1,
            )?;
            let reference: Vec<u32> = engine.logits(0)?.iter().map(|v| v.to_bits()).collect();
            engine.step(
                &[StepRow {
                    slot: 1,
                    token: *token,
                    position,
                }],
                1,
            )?;
            let got: Vec<u32> = engine.logits(0)?.iter().map(|v| v.to_bits()).collect();
            if got != reference {
                bad_next += 1;
            }
        }
        println!("continuations after a commit differing from ordinary steps: {bad_next} of 4");
        if bad_next != 0 {
            return Err(format!("{bad_next} of 4 continuations differ from ordinary steps").into());
        }
        let _ = CUDA_POOL_BLOCK_POSITIONS;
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
