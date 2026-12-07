// =============================================================================
// File: dflash_pass_check.rs
// Description: Checks that the pass a tensor group chooses for a step (the drafter's pass or the plain pass) changes
//              no bit of a row: with the DFlash drafter attached, one request is prefilled and decoded greedily alone
//              and beside three other decoding seats, with the plain pass forced, the drafter's pass forced and the
//              group's own choice, and the logits bits of every step of the request must be equal across the six runs.
// Example: cargo run --release -p tenta-backend-nvidia --example dflash_pass_check -- <gguf> <drafter dir> <ids file> --cards 0,1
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

    const SEATS: usize = 4;
    const DECODE_STEPS: usize = 12;

    fn argmax(row: &[f32]) -> u32 {
        let mut best = 0usize;
        for (i, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = i;
            }
        }
        best as u32
    }

    /// The logits bits of the request's prefill row and of each of its decode steps.
    fn run(
        group: &mut TensorGroup<Engine>,
        tokens: &[u32],
        beside: bool,
        pass: Option<bool>,
    ) -> R<(Vec<Vec<u32>>, bool)> {
        group.force_pass(pass);
        let mut drafter_steps = true;
        for slot in 0..SEATS {
            group.reset_slot(slot)?;
        }
        let rows = tokens.len();
        let prefill: Vec<StepRow> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| StepRow {
                slot: 0,
                token: *t,
                position: i as u32,
            })
            .collect();
        group.step(&prefill, rows)?;
        drafter_steps &= group.last_pass_is_drafter();
        let mut bits = Vec::new();
        let mut last = group.logits(rows - 1)?;
        bits.push(last.iter().map(|v| v.to_bits()).collect());
        let mut token = argmax(&last);
        for step in 0..DECODE_STEPS {
            let mut decode = vec![StepRow {
                slot: 0,
                token,
                position: (rows + step) as u32,
            }];
            if beside {
                for other in 1..SEATS {
                    decode.push(StepRow {
                        slot: other as u32,
                        token: (1000 + 17 * other + step) as u32,
                        position: step as u32,
                    });
                }
            }
            group.step(&decode, 1)?;
            drafter_steps &= group.last_pass_is_drafter();
            last = group.logits(0)?;
            bits.push(last.iter().map(|v| v.to_bits()).collect());
            token = argmax(&last);
        }
        Ok((bits, drafter_steps))
    }

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        if args.len() < 4 {
            return Err(
                "usage: dflash_pass_check <gguf> <drafter dir> <ids file> [--cards 0,1]".into(),
            );
        }
        let mut cards = vec![0u32, 1];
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
        let max_blocks = (rows + DECODE_STEPS + 64).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let limits = EngineLimits {
            seats: SEATS,
            pool_blocks: SEATS * max_blocks,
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
        for slot in 0..SEATS {
            let row: Vec<u32> = (0..max_blocks)
                .map(|b| (slot * max_blocks + b) as u32)
                .collect();
            group.set_table_row(slot, &row)?;
        }
        group.attach_dflash(&image.shape, &image.bytes)?;
        let mut reference: Option<Vec<Vec<u32>>> = None;
        let mut failed = false;
        for beside in [false, true] {
            for pass in [Some(false), Some(false), Some(true), None] {
                let (bits, drafter_steps) = run(&mut group, &tokens, beside, pass)?;
                if let Some(forced) = pass
                    && drafter_steps != forced
                {
                    return Err("a forced pass was not the pass that ran".into());
                }
                let name = format!(
                    "beside={beside} pass={}",
                    match pass {
                        Some(true) => "drafter",
                        Some(false) => "plain",
                        None => "group",
                    }
                );
                match &reference {
                    None => {
                        println!("{name}: reference ({} steps)", bits.len());
                        reference = Some(bits);
                    }
                    Some(first) => {
                        let different = first.iter().zip(&bits).position(|(a, b)| a != b);
                        match different {
                            None => println!("{name}: equal"),
                            Some(step) => {
                                println!("{name}: DIFFERENT at step {step}");
                                failed = true;
                            }
                        }
                    }
                }
            }
        }
        if failed {
            return Err("a pass choice changed the bits of a row".into());
        }
        // the drafter's proposals after the same decode steps do not depend on whether the group stages its follow
        let mut proposals = Vec::new();
        for staged in [false, true] {
            group.dflash_set_follow_deferral(staged)?;
            group.force_pass(Some(true));
            // a different prompt first, so that the rings hold other rows than the ones the check follows
            let other: Vec<StepRow> = tokens
                .iter()
                .rev()
                .enumerate()
                .map(|(i, t)| StepRow {
                    slot: 0,
                    token: *t,
                    position: i as u32,
                })
                .collect();
            group.step(&other, rows)?;
            for slot in 0..SEATS {
                group.reset_slot(slot)?;
            }
            let prefill: Vec<StepRow> = tokens
                .iter()
                .enumerate()
                .map(|(i, t)| StepRow {
                    slot: 0,
                    token: *t,
                    position: i as u32,
                })
                .collect();
            group.step(&prefill, rows)?;
            let mut token = argmax(&group.logits(rows - 1)?);
            let mut drafted = Vec::new();
            let mut contexts = Vec::new();
            for step in 0..DECODE_STEPS {
                let decode = [StepRow {
                    slot: 0,
                    token,
                    position: (rows + step) as u32,
                }];
                group.step(&decode, 1)?;
                token = argmax(&group.logits(0)?);
                if step % 4 == 3 {
                    // staged steps wait before a draft and are applied by it
                    if staged != (group.dflash_staged_rows() > 0) {
                        return Err("the follow is staged exactly when staging is on".into());
                    }
                    drafted.push(group.dflash_draft_one(0, token, 7)?);
                    if group.dflash_staged_rows() != 0 {
                        return Err("a draft left staged steps unapplied".into());
                    }
                    contexts.push(group.dflash_context_export(0)?);
                }
            }
            proposals.push((drafted, contexts));
        }
        if proposals[0].0.iter().any(Vec::is_empty) || proposals[0].1.iter().any(Vec::is_empty) {
            return Err("a draft or a context export was empty".into());
        }
        if proposals[0] != proposals[1] {
            return Err("staging the drafter's follow changed its proposals or its context".into());
        }
        println!("the drafter's proposals and context are the same with the follow staged or not");
        println!("every pass choice gives the same bits");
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
