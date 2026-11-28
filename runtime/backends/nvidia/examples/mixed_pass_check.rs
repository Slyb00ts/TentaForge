// =============================================================================
// File: mixed_pass_check.rs
// Description: Device check of the engine's mixed pass (`Engine::step_runs`): decode rows, a prompt chunk and a longer
//              run in ONE pass answer, bit for bit, what the words they stand for answer alone (a decode step of one
//              row, a chunk through `step`), and leave their seats in the same state (the next decode step of each seat
//              answers the same bits). Runs the reference words on slots 0-2 and the mixed pass on slots 4-6 with the
//              same tokens.
// Example: cargo run --release -p tenta-backend-nvidia --example mixed_pass_check -- <gguf>
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits, MixedRun, StepRow},
        loader::GgufFile,
    };
    let args: Vec<String> = env::args().collect();
    let mut file = GgufFile::open(&args[1])?;
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let max_blocks = 640usize.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize) + 2;
    let limits = EngineLimits {
        seats: 40,
        pool_blocks: 40 * max_blocks,
        max_blocks,
        max_rows: 512,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut engine = Engine::from_gguf(&card, &mut file, limits, None)?;
    for slot in 0..40u32 {
        let row: Vec<u32> = (0..max_blocks as u32)
            .map(|b| slot * max_blocks as u32 + b)
            .collect();
        engine.set_table_row(slot as usize, &row)?;
        engine.reset_slot(slot as usize)?;
    }
    let token = |i: usize| 1000 + ((i * 37 + i * i) % 20000) as u32;
    let rows_of = |slot: u32, first: usize, count: usize| -> Vec<StepRow> {
        (first..first + count)
            .map(|i| StepRow {
                slot,
                token: token(i),
                position: i as u32,
            })
            .collect()
    };
    // lengths: seat A decodes after a 40-token prefix; seat B is a 300-token chunk from scratch; seat C takes a 37-token
    // run after a 30-token prefix (past the verify bound of 32)
    let (a_prefix, b_len, c_prefix, c_run) = (40usize, 300usize, 32usize, 37usize);
    let decode_token = 4321u32;
    let bytes =
        |logits: Vec<f32>| -> Vec<u8> { logits.iter().flat_map(|v| v.to_le_bytes()).collect() };

    // the words alone, on slots 0-2
    engine.step(&rows_of(0, 0, a_prefix), a_prefix)?;
    engine.step(&rows_of(2, 0, c_prefix), c_prefix)?;
    engine.step(
        &[StepRow {
            slot: 0,
            token: decode_token,
            position: a_prefix as u32,
        }],
        1,
    )?;
    let ref_decode = bytes(engine.logits(0)?);
    engine.step(&rows_of(1, 0, b_len), b_len)?;
    let ref_chunk = bytes(engine.logits(b_len - 1)?);
    engine.step(&rows_of(2, c_prefix, c_run), c_run)?;
    let ref_run = bytes(engine.logits(c_run - 1)?);
    // each seat's next decode step: the state it was left in
    let next = |engine: &mut Engine,
                slot: u32,
                position: usize|
     -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        engine.step(
            &[StepRow {
                slot,
                token: 777,
                position: position as u32,
            }],
            1,
        )?;
        Ok(bytes(engine.logits(0)?))
    };
    let ref_next = [
        next(&mut engine, 0, a_prefix + 1)?,
        next(&mut engine, 1, b_len)?,
        next(&mut engine, 2, c_prefix + c_run)?,
    ];

    // the mixed pass, on slots 4-6
    engine.step(&rows_of(4, 0, a_prefix), a_prefix)?;
    engine.step(&rows_of(6, 0, c_prefix), c_prefix)?;
    let b_tokens: Vec<u32> = (0..b_len).map(token).collect();
    let c_tokens: Vec<u32> = (c_prefix..c_prefix + c_run).map(token).collect();
    let runs = [
        MixedRun {
            slot: 4,
            first: a_prefix as u32,
            tokens: &[decode_token],
            decode: true,
        },
        MixedRun {
            slot: 5,
            first: 0,
            tokens: &b_tokens,
            decode: false,
        },
        MixedRun {
            slot: 6,
            first: c_prefix as u32,
            tokens: &c_tokens,
            decode: false,
        },
    ];
    let heads = [0u32, b_len as u32, (b_len + c_run) as u32];
    engine.step_runs(&runs, &heads)?;
    let got = [
        bytes(engine.logits(0)?),
        bytes(engine.logits(1)?),
        bytes(engine.logits(2)?),
    ];
    let got_next = [
        next(&mut engine, 4, a_prefix + 1)?,
        next(&mut engine, 5, b_len)?,
        next(&mut engine, 6, c_prefix + c_run)?,
    ];
    let mut bad = 0;
    for (name, (a, b)) in [
        ("decode row beside a chunk", (&got[0], &ref_decode)),
        (
            "300-token chunk (run kernel against the chunk kernel)",
            (&got[1], &ref_chunk),
        ),
        ("37-token run past the verify bound", (&got[2], &ref_run)),
        (
            "next decode of the decode seat",
            (&got_next[0], &ref_next[0]),
        ),
        (
            "next decode of the chunk seat",
            (&got_next[1], &ref_next[1]),
        ),
        ("next decode of the run seat", (&got_next[2], &ref_next[2])),
    ] {
        let differing = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
        println!("{name}: {differing} differing bytes of {}", a.len());
        bad += differing;
    }
    println!(
        "{}",
        if bad == 0 {
            "ALL IDENTICAL"
        } else {
            "DIFFERENCES"
        }
    );
    if bad != 0 {
        return Err(format!(
            "{bad} differing bytes between the mixed pass and the words it stands for"
        )
        .into());
    }
    if args.iter().any(|a| a == "--time") {
        time_mixed(&mut engine)?;
    }
    Ok(())
}

/// Times one 256-token chunk beside `n` decode rows as separate words and as one mixed pass (slots 0 and 1..=n).
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn time_mixed(
    engine: &mut tenta_backend_nvidia::engine::Engine,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::engine::{MixedRun, StepRow};
    let token = |i: usize| 1000 + ((i * 37 + i * i) % 20000) as u32;
    let seats = 40usize;
    for n in [1usize, 8, 16, 32] {
        if n + 1 > seats {
            continue;
        }
        for slot in 1..=n as u32 {
            let rows: Vec<StepRow> = (0..16)
                .map(|i| StepRow {
                    slot,
                    token: token(i),
                    position: i as u32,
                })
                .collect();
            engine.step(&rows, 16)?;
        }
        let chunk: Vec<u32> = (0..256).map(token).collect();
        let decode = |engine: &mut tenta_backend_nvidia::engine::Engine| -> Result<(), Box<dyn std::error::Error>> {
            let rows: Vec<StepRow> = (1..=n as u32)
                .map(|slot| StepRow { slot, token: 55, position: 16 })
                .collect();
            engine.step(&rows, 1)?;
            Ok(())
        };
        let (mut separate, mut mixed) = (Vec::new(), Vec::new());
        for round in 0..4 {
            for slot in 1..=n as u32 {
                engine.reset_slot(slot as usize)?;
                let rows: Vec<StepRow> = (0..16)
                    .map(|i| StepRow {
                        slot,
                        token: token(i),
                        position: i as u32,
                    })
                    .collect();
                engine.step(&rows, 16)?;
            }
            engine.reset_slot(0)?;
            let rows: Vec<StepRow> = chunk
                .iter()
                .enumerate()
                .map(|(i, t)| StepRow {
                    slot: 0,
                    token: *t,
                    position: i as u32,
                })
                .collect();
            let t = Instant::now();
            engine.step_headless(&rows, 256)?;
            decode(engine)?;
            let a = t.elapsed().as_secs_f64() * 1e3;
            for slot in 1..=n as u32 {
                engine.reset_slot(slot as usize)?;
                let rows: Vec<StepRow> = (0..16)
                    .map(|i| StepRow {
                        slot,
                        token: token(i),
                        position: i as u32,
                    })
                    .collect();
                engine.step(&rows, 16)?;
            }
            engine.reset_slot(0)?;
            let mut runs = vec![MixedRun {
                slot: 0,
                first: 0,
                tokens: &chunk,
                decode: false,
            }];
            let decode_tokens = [55u32];
            for slot in 1..=n as u32 {
                runs.push(MixedRun {
                    slot,
                    first: 16,
                    tokens: &decode_tokens,
                    decode: true,
                });
            }
            let heads: Vec<u32> = (256..256 + n as u32).collect();
            let t = Instant::now();
            engine.step_runs(&runs, &heads)?;
            let b = t.elapsed().as_secs_f64() * 1e3;
            if round > 0 {
                separate.push(a);
                mixed.push(b);
            }
        }
        separate.sort_by(f64::total_cmp);
        mixed.sort_by(f64::total_cmp);
        println!(
            "256-token chunk + {n} decode rows: separate words {:.1} ms, one mixed pass {:.1} ms",
            separate[separate.len() / 2],
            mixed[mixed.len() / 2]
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
