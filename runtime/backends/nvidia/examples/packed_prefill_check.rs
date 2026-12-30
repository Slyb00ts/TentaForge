// =============================================================================
// File: packed_prefill_check.rs
// Description: Diagnostic: the chunks of several seats in one engine pass answer, bit for bit, what each chunk
//              answers alone, for the prompt row, a continuing chunk and the decode step that follows.
//              Both schedules must also refuse a recurrent continuation outside the delta group grid.
// Example: cargo run --release -p tenta-backend-nvidia --example packed_prefill_check -- <gguf>
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(clippy::needless_range_loop)]
mod real {
    use std::{env, time::Instant};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };

    const PACKED_CHECK_SEATS: usize = 8;
    const PACKED_CHECK_BLOCKS: u32 = 24;

    fn tokens(seed: u32, len: usize) -> Vec<u32> {
        (0..len as u32)
            .map(|n| 1000 + (seed * 7919 + n * 31 + n * n) % 5000)
            .collect()
    }

    fn rows_of(slot: u32, first: usize, tokens: &[u32]) -> Vec<StepRow> {
        tokens
            .iter()
            .enumerate()
            .map(|(n, token)| StepRow {
                slot,
                token: *token,
                position: (first + n) as u32,
            })
            .collect()
    }

    fn set_tables(engine: &mut Engine) -> Result<(), Box<dyn std::error::Error>> {
        for slot in 0..PACKED_CHECK_SEATS as u32 {
            let row: Vec<u32> = (0..PACKED_CHECK_BLOCKS)
                .map(|b| slot * PACKED_CHECK_BLOCKS + b)
                .collect();
            engine.set_table_row(slot as usize, &row)?;
            engine.reset_slot(slot as usize)?;
        }
        Ok(())
    }

    fn expect_group_origin(
        engine: &mut Engine,
        rows: &[StepRow],
        per_seat: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        const REFUSAL: &str = "group-origin: a prompt run of a recurrent model starts at position 100, \
                               not a multiple of 16:";
        match engine.step(rows, per_seat) {
            Err(error) if error.0.starts_with(REFUSAL) => Ok(()),
            Err(error) => Err(error.into()),
            Ok(()) => Err("accepted a recurrent continuation at position 100".into()),
        }
    }

    fn differing(a: &[f32], b: &[f32]) -> usize {
        assert!(!a.is_empty(), "missing logits");
        assert_eq!(a.len(), b.len(), "different logit counts");
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    }

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<String> = env::args().collect();
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let limits = EngineLimits {
            seats: PACKED_CHECK_SEATS,
            pool_blocks: PACKED_CHECK_SEATS * PACKED_CHECK_BLOCKS as usize,
            max_blocks: PACKED_CHECK_BLOCKS as usize,
            max_rows: 1024,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = Engine::from_gguf(&card, &mut file, limits, None)?;
        let mut bad = 0usize;
        for (count, len, second) in [
            (1usize, 128usize, 64usize),
            (2, 256, 32),
            (4, 128, 64),
            (8, 128, 48),
            (4, 96, 28),
            (4, 96, 32),
            (4, 100, 28),
        ] {
            let refuse = engine.recurrent() && len == 100;
            // alone
            set_tables(&mut engine)?;
            let mut solo_first = Vec::new();
            let mut solo_second = Vec::new();
            let mut solo_decode = Vec::new();
            for seat in 0..count {
                let t = tokens(seat as u32 + 1, len);
                engine.step(&rows_of(seat as u32, 0, &t), len)?;
                solo_first.push(engine.logits(len - 1)?);
                let u = tokens(seat as u32 + 50, second);
                let continued = rows_of(seat as u32, len, &u);
                if refuse {
                    expect_group_origin(&mut engine, &continued, second)?;
                    continue;
                }
                engine.step(&continued, second)?;
                solo_second.push(engine.logits(second - 1)?);
            }
            if !refuse {
                for seat in 0..count {
                    engine.step(
                        &[StepRow {
                            slot: seat as u32,
                            token: 1234,
                            position: (len + second) as u32,
                        }],
                        1,
                    )?;
                    solo_decode.push(engine.logits(0)?);
                }
            }
            // packed
            set_tables(&mut engine)?;
            let mut rows = Vec::new();
            for seat in 0..count {
                rows.extend(rows_of(seat as u32, 0, &tokens(seat as u32 + 1, len)));
            }
            let started = Instant::now();
            engine.step(&rows, len)?;
            let packed_time = started.elapsed();
            let mut diff = 0;
            for seat in 0..count {
                diff += differing(&engine.logits(seat * len + len - 1)?, &solo_first[seat]);
            }
            let mut rows = Vec::new();
            for seat in 0..count {
                rows.extend(rows_of(seat as u32, len, &tokens(seat as u32 + 50, second)));
            }
            if refuse {
                expect_group_origin(&mut engine, &rows, second)?;
                println!(
                    "{count} seats x {len} rows (+{second}): {diff} differing first logits, \
                     group-origin refused alone and packed"
                );
                bad += diff;
                continue;
            }
            engine.step(&rows, second)?;
            for seat in 0..count {
                diff += differing(
                    &engine.logits(seat * second + second - 1)?,
                    &solo_second[seat],
                );
            }
            let decode: Vec<StepRow> = (0..count)
                .map(|seat| StepRow {
                    slot: seat as u32,
                    token: 1234,
                    position: (len + second) as u32,
                })
                .collect();
            engine.step(&decode, 1)?;
            for seat in 0..count {
                diff += differing(&engine.logits(seat)?, &solo_decode[seat]);
            }
            println!(
                "{count} seats x {len} rows (+{second}): {diff} differing logits; packed first pass {:.1} ms",
                packed_time.as_secs_f64() * 1e3
            );
            bad += diff;
        }
        // a continuing chunk and a fresh one in one pass
        set_tables(&mut engine)?;
        let a = tokens(70, 96);
        let b = tokens(71, 64);
        let c = tokens(72, 64);
        engine.step(&rows_of(0, 0, &a), 96)?;
        engine.step(&rows_of(1, 0, &b), 64)?;
        let alone = {
            engine.step(&rows_of(0, 96, &c), 64)?;
            engine.logits(63)?
        };
        let fresh_alone = {
            engine.reset_slot(2)?;
            engine.step(&rows_of(2, 0, &c), 64)?;
            engine.logits(63)?
        };
        set_tables(&mut engine)?;
        engine.step(&rows_of(0, 0, &a), 96)?;
        let mut mixed = rows_of(0, 96, &c);
        mixed.extend(rows_of(2, 0, &c));
        engine.step(&mixed, 64)?;
        let mut diff = differing(&engine.logits(63)?, &alone);
        diff += differing(&engine.logits(127)?, &fresh_alone);
        println!("continuing + fresh chunk in one pass: {diff} differing logits");
        bad += diff;
        println!("total differing: {bad}");
        if bad != 0 {
            return Err(format!("{bad} packed-prefill logits differ from the chunks alone").into());
        }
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
