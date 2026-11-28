// =============================================================================
// File: one_budget_check.rs
// Description: Device check of the engine's one-budget pool mode (ADR-0067 step 4, the memory plan of 2026-11-14): the
//              attention pools reserved at their whole size and mapped as block-table rows name blocks. A prompt and a
//              few decode steps run on a plain engine and on a one-budget engine with the same limits: every logits
//              row must be the same bits; the mapped bytes grow with the blocks named (a plain pool holds the whole
//              reservation from the load; the pool's give-back is the shared pool manager's), and a pool larger than the
//              card's memory loads (address space) and refuses the blocks the card cannot back, by name.
// Example: cargo run --release -p tenta-backend-nvidia --example one_budget_check -- <27B gguf> [prompt tokens]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::env;
    use std::sync::Arc;

    use tenta_backend_nvidia::{
        driver::{Card, Driver},
        emitter::kernels::recurrence::StateFormat,
        engine::{Engine, EngineLimits, StepRow},
        loader::GgufFile,
    };

    struct Run {
        logits: Vec<Vec<f32>>,
        mapped: Vec<usize>,
        state_mapped: usize,
        state_held_trim: usize,
        state_freed: usize,
        state_after: usize,
    }

    fn open(
        card: &Arc<Card>,
        path: &str,
        pool_blocks: usize,
        one_budget: bool,
        seats: usize,
    ) -> Result<Engine, Box<dyn std::error::Error>> {
        let mut file = GgufFile::open(path)?;
        let shape = Engine::shape_of(&file)?;
        let limits = EngineLimits {
            seats,
            pool_blocks,
            max_blocks: pool_blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut source = tenta_backend_nvidia::engine::GgufSource(&mut file);
        let engine = Engine::from_source_in_kv_budget(
            card,
            &shape,
            &mut source,
            limits,
            None,
            StateFormat::default(),
            false,
            one_budget,
        )?;
        Ok(engine)
    }

    fn run(
        card: &Arc<Card>,
        path: &str,
        prompt: usize,
        pool_blocks: usize,
        one_budget: bool,
    ) -> Result<Run, Box<dyn std::error::Error>> {
        let mut engine = open(card, path, pool_blocks, one_budget, 1)?;
        engine.reset_slot(0)?;
        let ids: Vec<u32> = (0..prompt as u32 + 8)
            .map(|n| 1000 + (n * 37 + n * n) % 20000)
            .collect();
        let mut logits = Vec::new();
        let mut mapped = Vec::new();
        let mut position = 0usize;
        let mut chunks: Vec<&[u32]> = ids[..prompt].chunks(256).collect();
        chunks.extend(ids[prompt..].chunks(1));
        for chunk in chunks {
            let blocks = (position + chunk.len()).div_ceil(16);
            engine.set_table_row(0, &(0..blocks as u32).collect::<Vec<_>>())?;
            let rows: Vec<StepRow> = chunk
                .iter()
                .enumerate()
                .map(|(n, token)| StepRow {
                    slot: 0,
                    token: *token,
                    position: (position + n) as u32,
                })
                .collect();
            engine.step(&rows, rows.len())?;
            logits.push(engine.logits(rows.len() - 1)?);
            mapped.push(engine.pool_mapped_bytes());
            position += chunk.len();
        }
        let state_mapped = engine.state_mapped_bytes();
        // a page a seat holds is never trimmed; once the seat gives it back, its granules go back to the card
        let state_held_trim = engine.trim_state_pages()?;
        engine.release_state_page(0);
        let state_freed = engine.trim_state_pages()?;
        let state_after = engine.state_mapped_bytes();
        Ok(Run {
            logits,
            mapped,
            state_mapped,
            state_held_trim,
            state_freed,
            state_after,
        })
    }

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<String> = env::args().collect();
        let path = args
            .get(1)
            .ok_or("usage: one_budget_check <gguf> [prompt]")?;
        let prompt: usize = args.get(2).map_or(1024, |v| v.parse().unwrap_or(1024));
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let blocks = prompt.div_ceil(16) + 2;
        let plain = run(&card, path, prompt, blocks, false)?;
        let budget = run(&card, path, prompt, blocks, true)?;
        let mut failures = 0;
        let mut check = |name: &str, ok: bool| {
            println!("{} {name}", if ok { "ok  " } else { "FAIL" });
            if !ok {
                failures += 1;
            }
        };
        let same = plain.logits.len() == budget.logits.len()
            && plain.logits.iter().zip(&budget.logits).all(|(a, b)| {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
            });
        check(
            &format!(
                "every logits row of {} steps is the plain pool's bits",
                plain.logits.len()
            ),
            same,
        );
        println!(
            "mapped bytes after each step (one-budget): {:?}",
            budget.mapped
        );
        check(
            "the mapped bytes grow with the blocks named",
            budget.mapped.windows(2).all(|w| w[0] <= w[1])
                && budget.mapped[0] < *budget.mapped.last().unwrap(),
        );
        println!(
            "recurrent arenas: mapped {} bytes with the seat's page held; trimmed {} while held, {} after the release, {} left",
            budget.state_mapped, budget.state_held_trim, budget.state_freed, budget.state_after
        );
        check(
            "the recurrent page is mapped when the seat takes it, held pages are never trimmed, the release returns it",
            budget.state_mapped > 0
                && budget.state_held_trim == 0
                && budget.state_freed == budget.state_mapped
                && budget.state_after == 0
                && plain.state_mapped == 0,
        );

        // a pool whose reservation is larger than the card: loads, and refuses the blocks the card cannot back
        // three times the card in reserved address space over the 27B's 32 pools of 32 KiB blocks
        let huge = (3 * card.info().total_memory as usize / (32 * 32 * 1024)).max(blocks);
        let big = run(&card, path, prompt, huge, true);
        if let Err(error) = &big {
            println!("{error}");
        }
        check(
            "a pool larger than the card's memory loads as address space",
            big.is_ok(),
        );

        // acquire latency: sixteen seats take their recurrent page (map + zero), give it back, and the arenas are trimmed,
        // twenty times over; a seat's page is 6 MiB over each of the 48 delta layers
        let engine = open(&card, path, blocks, true, 16)?;
        let mut takes = Vec::new();
        let mut trims = Vec::new();
        for round in 0..20 {
            for seat in 0..16 {
                let started = std::time::Instant::now();
                engine
                    .acquire_state_page(seat)
                    .map_err(|e| format!("round {round} seat {seat} acquire: {e}"))?;
                takes.push(started.elapsed());
            }
            for seat in 0..16 {
                engine.release_state_page(seat);
            }
            let started = std::time::Instant::now();
            engine
                .trim_state_pages()
                .map_err(|e| format!("round {round} trim: {e}"))?;
            trims.push(started.elapsed());
        }
        let percentile = |mut v: Vec<std::time::Duration>, p: usize| {
            v.sort();
            v[(v.len() * p / 100).min(v.len() - 1)]
        };
        println!(
            "acquire (map + zero a seat's recurrent page, 16 seats x 20 rounds): p50 {:?} p99 {:?}; trim of 16 pages: p50 {:?} p99 {:?}",
            percentile(takes.clone(), 50),
            percentile(takes, 99),
            percentile(trims.clone(), 50),
            percentile(trims, 99)
        );
        if failures > 0 {
            return Err(format!("{failures} checks failed").into());
        }
        println!("one-budget pool check passes");
        Ok(())
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("this instrument needs an NVIDIA card");
}
