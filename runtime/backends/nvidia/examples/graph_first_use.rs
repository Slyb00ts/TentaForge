// =============================================================================
// File: graph_first_use.rs
// Description: Diagnostic: what a decode step of a row count costs while the count runs without a graph, on the step that
//              records its graph, and when it replays it, for several row counts. The recording step is the one whose
//              step the recorded graphs grew on: the first two counts past the padded list record at their first step
//              (a spare count is free), later ones after `GRAPH_RECORD_AFTER_STEPS` eager steps.
// Example: cargo run --release -p tenta-backend-nvidia --example graph_first_use -- <gguf> <layers or 0> <seats> <rows>...
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, time::Instant};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{Engine, EngineLimits, GRAPH_RECORD_AFTER_STEPS, StepRow},
        loader::GgufFile,
    };

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<String> = env::args().collect();
        let layers = args
            .get(2)
            .map(|s| s.parse().unwrap())
            .filter(|n: &usize| *n != 0);
        let mut file = GgufFile::open(&args[1])?;
        let card = Driver::load()?.open(0)?;
        let seats: usize = args.get(3).map_or(128, |v| v.parse().unwrap());
        let blocks = 4usize;
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * blocks,
            max_blocks: blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = Engine::from_gguf(&card, &mut file, limits, layers)?;
        for slot in 0..seats {
            let row: Vec<u32> = (0..blocks as u32)
                .map(|b| slot as u32 * blocks as u32 + b)
                .collect();
            engine.set_table_row(slot, &row)?;
        }
        engine.record_decode_graphs(seats)?;
        let step = |engine: &mut Engine, rows: usize| -> Result<f64, Box<dyn std::error::Error>> {
            let step: Vec<StepRow> = (0..rows)
                .map(|s| StepRow {
                    slot: s as u32,
                    token: 1000 + s as u32,
                    position: 20,
                })
                .collect();
            let started = Instant::now();
            engine.step(&step, 1)?;
            Ok(started.elapsed().as_secs_f64() * 1e3)
        };
        for rows in args[4..].iter().map(|v| v.parse::<usize>().unwrap()) {
            // the steps a count runs eagerly before its graph records, the step that records it (the one the recorded
            // graphs grew on, or none for a count already recorded or padded), and the steady ones
            let mut times = Vec::new();
            let mut recording = None;
            for at in 0..(GRAPH_RECORD_AFTER_STEPS as usize + 1 + 9) {
                let before = engine.recorded_graphs();
                times.push(step(&mut engine, rows)?);
                if recording.is_none() && engine.recorded_graphs() > before {
                    recording = Some(at);
                }
            }
            let steady_from = recording.map_or(1, |at| at + 1);
            let eager = recording
                .filter(|&at| at > 0)
                .map_or_else(|| "none".to_owned(), |_| format!("{:.1} ms", times[0]));
            let records = recording.map_or_else(
                || "none".to_owned(),
                |at| format!("step {at} {:.1} ms", times[at]),
            );
            let mut steady = times[steady_from..].to_vec();
            steady.sort_by(f64::total_cmp);
            println!(
                "{rows} rows: eager {eager}, recording {records}, steady {:.1} ms (recorded {}, dropped {})",
                steady[steady.len() / 2],
                engine.recorded_graphs(),
                engine.evicted_graphs()
            );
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
    eprintln!("graph_first_use drives an NVIDIA card; it runs on Linux and Windows only");
}
