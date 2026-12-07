// =============================================================================
// File: graph_memory.rs
// Description: Measures the card memory one recorded decode-step graph holds: the engine of a GGUF opened on one card,
//              then the decode graphs of row counts 1, 2, ... recorded one at a time (`record_decode_graphs`), the
//              card's free figure (`cuMemGetInfo`) read before and after each, and each graph's node count. Nothing
//              runs; synthetic limits.
// Example: cargo run --release -p tenta-backend-nvidia --example graph_memory -- <gguf> --seats 20 [--layers 16] [--ranks 2]
// =============================================================================

#[cfg(target_os = "linux")]
mod real {
    use std::{env, io};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{CUDA_POOL_BLOCK_POSITIONS, Engine, EngineLimits},
        loader::GgufFile,
        tp::TensorGroup,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let path = args
            .get(1)
            .ok_or_else(|| io::Error::other("a GGUF path first"))?;
        let (mut seats, mut layers, mut ranks) = (16usize, None, 1usize);
        let mut it = args[2..].iter();
        while let Some(flag) = it.next() {
            let value = it
                .next()
                .ok_or_else(|| io::Error::other(format!("{flag} needs a value")))?;
            match flag.as_str() {
                "--seats" => seats = value.parse()?,
                "--layers" => layers = Some(value.parse()?),
                "--ranks" => ranks = value.parse()?,
                other => return Err(format!("unknown argument {other}").into()),
            }
        }
        let max_blocks = 512usize.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * max_blocks,
            max_blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        if ranks > 1 {
            // every rank on the one card: each count's graphs of every rank, and the card memory they take together
            let cards = vec![card.clone(); ranks];
            let mut group =
                TensorGroup::<Engine>::load(&cards, std::path::Path::new(path), limits, layers)?;
            let first = card.free_memory()?;
            let mut before = first;
            for rows in 1..=seats {
                group.record_decode_graphs(rows)?;
                let after = card.free_memory()?;
                println!(
                    "ranks={ranks} rows={rows} nodes={:?} graphs_bytes={} total_bytes={}",
                    group.graph_nodes(rows as u32),
                    before.saturating_sub(after),
                    first.saturating_sub(after)
                );
                before = after;
            }
            return Ok(());
        }
        let mut file = GgufFile::open(path)?;
        let mut engine = Engine::from_gguf(&card, &mut file, limits, layers)?;
        println!(
            "graph_memory seats={seats} layers={:?} free after the load {} bytes",
            layers,
            card.free_memory()?
        );
        let first = card.free_memory()?;
        let mut before = first;
        for rows in 1..=seats {
            engine.record_decode_graphs(rows)?;
            let after = card.free_memory()?;
            println!(
                "rows={rows} nodes={} graph_bytes={} total_bytes={}",
                engine.graph_nodes(rows as u32).unwrap_or(0),
                before.saturating_sub(after),
                first.saturating_sub(after)
            );
            before = after;
        }
        let nodes = engine.graph_nodes(1).unwrap_or(0) as u64;
        println!(
            "next graph of {nodes} nodes estimated {} bytes from the graphs measured (fitted: {})",
            engine.graph_estimate(nodes),
            tenta_backend_nvidia::engine::graph_bytes_of_nodes(nodes)
        );
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

/// This instrument drives an NVIDIA card through the Linux driver layer.
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
