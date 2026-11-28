// =============================================================================
// File: snapshot_cost.rs
// Description: Diagnostic: the time to read a seat's recurrent snapshot page to the host and write it back.
// Example: cargo run --release -p tenta-backend-nvidia --example snapshot_cost -- <gguf>
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::{env, time::Instant};

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{Engine, EngineLimits},
        loader::GgufFile,
    };

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<String> = env::args().collect();
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let limits = EngineLimits {
            seats: 2,
            pool_blocks: 16,
            max_blocks: 8,
            max_rows: 16,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let engine = Engine::from_gguf(&card, &mut file, limits, None)?;
        println!("page {} MB", engine.snapshot_page_bytes() >> 20);
        for round in 0..3 {
            let started = Instant::now();
            let page = engine.snapshot_slot(0)?;
            let read = started.elapsed();
            let started = Instant::now();
            engine.restore_slot(1, &page)?;
            println!(
                "round {round}: read {:.1} ms, write {:.1} ms",
                read.as_secs_f64() * 1e3,
                started.elapsed().as_secs_f64() * 1e3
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
    eprintln!("this instrument needs Linux and an NVIDIA card");
}
