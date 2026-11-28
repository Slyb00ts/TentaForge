// =============================================================================
// File: limits_probe.rs
// Description: Diagnostic: opens the engine of a GGUF file with the limits of a server (seats, pool blocks, rows) and
//              prints the working set the engine declares or the refusal.
// Example: cargo run --release -p tenta-backend-nvidia --example limits_probe -- <gguf> [seats] [pool blocks] [rows]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::env;

    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{Engine, EngineLimits, honoured_verify_lanes},
        loader::GgufFile,
    };

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<String> = env::args().collect();
        let num = |i: usize, d: usize| args.get(i).map_or(d, |s| s.parse().unwrap_or(d));
        let mut file = GgufFile::open(&args[1])?;
        let shape = Engine::shape_of(&file)?;
        let limits = EngineLimits {
            seats: num(2, 128),
            pool_blocks: num(3, 16384),
            max_blocks: 128,
            max_rows: num(4, 1024),
            verify_lanes: honoured_verify_lanes(num(2, 128), None),
            state_pages: 0,
            attention_accumulate: None,
        };
        println!("declared working bytes {}", shape.working_bytes(&limits));
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        match Engine::from_gguf(&card, &mut file, limits, None) {
            Ok(_) => println!("opened"),
            Err(error) => println!("refused: {error}"),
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
