// =============================================================================
// File: dtoh_cost.rs
// Description: Diagnostic: device-to-host copy time by size.
// Example: cargo run --release -p tenta-backend-nvidia --example dtoh_cost
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::time::Instant;

    use tenta_backend_nvidia::driver::Driver;

    pub fn main() -> Result<(), Box<dyn std::error::Error>> {
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        for mb in [1usize, 3, 16, 64, 150] {
            let buffer = card.alloc(mb << 20)?;
            buffer.fill(1)?;
            let mut host = vec![1u8; mb << 20];
            for round in 0..2 {
                let started = Instant::now();
                buffer.read(&mut host)?;
                let s = started.elapsed().as_secs_f64();
                println!(
                    "{mb} MB round {round}: {:.2} ms, {:.2} GB/s",
                    s * 1e3,
                    (mb as f64 / 1024.0) / s
                );
            }
            let started = Instant::now();
            buffer.write(&host)?;
            let s = started.elapsed().as_secs_f64();
            println!(
                "{mb} MB write: {:.2} ms, {:.2} GB/s",
                s * 1e3,
                (mb as f64 / 1024.0) / s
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
