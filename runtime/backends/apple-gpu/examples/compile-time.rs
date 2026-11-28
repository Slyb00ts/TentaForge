// =============================================================================
// File: compile-time.rs
// Description: Diagnostic: how long the Metal compiler takes to build each named pipeline of the shipped kernel sources, so a kernel that makes start-up slow is found by name.
// Example: cargo run --release -p tenta-backend-apple-gpu --features apple-gpu --example compile-time
// =============================================================================
//! **Diagnostic, not a gate result.**

use std::process::ExitCode;
use std::time::Instant;

use tenta_backend_apple_gpu::device::MetalDevice;
use tenta_backend_apple_gpu::kernels::{KERNEL_SOURCE, MPP_SOURCE};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("compile-time: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let device = MetalDevice::open_default().map_err(|e| e.to_string())?;
    let combined = format!("{KERNEL_SOURCE}\n{MPP_SOURCE}");
    let started = Instant::now();
    let library = device.compile(&combined).map_err(|e| e.to_string())?;
    println!("library: {:.2} s", started.elapsed().as_secs_f64());
    let mut names = Vec::new();
    for source in [KERNEL_SOURCE, MPP_SOURCE] {
        let mut rest = source;
        while let Some(at) = rest.find("kernel void ") {
            rest = &rest[at + "kernel void ".len()..];
            let end = rest.find('(').unwrap_or(0);
            let name = rest[..end].trim().to_owned();
            if !name.contains('<') && !name.is_empty() {
                names.push(name);
            }
        }
        let mut rest = source;
        while let Some(at) = rest.find("host_name(\"") {
            rest = &rest[at + "host_name(\"".len()..];
            let end = rest.find('"').unwrap_or(0);
            names.push(rest[..end].to_owned());
        }
    }
    let mut times = Vec::new();
    for name in names {
        let started = Instant::now();
        if device.pipeline(&library, &name).is_ok() {
            times.push((started.elapsed().as_secs_f64(), name));
        }
    }
    times.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (seconds, name) in times.iter().take(12) {
        println!("{seconds:7.2} s  {name}");
    }
    println!(
        "all pipelines: {:.2} s",
        times.iter().map(|(seconds, _)| seconds).sum::<f64>()
    );
    Ok(())
}
