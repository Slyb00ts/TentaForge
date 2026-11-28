// =============================================================================
// File: logit-readback-profile.rs
// Description: Isolates the cost of the logit-row readback out of the device aperture with the destination alignment, the source offset, the copy method and the memory kind interleaved round-robin so drift cannot be read as a treatment.
// Example: cargo run --release -p tenta-backend-amd --features amd --example logit-readback-profile
// =============================================================================
//
// A development example. It is not in the measured binary's dependency closure and no production
// path reaches it. It splits what `chunk.rs::read_logits_row` does into the parts that can differ
// in cost and times each on its own.
//
// The design is round-robin, not blocked, because the first version of this example was blocked and
// read a monotonic drift in the device's own state as if it were an effect of alignment. Every
// configuration is now measured in every round, so anything that moves with time moves all of them.

use std::hint::black_box;
use std::io;
use std::time::Instant;
use tenta_backend_amd::memory::{MemoryBuffer, MemoryKind};
use tenta_backend_amd::submit::NativeContext;

/// The row the engine reads: Bielik's 32,128-token vocabulary, one `f32` per token.
const ROW_BYTES: usize = 32_128 * 4;
/// The engine's whole logits buffer: `CHUNK_TOKENS * MAX_VOCABULARY * 4`.
const BUFFER_BYTES: u64 = (256 * 32_768 * 4) as u64;

fn host_load() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .unwrap_or_else(|_| "unavailable".into())
        .trim()
        .to_string()
}

/// The board's own state beside a round, so a change in the numbers can be told apart from a change
/// in the device.
fn board() -> String {
    let root = "/sys/class/drm/card0/device";
    let level = |file: &str| {
        std::fs::read_to_string(format!("{root}/{file}"))
            .ok()
            .and_then(|text| {
                text.lines()
                    .find(|line| line.ends_with('*'))
                    .map(|line| line.trim_end_matches(" *").to_string())
            })
            .unwrap_or_else(|| "?".into())
    };
    let scalar = |file: &str| {
        std::fs::read_to_string(format!("{root}/{file}"))
            .unwrap_or_else(|_| "?".into())
            .trim()
            .to_string()
    };
    format!(
        "mclk[{}] sclk[{}] busy={}%",
        level("pp_dpm_mclk"),
        level("pp_dpm_sclk"),
        scalar("gpu_busy_percent"),
    )
}

/// One thing being timed, named once so the round-robin and the report cannot disagree about it.
struct Case {
    label: String,
    destination_shift: usize,
    source_offset: usize,
    fresh_allocation: bool,
    collect: bool,
    micros: Vec<f64>,
}

impl Case {
    fn run_once(&mut self, device: &MemoryBuffer, scratch: &mut [u8]) {
        let start = Instant::now();
        if self.fresh_allocation {
            let mut raw = vec![0u8; ROW_BYTES];
            device.read(self.source_offset, &mut raw).expect("in range");
            if self.collect {
                let values: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                    .collect();
                black_box(values[0]);
            }
            black_box(raw[0]);
        } else {
            let base = scratch.as_ptr() as usize;
            let begin = (64 - (base % 64) + self.destination_shift) % 64 + 64;
            device
                .read(self.source_offset, &mut scratch[begin..begin + ROW_BYTES])
                .expect("in range");
            black_box(scratch[begin]);
        }
        self.micros.push(start.elapsed().as_secs_f64() * 1e6);
    }

    fn report(&mut self) {
        let ordered = self.micros.clone();
        self.micros
            .sort_by(|a, b| a.partial_cmp(b).expect("no NaN in a duration"));
        let n = self.micros.len();
        let mean = self.micros.iter().sum::<f64>() / n as f64;
        let pick = |q: f64| self.micros[((n as f64 - 1.0) * q).round() as usize];
        let first = ordered[..n / 4].iter().sum::<f64>() / (n / 4) as f64;
        let last = ordered[n - n / 4..].iter().sum::<f64>() / (n / 4) as f64;
        println!(
            "{:<40} n={n:<4} min={:>8.1} p10={:>8.1} p50={:>8.1} p90={:>8.1} max={:>8.1} mean={:>8.1} MB/s={:>6.1} firstq={:>8.1} lastq={:>8.1}",
            self.label,
            self.micros[0],
            pick(0.10),
            pick(0.50),
            pick(0.90),
            self.micros[n - 1],
            mean,
            ROW_BYTES as f64 / mean,
            first,
            last,
        );
    }
}

fn aligned(label: &str, destination_shift: usize, source_offset: usize) -> Case {
    Case {
        label: label.to_string(),
        destination_shift,
        source_offset,
        fresh_allocation: false,
        collect: false,
        micros: Vec::with_capacity(512),
    }
}

fn main() -> io::Result<()> {
    println!("load at open: {}", host_load());
    let context = NativeContext::open_primary()?;
    println!("gpu_id={} board: {}", context.gpu_id(), board());

    let rounds: usize = std::env::var("TF_ROUNDS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(40);

    for (kind_label, kind) in [
        ("DeviceData(VRAM,PUBLIC)", MemoryKind::DeviceData),
        ("HostData(GTT,COHERENT,UNCACHED)", MemoryKind::HostData),
    ] {
        let mut device = MemoryBuffer::allocate(&context, BUFFER_BYTES, kind)?;
        device.zero()?;
        println!("\n=== {kind_label} va=0x{:x} ===", device.va());
        print_mapping(device.va());

        let mut scratch = vec![0u8; ROW_BYTES + 256];
        let mut cases = vec![
            aligned("dst%64=0   src=0", 0, 0),
            aligned("dst%64=4   src=0", 4, 0),
            aligned("dst%64=8   src=0", 8, 0),
            aligned("dst%64=16  src=0", 16, 0),
            aligned("dst%64=32  src=0", 32, 0),
            aligned("dst%64=48  src=0", 48, 0),
            aligned("dst%64=0   src=16", 0, 16),
            aligned("dst%64=0   src=32", 0, 32),
            Case {
                label: "fresh vec!, no collect".into(),
                destination_shift: 0,
                source_offset: 0,
                fresh_allocation: true,
                collect: false,
                micros: Vec::with_capacity(512),
            },
            Case {
                label: "whole read_logits_row".into(),
                destination_shift: 0,
                source_offset: 0,
                fresh_allocation: true,
                collect: true,
                micros: Vec::with_capacity(512),
            },
        ];

        for _ in 0..8 {
            for case in &mut cases {
                case.run_once(&device, &mut scratch);
            }
        }
        for case in &mut cases {
            case.micros.clear();
        }

        for round in 0..rounds {
            for case in &mut cases {
                case.run_once(&device, &mut scratch);
            }
            if round % 10 == 0 {
                println!("  round {round:<3} {}", board());
            }
        }
        for case in &mut cases {
            case.report();
        }
    }

    println!("\nload at close: {}", host_load());
    Ok(())
}

/// The kernel's own record of how the aperture is mapped, which a timing cannot tell apart on its
/// own: a write-combined mapping and a cached one read at very different speeds.
fn print_mapping(va: u64) {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    for line in maps.lines() {
        let Some((range, _)) = line.split_once(' ') else {
            continue;
        };
        let Some((low, high)) = range.split_once('-') else {
            continue;
        };
        let (Ok(low), Ok(high)) = (u64::from_str_radix(low, 16), u64::from_str_radix(high, 16))
        else {
            continue;
        };
        if va >= low && va < high {
            println!("maps: {line}");
        }
    }
}
