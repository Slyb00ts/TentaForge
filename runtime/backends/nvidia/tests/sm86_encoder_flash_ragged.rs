// =============================================================================
// File: sm86_encoder_flash_ragged.rs
// Description: The encoder's flash attention on a real sm_86 card: an input whose last tile holds a few live rows or
//              keys costs no more than one that fills the tile (same grid), so a length one past a multiple of the tile
//              does not step. Ignored by default (a GPU process on card 0); run by name with `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test sm86_encoder_flash_ragged -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use std::time::Instant;

use tenta_backend_nvidia::driver::{Arg, Driver};
use tenta_backend_nvidia::emitter::kernels::encoder_flash::{
    encoder_flash_attention_f16, flash_launch_config,
};
use tenta_backend_nvidia::kernel::Target;

type R<T> = Result<T, Box<dyn std::error::Error>>;

/// Half-precision values in [0.5, 1) or (-1, -0.5], from a xorshift stream.
fn halves(state: &mut u64, count: usize) -> Vec<u8> {
    (0..count)
        .flat_map(|_| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            let bits =
                ((*state >> 20) as u16 & 0x03ff) | 0x3800 | (((*state >> 40) as u16 & 1) << 15);
            bits.to_le_bytes()
        })
        .collect()
}

/// **Whether a wall-clock assertion can be decided on this machine**: the kernel choices under test are tuned on sm_86 (sm_89
/// runs the same profile; the GB10 runs the same kernels but its own rule is not tuned yet, so there the figures are printed and
/// not asserted), and launch timing needs a quiet host (a one-minute load below half the cores). `Err` names why not;
/// `TENTA_ASSERT_TIMING=1` asserts regardless, so a run on a machine known to be quiet cannot pass by skipping.
fn timing_is_decidable(capability: (u32, u32)) -> Result<(), String> {
    if std::env::var_os("TENTA_ASSERT_TIMING").is_some() {
        return Ok(());
    }
    if !matches!(capability, (8, 6) | (8, 9)) {
        return Err(format!(
            "the choice is tuned on sm_86, this card is {capability:?}"
        ));
    }
    let load: f64 = std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|text| text.split_whitespace().next().and_then(|v| v.parse().ok()))
        .unwrap_or(0.0);
    let cores = std::thread::available_parallelism().map_or(1, usize::from) as f64;
    if load > cores / 2.0 {
        return Err(format!(
            "the machine is not quiet (load {load:.1} on {cores} cores)"
        ));
    }
    Ok(())
}

#[test]
#[ignore = "opens card 0"]
fn a_nearly_empty_last_tile_costs_no_more_than_a_full_one() -> R<()> {
    let card = Driver::load()?.open(0)?;
    if !matches!(card.info().compute_capability, (8, 6) | (8, 9)) {
        eprintln!("not an sm_86 card: skipped");
        return Ok(());
    }
    let (q_heads, kv_heads, d, longest) = (32u32, 8u32, 64u32, 1000usize);
    let kernel = encoder_flash_attention_f16(Target::Sm86, d).map_err(|e| format!("{e:?}"))?;
    let module = card.load_ptx(kernel.image.text())?;
    let function = module.function(&kernel.descriptor.name)?;
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let upload = |bytes: &[u8]| -> R<_> {
        let buffer = card.alloc(bytes.len())?;
        buffer.write(bytes)?;
        Ok(buffer)
    };
    let q = upload(&halves(&mut state, longest * (q_heads * d) as usize))?;
    let k = upload(&halves(&mut state, longest * (kv_heads * d) as usize))?;
    let v = upload(&halves(&mut state, longest * (kv_heads * d) as usize))?;
    let out = card.alloc(longest * (q_heads * d) as usize * 4)?;
    let time = |n: u32| -> R<f64> {
        let config = flash_launch_config(n, q_heads).ok_or("launch")?;
        let mut runs = Vec::new();
        for _ in 0..5 {
            card.synchronize()?;
            let started = Instant::now();
            for _ in 0..50 {
                function.launch(
                    config.grid,
                    config.block,
                    0,
                    &[
                        Arg::Ptr(&q),
                        Arg::Ptr(&k),
                        Arg::Ptr(&v),
                        Arg::Ptr(&out),
                        Arg::U32(n),
                        Arg::U32(q_heads),
                        Arg::U32(kv_heads),
                        Arg::U32(0),
                        Arg::U32(u32::MAX),
                        Arg::U32(0.125_f32.to_bits()),
                        Arg::U32(0),
                    ],
                    None,
                )?;
            }
            card.synchronize()?;
            runs.push(started.elapsed().as_secs_f64() / 50.0);
        }
        runs.sort_by(f64::total_cmp);
        Ok(runs[2])
    };
    let mut slow = Vec::new();
    for (ragged, full) in [
        (65u32, 128u32),
        (129, 192),
        (321, 384),
        (641, 704),
        (897, 960),
    ] {
        let (mut a, mut b) = (time(ragged)?, time(full)?);
        for _ in 0..3 {
            if a > b * 1.1 + 3e-6 {
                a = a.min(time(ragged)?);
                b = b.min(time(full)?);
            }
        }
        eprintln!(
            "{ragged} tokens {:.1} us, {full} tokens {:.1} us",
            a * 1e6,
            b * 1e6
        );
        if a > b * 1.1 + 3e-6 {
            slow.push((ragged, a * 1e6, full, b * 1e6));
        }
    }
    if let Err(why) = timing_is_decidable(card.info().compute_capability) {
        eprintln!("timing not asserted, {why}: {slow:?}");
        return Ok(());
    }
    assert!(slow.is_empty(), "(ragged, us, full, us): {slow:?}");
    Ok(())
}
