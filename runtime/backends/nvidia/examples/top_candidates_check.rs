// =============================================================================
// File: top_candidates_check.rs
// Description: Checks `top_candidates_f32` on the card against the host rule the DFlash selector used
//              (`top_candidates_reference`): vocabulary wide rows of random values, exact ties across threads and
//              warps, NaN, signed zeros, negative infinity, rows with fewer than 16 numbers; the indices and the
//              value bits must equal the rule. Times the kernel at 49 rows of 248,320.
// Example: CUDA_VISIBLE_DEVICES=<card> cargo run --release -p tenta-backend-nvidia --example top_candidates_check
// =============================================================================

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::top_candidates::{
            CANDIDATES, launch_config, top_candidates_f32, top_candidates_reference,
        },
        kernel::Target,
    };
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let kernel = top_candidates_f32(Target::Sm86).map_err(|e| format!("{e:?}"))?;
    let module = card.load_ptx(kernel.image.text())?;
    let function = module.function(&kernel.descriptor.name)?;
    let mut state = 0x0bad_cafe_f00d_1234u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut worst = 0usize;
    for width in [1usize, 15, 16, 31, 1_000, 1_024, 4_099, 62_080, 248_320] {
        let rows = 40usize;
        let mut x: Vec<f32> = (0..rows * width)
            .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * 10.0)
            .collect();
        for r in 0..rows {
            let row = &mut x[r * width..(r + 1) * width];
            match r % 10 {
                1 => {
                    for at in [0, width / 7, width / 3, width - 1] {
                        row[at.min(width - 1)] = 50.0;
                    }
                }
                2 => row[(next() % width as u64) as usize] = f32::NAN,
                3 => row.fill(f32::NEG_INFINITY),
                4 => row.fill(f32::NAN),
                5 => {
                    row.fill(-1.0);
                    row[width - 1] = -0.5;
                }
                6 => row.iter_mut().for_each(|v| *v = (next() % 5) as f32),
                7 => {
                    row.iter_mut().for_each(|v| {
                        *v = if next() % 3 == 0 {
                            f32::NAN
                        } else if next() % 50 == 0 {
                            7.0
                        } else {
                            f32::NEG_INFINITY
                        }
                    });
                }
                8 => {
                    row.fill(0.0);
                    row[width / 2] = -0.0;
                    row[0] = -0.0;
                }
                9 => {
                    row.fill(f32::NEG_INFINITY);
                    row[width / 2] = f32::INFINITY;
                    row[width - 1] = f32::INFINITY;
                }
                _ => {}
            }
        }
        let input = card.alloc(x.len() * 4)?;
        input.write(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let indices = card.alloc(rows * CANDIDATES * 4)?;
        let values = card.alloc(rows * CANDIDATES * 4)?;
        let launch = launch_config(rows as u32).ok_or("launch")?;
        function.launch(
            launch.grid,
            launch.block,
            0,
            &[
                Arg::Ptr(&input),
                Arg::Ptr(&indices),
                Arg::Ptr(&values),
                Arg::U32(width as u32),
            ],
            None,
        )?;
        let mut index_bytes = vec![0u8; rows * CANDIDATES * 4];
        let mut value_bytes = vec![0u8; rows * CANDIDATES * 4];
        indices.read(&mut index_bytes)?;
        values.read(&mut value_bytes)?;
        let word = |bytes: &[u8], at: usize| {
            u32::from_le_bytes(bytes[at * 4..at * 4 + 4].try_into().unwrap())
        };
        for r in 0..rows {
            let want = top_candidates_reference(&x[r * width..(r + 1) * width]);
            for (k, (value, index)) in want.iter().enumerate() {
                let (gi, gv) = (
                    word(&index_bytes, r * CANDIDATES + k),
                    word(&value_bytes, r * CANDIDATES + k),
                );
                if gi != *index || gv != value.to_bits() {
                    worst += 1;
                    eprintln!(
                        "width {width} row {r} slot {k}: got ({gi}, {gv:#x}) want ({index}, {:#x})",
                        value.to_bits()
                    );
                    break;
                }
            }
        }
        println!("width {width}: {rows} rows checked");
    }
    let width = 248_320usize;
    let rows = 49usize;
    let x: Vec<f32> = (0..rows * width)
        .map(|i| ((i as u64).wrapping_mul(2654435761) % 100_003) as f32)
        .collect();
    let input = card.alloc(x.len() * 4)?;
    input.write(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    let indices = card.alloc(rows * CANDIDATES * 4)?;
    let values = card.alloc(rows * CANDIDATES * 4)?;
    let launch = launch_config(rows as u32).ok_or("launch")?;
    let args = [
        Arg::Ptr(&input),
        Arg::Ptr(&indices),
        Arg::Ptr(&values),
        Arg::U32(width as u32),
    ];
    for _ in 0..5 {
        function.launch(launch.grid, launch.block, 0, &args, None)?;
    }
    let mut bytes = vec![0u8; 16];
    indices.view(0, 16)?.read(&mut bytes)?;
    let started = Instant::now();
    for _ in 0..100 {
        function.launch(launch.grid, launch.block, 0, &args, None)?;
    }
    indices.view(0, 16)?.read(&mut bytes)?;
    println!(
        "{rows} rows of {width}: {:.1} us a launch",
        started.elapsed().as_secs_f64() * 1e6 / 100.0
    );
    if worst != 0 {
        return Err(format!("{worst} rows differ from the rule").into());
    }
    println!("all rows equal the rule");
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
