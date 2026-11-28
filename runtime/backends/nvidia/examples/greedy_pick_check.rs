// =============================================================================
// File: greedy_pick_check.rs
// Description: Checks `greedy_pick_f32` on the card against the pick rule (`GreedyPickRepr::of_row`): vocabulary
//              wide rows of random values, exact ties across threads and warps, NaN, signed zeros, negative infinity,
//              rows with no number, and the widths of the rank slices of a four-card group; the records must equal
//              the rule bit for bit. Times the kernel at 32 rows of 248,320.
// Example: CUDA_VISIBLE_DEVICES=<card> cargo run --release -p tenta-backend-nvidia --example greedy_pick_check
// =============================================================================

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::greedy_pick::{greedy_pick_f32, launch_config},
        kernel::Target,
    };
    use tenta_device::plugin::repr::GreedyPickRepr;
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let kernel = greedy_pick_f32(Target::Sm86).map_err(|e| format!("{e:?}"))?;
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
    for width in [1usize, 31, 1_000, 1_024, 4_099, 62_080, 124_160, 248_320] {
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
                6 => row[0] = 99.0,
                7 => {
                    row.iter_mut().for_each(|v| {
                        *v = if next() % 3 == 0 {
                            f32::NAN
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
        let out = card.alloc(rows * 16)?;
        let launch = launch_config(rows as u32).ok_or("launch")?;
        function.launch(
            launch.grid,
            launch.block,
            0,
            &[Arg::Ptr(&input), Arg::Ptr(&out), Arg::U32(width as u32)],
            None,
        )?;
        let mut bytes = vec![0u8; rows * 16];
        out.read(&mut bytes)?;
        for (r, record) in bytes.as_chunks::<16>().0.iter().enumerate() {
            let word = |i: usize| u32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().unwrap());
            let got = [word(0), word(1), word(2), word(3)];
            let want = GreedyPickRepr::of_row(&x[r * width..(r + 1) * width]);
            if got != [want.token, want.candidates, want.value, 0] {
                worst += 1;
                eprintln!("width {width} row {r}: got {got:?} want {want:?}");
            }
        }
        println!("width {width}: {rows} rows checked");
    }
    // time: 32 rows of 248,320
    let width = 248_320usize;
    let rows = 32usize;
    let x: Vec<f32> = (0..rows * width).map(|i| (i % 977) as f32).collect();
    let input = card.alloc(x.len() * 4)?;
    input.write(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    let out = card.alloc(rows * 16)?;
    let launch = launch_config(rows as u32).ok_or("launch")?;
    let args = [Arg::Ptr(&input), Arg::Ptr(&out), Arg::U32(width as u32)];
    for _ in 0..5 {
        function.launch(launch.grid, launch.block, 0, &args, None)?;
    }
    let mut bytes = vec![0u8; 16];
    out.view(0, 16)?.read(&mut bytes)?;
    let started = Instant::now();
    for _ in 0..100 {
        function.launch(launch.grid, launch.block, 0, &args, None)?;
    }
    out.view(0, 16)?.read(&mut bytes)?;
    println!(
        "32 rows of {width}: {:.1} us a launch",
        started.elapsed().as_secs_f64() * 1e6 / 100.0
    );
    if worst != 0 {
        return Err(format!("{worst} rows differ from the rule").into());
    }
    println!("all records equal the rule");
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
