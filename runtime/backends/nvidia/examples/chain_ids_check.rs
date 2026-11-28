// =============================================================================
// File: chain_ids_check.rs
// Description: Checks `chain_ids_u32` on the card against its rule (`chain_ids_reference`): a row with no source keeps its
//              token, a row with a source takes the token word of that row of the previous picks, and a source pick that is
//              no token (`u32::MAX`) feeds the token 0; row counts from 1 to 300 (past one block), sources in any order,
//              repeated, and the row's own index.
// Example: CUDA_VISIBLE_DEVICES=<card> cargo run --release -p tenta-backend-nvidia --example chain_ids_check
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::{
        driver::{Arg, Driver},
        emitter::kernels::elementwise::{
            CHAIN_SOURCE_NONE, chain_ids_launch, chain_ids_reference, chain_ids_u32,
        },
        kernel::Target,
    };
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let target = match card.info().compute_capability {
        (12, 1) => Target::Sm121a,
        (8, 6) => Target::Sm86,
        (8, 9) => Target::Sm89,
        other => return Err(format!("no kernels for compute capability {other:?}").into()),
    };
    let kernel = chain_ids_u32(target).map_err(|e| format!("{e:?}"))?;
    let module = card.load_ptx(kernel.image.text())?;
    let function = module.function(&kernel.descriptor.name)?;
    let mut state = 0x1234_5678_9abc_def1_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut checked = 0usize;
    let mut worst = 0usize;
    for rows in [1usize, 2, 7, 32, 33, 128, 255, 256, 257, 300] {
        for round in 0..20 {
            let previous_rows = rows.max(4);
            let previous: Vec<[u32; 4]> = (0..previous_rows)
                .map(|_| {
                    let token = if next() % 4 == 0 {
                        u32::MAX
                    } else {
                        (next() % 248_320) as u32
                    };
                    [token, next() as u32, next() as u32, 0]
                })
                .collect();
            let ids: Vec<u32> = (0..rows).map(|_| (next() % 248_320) as u32).collect();
            let sources: Vec<u32> = (0..rows)
                .map(|r| match (round + r) % 5 {
                    0 => CHAIN_SOURCE_NONE,
                    1 => r as u32 % previous_rows as u32,
                    _ => (next() % previous_rows as u64) as u32,
                })
                .collect();
            let words = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
            let ids_d = card.alloc(rows * 4)?;
            ids_d.write(&words(&ids))?;
            let src_d = card.alloc(rows * 4)?;
            src_d.write(&words(&sources))?;
            let prev_d = card.alloc(previous_rows * 16)?;
            prev_d.write(&previous.iter().flat_map(|p| words(p)).collect::<Vec<u8>>())?;
            let launch = chain_ids_launch(rows as u32).ok_or("launch")?;
            function.launch(
                launch.grid,
                launch.block,
                0,
                &[
                    Arg::Ptr(&ids_d),
                    Arg::Ptr(&src_d),
                    Arg::Ptr(&prev_d),
                    Arg::U32(rows as u32),
                ],
                None,
            )?;
            let mut bytes = vec![0u8; rows * 4];
            ids_d.read(&mut bytes)?;
            let got: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            let tokens: Vec<u32> = previous.iter().map(|p| p[0]).collect();
            let want = chain_ids_reference(&ids, &sources, &tokens);
            checked += rows;
            if got != want {
                worst += 1;
                eprintln!("rows {rows} round {round}: got != want");
            }
        }
        println!("rows {rows}: 20 rounds checked");
    }
    println!("{checked} rows checked");
    if worst != 0 {
        return Err(format!("{worst} launches differ from the rule").into());
    }
    println!("all ids equal the rule");
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
