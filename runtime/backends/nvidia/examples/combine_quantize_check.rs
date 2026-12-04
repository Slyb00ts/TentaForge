// =============================================================================
// File: combine_quantize_check.rs
// Description: Device check of `paged_flash_combine_quantize_f32` against the kernel it replaces
//              (`paged_flash_combine_f32`, then `kquant_quantize_f32` over its
//              output): the K-quant arrays `xq`, `xd` and `xa` byte for byte, on random states and on states with
//              zero, NaN, infinite and huge values, for the head widths, stream or split counts, head counts and
//              row counts the decode kernels take.
// Example: cargo run --release -p tenta-backend-nvidia --example combine_quantize_check
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::sync::Arc;

    use tenta_backend_nvidia::{
        driver::{Arg, DeviceBuffer, Driver, Function, LoadedModule},
        emitter::{
            EmitError, PtxKernel,
            kernels::{kquant_gemm, paged_flash, paged_flash_split},
        },
        kernel::Target,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn main() -> R<()> {
        let card = Driver::load()?.open(0)?;
        let t = if std::env::args().any(|a| a == "sm86") {
            Target::Sm86
        } else {
            Target::Sm121a
        };
        let load = |kernel: Result<PtxKernel, EmitError>| -> R<(Arc<LoadedModule>, Function)> {
            let kernel = kernel.map_err(|x| format!("{x:?}"))?;
            let module = card.load_ptx(kernel.image.text())?;
            let function = module.function(&kernel.descriptor.name)?;
            Ok((module, function))
        };
        let (_q, quantise) = load(kquant_gemm::kquant_quantize_activations(t))?;
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let read = |b: &DeviceBuffer| -> R<Vec<u8>> {
            let mut host = vec![0u8; b.len()];
            b.read(&mut host)?;
            Ok(host)
        };
        let mut failures = 0usize;
        let mut checks = 0usize;
        for (head_dim, splits, q_heads, rows, specials) in [
            (128u32, 8u32, 32u32, 1u32, false),
            (128, 8, 32, 1, true),
            (128, 16, 32, 5, true),
            (64, 4, 16, 8, true),
            (256, 8, 16, 3, false),
            (128, 8, 40, 2, true),
        ] {
            let k = q_heads * head_dim;
            let record = head_dim as usize + 4;
            let pairs = (rows * q_heads) as usize;
            let floats = pairs * splits as usize * record;
            let mut host: Vec<f32> = (0..floats)
                .map(|i| {
                    let u = (next() >> 40) as f32 / (1u64 << 24) as f32;
                    match i % record {
                        0 => (u - 0.5) * 8.0,
                        1 => 0.25 + u * 30.0,
                        2 | 3 => 0.0,
                        _ => (u - 0.5) * 6.0,
                    }
                })
                .collect();
            if specials {
                host[4 + 3] = f32::NAN;
                host[record + 5] = f32::INFINITY;
                host[2 * record + 9] = -3.0e30;
                host[3 * record + 1] = 0.0;
                host[5 * record] = f32::INFINITY;
                host[6 * record + 1] = f32::NAN;
            }
            let lens: Vec<u32> = (0..rows).map(|_| 1 + (next() % 900) as u32).collect();
            let partial = card.alloc(floats * 4)?;
            partial.write(
                &host
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            let lens_d = card.alloc(lens.len() * 4)?;
            lens_d.write(
                &lens
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            let size = (rows * k) as usize;
            let (out, cq, cd, ca, fq, fd, fa) = (
                card.alloc(size * 4)?,
                card.alloc(size)?,
                card.alloc(size)?,
                card.alloc(size)?,
                card.alloc(size)?,
                card.alloc(size)?,
                card.alloc(size)?,
            );
            for b in [&cq, &cd, &ca, &fq, &fd, &fa] {
                b.fill(0xa5)?;
            }
            let (_a, combine) = load(paged_flash_split::paged_flash_combine_f32(
                t,
                head_dim,
                paged_flash::AttentionAccumulate::F32,
            ))?;
            let (_b, fused) = load(paged_flash_split::paged_flash_combine_quantize_f32(
                t,
                head_dim,
                paged_flash::AttentionAccumulate::F32,
            ))?;
            let cc = paged_flash_split::paged_flash_combine_launch_config(rows, q_heads, head_dim)
                .ok_or("launch")?;
            let split = 128u32;
            combine.launch(
                cc.grid,
                cc.block,
                0,
                &[
                    Arg::Ptr(&partial),
                    Arg::Ptr(&lens_d),
                    Arg::Ptr(&out),
                    Arg::U32(q_heads),
                    Arg::U32(splits),
                    Arg::U32(split),
                    Arg::U32(0),
                    Arg::U32(0),
                    Arg::U32(q_heads),
                ],
                None,
            )?;
            let cfg = kquant_gemm::quantize_launch_config(k, rows).map_err(|e| format!("{e:?}"))?;
            quantise.launch(
                cfg.grid,
                cfg.block,
                0,
                &[
                    Arg::Ptr(&out),
                    Arg::Ptr(&cq),
                    Arg::Ptr(&cd),
                    Arg::Ptr(&ca),
                    Arg::U32(k),
                    Arg::U32(rows),
                ],
                None,
            )?;
            fused.launch(
                cc.grid,
                cc.block,
                0,
                &[
                    Arg::Ptr(&partial),
                    Arg::Ptr(&lens_d),
                    Arg::Ptr(&fq),
                    Arg::Ptr(&fd),
                    Arg::Ptr(&fa),
                    Arg::U32(q_heads),
                    Arg::U32(splits),
                    Arg::U32(split),
                    Arg::U32(0),
                    Arg::U32(0),
                    Arg::U32(q_heads),
                ],
                None,
            )?;
            for (name, a, b) in [("xq", &cq, &fq), ("xd", &cd, &fd), ("xa", &ca, &fa)] {
                checks += 1;
                if read(a)? != read(b)? {
                    failures += 1;
                    println!(
                        "MISMATCH flash {name}: head_dim {head_dim} splits {splits} heads {q_heads} rows {rows} specials {specials}"
                    );
                }
            }
        }
        println!("{checks} arrays compared, {failures} different");
        if failures == 0 {
            Ok(())
        } else {
            Err("the fused combine differs from combine then quantise".into())
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    real::main()
}

/// These instruments drive an NVIDIA card through the Linux driver layer.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {
    eprintln!("combine_quantize_check drives an NVIDIA card; it runs on Linux and Windows only");
}
