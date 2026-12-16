// =============================================================================
// File: real_tensor_check.rs
// Description: Diagnostic: a real NVFP4 matrix and a real Q8_0 matrix of a GGUF file, multiplied on the card by random
//              activations through the W4A4 / W8A8 kernels, against the exact `f64` product of the dequantised
//              weights and the unquantised activations. A wrong layout or scale shows as an error near 1.
// Example: cargo run --release -p tenta-backend-nvidia --example real_tensor_check -- <gguf> [nvfp4 tensor] [q8 tensor]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(clippy::needless_range_loop, clippy::chunks_exact_to_as_chunks)]
mod real {
    use std::{env, sync::Arc};

    use tenta_backend_nvidia::{
        driver::{Arg, Card, DeviceBuffer, Driver},
        emitter::kernels::{
            mxfp4_gemm::{
                launch_config, nvfp4_scale_tile_major_repack, nvfp4_w4a4_gemm_tile_major,
                tile_major_repack,
            },
            mxfp4_quantize::{launch_config as quant_config, nvfp4_quantize_f32},
            q8_gemm::{
                gemm_launch_config, q8_gemm_s8, q8_quantize_f32, q8_tile_major_repack,
                quantize_launch_config, token_groups,
            },
        },
        kernel::Target,
        loader::{GgufFile, f32_values, split_nvfp4, split_q8_0},
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    fn up(card: &Arc<Card>, data: &[u8]) -> R<DeviceBuffer> {
        let b = card.alloc(data.len().max(16))?;
        b.write(data)?;
        Ok(b)
    }

    fn e4m3(byte: u8) -> f64 {
        let (e, m) = (i32::from((byte >> 3) & 15), f64::from(byte & 7));
        if e == 0 {
            m / 8.0 * 2f64.powi(-6)
        } else {
            (1.0 + m / 8.0) * 2f64.powi(e - 7)
        }
    }

    const E2M1_VALUES: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

    pub fn main() -> R<()> {
        let args: Vec<String> = env::args().collect();
        let nv_name = args.get(2).map_or("blk.3.ffn_gate.weight", String::as_str);
        let q8_name = args.get(3).map_or("blk.0.attn_gate.weight", String::as_str);
        let mut file = GgufFile::open(&args[1])?;
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let t = Target::Sm121a;
        let load = |k: tenta_backend_nvidia::emitter::PtxKernel| -> R<_> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
        let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
        let m = 4usize;
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0) - 1.0
        };

        // ---- NVFP4 ----
        let dims = file
            .tensors
            .get(nv_name)
            .ok_or("no nvfp4 tensor")?
            .dims
            .clone();
        let (k, n) = (dims[0] as usize, dims[1] as usize);
        let (data, scales) = split_nvfp4(&file.read_tensor(nv_name)?);
        let scale_name = nv_name.replace(".weight", ".scale");
        let scale2 = if file.tensors.contains_key(&scale_name) {
            f32_values(&file.read_tensor(&scale_name)?)[0]
        } else {
            1.0
        };
        println!("{nv_name}: k {k} n {n} scale2 {scale2}");
        let x: Vec<f32> = (0..m * k).map(|_| next()).collect();
        let xd = up(
            &card,
            &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )?;
        let (_qm, quant) = load(nvfp4_quantize_f32(t).map_err(e)?)?;
        let (_gm, gemm) = load(nvfp4_w4a4_gemm_tile_major(t, 1).map_err(e)?)?;
        let qd = card.alloc(m * k / 2)?;
        let qs = card.alloc(m * k / 16)?;
        let q = quant_config(k as u32, m as u32).map_err(|e| format!("{e:?}"))?;
        quant.launch(
            q.grid,
            q.block,
            0,
            &[
                Arg::Ptr(&xd),
                Arg::Ptr(&qd),
                Arg::Ptr(&qs),
                Arg::U32(k as u32),
                Arg::U32(m as u32),
            ],
            None,
        )?;
        let wd = up(&card, &tile_major_repack(&data, n, k))?;
        let ws = up(&card, &nvfp4_scale_tile_major_repack(&scales, n, k))?;
        let out = card.alloc(m * n * 4)?;
        let cfg = launch_config(k as u32, n as u32, m as u32).map_err(|e| format!("{e:?}"))?;
        gemm.launch(
            cfg.grid,
            cfg.block,
            0,
            &[
                Arg::Ptr(&wd),
                Arg::Ptr(&ws),
                Arg::Ptr(&qd),
                Arg::Ptr(&qs),
                Arg::Ptr(&out),
                Arg::U32(k as u32),
                Arg::U32(n as u32),
                Arg::U32(m as u32),
                Arg::U32(scale2.to_bits()),
            ],
            None,
        )?;
        card.synchronize()?;
        let mut got = vec![0u8; m * n * 4];
        out.read(&mut got)?;
        let got = f32_values(&got);
        // exact reference over the dequantised weights, a few rows
        let (mut num, mut den) = (0f64, 0f64);
        for row in (0..n).step_by(n / 64 + 1) {
            let mut wrow = vec![0f64; k];
            for g in 0..k / 16 {
                let s = e4m3(scales[row * k / 16 + g]) * f64::from(scale2);
                for j in 0..8 {
                    let byte = data[row * k / 2 + 8 * g + j];
                    for (slot, nib) in [(j, byte & 15), (j + 8, byte >> 4)] {
                        let v = E2M1_VALUES[usize::from(nib & 7)]
                            * if nib & 8 != 0 { -1.0 } else { 1.0 };
                        wrow[16 * g + slot] = v * s;
                    }
                }
            }
            for token in 0..m {
                let want: f64 = (0..k).map(|c| wrow[c] * f64::from(x[token * k + c])).sum();
                let g = f64::from(got[token * n + row]);
                num += (g - want).powi(2);
                den += want.powi(2);
            }
        }
        println!(
            "  NVFP4 W4A4 against the exact product: relative rms error {:.4}",
            (num / den).sqrt()
        );

        // ---- Q8_0 ----
        let dims = file
            .tensors
            .get(q8_name)
            .ok_or("no q8 tensor")?
            .dims
            .clone();
        let (k, n) = (dims[0] as usize, dims[1] as usize);
        let (codes, qscales) = split_q8_0(&file.read_tensor(q8_name)?);
        println!("{q8_name}: k {k} n {n}");
        let x: Vec<f32> = (0..m * k).map(|_| next()).collect();
        let xd = up(
            &card,
            &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )?;
        let (_qm, quant8) = load(q8_quantize_f32(t).map_err(e)?)?;
        let groups = token_groups(m as u32);
        let (_gm, gemm8) = load(q8_gemm_s8(t, groups).map_err(e)?)?;
        let qc = card.alloc(m * k)?;
        let qsc = card.alloc(m * k / 8)?;
        let cfg = quantize_launch_config(k as u32, m as u32).ok_or("q")?;
        quant8.launch(
            cfg.grid,
            cfg.block,
            0,
            &[
                Arg::Ptr(&xd),
                Arg::Ptr(&qc),
                Arg::Ptr(&qsc),
                Arg::U32(k as u32),
                Arg::U32(m as u32),
            ],
            None,
        )?;
        let wd = up(&card, &q8_tile_major_repack(&codes, n, k))?;
        let ws = up(
            &card,
            &qscales
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        let out = card.alloc(m * n * 4)?;
        let cfg = gemm_launch_config(k as u32, n as u32, m as u32, groups).ok_or("g")?;
        gemm8.launch(
            cfg.grid,
            cfg.block,
            0,
            &[
                Arg::Ptr(&wd),
                Arg::Ptr(&ws),
                Arg::Ptr(&qc),
                Arg::Ptr(&qsc),
                Arg::Ptr(&out),
                Arg::U32(k as u32),
                Arg::U32(n as u32),
                Arg::U32(m as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        let mut got = vec![0u8; m * n * 4];
        out.read(&mut got)?;
        let got = f32_values(&got);
        let (mut num, mut den) = (0f64, 0f64);
        for row in (0..n).step_by(n / 64 + 1) {
            for token in 0..m {
                let want: f64 = (0..k)
                    .map(|c| {
                        f64::from(codes[row * k + c] as i8)
                            * f64::from(qscales[row * k / 32 + c / 32])
                            * f64::from(x[token * k + c])
                    })
                    .sum();
                let g = f64::from(got[token * n + row]);
                num += (g - want).powi(2);
                den += want.powi(2);
            }
        }
        println!(
            "  Q8_0 W8A8 against the exact product: relative rms error {:.5}",
            (num / den).sqrt()
        );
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
