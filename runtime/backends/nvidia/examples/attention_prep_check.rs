// =============================================================================
// File: attention_prep_check.rs
// Description: Device check of `attention_prep_f16` against the kernels it replaces (`split_query_gate_f32`, two
//              `rms_norm_f32`, two `rotary_f32`, `kv_append_f16`): the queries, the gates and both pools byte for byte,
//              on random products with zero, NaN and infinite elements, for several row counts, head counts and
//              rotary widths. With TIMED set each chain runs 40 times, for the kernel durations under nsys.
// Example: cargo run --release -p tenta-backend-nvidia --example attention_prep_check
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {
    use std::sync::Arc;

    use tenta_backend_nvidia::{
        driver::{Arg, DeviceBuffer, Driver, Function, LoadedModule},
        emitter::{
            EmitError, PtxKernel,
            kernels::{
                attention, attention_prep, elementwise, paged_flash, paged_flash_split, rms_norm,
                rotary,
            },
        },
        kernel::Target,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    pub fn main() -> R<()> {
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let t = Target::Sm86;
        let load = |kernel: Result<PtxKernel, EmitError>| -> R<(Arc<LoadedModule>, Function)> {
            let kernel = kernel.map_err(|x| format!("{x:?}"))?;
            let module = card.load_ptx(kernel.image.text())?;
            let function = module.function(&kernel.descriptor.name)?;
            Ok((module, function))
        };
        let (_a, split) = load(elementwise::split_query_gate_f32(t))?;
        let (_b, norm) = load(rms_norm::rms_norm_f32(t))?;
        let (_c, rot) = load(rotary::rotary_f32(t))?;
        let (_d, append) = load(attention::kv_append_f16(t))?;
        let (_e, prep) = load(attention_prep::attention_prep_f16(t))?;
        let (_f, combine) = load(paged_flash_split::paged_flash_combine_f32(
            t,
            256,
            paged_flash::AttentionAccumulate::F32,
        ))?;
        let (_g, combine_gated) = load(paged_flash_split::paged_flash_combine_gated_f32(
            t,
            256,
            paged_flash::AttentionAccumulate::F32,
        ))?;
        let (_h, sigmoid) = load(elementwise::sigmoid_mul_f32(t))?;
        let timed = std::env::var("TIMED").is_ok();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut failures = 0usize;
        let hd = 256usize;
        let (bp, mb) = (16u32, 4u32);
        for (m, qh, kvh, half) in [
            (1u32, 6u32, 1u32, 32u32),
            (1, 6, 2, 32),
            (2, 12, 2, 32),
            (3, 6, 1, 32),
            (8, 6, 1, 32),
            (64, 6, 1, 32),
            (5, 12, 4, 16),
            (4, 6, 1, 64),
            (7, 4, 2, 128),
        ] {
            let (mm, qhh, kvhh) = (m as usize, qh as usize, kvh as usize);
            let values = |next: &mut dyn FnMut() -> u64,
                          count: usize,
                          scale: f32,
                          specials: bool|
             -> Vec<f32> {
                let mut v: Vec<f32> = (0..count)
                    .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale)
                    .collect();
                if specials && count > 2000 {
                    v[count / 2 + 3] = f32::NAN;
                    v[count / 3 + 11] = f32::INFINITY;
                    v[count / 5 + 7] = -3.0e30;
                    v[count / 7] = f32::NEG_INFINITY;
                    v.iter_mut().skip(1024).take(hd).for_each(|x| *x = 0.0);
                }
                v
            };
            let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            let upload_f = |v: &[f32]| -> R<DeviceBuffer> {
                let b = card.alloc(v.len() * 4)?;
                b.write(&bytes(v))?;
                Ok(b)
            };
            let qfull_h = values(&mut next, mm * qhh * 2 * hd, 6.0, true);
            let kproj_h = values(&mut next, mm * kvhh * hd, 6.0, true);
            let vproj_h = values(&mut next, mm * kvhh * hd, 4.0, true);
            let qgain_h: Vec<f32> = (0..hd)
                .map(|_| (next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0)
                .collect();
            let kgain_h: Vec<f32> = (0..hd)
                .map(|_| (next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0)
                .collect();
            let positions_n = (mb * bp) as usize;
            let cos_h = values(&mut next, positions_n * half as usize, 2.0, false);
            let sin_h = values(&mut next, positions_n * half as usize, 2.0, false);
            let positions_h: Vec<u32> = (0..mm)
                .map(|_| (next() % positions_n as u64) as u32)
                .collect();
            let table_h: Vec<u32> = (0..mm * mb as usize).map(|i| i as u32).collect();
            let pool_bytes = mm * mb as usize * kvhh * bp as usize * hd * 2;
            let (qgain, kgain) = (upload_f(&qgain_h)?, upload_f(&kgain_h)?);
            let (cos, sin) = (upload_f(&cos_h)?, upload_f(&sin_h)?);
            let positions = card.alloc(mm * 4)?;
            positions.write(
                &positions_h
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            let table = card.alloc(table_h.len() * 4)?;
            table.write(
                &table_h
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            let read = |b: &DeviceBuffer, len: usize| -> R<Vec<u8>> {
                let mut host = vec![0u8; b.len()];
                b.read(&mut host)?;
                host.truncate(len);
                Ok(host)
            };
            let eps_bits = 1e-6f32.to_bits();
            let mut runs: Vec<[Vec<u8>; 4]> = Vec::new();
            for fused in [false, true] {
                let qfull = upload_f(&qfull_h)?;
                let kproj = upload_f(&kproj_h)?;
                let vproj = upload_f(&vproj_h)?;
                let qrow = card.alloc(mm * qhh * hd * 4)?;
                let qgate = card.alloc(mm * qhh * hd * 4)?;
                let (k_pool, v_pool) = (card.alloc(pool_bytes)?, card.alloc(pool_bytes)?);
                for b in [&qrow, &qgate, &k_pool, &v_pool] {
                    b.fill(0xa5)?;
                }
                let reps = if timed { 40 } else { 1 };
                for _ in 0..reps {
                    if fused {
                        let c = attention_prep::launch_config(m, qh, kvh).ok_or("launch")?;
                        prep.launch(
                            c.grid,
                            c.block,
                            0,
                            &[
                                Arg::Ptr(&qfull),
                                Arg::Ptr(&qrow),
                                Arg::Ptr(&qgate),
                                Arg::Ptr(&kproj),
                                Arg::Ptr(&vproj),
                                Arg::Ptr(&qgain),
                                Arg::Ptr(&kgain),
                                Arg::Ptr(&cos),
                                Arg::Ptr(&sin),
                                Arg::Ptr(&positions),
                                Arg::Ptr(&k_pool),
                                Arg::Ptr(&v_pool),
                                Arg::Ptr(&table),
                                Arg::U32(qh),
                                Arg::U32(kvh),
                                Arg::U32(half),
                                Arg::U32(bp),
                                Arg::U32(mb),
                                Arg::U32(eps_bits),
                            ],
                            None,
                        )?;
                    } else {
                        let n = m * qh * hd as u32;
                        split.launch(
                            [n.div_ceil(256), 1, 1],
                            [256, 1, 1],
                            0,
                            &[
                                Arg::Ptr(&qfull),
                                Arg::Ptr(&qrow),
                                Arg::Ptr(&qgate),
                                Arg::U32(hd as u32),
                                Arg::U32(n),
                            ],
                            None,
                        )?;
                        for (buf, gain, rows) in
                            [(&qrow, &qgain, m * qh), (&kproj, &kgain, m * kvh)]
                        {
                            norm.launch(
                                [rows, 1, 1],
                                [256, 1, 1],
                                0,
                                &[
                                    Arg::Ptr(buf),
                                    Arg::Ptr(gain),
                                    Arg::Ptr(buf),
                                    Arg::U32(hd as u32),
                                    Arg::U32(eps_bits),
                                ],
                                None,
                            )?;
                        }
                        for (buf, heads) in [(&qrow, qh), (&kproj, kvh)] {
                            let r = rotary::launch_config(m, heads, half).ok_or("rotary")?;
                            rot.launch(
                                r.grid,
                                r.block,
                                0,
                                &[
                                    Arg::Ptr(buf),
                                    Arg::Ptr(&cos),
                                    Arg::Ptr(&sin),
                                    Arg::Ptr(&positions),
                                    Arg::U32(heads),
                                    Arg::U32(hd as u32),
                                    Arg::U32(half),
                                    Arg::U32(m),
                                ],
                                None,
                            )?;
                        }
                        let ap =
                            attention::append_launch_config(m, kvh, hd as u32).ok_or("append")?;
                        append.launch(
                            ap.grid,
                            ap.block,
                            0,
                            &[
                                Arg::Ptr(&kproj),
                                Arg::Ptr(&vproj),
                                Arg::Ptr(&k_pool),
                                Arg::Ptr(&v_pool),
                                Arg::Ptr(&table),
                                Arg::Ptr(&positions),
                                Arg::U32(kvh),
                                Arg::U32(hd as u32),
                                Arg::U32(bp),
                                Arg::U32(mb),
                                Arg::U32(m),
                            ],
                            None,
                        )?;
                    }
                }
                card.synchronize()?;
                runs.push([
                    read(&qrow, mm * qhh * hd * 4)?,
                    read(&qgate, mm * qhh * hd * 4)?,
                    read(&k_pool, pool_bytes)?,
                    read(&v_pool, pool_bytes)?,
                ]);
            }
            let names = ["queries", "gates", "key pool", "value pool"];
            let mut differing = 0usize;
            for i in 0..4 {
                let d = runs[0][i]
                    .iter()
                    .zip(&runs[1][i])
                    .filter(|(a, b)| a != b)
                    .count();
                if d > 0 {
                    println!(
                        "  {} differs in {d} of {} bytes",
                        names[i],
                        runs[0][i].len()
                    );
                }
                differing += d;
            }
            println!("m {m} q_heads {qh} kv_heads {kvh} half {half}: {differing} differing bytes");
            if differing > 0 {
                failures += 1;
            }
        }
        // the combine with the gate against the combine then `sigmoid_mul_f32`
        for (m, qh, splits, split) in [
            (1u32, 6u32, 8u32, 64u32),
            (3, 6, 8, 64),
            (8, 12, 4, 128),
            (2, 6, 64, 64),
        ] {
            let width = 256usize;
            let record = width + 4;
            let rows = (m * qh) as usize;
            let count = rows * splits as usize * record;
            let mut host: Vec<f32> = (0..count)
                .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 6.0)
                .collect();
            for r in 0..rows * splits as usize {
                host[r * record] = ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 10.0;
                host[r * record + 1] = 0.5 + (next() >> 40) as f32 / (1u64 << 24) as f32 * 3.0;
            }
            host[count / 2 + 9] = f32::NAN;
            host[count / 3 + 20] = f32::INFINITY;
            let lens_h: Vec<u32> = (0..m)
                .map(|_| 1 + (next() % u64::from(splits * split)) as u32)
                .collect();
            let gate_h: Vec<f32> = (0..rows * width)
                .map(|i| match i % 97 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    3 => 0.0,
                    _ => ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 30.0,
                })
                .collect();
            let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            let partial = card.alloc(count * 4)?;
            partial.write(&bytes(&host))?;
            let lens = card.alloc(lens_h.len() * 4)?;
            lens.write(
                &lens_h
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            let gate = card.alloc(gate_h.len() * 4)?;
            gate.write(&bytes(&gate_h))?;
            let (plain, gated_chain, gated) = (
                card.alloc(rows * width * 4)?,
                card.alloc(rows * width * 4)?,
                card.alloc(rows * width * 4)?,
            );
            let cc = paged_flash_split::paged_flash_combine_launch_config(m, qh, 256)
                .ok_or("combine")?;
            combine.launch(
                cc.grid,
                cc.block,
                0,
                &[
                    Arg::Ptr(&partial),
                    Arg::Ptr(&lens),
                    Arg::Ptr(&plain),
                    Arg::U32(qh),
                    Arg::U32(splits),
                    Arg::U32(split),
                    Arg::U32(0),
                    Arg::U32(0),
                    Arg::U32(qh),
                ],
                None,
            )?;
            let n = (rows * width) as u32;
            sigmoid.launch(
                [n.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &[
                    Arg::Ptr(&plain),
                    Arg::Ptr(&gate),
                    Arg::Ptr(&gated_chain),
                    Arg::U32(n),
                ],
                None,
            )?;
            combine_gated.launch(
                cc.grid,
                cc.block,
                0,
                &[
                    Arg::Ptr(&partial),
                    Arg::Ptr(&lens),
                    Arg::Ptr(&gated),
                    Arg::Ptr(&gate),
                    Arg::U32(qh),
                    Arg::U32(splits),
                    Arg::U32(split),
                    Arg::U32(0),
                    Arg::U32(0),
                    Arg::U32(qh),
                ],
                None,
            )?;
            card.synchronize()?;
            let (mut a, mut b) = (vec![0u8; rows * width * 4], vec![0u8; rows * width * 4]);
            gated_chain.read(&mut a)?;
            gated.read(&mut b)?;
            let differing = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            println!(
                "combine m {m} q_heads {qh} splits {splits} split {split}: {differing} differing bytes"
            );
            if differing > 0 {
                failures += 1;
            }
        }
        if failures > 0 {
            return Err(format!("{failures} cases differ").into());
        }
        println!("all cases bit-identical");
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
