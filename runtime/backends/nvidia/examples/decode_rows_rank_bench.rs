// =============================================================================
// File: decode_rows_rank_bench.rs
// Description: The attention of decode-shaped rows (plain decode rows, a verify run's rows) at a tensor-group rank's
//              shape: the one-row tensor-core flash attention (`paged_flash_decode_split_f16` with its combine) for
//              seats x rows-a-seat from 1x1 to 4x8, against the exact prompt kernel (`prompt_attention_f16`), which
//              the multi-row verify runs used before the one attention order. Per layer, one pass, microseconds.
//              Diagnostic harness; it opens card 0 (CUDA_VISIBLE_DEVICES names the card).
// Example: cargo run --release -p tenta-backend-nvidia --example decode_rows_rank_bench -- [--q-heads 6] [--kv-heads 1] [--head-dim 256] [--positions 1900] [--window 2048]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::{
        driver::{Arg, DeviceBuffer, Driver},
        emitter::{
            EmitError, PtxKernel,
            kernels::{
                attention::{prompt_attention_f16, prompt_attention_launch_config},
                paged_flash_decode::{
                    paged_flash_decode_launch_config, paged_flash_decode_split_f16,
                },
                paged_flash_split::{
                    paged_flash_combine_f32, paged_flash_combine_launch_config,
                    split_workspace_floats,
                },
            },
        },
        engine::{EngineLimits, flash_decode_figures},
        kernel::Target,
    };
    let args: Vec<String> = std::env::args().collect();
    let number = |name: &str, default: u32| {
        args.windows(2)
            .find(|w| w[0] == name)
            .map_or(default, |w| w[1].parse().unwrap())
    };
    let (q_heads, kv_heads, head_dim) = (
        number("--q-heads", 6),
        number("--kv-heads", 1),
        number("--head-dim", 256),
    );
    let (positions, window) = (number("--positions", 1900), number("--window", 2048));
    let block_positions = 16u32;
    let max_blocks = (positions + 64).div_ceil(block_positions) as usize;
    // the card's architecture (sm_121a with `--sm121a`), which sets the rule's split cap
    let t = if std::env::args().any(|a| a == "--sm121a") {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    // the engine's own plan for this window
    let (split, splits, plan_rows) = flash_decode_figures(
        t,
        head_dim,
        q_heads,
        kv_heads,
        &EngineLimits {
            seats: 1,
            pool_blocks: window.div_ceil(block_positions) as usize,
            max_blocks: window.div_ceil(block_positions) as usize,
            max_rows: 64,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        },
    )
    .ok_or("no flash decode plan")?;
    println!("plan: split {split} splits {splits} rows a launch {plan_rows}");
    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }
    fn half(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let man = bits & 0x7f_ffff;
        if exp >= 31 {
            return sign | 0x7c00;
        }
        if exp <= 0 {
            return sign;
        }
        let mut h = (exp as u32) << 10 | (man >> 13);
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
            h += 1;
        }
        sign | h as u16
    }
    let card = Driver::load()?.open(0)?;
    let mut modules = Vec::new();
    let mut load = |kernel: Result<PtxKernel, EmitError>| -> Result<_, Box<dyn std::error::Error>> {
        let kernel = kernel.map_err(|e| format!("{e:?}"))?;
        let module = card.load_ptx(kernel.image.text())?;
        let function = module.function(&kernel.descriptor.name)?;
        modules.push(module);
        Ok(function)
    };
    let decode = load(paged_flash_decode_split_f16(
        t,
        head_dim,
        tenta_backend_nvidia::emitter::kernels::paged_flash::AttentionAccumulate::F16,
    ))?;
    let combine = load(paged_flash_combine_f32(
        t,
        head_dim,
        tenta_backend_nvidia::emitter::kernels::paged_flash::AttentionAccumulate::F16,
    ))?;
    let exact = load(prompt_attention_f16(t, head_dim))?;
    let up = |bytes: &[u8]| -> Result<DeviceBuffer, Box<dyn std::error::Error>> {
        let b = card.alloc(bytes.len().max(16))?;
        b.write(bytes)?;
        Ok(b)
    };
    let seats_max = 4usize;
    let mut rng = Rng(11);
    let pool_elems = seats_max * max_blocks * (kv_heads * block_positions * head_dim) as usize;
    let pool = |rng: &mut Rng| -> Result<DeviceBuffer, Box<dyn std::error::Error>> {
        up(&(0..pool_elems)
            .flat_map(|_| half(rng.unit()).to_le_bytes())
            .collect::<Vec<u8>>())
    };
    let (k_pool, v_pool) = (pool(&mut rng)?, pool(&mut rng)?);
    let width = (q_heads * head_dim) as usize;
    let max_rows = 64usize;
    let q = up(&(0..max_rows * width)
        .flat_map(|_| rng.unit().to_le_bytes())
        .collect::<Vec<u8>>())?;
    let out = card.alloc(max_rows * width * 4)?;
    let work = card.alloc(
        split_workspace_floats(
            plan_rows as usize,
            q_heads,
            head_dim,
            splits,
            tenta_backend_nvidia::emitter::kernels::paged_flash::AttentionAccumulate::F16,
        ) * 4,
    )?;
    let scale = 1.0 / (head_dim as f32).sqrt();
    println!(
        "seats x rows | exact prompt kernel (verify rows before the one order) | flash decode rows (now)"
    );
    for (seats, per_seat) in [
        (1u32, 1u32),
        (2, 1),
        (3, 1),
        (4, 1),
        (1, 2),
        (1, 4),
        (1, 8),
        (2, 2),
        (2, 4),
        (3, 4),
        (2, 8),
        (3, 8),
        (4, 8),
    ] {
        let m = seats * per_seat;
        let table = up(&(0..m)
            .flat_map(|r| {
                let seat = r / per_seat;
                (0..max_blocks as u32)
                    .flat_map(move |b| (seat * max_blocks as u32 + b).to_le_bytes())
            })
            .collect::<Vec<u8>>())?;
        let lens = up(&(0..m)
            .flat_map(|r| (positions + r % per_seat + 1).to_le_bytes())
            .collect::<Vec<u8>>())?;
        let flash = || -> Result<(), Box<dyn std::error::Error>> {
            let mut first = 0u32;
            while first < m {
                let count = (m - first).min(plan_rows);
                let (r, n) = (first as usize, count as usize);
                let v_q = q.view(r * width * 4, n * width * 4)?;
                let v_table = table.view(r * max_blocks * 4, n * max_blocks * 4)?;
                let v_len = lens.view(r * 4, n * 4)?;
                let v_out = out.view(r * width * 4, n * width * 4)?;
                let fc =
                    paged_flash_decode_launch_config(count, kv_heads, splits).ok_or("launch")?;
                decode.launch(
                    fc.grid,
                    fc.block,
                    0,
                    &[
                        Arg::View(&v_q),
                        Arg::Ptr(&k_pool),
                        Arg::Ptr(&v_pool),
                        Arg::View(&v_table),
                        Arg::View(&v_len),
                        Arg::Ptr(&work),
                        Arg::U32(q_heads),
                        Arg::U32(kv_heads),
                        Arg::U32(max_blocks as u32),
                        Arg::U32(1),
                        Arg::U32(splits),
                        Arg::U32(split),
                        Arg::U32(0),
                        Arg::U32(scale.to_bits()),
                    ],
                    None,
                )?;
                let cc =
                    paged_flash_combine_launch_config(count, q_heads, head_dim).ok_or("launch")?;
                combine.launch(
                    cc.grid,
                    cc.block,
                    0,
                    &[
                        Arg::Ptr(&work),
                        Arg::View(&v_len),
                        Arg::View(&v_out),
                        Arg::U32(q_heads),
                        Arg::U32(splits),
                        Arg::U32(split),
                        Arg::U32(0),
                    ],
                    None,
                )?;
                first += count;
            }
            Ok(())
        };
        let old = || -> Result<(), Box<dyn std::error::Error>> {
            let at =
                prompt_attention_launch_config(m, per_seat, q_heads, head_dim).ok_or("launch")?;
            exact.launch(
                at.grid,
                at.block,
                0,
                &[
                    Arg::Ptr(&q),
                    Arg::Ptr(&k_pool),
                    Arg::Ptr(&v_pool),
                    Arg::Ptr(&table),
                    Arg::Ptr(&lens),
                    Arg::Ptr(&out),
                    Arg::U32(q_heads),
                    Arg::U32(kv_heads),
                    Arg::U32(block_positions),
                    Arg::U32(max_blocks as u32),
                    Arg::U32(scale.to_bits()),
                    Arg::U32(per_seat),
                ],
                None,
            )?;
            Ok(())
        };
        let time = |f: &dyn Fn() -> Result<(), Box<dyn std::error::Error>>| -> Result<f64, Box<dyn std::error::Error>> {
            f()?;
            card.synchronize()?;
            let started = std::time::Instant::now();
            for _ in 0..200 {
                f()?;
            }
            card.synchronize()?;
            Ok(started.elapsed().as_secs_f64() / 200.0 * 1e6)
        };
        let flash_us = time(&flash)?;
        let old_us = if per_seat > 1 {
            format!("{:.1} us", time(&old)?)
        } else {
            "(flash decode before too)".to_owned()
        };
        println!("{seats} x {per_seat} | {old_us} | {flash_us:.1} us");
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}
