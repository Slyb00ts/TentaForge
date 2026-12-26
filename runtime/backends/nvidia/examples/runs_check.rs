// =============================================================================
// File: runs_check.rs
// Description: Device check of `conv_silu_runs_f32` and `delta_rule_runs_f32`: runs of different lengths on several
//              seats, with the output window and state beside the input ones, must leave the input as it was and
//              write exactly what the original kernels write in place for each run alone (every bit); a second
//              launch over the first tokens of a run from the same input must write the state after those tokens
//              (the replay a speculative commit relies on).
// Example: cargo run --release -p tenta-backend-nvidia --example runs_check
// =============================================================================

#![allow(clippy::needless_range_loop)]
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod real {

    use std::sync::Arc;

    use tenta_backend_nvidia::{
        driver::{Arg, Card, DeviceBuffer, Driver},
        emitter::kernels::{
            recurrence::{
                PageStride, conv_launch_config, conv_silu_f32, delta_launch_config, delta_rule_f32,
            },
            recurrence_runs::{conv_silu_runs_f32, delta_rule_runs_f32},
        },
        kernel::Target,
    };

    type R<T> = Result<T, Box<dyn std::error::Error>>;

    const WIDTH: usize = 64;
    const KEY_HEADS: usize = 2;
    const VALUE_HEADS: usize = 4;
    const TAPS: usize = 4;
    const CHANNELS: usize = 2 * KEY_HEADS * WIDTH + VALUE_HEADS * WIDTH;

    struct Rng(u64);

    impl Rng {
        fn f32(&mut self, scale: f32) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32(scale)).collect()
        }
    }

    fn bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn words(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn up(card: &Arc<Card>, data: &[u8]) -> R<DeviceBuffer> {
        let b = card.alloc(data.len().max(16))?;
        b.write(data)?;
        Ok(b)
    }

    fn down(b: &DeviceBuffer, len: usize) -> R<Vec<u8>> {
        let mut out = vec![0u8; len];
        b.read(&mut out)?;
        Ok(out)
    }

    pub fn main() -> R<()> {
        let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
        let driver = Driver::load()?;
        let card = driver.open(0)?;
        let t = Target::Sm121a;
        let load = |k: tenta_backend_nvidia::emitter::PtxKernel| -> R<_> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
        let (_m1, conv) = load(conv_silu_f32(t, PageStride::Packed).map_err(e)?)?;
        let (_m2, delta) = load(delta_rule_f32(t, WIDTH as u32).map_err(e)?)?;
        let (_m3, conv_runs) = load(conv_silu_runs_f32(t, PageStride::Packed).map_err(e)?)?;
        let (_m4, delta_runs) = load(delta_rule_runs_f32(t, WIDTH as u32).map_err(e)?)?;
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);

        let lens = [3usize, 1, 2, 4];
        let seats = lens.len();
        let rows: usize = lens.iter().sum();
        let starts: Vec<u32> = lens
            .iter()
            .scan(0u32, |acc, &l| {
                let s = *acc;
                *acc += l as u32;
                Some(s)
            })
            .collect();
        let counts: Vec<u32> = lens.iter().map(|&l| l as u32).collect();
        // seat i reads slot (seats - 1 - i) and its shadow is slot i + seats
        let slots_in: Vec<u32> = (0..seats as u32).rev().collect();
        let slots_out: Vec<u32> = (0..seats as u32).map(|i| i + seats as u32).collect();

        let mixed = rng.vec(rows * CHANNELS, 1.0);
        let z = rng.vec(rows * VALUE_HEADS * WIDTH, 1.0);
        let alpha = rng.vec(rows * VALUE_HEADS, 1.0);
        let beta = rng.vec(rows * VALUE_HEADS, 1.0);
        let dt_bias = rng.vec(VALUE_HEADS, 0.5);
        let a_log: Vec<f32> = rng
            .vec(VALUE_HEADS, 0.5)
            .iter()
            .map(|v| -(v.abs() + 0.1))
            .collect();
        let norm: Vec<f32> = rng.vec(WIDTH, 0.2).iter().map(|v| 1.0 + v).collect();
        let weights = rng.vec(CHANNELS * TAPS, 0.5);
        let slot_total = 2 * seats;
        let window_len = slot_total * TAPS * CHANNELS;
        let state_len = slot_total * VALUE_HEADS * WIDTH * WIDTH;
        let window0 = rng.vec(window_len, 1.0);
        let state0 = rng.vec(state_len, 0.3);

        let conv_cfg = |m: usize| conv_launch_config(m as u32, CHANNELS as u32).unwrap();
        let delta_cfg =
            |m: usize| delta_launch_config(m as u32, VALUE_HEADS as u32, WIDTH as u32).unwrap();
        let coef = VALUE_HEADS as u32;
        let scale = 1.0 / (WIDTH as f32).sqrt();
        let eps = 1e-6f32;

        // ---- the runs kernels: input buffers untouched, output buffers written -------------------------------------
        let mixed_d = up(&card, &bytes(&mixed))?;
        let z_d = up(&card, &bytes(&z))?;
        let alpha_d = up(&card, &bytes(&alpha))?;
        let beta_d = up(&card, &bytes(&beta))?;
        let dt_d = up(&card, &bytes(&dt_bias))?;
        let a_d = up(&card, &bytes(&a_log))?;
        let norm_d = up(&card, &bytes(&norm))?;
        let w_d = up(&card, &bytes(&weights))?;
        let window_in = up(&card, &bytes(&window0))?;
        let window_out = up(&card, &bytes(&window0))?;
        let state_in = up(&card, &bytes(&state0))?;
        let state_out = up(&card, &bytes(&state0))?;
        let slots_in_d = up(&card, &words(&slots_in))?;
        let slots_out_d = up(&card, &words(&slots_out))?;
        let starts_d = up(&card, &words(&starts))?;
        let counts_d = up(&card, &words(&counts))?;
        let conv_out = card.alloc(rows * CHANNELS * 4)?;
        let attended = card.alloc(rows * VALUE_HEADS * WIDTH * 4)?;
        eprintln!(
            "launching conv_runs {seats} grid {:?}",
            conv_cfg(seats).grid
        );
        let c = conv_cfg(seats);
        conv_runs.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&mixed_d),
                Arg::Ptr(&window_in),
                Arg::Ptr(&window_out),
                Arg::Ptr(&slots_in_d),
                Arg::Ptr(&slots_out_d),
                Arg::Ptr(&starts_d),
                Arg::Ptr(&counts_d),
                Arg::Ptr(&w_d),
                Arg::Ptr(&conv_out),
                Arg::U32(TAPS as u32),
                Arg::U32(CHANNELS as u32),
                Arg::U32(seats as u32),
            ],
            None,
        )?;
        let d = delta_cfg(seats);
        delta_runs.launch(
            d.grid,
            d.block,
            0,
            &[
                Arg::Ptr(&conv_out),
                Arg::Ptr(&z_d),
                Arg::Ptr(&alpha_d),
                Arg::Ptr(&beta_d),
                Arg::Ptr(&dt_d),
                Arg::Ptr(&a_d),
                Arg::Ptr(&norm_d),
                Arg::Ptr(&state_in),
                Arg::Ptr(&state_out),
                Arg::Ptr(&slots_in_d),
                Arg::Ptr(&slots_out_d),
                Arg::Ptr(&starts_d),
                Arg::Ptr(&counts_d),
                Arg::Ptr(&attended),
                Arg::U32(VALUE_HEADS as u32),
                Arg::U32(KEY_HEADS as u32),
                Arg::U32(seats as u32),
                Arg::U32(coef),
                Arg::U32(eps.to_bits()),
                Arg::U32(scale.to_bits()),
            ],
            None,
        )?;
        eprintln!("first pair launched");
        card.synchronize()?;
        let got_window_in = down(&window_in, window_len * 4)?;
        let got_window_out = down(&window_out, window_len * 4)?;
        let got_state_in = down(&state_in, state_len * 4)?;
        let got_state_out = down(&state_out, state_len * 4)?;
        let got_attended = down(&attended, rows * VALUE_HEADS * WIDTH * 4)?;
        let got_conv = down(&conv_out, rows * CHANNELS * 4)?;
        println!(
            "input window unchanged: {}; input state unchanged: {}",
            got_window_in == bytes(&window0),
            got_state_in == bytes(&state0)
        );
        if got_window_in != bytes(&window0) || got_state_in != bytes(&state0) {
            return Err("a runs kernel wrote its input window or state".into());
        }

        // ---- the originals, one run at a time, in place on fresh copies -------------------------------------------
        let mut want_window = bytes(&window0);
        let mut want_state = bytes(&state0);
        let mut want_attended = vec![0u8; rows * VALUE_HEADS * WIDTH * 4];
        let mut want_conv = vec![0u8; rows * CHANNELS * 4];
        let (taps_bytes, win_slot) = (TAPS * CHANNELS * 4, TAPS * CHANNELS * 4);
        let st_slot = VALUE_HEADS * WIDTH * WIDTH * 4;
        for i in 0..seats {
            let (n, s0) = (lens[i], starts[i] as usize);
            let (src, dst) = (slots_in[i] as usize, slots_out[i] as usize);
            // the original works in place: put the input slot into slot 0 of a one-seat copy
            let w1 = up(
                &card,
                &bytes(&window0)[src * win_slot..(src + 1) * win_slot],
            )?;
            let s1 = up(&card, &bytes(&state0)[src * st_slot..(src + 1) * st_slot])?;
            let m1 = up(&card, &bytes(&mixed[s0 * CHANNELS..(s0 + n) * CHANNELS]))?;
            let z1 = up(
                &card,
                &bytes(&z[s0 * VALUE_HEADS * WIDTH..(s0 + n) * VALUE_HEADS * WIDTH]),
            )?;
            let al1 = up(
                &card,
                &bytes(&alpha[s0 * VALUE_HEADS..(s0 + n) * VALUE_HEADS]),
            )?;
            let be1 = up(
                &card,
                &bytes(&beta[s0 * VALUE_HEADS..(s0 + n) * VALUE_HEADS]),
            )?;
            let zero = up(&card, &words(&[0]))?;
            let co1 = card.alloc(n * CHANNELS * 4)?;
            let at1 = card.alloc(n * VALUE_HEADS * WIDTH * 4)?;
            let c = conv_cfg(1);
            conv.launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&m1),
                    Arg::Ptr(&w1),
                    Arg::Ptr(&zero),
                    Arg::Ptr(&w_d),
                    Arg::Ptr(&co1),
                    Arg::U32(TAPS as u32),
                    Arg::U32(CHANNELS as u32),
                    Arg::U32(1),
                    Arg::U32(n as u32),
                ],
                None,
            )?;
            let d = delta_cfg(1);
            delta.launch(
                d.grid,
                d.block,
                0,
                &[
                    Arg::Ptr(&co1),
                    Arg::Ptr(&z1),
                    Arg::Ptr(&al1),
                    Arg::Ptr(&be1),
                    Arg::Ptr(&dt_d),
                    Arg::Ptr(&a_d),
                    Arg::Ptr(&norm_d),
                    Arg::Ptr(&s1),
                    Arg::Ptr(&zero),
                    Arg::Ptr(&at1),
                    Arg::U32(VALUE_HEADS as u32),
                    Arg::U32(KEY_HEADS as u32),
                    Arg::U32(1),
                    Arg::U32(n as u32),
                    Arg::U32(coef),
                    Arg::U32(eps.to_bits()),
                    Arg::U32(scale.to_bits()),
                ],
                None,
            )?;
            card.synchronize()?;
            want_window[dst * win_slot..(dst + 1) * win_slot]
                .copy_from_slice(&down(&w1, win_slot)?);
            want_state[dst * st_slot..(dst + 1) * st_slot].copy_from_slice(&down(&s1, st_slot)?);
            want_attended[s0 * VALUE_HEADS * WIDTH * 4..(s0 + n) * VALUE_HEADS * WIDTH * 4]
                .copy_from_slice(&down(&at1, n * VALUE_HEADS * WIDTH * 4)?);
            want_conv[s0 * CHANNELS * 4..(s0 + n) * CHANNELS * 4]
                .copy_from_slice(&down(&co1, n * CHANNELS * 4)?);
            let _ = taps_bytes;
        }
        let diff = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(x, y)| x != y).count();
        println!(
            "ragged runs against the originals run by run: conv out {} window {} delta out {} state {} differing bytes",
            diff(&got_conv, &want_conv),
            diff(&got_window_out, &want_window),
            diff(&got_attended, &want_attended),
            diff(&got_state_out, &want_state)
        );
        let ragged = diff(&got_conv, &want_conv)
            + diff(&got_window_out, &want_window)
            + diff(&got_attended, &want_attended)
            + diff(&got_state_out, &want_state);
        if ragged != 0 {
            return Err(format!("{ragged} bytes differ from the originals run by run").into());
        }

        // ---- replay: the first `kept` tokens of each run over the real state equal the original's state after them ----
        let kept: Vec<u32> = lens.iter().map(|&l| (l as u32).div_ceil(2)).collect();
        let kept_d = up(&card, &words(&kept))?;
        let window_r = up(&card, &bytes(&window0))?;
        let state_r = up(&card, &bytes(&state0))?;
        // replay writes the real slots (output slots = input slots)
        let c = conv_cfg(seats);
        conv_runs.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&mixed_d),
                Arg::Ptr(&window_r),
                Arg::Ptr(&window_r),
                Arg::Ptr(&slots_in_d),
                Arg::Ptr(&slots_in_d),
                Arg::Ptr(&starts_d),
                Arg::Ptr(&kept_d),
                Arg::Ptr(&w_d),
                Arg::Ptr(&conv_out),
                Arg::U32(TAPS as u32),
                Arg::U32(CHANNELS as u32),
                Arg::U32(seats as u32),
            ],
            None,
        )?;
        let d = delta_cfg(seats);
        delta_runs.launch(
            d.grid,
            d.block,
            0,
            &[
                Arg::Ptr(&conv_out),
                Arg::Ptr(&z_d),
                Arg::Ptr(&alpha_d),
                Arg::Ptr(&beta_d),
                Arg::Ptr(&dt_d),
                Arg::Ptr(&a_d),
                Arg::Ptr(&norm_d),
                Arg::Ptr(&state_r),
                Arg::Ptr(&state_r),
                Arg::Ptr(&slots_in_d),
                Arg::Ptr(&slots_in_d),
                Arg::Ptr(&starts_d),
                Arg::Ptr(&kept_d),
                Arg::Ptr(&attended),
                Arg::U32(VALUE_HEADS as u32),
                Arg::U32(KEY_HEADS as u32),
                Arg::U32(seats as u32),
                Arg::U32(coef),
                Arg::U32(eps.to_bits()),
                Arg::U32(scale.to_bits()),
            ],
            None,
        )?;
        card.synchronize()?;
        let replay_window = down(&window_r, window_len * 4)?;
        let replay_state = down(&state_r, state_len * 4)?;
        // the originals for the kept prefix of each run, in place
        let mut want_rw = bytes(&window0);
        let mut want_rs = bytes(&state0);
        for i in 0..seats {
            let (n, s0) = (kept[i] as usize, starts[i] as usize);
            let src = slots_in[i] as usize;
            let w1 = up(
                &card,
                &bytes(&window0)[src * win_slot..(src + 1) * win_slot],
            )?;
            let s1 = up(&card, &bytes(&state0)[src * st_slot..(src + 1) * st_slot])?;
            let m1 = up(&card, &bytes(&mixed[s0 * CHANNELS..(s0 + n) * CHANNELS]))?;
            let z1 = up(
                &card,
                &bytes(&z[s0 * VALUE_HEADS * WIDTH..(s0 + n) * VALUE_HEADS * WIDTH]),
            )?;
            let al1 = up(
                &card,
                &bytes(&alpha[s0 * VALUE_HEADS..(s0 + n) * VALUE_HEADS]),
            )?;
            let be1 = up(
                &card,
                &bytes(&beta[s0 * VALUE_HEADS..(s0 + n) * VALUE_HEADS]),
            )?;
            let zero = up(&card, &words(&[0]))?;
            let co1 = card.alloc(n * CHANNELS * 4)?;
            let at1 = card.alloc(n * VALUE_HEADS * WIDTH * 4)?;
            let c = conv_cfg(1);
            conv.launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&m1),
                    Arg::Ptr(&w1),
                    Arg::Ptr(&zero),
                    Arg::Ptr(&w_d),
                    Arg::Ptr(&co1),
                    Arg::U32(TAPS as u32),
                    Arg::U32(CHANNELS as u32),
                    Arg::U32(1),
                    Arg::U32(n as u32),
                ],
                None,
            )?;
            let d = delta_cfg(1);
            delta.launch(
                d.grid,
                d.block,
                0,
                &[
                    Arg::Ptr(&co1),
                    Arg::Ptr(&z1),
                    Arg::Ptr(&al1),
                    Arg::Ptr(&be1),
                    Arg::Ptr(&dt_d),
                    Arg::Ptr(&a_d),
                    Arg::Ptr(&norm_d),
                    Arg::Ptr(&s1),
                    Arg::Ptr(&zero),
                    Arg::Ptr(&at1),
                    Arg::U32(VALUE_HEADS as u32),
                    Arg::U32(KEY_HEADS as u32),
                    Arg::U32(1),
                    Arg::U32(n as u32),
                    Arg::U32(coef),
                    Arg::U32(eps.to_bits()),
                    Arg::U32(scale.to_bits()),
                ],
                None,
            )?;
            card.synchronize()?;
            want_rw[src * win_slot..(src + 1) * win_slot].copy_from_slice(&down(&w1, win_slot)?);
            want_rs[src * st_slot..(src + 1) * st_slot].copy_from_slice(&down(&s1, st_slot)?);
        }
        println!(
            "replay of the kept prefixes over the real state: window {} state {} differing bytes",
            diff(&replay_window, &want_rw),
            diff(&replay_state, &want_rs)
        );
        if diff(&replay_window, &want_rw) + diff(&replay_state, &want_rs) != 0 {
            return Err("the replay of the kept prefixes differs from the originals".into());
        }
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
