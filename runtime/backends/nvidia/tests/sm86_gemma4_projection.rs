// =============================================================================
// File: sm86_gemma4_projection.rs
// Description: Gemma 4's F16 per-layer projection on a card answers the CPU Gemma 4 oracle's exact product bit for bit,
//              at every token count of the matrix-vector product.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test sm86_gemma4_projection -- --ignored --test-threads=1
// =============================================================================

#![cfg(any(target_os = "linux", windows))]

use tenta_backend_cpu::gemma4_oracle;
use tenta_backend_nvidia::driver::{Arg, Driver};
use tenta_backend_nvidia::emitter::kernels::gemma4_projection::{
    GEMV_LANES, GEMV_MOST_ROWS, PROJECTION_MOST_TOKENS, gemma4_f16_gemv, gemv_launch_config,
};
use tenta_backend_nvidia::kernel::Target;

struct Draw(u32);

impl Draw {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    /// A value of either sign between 2^-6 and 4.
    fn value(&mut self) -> f32 {
        let bits = self.next();
        let magnitude =
            (1.0 + (bits & 0xffff) as f32 / 65_536.0) * 2f32.powi((bits >> 16) as i32 % 8 - 6);
        if bits >> 31 == 1 {
            -magnitude
        } else {
            magnitude
        }
    }

    /// A finite half of either sign between 2^-10 and 2 (the projection's weights are small).
    fn half(&mut self) -> u16 {
        let bits = self.next();
        let exponent = 5 + (bits >> 10) % 11;
        ((bits >> 31) as u16) << 15 | (exponent as u16) << 10 | (bits & 0x3ff) as u16
    }
}

/// The same bits, or a NaN on both sides: a NaN's payload is the device's.
fn same(got: f32, want: f32) -> bool {
    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
}

/// **The projection is the oracle's exact product** (ignored: a card): E2B's 8,960 rows of 1,536, 3,000 rows of 2,560
/// (not a multiple of the block's rows), 515 rows of 1,600 (columns not whole blocks of 256, the CPU's other form) and
/// 300 rows of 64 (one turn); every token count, lanes and rows a thread at full and short `m`, a token holding a NaN
/// and one an infinity, and a row of zeros among the weights.
#[test]
#[ignore = "a card"]
fn the_projection_answers_the_oracle_bit_for_bit() {
    let card = Driver::load().expect("driver").open(0).expect("card");
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    let mut draw = Draw(0x1357_9bdf);
    let upload = |data: &[u8]| {
        let buffer = card.alloc(data.len().max(4)).expect("alloc");
        buffer.write(data).expect("write");
        buffer
    };
    for (n, columns) in [
        (8_960_usize, 1536_usize),
        (3_000, 2560),
        (515, 1600),
        (300, 64),
    ] {
        let mut plane: Vec<u8> = (0..n * columns)
            .flat_map(|_| draw.half().to_le_bytes())
            .collect();
        plane[5 * columns * 2..6 * columns * 2].fill(0);
        let wb = upload(&plane);
        for (tokens, lanes, rows) in (1..=PROJECTION_MOST_TOKENS)
            .flat_map(|t| GEMV_LANES.map(move |l| (t, l)))
            .flat_map(|(t, l)| (1..=GEMV_MOST_ROWS).map(move |r| (t, l, r)))
        {
            let ptx = gemma4_f16_gemv(target, tokens, lanes, rows).expect("projection");
            let module = card.load_ptx(ptx.image.text()).expect("module");
            let function = module.function(&ptx.descriptor.name).expect("function");
            for m in std::collections::BTreeSet::from([tokens, tokens.div_ceil(2)]) {
                let m = m as usize;
                let mut inputs: Vec<f32> = (0..m * columns).map(|_| draw.value()).collect();
                if m >= 2 {
                    inputs[columns + 17] = f32::NAN;
                }
                if m >= 3 {
                    inputs[3 * columns - 3] = f32::INFINITY;
                }
                let xb = upload(
                    &inputs
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                );
                let out = upload(&vec![0xff_u8; tokens as usize * n * 4]);
                let config =
                    gemv_launch_config(columns as u32, n as u32, m as u32, tokens, lanes, rows)
                        .expect("launch");
                function
                    .launch(
                        config.grid,
                        config.block,
                        config.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&wb),
                            Arg::Ptr(&xb),
                            Arg::Ptr(&out),
                            Arg::U32(columns as u32),
                            Arg::U32(n as u32),
                            Arg::U32(m as u32),
                        ],
                        None,
                    )
                    .expect("launch");
                card.synchronize().expect("sync");
                let mut got = vec![0_u8; tokens as usize * n * 4];
                out.read(&mut got).expect("read");
                let got: Vec<u32> = got
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| u32::from_le_bytes(*w))
                    .collect();
                let want =
                    gemma4_oracle::f16_product(&plane, n, columns, &inputs, m).expect("oracle");
                let differing: Vec<usize> = (0..m * n)
                    .filter(|&i| !same(f32::from_bits(got[i]), want[i]))
                    .collect();
                assert!(
                    differing.is_empty(),
                    "{n}x{columns} t{tokens} l{lanes} r{rows} m{m}: {} outputs differ, the first {} ({} against {})",
                    differing.len(),
                    differing[0],
                    f32::from_bits(got[differing[0]]),
                    want[differing[0]]
                );
                assert!(
                    got[m * n..].iter().all(|&w| w == u32::MAX),
                    "{n}x{columns} t{tokens} m{m}: a token past m was written"
                );
            }
        }
        println!("{n} rows of {columns}: every token count answers the oracle");
    }
}
