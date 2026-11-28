// =============================================================================
// File: float_mode.rs
// Description: Every W4A8 entry refuses, by name and before it writes, a thread whose floating-point mode flushes subnormals (x86 MXCSR FTZ or DAZ, aarch64 FPCR FZ), and answers the definition's bits again once the mode is IEEE's; the flushing mode is set on a thread of its own.
// Example: cargo test -p tenta-w4a8 --test float_mode
// =============================================================================

use tenta_cpu_simd::Isa;
use tenta_w4a8::{
    Expert, ExpertScratch, ExpertShape, KernelPath, Mxfp4Plane, QuantizedRows, W4a8Error,
    check_float_mode, expert_on, gated_silu, pack_plane, plane_bytes, product_on, quantize_row,
    unit_bytes,
};

/// The flushing bits of the thread's mode: MXCSR FTZ (bit 15) and DAZ (bit 6) one at a time and
/// together on x86_64, FPCR FZ (bit 24) on aarch64.
#[cfg(target_arch = "x86_64")]
const MODES: [u32; 3] = [1 << 15, 1 << 6, (1 << 15) | (1 << 6)];
#[cfg(target_arch = "aarch64")]
const MODES: [u32; 1] = [1 << 24];

#[cfg(target_arch = "x86_64")]
fn read_mode() -> u32 {
    let mut word = 0_u32;
    // SAFETY: `STMXCSR` stores the 32-bit MXCSR of this thread into `word`, which it may write.
    unsafe {
        std::arch::asm!("stmxcsr [{p}]", p = in(reg) &raw mut word, options(nostack));
    }
    word
}

#[cfg(target_arch = "x86_64")]
fn write_mode(word: u32) {
    // SAFETY: `LDMXCSR` loads this thread's MXCSR from `word` (only rounding, flush and mask bits
    // are set, none reserved); the test restores the saved word before the thread ends.
    unsafe {
        std::arch::asm!("ldmxcsr [{p}]", p = in(reg) &raw const word, options(nostack, readonly));
    }
}

#[cfg(target_arch = "aarch64")]
fn read_mode() -> u32 {
    let word: u64;
    // SAFETY: `MRS FPCR` reads this thread's floating-point control register.
    unsafe {
        std::arch::asm!("mrs {w}, fpcr", w = out(reg) word, options(nomem, nostack));
    }
    word as u32
}

#[cfg(target_arch = "aarch64")]
fn write_mode(word: u32) {
    // SAFETY: `MSR FPCR` writes this thread's floating-point control register; the test restores
    // the saved word before the thread ends.
    unsafe {
        std::arch::asm!("msr fpcr, {w}", w = in(reg) u64::from(word), options(nomem, nostack));
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn a_flushing_float_mode_is_refused_by_name_before_anything_is_written() {
    let isa = Isa::detect();
    let shape = ExpertShape {
        hidden: 64,
        intermediate: 32,
    };
    let (h, i) = (shape.hidden, shape.intermediate);
    // A unit whose scales are E8M0 1 (s = 2^-127, a subnormal) and 128.
    let mut unit = vec![0_u8; unit_bytes(h, i).unwrap()];
    let gu_bytes = plane_bytes(2 * i, h).unwrap();
    let dn_bytes = plane_bytes(h, i).unwrap();
    let gu_codes: Vec<u8> = (0..2 * i * h).map(|k| (k * 7 % 16) as u8).collect();
    let gu_e8m0: Vec<u8> = (0..2 * i * h / 32).map(|k| [1, 128][k % 2]).collect();
    let dn_codes: Vec<u8> = (0..h * i).map(|k| (k * 5 % 16) as u8).collect();
    let dn_e8m0 = vec![127_u8; h * i / 32];
    pack_plane(&gu_codes, &gu_e8m0, 2 * i, h, &mut unit[..gu_bytes]).unwrap();
    pack_plane(
        &dn_codes,
        &dn_e8m0,
        h,
        i,
        &mut unit[gu_bytes..gu_bytes + dn_bytes],
    )
    .unwrap();
    let expert = Expert::from_unit(&unit, shape).unwrap();
    let plane = Mxfp4Plane::new(&unit[..gu_bytes], 2 * i, h).unwrap();
    let values: Vec<f32> = (0..h).map(|k| (k as f32 - 31.5) / 32.0).collect();
    let mut x = QuantizedRows::new(1, h).unwrap();
    x.quantize(0, &values).unwrap();

    // The answers under the IEEE mode, on this thread.
    check_float_mode().unwrap();
    let mut want_product = vec![0.0_f32; 2 * i];
    product_on(
        isa,
        KernelPath::Auto,
        &plane,
        &x.rows(0..1).unwrap(),
        0..plane.groups(),
        &mut want_product,
    )
    .unwrap();
    let mut scratch = ExpertScratch::new(shape, 1).unwrap();
    let mut want_y = vec![0.0_f32; h];
    expert_on(
        isa,
        KernelPath::Auto,
        &expert,
        &x.rows(0..1).unwrap(),
        &mut scratch,
        &mut want_y,
    )
    .unwrap();

    for mode in MODES {
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let saved = read_mode();
                write_mode(saved | mode);
                let sentinel = f32::from_bits(0xdead_beef);
                let refused = Err(W4a8Error::FlushingFloatMode);
                assert_eq!(check_float_mode(), refused, "mode {mode:#x}");
                let mut out = vec![sentinel; 2 * i];
                let xs = x.rows(0..1).unwrap();
                for path in KernelPath::ALL.into_iter().filter(|p| p.available(isa)) {
                    let got = product_on(isa, path, &plane, &xs, 0..plane.groups(), &mut out);
                    assert_eq!(got, refused, "product on {} under {mode:#x}", path.name());
                }
                let mut scratch = ExpertScratch::new(shape, 1).unwrap();
                let mut y = vec![sentinel; h];
                let got = expert_on(isa, KernelPath::Auto, &expert, &xs, &mut scratch, &mut y);
                assert_eq!(got, refused, "expert under {mode:#x}");
                let mut silu = vec![sentinel; h];
                assert_eq!(gated_silu(isa, &values, &values, &mut silu), refused);
                let (mut q, mut d) = (vec![0_i8; h], vec![sentinel; h / 32]);
                assert_eq!(quantize_row(&values, &mut q, &mut d), refused);
                // Nothing was written.
                for buffer in [&out, &y, &silu, &d] {
                    assert!(buffer.iter().all(|v| v.to_bits() == 0xdead_beef));
                }
                assert!(q.iter().all(|c| *c == 0));
                // Back in the IEEE mode the same thread answers the definition's bits.
                write_mode(saved);
                check_float_mode().unwrap();
                product_on(
                    isa,
                    KernelPath::Auto,
                    &plane,
                    &xs,
                    0..plane.groups(),
                    &mut out,
                )
                .unwrap();
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&out), bits(&want_product));
                expert_on(isa, KernelPath::Auto, &expert, &xs, &mut scratch, &mut y).unwrap();
                assert_eq!(bits(&y), bits(&want_y));
            });
        });
    }
}
