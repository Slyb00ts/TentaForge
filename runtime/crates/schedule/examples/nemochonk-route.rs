// =============================================================================
// File: nemochonk-route.rs
// Description: Compare class-7 router outputs with independent Q4 controls.
// Example: cargo run --release -p tenta-schedule --example nemochonk-route -- inputs.bin
// =============================================================================
use tenta_schedule::nemochonk::expert_route;
fn main() {
    let bytes = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    assert_eq!(bytes.len(), 112 * (512 * 2 + 10 * 4) * 4);
    let mut input = bytes.as_chunks::<4>().0.iter();
    let mut exact = 0;
    let mut wide = 0;
    let mut worst = 0f64;
    for _ in 0..112 {
        let mut word = || u32::from_le_bytes(*input.next().unwrap());
        let x: [f32; 512] = std::array::from_fn(|_| f32::from_bits(word()));
        let b: [f32; 512] = std::array::from_fn(|_| f32::from_bits(word()));
        let ids: [usize; 10] = std::array::from_fn(|_| word() as usize);
        let reference: [usize; 10] = std::array::from_fn(|_| word() as usize);
        let weights: [f64; 10] =
            std::array::from_fn(|_| f64::from_bits(word() as u64 | (word() as u64) << 32));
        let (got, w) = expert_route(&x, &b).unwrap();
        exact += usize::from(ids == got);
        wide += usize::from(reference == got);
        assert!(weights.iter().all(|v| v.is_finite()));
        if reference == got {
            for (a, e) in w.into_iter().zip(weights) {
                worst = worst.max((a as f64 - e).abs());
            }
        }
    }
    assert_eq!(input.len(), 0);
    assert_eq!((exact, wide), (112, 112));
    println!(
        "rows=112 external_order={exact} wide_order={wide} max_abs_weight_for_equal_order={worst}"
    );
}
