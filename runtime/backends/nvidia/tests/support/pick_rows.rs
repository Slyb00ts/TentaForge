// =============================================================================
// File: pick_rows.rs
// Description: The rows and parameter sets the pick kernels are held to their definitions over: every shape the
//              definitions have a rule for (ties, signed zeros, infinities, NaNs, a steep peak, the weight floor).
// Example: let rows = pick_rows::rows_of(248_320, &mut Xorshift(1));
// =============================================================================

use tenta_device::plugin::repr::SamplingParamsRepr;

pub(crate) struct Xorshift(pub(crate) u64);

impl Xorshift {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

/// Rows of one width, every shape the definition has a rule for.
pub fn rows_of(width: usize, rng: &mut Xorshift) -> Vec<Vec<f32>> {
    let mut rows = Vec::new();
    let normal = |rng: &mut Xorshift| {
        (0..width)
            .map(|_| (rng.unit() + rng.unit() + rng.unit() - 1.5) * 4.0)
            .collect::<Vec<f32>>()
    };
    // model-shaped: a bulk and a few strong tokens
    let mut shaped = normal(rng);
    for _ in 0..8 {
        let at = rng.below(width);
        shaped[at] = 9.0 + rng.unit() * 6.0;
    }
    rows.push(shaped);
    rows.push(vec![0.0; width]);
    rows.push(
        (0..width)
            .map(|_| (rng.unit() * 2.0 - 1.0) * 10.0)
            .collect(),
    );
    // a peak tied across lanes, warps and the row
    let mut tied = vec![-1.0f32; width];
    for at in [0, width / 7, width / 3, width / 2, width - 1] {
        tied[at.min(width - 1)] = 5.0;
    }
    rows.push(tied);
    // a long run of equal values straddling every top-k and mass boundary
    let mut run: Vec<f32> = (0..width).map(|_| rng.unit() * 1.5 - 4.0).collect();
    let length = 3000.min(width / 2).max(1);
    let start = rng.below(width - length + 1);
    run[start..start + length].fill(2.0);
    run[width / 2] = 3.0;
    rows.push(run);
    // signed zeros
    let mut zeros = vec![0.0f32; width];
    for (at, value) in zeros.iter_mut().enumerate() {
        if at % 3 == 0 {
            *value = -0.0;
        }
    }
    zeros[width / 2] = -1.0;
    rows.push(zeros);
    // subnormal values
    rows.push(
        (0..width)
            .map(|_| {
                f32::from_bits((rng.next() % 0x7f_ffff) as u32)
                    * if rng.next() & 1 == 0 { 1.0 } else { -1.0 }
            })
            .collect(),
    );
    // levels with negative infinity
    let mut levels = normal(rng);
    for value in levels.iter_mut() {
        if rng.next().is_multiple_of(3) {
            *value = f32::NEG_INFINITY;
        }
    }
    rows.push(levels);
    let mut nan = normal(rng);
    nan[rng.below(width)] = f32::NAN;
    rows.push(nan);
    let mut inf = normal(rng);
    inf[rng.below(width)] = f32::INFINITY;
    rows.push(inf);
    rows.push(vec![f32::NEG_INFINITY; width]);
    rows.push(vec![f32::NAN; width]);
    // a peak far above the rest: every other weight is zero
    let mut steep = vec![0.0f32; width];
    steep[rng.below(width)] = 100.0;
    rows.push(steep);
    // values on the weight floor at temperature one: (x - 0) * log2(e) near -31
    let mut floor: Vec<f32> = (0..width).map(|_| -21.4 - rng.unit() * 0.2).collect();
    floor[rng.below(width)] = 0.0;
    rows.push(floor);
    // magnitudes that overflow the difference
    let mut huge: Vec<f32> = (0..width)
        .map(|_| if rng.next() & 1 == 0 { 3.0e38 } else { -3.0e38 })
        .collect();
    huge[rng.below(width)] = 3.4e38;
    rows.push(huge);
    rows
}

pub fn parameter_sets(rng: &mut Xorshift) -> Vec<SamplingParamsRepr> {
    let shape = [
        (1.0f32, 0.95f32, 20u32),
        (0.7, 0.8, 20),
        (1.0, 1.0, 0),
        (0.1, 1.0, 0),
        (2.0, 0.5, 40),
        (1.0, 1e-6, 0),
        (1.0, 1.0, 1),
        (1.0, 0.9, 3),
        (0.5, 0.99, 2000),
        (1.3, 0.3, 5),
        (1.0, 1.0, 17),
        (0.003, 0.95, 0),
        (4.0, 0.999, 0),
        (1.0, 0.95, 1),
    ];
    shape
        .iter()
        .map(|&(temperature, top_p, top_k)| SamplingParamsRepr {
            temperature,
            top_p,
            top_k,
            soft_cap: 0.0,
            seed: rng.next(),
            position: rng.next() >> (rng.next() % 40),
        })
        .collect()
}
