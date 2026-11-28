// =============================================================================
// File: noise.rs
// Description: Seeded unit normals for the duration flow and the prior sample: a counter-based generator keyed by (seed, tensor, element index), so launch geometry cannot change a bit, and a sequential source for tools.
// Example: let draws = tenta_tts::noise::normals(7, 0, 16);
// =============================================================================

/// SplitMix64 feeding Box-Muller: the same seed, the same draws, on every machine.
#[derive(Clone, Debug)]
pub struct SeededNormals {
    state: u64,
    spare: Option<f32>,
}

impl SeededNormals {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        // 53 random bits in (0, 1].
        ((self.next_u64() >> 11) as f64 + 1.0) / (1_u64 << 53) as f64
    }

    /// The next unit normal.
    pub fn next_normal(&mut self) -> f32 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        let (u1, u2) = (self.unit(), self.unit());
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        self.spare = Some((radius * angle.sin()) as f32);
        (radius * angle.cos()) as f32
    }

    /// The next `count` unit normals.
    pub fn take(&mut self, count: usize) -> Vec<f32> {
        (0..count).map(|_| self.next_normal()).collect()
    }
}

const PHILOX_M0: u64 = 0xD251_1F53;
const PHILOX_M1: u64 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;

/// **Philox-4x32-10** of `counter` under `key` (Salmon et al., 2011).
#[must_use]
pub const fn philox4x32_10(mut counter: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    let mut round = 0;
    while round < 10 {
        let product0 = PHILOX_M0 * counter[0] as u64;
        let product1 = PHILOX_M1 * counter[2] as u64;
        counter = [
            (product1 >> 32) as u32 ^ counter[1] ^ key[0],
            product1 as u32,
            (product0 >> 32) as u32 ^ counter[3] ^ key[1],
            product0 as u32,
        ];
        key = [
            key[0].wrapping_add(PHILOX_W0),
            key[1].wrapping_add(PHILOX_W1),
        ];
        round += 1;
    }
    counter
}

fn unit_from(high: u32, low: u32) -> f64 {
    // 53 random bits in (0, 1].
    ((((u64::from(high) << 32) | u64::from(low)) >> 11) as f64 + 1.0) / (1_u64 << 53) as f64
}

/// **Element `index` of tensor `stream` under `seed`** (ADR-0013 amendment of 2026-11-01): the block
/// `index / 2` of Philox-4x32-10 with the counter `[block, block >> 32, stream, 0]` and the key
/// `[seed, seed >> 32]`, Box-Muller over its two pairs of words, the cosine branch for an even
/// element and the sine branch for an odd one.
#[must_use]
pub fn normal(seed: u64, stream: u32, index: u64) -> f32 {
    let block = index / 2;
    let words = philox4x32_10(
        [block as u32, (block >> 32) as u32, stream, 0],
        [seed as u32, (seed >> 32) as u32],
    );
    let (u1, u2) = (unit_from(words[0], words[1]), unit_from(words[2], words[3]));
    let radius = (-2.0 * u1.ln()).sqrt();
    let angle = std::f64::consts::TAU * u2;
    (if index.is_multiple_of(2) {
        radius * angle.cos()
    } else {
        radius * angle.sin()
    }) as f32
}

/// The first `count` elements of tensor `stream` under `seed`.
#[must_use]
pub fn normals(seed: u64, stream: u32, count: usize) -> Vec<f32> {
    (0..count as u64)
        .map(|index| normal(seed, stream, index))
        .collect()
}
