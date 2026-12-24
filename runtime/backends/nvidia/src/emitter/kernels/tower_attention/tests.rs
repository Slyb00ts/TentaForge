// =============================================================================
// File: tests.rs
// Description: The tower's attention as text, and block by block on the host against its definition.
// Example: cargo test -p tenta-backend-nvidia --features nvidia tower_attention
// =============================================================================

use super::super::interpreter::{Memory, run};
use super::*;

const TILES: [AttentionTile; 3] = [
    AttentionTile { warps: 8, depth: 2 },
    AttentionTile { warps: 4, depth: 3 },
    AttentionTile {
        warps: 16,
        depth: 2,
    },
];

#[test]
fn every_tile_builds_within_a_cards_shared_memory() {
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        for tile in TILES {
            tower_attention(target, tile).unwrap();
        }
        assert!(AttentionTile::of(target).shared() <= 100 << 10);
    }
}

#[test]
fn a_launch_covers_every_patch_and_head() {
    let tile = AttentionTile { warps: 8, depth: 2 };
    let own = attention_grid(tile, [1201, 16]).unwrap();
    assert_eq!((own.grid, own.block), ([10, 16, 1], [32, 8, 1]));
    assert!(attention_grid(tile, [0, 16]).is_none() && attention_grid(tile, [1, 0]).is_none());
}

/// The rows of a window by the definition: scores in order, a softmax over all patches, the values weighed.
fn answer(planes: &[Vec<f32>; 3], [patches, heads]: [usize; 2], scale: f32) -> Vec<f32> {
    let head = TOWER_HEAD as usize;
    let row = |plane: &[f32], patch: usize, own: usize| -> Vec<f64> {
        let at = (patch * heads + own) * head;
        plane[at..at + head].iter().map(|&x| f64::from(x)).collect()
    };
    let mut out = Vec::new();
    for (patch, own) in (0..patches).flat_map(|p| (0..heads).map(move |h| (p, h))) {
        let query = row(&planes[0], patch, own);
        let scores: Vec<f64> = (0..patches)
            .map(|key| {
                let key = row(&planes[1], key, own);
                f64::from(scale) * query.iter().zip(&key).map(|(a, b)| a * b).sum::<f64>()
            })
            .collect();
        let most = scores.iter().copied().fold(f64::MIN, f64::max);
        let shares: Vec<f64> = scores.iter().map(|score| (score - most).exp()).collect();
        let total: f64 = shares.iter().sum();
        let mut sums = vec![0f64; head];
        for (key, share) in shares.iter().enumerate() {
            for (sum, value) in sums.iter_mut().zip(row(&planes[2], key, own)) {
                *sum += share / total * value;
            }
        }
        out.extend(sums.iter().map(|&sum| sum as f32));
    }
    out
}

/// Windows whose last tile and last block of rows are not whole, scores that lie close and scores that climb by more than
/// [`AHEAD`] along the keys, every tile: the rows of the definition, to what FP16 leaves of them, and the same bits
/// whatever a block holds.
///
/// **Mutation.** Leave out the scaling of the sums where `m` moves, or read the next tile's stage: far off. Count the
/// shares as they were before their rounding: the rows of equal values fail.
#[test]
fn rows_are_the_definitions_whatever_a_block_holds() {
    let (mut seed, heads) = (0x2545_f491_4f6c_dd1d_u64, 2);
    let mut noise = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1 << 24) as f32 * 2.0 - 1.0
    };
    for (patches, climb) in [(70, 0.0), (139, 0.02), (192, 0.1)] {
        let count = patches * heads * TOWER_HEAD as usize;
        let mut planes: [Vec<f32>; 3] =
            std::array::from_fn(|_| (0..count).map(|_| noise()).collect());
        let row = heads * TOWER_HEAD as usize;
        let first_queries = planes[0][..row].to_vec();
        for (at, key) in planes[1].iter_mut().enumerate() {
            *key += climb * (at / row) as f32 * first_queries[at % row];
        }
        let halves = |plane: &mut Vec<f32>| -> Vec<u8> {
            let mut bytes = Vec::new();
            for value in plane {
                let half = tenta_quant::f32_to_fp16(*value);
                *value = tenta_quant::fp16_to_f32(half);
                bytes.extend(half.to_le_bytes());
            }
            bytes
        };
        let bytes = planes.each_mut().map(halves);
        let scale = 1.0 / (TOWER_HEAD as f32).sqrt();
        let exact = answer(&planes, [patches, heads], scale);
        let mut first: Option<Vec<u8>> = None;
        for tile in TILES {
            let kernel = tower_attention(Target::Sm86, tile).unwrap();
            let mut memory = Memory::default();
            let [q, k, v] = bytes.clone().map(|plane| memory.add(plane));
            let out = memory.add(vec![0; 4 * count]);
            let launch = attention_grid(tile, [patches as u32, heads as u32]).unwrap();
            let words = [patches as u64, heads as u64, u64::from(scale.to_bits())];
            let args = [&[q, k, v, out][..], &words].concat();
            run(&kernel, &launch, &args, &mut memory);
            let own = memory.bytes(out).to_vec();
            for (at, (own, exact)) in own.as_chunks::<4>().0.iter().zip(&exact).enumerate() {
                let own = f32::from_le_bytes(*own);
                let off = (own - exact).abs();
                assert!(off < 2e-3, "{tile:?} {patches} at {at}: {own} {exact}");
            }
            assert!(first.get_or_insert_with(|| own.clone()) == &own, "{tile:?}");
            // every key's values the first one's: a row is them again, whatever its shares lost to FP16
            let same = bytes[2][..2 * row].repeat(patches);
            let mut memory = Memory::default();
            let [q, k, v] = [&bytes[0], &bytes[1], &same].map(|plane| memory.add(plane.clone()));
            let out = memory.add(vec![0; 4 * count]);
            let args = [&[q, k, v, out][..], &words].concat();
            run(&kernel, &launch, &args, &mut memory);
            for (at, own) in memory.bytes(out).as_chunks::<4>().0.iter().enumerate() {
                let (own, value) = (f32::from_le_bytes(*own), planes[2][at % row]);
                assert!(
                    (own - value).abs() < 5e-6,
                    "{tile:?} {patches} at {at}: {own} {value}"
                );
            }
        }
    }
}
