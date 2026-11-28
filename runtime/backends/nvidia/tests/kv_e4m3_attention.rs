// =============================================================================
// File: kv_e4m3_attention.rs
// Description: The attention kernels over an E4M3 key/value cache on a real card: the pool is written by
//              `kv_append_e4m3`, and each attention kernel's output must equal the exact-order CPU reference over the
//              dequantised rows (a code's value times its position's scale), bit for bit. Ignored by default (a GPU
//              process on card 0); run by name with `--ignored --test-threads=1`.
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, ModuleMap};
use tenta_backend_nvidia::emitter::kernels::attention::{
    attention_launch_config, decode_attention_e4m3, decode_attention_reference,
    decode_attention_wide_e4m3, prompt_attention_e4m3, prompt_attention_launch_config,
    wide_attention_launch_config,
};
use tenta_backend_nvidia::emitter::kernels::kv_e4m3::{
    append_launch_config, block_bytes, e4m3_decode_bits, kv_append_e4m3, kv_quantize_head,
};
use tenta_backend_nvidia::emitter::kernels::rotary::{rotary_interleaved_reference, rotary_table};
use tenta_backend_nvidia::kernel::Target;

struct Rng(u64);

impl Rng {
    fn value(&mut self, scale: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    }
}

fn upload(card: &Arc<Card>, bytes: &[u8]) -> DeviceBuffer {
    let buffer = card.alloc(bytes.len().max(16)).unwrap();
    buffer.write(bytes).unwrap();
    buffer
}

fn f32_bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(x: &[u32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A pool pair written by `kv_append_e4m3` for rows of `lens` positions, with the CPU's dequantised rows.
struct Cache {
    k_pool: DeviceBuffer,
    v_pool: DeviceBuffer,
    /// `[row][position][kv head]` dequantised keys and values.
    dq_k: Vec<Vec<Vec<Vec<f32>>>>,
    dq_v: Vec<Vec<Vec<Vec<f32>>>>,
    table: Vec<u32>,
    bytes_per_block: u32,
}

#[allow(clippy::too_many_arguments)]
fn build_cache(
    card: &Arc<Card>,
    map: &ModuleMap,
    rng: &mut Rng,
    lens: &[u32],
    kvh: u32,
    head_dim: u32,
    bp: u32,
    max_blocks: u32,
) -> Cache {
    let d = head_dim as usize;
    let rows = lens.len();
    let (cos, sin) = rotary_table(1.0e6, d, 512);
    let mut tokens: Vec<(usize, u32)> = Vec::new();
    for (r, &len) in lens.iter().enumerate() {
        tokens.extend((0..len).map(|p| (r, p)));
    }
    let total = tokens.len() as u32;
    let k: Vec<f32> = (0..total * kvh * head_dim)
        .map(|i| rng.value(if i % 11 == 0 { 8.0 } else { 0.8 }))
        .collect();
    let v: Vec<f32> = (0..total * kvh * head_dim)
        .map(|_| rng.value(1.5))
        .collect();
    let blocks_total = rows as u32 * max_blocks;
    let table: Vec<u32> = (0..rows as u32)
        .flat_map(|r| (0..max_blocks).map(move |b| (r * max_blocks + b) * 7 % blocks_total))
        .collect();
    let mut distinct = std::collections::HashSet::new();
    assert!(table.iter().all(|&b| distinct.insert(b)), "distinct blocks");
    let append_table: Vec<u32> = tokens
        .iter()
        .flat_map(|&(r, _)| table[r * max_blocks as usize..(r + 1) * max_blocks as usize].to_vec())
        .collect();
    let positions: Vec<u32> = tokens.iter().map(|&(_, p)| p).collect();
    let bytes_per_block = block_bytes(kvh, bp, head_dim) as u32;
    let pool_bytes = blocks_total as usize * bytes_per_block as usize;
    let (kd, vd) = (upload(card, &f32_bytes(&k)), upload(card, &f32_bytes(&v)));
    let (cd, sd) = (
        upload(card, &f32_bytes(&cos)),
        upload(card, &f32_bytes(&sin)),
    );
    let (pd, td) = (
        upload(card, &u32_bytes(&positions)),
        upload(card, &u32_bytes(&append_table)),
    );
    let k_pool = upload(card, &vec![0u8; pool_bytes]);
    let v_pool = upload(card, &vec![0u8; pool_bytes]);
    let append = kv_append_e4m3(Target::Sm86).unwrap();
    let loaded = map.load(card, &append.descriptor, &append.image).unwrap();
    loaded
        .launch(
            &append_launch_config(total, kvh).unwrap(),
            &[
                Arg::Ptr(&kd),
                Arg::Ptr(&vd),
                Arg::Ptr(&cd),
                Arg::Ptr(&sd),
                Arg::Ptr(&pd),
                Arg::Ptr(&k_pool),
                Arg::Ptr(&v_pool),
                Arg::Ptr(&td),
                Arg::U32(kvh),
                Arg::U32(head_dim),
                Arg::U32(bp),
                Arg::U32(max_blocks),
                Arg::U32(bytes_per_block),
                Arg::U32(total),
            ],
            None,
        )
        .unwrap();
    card.synchronize().unwrap();
    let dequantise = |row_values: &[f32]| -> Vec<f32> {
        let (scale, codes) = kv_quantize_head(row_values);
        codes
            .iter()
            .map(|&c| e4m3_decode_bits(c).unwrap_or(f32::NAN) * scale)
            .collect()
    };
    let mut dq_k = vec![Vec::new(); rows];
    let mut dq_v = vec![Vec::new(); rows];
    for (t, &(r, p)) in tokens.iter().enumerate() {
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for head in 0..kvh as usize {
            let at = (t * kvh as usize + head) * d;
            let mut key = k[at..at + d].to_vec();
            let rot = p as usize * (d / 2);
            rotary_interleaved_reference(&mut key, &cos[rot..rot + d / 2], &sin[rot..rot + d / 2]);
            keys.push(dequantise(&key));
            values.push(dequantise(&v[at..at + d]));
        }
        dq_k[r].push(keys);
        dq_v[r].push(values);
    }
    Cache {
        k_pool,
        v_pool,
        dq_k,
        dq_v,
        table,
        bytes_per_block,
    }
}

#[test]
#[ignore = "opens card 0"]
fn the_e4m3_decode_attention_is_the_references_bits_over_the_dequantised_rows() {
    check_decode_attention(false);
}

#[test]
#[ignore = "opens card 0"]
fn the_wide_e4m3_decode_attention_is_the_references_bits_over_the_dequantised_rows() {
    check_decode_attention(true);
}

fn check_decode_attention(wide: bool) {
    let driver = Driver::load().expect("the driver loads");
    let card = driver.open(0).expect("open card 0");
    let map = ModuleMap::new();
    let mut rng = Rng(0x1357_9bdf_2468_ace0);
    for head_dim in [64u32, 128, 256] {
        let (q_heads, kvh, bp, max_blocks) = (32u32, 8u32, 16u32, 16u32);
        let lens = [1u32, 37, 200];
        let d = head_dim as usize;
        let cache = build_cache(&card, &map, &mut rng, &lens, kvh, head_dim, bp, max_blocks);
        let rows = lens.len();
        let q: Vec<f32> = (0..rows as u32 * q_heads * head_dim)
            .map(|_| rng.value(1.0))
            .collect();
        let (qd, od) = (
            upload(&card, &f32_bytes(&q)),
            card.alloc(q.len() * 4).unwrap(),
        );
        let (ld, td) = (
            upload(&card, &u32_bytes(&lens)),
            upload(&card, &u32_bytes(&cache.table)),
        );
        let scale = 1.0 / (head_dim as f32).sqrt();
        let attention = if wide {
            decode_attention_wide_e4m3(Target::Sm86, head_dim)
        } else {
            decode_attention_e4m3(Target::Sm86, head_dim)
        }
        .unwrap();
        let config = if wide {
            wide_attention_launch_config(rows as u32, q_heads)
        } else {
            attention_launch_config(rows as u32, q_heads)
        }
        .unwrap();
        let loaded = map
            .load(&card, &attention.descriptor, &attention.image)
            .unwrap();
        loaded
            .launch(
                &config,
                &{
                    let mut arguments = vec![
                        Arg::Ptr(&qd),
                        Arg::Ptr(&cache.k_pool),
                        Arg::Ptr(&cache.v_pool),
                        Arg::Ptr(&td),
                        Arg::Ptr(&ld),
                        Arg::Ptr(&od),
                        Arg::U32(q_heads),
                        Arg::U32(kvh),
                        Arg::U32(bp),
                        Arg::U32(max_blocks),
                        Arg::U32(scale.to_bits()),
                    ];
                    if !wide {
                        arguments.push(Arg::U32(cache.bytes_per_block));
                    }
                    arguments
                },
                None,
            )
            .unwrap();
        card.synchronize().unwrap();
        let mut raw = vec![0u8; q.len() * 4];
        od.read(&mut raw).unwrap();
        let got: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        for (r, &len) in lens.iter().enumerate() {
            for head in 0..q_heads as usize {
                let kv_head = head / (q_heads / kvh) as usize;
                let keys: Vec<Vec<f32>> = (0..len as usize)
                    .map(|j| cache.dq_k[r][j][kv_head].clone())
                    .collect();
                let values: Vec<Vec<f32>> = (0..len as usize)
                    .map(|j| cache.dq_v[r][j][kv_head].clone())
                    .collect();
                let qa = (r * q_heads as usize + head) * d;
                let want = decode_attention_reference(&q[qa..qa + d], &keys, &values, scale);
                for (e, (g, w)) in got[qa..qa + d].iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "head_dim {head_dim} row {r} head {head} element {e}: {g} against {w}"
                    );
                }
            }
        }
    }
}

/// `prompt_attention_e4m3` over a pool written by `kv_append_e4m3`: two seats of 37 prompt rows (row `i` of a seat
/// attends to its positions `0..=i`), whose every row equals the E4M3 decode kernel's row of the same length bit for
/// bit (the decode kernel is held to the reference by the tests above).
#[test]
#[ignore = "opens card 0"]
fn the_e4m3_prompt_attention_is_the_decode_kernels_bits() {
    let driver = Driver::load().expect("the driver loads");
    let card = driver.open(0).expect("open card 0");
    let map = ModuleMap::new();
    let mut rng = Rng(0x2468_ace0_1357_9bdf);
    for head_dim in [64u32, 128, 256] {
        let (q_heads, kvh, bp, max_blocks) = (32u32, 8u32, 16u32, 16u32);
        let per_seat = 37u32;
        let seats = 2u32;
        let cache = build_cache(
            &card,
            &map,
            &mut rng,
            &[per_seat, per_seat],
            kvh,
            head_dim,
            bp,
            max_blocks,
        );
        let m = seats * per_seat;
        let lengths: Vec<u32> = (0..m).map(|r| r % per_seat + 1).collect();
        // every row reads its seat's table row
        let table: Vec<u32> = (0..m)
            .flat_map(|r| {
                let seat = (r / per_seat) as usize;
                cache.table[seat * max_blocks as usize..(seat + 1) * max_blocks as usize].to_vec()
            })
            .collect();
        let q: Vec<f32> = (0..m * q_heads * head_dim)
            .map(|_| rng.value(1.0))
            .collect();
        let (qd, td, ld) = (
            upload(&card, &f32_bytes(&q)),
            upload(&card, &u32_bytes(&table)),
            upload(&card, &u32_bytes(&lengths)),
        );
        let (po, dout) = (
            card.alloc(q.len() * 4).unwrap(),
            card.alloc(q.len() * 4).unwrap(),
        );
        let scale = 1.0 / (head_dim as f32).sqrt();
        macro_rules! arguments {
            ($out:expr, $extra:expr) => {
                [
                    Arg::Ptr(&qd),
                    Arg::Ptr(&cache.k_pool),
                    Arg::Ptr(&cache.v_pool),
                    Arg::Ptr(&td),
                    Arg::Ptr(&ld),
                    Arg::Ptr($out),
                    Arg::U32(q_heads),
                    Arg::U32(kvh),
                    Arg::U32(bp),
                    Arg::U32(max_blocks),
                    Arg::U32(scale.to_bits()),
                    Arg::U32($extra),
                ]
            };
        }
        let prompt = prompt_attention_e4m3(Target::Sm86, head_dim).unwrap();
        let decode = decode_attention_e4m3(Target::Sm86, head_dim).unwrap();
        map.load(&card, &prompt.descriptor, &prompt.image)
            .unwrap()
            .launch(
                &prompt_attention_launch_config(m, per_seat, q_heads, head_dim).unwrap(),
                &arguments!(&po, per_seat),
                None,
            )
            .unwrap();
        map.load(&card, &decode.descriptor, &decode.image)
            .unwrap()
            .launch(
                &attention_launch_config(m, q_heads).unwrap(),
                &arguments!(&dout, cache.bytes_per_block),
                None,
            )
            .unwrap();
        card.synchronize().unwrap();
        let (mut a, mut b) = (vec![0u8; q.len() * 4], vec![0u8; q.len() * 4]);
        po.read(&mut a).unwrap();
        dout.read(&mut b).unwrap();
        assert!(
            a == b,
            "head_dim {head_dim}: the prompt kernel is not the decode kernel's bits"
        );
    }
}
