// =============================================================================
// File: attention_vectors.rs
// Description: Cases for `kv_append_f16` (mode `append`) and `decode_attention_f16` (mode `attention`) for
//              `run_cases.c`: 16 rows with 1, 2, 7, 8, 9, 15, 16, 17, 100, 255, 257 .. 1,000 cached positions in
//              scattered pool blocks, grouped-query heads (default 24 query heads over 4 key/value heads of 256);
//              the attention is run whole and as other widths/orders of the same rows.
// Example: cargo run -p tenta-backend-nvidia --example attention_vectors -- append|attention <out-dir> [head_dim]
// =============================================================================

#[path = "common/cases.rs"]
mod cases;

use cases::{Cases, u16s, u32s, words};
use tenta_backend_nvidia::{
    emitter::kernels::attention::{
        append_launch_config, attention_launch_config, decode_attention_f16,
        decode_attention_reference, f16_bits_to_f32, f32_to_f16_bits, kv_append_f16,
    },
    kernel::Target,
};

const BP: usize = 16;
const QH: usize = 24;
const KVH: usize = 4;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self, scale: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let append = args[1] == "append";
    let hd: usize = args.get(3).map_or(256, |s| s.parse().unwrap());
    let lens: Vec<usize> = vec![
        1, 2, 7, 8, 9, 15, 16, 17, 100, 255, 257, 333, 512, 777, 1000, 1024,
    ];
    let m = lens.len();
    let max_blocks = 1024usize.div_ceil(BP) + 1;
    let used: usize = lens.iter().map(|l| l.div_ceil(BP)).sum();
    let nb = used + 7;
    let mut rng = Rng(0x7777_aaaa_5555_1111);
    // distinct scattered block ids
    let mut ids: Vec<u32> = (0..nb as u32).collect();
    for i in (1..ids.len()).rev() {
        ids.swap(i, (rng.next() % (i as u64 + 1)) as usize);
    }
    let mut table = vec![0u32; m * max_blocks];
    let mut at = 0;
    for (r, &l) in lens.iter().enumerate() {
        for b in 0..l.div_ceil(BP) {
            table[r * max_blocks + b] = ids[at];
            at += 1;
        }
    }
    let pool_len = nb * KVH * BP * hd;
    let mut kpool: Vec<u16> = (0..pool_len)
        .map(|_| f32_to_f16_bits(rng.unit(2.0)))
        .collect();
    let mut vpool: Vec<u16> = (0..pool_len)
        .map(|_| f32_to_f16_bits(rng.unit(1.0)))
        .collect();
    let slot_of = |table: &[u32], r: usize, j: usize, h: usize| {
        ((table[r * max_blocks + j / BP] as usize * KVH + h) * BP + j % BP) * hd
    };
    // the new token of every row: k, v at position len - 1
    let knew: Vec<f32> = (0..m * KVH * hd).map(|_| rng.unit(2.0)).collect();
    let vnew: Vec<f32> = (0..m * KVH * hd).map(|_| rng.unit(1.0)).collect();
    let positions: Vec<u32> = lens.iter().map(|&l| (l - 1) as u32).collect();
    let (kinit, vinit) = (kpool.clone(), vpool.clone());
    for r in 0..m {
        for h in 0..KVH {
            let o = slot_of(&table, r, lens[r] - 1, h);
            for d in 0..hd {
                kpool[o + d] = f32_to_f16_bits(knew[(r * KVH + h) * hd + d]);
                vpool[o + d] = f32_to_f16_bits(vnew[(r * KVH + h) * hd + d]);
            }
        }
    }
    if append {
        let kernel = kv_append_f16(Target::Sm121a).unwrap();
        let mut c = Cases::new(&args[2], &kernel.descriptor.name, kernel.image.text());
        let g = append_launch_config(m as u32, KVH as u32, hd as u32).unwrap();
        c.begin("append_m16", g.grid, g.block, 0);
        c.input(&words(&knew));
        c.input(&words(&vnew));
        c.in_out(&u16s(&kinit), &u16s(&kpool));
        c.in_out(&u16s(&vinit), &u16s(&vpool));
        c.input(&u32s(&table));
        c.input(&u32s(&positions));
        for v in [KVH, hd, BP, max_blocks, m] {
            c.u32(v as u32);
        }
        c.end();
        c.finish();
        return;
    }
    let kernel = decode_attention_f16(Target::Sm121a, hd as u32).unwrap();
    let mut c = Cases::new(&args[2], &kernel.descriptor.name, kernel.image.text());
    let q: Vec<f32> = (0..m * QH * hd).map(|_| rng.unit(1.5)).collect();
    let scale = 1.0 / (hd as f32).sqrt();
    let group = QH / KVH;
    let mut expected = vec![0f32; m * QH * hd];
    for r in 0..m {
        for h in 0..QH {
            let kvh = h / group;
            let rows = |pool: &[u16]| {
                (0..lens[r])
                    .map(|j| {
                        let o = slot_of(&table, r, j, kvh);
                        pool[o..o + hd]
                            .iter()
                            .map(|&b| f16_bits_to_f32(b))
                            .collect::<Vec<f32>>()
                    })
                    .collect::<Vec<_>>()
            };
            let out = decode_attention_reference(
                &q[(r * QH + h) * hd..(r * QH + h + 1) * hd],
                &rows(&kpool),
                &rows(&vpool),
                scale,
            );
            expected[(r * QH + h) * hd..(r * QH + h + 1) * hd].copy_from_slice(&out);
        }
    }
    let orders: [(&str, Vec<usize>); 6] = [
        ("m16", (0..16).collect()),
        ("m1_len777", vec![13]),
        ("m8", (4..12).collect()),
        ("m16_reversed", (0..16).rev().collect()),
        ("m5_mixed", vec![15, 0, 9, 3, 12]),
        ("m16_permuted", (0..16).map(|i| (i * 7 + 3) % 16).collect()),
    ];
    for (label, used_rows) in orders {
        let pick_rows = |v: &[f32], width: usize| {
            used_rows
                .iter()
                .flat_map(|&r| v[r * width..(r + 1) * width].to_vec())
                .collect::<Vec<f32>>()
        };
        let t: Vec<u32> = used_rows
            .iter()
            .flat_map(|&r| table[r * max_blocks..(r + 1) * max_blocks].to_vec())
            .collect();
        let l: Vec<u32> = used_rows.iter().map(|&r| lens[r] as u32).collect();
        let g = attention_launch_config(used_rows.len() as u32, QH as u32).unwrap();
        c.begin(label, g.grid, g.block, 0);
        c.input(&words(&pick_rows(&q, QH * hd)));
        c.input(&u16s(&kpool));
        c.input(&u16s(&vpool));
        c.input(&u32s(&t));
        c.input(&u32s(&l));
        c.output(&words(&pick_rows(&expected, QH * hd)));
        for v in [QH, KVH, BP, max_blocks] {
            c.u32(v as u32);
        }
        c.f32(scale);
        c.end();
    }
    // Prefill chunk: 16 rows of one seat at consecutive positions (lengths 762..=777, one shared table row), after the
    // chunk's keys and values are in the cache; each row must equal the single decode step of its length.
    {
        let seat = 13usize;
        let chunk: Vec<usize> = (762..=777).collect();
        let kv_rows = |pool: &[u16], kvh: usize, upto: usize| {
            (0..upto)
                .map(|j| {
                    let o = slot_of(&table, seat, j, kvh);
                    pool[o..o + hd]
                        .iter()
                        .map(|&b| f16_bits_to_f32(b))
                        .collect::<Vec<f32>>()
                })
                .collect::<Vec<_>>()
        };
        let q2: Vec<f32> = (0..chunk.len() * QH * hd).map(|_| rng.unit(1.5)).collect();
        let mut expected2 = vec![0f32; chunk.len() * QH * hd];
        for (r, &l) in chunk.iter().enumerate() {
            for h in 0..QH {
                let kvh = h / group;
                let out = decode_attention_reference(
                    &q2[(r * QH + h) * hd..(r * QH + h + 1) * hd],
                    &kv_rows(&kpool, kvh, l),
                    &kv_rows(&vpool, kvh, l),
                    scale,
                );
                expected2[(r * QH + h) * hd..(r * QH + h + 1) * hd].copy_from_slice(&out);
            }
        }
        let t: Vec<u32> = chunk
            .iter()
            .flat_map(|_| table[seat * max_blocks..(seat + 1) * max_blocks].to_vec())
            .collect();
        let l: Vec<u32> = chunk.iter().map(|&l| l as u32).collect();
        let g = attention_launch_config(chunk.len() as u32, QH as u32).unwrap();
        c.begin("prefill_chunk_16_rows_one_seat", g.grid, g.block, 0);
        c.input(&words(&q2));
        c.input(&u16s(&kpool));
        c.input(&u16s(&vpool));
        c.input(&u32s(&t));
        c.input(&u32s(&l));
        c.output(&words(&expected2));
        for v in [QH, KVH, BP, max_blocks] {
            c.u32(v as u32);
        }
        c.f32(scale);
        c.end();
    }
    c.finish();
}
