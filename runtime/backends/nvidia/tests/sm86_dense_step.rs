// =============================================================================
// File: sm86_dense_step.rs
// Description: The dense llama step (`dense::LlamaEngine`) on a real sm_86 card: the kernels it adds or reworks
//              (interleaved rotary, the four-wide loads of `rms_norm_f32` and of `decode_attention_f16`,
//              `decode_attention_wide_f16`, the tiled `prompt_attention_f16`) against their CPU references bit for
//              bit, and on the Bielik 7B file a row's logits the same bits alone, in a batch and
//              reversed. Ignored by default (a GPU process on card 0); run by name
//              with `--ignored`.
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::sync::Arc;

use tenta_backend_nvidia::dense::LlamaEngine;
use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, ModuleMap};
use tenta_backend_nvidia::emitter::kernels::attention::{
    attention_launch_config, decode_attention_f16, decode_attention_reference,
    decode_attention_wide_f16, f16_bits_to_f32, f32_to_f16_bits, prompt_attention_f16,
    prompt_attention_launch_config, wide_attention_launch_config,
};
use tenta_backend_nvidia::emitter::kernels::rms_norm::{
    launch_config as rms_launch, rms_norm_f32, rms_norm_reference,
};
use tenta_backend_nvidia::emitter::kernels::rotary::{
    launch_config as rotary_launch, rotary_interleaved_f32, rotary_interleaved_reference,
    rotary_table,
};
use tenta_backend_nvidia::engine::{CUDA_POOL_BLOCK_POSITIONS, EngineLimits, StepRow};
use tenta_backend_nvidia::kernel::Target;
use tenta_backend_nvidia::loader::GgufFile;
use tenta_device::plugin::repr::GreedyPickRepr;

fn bielik_file() -> &'static str {
    tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf")
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in `[-scale, scale)`.
    fn value(&mut self, scale: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    }
}

fn open_card() -> (Arc<Card>, ModuleMap) {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open card 0");
    assert_eq!(card.info().compute_capability.0, 8);
    (card, ModuleMap::new())
}

fn upload_f32(card: &Arc<Card>, values: &[f32]) -> DeviceBuffer {
    upload(
        card,
        &values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn upload(card: &Arc<Card>, bytes: &[u8]) -> DeviceBuffer {
    let buffer = card.alloc(bytes.len().max(16)).unwrap();
    buffer.write(bytes).unwrap();
    buffer
}

fn read_f32(buffer: &DeviceBuffer, count: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; 4 * count];
    buffer.read(&mut bytes).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The interleaved rotary at positions up to 1,000 and `rms_norm_f32` at widths that are and are not a multiple of
/// the four-wide stride (128, 1000, 4096, 11264), against their CPU references bit for bit.
#[test]
#[ignore = "opens card 0"]
fn the_interleaved_rotary_and_the_rms_norm_are_the_references_bits() {
    let (card, map) = open_card();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (heads, head_dim, m) = (8u32, 128u32, 37u32);
    let (cos, sin) = rotary_table(1.0e6, head_dim as usize, 1001);
    let positions: Vec<u32> = (0..m).map(|i| (i * 27) % 1001).collect();
    let x: Vec<f32> = (0..m * heads * head_dim).map(|_| rng.value(3.0)).collect();
    let kernel = rotary_interleaved_f32(Target::Sm86).unwrap();
    let loaded = map.load(&card, &kernel.descriptor, &kernel.image).unwrap();
    let xd = upload_f32(&card, &x);
    let (cd, sd) = (upload_f32(&card, &cos), upload_f32(&card, &sin));
    let pd = upload(
        &card,
        &positions
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let half = head_dim / 2;
    loaded
        .launch(
            &rotary_launch(m, heads, half).unwrap(),
            &[
                Arg::Ptr(&xd),
                Arg::Ptr(&cd),
                Arg::Ptr(&sd),
                Arg::Ptr(&pd),
                Arg::U32(heads),
                Arg::U32(head_dim),
                Arg::U32(half),
                Arg::U32(m),
            ],
            None,
        )
        .unwrap();
    card.synchronize().unwrap();
    let got = read_f32(&xd, x.len());
    let mut want = x.clone();
    for (token, &p) in positions.iter().enumerate() {
        let at = p as usize * half as usize;
        for head in 0..heads as usize {
            let start = (token * heads as usize + head) * head_dim as usize;
            rotary_interleaved_reference(
                &mut want[start..start + head_dim as usize],
                &cos[at..at + half as usize],
                &sin[at..at + half as usize],
            );
        }
    }
    assert!(same_bits(&got, &want), "interleaved rotary");

    let kernel = rms_norm_f32(Target::Sm86).unwrap();
    let loaded = map.load(&card, &kernel.descriptor, &kernel.image).unwrap();
    for width in [128usize, 1000, 4096, 11_264] {
        let rows = 5;
        let x: Vec<f32> = (0..rows * width)
            .map(|i| rng.value(if i % 7 == 0 { 40.0 } else { 0.5 }))
            .collect();
        let gain: Vec<f32> = (0..width).map(|_| rng.value(2.0)).collect();
        let (xd, gd) = (upload_f32(&card, &x), upload_f32(&card, &gain));
        let yd = card.alloc(rows * width * 4).unwrap();
        loaded
            .launch(
                &rms_launch(rows as u32).unwrap(),
                &[
                    Arg::Ptr(&xd),
                    Arg::Ptr(&gd),
                    Arg::Ptr(&yd),
                    Arg::U32(width as u32),
                    Arg::U32(1.0e-5f32.to_bits()),
                ],
                None,
            )
            .unwrap();
        card.synchronize().unwrap();
        let got = read_f32(&yd, rows * width);
        for r in 0..rows {
            let want = rms_norm_reference(&x[r * width..(r + 1) * width], &gain, 1.0e-5);
            assert!(
                same_bits(&got[r * width..(r + 1) * width], &want),
                "rms width {width} row {r}"
            );
        }
    }
}

/// `decode_attention_f16` with its four-wide position groups and `decode_attention_wide_f16` (two warps a position
/// stream, rounds of 32 positions) against the reference (one position at a time) for
/// every length 1..=40 (each tail of a group of four positions a warp), 449, 513 and 2100 (several rounds), 32
/// query heads over 8 key heads of 128 and 24 over 4 of 256, keys and values in scattered pool blocks.
#[test]
#[ignore = "opens card 0"]
fn the_attention_is_the_references_bits_at_every_tail() {
    let (card, map) = open_card();
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for (q_heads, kv_heads, head_dim) in [(32u32, 8u32, 128u32), (24, 4, 256)] {
        let lengths: Vec<u32> = (1..=40).chain([449, 513, 2100]).collect();
        let rows = lengths.len() as u32;
        let bp = CUDA_POOL_BLOCK_POSITIONS;
        let max_blocks = 2100u32.div_ceil(bp);
        let pool_blocks = rows * max_blocks;
        // seat r's block b is pool block (b * rows + r) reversed: scattered and distinct
        let table: Vec<u32> = (0..rows)
            .flat_map(|r| (0..max_blocks).map(move |b| pool_blocks - 1 - (b * rows + r)))
            .collect();
        let per_block = (kv_heads * bp * head_dim) as usize;
        let mut k_pool = vec![0u16; pool_blocks as usize * per_block];
        let mut v_pool = vec![0u16; pool_blocks as usize * per_block];
        for word in k_pool.iter_mut().chain(v_pool.iter_mut()) {
            *word = f32_to_f16_bits(rng.value(2.0));
        }
        let q: Vec<f32> = (0..rows * q_heads * head_dim)
            .map(|_| rng.value(1.0))
            .collect();
        let kernel = decode_attention_f16(Target::Sm86, head_dim).unwrap();
        let loaded = map.load(&card, &kernel.descriptor, &kernel.image).unwrap();
        let wide = decode_attention_wide_f16(Target::Sm86, head_dim).unwrap();
        let wide = map.load(&card, &wide.descriptor, &wide.image).unwrap();
        let halves = |v: &[u16]| v.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>();
        let words = |v: &[u32]| v.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>();
        let (kd, vd) = (
            upload(&card, &halves(&k_pool)),
            upload(&card, &halves(&v_pool)),
        );
        let (td, ld) = (
            upload(&card, &words(&table)),
            upload(&card, &words(&lengths)),
        );
        let qd = upload_f32(&card, &q);
        let out_bytes = (rows * q_heads * head_dim * 4) as usize;
        let (out, wide_out) = (
            card.alloc(out_bytes).unwrap(),
            card.alloc(out_bytes).unwrap(),
        );
        let scale = 1.0 / (head_dim as f32).sqrt();
        let args = |out| {
            [
                Arg::Ptr(&qd),
                Arg::Ptr(&kd),
                Arg::Ptr(&vd),
                Arg::Ptr(&td),
                Arg::Ptr(&ld),
                Arg::Ptr(out),
                Arg::U32(q_heads),
                Arg::U32(kv_heads),
                Arg::U32(bp),
                Arg::U32(max_blocks),
                Arg::U32(scale.to_bits()),
            ]
        };
        loaded
            .launch(
                &attention_launch_config(rows, q_heads).unwrap(),
                &args(&out),
                None,
            )
            .unwrap();
        wide.launch(
            &wide_attention_launch_config(rows, q_heads).unwrap(),
            &args(&wide_out),
            None,
        )
        .unwrap();
        card.synchronize().unwrap();
        let got = read_f32(&out, (rows * q_heads * head_dim) as usize);
        let got_wide = read_f32(&wide_out, (rows * q_heads * head_dim) as usize);
        let hd = head_dim as usize;
        for (r, &len) in lengths.iter().enumerate() {
            for head in 0..q_heads as usize {
                let kv_head = head / (q_heads / kv_heads) as usize;
                let cached = |pool: &[u16], j: usize| -> Vec<f32> {
                    let block = table[r * max_blocks as usize + j / bp as usize] as usize;
                    let at = ((block * kv_heads as usize + kv_head) * bp as usize
                        + j % bp as usize)
                        * hd;
                    pool[at..at + hd]
                        .iter()
                        .map(|&h| f16_bits_to_f32(h))
                        .collect()
                };
                let keys: Vec<Vec<f32>> = (0..len as usize).map(|j| cached(&k_pool, j)).collect();
                let values: Vec<Vec<f32>> = (0..len as usize).map(|j| cached(&v_pool, j)).collect();
                let qa = (r * q_heads as usize + head) * hd;
                let want = decode_attention_reference(&q[qa..qa + hd], &keys, &values, scale);
                assert!(
                    same_bits(&got[qa..qa + hd], &want),
                    "head_dim {head_dim} length {len} head {head}"
                );
                assert!(
                    same_bits(&got_wide[qa..qa + hd], &want),
                    "wide: head_dim {head_dim} length {len} head {head}"
                );
            }
        }
    }
}

/// `prompt_attention_f16` (tiles of rows of one seat sharing its keys and values) against the reference of each
/// row alone and against `decode_attention_f16` on the same rows, bit for bit: prompt chunks of 2, 5, 8, 13 and 33
/// rows (whole and partial tiles), three seats a pass starting at positions 0, 7 and 400, 32 query heads over 8 key
/// heads of 128 and 24 over 4 of 256, keys and values in scattered pool blocks.
#[test]
#[ignore = "opens card 0"]
fn the_prompt_attention_is_the_decode_attentions_bits() {
    let (card, map) = open_card();
    let mut rng = Rng(0x0bad_cafe_f00d_1234);
    let words = |v: &[u32]| v.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>();
    let halves = |v: &[u16]| v.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>();
    for (q_heads, kv_heads, head_dim) in [(32u32, 8u32, 128u32), (24, 4, 256)] {
        let prompt = prompt_attention_f16(Target::Sm86, head_dim).unwrap();
        let prompt = map.load(&card, &prompt.descriptor, &prompt.image).unwrap();
        let decode = decode_attention_f16(Target::Sm86, head_dim).unwrap();
        let decode = map.load(&card, &decode.descriptor, &decode.image).unwrap();
        let bp = CUDA_POOL_BLOCK_POSITIONS;
        let starts = [0u32, 7, 400];
        let seats = starts.len() as u32;
        let max_blocks = 440u32.div_ceil(bp);
        let pool_blocks = seats * max_blocks;
        let seat_table: Vec<u32> = (0..seats)
            .flat_map(|s| (0..max_blocks).map(move |b| pool_blocks - 1 - (b * seats + s)))
            .collect();
        let per_block = (kv_heads * bp * head_dim) as usize;
        let mut k_pool = vec![0u16; pool_blocks as usize * per_block];
        let mut v_pool = vec![0u16; pool_blocks as usize * per_block];
        for word in k_pool.iter_mut().chain(v_pool.iter_mut()) {
            *word = f32_to_f16_bits(rng.value(2.0));
        }
        let (kd, vd) = (
            upload(&card, &halves(&k_pool)),
            upload(&card, &halves(&v_pool)),
        );
        let scale = 1.0 / (head_dim as f32).sqrt();
        let hd = head_dim as usize;
        for per_seat in [2u32, 5, 8, 13, 33] {
            let rows = seats * per_seat;
            // row r: seat r / per_seat at position start + r % per_seat, its seat's table row
            let lengths: Vec<u32> = (0..rows)
                .map(|r| starts[(r / per_seat) as usize] + r % per_seat + 1)
                .collect();
            let table: Vec<u32> = (0..rows)
                .flat_map(|r| {
                    let s = (r / per_seat) as usize * max_blocks as usize;
                    seat_table[s..s + max_blocks as usize].to_vec()
                })
                .collect();
            let q: Vec<f32> = (0..rows * q_heads * head_dim)
                .map(|_| rng.value(1.0))
                .collect();
            let (td, ld, qd) = (
                upload(&card, &words(&table)),
                upload(&card, &words(&lengths)),
                upload_f32(&card, &q),
            );
            let out_bytes = (rows * q_heads * head_dim * 4) as usize;
            let (po, dout) = (
                card.alloc(out_bytes).unwrap(),
                card.alloc(out_bytes).unwrap(),
            );
            let args = |out| {
                vec![
                    Arg::Ptr(&qd),
                    Arg::Ptr(&kd),
                    Arg::Ptr(&vd),
                    Arg::Ptr(&td),
                    Arg::Ptr(&ld),
                    Arg::Ptr(out),
                    Arg::U32(q_heads),
                    Arg::U32(kv_heads),
                    Arg::U32(bp),
                    Arg::U32(max_blocks),
                    Arg::U32(scale.to_bits()),
                ]
            };
            let mut prompt_args = args(&po);
            prompt_args.push(Arg::U32(per_seat));
            prompt
                .launch(
                    &prompt_attention_launch_config(rows, per_seat, q_heads, head_dim).unwrap(),
                    &prompt_args,
                    None,
                )
                .unwrap();
            decode
                .launch(
                    &attention_launch_config(rows, q_heads).unwrap(),
                    &args(&dout),
                    None,
                )
                .unwrap();
            card.synchronize().unwrap();
            let got = read_f32(&po, (rows * q_heads * head_dim) as usize);
            let by_decode = read_f32(&dout, (rows * q_heads * head_dim) as usize);
            assert!(
                same_bits(&got, &by_decode),
                "head_dim {head_dim} chunks of {per_seat}: decode kernel"
            );
            for (r, &len) in lengths.iter().enumerate() {
                for head in 0..q_heads as usize {
                    let kv_head = head / (q_heads / kv_heads) as usize;
                    let cached = |pool: &[u16], j: usize| -> Vec<f32> {
                        let block = table[r * max_blocks as usize + j / bp as usize] as usize;
                        let at = ((block * kv_heads as usize + kv_head) * bp as usize
                            + j % bp as usize)
                            * hd;
                        pool[at..at + hd]
                            .iter()
                            .map(|&h| f16_bits_to_f32(h))
                            .collect()
                    };
                    let keys: Vec<Vec<f32>> =
                        (0..len as usize).map(|j| cached(&k_pool, j)).collect();
                    let values: Vec<Vec<f32>> =
                        (0..len as usize).map(|j| cached(&v_pool, j)).collect();
                    let qa = (r * q_heads as usize + head) * hd;
                    let want = decode_attention_reference(&q[qa..qa + hd], &keys, &values, scale);
                    assert!(
                        same_bits(&got[qa..qa + hd], &want),
                        "head_dim {head_dim} chunks of {per_seat} row {r} length {len} head {head}"
                    );
                }
            }
        }
    }
}

/// On Bielik 7B (eight of its layers): four sequences of different lengths, run alone one token at a time, then as
/// rows of one decode step, and reversed: every sequence's last logits the same bits in every run. Prompt chunks are
/// checked in `batch_invariance.rs`.
#[test]
#[ignore = "opens card 0 and reads the Bielik 7B file"]
fn a_bielik_row_is_the_same_bits_alone_batched_and_reversed() {
    bielik_row_invariance(false);
}

/// The same invariance over the E4M3 key/value cache: a row's bits do not depend on the batch, or its order.
#[test]
#[ignore = "opens card 0 and reads the Bielik 7B file"]
fn a_bielik_row_over_the_e4m3_cache_is_the_same_bits_alone_batched_and_reversed() {
    bielik_row_invariance(true);
}

fn bielik_row_invariance(e4m3: bool) {
    let path = std::env::var("TENTA_BIELIK").unwrap_or_else(|_| bielik_file().to_owned());
    let Ok(mut file) = GgufFile::open(&path) else {
        eprintln!("{path} is not here; skipped");
        return;
    };
    let (card, _) = open_card();
    let mut rng = Rng(7);
    let sequences: Vec<Vec<u32>> = [41usize, 38, 35, 30]
        .iter()
        .map(|&len| (0..len).map(|_| 1 + (rng.next() % 32_000) as u32).collect())
        .collect();
    let seats = sequences.len();
    let max_blocks = 48usize.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
    let limits = EngineLimits {
        seats,
        pool_blocks: seats * max_blocks,
        max_blocks,
        max_rows: 4 * 33,
        verify_lanes: 0,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut engine = LlamaEngine::from_gguf(&card, &mut file, limits, Some(8)).unwrap();
    if e4m3 {
        engine.set_kv_e4m3().unwrap();
        assert!(engine.kv_e4m3());
    }
    for slot in 0..seats {
        let row: Vec<u32> = (0..max_blocks)
            .map(|b| (slot * max_blocks + b) as u32)
            .collect();
        engine.set_table_row(slot, &row).unwrap();
    }
    let mut solo_picks: Vec<[u32; 4]> = Vec::new();
    let solo: Vec<Vec<f32>> = sequences
        .iter()
        .enumerate()
        .map(|(i, sequence)| {
            for (p, &token) in sequence.iter().enumerate() {
                engine
                    .step(
                        &[StepRow {
                            slot: i as u32,
                            token,
                            position: p as u32,
                        }],
                        1,
                    )
                    .unwrap();
            }
            solo_picks.push(engine.greedy_picks(1).unwrap()[0]);
            engine.logits(0).unwrap()
        })
        .collect();
    assert!(solo.iter().all(|l| l.iter().all(|v| v.is_finite())));
    for (pick, logits) in solo_picks.iter().zip(&solo) {
        let rule = GreedyPickRepr::of_row(logits);
        assert_eq!(
            *pick,
            [rule.token, rule.candidates, rule.value, rule.reserved]
        );
    }
    for reversed in [false, true] {
        let mut got: Vec<Option<Vec<f32>>> = vec![None; seats];
        let steps = sequences.iter().map(Vec::len).max().unwrap();
        for step in 0..steps {
            let mut rows: Vec<StepRow> = (0..seats)
                .filter(|&i| step < sequences[i].len())
                .map(|i| StepRow {
                    slot: i as u32,
                    token: sequences[i][step],
                    position: step as u32,
                })
                .collect();
            if reversed {
                rows.reverse();
            }
            let picks = if reversed {
                engine.step_picks(&rows).unwrap()
            } else {
                engine.step(&rows, 1).unwrap();
                engine.greedy_picks(rows.len()).unwrap()
            };
            for (r, row) in rows.iter().enumerate() {
                let logits = engine.logits(r).unwrap();
                let rule = GreedyPickRepr::of_row(&logits);
                assert_eq!(
                    picks[r],
                    [rule.token, rule.candidates, rule.value, rule.reserved]
                );
                if step + 1 == sequences[row.slot as usize].len() {
                    assert_eq!(picks[r], solo_picks[row.slot as usize]);
                    got[row.slot as usize] = Some(logits);
                }
            }
        }
        for i in 0..seats {
            assert!(
                same_bits(got[i].as_ref().unwrap(), &solo[i]),
                "sequence {i} batched (reversed {reversed})"
            );
        }
    }
    // a chunk that is not one seat's consecutive positions, and a row past the table, are refused before any launch
    let bad = [
        StepRow {
            slot: 0,
            token: 5,
            position: 0,
        },
        StepRow {
            slot: 1,
            token: 5,
            position: 1,
        },
    ];
    assert!(engine.step(&bad, 2).is_err());
    assert!(
        engine
            .step(
                &[StepRow {
                    slot: 0,
                    token: 5,
                    position: (max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize) as u32,
                }],
                1
            )
            .is_err()
    );
}

/// The pick kernel the dense engine queues answers the rule's record (`GreedyPickRepr::of_row`) for every row: ties
/// across threads and warps, NaN, negative infinity, rows with no number, signed zeros; and a row's record is the
/// same alone and as any row of a batch of 1, 7 or 40 rows, in any position.
#[test]
#[ignore = "opens card 0"]
fn the_dense_pick_kernel_answers_the_rules_record_alone_and_in_any_batch() {
    use tenta_backend_nvidia::emitter::kernels::greedy_pick::{greedy_pick_f32, launch_config};
    let (card, _) = open_card();
    let kernel = greedy_pick_f32(Target::Sm86).unwrap();
    let module = card.load_ptx(kernel.image.text()).unwrap();
    let function = module.function(&kernel.descriptor.name).unwrap();
    let mut rng = Rng(0x5eed);
    let pick = |rows: &[Vec<f32>]| -> Vec<[u32; 4]> {
        let width = rows[0].len();
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let input = upload_f32(&card, &flat);
        let out = card.alloc(rows.len() * 16).unwrap();
        let launch = launch_config(rows.len() as u32).unwrap();
        function
            .launch(
                launch.grid,
                launch.block,
                0,
                &[Arg::Ptr(&input), Arg::Ptr(&out), Arg::U32(width as u32)],
                None,
            )
            .unwrap();
        card.synchronize().unwrap();
        let mut bytes = vec![0u8; rows.len() * 16];
        out.read(&mut bytes).unwrap();
        let (words, _) = bytes.as_chunks::<4>();
        let words: Vec<u32> = words.iter().map(|w| u32::from_le_bytes(*w)).collect();
        let (records, _) = words.as_chunks::<4>();
        records.to_vec()
    };
    for width in [1usize, 31, 1_024, 4_099, 32_000, 128_256] {
        let rows: Vec<Vec<f32>> = (0..40)
            .map(|r| {
                let mut row: Vec<f32> = (0..width)
                    .map(|_| ((rng.next() >> 8) % 20_001) as f32 / 1000.0 - 10.0)
                    .collect();
                match r % 10 {
                    1 => {
                        for at in [0, width / 7, width / 3, width - 1] {
                            row[at] = 50.0;
                        }
                    }
                    2 => row[(rng.next() % width as u64) as usize] = f32::NAN,
                    3 => row.fill(f32::NEG_INFINITY),
                    4 => row.fill(f32::NAN),
                    5 => {
                        row.fill(-1.0);
                        row[width - 1] = -0.5;
                    }
                    7 => row.iter_mut().for_each(|v| {
                        *v = if rng.next() % 3 < 1 {
                            f32::NAN
                        } else {
                            f32::NEG_INFINITY
                        }
                    }),
                    8 => {
                        row.fill(0.0);
                        row[width / 2] = -0.0;
                        row[0] = -0.0;
                    }
                    9 => {
                        row.fill(f32::NEG_INFINITY);
                        row[width / 2] = f32::INFINITY;
                        row[width - 1] = f32::INFINITY;
                    }
                    _ => {}
                }
                row
            })
            .collect();
        let batch = pick(&rows);
        let reversed_rows: Vec<Vec<f32>> = rows.iter().rev().cloned().collect();
        let reversed = pick(&reversed_rows);
        let seven = pick(&rows[3..10]);
        for (r, row) in rows.iter().enumerate() {
            let rule = GreedyPickRepr::of_row(row);
            let want = [rule.token, rule.candidates, rule.value, rule.reserved];
            assert_eq!(batch[r], want, "width {width} row {r}");
            assert_eq!(
                pick(std::slice::from_ref(row))[0],
                want,
                "width {width} row {r} alone"
            );
            assert_eq!(
                reversed[rows.len() - 1 - r],
                want,
                "width {width} row {r} reversed"
            );
            if (3..10).contains(&r) {
                assert_eq!(seven[r - 3], want, "width {width} row {r} in seven");
            }
        }
    }
}
