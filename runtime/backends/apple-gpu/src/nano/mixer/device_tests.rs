// =============================================================================
// File: nano/mixer/device_tests.rs
// Description: Compare the causal GPU chain with the independent float64 calculation and check the seat boundary.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu nano::mixer -- --ignored
// =============================================================================

use super::*;
use crate::device_tests::open;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const TABLE_BYTES: usize = MixerWords::Bf16.stride() * VOCABULARY;

fn target(device: &MetalDevice, shard: usize, start: u64, expected: &str) -> MetalBuffer {
    use sha2::{Digest, Sha256};
    let root = Path::new(tenta_test_models::path("whole/release"));
    let mut file =
        std::fs::File::open(root.join(format!("consolidated-{shard:05}-of-00004.safetensors")))
            .unwrap();
    file.seek(SeekFrom::Start(start)).unwrap();
    let mut table = device.allocate(TABLE_BYTES).unwrap();
    file.read_exact(table.as_bytes_mut()).unwrap();
    let digest: [u8; 32] = Sha256::digest(table.as_bytes()).into();
    let pin = std::array::from_fn(|i| u8::from_str_radix(&expected[2 * i..2 * i + 2], 16).unwrap());
    assert_eq!(digest, pin);
    table
}

fn original(device: &MetalDevice) -> (MetalBuffer, MetalBuffer, MetalBuffer) {
    let image = tenta_serving::dflash::NanoMixerImage::read(Path::new(tenta_test_models::path(
        "drafters/tlwu-NemoChonk-Nano-95B-A7B-DFlash2",
    )))
    .unwrap();
    let mut source = device.allocate(image.bytes().len()).unwrap();
    source.write(image.bytes()).unwrap();
    drop(image);
    let embedding = target(
        device,
        3,
        1_372_164_484,
        "b3f42f3fb5c7bdb98093d5f9671498f423a0e6336fc6d79f918fae898e12ece3",
    );
    let output = target(
        device,
        4,
        12_849_768,
        "6c8d08f29f11bf0f67b9ab23ca9711079cfe15b9bcd2cd811066e351947f836d",
    );
    (source, embedding, output)
}

fn features(device: &MetalDevice, rows: usize) -> MetalBuffer {
    let mut buffer = device.allocate(rows * FEATURES * HIDDEN * 4).unwrap();
    let bytes = buffer.as_bytes_mut();
    for t in 0..FEATURES {
        for p in 0..rows {
            for i in 0..HIDDEN {
                let v = (((i * (11 + 2 * t) + 73 * t + 29 * p) % 257) as f32 - 128.0) / 128.0;
                let at = ((t * rows + p) * HIDDEN + i) * 4;
                bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    buffer
}

fn check(row: &MetalBuffer, i: usize, reference: [f64; 5]) {
    let values = row.as_bytes()[i * HIDDEN * 4..(i + 1) * HIDDEN * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f64::from(f32::from_le_bytes(*w)))
        .collect::<Vec<_>>();
    let actual = [
        values.iter().sum(),
        values.iter().map(|x| x * x).sum::<f64>().sqrt(),
        values[0],
        values[1391],
        values[HIDDEN - 1],
    ];
    for (a, e) in actual.into_iter().zip(reference) {
        assert!(
            (a - e).abs() <= 0.0002 * e.abs().max(1.0),
            "row {i}: {a} differs from {e}"
        );
    }
}

#[test]
#[ignore = "Apple GPU and pinned BF16 draft plus both original target matrices"]
fn an_original_mixer_proposal_and_every_shorter_verify_prefix() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let mut mixer = MixerDraft::new(device, 2, 0, false).unwrap();
    for i in 0..2 {
        mixer.install(i, device.allocate(RING_BYTES).unwrap());
    }
    let (source, embedding, output) = original(device);
    let tables = MixerVocabulary {
        words: MixerWords::Bf16,
        embedding: MetalView::new(&embedding, 0, TABLE_BYTES).unwrap(),
        output: MetalView::new(&output, 0, TABLE_BYTES).unwrap(),
    };
    let context = features(device, 2);
    let part = MixerRows {
        seat: 1,
        position: 0,
        count: 2,
    };
    let at = |count| MixerRows {
        seat: 1,
        position: 2,
        count,
    };
    assert!(!mixer.ready(1, 2));
    mixer.capture(device, &source, &context, &[part]).unwrap();
    assert!(!mixer.ready(1, 2));
    mixer.commit(1, 2);
    assert!(mixer.ready(1, 2));
    assert!(!mixer.ready(0, 2));
    // evidence/TF-P02-142/nano_tlwu.py computes these independently from file bytes.
    check(
        &mixer.room[CONTEXT],
        0,
        [82.35068521, 61.56909573, 0.75665045, 0.06880959, 1.52480148],
    );
    check(
        &mixer.room[CONTEXT],
        1,
        [
            -23.57673403,
            61.61768261,
            -0.02273399,
            0.2251631,
            -1.53945372,
        ],
    );
    let expected = [
        1049, 1047, 1032, 1050, 1097, 1032, 1050, 1097, 1032, 1050, 1097, 5630, 1316, 9443, 1354,
    ];
    let actual = mixer
        .propose(device, &source, tables, at(MASKS), 1043)
        .unwrap();
    let unary = mixer.room[TOKENS]
        .as_bytes()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|p| u32::from_le_bytes(p[4..].try_into().unwrap()))
        .collect::<Vec<_>>();
    println!("mixer path {actual:?}, unary {unary:?}");
    assert_eq!(actual, expected);
    assert_eq!(
        unary,
        [
            1032, 1032, 1032, 1032, 1912, 1032, 1032, 1032, 1032, 1032, 1032, 1032, 1032, 1032,
            1032
        ]
    );
    check(
        &mixer.room[NORMAL],
        1,
        [
            88.12205935,
            96.16773101,
            1.59173683,
            -0.41920541,
            0.76857376,
        ],
    );
    check(
        &mixer.room[NORMAL],
        15,
        [
            29.02731037,
            94.69392136,
            1.20756587,
            -0.92927378,
            0.44727686,
        ],
    );
    let all = mixer.room[NORMAL].as_bytes().to_vec();
    for n in 1..WAITING_ROWS {
        assert_eq!(
            mixer.propose(device, &source, tables, at(n), 1043).unwrap(),
            expected[..n]
        );
        let len = (n + 1) * HIDDEN * 4;
        let short = &mixer.room[NORMAL].as_bytes()[..len];
        assert!(short == &all[..len], "changed a hidden row with {n} masks");
    }
    for n in [0, MASKS + 1] {
        assert!(mixer.propose(device, &source, tables, at(n), 1043).is_err());
    }
    assert!(
        mixer
            .propose(device, &source, tables, at(1), VOCABULARY as u32)
            .is_err()
    );
    mixer.capture(device, &source, &context, &[at(2)]).unwrap();
    assert!(!mixer.ready(1, 4));
    mixer.commit(1, 2);
    assert_eq!(
        mixer.propose(device, &source, tables, at(3), 1043).unwrap(),
        expected[..3]
    );
    assert!(mixer.remove(0));
    assert!(!mixer.remove(0));
    assert_eq!(
        mixer.propose(device, &source, tables, at(3), 1043).unwrap(),
        expected[..3]
    );
    mixer.clear(1);
    assert!(mixer.room[RINGS].as_bytes().iter().all(|&b| b == 0));
    assert!(mixer.propose(device, &source, tables, at(1), 1043).is_err());
}

#[test]
fn pending_rows_never_authorize_an_older_or_missing_prefix() {
    // All possible accept lengths at each edge of a sliding window.
    for original in [1, PAST - 1, PAST, HISTORY, 10 * HISTORY] {
        for kept in 0..=WAITING_ROWS {
            let mut rows = DraftWindow::default();
            rows.extend(original.saturating_sub(PAST)..original, HISTORY);
            rows.commit(original);
            assert!(rows.ready(original, PAST));
            rows.extend(original..original + WAITING_ROWS, HISTORY);
            assert!(!rows.ready(original, PAST));
            assert!(!rows.ready(original + WAITING_ROWS, PAST));
            rows.commit(original + kept);
            assert!(rows.ready(original + kept, PAST));
            assert!(!rows.ready(original + kept - 1, PAST));
            let next = original + kept + 93;
            rows.extend(next..next + PAST - 1, HISTORY);
            rows.commit(next + PAST - 1);
            assert!(!rows.ready(next + PAST - 1, PAST));
            rows.extend(next + PAST - 1..next + PAST, HISTORY);
            rows.commit(next + PAST);
            assert!(rows.ready(next + PAST, PAST));
            rows.commit(next + PAST + 1);
            assert!(!rows.ready(next + PAST + 1, PAST));
        }
    }
}

fn lane(bytes: &[u8], index: usize) -> f32 {
    let at = index * 4;
    f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

#[test]
#[ignore = "Apple GPU: sliding window, query offset and seat isolation"]
fn a_window_keeps_only_the_previous_2047_keys_per_query() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let mut mixer = MixerDraft::new(device, 2, 0, false).unwrap();
    for i in 0..2 {
        mixer.install(i, device.allocate(RING_BYTES).unwrap());
    }
    // Row r needs the most recent 2047-r committed positions and local rows 0..=r.
    // Uniform probabilities give an independent exact mean of the values.
    let anchor = HISTORY * 2 + 9;
    let first = anchor - PAST;
    for slot in [Q, KEY, VALUE_SLOT] {
        mixer.room[slot].as_bytes_mut().fill(0);
    }
    for i in [RINGS, RINGS + 1] {
        mixer.room[i].as_bytes_mut().fill(0xff);
    }
    fn entry(base: &mut [u8], index: usize, value: usize) {
        let start = index * 4;
        base[start..start + 4].copy_from_slice(&(value as f32).to_le_bytes());
    }
    for offset in 0..PAST {
        let base = (4 * HISTORY + (first + offset) % HISTORY) * 2 * KV;
        let ring = mixer.room[RINGS + 1].as_bytes_mut();
        ring[4 * base..4 * (base + KV)].fill(0);
        for col in 0..KV {
            entry(ring, base + KV + col, offset + col);
        }
    }
    for r in 0..ROWS {
        for col in 0..KV {
            entry(
                mixer.room[VALUE_SLOT].as_bytes_mut(),
                r * KV + col,
                PAST + r + col,
            );
        }
    }
    let mut batch = device.batch(&mut mixer.room).unwrap();
    Launch::new(&[Q, KEY, VALUE_SLOT, RINGS + 1], MIXED)
        .parameters(&[0, anchor, HISTORY, 4])
        .unwrap()
        .send(
            &mut batch,
            &mixer.kernels.attention,
            [QUERY / MIXER_HEAD_WIDTH, ROWS],
            256,
        )
        .unwrap();
    batch.finish().unwrap();
    for row in 0..ROWS {
        for col in 0..QUERY {
            let expected = 1023.5
                + (row + (col / (8 * MIXER_HEAD_WIDTH)) * MIXER_HEAD_WIDTH + col % MIXER_HEAD_WIDTH)
                    as f32;
            assert_eq!(
                lane(mixer.room[MIXED].as_bytes(), row * QUERY + col),
                expected
            );
        }
    }
    // A speculative write of six rows must fit in the extra slots. The surrounding
    // slot, the other seat and all previously visible committed rows remain intact.
    let mut batch = device.batch(&mut mixer.room).unwrap();
    Launch::new(&[KEY, VALUE_SLOT], RINGS + 1)
        .parameters(&[3, anchor, HISTORY, 4])
        .unwrap()
        .send(&mut batch, &mixer.kernels.remember, [1, WAITING_ROWS], 256)
        .unwrap();
    batch.finish().unwrap();
    let ring = mixer.room[RINGS + 1].as_bytes();
    assert!(mixer.room[RINGS].as_bytes().iter().all(|&b| b == 0xff));
    assert!(ring[..4 * 4 * HISTORY * 2 * KV].iter().all(|&b| b == 0xff));
    for r in 0..HISTORY {
        let base = (4 * HISTORY + (first + r) % HISTORY) * 2 * KV;
        let expected = if r < PAST { r } else { r + 3 };
        for col in 0..KV {
            assert_eq!(lane(ring, base + col), 0.0);
            assert_eq!(lane(ring, base + KV + col), (expected + col) as f32);
        }
    }
}

/// Keep an end-to-end pin of each projection while timing the two parts
/// that read a full table. They include no prompt lookup or target verify.
#[test]
#[ignore = "Apple GPU, pinned BF16 draft and original release; run alone"]
fn mixer_reads_the_same_bits_at_each_cut() {
    use sha2::{Digest, Sha256};
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (source, embedding, output) = original(device);
    let tables = MixerVocabulary {
        words: MixerWords::Bf16,
        embedding: MetalView::new(&embedding, 0, TABLE_BYTES).unwrap(),
        output: MetalView::new(&output, 0, TABLE_BYTES).unwrap(),
    };
    let mut mixer = MixerDraft::new(device, 1, 0, false).unwrap();
    mixer.install(0, device.allocate(RING_BYTES).unwrap());
    let mut prefix = Vec::new();
    let seal = |part: &[u8]| {
        Sha256::digest(part)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    for n in [PROMPT_ROWS, 1024, 256, 63, 17, 7, 5, 4, 3, 2, 1] {
        let taps = features(device, n);
        let segment = MixerRows {
            seat: 0,
            position: 0,
            count: n,
        };
        let mut samples = Vec::new();
        for trial in 0..=10 {
            mixer.clear(0);
            let seconds = mixer.capture(device, &source, &taps, &[segment]).unwrap();
            mixer.commit(0, n);
            if trial > 0 {
                samples.push(seconds * 1000.);
            }
            let rows = &mixer.room[CONTEXT].as_bytes()[..n * HIDDEN * 4];
            if prefix.is_empty() {
                prefix.extend_from_slice(rows);
            }
            assert!(
                rows == &prefix[..rows.len()],
                "different context at {n}, trial {trial}"
            );
        }
        let rows = &mixer.room[CONTEXT].as_bytes()[..n * HIDDEN * 4];
        println!(
            "mixer_timing stage=context rows={n} sha={} ms={samples:?}",
            seal(rows)
        );
    }
    let n = 1024;
    let taps = features(device, n);
    mixer.clear(0);
    mixer
        .capture(
            device,
            &source,
            &taps,
            &[MixerRows {
                seat: 0,
                position: 0,
                count: n,
            }],
        )
        .unwrap();
    mixer.commit(0, n);
    let mut vocabulary = Vec::new();
    for masks in [MASKS, 5, 4, 3, 2, 1] {
        let segment = MixerRows {
            seat: 0,
            position: n,
            count: masks + 1,
        };
        let mut samples = Vec::new();
        let mut projection = Vec::new();
        let mut proposals = None;
        for trial in 0..=10 {
            let mut pass = mixer.pass(device, &source, &[segment]).unwrap();
            pass.choose(tables, 0, n, 1043).unwrap();
            let seconds = pass.batch.finish().unwrap().gpu_seconds;
            if trial > 0 {
                samples.push(seconds * 1000.);
            }
            let scores = &mixer.room[SCORES].as_bytes()[..masks * VOCABULARY * 4];
            if vocabulary.is_empty() {
                vocabulary.extend_from_slice(scores);
            }
            assert!(
                scores == &vocabulary[..scores.len()],
                "different score at {masks}, trial {trial}"
            );
            let tokens = &mixer.room[TOKENS].as_bytes()[..masks * 8];
            assert_eq!(
                tokens,
                proposals.get_or_insert_with(|| tokens.to_vec()).as_slice()
            );
            // Separate measurement of the vocabulary product on the same inputs.
            let mut pass = mixer.pass(device, &source, &[segment]).unwrap();
            Launch::new(&[NORMAL], SCORES)
                .table(tables.output)
                .parameters(&[HIDDEN, VOCABULARY, masks, 1])
                .unwrap()
                .send(
                    &mut pass.batch,
                    &pass.kernels.product,
                    [VOCABULARY / 4, masks.div_ceil(4)],
                    128,
                )
                .unwrap();
            let seconds = pass.batch.finish().unwrap().gpu_seconds;
            if trial > 0 {
                projection.push(seconds * 1000.);
            }
            let scores = &mixer.room[SCORES].as_bytes()[..masks * VOCABULARY * 4];
            assert!(scores == &vocabulary[..scores.len()]);
        }
        println!(
            "mixer_timing stage=draft rows={masks} sha={} ms={samples:?}",
            seal(proposals.as_ref().unwrap())
        );
        println!(
            "mixer_timing stage=vocabulary rows={masks} sha={} ms={projection:?}",
            seal(&vocabulary[..masks * VOCABULARY * 4])
        );
    }
}

#[test]
#[ignore = "Apple GPU: original Q8_0 embedding and vocabulary blocks"]
fn mixer_reads_each_signed_vocabulary_code_including_the_partial_mask_group() {
    // All products and their sums are exact multiples of 1/2 below 2^23.
    // The mask (999) is the last row. Odd blocks start two bytes off a
    // four-byte boundary. The first input row must never enter a score.
    const WORDS: usize = 1000;
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let kernels = Kernels::new(device).unwrap();
    let bytes = WORDS * MixerWords::Q8.stride();
    let mut weights = device.allocate(bytes).unwrap();
    let code = |i: usize| (i * 97 + (i / 32) * 29 + i / HIDDEN * 11) as u8;
    let gain = |i: usize| {
        if i.is_multiple_of(3) {
            (0xb800u16, -0.5f32)
        } else {
            (0x3c00u16, 1.0f32)
        }
    };
    for (b, block) in weights
        .as_bytes_mut()
        .as_chunks_mut::<34>()
        .0
        .iter_mut()
        .enumerate()
    {
        let (scale, chars) = block.split_at_mut(2);
        scale.copy_from_slice(&gain(b).0.to_le_bytes());
        for (i, v) in chars.iter_mut().enumerate() {
            *v = code(32 * b + i);
        }
    }
    let value = |id: usize, i: usize| {
        f32::from(code(id * HIDDEN + i) as i8) * gain((id * HIDDEN + i) / 32).1
    };
    let view = MetalView::new(&weights, 0, bytes).unwrap();
    let active = |r: usize, i: usize| ((i * 11 + r * 13 + r * i) % 9) as f32 - 4.0;
    let mut room = vec![
        device.allocate(ROWS * HIDDEN * 4).unwrap(),
        device.allocate(ROWS * HIDDEN * 4).unwrap(),
        device.allocate(ROWS * WORDS * 4).unwrap(),
    ];
    for (n, word) in room[0]
        .as_bytes_mut()
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .enumerate()
    {
        let x = if n < HIDDEN {
            f32::NAN
        } else {
            active(n / HIDDEN, n % HIDDEN)
        };
        word.copy_from_slice(&x.to_le_bytes());
    }
    for count in [1usize, 2, 3, 4, 5, MASKS] {
        room[1].as_bytes_mut().fill(0xff);
        room[2].as_bytes_mut().fill(0xff);
        let mut batch = device.batch(&mut room).unwrap();
        Launch::new(&[], 1)
            .table(view)
            .parameters(&[321, 8])
            .unwrap()
            .send(
                &mut batch,
                &kernels.embed,
                [HIDDEN / 4 / 256, count + 1],
                256,
            )
            .unwrap();
        Launch::new(&[0], 2)
            .table(view)
            .parameters(&[HIDDEN, WORDS, count, 1])
            .unwrap()
            .send(
                &mut batch,
                &kernels.q8_product,
                [WORDS / 4, count.div_ceil(4)],
                128,
            )
            .unwrap();
        batch.finish().unwrap();
        for row in 0..=count {
            let id = if row == 0 { 321 } else { 999 };
            for col in 0..HIDDEN {
                assert_eq!(lane(room[1].as_bytes(), row * HIDDEN + col), value(id, col));
            }
        }
        for row in 0..count {
            for id in 0..WORDS {
                let score = (0..HIDDEN)
                    .map(|i| active(row + 1, i) * value(id, i))
                    .sum::<f32>();
                assert_eq!(
                    lane(room[2].as_bytes(), row * WORDS + id),
                    score,
                    "{count} masks, row {row}, token {id}"
                );
            }
        }
        assert!(
            room[1].as_bytes()[4 * (count + 1) * HIDDEN..]
                .iter()
                .all(|&b| b == 0xff)
        );
        assert!(
            room[2].as_bytes()[4 * count * WORDS..]
                .iter()
                .all(|&b| b == 0xff)
        );
    }
}

#[test]
fn the_compact_image_moves_only_complete_projections_and_keeps_each_gap() {
    use tenta_execution_artifact::NanoMixer;
    let mut before = 0;
    let mut after = 0;
    for (offset, columns, rows) in NanoMixer::PROJECTIONS {
        let gap = offset - before;
        if gap != 0 {
            let gain = Matrix::new(before, gap / 2, 1);
            assert_eq!(gain.placement(true, false).unwrap(), (after, gap));
            assert!(gain.placement(true, true).is_err());
        }
        let matrix = Matrix::new(offset, columns, rows);
        assert!(matrix.placement(true, false).is_err());
        assert!(
            Matrix::new(offset + 2, columns, rows)
                .placement(true, true)
                .is_err()
        );
        assert!(
            Matrix::new(offset, columns, rows - 1)
                .placement(true, true)
                .is_err()
        );
        assert_eq!(
            matrix.placement(false, true).unwrap(),
            (offset, columns * rows * 2)
        );
        let stored = columns * rows * 5 / 8;
        assert_eq!(matrix.placement(true, true).unwrap(), (after + gap, stored));
        before = offset + columns * rows * 2;
        after += gap + stored;
    }
    assert_eq!(NORM.placement(true, false).unwrap(), (after, HIDDEN * 2));
    assert_eq!(after + HIDDEN * 2, NanoMixer::AFFINE_BYTES as usize);
    assert_eq!(FACTOR.placement(true, true).unwrap(), (0, 491_520));
    for table in [LEFT, RIGHT] {
        assert_eq!(table.placement(true, false).unwrap().1, 134_217_728);
        assert!(table.placement(true, true).is_err());
    }
}

#[test]
#[ignore = "Apple GPU: four-bit Nano draft projections"]
fn mixer_reads_packed_codes_with_both_scales_across_strips_and_partial_groups() {
    // All values are small multiples of 1/4. The reduction must be exact.
    // Avoid a uniform code pattern that would conceal a permuted nibble.
    const COLUMNS: usize = 384;
    const OUTPUTS: usize = 96;
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let kernels = Kernels::new(device).unwrap();
    let size = COLUMNS * OUTPUTS * 5 / 8;
    let mut weights = device.allocate(size + 256).unwrap();
    let (guard, bytes) = weights.as_bytes_mut().split_at_mut(256);
    guard.fill(0xff);
    let code = |r: usize, k: usize| ((r * 11 + k * (r + 3) + k / 8 + 3 * (k / 64)) % 16) as u8;
    let coefficients = |r: usize, start: usize| {
        let index = start / 64;
        let scale = if (index + r).is_multiple_of(2) {
            -0.5_f32
        } else {
            0.25_f32
        };
        (scale, ((r + index * 3) % 17) as f32 - 8.0)
    };
    for r in 0..OUTPUTS {
        for k in 0..COLUMNS {
            let step = (r / 32 * (COLUMNS / 128) + k / 128) * 32 + r % 32;
            let block = &mut bytes[step * 80..][..80];
            if k.is_multiple_of(64) {
                let (s, b) = coefficients(r, k);
                let header = (k / 64 % 2) * 8;
                block[header..header + 4].copy_from_slice(&s.to_le_bytes());
                block[header + 4..header + 8].copy_from_slice(&b.to_le_bytes());
            }
            if k.is_multiple_of(2) {
                let chunk = k % 128 / 8;
                let pos = 16 + (chunk % 2 * 8 + chunk / 2) * 4 + k % 8 / 2;
                block[pos] = code(r, k) | (code(r, k + 1) << 4);
            }
        }
    }
    let table = MetalView::new(&weights, 256, size).unwrap();
    let entry = |r: usize, k: usize| ((r * k + k * 5 + r * 2) % 13) as f32 - 6.0;
    let mut room = vec![
        device.allocate(ROWS * COLUMNS * 4).unwrap(),
        device.allocate(ROWS * OUTPUTS * 4).unwrap(),
    ];
    for (p, word) in room[0]
        .as_bytes_mut()
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .enumerate()
    {
        let v = if p < COLUMNS {
            f32::NAN
        } else {
            entry(p / COLUMNS, p % COLUMNS)
        };
        word.copy_from_slice(&v.to_le_bytes());
    }
    for count in 1..=MASKS {
        room[1].as_bytes_mut().fill(0xff);
        let mut batch = device.batch(&mut room).unwrap();
        Launch::new(&[0], 1)
            .table(table)
            .parameters(&[COLUMNS, OUTPUTS, count, 1])
            .unwrap()
            .send(
                &mut batch,
                &kernels.affine_product,
                [OUTPUTS / 4, count.div_ceil(4)],
                128,
            )
            .unwrap();
        batch.finish().unwrap();
        for r in 0..count {
            for j in 0..OUTPUTS {
                let expected = (0..COLUMNS)
                    .map(|k| {
                        let (s, b) = coefficients(j, k);
                        (f32::from(code(j, k)) * s + b) * entry(r + 1, k)
                    })
                    .sum::<f32>();
                assert_eq!(
                    lane(room[1].as_bytes(), r * OUTPUTS + j),
                    expected,
                    "{count} masks, row {r}, output {j}"
                );
            }
        }
        assert!(
            room[1].as_bytes()[4 * count * OUTPUTS..]
                .iter()
                .all(|&b| b == 0xff)
        );
    }
}
