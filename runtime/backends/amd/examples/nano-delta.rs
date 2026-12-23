// =============================================================================
// File: nano-delta.rs
// Description: Replay the layer-zero Nano GDP fixture through the AMD dispatcher.
// Example: cargo run -p tenta-backend-amd --example nano-delta -- gdp.bin
// =============================================================================
use tenta_backend_amd::kernels::{
    program::{Dispatch, Program},
    qwen::DispatchRunner,
};

const RECORD: usize = 708 * 4 + 8256 * 8;

fn compare(values: &[f32], expected: &[u8]) -> f64 {
    assert_eq!(values.len() * 8, expected.len());
    let mut peak = 0.0_f64;
    for (&v, b) in values.iter().zip(expected.as_chunks::<8>().0) {
        let expected = f64::from_le_bytes(*b);
        let error = (f64::from(v) - expected).abs();
        assert!(error < 2e-6, "{v} vs {expected}");
        peak = peak.max(error);
    }
    peak
}

fn replay(
    runner: &mut DispatchRunner,
    data: &[u8],
    first: usize,
    heads: usize,
    parts: &[usize],
) -> Vec<u32> {
    assert!((1..=24).contains(&heads) && first <= 24 - heads);
    assert!(parts.iter().all(|n| (1..=6).contains(n)));
    assert_eq!(parts.iter().sum::<usize>(), 6);
    let mut mixed = Vec::new();
    let mut rates = Vec::new();
    let mut answers = Vec::new();
    let mut states = Vec::new();
    for token in data.as_chunks::<{ RECORD * 24 }>().0 {
        let records = &token[first * RECORD..(first + heads) * RECORD];
        for (start, end) in [
            (0, 128),
            (128, 256),
            (256, 384),
            (384, 512),
            (512, 576),
            (576, 640),
            (640, 704),
        ] {
            for row in records.as_chunks::<RECORD>().0 {
                mixed.extend_from_slice(&row[start * 4..end * 4]);
            }
        }
        for i in 704..708 {
            for row in records.as_chunks::<RECORD>().0 {
                rates.extend_from_slice(&row[i * 4..i * 4 + 4]);
            }
        }
        for row in records.as_chunks::<RECORD>().0 {
            answers.extend_from_slice(&row[2832..3344]);
            states.extend_from_slice(&row[3344..]);
        }
    }
    let upload = |bytes: &[u8]| {
        let mut b = runner.allocate_device(bytes.len() as u64).unwrap();
        b.write(0, bytes).unwrap();
        b
    };
    let x = upload(&mixed);
    let r = upload(&rates);
    let s = upload(&vec![0; heads * 8192 * 4]);
    let y = upload(&vec![255; heads * 64 * 6 * 4]);
    let mut t = 0;
    let mut peak = 0.0_f64;
    for &n in parts {
        let offset = (heads * t * 4) as u64;
        let dispatch = Dispatch {
            program: Program::NanoDelta,
            barrier: true,
            // eight of a head's 64 values a group
            workgroups: (heads * 8) as u32,
            arguments: vec![
                (0, x.va() + offset * 704),
                (8, r.va() + offset * 4),
                (16, s.va()),
                (24, y.va() + offset * 64),
                (32, heads as u64 | ((n as u64) << 32)),
            ],
        };
        runner.submit(&[dispatch]).unwrap();
        t += n;
        let stride = heads * 8192 * 8;
        peak = peak.max(compare(
            &s.read_f32(0, heads * 8192).unwrap(),
            &states[(t - 1) * stride..t * stride],
        ));
    }
    assert_eq!(t, 6);
    let mut result = y.read_f32(0, heads * 64 * 6).unwrap();
    let error = compare(&result, &answers);
    println!("heads={heads} first={first} parts={parts:?} state={peak:e} output={error:e}");
    result.extend(s.read_f32(0, heads * 8192).unwrap());
    result.into_iter().map(f32::to_bits).collect()
}

fn main() {
    use std::io::Read;
    let mut data = Vec::new();
    std::fs::File::open(std::env::args_os().nth(1).expect("fixture path"))
        .unwrap()
        .take((144 * RECORD + 1) as u64)
        .read_to_end(&mut data)
        .unwrap();
    assert_eq!(data.len(), 144 * RECORD);
    let mut runner = DispatchRunner::open_unprobed().unwrap();
    for h in [24, 8, 4] {
        for first in (0..24).step_by(h) {
            let expected = replay(&mut runner, &data, first, h, &[6]);
            for split in [&[1, 3, 2][..], &[1; 6][..]] {
                assert!(expected == replay(&mut runner, &data, first, h, split));
            }
        }
    }
    println!("passed all head partitions and chunks");
}
