// =============================================================================
// File: sm86_imrope.rs
// Description: The IMROPE rotary and the image-row substitution against their definitions (ADR-0065): a row whose three
//              position ids are equal turns to the bit as the ordinary rotary turns it; a row with three different ids turns
//              as ggml's interleaved multi-section rotary does (sections 11, 11, 10, 0: stream by `pair mod 3`), compared with
//              a binary32 reference that builds the angles by repeated multiplication as llama.cpp does; the substitution
//              widens half rows exactly into the chosen rows and leaves the others. Ignored by default (a GPU process).
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID cargo test -p tenta-backend-nvidia --test sm86_imrope -- --ignored --nocapture
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use tenta_backend_nvidia::driver::{Arg, Driver, ModuleMap};
use tenta_backend_nvidia::emitter::kernels::imrope::{
    rotary_imrope_f32, rotary_launch_config, substitute_launch_config, substitute_rows_f32,
};
use tenta_backend_nvidia::emitter::kernels::rotary::{rotary_f32, rotary_table};
use tenta_backend_nvidia::kernel::Target;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

fn u32s(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(buffer: &tenta_backend_nvidia::driver::DeviceBuffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    buffer.read(&mut bytes).expect("read");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// ggml's `ggml_mrope_cache_init` for one token with IMROPE: the angle of each pair by repeated multiplication of
/// each stream's position by `theta_scale`, in binary32, and the stream chosen by `pair % 3`.
fn ggml_cache(ids: [u32; 3], dims: usize, base: f32, sections: [usize; 3]) -> Vec<(f32, f32)> {
    let theta_scale = base.powf(-2.0 / dims as f32);
    let mut theta = [ids[0] as f32, ids[1] as f32, ids[2] as f32, 0.0];
    let mut out = Vec::new();
    for j in 0..dims / 2 {
        let stream = if j % 3 == 1 && j < 3 * sections[1] {
            1
        } else if j % 3 == 2 && j < 3 * sections[2] {
            2
        } else if j % 3 == 0 && j < 3 * sections[0] {
            0
        } else {
            3
        };
        out.push((theta[stream].cos(), theta[stream].sin()));
        for t in &mut theta {
            *t *= theta_scale;
        }
    }
    out
}

#[test]
#[ignore = "opens a card"]
fn the_imrope_rotary_is_the_ordinary_rotary_for_equal_ids_and_ggmls_for_different_ones() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let map = ModuleMap::new();
    let load = |kernel: tenta_backend_nvidia::emitter::PtxKernel| {
        map.load(&card, &kernel.descriptor, &kernel.image)
            .expect("loads")
    };
    let ordinary = load(rotary_f32(Target::Sm86).unwrap());
    let imrope = load(rotary_imrope_f32(Target::Sm86).unwrap());
    let (heads, head_dim, dims, base) = (4usize, 256usize, 64usize, 1.0e7_f32);
    let half = dims / 2;
    let positions = 512usize;
    let (cos, sin) = rotary_table(base, dims, positions);
    let (cos_d, sin_d) = (
        card.alloc(cos.len() * 4).unwrap(),
        card.alloc(sin.len() * 4).unwrap(),
    );
    cos_d.write(&f32s(&cos)).unwrap();
    sin_d.write(&f32s(&sin)).unwrap();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let tokens = 9usize;
    let x: Vec<f32> = (0..tokens * heads * head_dim).map(|_| rng.unit()).collect();
    let upload = |bytes: &[u8]| {
        let buffer = card.alloc(bytes.len()).unwrap();
        buffer.write(bytes).unwrap();
        buffer
    };
    // rows: text rows (three equal ids) and image rows (three different ids)
    let ids: Vec<[u32; 3]> = vec![
        [0, 0, 0],
        [1, 1, 1],
        [7, 7, 7],
        [20, 20, 20],
        [20, 20, 21],
        [20, 21, 22],
        [20, 25, 3],
        [300, 301, 302],
        [511, 511, 511],
    ];
    let flat_ids: Vec<u32> = ids.iter().flatten().copied().collect();
    let ids_d = upload(&u32s(&flat_ids));
    let first_ids_d = upload(&u32s(&ids.iter().map(|i| i[0]).collect::<Vec<_>>()));

    // equal ids: bit for bit the ordinary kernel
    let (a, b) = (upload(&f32s(&x)), upload(&f32s(&x)));
    let c = rotary_launch_config(tokens as u32, heads as u32, half as u32).unwrap();
    let equal_rows: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter(|(_, i)| i[0] == i[1] && i[0] == i[2])
        .map(|(r, _)| r)
        .collect();
    ordinary
        .launch(
            &c,
            &[
                Arg::Ptr(&a),
                Arg::Ptr(&cos_d),
                Arg::Ptr(&sin_d),
                Arg::Ptr(&first_ids_d),
                Arg::U32(heads as u32),
                Arg::U32(head_dim as u32),
                Arg::U32(half as u32),
                Arg::U32(tokens as u32),
            ],
            None,
        )
        .expect("ordinary");
    imrope
        .launch(
            &c,
            &[
                Arg::Ptr(&b),
                Arg::Ptr(&cos_d),
                Arg::Ptr(&sin_d),
                Arg::Ptr(&ids_d),
                Arg::U32(heads as u32),
                Arg::U32(head_dim as u32),
                Arg::U32(half as u32),
                Arg::U32(tokens as u32),
                Arg::U32(11),
                Arg::U32(11),
                Arg::U32(10),
            ],
            None,
        )
        .expect("imrope");
    let (want, got) = (read_f32(&a, x.len()), read_f32(&b, x.len()));
    for &row in &equal_rows {
        let span = row * heads * head_dim..(row + 1) * heads * head_dim;
        assert_eq!(
            want[span.clone()]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            got[span].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "row {row}: equal ids turn as the ordinary rotary turns them"
        );
    }
    // different ids: ggml's definition in binary32 (the engine's table is binary64-rounded, so a tolerance)
    let mut worst = 0.0_f32;
    for (row, row_ids) in ids.iter().enumerate() {
        let cache = ggml_cache(*row_ids, dims, base, [11, 11, 10]);
        for head in 0..heads {
            let at = (row * heads + head) * head_dim;
            for (j, (c, s)) in cache.iter().enumerate() {
                let (lo, hi) = (x[at + j], x[at + j + half]);
                let expected = (lo * c - hi * s, lo * s + hi * c);
                worst = worst
                    .max((got[at + j] - expected.0).abs())
                    .max((got[at + j + half] - expected.1).abs());
            }
            // the channels past the rotary dimension pass through
            for k in dims..head_dim {
                assert_eq!(got[at + k].to_bits(), x[at + k].to_bits());
            }
        }
    }
    println!("largest difference from ggml's binary32 angles: {worst:e}");
    assert!(worst < 5e-5, "{worst}");
    // the streams: distinct ids really do change the pairs of their sections and only those
    let stream_row = 6; // ids [20, 25, 3]
    let reference_t = ggml_cache([20, 20, 20], dims, base, [11, 11, 10]);
    let reference_mixed = ggml_cache(ids[stream_row], dims, base, [11, 11, 10]);
    for j in 0..half {
        let same = reference_t[j] == reference_mixed[j];
        assert_eq!(
            same,
            j % 3 == 0,
            "pair {j}: only the t pairs keep the t angle"
        );
    }
}

#[test]
#[ignore = "opens a card"]
fn the_substitution_widens_half_rows_exactly_into_the_chosen_rows() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let map = ModuleMap::new();
    let kernel = substitute_rows_f32(Target::Sm86).unwrap();
    let loaded = map
        .load(&card, &kernel.descriptor, &kernel.image)
        .expect("loads");
    let (width, rows) = (5120usize, 6usize);
    let x: Vec<f32> = (0..rows * width).map(|i| i as f32 * 0.5).collect();
    let x_d = card.alloc(x.len() * 4).unwrap();
    x_d.write(&f32s(&x)).unwrap();
    // two image rows; half bits of small integers are exact: 0x3c00 = 1.0, 0x4000 = 2.0, 0xc200 = -3.0
    let image: Vec<u16> = (0..2 * width)
        .map(|i| {
            if i < width {
                0x3c00
            } else if i % 2 == 0 {
                0x4000
            } else {
                0xc200
            }
        })
        .collect();
    let rows_d = card.alloc(image.len() * 2).unwrap();
    rows_d
        .write(
            &image
                .iter()
                .flat_map(|h| h.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let map_words = [u32::MAX, 1, u32::MAX, 0, 0, u32::MAX];
    let map_d = card.alloc(rows * 4).unwrap();
    map_d.write(&u32s(&map_words)).unwrap();
    let c = substitute_launch_config(rows as u32, width as u32).unwrap();
    loaded
        .launch(
            &c,
            &[
                Arg::Ptr(&x_d),
                Arg::Ptr(&rows_d),
                Arg::Ptr(&map_d),
                Arg::U32(width as u32),
            ],
            None,
        )
        .expect("substitute");
    let out = read_f32(&x_d, x.len());
    for row in 0..rows {
        for col in 0..width {
            let got = out[row * width + col];
            let want = match map_words[row] {
                u32::MAX => x[row * width + col],
                0 => 1.0,
                _ => {
                    if col % 2 == 0 {
                        2.0
                    } else {
                        -3.0
                    }
                }
            };
            assert_eq!(got.to_bits(), want.to_bits(), "row {row} column {col}");
        }
    }
}
