// =============================================================================
// File: kv_e4m3_codec.rs
// Description: The device E4M3 codec of the NVIDIA key/value cache (`emitter::kernels::kv_e4m3`) on a real card against
//              its CPU mirror, bit for bit: the encoder over every f32 pattern a stride of 97 apart plus the edges, the
//              decoder over all 256 codes. Ignored by default (a GPU process on card 0); run by name with `--ignored --test-threads=1` (one process on the card).
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use tenta_backend_nvidia::driver::{Arg, Driver, ModuleMap};
use tenta_backend_nvidia::emitter::kernels::kv_e4m3::{
    e4m3_decode_bits, e4m3_decode_f32, e4m3_decode_fast_f32, e4m3_encode_bits, e4m3_encode_f32,
    launch_config,
};
use tenta_backend_nvidia::kernel::Target;

/// **The card's own architecture**: the codec's kernels are built for the card the test opens.
fn target_of(card: &tenta_backend_nvidia::driver::Card) -> Target {
    match card.info().compute_capability {
        (12, 1) => Target::Sm121a,
        (8, 6) => Target::Sm86,
        (8, 9) => Target::Sm89,
        other => panic!("no kernels for compute capability {other:?}"),
    }
}

#[test]
#[ignore = "opens card 0"]
fn the_device_codec_is_the_cpu_mirror_bit_for_bit() {
    let driver = Driver::load().expect("the driver loads");
    let card = driver.open(0).expect("open card 0");
    let map = ModuleMap::new();

    // encoder: a stride over every f32 pattern, then the edges
    let mut values: Vec<u32> = (0..u32::MAX / 97).map(|i| i * 97).collect();
    values.extend([
        0,
        0x8000_0000,
        1,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0xffc0_0000,
        0x43e0_0000,
        0x43df_ffff,
        0x43e8_0000,
        0x3c80_0000,
        0x3c7f_ffff,
        0x3c00_0000,
        0x3b80_0000,
        0x3b00_0000,
    ]);
    let n = values.len() as u32;
    let kernel = e4m3_encode_f32(target_of(&card)).expect("encoder builds");
    let loaded = map
        .load(&card, &kernel.descriptor, &kernel.image)
        .expect("encoder loads");
    let src = card.alloc(values.len() * 4).unwrap();
    src.write(
        &values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let dst = card.alloc(values.len() * 4).unwrap();
    loaded
        .launch(
            &launch_config(n),
            &[Arg::Ptr(&src), Arg::Ptr(&dst), Arg::U32(n)],
            None,
        )
        .unwrap();
    card.synchronize().unwrap();
    let mut bytes = vec![0u8; values.len() * 4];
    dst.read(&mut bytes).unwrap();
    for (i, (&bits, got)) in values.iter().zip(bytes.as_chunks::<4>().0).enumerate() {
        let got = u32::from_le_bytes(*got);
        let want = u32::from(e4m3_encode_bits(f32::from_bits(bits)));
        assert_eq!(got, want, "element {i}: f32 bits {bits:#010x}");
    }

    // decoder: all 256 codes
    let codes: Vec<u32> = (0..256).collect();
    for fast in [false, true] {
        let kernel = if fast {
            e4m3_decode_fast_f32(target_of(&card))
        } else {
            e4m3_decode_f32(target_of(&card))
        }
        .expect("decoder builds");
        let loaded = map
            .load(&card, &kernel.descriptor, &kernel.image)
            .expect("decoder loads");
        let src = card.alloc(256 * 4).unwrap();
        src.write(
            &codes
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let dst = card.alloc(256 * 4).unwrap();
        loaded
            .launch(
                &launch_config(256),
                &[Arg::Ptr(&src), Arg::Ptr(&dst), Arg::U32(256)],
                None,
            )
            .unwrap();
        card.synchronize().unwrap();
        let mut bytes = vec![0u8; 256 * 4];
        dst.read(&mut bytes).unwrap();
        for (code, got) in bytes.as_chunks::<4>().0.iter().enumerate() {
            let got = f32::from_le_bytes(*got);
            match e4m3_decode_bits(code as u8) {
                Some(want) => assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "code {code:#04x}, fast {fast}"
                ),
                // the two NaN codes no encoder writes: the exact decoder keeps them, the cache's decodes them to +-480
                None if fast => assert_eq!(got.abs(), 480.0, "code {code:#04x}"),
                None => assert!(got.is_nan(), "code {code:#04x}"),
            }
        }
    }
}

/// `kv_append_e4m3` writes the pool bytes the CPU definition says: the keys rotated (the interleaved reference) and
/// each element's [`kv_code`] under its plane's static scale, the values' under theirs (a value past 448 times the
/// scale saturating, an all-zero row's codes zero), `head_dim` codes a row at positions that land in scattered
/// blocks, and nothing beside them.
///
/// **Mutation.** Divide by the other plane's scale, or keep the scaled row's `head_dim + 4` pitch: the bytes differ.
#[test]
#[ignore = "opens card 0"]
fn the_append_kernel_writes_the_cpu_definitions_pool_bytes() {
    use tenta_backend_nvidia::emitter::kernels::kv_e4m3::{
        append_launch_config, block_bytes, kv_append_e4m3, kv_code,
    };
    use tenta_backend_nvidia::emitter::kernels::rotary::{
        rotary_interleaved_reference, rotary_table,
    };

    let driver = Driver::load().expect("the driver loads");
    let card = driver.open(0).expect("open card 0");
    let map = ModuleMap::new();
    let (kvh, d, bp, m, max_blocks) = (8u32, 128u32, 16u32, 37u32, 8u32);
    let (k_scale, v_scale) = (0.03125f32, 0.0193f32);
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut value = |scale: f32| ((next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale;
    let (cos, sin) = rotary_table(1.0e6, d as usize, 4000);
    let positions: Vec<u32> = (0..m).map(|i| (i * 103 + 5) % 120).collect();
    let mut k: Vec<f32> = (0..m * kvh * d)
        .map(|i| value(if i % 5 == 0 { 30.0 } else { 0.7 }))
        .collect();
    let mut v: Vec<f32> = (0..m * kvh * d).map(|_| value(2.0)).collect();
    // an all-zero key row and value row, and one row of a single huge value
    for e in 0..d as usize {
        k[3 * d as usize + e] = 0.0;
        v[(5 * kvh as usize + 2) * d as usize + e] = 0.0;
    }
    v[7 * d as usize + 9] = 1.0e4;
    // each token's table row: block numbers scattered over a pool of 64 blocks
    let blocks_total = 64u32;
    let table: Vec<u32> = (0..m * max_blocks)
        .map(|i| (i * 7 + 3) % blocks_total)
        .collect();
    let bytes_per_block = block_bytes(kvh, bp, d) as usize;
    let pool_bytes = blocks_total as usize * bytes_per_block;
    let up = |values: &[u8]| {
        let buffer = card.alloc(values.len().max(16)).unwrap();
        buffer.write(values).unwrap();
        buffer
    };
    let f32_bytes = |x: &[f32]| x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let u32_bytes = |x: &[u32]| x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let (kd, vd) = (up(&f32_bytes(&k)), up(&f32_bytes(&v)));
    let (cd, sd) = (up(&f32_bytes(&cos)), up(&f32_bytes(&sin)));
    let (pd, td) = (up(&u32_bytes(&positions)), up(&u32_bytes(&table)));
    let kpool = up(&vec![0u8; pool_bytes]);
    let vpool = up(&vec![0u8; pool_bytes]);
    let kernel = kv_append_e4m3(target_of(&card)).expect("builds");
    let loaded = map
        .load(&card, &kernel.descriptor, &kernel.image)
        .expect("loads");
    loaded
        .launch(
            &append_launch_config(m, kvh).unwrap(),
            &[
                Arg::Ptr(&kd),
                Arg::Ptr(&vd),
                Arg::Ptr(&cd),
                Arg::Ptr(&sd),
                Arg::Ptr(&pd),
                Arg::Ptr(&kpool),
                Arg::Ptr(&vpool),
                Arg::Ptr(&td),
                Arg::U32(kvh),
                Arg::U32(d),
                Arg::U32(bp),
                Arg::U32(max_blocks),
                Arg::U32(bytes_per_block as u32),
                Arg::U32(m),
                Arg::U32(k_scale.to_bits()),
                Arg::U32(v_scale.to_bits()),
            ],
            None,
        )
        .unwrap();
    card.synchronize().unwrap();
    let mut got_k = vec![0u8; pool_bytes];
    let mut got_v = vec![0u8; pool_bytes];
    kpool.read(&mut got_k).unwrap();
    vpool.read(&mut got_v).unwrap();
    // expected: later tokens at the same (block, slot) overwrite earlier ones in launch order only if positions
    // collide; the test's positions and tables are chosen so every (block, slot, head) is written once
    let mut seen = std::collections::HashSet::new();
    let mut expected_k = vec![0u8; pool_bytes];
    let mut expected_v = vec![0u8; pool_bytes];
    for token in 0..m as usize {
        let position = positions[token] as usize;
        let block = table[token * max_blocks as usize + position / bp as usize] as usize;
        let slot = position % bp as usize;
        assert!(seen.insert((block, slot)), "colliding test positions");
        for head in 0..kvh as usize {
            let row = (token * kvh as usize + head) * d as usize;
            let mut key = k[row..row + d as usize].to_vec();
            let at = position * (d as usize / 2);
            rotary_interleaved_reference(
                &mut key,
                &cos[at..at + d as usize / 2],
                &sin[at..at + d as usize / 2],
            );
            for (row_values, scale, expected) in [
                (key, k_scale, &mut expected_k),
                (v[row..row + d as usize].to_vec(), v_scale, &mut expected_v),
            ] {
                let code_at = block * bytes_per_block + (head * bp as usize + slot) * d as usize;
                for (e, x) in row_values.iter().enumerate() {
                    expected[code_at + e] = kv_code(*x, scale);
                }
            }
        }
    }
    assert_eq!(got_k, expected_k, "the key pool");
    assert_eq!(got_v, expected_v, "the value pool");
    assert_eq!(
        kv_code(1.0e4, v_scale),
        0x7e,
        "a value past 448 times its scale saturates"
    );
}
