// =============================================================================
// File: encoder_flash_passes.rs
// Description: The encoder's flash attention over an input cut into passes: a causal input's rows attended pass by pass
//              (each pass's queries from `first`, a multiple of 64, its keys and values every position before the pass's
//              end) are the bits of the same rows attended in one pass of the whole input, at every head width the
//              kernel is cut for, with grouped key/value heads. Ignored by default (a GPU process); run by name with
//              `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test encoder_flash_passes -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use tenta_backend_nvidia::driver::{Arg, Driver};
use tenta_backend_nvidia::emitter::kernels::encoder_attention::NO_RADIUS;
use tenta_backend_nvidia::emitter::kernels::encoder_flash::{
    FLASH_BLOCK_ROWS, encoder_flash_attention_f16, flash_launch_config, flash_slices,
};
use tenta_backend_nvidia::kernel::Target;

type R<T> = Result<T, Box<dyn std::error::Error>>;

/// Half-precision values in (-1, 1), from a xorshift stream.
fn halves(state: &mut u64, count: usize) -> Vec<u8> {
    (0..count)
        .flat_map(|_| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            // exponents 2^-4 to 2^-1, either sign
            let exponent = 11 + ((*state >> 52) as u16 & 3);
            let bits = ((*state >> 20) as u16 & 0x03ff)
                | (exponent << 10)
                | (((*state >> 40) as u16 & 1) << 15);
            bits.to_le_bytes()
        })
        .collect()
}

#[test]
#[ignore = "opens a card"]
#[allow(clippy::chunks_exact_to_as_chunks)] // as_chunks is newer than the workspace's rustc
fn an_input_attended_in_passes_answers_the_bits_of_one_pass() -> R<()> {
    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability).ok_or("a known card")?;
    let upload = |bytes: &[u8]| -> R<_> {
        let buffer = card.alloc(bytes.len())?;
        buffer.write(bytes)?;
        Ok(buffer)
    };
    // (head width, query heads, key/value heads, input length, the passes' first positions)
    let cases: [(u32, u32, u32, u32, &[u32]); 5] = [
        (64, 8, 2, 300, &[64, 128, 256]),
        (80, 4, 4, 200, &[128]),
        (128, 32, 8, 1_100, &[64, 512, 1_024]),
        (256, 4, 1, 333, &[192]),
        (128, 16, 8, 64, &[]),
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    for (head_dim, q_heads, kv_heads, n, passes) in cases {
        let kernel = encoder_flash_attention_f16(target, head_dim).map_err(|e| format!("{e:?}"))?;
        let module = card.load_ptx(kernel.image.text())?;
        let function = module.function(&kernel.descriptor.name)?;
        let (q_row, kv_row) = (
            (q_heads * head_dim) as usize,
            (kv_heads * head_dim) as usize,
        );
        let queries = halves(&mut state, n as usize * q_row);
        let keys = halves(&mut state, n as usize * kv_row);
        let values = halves(&mut state, n as usize * kv_row);
        let (q, k, v) = (upload(&queries)?, upload(&keys)?, upload(&values)?);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let attend = |q: &_, out: &_, first: u32| -> R<()> {
            let mut config = flash_launch_config(n - first, q_heads).ok_or("launch")?;
            config.grid[2] = flash_slices(head_dim);
            function.launch(
                config.grid,
                config.block,
                0,
                &[
                    Arg::Ptr(q),
                    Arg::Ptr(&k),
                    Arg::Ptr(&v),
                    Arg::Ptr(out),
                    Arg::U32(n),
                    Arg::U32(q_heads),
                    Arg::U32(kv_heads),
                    Arg::U32(1),
                    Arg::U32(NO_RADIUS),
                    Arg::U32(scale.to_bits()),
                    Arg::U32(first),
                ],
                None,
            )?;
            card.synchronize()?;
            Ok(())
        };
        let whole = card.alloc(n as usize * q_row * 4)?;
        attend(&q, &whole, 0)?;
        let mut one_pass = vec![0u8; n as usize * q_row * 4];
        whole.read(&mut one_pass)?;
        assert!(
            one_pass
                .chunks_exact(4)
                .all(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_finite()),
            "d{head_dim}: one pass answers finite rows"
        );
        for &first in passes {
            assert_eq!(first % FLASH_BLOCK_ROWS, 0);
            // the pass's queries alone, its rows from `first`
            let pass_q = upload(&queries[first as usize * q_row * 2..])?;
            let out = card.alloc((n - first) as usize * q_row * 4)?;
            attend(&pass_q, &out, first)?;
            let mut pass = vec![0u8; (n - first) as usize * q_row * 4];
            out.read(&mut pass)?;
            assert_eq!(
                pass,
                one_pass[first as usize * q_row * 4..],
                "d{head_dim} q{q_heads} kv{kv_heads}: the rows from {first} of {n}"
            );
        }
        println!(
            "d{head_dim} q{q_heads} kv{kv_heads} n{n}: passes from {passes:?} answer one pass's bits"
        );
    }
    Ok(())
}
