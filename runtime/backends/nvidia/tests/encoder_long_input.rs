// =============================================================================
// File: encoder_long_input.rs
// Description: A causal encoder's input past one pass runs in passes over the key/value region and answers the bits of
//              the same input in one pass: a 3,000-token input in one pass of 4,096 rows, in passes of 1,024 and in
//              passes of 64; a 9,000-token input in passes of 8,192 and of 4,096. The last position's state and the
//              selected logits are compared, on Qwen3-Reranker 0.6B Q8_0 in both activation formats and on
//              Qwen3-Reranker 4B Q8_0. Ignored by default (a GPU process); run by name with `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test encoder_long_input -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use tenta_backend_nvidia::driver::Driver;
use tenta_backend_nvidia::emitter::kernels::encoder_attention::NO_RADIUS;
use tenta_backend_nvidia::encoder::{
    Activation, EncoderAttention, EncoderShape, LayerGeometry, NvidiaEncoderEngine, RopeKind,
};
use tenta_backend_nvidia::engine::GgufSource;
use tenta_backend_nvidia::loader::GgufFile;

fn small_file() -> &'static str {
    tenta_test_models::cached("qwen3-reranker-0.6b-q8/qwen3-reranker-0.6b-q8.gguf")
}
fn large_file() -> &'static str {
    tenta_test_models::cached("qwen3-reranker-4b-q8/qwen3-reranker-4b-q8.gguf")
}

/// Two ids whose logits of the last position are compared.
const SELECT: [u32; 2] = [9693, 2152];

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// `count` token ids in `[1000, vocabulary - 1000)`, from a xorshift stream.
fn tokens(count: usize, vocabulary: u32) -> Vec<u32> {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            1000 + (state % u64::from(vocabulary - 2000)) as u32
        })
        .collect()
}

/// **The encoder of `path` with passes of `pass` rows and inputs of up to `positions`**.
fn engine(
    path: &str,
    activation: Activation,
    pass: u32,
    positions: u32,
) -> (NvidiaEncoderEngine, u32) {
    let mut file = GgufFile::open(path).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    let u = |key: &str| -> u32 {
        u32::try_from(file.unsigned(&format!("qwen3.{key}")).unwrap()).unwrap()
    };
    let head_dim = u("attention.key_length");
    let layer = LayerGeometry {
        q_heads: u("attention.head_count"),
        kv_heads: u("attention.head_count_kv"),
        head_dim,
        radius: NO_RADIUS,
        rope: 0,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };
    let layers = u("block_count") as usize;
    let vocabulary = u32::try_from(file.tensors["token_embd.weight"].dims[1]).unwrap();
    let shape = EncoderShape {
        layers,
        hidden: u("embedding_length"),
        feed_forward: u("feed_forward_length"),
        eps: file
            .float("qwen3.attention.layer_norm_rms_epsilon")
            .unwrap(),
        vocabulary,
        max_rows: pass,
        max_positions: positions,
        bidirectional: false,
        head_norms: true,
        adjacent_rotary: false,
        rope_divisors: false,
        tied_head: !file.tensors.contains_key("output.weight"),
        geometry: vec![layer; layers],
        ropes: vec![RopeKind {
            base: file.float("qwen3.rope.freq_base").unwrap(),
        }],
        gemma: None,
    };
    assert!(
        shape.passes_long_inputs(),
        "a Qwen3 reranker runs long inputs in passes"
    );
    let card = Driver::load().unwrap().open(0).expect("open card 0");
    let engine = NvidiaEncoderEngine::from_source(
        &card,
        &shape,
        &mut GgufSource(&mut file),
        activation,
        EncoderAttention::Half,
    )
    .expect("the encoder loads");
    (engine, vocabulary)
}

/// **The last state and the selected logits of `input`** on an engine of passes of `pass` rows (each engine built,
/// asked and dropped in turn, so one is on the card at a time).
fn answers(path: &str, activation: Activation, pass: u32, input: usize) -> (Vec<u32>, Vec<u32>) {
    let positions = u32::try_from(input).unwrap().max(pass);
    let (mut engine, vocabulary) = engine(path, activation, pass, positions);
    let input = tokens(input, vocabulary);
    let hidden = engine.last_hidden(&input).expect("the last state");
    assert!(hidden.iter().all(|v| v.is_finite()), "a finite state");
    let logits = engine.selected_logits(&input, &SELECT).expect("the logits");
    (bits(&hidden), bits(&logits))
}

fn check(path: &str, activation: Activation, label: &str) {
    for (input, passes) in [
        (3_000usize, [4_096u32, 1_024, 64].as_slice()),
        (9_000, &[8_192, 4_096]),
    ] {
        let first = answers(path, activation, passes[0], input);
        for &pass in &passes[1..] {
            let other = answers(path, activation, pass, input);
            assert_eq!(
                first, other,
                "{label}: {input} tokens in passes of {} and of {pass}",
                passes[0]
            );
        }
        println!("{label}: {input} tokens answer the same bits in passes of {passes:?}");
    }
}

#[test]
#[ignore = "opens card 0 and reads the Qwen3-Reranker 0.6B Q8_0 file"]
fn a_long_input_answers_the_bits_of_one_pass() {
    check(small_file(), Activation::Q8Blocks, "0.6B q8 blocks");
    check(small_file(), Activation::Half, "0.6B half");
}

#[test]
#[ignore = "opens card 0 and reads the Qwen3-Reranker 4B Q8_0 file"]
fn the_4b_long_input_answers_the_bits_of_one_pass() {
    check(large_file(), Activation::Q8Blocks, "4B q8 blocks");
}
