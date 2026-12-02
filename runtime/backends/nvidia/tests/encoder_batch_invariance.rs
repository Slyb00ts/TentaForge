// =============================================================================
// File: encoder_batch_invariance.rs
// Description: An encoder input's answer does not depend on the other inputs of its call. Inputs of lengths below,
//              at and above the tiled attention's 2048 rows and the packed pass's row and input limits are encoded
//              each alone, then together in calls of 2 to 16 inputs (any order, different lengths, one repeated) and one call of 32 short inputs: the
//              last-position state, the mean state and the selected logits of every input are the same bits.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test encoder_batch_invariance -- --ignored --nocapture --test-threads=1
//              Every Q8_0 model is run in both activation formats (half precision and Q8 blocks).
// Environment: TENTA_ENCODER_CAUSAL (a qwen3-family encoder GGUF, K-quant: half precision only),
//              TENTA_ENCODER_CAUSAL_Q8 (a qwen3-family Q8_0 one), TENTA_ENCODER_CAUSAL_4B_Q8 (Qwen3-Reranker 4B Q8_0),
//              TENTA_ENCODER_BIDIRECTIONAL (a llama-family Q8_0 one); a missing file fails its test, but the 4B's
//              default, which is skipped by name where the machine does not hold it.
// =============================================================================
#![cfg(target_os = "linux")]

use tenta_backend_nvidia::driver::Driver;
use tenta_backend_nvidia::emitter::kernels::encoder_attention::NO_RADIUS;
use tenta_backend_nvidia::encoder::{
    Activation, EncoderAttention, EncoderShape, GemmaSpec, LayerGeometry, NvidiaEncoderEngine,
    RopeKind,
};
use tenta_backend_nvidia::engine::GgufSource;
use tenta_backend_nvidia::loader::GgufFile;

fn causal_file() -> &'static str {
    tenta_test_models::cached("qwen3-reranker-0.6b-q5km/Qwen3-Reranker-0.6B-q5_k_m.gguf")
}
fn causal_q8_file() -> &'static str {
    tenta_test_models::cached("qwen3-reranker-0.6b-q8/qwen3-reranker-0.6b-q8.gguf")
}
/// Qwen3-Reranker 4B as its Q8_0 file: 36 layers, hidden 2560, the stage's larger reranker.
fn causal_4b_q8_file() -> &'static str {
    tenta_test_models::path("hf-embed/converted/Qwen3-Reranker-4B-Q8_0.gguf")
}
fn bidirectional_file() -> &'static str {
    tenta_test_models::cached("nemotron-embed-1b-q8/nemotron-embed-1b-q8.gguf")
}
fn gemma_file() -> &'static str {
    tenta_test_models::cached("embeddinggemma2-q8/embeddinggemma2-q8.gguf")
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn engine(
    variable: &str,
    default: &str,
    family: &str,
    activation: Activation,
) -> (NvidiaEncoderEngine, u32, bool) {
    let path = std::env::var(variable).unwrap_or_else(|_| default.to_owned());
    let mut file = GgufFile::open(&path).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    let u = |file: &GgufFile, key: &str| -> u32 {
        u32::try_from(file.unsigned(&format!("{family}.{key}")).unwrap()).unwrap()
    };
    let head_dim = u(&file, "attention.key_length");
    let layer = LayerGeometry {
        q_heads: u(&file, "attention.head_count"),
        kv_heads: u(&file, "attention.head_count_kv"),
        head_dim,
        radius: NO_RADIUS,
        rope: 0,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };
    let vocabulary = u32::try_from(file.tensors["token_embd.weight"].dims[1]).unwrap();
    let tied_head = !file.tensors.contains_key("output.weight");
    let shape = EncoderShape {
        layers: u(&file, "block_count") as usize,
        hidden: u(&file, "embedding_length"),
        feed_forward: u(&file, "feed_forward_length"),
        eps: file
            .float(&format!("{family}.attention.layer_norm_rms_epsilon"))
            .unwrap(),
        vocabulary,
        max_rows: 8192,
        max_positions: 8192,
        bidirectional: family == "llama",
        head_norms: family != "llama",
        adjacent_rotary: family == "llama",
        rope_divisors: file.tensors.contains_key("rope_freqs.weight"),
        tied_head,
        geometry: vec![layer; u(&file, "block_count") as usize],
        ropes: vec![RopeKind {
            base: file.float(&format!("{family}.rope.freq_base")).unwrap(),
        }],
        gemma: None,
    };
    let card = Driver::load().unwrap().open(0).expect("open card 0");
    let engine = NvidiaEncoderEngine::from_source(
        &card,
        &shape,
        &mut GgufSource(&mut file),
        activation,
        EncoderAttention::Half,
    )
    .expect("the encoder loads");
    assert_eq!(engine.activation(), activation);
    assert_eq!(engine.attention(), EncoderAttention::Half);
    (engine, vocabulary, tied_head)
}

/// **EmbeddingGemma 2 Q8**: 24 layers, 4 query heads; five of six layers slide (radius 512, 2 key heads of 256), the sixth
/// is global (1 key head of 512); mixed rotary bases, the embedding scaled by `sqrt(hidden)`, the per-layer input.
fn gemma_engine(activation: Activation, attention: EncoderAttention) -> (NvidiaEncoderEngine, u32) {
    let path = std::env::var("TENTA_ENCODER_GEMMA").unwrap_or_else(|_| gemma_file().to_owned());
    let mut file = GgufFile::open(&path).unwrap_or_else(|e| panic!("{path}: {e:?}"));
    let family = "gemma-embedding2";
    let u = |file: &GgufFile, key: &str| -> u32 {
        u32::try_from(file.unsigned(&format!("{family}.{key}")).unwrap()).unwrap()
    };
    let layers = u(&file, "block_count") as usize;
    let hidden = u(&file, "embedding_length");
    let geometry: Vec<LayerGeometry> = (0..layers)
        .map(|i| {
            if (i + 1) % 6 == 0 {
                LayerGeometry {
                    q_heads: 4,
                    kv_heads: 1,
                    head_dim: 512,
                    radius: NO_RADIUS,
                    rope: 0,
                    scale: 1.0,
                }
            } else {
                LayerGeometry {
                    q_heads: 4,
                    kv_heads: 2,
                    head_dim: 256,
                    radius: 512,
                    rope: 1,
                    scale: 1.0,
                }
            }
        })
        .collect();
    let vocabulary = u32::try_from(file.tensors["token_embd.weight"].dims[1]).unwrap();
    let shape = EncoderShape {
        layers,
        hidden,
        feed_forward: u(&file, "feed_forward_length"),
        eps: file
            .float(&format!("{family}.attention.layer_norm_rms_epsilon"))
            .unwrap(),
        vocabulary,
        max_rows: 8192,
        max_positions: 8192,
        bidirectional: true,
        head_norms: true,
        adjacent_rotary: false,
        rope_divisors: false,
        tied_head: false,
        geometry,
        ropes: vec![RopeKind { base: 1_000_000.0 }, RopeKind { base: 10_000.0 }],
        gemma: Some(GemmaSpec {
            embedding_scale: f32::from_bits(0x41b5_04f3),
            per_layer_input: u(&file, "embedding_length_per_layer_input"),
        }),
    };
    let card = Driver::load().unwrap().open(0).expect("open card 0");
    let engine = NvidiaEncoderEngine::from_source(
        &card,
        &shape,
        &mut GgufSource(&mut file),
        activation,
        attention,
    )
    .expect("the encoder loads");
    assert_eq!(engine.attention(), attention);
    (engine, vocabulary)
}

fn check(engine: &mut NvidiaEncoderEngine, vocabulary: u32, logits_expected: bool, label: &str) {
    assert!(vocabulary > 101, "{label}: the vocabulary");
    let mut rng = Rng(77);
    let lengths = [
        3usize, 17, 64, 65, 100, 129, 255, 300, 31, 7, 512, 40, 2047, 2048, 2049, 25,
    ];
    let inputs: Vec<Vec<u32>> = lengths
        .iter()
        .map(|&len| {
            (0..len)
                .map(|_| 1 + (rng.next() % u64::from(vocabulary - 1)) as u32)
                .collect()
        })
        .collect();
    let selected: Vec<u32> = vec![1, 2, 3, 100, vocabulary - 1];
    let alone_last: Vec<Vec<u32>> = inputs
        .iter()
        .map(|i| bits(&engine.last_hidden(i).unwrap()))
        .collect();
    let alone_mean: Vec<Vec<u32>> = inputs
        .iter()
        .map(|i| bits(&engine.mean_hidden(i).unwrap()))
        .collect();
    let alone_logits: Vec<Vec<u32>> = if logits_expected {
        inputs
            .iter()
            .map(|i| bits(&engine.selected_logits(i, &selected).unwrap()))
            .collect()
    } else {
        assert!(engine.selected_logits(&inputs[0], &selected).is_err());
        Vec::new()
    };
    let many = lengths.len();
    // groups of 2, 4, 8 and all inputs, in the given order and reversed, and 32 short inputs
    let orders: Vec<Vec<usize>> = vec![
        (0..2).collect(),
        (4..8).collect(),
        (0..8).collect(),
        (8..many).collect(),
        (0..many).collect(),
        (0..many).rev().collect(),
        (0..many).step_by(2).collect(),
        vec![13, 0, 13, 5],
    ];
    for order in orders {
        let group: Vec<&[u32]> = order.iter().map(|&i| inputs[i].as_slice()).collect();
        let last = engine.last_hidden_many(&group).unwrap();
        let mean = engine.mean_hidden_many(&group).unwrap();
        let pairs: Vec<(&[u32], &[u32])> = order
            .iter()
            .map(|&i| (inputs[i].as_slice(), selected.as_slice()))
            .collect();
        for (k, &i) in order.iter().enumerate() {
            assert_eq!(
                bits(&last[k]),
                alone_last[i],
                "{label}: last state of input {i} in {order:?}"
            );
            assert_eq!(
                bits(&mean[k]),
                alone_mean[i],
                "{label}: mean state of input {i} in {order:?}"
            );
        }
        if logits_expected {
            let logits = engine.last_states_many(&pairs).unwrap();
            for (k, &i) in order.iter().enumerate() {
                assert_eq!(
                    bits(&logits[k]),
                    alone_logits[i],
                    "{label}: logits of input {i} in {order:?}"
                );
            }
        }
    }
    let short: Vec<Vec<u32>> = (0..32)
        .map(|k| {
            (0..20 + k % 11)
                .map(|_| 1 + (rng.next() % u64::from(vocabulary - 1)) as u32)
                .collect()
        })
        .collect();
    let alone: Vec<Vec<u32>> = short
        .iter()
        .map(|i| bits(&engine.last_hidden(i).unwrap()))
        .collect();
    let group: Vec<&[u32]> = short.iter().map(Vec::as_slice).collect();
    let together = engine.last_hidden_many(&group).unwrap();
    for (k, answer) in together.iter().enumerate() {
        assert_eq!(bits(answer), alone[k], "{label}: short input {k} among 32");
    }
}

#[test]
#[ignore = "opens card 0 and reads a causal encoder file"]
fn causal_encoder_inputs_do_not_depend_on_their_call() {
    let (mut engine, vocabulary, logits) = engine(
        "TENTA_ENCODER_CAUSAL",
        causal_file(),
        "qwen3",
        Activation::Half,
    );
    check(&mut engine, vocabulary, logits, "causal encoder");
}

#[test]
#[ignore = "opens card 0 and reads a causal Q8_0 encoder file"]
fn causal_q8_encoder_inputs_do_not_depend_on_their_call() {
    for activation in [Activation::Half, Activation::Q8Blocks] {
        let (mut engine, vocabulary, logits) = engine(
            "TENTA_ENCODER_CAUSAL_Q8",
            causal_q8_file(),
            "qwen3",
            activation,
        );
        check(
            &mut engine,
            vocabulary,
            logits,
            &format!("causal Q8_0 encoder, {activation:?}"),
        );
    }
}

/// **Qwen3-Reranker 4B: an input's states and selected logits are the same bits alone and in any call**, in both
/// activation formats, as the 0.6B's are ([`check`]: calls of 2 to 16 inputs in any order, lengths around the tiled
/// attention's 2048 rows, one input repeated, and 32 short inputs in one call). Skipped by name where the machine does
/// not hold the file.
///
/// **Mutation.** Answer a call's states in another order than its inputs (`NvidiaEncoderEngine::last_hidden_many`):
/// the last state of an input in a call of two is another input's.
#[test]
#[ignore = "opens card 0 and reads the Qwen3-Reranker 4B Q8_0 file"]
fn the_4b_causal_q8_encoder_inputs_do_not_depend_on_their_call() {
    // skipped only where no file is written and the machine does not hold the default: a written file that is missing
    // fails at its open, as every other
    if std::env::var_os("TENTA_ENCODER_CAUSAL_4B_Q8").is_none()
        && !std::path::Path::new(causal_4b_q8_file()).exists()
    {
        eprintln!("skipped: {} is absent", causal_4b_q8_file());
        return;
    }
    for activation in [Activation::Half, Activation::Q8Blocks] {
        let (mut engine, vocabulary, logits) = engine(
            "TENTA_ENCODER_CAUSAL_4B_Q8",
            causal_4b_q8_file(),
            "qwen3",
            activation,
        );
        assert!(logits, "the reranker's head is its tied embedding");
        check(
            &mut engine,
            vocabulary,
            logits,
            &format!("Qwen3-Reranker 4B Q8_0, {activation:?}"),
        );
    }
}

#[test]
#[ignore = "opens card 0 and reads a bidirectional encoder file"]
fn bidirectional_encoder_inputs_do_not_depend_on_their_call() {
    for activation in [Activation::Half, Activation::Q8Blocks] {
        let (mut engine, vocabulary, logits) = engine(
            "TENTA_ENCODER_BIDIRECTIONAL",
            bidirectional_file(),
            "llama",
            activation,
        );
        check(
            &mut engine,
            vocabulary,
            logits,
            &format!("bidirectional encoder, {activation:?}"),
        );
    }
}

/// **EmbeddingGemma 2: an input among others in ONE packed pass answers the bits it has alone**, with the attention in half
/// precision (the default: the flash kernel at head widths 256 and 512 in slices of 128 columns) and on the `f32` kernels
/// (the opt-out). Inputs of 3 to 2,049 tokens (past the 512-token sliding radius and the tiled kernel's 2,048 keys),
/// groups of 2 to 16, a repeated input, 32 short ones; the logits are not served by this model.
#[test]
#[ignore = "opens card 0 and reads the EmbeddingGemma 2 Q8 file"]
fn gemma_inputs_do_not_depend_on_their_call() {
    for attention in [EncoderAttention::Half, EncoderAttention::F32] {
        let (mut engine, vocabulary) = gemma_engine(Activation::Q8Blocks, attention);
        check(
            &mut engine,
            vocabulary,
            false,
            &format!("EmbeddingGemma 2, {attention:?} attention"),
        );
    }
}

/// The digest (FNV-1a over the bits) of the mean hidden state of a fixed input of 70 tokens.
fn golden_digest(engine: &mut NvidiaEncoderEngine) -> u64 {
    let ids: Vec<u32> = (0..70).map(|i| 1000 + (i * 37) % 5000).collect();
    bits(&engine.mean_hidden(&ids).unwrap())
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// **The golden set a card is held to**, by compute capability: the digests of the architecture's own kernels. sm_86 and the
/// GB10 (12, 1) have a set each (the GB10 reads the same integer products as sm_86 but orders the half-precision work
/// differently, so its encoder digests differ). **sm_89 (4090) has no set of its own yet**: it runs the sm_86 profile and is held
/// to the sm_86 digests, so a failure there is read as "sm_89 differs from sm_86" and answered by storing a `(8, 9)` set from
/// the printed digests, never by loosening the comparison.
#[derive(Clone, Copy)]
enum Golden {
    Sm86,
    Sm121a,
}

fn golden_of(capability: (u32, u32)) -> Option<Golden> {
    match capability {
        (8, 6) | (8, 9) => Some(Golden::Sm86),
        (12, 1) => Some(Golden::Sm121a),
        _ => None,
    }
}

fn card_golden() -> Option<Golden> {
    let capability = Driver::load()
        .unwrap()
        .open(0)
        .unwrap()
        .info()
        .compute_capability;
    let set = golden_of(capability);
    if set.is_none() {
        eprintln!("compute capability {capability:?} has no golden set: skipped");
    } else if capability == (8, 9) {
        eprintln!("sm_89 has no golden set of its own: held to the sm_86 digests");
    }
    set
}

/// **The goldens of the Q8_0 encoders**: the mean hidden state of a fixed input, in each activation format. The half
/// precision digests are the plan's `FP16` cell, the Q8 block digests its `NATIVE` one; either moves only if the arithmetic does.
#[test]
#[ignore = "opens card 0 and reads two Q8_0 encoder files; the digests are those of sm_86 (and sm_89) or of a GB10"]
fn the_sm86_encoders_keep_their_goldens() {
    // (variable, path, family, activation, sm_86 digest, GB10 digest)
    let cases = [
        (
            "TENTA_ENCODER_CAUSAL_Q8",
            causal_q8_file(),
            "qwen3",
            Activation::Half,
            0x91a9_1307_4b17_8788_u64,
            0xca27_7cef_1115_f205_u64,
        ),
        (
            "TENTA_ENCODER_CAUSAL_Q8",
            causal_q8_file(),
            "qwen3",
            Activation::Q8Blocks,
            0x7d31_abdd_e0f6_1509,
            0xb745_9969_dde1_3d91,
        ),
        (
            "TENTA_ENCODER_BIDIRECTIONAL",
            bidirectional_file(),
            "llama",
            Activation::Half,
            0xaa69_2fa2_a686_abe3,
            0xa2f0_ada3_1f81_ea09,
        ),
        (
            "TENTA_ENCODER_BIDIRECTIONAL",
            bidirectional_file(),
            "llama",
            Activation::Q8Blocks,
            0x5df9_5aa0_dc69_2d70,
            0x3ada_3ba6_b5a9_27fe,
        ),
    ];
    let Some(set) = card_golden() else {
        return;
    };
    let mut moved = Vec::new();
    for (variable, path, family, activation, sm86, sm121a) in cases {
        let want = match set {
            Golden::Sm86 => sm86,
            Golden::Sm121a => sm121a,
        };
        let (mut engine, ..) = engine(variable, path, family, activation);
        let digest = golden_digest(&mut engine);
        println!("({family}, {activation:?}, {digest:#018x})");
        if digest != want {
            moved.push((family, activation, digest));
        }
    }
    assert!(moved.is_empty(), "digests that moved: {moved:x?}");
}

/// **The goldens of EmbeddingGemma 2 Q8** (see [`Golden`] for the sets): the mean hidden state of the fixed input of
/// [`golden_digest`], on the half-precision attention (the plan's default, the flash kernel at head widths 256 and 512) and on
/// the `f32` kernels (the plan's `f32` attention). A digest moves only if the arithmetic of that attention does. The `f32`
/// attention is bit-equal on sm_86 and the GB10; the half-precision one is not.
#[test]
#[ignore = "opens card 0 and reads the EmbeddingGemma 2 Q8 file; the digests are those of sm_86 (and sm_89) or of a GB10"]
fn the_sm86_gemma_keeps_its_goldens() {
    // (attention, sm_86 digest, GB10 digest)
    let cases = [
        (
            EncoderAttention::Half,
            0xca76_6ae2_436e_4c34_u64,
            0x0306_8cc9_5c5c_0085_u64,
        ),
        (
            EncoderAttention::F32,
            0x0af7_0086_8455_b542,
            0x0af7_0086_8455_b542,
        ),
    ];
    let Some(set) = card_golden() else {
        return;
    };
    let mut moved = Vec::new();
    for (attention, sm86, sm121a) in cases {
        let want = match set {
            Golden::Sm86 => sm86,
            Golden::Sm121a => sm121a,
        };
        let (mut engine, _) = gemma_engine(Activation::Q8Blocks, attention);
        let digest = golden_digest(&mut engine);
        println!("(gemma, Q8Blocks, {attention:?}, {digest:#018x})");
        if digest != want {
            moved.push((attention, digest));
        }
    }
    assert!(moved.is_empty(), "digests that moved: {moved:x?}");
}
