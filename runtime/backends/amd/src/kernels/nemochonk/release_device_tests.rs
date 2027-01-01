// =============================================================================
// File: release_device_tests.rs
// Description: Steps and verifies over the stored bits of the original Nano release on two real cards: BF16 matrices in FP32 beside MXFP4 experts over INT16 codes, every row with the bits it gets alone.
// Example: TENTA_TEST_MODELS=/models cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::release_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! The matrices are the release's own BF16 numbers and MXFP4 codes and scales, and its residual streams have the coefficients the
//! model makes of the logits it stores. A reference on a CPU, which shares no code with this backend, says that the rows are the
//! model's ([`the_release_answers_as_its_reference`]).

use super::block_device_tests::apart;
use super::decode_device_tests::{
    long_and_short_rows_share_a_round, own, paces, seats_do_not_see_each_other, stages,
    the_seat_with_no_number_ends_alone, told,
};
use super::device_tests::{allowance, cards, digest};
use super::matrix_device_tests::{
    ExpertRows, Faults, Stored, digit, expert_answers, expert_records, expert_rows, floats,
    grouped_rows, nearest_halves, read as read_back, runner, storage, sums_by_spans,
};
use super::plan::{
    DECAYS, HEAD_BANDS, Lines, NANO_TAPS, Product, ProductMatrix, Sheet, head_runs, products,
};
use super::plan_tests::{Noise, same};
use super::price::{
    GAIN, MatrixShape, NemochonkAllowance, NemochonkQuote, NemochonkSeats, TAPS, TOKEN_ROWS,
    matrices, named, residual_vectors,
};
use super::queue_device_tests::{SEATS as QUEUED_SEATS, queued_steps};
use super::step::{MOST_STEP_ROWS, MOST_STEP_SEATS};
use super::target::NemochonkTarget;
use super::verify_device_tests::{a_run_with_no_number, runs_that_stay};
use super::{LATENT_WORDS, NANO, PAIR_WORDS, STREAM_WORDS};
use crate::kernels::qwen::DispatchRunner;
use crate::memory::PoolLedger;
use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::time::{Duration, Instant};
use tenta_core_types::encoding_code::PLAN_FP8_E4M3;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::repr::PrecisionRoleRepr;
use tenta_device::plugin::repr::precision_role::{KV_CACHE_KEY, KV_CACHE_VALUE};
use tenta_execution_artifact::{
    ExecutionManifest, ManifestTensorDescriptor, NEMOCHONK_BINDING_ID, NEMOCHONK_EXPERTS,
    NEMOCHONK_PROFILE_NAME, NEMOCHONK_RELEASE_SOURCE, SectionDescriptor, SpanDescriptor,
    nemochonk_branches, resident_profiles,
};

/// The layers of the release behind each other: `M` a recurrent attention, `*` a sparse one, `-` a dense pair, `E` experts.
const PATTERN: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

/// Codes of the manifest, and the bytes of an MXFP4 block of 32 elements as the cards store it.
const F32: u32 = 0;
const BF16: u32 = 1;
const MXFP4: u32 = 180;
const BLOCK: usize = 17;
const LEAF: u64 = 1024 * 1024;

/// The tensors of the four files by name: the file, the first byte, the bytes, and whether they are BF16.
struct Release {
    files: Vec<File>,
    tensors: BTreeMap<String, (usize, u64, usize, bool)>,
}

impl Release {
    fn open() -> Self {
        let mut release = Self {
            files: Vec::new(),
            tensors: BTreeMap::new(),
        };
        for at in 1..=4 {
            let name = format!(
                "NemoChonk-Nano-95B-A7B-Preview/release/consolidated-{at:05}-of-00004.safetensors"
            );
            let path = tenta_test_models::path(&name);
            let file = File::open(path).unwrap_or_else(|error| panic!("{path}: {error}"));
            let mut length = [0; 8];
            file.read_exact_at(&mut length, 0).unwrap();
            let length = u64::from_le_bytes(length);
            let mut header = vec![0; length as usize];
            file.read_exact_at(&mut header, 8).unwrap();
            let header = String::from_utf8(header).unwrap();
            for entry in header.split("},") {
                let Some((name, fields)) = entry.split_once("\":{\"dtype\":\"") else {
                    continue;
                };
                let name = name.rsplit('"').next().unwrap();
                let offsets = fields.split_once("\"data_offsets\":[").unwrap().1;
                let offsets = offsets.split(']').next().unwrap().split_once(',').unwrap();
                let [from, end] = [offsets.0, offsets.1].map(|v| v.parse::<u64>().unwrap());
                let place = (
                    release.files.len(),
                    8 + length + from,
                    (end - from) as usize,
                    fields.starts_with("BF16"),
                );
                release.tensors.insert(name.to_owned(), place);
            }
            release.files.push(file);
        }
        release
    }

    fn bytes(&self, name: &str) -> Vec<u8> {
        let &(file, from, length, _) = self
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("the release has no {name}"));
        let mut bytes = vec![0; length];
        self.files[file].read_exact_at(&mut bytes, from).unwrap();
        bytes
    }

    fn words(&self, name: &str) -> Vec<f32> {
        let bytes = self.bytes(name);
        if self.tensors[name].3 {
            let words = bytes.as_chunks::<2>().0.iter();
            words
                .map(|&word| f32::from_bits(u32::from(u16::from_le_bytes(word)) << 16))
                .collect()
        } else {
            let words = bytes.as_chunks::<4>().0.iter();
            words.map(|&word| f32::from_le_bytes(word)).collect()
        }
    }

    /// The rows of one expert's matrix, each block its scale and then its codes, of which the cards keep the first sixteen
    /// in the low halves of the bytes.
    fn expert(&self, name: &str) -> Vec<u8> {
        let codes = self.bytes(&format!("{name}.weight"));
        let scales = self.bytes(&format!("{name}.weight_scale"));
        assert_eq!(codes.len(), scales.len() * 16);
        let mut stored = Vec::with_capacity(scales.len() * BLOCK);
        for (scale, codes) in scales.iter().zip(codes.as_chunks::<16>().0) {
            let code = |at: usize| codes[at / 2] >> (4 * (at % 2)) & 15;
            stored.push(*scale);
            stored.extend((0..16).map(|at| code(at) | code(at + 16) << 4));
        }
        stored
    }
}

/// The attention's and the feed-forward's layer of every block.
fn blocks() -> Vec<(usize, Option<usize>)> {
    let mut blocks: Vec<(usize, Option<usize>)> = Vec::new();
    for (at, kind) in PATTERN.bytes().enumerate() {
        match kind {
            b'M' | b'*' => {
                assert_eq!(
                    nemochonk_branches(blocks.len()).unwrap().0,
                    kind == b'*',
                    "layer {at}"
                );
                blocks.push((at, None));
            }
            // The experts go by the number of the attention in front of them, a dense pair by its own.
            _ => {
                let block = blocks.last_mut().unwrap();
                block.1 = Some(if kind == b'E' { block.0 } else { at });
            }
        }
    }
    assert_eq!(blocks.len(), NANO.layers);
    blocks
}

/// The dimensions and the code of every tensor of the manifest.
fn directory() -> BTreeMap<String, (Vec<u64>, u32)> {
    let mut all = BTreeMap::new();
    let mut add = |name: String, dimensions: &[usize], code: u32| {
        let dimensions = dimensions.iter().map(|&n| n as u64).collect::<Vec<_>>();
        assert!(all.insert(name, (dimensions, code)).is_none());
    };
    for (name, rows, columns) in matrices().unwrap() {
        if name.ends_with("_exps.weight") {
            let rows = rows / NEMOCHONK_EXPERTS;
            add(name, &[columns, rows, NEMOCHONK_EXPERTS], MXFP4);
        } else {
            // The manifest takes a router in binary32 alone, which holds the same numbers.
            let code = [BF16, F32][usize::from(name.ends_with("ffn_gate_inp.weight"))];
            add(name, &[columns, rows], code);
        }
    }
    let (tokens, rows, columns) = TOKEN_ROWS;
    add(tokens.to_owned(), &[columns, rows], BF16);
    add("output_norm.weight".to_owned(), &[STREAM_WORDS], F32);
    add("hc_head_read.weight".to_owned(), &[3], F32);
    for layer in 0..NANO.layers {
        let (sparse, forward) = nemochonk_branches(layer).unwrap();
        for (key, words) in residual_vectors(forward) {
            let mix = [3, 3];
            let dimensions = if words == 9 { &mix[..] } else { &[words] };
            add(named(layer, key), dimensions, F32);
        }
        if sparse {
            for (key, words) in [("indexer.k_norm", 128), ("indexer.q_norm", STREAM_WORDS)] {
                for part in ["bias", "weight"] {
                    add(named(layer, &format!("{key}.{part}")), &[words], F32);
                }
            }
        } else {
            let ((taps, channels, width), (gain, _, words)): (MatrixShape, MatrixShape) =
                (TAPS, GAIN);
            add(
                named(layer, &format!("{taps}.weight")),
                &[width, channels],
                F32,
            );
            add(named(layer, &format!("{gain}.weight")), &[words], F32);
            add(named(layer, "ssm_alpha.weight"), &[STREAM_WORDS, 24], BF16);
            add(named(layer, "ssm_a.weight"), &[24], F32);
            add(named(layer, "ssm_dt.bias"), &[24], F32);
        }
        if forward == 2 {
            add(named(layer, "exp_probs_b.bias"), &[NEMOCHONK_EXPERTS], F32);
            add(named(layer, "ffn_routed_norm.weight"), &[LATENT_WORDS], F32);
        }
    }
    all
}

fn made_hash(domain: &str, version: u32) -> ContentHash {
    ContentHash::new(SchemaId::new(domain, version).unwrap(), [1; 32])
}

/// A manifest with the places and the types of the release's tensors. Its leaves are made up: nothing here reads them, and the
/// bytes go to the cards past the ledger that would.
pub(crate) fn manifest() -> ExecutionManifest {
    let mut end = 0;
    let tensors = directory()
        .into_iter()
        .map(|(name, (dimensions, encoding))| {
            let columns = dimensions[0];
            let row = match encoding {
                MXFP4 => columns / 32 * BLOCK as u64,
                BF16 => columns * 2,
                _ => columns * 4,
            };
            let length = row * dimensions[1..].iter().product::<u64>();
            let offset = end;
            end = (offset + length).next_multiple_of(256);
            ManifestTensorDescriptor {
                role: 0,
                name,
                dimensions,
                encoding,
                span: 0,
                offset,
                length,
                alignment: 256,
                chunks: vec![[1; 32]; length.div_ceil(LEAF) as usize],
                hash: made_hash("tentaforge-model-tensor", 2),
                provenance: NEMOCHONK_RELEASE_SOURCE.to_owned(),
            }
        });
    let tensors = tensors.collect::<Vec<_>>();
    let span = |ordinal: u32, arena_offset: u64, length: u64| SpanDescriptor {
        ordinal,
        kind: ordinal,
        arena_offset,
        length,
        alignment: 256,
        hash: made_hash("tentaforge-model-span", 2),
    };
    let profiles = resident_profiles().unwrap();
    let profile = profiles.iter().find(|p| p.name == NEMOCHONK_PROFILE_NAME);
    ExecutionManifest {
        profile: profile.unwrap().descriptor(),
        model_snapshot_hash: made_hash("model-snapshot", 2),
        binding_schema_id: NEMOCHONK_BINDING_ID.to_owned(),
        binding_schema_version: 1,
        binding_schema_hash: made_hash("binding-schema", 1),
        schedule_class: 7,
        schedule_hash: made_hash("tentaforge-execution-schedule", 1),
        spans: vec![span(0, 0, end), span(1, end, 256)],
        tensors,
        sections: vec![SectionDescriptor {
            kind: 0,
            span: 1,
            offset: 0,
            length: 256,
            alignment: 256,
            hash: made_hash("tentaforge-model-section", 1),
        }],
        regions: Vec::new(),
    }
    .with_derived_hashes()
    .unwrap()
}

fn stored(words: impl IntoIterator<Item = f32>) -> Vec<u8> {
    words.into_iter().flat_map(f32::to_le_bytes).collect()
}

fn sigmoid(logit: f32) -> f64 {
    1. / (1. + (-f64::from(logit)).exp())
}

/// What a branch reads of each stream.
fn read(logits: &[f32]) -> Vec<u8> {
    stored(logits.iter().map(|&logit| sigmoid(logit) as f32))
}

/// The rows of a recurrent layer's matrix of three corrections a head. The release has them head by head, `[24][3]`, and the
/// cards read them correction by correction, `[3][24]` ([`HEAD_BANDS`]). `T` is a byte or a marker of it.
fn by_correction<T: Copy>(stored: &[T]) -> Vec<T> {
    const CORRECTIONS: usize = 3;
    let own = stored.len() / (DECAYS * CORRECTIONS);
    assert_eq!(stored.len(), own * DECAYS * CORRECTIONS);
    let places =
        (0..CORRECTIONS).flat_map(|at| (0..DECAYS).map(move |head| head * CORRECTIONS + at));
    places
        .flat_map(|place| &stored[place * own..][..own])
        .copied()
        .collect()
}

/// The parts of a tensor of layer `id`, as the release stores them, in the order of the cards. A sparse layer has keys and
/// values of the same names, and no corrections.
fn in_bands<T: Copy>(id: usize, key: &str, parts: &[Vec<T>]) -> Vec<T> {
    let (sparse, _) = nemochonk_branches(id).unwrap();
    match (key, parts) {
        _ if sparse => parts.concat(),
        ("attn_k.weight" | "attn_v.weight" | "ssm_beta.weight", [own]) => by_correction(own),
        ("ssm_conv1d.weight", [q, k, v]) => {
            [q.clone(), by_correction(k), by_correction(v)].concat()
        }
        (_, parts) => parts.concat(),
    }
}

/// The bytes of a tensor of the manifest that is no bank of experts.
fn tensor(release: &Release, blocks: &[(usize, Option<usize>)], name: &str) -> Vec<u8> {
    let Some(rest) = name.strip_prefix("blk.") else {
        return match name {
            "token_embd.weight" => release.bytes("tok_embeddings.weight"),
            "output.weight" => release.bytes(name),
            "output_norm.weight" => stored(release.words("norm.weight")),
            _ => read(&release.words("wide_residual_readout.read_logit")),
        };
    };
    let (id, key) = rest.split_once('.').unwrap();
    let id = id.parse::<usize>().unwrap();
    let (first, second) = blocks[id];
    let own = |key: &str| format!("layers.{first}.{key}");
    let behind = |key: &str| format!("layers.{}.{key}", second.unwrap());
    let matrix = |name: String| release.bytes(&name);
    let vector = |name: String| stored(release.words(&name));
    // What a stream keeps of itself, and what it takes of the update.
    let kept = |name: String| {
        let logits = release.words(&name);
        stored((0..9).map(|at| match at % 4 {
            0 => (1. - 0.1 * sigmoid(-logits[at / 4])) as f32,
            _ => 0.,
        }))
    };
    let taken = |name: String| {
        let logits = release.words(&name);
        stored(logits.into_iter().map(|logit| (2. * sigmoid(logit)) as f32))
    };
    match key {
        "hc_attn_read.weight" => {
            read(&release.words(&own("attention_connection.reader.read_logit")))
        }
        "hc_attn_mix.weight" => kept(own("attention_connection.writer.discount.retention_logit")),
        "hc_attn_write.weight" => taken(own("attention_connection.writer.write_logit")),
        "hc_ffn_read.weight" => read(&release.words(&behind("ffn_connection.reader.read_logit"))),
        "hc_ffn_mix.weight" => kept(behind("ffn_connection.writer.discount.retention_logit")),
        "hc_ffn_write.weight" => taken(behind("ffn_connection.writer.write_logit")),
        "hc_moe_read.weight" => read(&release.words(&behind("shortcut_moe_reader.read_logit"))),
        "attn_norm.weight" => vector(own("attention_norm.weight")),
        "ffn_norm.weight" => vector(behind("ffn_norm.weight")),
        "ffn_pre_exp_norm.weight" => vector(behind("shortcut_moe_pre_norm.weight")),
        "ffn_routed_norm.weight" => vector(behind("routed_expert_norm.weight")),
        "exp_probs_b.bias" => vector(behind("router_biases")),
        "indexer.k_norm.bias" => vector(own("attention.indexer.k_norm.bias")),
        "indexer.k_norm.weight" => vector(own("attention.indexer.k_norm.weight")),
        "indexer.q_norm.bias" => vector(own("attention.indexer.q_input_norm.bias")),
        "indexer.q_norm.weight" => vector(own("attention.indexer.q_input_norm.weight")),
        "ssm_norm.weight" => vector(own("attention.o_norm.weight")),
        "ssm_dt.bias" => vector(own("attention.decay.dt_bias")),
        "ssm_a.weight" => {
            let logs = release.words(&own("attention.decay.A_log"));
            stored(logs.into_iter().map(|v| -f64::from(v).exp() as f32))
        }
        "ssm_conv1d.weight" => {
            let part = |part| vector(own(&format!("attention.{part}_conv1d.weight")));
            in_bands(id, key, &["q", "k", "v"].map(part))
        }
        "ffn_gate_inp.weight" => vector(behind("gate.weight")),
        "attn_q.weight" => matrix(own("attention.wq.weight")),
        "attn_k.weight" => in_bands(id, key, &[matrix(own("attention.wk.weight"))]),
        "attn_v.weight" => in_bands(id, key, &[matrix(own("attention.wv.weight"))]),
        "attn_output.weight" => matrix(own("attention.wo.weight")),
        "attn_gate.weight" => matrix(own("attention.wo_gate.weight")),
        "ssm_beta.weight" => in_bands(id, key, &[matrix(own("attention.w_beta.weight"))]),
        "ssm_alpha.weight" => matrix(own("attention.w_decay.weight")),
        "indexer.attn_k.weight" => matrix(own("attention.indexer.wk.weight")),
        "indexer.attn_q_b.weight" => matrix(own("attention.indexer.wq_b.weight")),
        "indexer.proj.weight" => matrix(own("attention.indexer.weights_proj.weight")),
        "ffn_up.weight" => matrix(behind("ffn.ffn.w1.weight")),
        "ffn_down.weight" => matrix(behind("ffn.ffn.w2.weight")),
        "ffn_up_shexp.weight" => matrix(behind("shared_experts.w1.weight")),
        "ffn_down_shexp.weight" => matrix(behind("shared_experts.w2.weight")),
        "ffn_latent_down.weight" => matrix(behind("routed_expert_down_proj.weight")),
        "ffn_latent_up.weight" => matrix(behind("routed_expert_up_proj.weight")),
        _ => panic!("{name} has no place in the release"),
    }
}

/// The whole release on every card, `seats` seats of `positions` positions, with steps over codes and room for a verify.
fn released(seats: usize, positions: usize) -> NemochonkTarget {
    released_over(seats, positions, |_, _| ())
}

/// [`released`] with `change` of the bytes of every tensor by its name, the experts aside.
fn released_over(
    seats: usize,
    positions: usize,
    change: impl Fn(&str, &mut Vec<u8>),
) -> NemochonkTarget {
    let target = placed(cards(), (seats, positions), (true, false), change);
    assert_eq!(
        target.most_seats(std::iter::empty()),
        MOST_STEP_ROWS,
        "the cards have no room for coded steps"
    );
    target
}

/// The whole release on `cards` in their order, with exact steps of a row for each seat, 32 at the most.
pub(super) fn released_exactly(
    cards: Vec<DispatchRunner>,
    seats: usize,
    positions: usize,
) -> NemochonkTarget {
    let target = placed(cards, (seats, positions), (false, false), |_, _| ());
    assert!(!target.codes_steps());
    let most = target.most_seats(std::iter::empty());
    assert_eq!(most, seats.min(MOST_STEP_SEATS));
    target
}

/// The whole release with a prompt over one BF16 term, one seat of it with its whole window. With `coded` its steps read codes.
pub(super) fn released_single(
    cards: Vec<DispatchRunner>,
    (seats, positions): (usize, usize),
    coded: bool,
) -> NemochonkTarget {
    placed(cards, (seats, positions), (coded, true), |_, _| ())
}

fn placed(
    cards: Vec<DispatchRunner>,
    (seats, positions): (usize, usize),
    (coded, single): (bool, bool),
    change: impl Fn(&str, &mut Vec<u8>),
) -> NemochonkTarget {
    let (release, blocks, manifest) = (Release::open(), blocks(), manifest());
    let plan = [KV_CACHE_KEY, KV_CACHE_VALUE].map(|role| {
        PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, PLAN_FP8_E4M3, [0; 4])
    });
    let seat = NemochonkSeats {
        count: seats,
        whole: if single { 1 } else { seats },
        positions,
        units: true,
        coded,
        tries: coded,
        single,
        requested: &plan,
        effective: &plan,
    };
    // The driver gives the memory of the test before this one back up to a second late.
    let clock = Instant::now();
    let quote = loop {
        let quote = NemochonkQuote::over(&manifest, &allowance(&cards), &seat, usize::MAX);
        if quote.as_ref().is_ok_and(|quote| quote.tries() == coded)
            || clock.elapsed().as_secs() >= 5
        {
            break quote.expect("room for the release");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(!quote.units() && quote.coded() == coded && quote.tries() == coded);
    assert_eq!(quote.single(), single);
    let budgets = cards.iter().map(|_| None::<PoolLedger>).collect::<Vec<_>>();
    let target = NemochonkTarget::placed_from(cards, &manifest, quote, &budgets, |put| {
        for tensor_of in &manifest.tensors {
            let name = tensor_of.name.as_str();
            let mut at = tensor_of.offset;
            let mut next = |bytes: &[u8]| {
                put(at, bytes);
                at += bytes.len() as u64;
            };
            if let Some(key) = name.strip_suffix("_exps.weight") {
                let (id, key) = key[4..].split_once('.').unwrap();
                let layer = blocks[id.parse::<usize>().unwrap()].1.unwrap();
                let part = ["w1", "w2"][usize::from(key == "ffn_down")];
                let experts = (0..NEMOCHONK_EXPERTS).collect::<Vec<_>>();
                for some in experts.chunks(32) {
                    let packed = std::thread::scope(|scope| {
                        let release = &release;
                        let packed = some.iter().map(|expert| {
                            let name = format!("layers.{layer}.experts.{expert}.{part}");
                            scope.spawn(move || release.expert(&name))
                        });
                        let packed = packed.collect::<Vec<_>>().into_iter();
                        packed.map(|one| one.join().unwrap()).collect::<Vec<_>>()
                    });
                    for bytes in packed {
                        assert_eq!(bytes.len(), PAIR_WORDS * LATENT_WORDS / 32 * BLOCK);
                        next(&bytes);
                    }
                }
            } else {
                let mut bytes = tensor(&release, &blocks, name);
                change(name, &mut bytes);
                next(&bytes);
            }
            assert_eq!(at, tensor_of.offset + tensor_of.length, "{name}");
        }
    });
    target.expect("a bound target")
}

/// Rows that name their head, correction and lane lie where a card looks for them: the channels of a head in the order of
/// [`HEAD_BANDS`], every correction in a band of its own.
#[test]
fn the_heads_of_the_release_lie_where_the_cards_read_them() {
    let marked = |corrections: usize, width: usize, taps: usize| {
        let heads = (0..DECAYS).flat_map(move |head| (0..corrections).map(move |at| (head, at)));
        let rows = heads.flat_map(move |(head, at)| (0..width).map(move |lane| [head, at, lane]));
        rows.flat_map(|row| (0..taps).map(move |tap| (row, tap)))
            .collect::<Vec<_>>()
    };
    let held = |stored: &[([usize; 3], usize)], (bands, width): (usize, usize), taps: usize| {
        assert_eq!(stored.len(), bands * DECAYS * width * taps);
        for head in 0..DECAYS {
            let runs = head_runs(bands, width, &(head..head + 1));
            assert_eq!(runs.len(), bands);
            for (at, run) in runs.into_iter().enumerate() {
                for (lane, row) in run.enumerate() {
                    for tap in 0..taps {
                        assert_eq!(stored[row * taps + tap], ([head, at, lane], tap));
                    }
                }
            }
        }
    };
    let keys = [
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "ssm_beta.weight",
        "attn_gate.weight",
    ];
    for (key, band) in keys.into_iter().zip(HEAD_BANDS) {
        let stored = marked(band.0, band.1, 1);
        held(&in_bands(0, key, std::slice::from_ref(&stored)), band, 1);
        // Layer 3 is sparse.
        assert_eq!(in_bands(3, key, std::slice::from_ref(&stored)), stored);
    }
    let [q, k, v] = [0, 1, 2].map(|at| HEAD_BANDS[at]);
    let parts = [q, k, v].map(|(bands, width)| marked(bands, width, NANO_TAPS));
    let mut stored = &in_bands(0, "ssm_conv1d.weight", &parts)[..];
    for ((bands, width), part) in [q, k, v].into_iter().zip(&parts) {
        let (own, rest) = stored.split_at(part.len());
        held(own, (bands, width), NANO_TAPS);
        stored = rest;
    }
    assert!(stored.is_empty());
}

/// The release at its price, before a card is asked for a byte: one card of 32 GB is too small for a seat of it, a pair takes its steps
/// over codes with room for 32 seats of 3,072 positions and a verify, and a byte less than the codes need gives the exact step.
#[test]
fn the_release_is_admitted_at_its_price() {
    const CARD: u64 = 32_061_259_776;
    let manifest = manifest();
    let plan = [KV_CACHE_KEY, KV_CACHE_VALUE].map(|role| {
        PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, PLAN_FP8_E4M3, [0; 4])
    });
    let asked =
        |cards: &[u64], (count, positions): (usize, usize), [coded, tries, single]: [bool; 3]| {
            let allowance = NemochonkAllowance {
                cards: cards.to_vec(),
                weights: None,
                host: 2 << 30,
            };
            let seat = NemochonkSeats {
                count,
                whole: count,
                positions,
                units: true,
                coded,
                tries,
                single,
                requested: &plan,
                effective: &plan,
            };
            NemochonkQuote::over(&manifest, &allowance, &seat, usize::MAX)
        };
    let over = |cards: &[u64], seats: (usize, usize), coded: bool, tries: bool| {
        asked(cards, seats, [coded, tries, false])
    };
    for coded in [false, true] {
        let error = over(&[CARD], (1, 2048), coded, coded).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::OutOfMemory, "{error}");
    }
    let seats = (MOST_STEP_SEATS, 3072);
    let pair = over(&[CARD; 2], seats, true, true).unwrap();
    assert!(!pair.units() && pair.coded() && pair.tries());
    let need = |quote: &NemochonkQuote| {
        let cards = quote.price.cards.iter();
        cards.map(|card| card.total().unwrap()).collect::<Vec<_>>()
    };
    println!("with a verify {:?}, weights {:?}", need(&pair), pair.arena);
    let coded = over(&[CARD; 2], seats, true, false).unwrap();
    let least = need(&coded);
    println!(
        "codes {least:?}, exact {:?}",
        need(&over(&[CARD; 2], seats, false, false).unwrap())
    );
    // A prompt over one BF16 term takes no byte more on a card or in the host.
    let single = asked(&[CARD; 2], seats, [false, false, true]).unwrap();
    let exact = over(&[CARD; 2], seats, false, false).unwrap();
    assert!(single.single() && !exact.single());
    assert_eq!((&single.price, &single.arena), (&exact.price, &exact.arena));
    let bare = over(&least, seats, true, true).unwrap();
    assert!(bare.coded() && !bare.tries());
    for rank in 0..2 {
        let mut cards = least.clone();
        cards[rank] -= 1;
        assert!(over(&cards, seats, true, true).is_ok_and(|quote| !quote.coded()));
    }
}

/// The release answers a prompt as an independent FP64 reference over the same files does, which ran on a CPU with keys and values
/// in E4M3: the likeliest token behind each of 16 tokens, the logarithm of the mass of three rows, and how unlikely the second
/// token is behind the first. Exact steps and steps over codes.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn the_release_answers_as_its_reference() {
    const HELLO: [u32; 16] = [
        1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 4,
    ];
    const LIKELIEST: [usize; 16] = [
        1035, 1032, 4803, 1322, 1058, 1294, 1482, 1058, 1418, 1913, 4784, 1073, 1327, 32909, 1044,
        34,
    ];
    const MASSES: [(usize, f64); 3] = [
        (1, 13.314_647_150),
        (3, 15.123_044_550),
        (16, 35.517_476_213),
    ];
    let mut target = released(1, 256);
    for coded in [false, true] {
        target.step_over_codes(coded);
        target.reset(0).unwrap();
        let mut best = Vec::new();
        for (count, id) in (1..).zip(HELLO) {
            let row = target.decode(&[(0, id)]).unwrap().remove(0).unwrap();
            let words = 0..row.len();
            let top = words.max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
            let peak = f64::from(row[top]);
            let mass = row.iter().map(|&word| (f64::from(word) - peak).exp());
            let mass = mass.sum::<f64>().ln() + peak;
            println!("codes {coded}, {count} tokens: {top} on top, logsumexp {mass:.6}");
            best.push(top);
            for (_, known) in MASSES.into_iter().filter(|&(at, _)| at == count) {
                assert!((mass - known).abs() < 1e-3, "{count} tokens: {mass}");
            }
            if count == 1 {
                let surprise = mass - f64::from(row[HELLO[1] as usize]);
                assert!((surprise - 16.449_569_456).abs() < 1e-3, "{surprise}");
            }
        }
        assert_eq!(best, LIKELIEST);
    }
}

/// A step over codes answers near the exact one behind the same state: the experts alone are rounded. Both cards run
/// packets of it.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn a_mixed_step_of_the_release_is_near_the_exact_one() {
    let mut target = released(2, 2600);
    assert_eq!(target.stepping(), 2);
    let full = own(0, 2600);
    let mut distances = Vec::new();
    for start in (0..64).chain([255, 256, 257, 2046, 2047, 2048, 2590, 2591]) {
        for seat in 0..2 {
            target.reset(seat).unwrap();
            if start > 0 {
                target.prompt_block(seat, &full[..start], false).unwrap();
            }
        }
        let mut row = |seat: usize, coded: bool| {
            target.step_over_codes(coded);
            let rows = target.decode(&[(seat, full[start])]).unwrap();
            rows.into_iter().next().unwrap().unwrap()
        };
        let (exact, mixed) = (row(0, false), row(1, true));
        let distance = apart(&exact, &mixed).abs();
        println!("position {start}: {distance:.2e} nats");
        distances.push(distance);
    }
    distances.sort_by(f64::total_cmp);
    let median = distances[distances.len() / 2];
    assert!(median < 1e-2, "the median distance is {median}");
}

/// Where the sum of the experts counts for nothing, a step over codes has the bits of the exact one in every layer: nothing
/// else of it is rounded. Half of the seats see more than 2,048 positions, so the index chooses for them.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn a_mixed_step_of_the_release_rounds_the_experts_alone() {
    let mut target = released_over(MOST_STEP_SEATS, 3072, |name, bytes| {
        if name.ends_with("ffn_routed_norm.weight") {
            bytes.fill(0);
        }
    });
    let length = |seat: usize| [1, 17, 255, 2040, 2046, 2305, 2560, 3000][seat % 8] + seat / 8;
    let mut told = |coded: bool, together: usize| {
        target.step_over_codes(coded);
        for seat in 0..MOST_STEP_SEATS {
            target.reset(seat).unwrap();
            let ids = own(seat, length(seat));
            target.prompt_block(seat, &ids, false).unwrap();
        }
        let mut rows = Vec::new();
        for step in 0..3 {
            let asked = (0..MOST_STEP_SEATS).map(|seat| (seat, (700 + 41 * seat + step) as u32));
            for asked in asked.collect::<Vec<_>>().chunks(together) {
                let answers = target.decode(asked).unwrap();
                rows.extend(answers.into_iter().map(|row| digest(&row.unwrap())));
            }
        }
        let states = [0, 7, 15, 31].map(|seat| target.state_digests(seat).unwrap());
        (rows, states)
    };
    let exact = told(false, 1);
    for together in [1, 2, 8, 16, 32] {
        assert!(told(true, together) == exact, "{together} rows a round");
        println!("{together} rows a round have the bits of the exact step");
    }
}

/// Exact steps of several seats give each row the bits of the one-row steps another load makes, in rounds of every size. Then the
/// cards change places.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn exact_steps_of_several_seats_have_the_bits_of_single_ones() {
    let single = {
        let mut target = released(MOST_STEP_SEATS, 3072);
        target.step_over_codes(false);
        assert_eq!(target.most_seats(std::iter::empty()), 1);
        told(&mut target, &[&[1]], 1)
    };
    for turned in [false, true] {
        let mut order = cards();
        if turned {
            order.reverse();
        }
        let mut target = released_exactly(order, MOST_STEP_SEATS, 3072);
        let groups: [&[usize]; 3] = [&[32], &[31, 1], &[17, 15]];
        assert!(told(&mut target, &groups, 1) == single, "turned {turned}");
        if !turned {
            seats_do_not_see_each_other(target);
        }
        println!("turned {turned}: the bits of steps of one row");
    }
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn an_exact_row_of_the_release_beside_longer_ones_has_the_bits_it_gets_alone() {
    long_and_short_rows_share_a_round(released_exactly(cards(), MOST_STEP_SEATS, 3072));
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn a_seat_with_no_number_ends_alone_among_exact_ones() {
    the_seat_with_no_number_ends_alone(released_exactly(cards(), 5, 128));
    the_seat_with_no_number_ends_alone(released_exactly(cards(), MOST_STEP_SEATS + 2, 128));
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn queued_exact_steps_of_the_release_are_the_steps_alone() {
    queued_steps(released_exactly(cards(), QUEUED_SEATS, 4096));
}

#[test]
#[ignore = "a rate: opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn the_pace_of_exact_steps_of_the_release() {
    paces(released_exactly(cards(), MOST_STEP_SEATS, 4096));
}

/// Those of eight rows and those of 32, each in a process of its own: the stamps of a process are never taken down.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn the_stages_of_an_exact_step_of_eight_rows() {
    stages(8, || released_exactly(cards(), 8, 2048));
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn the_stages_of_an_exact_step_of_32_rows() {
    stages(MOST_STEP_SEATS, || {
        released_exactly(cards(), MOST_STEP_SEATS, 2048)
    });
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn a_seat_of_the_release_has_the_bits_it_gets_alone() {
    seats_do_not_see_each_other(released(MOST_STEP_SEATS, 3072));
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn a_row_of_the_release_beside_longer_ones_has_the_bits_it_gets_alone() {
    long_and_short_rows_share_a_round(released(MOST_STEP_SEATS, 3072));
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn rows_of_the_release_that_stay_are_as_many_steps() {
    runs_that_stay(released(MOST_STEP_SEATS, 3072));
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn a_run_of_the_release_with_no_number_ends_alone() {
    a_run_with_no_number(released(4, 256));
}

/// Every BF16 matrix of four layers of the release, one of each kind of attention and of feed-forward, by its
/// definition over rows the host has rounded to the nearest even and by 128 of the rows as they are a workgroup: the same bits, and every 61st sum of a row near the host's over the same rounded values.
/// What the rounding of the activations does to those sums is printed.
#[test]
#[ignore = "opens /dev/kfd, the R9700, and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn the_releases_matrices_by_groups_hold_their_definition() {
    const ROWS: usize = 130;
    let (release, blocks) = (Release::open(), blocks());
    let mut runner = runner();
    let mut noise = Noise(0xb1c);
    let mut faults = Faults::of(&mut runner, ROWS);
    let kinds = [(false, 1), (true, 0), (true, 2), (false, 2)];
    let layers = kinds.map(|kind| {
        let found = (0..NANO.layers).find(|&layer| nemochonk_branches(layer).unwrap() == kind);
        found.map(|layer| format!("blk.{layer}."))
    });
    let mut shapes = 0;
    for (name, height, columns) in matrices().unwrap() {
        let chosen = layers.iter().flatten().any(|layer| name.starts_with(layer));
        let whole = height.is_multiple_of(128) && !name.ends_with("_exps.weight");
        if !chosen || !whole || name.ends_with("ffn_gate_inp.weight") {
            continue;
        }
        shapes += 1;
        let bytes = tensor(&release, &blocks, &name);
        assert_eq!(bytes.len(), height * columns * 2, "{name}");
        let words = bytes.as_chunks::<2>().0.iter();
        let words = words.map(|&word| f32::from_bits(u32::from(u16::from_le_bytes(word)) << 16));
        let weights = words.collect::<Vec<_>>();
        let mut held = runner.allocate_device(bytes.len() as u64 + 256).unwrap();
        held.write(0, &bytes).unwrap();
        let stride = columns + 32;
        let some = noise.row(ROWS * stride, 3.);
        let mut tokens = runner
            .allocate_device((ROWS * stride * 4 + 256) as u64)
            .unwrap();
        let matrix = ProductMatrix {
            rank: 0,
            rows: height,
            columns,
            weights: held.va(),
            map: 0,
            storage: storage(30),
            skipped: 0,
        };
        let from = Lines {
            first: tokens.va(),
            stride,
        };
        let rounded = nearest_halves(&some);
        let even = rounded.chunks_exact(stride).flat_map(|row| &row[..columns]);
        let even = even.copied().collect::<Vec<_>>();
        let known = sums_by_spans(&mut runner, &weights, &even, columns);
        tokens.write_f32(0, &some).unwrap();
        let out = runner.allocate_device((ROWS * height * 4) as u64).unwrap();
        let to = Lines {
            first: out.va(),
            stride: height,
        };
        let packet = grouped_rows(matrix, ROWS, from, to, false, faults.va());
        runner.submit(&[packet]).unwrap();
        let own = floats(&read_back(&mut runner, &out, ROWS * height * 4));
        assert_eq!(faults.take(), [0; 0], "{name}");
        assert_eq!(own.len(), ROWS * height);
        assert!(same(&own, &known), "{name}: other bits by groups");
        let (mut worst, mut lost, mut size_of) = (0_f64, 0_f64, 0_f64);
        for row in 0..ROWS {
            for line in (row % 61..height).step_by(61) {
                let (mut sum, mut size, mut exact) = (0_f64, 0_f64, 0_f64);
                let line_weights = &weights[line * columns..][..columns];
                for (at, b) in line_weights.iter().enumerate() {
                    let at = row * stride + at;
                    let part = f64::from(rounded[at]) * f64::from(*b);
                    (sum, size) = (sum + part, size + part.abs());
                    exact += f64::from(some[at]) * f64::from(*b);
                }
                assert!(sum.is_finite() && size.is_finite() && size > 0.);
                let card = f64::from(own[row * height + line]);
                let distance = (card - sum).abs() / size;
                assert!(
                    distance <= 2e-6,
                    "{name}, row {row}, sum {line}: {card}, {sum}"
                );
                worst = worst.max(distance);
                lost += (card - exact).powi(2);
                size_of += exact.powi(2);
            }
        }
        println!(
            "{name}, {height} rows of {columns}: at most {worst:.1e} of the summed sizes from the host, {:.1e} of the exact sums lost",
            (lost / size_of).sqrt()
        );
    }
    assert!(shapes >= 15, "{shapes} matrices");
}

/// **The release's numbers below BF16's normal ones count as they are stored.** They are in the dense and the shared pairs alone. Each of those
/// matrices is multiplied with all its other values taken out, at its own places and by rows of whole numbers from one to seven, so that FP32
/// holds every exact sum and a single value taken for zero would change one in every row.
#[test]
#[ignore = "opens /dev/kfd, the R9700, and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn the_releases_subnormal_numbers_are_kept() {
    const ROWS: usize = 128;
    let (release, blocks) = (Release::open(), blocks());
    let mut runner = runner();
    let mut noise = Noise(0x3c6);
    let mut faults = Faults::of(&mut runner, ROWS);
    let (mut found, mut values, mut small, mut least) = (0, 0, 0, u16::MAX);
    for (name, height, columns) in matrices().unwrap() {
        if name.ends_with("_exps.weight") {
            continue;
        }
        let bytes = tensor(&release, &blocks, &name);
        if bytes.len() == height * columns * 4 {
            // the routers, which the cards keep in FP32
            let mut words = bytes.as_chunks::<4>().0.iter();
            assert!(
                words.all(|word| !f32::from_le_bytes(*word).is_subnormal()),
                "{name}"
            );
            continue;
        }
        assert_eq!(bytes.len(), height * columns * 2, "{name}");
        let mut kept = bytes.as_chunks::<2>().0.to_vec();
        let mut places = Vec::new();
        for (at, half) in kept.iter_mut().enumerate() {
            let bits = u16::from_le_bytes(*half);
            if bits & 0x7f80 == 0 && bits & 0x7f != 0 {
                places.push((at, f64::from(f32::from_bits(u32::from(bits) << 16))));
                least = least.min(bits & 0x7f);
            } else {
                *half = [0; 2];
            }
        }
        if places.is_empty() {
            continue;
        }
        let pair = name.contains(".ffn_") && (name.contains("_up") || name.contains("_down"));
        assert!(pair, "{name} has {} of them", places.len());
        let mut held = runner.allocate_device(bytes.len() as u64 + 256).unwrap();
        held.write(0, kept.as_flattened()).unwrap();
        let some = (0..ROWS * columns).map(|_| {
            let size = (1 + noise.next() % 7) as f32;
            if noise.next().is_multiple_of(2) {
                size
            } else {
                -size
            }
        });
        let some = some.collect::<Vec<_>>();
        let mut tokens = runner
            .allocate_device((ROWS * columns * 4 + 256) as u64)
            .unwrap();
        tokens.write_f32(0, &some).unwrap();
        let mut sums = vec![0_f64; ROWS * height];
        for &(at, weight) in &places {
            let (line, column) = (at / columns, at % columns);
            for row in 0..ROWS {
                sums[row * height + line] += f64::from(some[row * columns + column]) * weight;
            }
        }
        let out = runner.allocate_device((ROWS * height * 4) as u64).unwrap();
        let matrix = ProductMatrix {
            rank: 0,
            rows: height,
            columns,
            weights: held.va(),
            map: 0,
            storage: storage(30),
            skipped: 0,
        };
        let from = Lines {
            first: tokens.va(),
            stride: columns,
        };
        let to = Lines {
            first: out.va(),
            stride: height,
        };
        let packet = grouped_rows(matrix, ROWS, from, to, false, faults.va());
        runner.submit(&[packet]).unwrap();
        let own = floats(&read_back(&mut runner, &out, ROWS * height * 4));
        assert_eq!(faults.take(), [0; 0], "{name}");
        for (at, (own, sum)) in own.iter().zip(&sums).enumerate() {
            let (row, line) = (at / height, at % height);
            assert!(
                f64::from(*own) == *sum,
                "{name}, row {row}, sum {line}: {own:e}, not {sum:e}"
            );
            small += usize::from(*sum != 0. && sum.abs() < f64::from(f32::MIN_POSITIVE));
        }
        println!(
            "{name}, {height} rows of {columns}: {} values",
            places.len()
        );
        (found, values) = (found + 1, values + places.len());
    }
    println!(
        "{values} values in {found} matrices, the smallest {least} x 2^-133, {small} sums below the normal numbers"
    );
    assert_eq!((found, values), (26, 150_445));
}

/// Of each file of the release the layer with the most experts in it, and the numbers of those. The fourth file has those of the
/// prediction head alone.
fn experts_of_every_file(release: &Release) -> Vec<(String, Vec<usize>)> {
    let routed = blocks().into_iter().filter_map(|block| block.1);
    let layers = routed.map(|layer| format!("layers.{layer}"));
    let layers = layers.chain(["mtp_layers.0".into()]).collect::<Vec<_>>();
    let files = (0..release.files.len()).map(|file| {
        let own = layers.iter().map(|layer| {
            let held = (0..NEMOCHONK_EXPERTS).filter(|expert| {
                ["w1", "w2"].iter().all(|part| {
                    let name = format!("{layer}.experts.{expert}.{part}.weight");
                    release
                        .tensors
                        .get(&name)
                        .is_some_and(|tensor| tensor.0 == file)
                })
            });
            (layer.clone(), held.collect::<Vec<_>>())
        });
        let most = own.max_by_key(|(_, experts)| experts.len()).unwrap();
        assert!(most.1.len() >= 128, "file {} has few experts", file + 1);
        most
    });
    files.collect()
}

/// Experts of every file of the release by rows of ordinary size and by rows below BF16's normal numbers, against the host's FP64 sums
/// of the stored digits and scales. A sum keeps to a bound over the rounded activations: eight roundings of a block by the unit and one a block
/// of its scale, each `2^-24` of the summed sizes. The unit's share is measured, not documented. Against the activations as they
/// were, a weight's size times `2^-8` of a value or `2^-134`, whichever is more, comes on top.
#[test]
#[ignore = "opens /dev/kfd, the R9700, and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn the_releases_experts_in_bf16_are_near_the_host() {
    const ROWS: usize = 80;
    let release = Release::open();
    let mut runner = runner();
    let mut noise = Noise(0x3c5);
    for (file, (layer, experts)) in experts_of_every_file(&release).into_iter().enumerate() {
        for (part, height, columns) in [
            ("w1", PAIR_WORDS, LATENT_WORDS),
            ("w2", LATENT_WORDS, PAIR_WORDS),
        ] {
            let (mut worst, mut lost, mut size_of, mut sums_of) = (0_f64, 0_f64, 0_f64, 0);
            for expert in [0, 1, 2, 3, 4].map(|at| experts[at * (experts.len() - 1) / 4]) {
                let bytes = release.expert(&format!("{layer}.experts.{expert}.{part}"));
                let mut tokens = noise.row(ROWS * columns, 3.);
                let small = 2_f32.powi(-64) * 2_f32.powi(-64);
                tokens[70 * columns..]
                    .iter_mut()
                    .for_each(|value| *value *= small);
                let matrix = Stored { columns, bytes };
                let (sums, noted) = expert_answers(&mut runner, &matrix, &tokens, false);
                assert_eq!(noted, [0; 0]);
                let rounded = nearest_halves(&tokens);
                let blocks = columns / 32;
                for row in 0..ROWS {
                    let [token, own] =
                        [&tokens, &rounded].map(|all| &all[row * columns..][..columns]);
                    for line in (row % 29..height).step_by(29) {
                        let (mut sum, mut size, mut exact, mut most) = (0_f64, 0_f64, 0_f64, 0_f64);
                        for block in 0..blocks {
                            let stored = &matrix.bytes[(line * blocks + block) * BLOCK..][..BLOCK];
                            let scale = 2_f64.powi(i32::from(stored[0]) - 127);
                            for at in 0..32 {
                                let code = stored[1 + at % 16] >> (at / 16 * 4) & 15;
                                let weight = f64::from(digit(code)) * scale;
                                let at = block * 32 + at;
                                let part = f64::from(own[at]) * weight;
                                (sum, size) = (sum + part, size + part.abs());
                                let value = f64::from(token[at]);
                                exact += value * weight;
                                most += weight.abs()
                                    * (value.abs() * 2_f64.powi(-8)).max(2_f64.powi(-134));
                            }
                        }
                        let card = f64::from(sums[row * height + line]);
                        let last = blocks as f64 * 2_f64.powi(-150);
                        let bound = (8 + blocks) as f64 * 2_f64.powi(-24) * size + last;
                        let error = (card - sum).abs();
                        assert!(
                            error <= bound,
                            "{part} of {expert}, row {row}, sum {line}: {card:e}, {sum:e}"
                        );
                        assert!(
                            (card - exact).abs() <= bound + most,
                            "{part} of {expert}, row {row}, sum {line}: {card:e}, {exact:e}"
                        );
                        if row < 70 {
                            worst = worst.max(error / size);
                            lost += (card - exact).powi(2);
                            size_of += exact.powi(2);
                        }
                        sums_of += 1;
                    }
                }
            }
            println!(
                "file {}, {layer}, {part}: {sums_of} sums, at most {:.2} x 2^-24 of the summed sizes from the host, {:.2e} of the sums lost with the activations' rounding",
                file + 1,
                worst * 2_f64.powi(24),
                (lost / size_of).sqrt()
            );
        }
    }
}

/// The times of a layer's experts from every file of the release, over some rows each: exact and in BF16 in turns, over the same values at the same
/// steps. The down product in BF16 reads what the up product leaves, half as many bytes a value.
#[test]
#[ignore = "a rate: opens /dev/kfd, the R9700, and needs the original safetensors of NemoChonk-Nano-95B-A7B-Preview"]
fn expert_rates_of_the_release() {
    const ROUNDS: usize = 12;
    let release = Release::open();
    let mut runner = runner();
    let mut noise = Noise(0x3c);
    let mut table = runner.allocate_device(4 << 20).unwrap();
    let parts = [
        ("w1", PAIR_WORDS, LATENT_WORDS, true),
        ("w2", LATENT_WORDS, PAIR_WORDS, false),
    ];
    let files = experts_of_every_file(&release).into_iter().enumerate();
    for ((file, (layer, experts)), (part, height, columns, activated)) in
        files.flat_map(|of| parts.map(|part| (of.clone(), part)))
    {
        let bytes = PAIR_WORDS * LATENT_WORDS / 32 * BLOCK;
        let mut held = runner.allocate_device((128 * bytes) as u64).unwrap();
        for (at, expert) in experts.into_iter().take(128).enumerate() {
            let name = format!("{layer}.experts.{expert}.{part}");
            held.write(at * bytes, &release.expert(&name)).unwrap();
        }
        let mut tokens = runner.allocate_device((2560 * columns * 4) as u64).unwrap();
        let some = noise.row(2560 * columns, 3.);
        tokens.write_f32(0, &some).unwrap();
        // the same rows in BF16, each expert's from a token tile on
        let mut halves = runner.allocate_device((4096 * columns * 2) as u64).unwrap();
        let some = nearest_halves(&some)
            .into_iter()
            .flat_map(|v| v.to_le_bytes()[2..].to_vec());
        let some = some.collect::<Vec<_>>();
        halves.write(0, &some).unwrap();
        halves
            .write(some.len(), &some[..1536 * columns * 2])
            .unwrap();
        let faults = Faults::of(&mut runner, 2560);
        let out = runner.allocate_device((4096 * height * 4) as u64).unwrap();
        for (experts, rows) in [
            (128, 1),
            (128, 8),
            (128, 16),
            (128, 20),
            (64, 40),
            (32, 80),
            (8, 320),
        ] {
            let list = (0..experts * rows).map(|at| Product {
                matrix: ProductMatrix {
                    rank: 0,
                    rows: height,
                    columns,
                    weights: held.va() + (at / rows * bytes) as u64,
                    map: 0,
                    storage: storage(39),
                    skipped: 0,
                },
                input: tokens.va() + (at * columns * 4) as u64,
                output: out.va() + (at * height * 4) as u64,
            });
            let mut sheet = Sheet::at(table.va());
            let list = list.collect::<Vec<_>>();
            let exact = products(&mut sheet, &list, activated).unwrap().unwrap();
            table.write(0, &sheet.bytes()).unwrap();
            let own = (0..experts).map(|expert| (expert * bytes, rows));
            let left = height * (if activated { 2 } else { 4 });
            let words = expert_records(&own.collect::<Vec<_>>(), left);
            let count = words.len() / 8;
            let words = words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>();
            table.write(2 << 20, &words).unwrap();
            // the slots behind an expert's last row name none
            let slots = (0..experts).flat_map(|expert| {
                let own = (0..rows.next_multiple_of(16))
                    .map(move |row| (expert * rows + row, row < rows));
                own.map(|(row, live)| if live { row as u32 } else { u32::MAX })
            });
            let slots = slots.flat_map(u32::to_le_bytes).collect::<Vec<_>>();
            table.write(3 << 20, &slots).unwrap();
            let (from, step) = match activated {
                true => (tokens.va(), columns * 4),
                false => (halves.va(), columns * 2),
            };
            let grouped = expert_rows(
                list[0].matrix,
                &ExpertRows {
                    records: (table.va() + (2 << 20), count),
                    from: (from, step),
                    to: (out.va(), left),
                    list: table.va() + (3 << 20),
                    faults: faults.va(),
                },
                activated,
            );
            let macs = (experts * rows * height * columns) as f64;
            // each side for fifty milliseconds a round, so that the card's clock is the one of work
            let mut times = [&exact, &grouped].map(|_| Vec::new());
            for _ in 0..ROUNDS {
                for (times, packet) in times.iter_mut().zip([&exact, &grouped]) {
                    let plan = vec![packet.clone(); 16];
                    let (mut took, mut launches) = (0., 0);
                    while took < 0.05 {
                        took += runner.submit(&plan).unwrap().as_secs_f64();
                        launches += plan.len();
                    }
                    times.push(took / launches as f64);
                }
            }
            for (what, mut times) in ["exact", "BF16"].into_iter().zip(times) {
                times.sort_by(f64::total_cmp);
                let middle = f64::midpoint(times[ROUNDS / 2 - 1], times[ROUNDS / 2]);
                println!(
                    "file {}, {layer}, {part}, {experts} experts by {rows} rows, {what}: {:.3} ms ({:.3} to {:.3}), {:.1} TMAC/s",
                    file + 1,
                    middle * 1e3,
                    times[0] * 1e3,
                    times[ROUNDS - 1] * 1e3,
                    macs / middle / 1e12
                );
            }
        }
    }
}
