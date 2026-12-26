// =============================================================================
// File: dense_shard_tests.rs
// Description: The dense group's K-quant cut against the residency rule and the CPU reference: a rank's pieces of a
//              Bielik-shaped arena put the whole tensors back exactly, its bytes are the rule's, its partial products
//              are the whole product's, and every shape the group does not run is refused by name.
// Example: cargo test -p tenta-backend-nvidia --lib tp::dense_shard
// =============================================================================

use super::*;
use crate::plugin::resident_weights::ResidentWeights;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{ExecutionManifest, ManifestTensorDescriptor};
use tenta_tensor_parallel::residency::ShapeFacts;

/// Row-major `Q4_K` (code 3, 144 bytes a 256-element step) and `Q6_K` (code 4, 210 bytes).
const Q4: (u32, u64) = (3, 144);
const Q6: (u32, u64) = (4, 210);

/// The figures of a dense model's tensors.
#[derive(Clone, Copy)]
struct Dims {
    hidden: u64,
    feed_forward: u64,
    query_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    vocabulary: u64,
    layers: u64,
}

/// Bielik 7B v3's layer (4,096 wide, an 11,264-wide feed-forward of 44 units, 32 query heads over 8 key heads of
/// 128), one layer and a short vocabulary so the arena stays small.
const BIELIK: Dims = Dims {
    hidden: 4_096,
    feed_forward: 11_264,
    query_heads: 32,
    kv_heads: 8,
    head_dim: 128,
    vocabulary: 256,
    layers: 1,
};

/// What fills a tensor's bytes: its name, its encoding and step bytes, and the bytes.
type Fill = dyn FnMut(&str, (u32, u64), &mut [u8]);

/// A deterministic generator (xorshift), eight bytes a turn.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn fill(&mut self, out: &mut [u8]) {
        for chunk in out.chunks_mut(8) {
            let word = self.next().to_le_bytes();
            chunk.copy_from_slice(&word[..chunk.len()]);
        }
    }
}

fn a_hash(schema: &str) -> ContentHash {
    ContentHash::new(SchemaId::of_source(schema).expect("a schema"), [7; 32])
}

/// A record of `length` bytes at `offset` of `span`: a K-quant matrix of `n` rows of `k` as ggml's rows, counting its
/// 32-row groups as the producer does, or an `f32` vector of `k` values (`n` zero).
fn record(
    name: &str,
    (code, step): (u32, u64),
    (k, n): (u64, u64),
    (span, offset): (u32, u64),
) -> ResidentMetadataSource {
    let (length, dimensions, rows, columns) = if n == 0 {
        (4 * k, vec![k], k, 1)
    } else {
        (n * (k / 256) * step, vec![k, n], n, k)
    };
    ResidentMetadataSource {
        name: name.to_owned(),
        source_artifact_hash: a_hash("gguf-artifact"),
        source_byte_offset: 0,
        source_byte_length: length,
        source_dimensions: dimensions,
        source_encoding: code,
        source_content_hash: a_hash("tentaforge-model-source"),
        destination_span: span,
        destination_offset: offset,
        destination_length: length,
        destination_rows: rows as u32,
        destination_columns: columns as u32,
        destination_groups: if n == 0 { 0 } else { n.div_ceil(32) as u32 },
        destination_encoding: code,
        destination_group_shift: 0,
        destination_row_padding: 0,
        destination_block_bytes: if n == 0 { 4 } else { step as u32 },
        destination_alignment: 256,
    }
}

/// A sealed dense model in host memory: its records sorted by name, its arena (the weights span, then the constants
/// span) and the spans.
struct Sealed {
    records: Vec<ResidentMetadataSource>,
    arena: Vec<u8>,
    weights: (u64, u64),
    constants: (u64, u64),
    dims: Dims,
}

impl Sealed {
    /// **A dense model of `dims`**: the embedding (`Q4_K`), each layer's projections in the manifest's order, the head
    /// (`Q6_K`), `gap` bytes after each tensor of the weights span, each matrix of the encoding `encoding` names for
    /// its role and filled by `fill` (its name, its encoding and its bytes); the norms `f32` constants.
    fn of(dims: Dims, encoding: impl Fn(&str) -> (u32, u64), gap: u64, fill: &mut Fill) -> Self {
        let Dims {
            hidden,
            feed_forward,
            query_heads,
            kv_heads,
            head_dim,
            vocabulary,
            layers,
        } = dims;
        let mut matrices = vec![("token_embd.weight".to_owned(), Q4, (hidden, vocabulary))];
        for layer in 0..layers {
            for (role, k, n) in [
                ("attn_q", hidden, query_heads * head_dim),
                ("attn_k", hidden, kv_heads * head_dim),
                ("attn_v", hidden, kv_heads * head_dim),
                ("attn_output", query_heads * head_dim, hidden),
                ("ffn_gate", hidden, feed_forward),
                ("ffn_up", hidden, feed_forward),
                ("ffn_down", feed_forward, hidden),
            ] {
                matrices.push((format!("blk.{layer}.{role}.weight"), encoding(role), (k, n)));
            }
        }
        matrices.push(("output.weight".to_owned(), Q6, (hidden, vocabulary)));
        let mut records = Vec::new();
        let mut at = 0;
        for (name, form, shape) in &matrices {
            let made = record(name, *form, *shape, (0, at));
            at += made.destination_length + gap;
            records.push(made);
        }
        let weights = (0, at);
        let mut norms = vec!["output_norm.weight".to_owned()];
        for layer in 0..layers {
            norms.push(format!("blk.{layer}.attn_norm.weight"));
            norms.push(format!("blk.{layer}.ffn_norm.weight"));
        }
        let mut constant = 0;
        for name in &norms {
            let made = record(name, (0, 4), (hidden, 0), (1, constant));
            constant += made.destination_length;
            records.push(made);
        }
        let constants = (weights.1, constant);
        let mut arena = vec![0_u8; (weights.1 + constant) as usize];
        for made in &records {
            let base = if made.destination_span == 0 {
                0
            } else {
                constants.0
            };
            let at = (base + made.destination_offset) as usize;
            let form = (
                made.destination_encoding,
                u64::from(made.destination_block_bytes),
            );
            fill(
                &made.name,
                form,
                &mut arena[at..at + made.destination_length as usize],
            );
        }
        records.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
        Self {
            records,
            arena,
            weights,
            constants,
            dims,
        }
    }

    /// **The manifest the host reads the model by** (the dense profile, schedule class 0): every record of the weights
    /// span as a tensor at its offset, of its dimensions and encoding.
    fn manifest(&self, schedule_class: u32) -> ExecutionManifest {
        let profile = tenta_execution_artifact::resident_profiles()
            .expect("the profiles")
            .iter()
            .find(|profile| profile.name == "amd-dense-native")
            .expect("the dense profile")
            .descriptor();
        ExecutionManifest {
            profile,
            model_snapshot_hash: a_hash("model-snapshot"),
            binding_schema_id: "decode-v1".to_owned(),
            binding_schema_version: 1,
            binding_schema_hash: a_hash("tentaforge-binding-schema"),
            schedule_class,
            schedule_hash: a_hash("tentaforge-execution-schedule"),
            spans: Vec::new(),
            tensors: self
                .records
                .iter()
                .filter(|made| made.destination_span == 0)
                .map(|made| ManifestTensorDescriptor {
                    role: 0,
                    name: made.name.clone(),
                    dimensions: made.source_dimensions.clone(),
                    encoding: made.destination_encoding,
                    span: 0,
                    offset: made.destination_offset,
                    length: made.destination_length,
                    alignment: 256,
                    chunks: Vec::new(),
                    hash: a_hash("tentaforge-model-tensor"),
                    provenance: String::new(),
                })
                .collect(),
            sections: Vec::new(),
            regions: Vec::new(),
        }
    }

    /// The shape figures the residency rule reads.
    fn facts(&self) -> ShapeFacts {
        ShapeFacts {
            engine: ShardEngine::Dense,
            layers: self.dims.layers as usize,
            query_heads: self.dims.query_heads as usize,
            kv_heads: self.dims.kv_heads as usize,
            head_dim: self.dims.head_dim as usize,
            recurrence: None,
            layer_kinds: None,
        }
    }

    /// The residency rule's model of the manifest.
    fn model(&self) -> ShardModel {
        ShardModel::of_manifest(&self.manifest(0), &self.facts()).expect("a dense model")
    }

    /// The whole model's one-card source.
    fn whole(&self) -> ResidentWeights<'_, Vec<u8>> {
        ResidentWeights::over(&self.arena, &self.records, self.weights, self.constants)
    }

    /// Reads `out.len()` bytes at `at` of the weights span.
    fn reader(&self) -> impl Fn(u64, &mut [u8]) -> R<()> + '_ {
        move |at, out| {
            let start = (self.weights.0 + at) as usize;
            out.copy_from_slice(&self.arena[start..start + out.len()]);
            Ok(())
        }
    }

    /// The names of the weights span's tensors.
    fn weight_names(&self) -> Vec<String> {
        self.records
            .iter()
            .filter(|made| made.destination_span == 0)
            .map(|made| made.name.clone())
            .collect()
    }
}

/// Q4_K_M's layout: `attn_v` and `ffn_down` `Q6_K`, every other projection `Q4_K`.
fn q4_k_m(role: &str) -> (u32, u64) {
    if matches!(role, "attn_v" | "ffn_down") {
        Q6
    } else {
        Q4
    }
}

/// Every byte noise: the cut moves bytes and reads none.
fn noise(seed: u64) -> impl FnMut(&str, (u32, u64), &mut [u8]) {
    let mut noise = Noise(seed | 1);
    move |_, _, out| noise.fill(out)
}

/// **Every rank's piece of every tensor**, read through [`DenseShardSource`], and each rank's held bytes.
fn pieces(sealed: &Sealed, model: &ShardModel, ranks: usize) -> (Vec<Vec<KQuantWeight>>, Vec<u64>) {
    let names = sealed.weight_names();
    let read = sealed.reader();
    let mut all = Vec::new();
    let mut held = Vec::new();
    for rank in 0..ranks {
        let cut = DenseCut::of(model, rank, ranks).expect("the rank's cut");
        let mut whole = sealed.whole();
        let mut source = DenseShardSource {
            inner: &mut whole,
            records: &sealed.records,
            read: &read,
            cut: &cut,
            held: Vec::new(),
        };
        let mut mine = Vec::new();
        for name in &names {
            let dims = source.dims(name).expect("the piece's shape");
            let piece = source.kquant(name).expect("the piece");
            assert_eq!(
                dims,
                (piece.k, piece.n),
                "{name}: dims answer the piece read"
            );
            mine.push(piece);
        }
        for name in ["output_norm.weight", "blk.0.attn_norm.weight"] {
            assert_eq!(
                source.f32s(name).expect("a norm"),
                sealed.whole().f32s(name).expect("a norm"),
                "{name} whole"
            );
        }
        held.push(
            source
                .hold_to_residency()
                .expect("the rank holds its share"),
        );
        all.push(mine);
    }
    (all, held)
}

/// **A pair's and four ranks' pieces of a Bielik-shaped layer put every tensor back exactly** (Q4_K_M and an all-`Q4_K`
/// file): a row share's pieces, end to end, are the whole tensor's rows; a contraction share's pieces, row by row, are
/// the whole row; a whole tensor is the same bytes on every rank. Written out: a pair's rank holds 5,632 rows of
/// `ffn_gate` and `ffn_up`, 4,096 rows of 5,632 of `ffn_down`, 2,048 rows of `attn_q`, 512 of `attn_k` and `attn_v`
/// and `attn_output` whole; four ranks 2,816 rows, 2,816 columns, 1,024, 256 and 1,024 columns of `attn_output`.
/// Each rank's bytes are `ShardModel::rank_weight_bytes`, and with 512 bytes after each tensor that figure less the
/// bytes between them.
///
/// **Mutation caught:** runs packed out of order, a contraction piece read as rows (the shape not the rule's), a
/// rank's runs swapped with another's, the embedding cut, or a tensor read whole where the rule splits it.
#[test]
fn ranks_pieces_put_every_tensor_back_exactly() {
    for (encoding, gap) in [
        (q4_k_m as fn(&str) -> (u32, u64), 0_u64),
        (|_: &str| Q4, 512),
    ] {
        let sealed = Sealed::of(BIELIK, encoding, gap, &mut noise(0x5eed));
        let model = sealed.model();
        let names = sealed.weight_names();
        for (ranks, rows, kv_rows, output_k) in
            [(2_usize, 5_632, 512, 4_096), (4, 2_816, 256, 1_024)]
        {
            let (all, held) = pieces(&sealed, &model, ranks);
            for (index, name) in names.iter().enumerate() {
                let whole = sealed.whole().kquant(name).expect("the whole tensor");
                let parts: Vec<&KQuantWeight> = all.iter().map(|rank| &rank[index]).collect();
                let shapes: Vec<(u32, u32)> = parts.iter().map(|part| (part.k, part.n)).collect();
                let expected = match name.rsplit('.').nth(1).expect("a role") {
                    "ffn_gate" | "ffn_up" => (4_096, rows),
                    "ffn_down" => (rows, 4_096),
                    "attn_q" => (4_096, kv_rows * 4),
                    "attn_k" | "attn_v" => (4_096, kv_rows),
                    "attn_output" => (output_k, 4_096),
                    _ => (whole.k, whole.n),
                };
                assert!(
                    shapes.iter().all(|shape| *shape == expected),
                    "{name} over {ranks}: {shapes:?}"
                );
                let row_share = parts.iter().all(|part| part.k == whole.k) && expected.1 < whole.n;
                let column_share =
                    parts.iter().all(|part| part.n == whole.n) && expected.0 < whole.k;
                let rebuilt: Vec<u8> = if row_share {
                    parts
                        .iter()
                        .flat_map(|part| part.raw.iter().copied())
                        .collect()
                } else if column_share {
                    let rows = whole.n as usize;
                    (0..rows)
                        .flat_map(|row| {
                            parts.iter().flat_map(move |part| {
                                let bytes = part.raw.len() / rows;
                                part.raw[row * bytes..(row + 1) * bytes].iter().copied()
                            })
                        })
                        .collect()
                } else {
                    assert!(
                        parts.iter().all(|part| part.raw == whole.raw),
                        "{name} whole on every rank"
                    );
                    whole.raw.clone()
                };
                assert!(rebuilt == whole.raw, "{name} over {ranks} put back");
            }
            for (rank, bytes) in held.iter().enumerate() {
                // the bytes after the last tensor lie past the arena the rule reads
                let between = gap * (names.len() as u64 - 1);
                assert_eq!(
                    *bytes + between,
                    model
                        .rank_weight_bytes(rank, ranks, AttentionCut::Split)
                        .expect("the rule's bytes"),
                    "rank {rank} of {ranks}"
                );
            }
        }
    }
}

/// A `Q4_K` block's `d` and `dmin`, or a `Q6_K` block's `d`, set to a finite half in [2^-9, 2^-6): noise elsewhere, so
/// the CPU reference decodes every block to finite weights.
fn finite_blocks(seed: u64) -> impl FnMut(&str, (u32, u64), &mut [u8]) {
    let mut noise = Noise(seed | 1);
    let half = |noise: &mut Noise| (0x1800 + (noise.next() % 0x0c00) as u16).to_le_bytes();
    move |_, (code, step), out| {
        noise.fill(out);
        for block in out.chunks_exact_mut(step as usize) {
            match code {
                3 => {
                    block[0..2].copy_from_slice(&half(&mut noise));
                    block[2..4].copy_from_slice(&half(&mut noise));
                }
                4 => block[208..210].copy_from_slice(&half(&mut noise)),
                // an `f32` constant: a finite value near one
                _ => block
                    .copy_from_slice(&(1.0_f32 + (noise.next() % 64) as f32 / 256.0).to_le_bytes()),
            }
        }
    }
}

/// **A rank's pieces compute the whole product's share on the CPU reference** (`tenta_reference::q4_k_row_dot`,
/// `q6_k_row_dot`): over a small dense layer (256 wide, a feed-forward of two 256-row units, 8 query heads over 2 key
/// heads of 128) on a pair, the ranks' `ffn_gate` rows (`Q4_K`) against an input are the whole product's rows bit for
/// bit, and each rank's `ffn_down` partial (`Q6_K`, its 256 columns) is bit for bit the whole row's product with the
/// input zero outside the rank's columns; the partials' sum is the whole product within the reference's rounding (it
/// sums in one order, so the exchange's numerics are the card tests').
///
/// **Mutation caught:** a contraction piece's columns taken from the wrong rank or out of order, or a row share's rows
/// shifted.
#[test]
fn ranks_pieces_compute_the_whole_products_share_on_the_reference() {
    use tenta_quant::{
        BlockDecodeBudget, BlockDecodeLimits, NumericRegistry, RegisteredSemanticRef,
        standard_alias,
    };
    let dims = Dims {
        hidden: 256,
        feed_forward: 512,
        query_heads: 8,
        kv_heads: 2,
        head_dim: 128,
        vocabulary: 32,
        layers: 1,
    };
    let sealed = Sealed::of(
        dims,
        |role| if role == "ffn_down" { Q6 } else { Q4 },
        0,
        &mut finite_blocks(0x0dd5),
    );
    let model = sealed.model();
    let registry = NumericRegistry::with_standard_formats().expect("the registry");
    let storage = |name| {
        RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, name).expect("an alias"))
                .expect("a format"),
        )
        .expect("a semantic")
    };
    let (q4, q6) = (storage("gguf-q4-k"), storage("gguf-q6-k"));
    let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
        blocks: u64::MAX,
        input_bytes: u64::MAX,
        output_elements: u64::MAX,
    });
    let mut noise = Noise(0x1234_5677);
    let mut values = |count: usize| -> Vec<f32> {
        (0..count)
            .map(|_| (noise.next() % 2_001) as f32 / 1_000.0 - 1.0)
            .collect()
    };
    // the hidden row the gate reads and the activated row the down projection reads
    let (input, activated) = (values(256), values(512));
    let names = sealed.weight_names();
    let at = |name: &str| names.iter().position(|n| n == name).expect("a tensor");
    let (all, _) = pieces(&sealed, &model, 2);
    let mut whole_source = sealed.whole();
    let rows_of = |weight: &KQuantWeight| {
        let bytes = weight.raw.len() / weight.n as usize;
        weight
            .raw
            .chunks_exact(bytes)
            .map(<[u8]>::to_vec)
            .collect::<Vec<_>>()
    };

    let gate = whole_source
        .kquant("blk.0.ffn_gate.weight")
        .expect("the gate");
    let whole: Vec<u32> = rows_of(&gate)
        .iter()
        .map(|row| {
            tenta_reference::q4_k_row_dot(&registry, &q4, &mut budget, row, &input)
                .expect("a dot")
                .to_bits()
        })
        .collect();
    let joined: Vec<u32> = all
        .iter()
        .flat_map(|rank| rows_of(&rank[at("blk.0.ffn_gate.weight")]))
        .map(|row| {
            tenta_reference::q4_k_row_dot(&registry, &q4, &mut budget, &row, &input)
                .expect("a dot")
                .to_bits()
        })
        .collect();
    assert_eq!(joined, whole, "the gate's rows are the whole product's");

    let down = whole_source
        .kquant("blk.0.ffn_down.weight")
        .expect("the down projection");
    let mut sums = vec![0.0_f32; 256];
    for (rank, columns) in [(0_usize, 0..256), (1, 256..512)] {
        let piece = &all[rank][at("blk.0.ffn_down.weight")];
        assert_eq!((piece.k, piece.n), (256, 256));
        let masked: Vec<f32> = (0..512)
            .map(|i| {
                if columns.contains(&i) {
                    activated[i]
                } else {
                    0.0
                }
            })
            .collect();
        for (row, (mine, whole_row)) in rows_of(piece).iter().zip(rows_of(&down)).enumerate() {
            let partial = tenta_reference::q6_k_row_dot(
                &registry,
                &q6,
                &mut budget,
                mine,
                &activated[columns.clone()],
            )
            .expect("a partial");
            let reference =
                tenta_reference::q6_k_row_dot(&registry, &q6, &mut budget, &whole_row, &masked)
                    .expect("the masked row");
            assert_eq!(partial, reference, "rank {rank} row {row}");
            sums[row] += partial;
        }
    }
    for (row, whole_row) in rows_of(&down).iter().enumerate() {
        let whole =
            tenta_reference::q6_k_row_dot(&registry, &q6, &mut budget, whole_row, &activated)
                .expect("a dot");
        assert!(
            (sums[row] - whole).abs() <= 1e-4 * (1.0 + whole.abs()),
            "row {row}: {} against {whole}",
            sums[row]
        );
    }
}

/// **What the dense group does not run is refused by name**: a pair over Llama 7B's 43 feed-forward units (three cards
/// take them), a feed-forward that is not whole 256-row units, an attention the rule keeps whole (Qwen2.5 7B's 28 query
/// heads over 4 key heads, seven a key head), a model of the hybrid engine, a split tensor stored interleaved, and a
/// rank that read another share than its own.
///
/// **Mutation caught:** a refusal that names no reason, an odd pair cut anyway, the attention kept whole silently, or a
/// held range never compared.
#[test]
fn what_the_dense_group_does_not_run_is_refused_by_name() {
    let small = Dims {
        hidden: 4_096,
        feed_forward: 11_008,
        query_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        vocabulary: 32,
        layers: 1,
    };
    let llama = Sealed::of(small, |_| Q4, 0, &mut |_, _, _| {});
    let model = llama.model();
    let why = DenseCut::of(&model, 0, 2)
        .err()
        .expect("an odd pair is refused")
        .0;
    assert!(
        why.contains("cannot cut this model over 2 cards") && why.contains("43 contraction blocks"),
        "{why}"
    );
    assert!(
        DenseCut::of(&model, 2, 3).is_ok(),
        "three cards take 14, 14 and 15 units"
    );

    let mut manifest = llama.manifest(0);
    for tensor in &mut manifest.tensors {
        if tensor.name.ends_with("ffn_gate.weight") || tensor.name.ends_with("ffn_up.weight") {
            tensor.dimensions[1] = 11_136;
        }
        if tensor.name.ends_with("ffn_down.weight") {
            tensor.dimensions[0] = 11_136;
        }
    }
    let partial = ShardModel::of_manifest(&manifest, &llama.facts()).expect("the model");
    let why = DenseCut::of(&partial, 0, 4)
        .err()
        .expect("a partial unit is refused")
        .0;
    assert!(
        why.contains("cannot cut this model over 4 cards") && why.contains("11136"),
        "{why}"
    );

    let qwen = ShapeFacts {
        query_heads: 28,
        kv_heads: 4,
        ..llama.facts()
    };
    let whole = ShardModel::of_manifest(&llama.manifest(0), &qwen).expect("the model");
    let why = DenseCut::of(&whole, 0, 2)
        .err()
        .expect("a whole attention is refused")
        .0;
    assert!(
        why.contains("stays whole (shape-has-no-split-program)")
            && why.contains("28 query heads over 4"),
        "{why}"
    );

    let hybrid = ShardModel::of_manifest(&llama.manifest(1), &llama.facts()).expect("the model");
    let why = DenseCut::of(&hybrid, 0, 2)
        .err()
        .expect("a hybrid model is refused")
        .0;
    assert!(why.contains("hybrid engine"), "{why}");

    let sealed = Sealed::of(BIELIK, q4_k_m, 0, &mut |_, _, _| {});
    let model = sealed.model();
    let cut = DenseCut::of(&model, 1, 2).expect("the cut");
    let read = sealed.reader();
    let mut interleaved = sealed.records.clone();
    let gate = interleaved
        .iter_mut()
        .find(|made| made.name == "blk.0.ffn_gate.weight")
        .expect("the gate");
    (gate.destination_encoding, gate.destination_group_shift) = (7, 5);
    let mut whole = sealed.whole();
    let mut source = DenseShardSource {
        inner: &mut whole,
        records: &interleaved,
        read: &read,
        cut: &cut,
        held: Vec::new(),
    };
    let why = source
        .dims("blk.0.ffn_gate.weight")
        .expect_err("an interleaved piece is refused")
        .0;
    assert!(
        why.contains("ggml's rows") && why.contains("encoding 7"),
        "{why}"
    );
    // a tensor the cut keeps whole is the inner source's to answer
    assert!(source.dims("token_embd.weight").is_ok());

    // rank 1's cut over what rank 0 read, and over a read that left a tensor out
    let rank0 = DenseCut::of(&model, 0, 2).expect("the cut");
    let mut whole = sealed.whole();
    let mut first = DenseShardSource {
        inner: &mut whole,
        records: &sealed.records,
        read: &read,
        cut: &rank0,
        held: Vec::new(),
    };
    for name in sealed.weight_names() {
        first.kquant(&name).expect("a piece");
    }
    let base: Vec<(u64, u64)> = sealed
        .records
        .iter()
        .filter(|made| made.destination_span == 0)
        .map(|made| {
            (
                made.destination_offset,
                made.destination_offset + made.destination_length,
            )
        })
        .collect();
    assert!(rank0.hold_to_residency(&base, &first.held).is_ok());
    let why = cut
        .hold_to_residency(&base, &first.held)
        .expect_err("another rank's share")
        .0;
    assert!(
        why.contains("rank 1 of 2") && why.contains("not its share"),
        "{why}"
    );
    let mut short = first.held.clone();
    short.pop();
    let why = rank0
        .hold_to_residency(&base, &short)
        .expect_err("a tensor left out")
        .0;
    assert!(why.contains("not its share"), "{why}");
}

/// **A rank's shape is its pieces' of layer zero, and its bytes the rule's**: over a pair each rank holds half of the
/// query heads, of the key heads and of the feed-forward and reads `attn_output` whole (its attended columns gathered,
/// `Some` of the whole width); over four ranks a quarter of each and its own columns of `attn_output` (`None`). Each
/// rank's [`DenseCut::rank_weight_bytes`] is the bytes its pieces read with the bytes between the tensors (the figure
/// the group's placement answers and its seal holds the rank to). **Mutation caught:** the heads read off another
/// tensor, the whole width answered where the rank holds its columns, or the rank's bytes of another rank.
#[test]
fn a_ranks_shape_and_bytes_are_its_pieces() {
    let gap = 512;
    let sealed = Sealed::of(BIELIK, |_: &str| Q4, gap, &mut |_, _, _| {});
    let model = sealed.model();
    let whole = crate::dense::DenseShape {
        layers: 1,
        hidden: 4_096,
        q_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        rope_base: 1.0e4,
        eps: 1.0e-6,
        feed_forward: 11_264,
        vocabulary: 256,
    };
    let between = gap * (sealed.weight_names().len() as u64 - 1);
    for (ranks, gathered) in [(2_usize, Some(4_096)), (4, None)] {
        let (_, held) = pieces(&sealed, &model, ranks);
        for (rank, bytes) in held.iter().enumerate() {
            let cut = DenseCut::of(&model, rank, ranks).expect("the cut");
            let (own, whole_attention) = cut.rank_shape(&whole).expect("the rank's shape");
            let share = ranks as u32;
            assert_eq!(
                (own.q_heads, own.kv_heads, own.feed_forward),
                (32 / share, 8 / share, 11_264 / share),
                "rank {rank} of {ranks}"
            );
            assert_eq!(
                (own.hidden, own.head_dim, own.vocabulary),
                (4_096, 128, 256)
            );
            assert_eq!(whole_attention, gathered, "rank {rank} of {ranks}");
            assert_eq!(
                cut.rank_weight_bytes().expect("the rule's bytes"),
                *bytes + between,
                "rank {rank} of {ranks}"
            );
        }
    }
}

/// **A rank's weights are priced as its build uploads its pieces** ([`DenseCut::rank_weights_on_card`]): each of its
/// joined `attn_q`/`attn_k`/`attn_v` and `ffn_gate`/`ffn_up` runs, its `attn_output` and `ffn_down` an allocation of its
/// own at its piece's bytes rounded to the 2 MiB granule, the embedding, the head and the norms whole in one reservation
/// of small buffers rounded once. On a pair of the Bielik layer (every projection `Q4_K`, 16 steps a 4,096-wide row) a
/// rank's runs are 7,077,888 B (4 granules), 25,952,256 B (13), `attn_output` whole 9,437,184 B (5) and its `ffn_down`
/// columns 12,976,128 B (7); over four ranks 3,538,944 B (2), 12,976,128 B (7), its `attn_output` columns 2,359,296 B (2)
/// and 6,488,064 B (4); the small reservation 1,499,136 B (1). **Mutation caught:** a split tensor priced whole, or the
/// rule's packed bytes answered in place of the allocations.
#[test]
fn a_ranks_weights_are_priced_as_its_pieces_take_the_card() {
    let sealed = Sealed::of(BIELIK, |_: &str| Q4, 512, &mut |_, _, _| {});
    let model = sealed.model();
    let mut tensors = sealed.manifest(0).tensors;
    tensors.extend(
        sealed
            .records
            .iter()
            .filter(|made| made.destination_span == 1)
            .map(|made| ManifestTensorDescriptor {
                role: 0,
                name: made.name.clone(),
                dimensions: made.source_dimensions.clone(),
                encoding: made.destination_encoding,
                span: 1,
                offset: made.destination_offset,
                length: made.destination_length,
                alignment: 256,
                chunks: Vec::new(),
                hash: a_hash("tentaforge-model-tensor"),
                provenance: String::new(),
            }),
    );
    let granules = |count: u64| count * (2 << 20);
    for (ranks, held) in [
        (2_usize, granules(4 + 13 + 5 + 7 + 1)),
        (4, granules(2 + 7 + 2 + 4 + 1)),
    ] {
        for rank in 0..ranks {
            let cut = DenseCut::of(&model, rank, ranks).expect("the cut");
            assert_eq!(
                cut.rank_weights_on_card(crate::plugin::NVIDIA_DENSE_PROFILE_NAME, &tensors, false)
                    .expect("the rank's weights"),
                held,
                "rank {rank} of {ranks}"
            );
        }
    }
}
