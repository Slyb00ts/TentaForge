// =============================================================================
// File: nano_raw_tests.rs
// Description: A made Nano target whose trunk is stored in BF16: its price, its refusals and, on a card, the bits of its rows.
// Example: cargo test --release -p tenta-backend-nvidia --lib --features nvidia raw_tests -- --ignored
// =============================================================================

use super::operators::readable;
use super::*;
use tenta_core_types::SchemaId;
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, NEMOCHONK_BINDING_DIGEST,
    NEMOCHONK_BINDING_ID, NEMOCHONK_PROFILE_NAME, NEMOCHONK_RELEASE_ALIGNMENT, NanoFileRole,
    NanoRelease, NanoReleaseFile, NanoSourceSpan, NemoChonkMetadata, ResidentMetadata,
    ResidentProfile, TREE_CHUNK_BYTES, nemochonk_manifest, nemochonk_release_directory,
    nemochonk_resident_metadata, resident_profiles, source_tree_digest,
};
use tenta_model_formats::QuantizationType;

const Q8_0: u32 = QuantizationType::Q8_0.ggml_type();
const BF16: u32 = QuantizationType::Bf16.ggml_type();
const MXFP4: u32 = QuantizationType::Mxfp4.ggml_type();

/// A tensor of the made file.
#[derive(Clone)]
struct Made {
    name: String,
    dimensions: Vec<u64>,
    ggml: u32,
}

impl Made {
    fn values(&self) -> u64 {
        self.dimensions.iter().product()
    }

    /// Bytes of a unit of the encoding and the values it holds.
    fn unit(&self) -> [u64; 2] {
        match self.ggml {
            0 => [4, 1],
            BF16 => [2, 1],
            Q8_0 => [34, 32],
            MXFP4 => [17, 32],
            13 => [176, 256],
            23 => [136, 256],
            other => panic!("type {other}"),
        }
    }

    fn bytes(&self) -> u64 {
        let [bytes, values] = self.unit();
        self.values() / values * bytes
    }
}

/// The tensors of the published file, in the order of their names. The matrices of the trunk and both vocabulary matrices are of
/// type `trunk`, the experts in MXFP4 and the rest in FP32, but for the index's head weights, which the release has in BF16.
fn directory(trunk: u32) -> Vec<Made> {
    let mut made = Vec::new();
    let mut add = |name: String, dimensions: &[u64], ggml: u32| {
        let dimensions = dimensions.to_vec();
        made.push(Made {
            name,
            dimensions,
            ggml,
        });
    };
    for name in ["token_embd", "output"] {
        add(format!("{name}.weight"), &[3072, 262_144], trunk);
    }
    add("output_norm.weight".into(), &[3072], 0);
    add("hc_head_read.weight".into(), &[3], 0);
    for layer in every_layer() {
        let (sparse, branch) = branches(layer).unwrap();
        let mut own = |names: &str, dimensions: &[u64], ggml: u32| {
            for name in names.split_whitespace() {
                let end = if name.ends_with(".bias") {
                    ""
                } else {
                    ".weight"
                };
                add(format!("blk.{layer}.{name}{end}"), dimensions, ggml);
            }
        };
        own("attn_norm", &[3072], 0);
        own("hc_attn_mix", &[3, 3], 0);
        own("hc_attn_read hc_attn_write", &[3], 0);
        if sparse {
            own("attn_k attn_v", &[3072, 256], trunk);
            own("attn_q", &[3072, 4096], trunk);
            own("attn_output", &[4096, 3072], trunk);
            own("indexer.attn_k", &[3072, 128], trunk);
            own("indexer.attn_q_b", &[3072, 512], trunk);
            own("indexer.proj", &[3072, 4], BF16);
            own("indexer.k_norm.bias indexer.k_norm", &[128], 0);
            own("indexer.q_norm.bias indexer.q_norm", &[3072], 0);
        } else {
            own("attn_gate", &[3072, 1536], trunk);
            own("attn_k", &[3072, 9216], trunk);
            own("attn_v", &[3072, 4608], trunk);
            own("attn_q", &[3072, 3072], trunk);
            own("attn_output", &[1536, 3072], trunk);
            own("ssm_a ssm_dt.bias", &[24], 0);
            own("ssm_alpha", &[3072, 24], trunk);
            own("ssm_beta", &[3072, 72], trunk);
            own("ssm_conv1d", &[4, 16_896], 0);
            own("ssm_norm", &[1536], 0);
        }
        if branch == 0 {
            continue;
        }
        own("hc_ffn_mix", &[3, 3], 0);
        own("hc_ffn_read hc_ffn_write", &[3], 0);
        own("ffn_norm", &[3072], 0);
        if branch == 1 {
            own("ffn_up", &[3072, 12_288], trunk);
            own("ffn_down", &[12_288, 3072], trunk);
            continue;
        }
        own("hc_moe_read", &[3], 0);
        own("exp_probs_b.bias", &[512], 0);
        own("ffn_down_exps", &[4096, 768, 512], MXFP4);
        own("ffn_up_exps", &[768, 4096, 512], MXFP4);
        own("ffn_down_shexp", &[4096, 3072], trunk);
        own("ffn_up_shexp", &[3072, 4096], trunk);
        own("ffn_gate_inp", &[3072, 512], 0);
        own("ffn_latent_down", &[3072, 768], trunk);
        own("ffn_latent_up", &[768, 3072], trunk);
        own("ffn_pre_exp_norm", &[3072], 0);
        own("ffn_routed_norm", &[768], 0);
    }
    made.sort_by(|a, b| a.name.cmp(&b.name));
    made
}

fn hash(domain: &str, version: u32, digest: [u8; 32]) -> ContentHash {
    ContentHash::new(SchemaId::new(domain, version).unwrap(), digest)
}

fn no_leaves(made: &[Made]) -> Vec<Vec<[u8; 32]>> {
    let leaves = made.iter().map(|tensor| {
        let count = tensor.bytes().div_ceil(TREE_CHUNK_BYTES);
        vec![[13; 32]; usize::try_from(count).unwrap()]
    });
    leaves.collect()
}

/// What a load of a made file needs: its metadata and the sealed manifest over the leaves of its tensors.
struct Sealed {
    resident: ResidentMetadata,
    metadata: Vec<u8>,
    source: AdmittedSourceDescriptor,
    binding: BindingSchemaExpectation,
    manifest: ExecutionManifest,
}

impl Sealed {
    fn of(made: &[Made], leaves: Vec<Vec<[u8; 32]>>) -> Self {
        let source = |end, _: &[_]| NemoChonkMetadata::Gguf(vec![(end, [6; 32])]);
        Self::from_source(made, leaves, source)
    }

    /// The same under the identity of the original release, which fixes the encoding of every tensor.
    fn of_release(made: &[Made], leaves: Vec<Vec<[u8; 32]>>) -> Self {
        Self::from_source(made, leaves, |end, spans| {
            let file = |(role, digest)| NanoReleaseFile {
                role,
                ordinal: 0,
                length: 5,
                digest: [digest; 32],
            };
            let files = [
                (NanoFileRole::Shard, 1),
                (NanoFileRole::Index, 2),
                (NanoFileRole::Parameters, 3),
                (NanoFileRole::Tokenizer, 4),
            ];
            let directory = nemochonk_release_directory(spans);
            let release = NanoRelease::of(end, files.map(file).to_vec(), directory);
            NemoChonkMetadata::Release(release.unwrap())
        })
    }

    fn from_source(
        made: &[Made],
        leaves: Vec<Vec<[u8; 32]>>,
        named: impl FnOnce(u64, &[NanoSourceSpan]) -> NemoChonkMetadata,
    ) -> Self {
        let mut end = 0;
        let spans = made.iter().zip(&leaves).map(|(tensor, leaves)| {
            let offset = end;
            end = (end + tensor.bytes()).next_multiple_of(NEMOCHONK_RELEASE_ALIGNMENT);
            NanoSourceSpan {
                name: tensor.name.clone(),
                dimensions: tensor.dimensions.clone(),
                offset,
                length: tensor.bytes(),
                ggml_type: tensor.ggml,
                digest: source_tree_digest(tensor.bytes(), leaves).unwrap(),
            }
        });
        let spans: Vec<_> = spans.collect();
        let named = named(end, &spans);
        let snapshot = hash("model-snapshot", 2, [1; 32]);
        let resident = nemochonk_resident_metadata(snapshot, named, spans).unwrap();
        let source = resident.nemochonk.as_ref().unwrap().identity().unwrap();
        let binding = BindingSchemaExpectation {
            id: NEMOCHONK_BINDING_ID.into(),
            version: 1,
            hash: hash("binding-schema", 1, NEMOCHONK_BINDING_DIGEST),
        };
        let context = context(&resident, &source, &binding, None);
        let metadata = resident.encode(&context).unwrap();
        let manifest = nemochonk_manifest(&resident, &metadata, &context, leaves).unwrap();
        Self {
            manifest: ExecutionManifest::decode(&manifest.encode().unwrap()).unwrap(),
            resident,
            metadata,
            source,
            binding,
        }
    }

    /// A manifest whose leaves say nothing about any bytes, for what only reads shapes and types.
    fn blank(made: &[Made]) -> Self {
        Self::of(made, no_leaves(made))
    }

    fn context(&self) -> ResidentMetadataContext<'_> {
        context(
            &self.resident,
            &self.source,
            &self.binding,
            Some(&self.manifest),
        )
    }
}

fn context<'a>(
    resident: &'a ResidentMetadata,
    source: &'a AdmittedSourceDescriptor,
    binding: &'a BindingSchemaExpectation,
    manifest: Option<&'a ExecutionManifest>,
) -> ResidentMetadataContext<'a> {
    let named = |profile: &&ResidentProfile| profile.name == NEMOCHONK_PROFILE_NAME;
    ResidentMetadataContext {
        profile: resident_profiles().unwrap().iter().find(named).unwrap(),
        manifest,
        admitted_source: source,
        expected_model_snapshot: &resident.model_snapshot_hash,
        expected_binding_schema: binding,
    }
}

const COPIES: NanoCopies = NanoCopies {
    turned: true,
    spans: true,
};

/// A BF16 trunk pays for its own bytes and for nothing that is made of a `Q8_0` matrix, under a plan that asks for every copy as
/// under one that asks for none, and the price holds to the byte.
#[test]
fn a_raw_trunk_pays_for_its_own_bytes_and_no_copy() {
    let whole = |trunk, copies, coded_prompt| {
        let made = directory(trunk);
        let sealed = Sealed::blank(&made);
        let plan = NanoSeatPlan {
            coded_prompt,
            copies,
            ..tests::seat(4096)
        };
        let open = plan.required_bytes(&sealed.manifest, &[u64::MAX], u64::MAX);
        let (device, host) = open.unwrap();
        let again = |device: u64, host| plan.required_bytes(&sealed.manifest, &[device], host);
        assert_eq!(again(device[0], host).unwrap(), (device.clone(), host));
        assert!(again(device[0] - 1, host).is_err() && again(device[0], host - 1).is_err());
        let arena = plan.weight_bytes(&sealed.manifest, &[u64::MAX]).unwrap()[0];
        // The arena has the file's bytes, each matrix on 256 of them, the vectors and the metadata.
        let own: u64 = made.iter().map(Made::bytes).sum();
        let slack = 256 * made.len() as u64 + sealed.metadata.len() as u64 + 4096;
        assert!((own..own + slack).contains(&arena), "{arena} for {own}");
        (device[0], host, arena)
    };
    let granule = |bytes: u64| bytes.next_multiple_of(crate::driver::CLASS_GRANULE);
    for coded in [false, true] {
        let raw = whole(BF16, COPIES, coded);
        assert_eq!(raw, whole(BF16, NanoCopies::default(), coded));
        let blocks = whole(Q8_0, NanoCopies::default(), coded);
        assert_eq!(raw.0 - blocks.0, granule(raw.2) - granule(blocks.2));
        assert_eq!(raw.1, blocks.1);
        assert!(whole(Q8_0, COPIES, coded).0 > blocks.0);
    }
}

/// The manifest of the made file with a trunk of that type.
pub(crate) fn made_manifest(trunk: u32) -> ExecutionManifest {
    Sealed::blank(&directory(trunk)).manifest
}

/// **Every registration is in the price, once and in the pages that it takes**, for the host that gives the memory and for
/// every card that maps it: two regions of uploads for each block of a run, and the records with the last stage alone. Priced as
/// one piece the same bytes would owe a page of tables less beside a process that has registered nearly a span.
#[test]
fn every_registration_is_priced_once_and_by_its_pages() {
    let plan = |coded_prompt, slices, ends: &[usize]| NanoSeatPlan {
        coded_prompt,
        slices,
        ends: (!ends.is_empty()).then(|| ends.to_vec()),
        ..tests::seat(4096)
    };
    let stage = |rows: u64, slices: u64| {
        let faults = (64 * rows * slices).next_multiple_of(4096);
        vec![rows * 5120, slices << 18, slices << 18, faults]
    };
    let last = [8192, 12_288];
    let whole = |rows, slices| [stage(rows, slices), last.to_vec()].concat();
    assert_eq!(plan(false, 1, &[]).registered_pieces(), whole(256, 1));
    assert_eq!(plan(true, 1, &[]).registered_pieces(), whole(2048, 1));
    assert_eq!(plan(true, 4, &[]).registered_pieces(), whole(2048, 4));
    let span = [stage(256, 1), stage(256, 1), last.to_vec()].concat();
    assert_eq!(plan(false, 4, &[20, 40]).registered_pieces(), span);

    // beside the vectors, which every plan decodes alike, the host pays for these pieces and nothing else
    let manifest = made_manifest(BF16);
    let vectors = |plan: NanoSeatPlan| {
        let cards = vec![u64::MAX; plan.ends.as_ref().map_or(1, Vec::len)];
        let (_, host) = plan.required_bytes(&manifest, &cards, u64::MAX).unwrap();
        host - plan.registered_pieces().iter().sum::<u64>()
    };
    let own = vectors(plan(false, 1, &[]));
    assert_eq!(own, vectors(plan(true, 1, &[])));
    assert_eq!(own, vectors(plan(true, 4, &[])));
    assert_eq!(own, vectors(plan(false, 1, &[20, 40])));

    let tables = |pieces: Vec<u64>, beside| registration_table_bytes(Some((8, 6)), pieces, beside);
    for coded in [false, true] {
        let pieces = plan(coded, 1, &[]).registered_pieces();
        let together = vec![pieces.iter().sum::<u64>()];
        assert_eq!(tables(pieces.clone(), 0), 0);
        let beside = (1024 - 224 - 14) << 20;
        assert_eq!(tables(together, beside), 0);
        assert_eq!(tables(pieces, beside), 2 << 20);
    }
}

/// The types that a manifest admits and no program reads are refused by name while the target is priced, which comes before the
/// first allocation of a load.
#[test]
fn a_type_without_a_program_is_refused_with_the_price() {
    for ggml in [13, 23] {
        let mut made = directory(BF16);
        let table = made.iter_mut().find(|t| t.name == "token_embd.weight");
        table.unwrap().ggml = ggml;
        let sealed = Sealed::blank(&made);
        let refused = tests::seat(4096).required_bytes(&sealed.manifest, &[u64::MAX], u64::MAX);
        let refused = refused.unwrap_err().0;
        assert!(refused.contains("token_embd.weight in type"), "{refused}");
        assert!(refused.ends_with(&ggml.to_string()), "{refused}");
    }
    let reads = |name: &str, rows: u64, ggml_type: u32| {
        let shape = NanoRowGeometry {
            ggml_type,
            columns: 3072,
            rows,
            stride: 1,
        };
        readable(name, &shape).is_ok()
    };
    let of = |name: &str, rows: u64| -> Vec<u32> {
        (0..64).filter(|&ggml| reads(name, rows, ggml)).collect()
    };
    let matrix = [0, 8, 12, 13, 14, 23, 30];
    for name in [
        "output.weight",
        "blk.0.attn_q.weight",
        "blk.3.indexer.proj.weight",
    ] {
        assert_eq!(of(name, 4), matrix, "{name}");
    }
    assert_eq!(of("token_embd.weight", 4), [8, 12, 14, 30]);
    assert_eq!(
        of("blk.4.ffn_up_exps.weight", 4),
        [16, 17, 18, 19, 21, 22, 39]
    );
    assert_eq!(of("blk.0.ssm_conv1d.weight", 16_896), [0]);
    assert_eq!(of("blk.3.indexer.q_norm.weight", 1), [0]);
    for (name, rows) in [
        ("blk.0.attn_norm.weight", 1),
        ("blk.0.hc_attn_mix.weight", 3),
    ] {
        assert_eq!(of(name, rows), [0, 30], "{name}");
    }
}

/// The made target on a card. Its numbers fit `Q8_0` and BF16 alike, so that both files are one model, and the exact products
/// add in one order whatever the type: the rows of the one have the bits of the other's.
/// The manifest of the original release, over leaves that say nothing.
fn release_manifest() -> ExecutionManifest {
    let made = directory(BF16);
    Sealed::of_release(&made, no_leaves(&made)).manifest
}

const GB10: (u32, u32) = (12, 1);

/// **The BF16 plan covers what its decision names**: the five projections of a recurrent layer, the pairs, the latent pair and the
/// experts, and of the sparse layers' attention, the router, the rates and the vocabulary nothing.
#[test]
fn the_rounded_plan_covers_the_matrices_of_its_decision() {
    use super::bf16::{RoundedReader, reader};
    let manifest = release_manifest();
    let (mut matrices, mut banks) = (0, 0);
    for t in &manifest.tensors {
        let of = reader(&t.name);
        matrices += usize::from(matches!(of, Some(RoundedReader::Matrix(_))));
        banks += usize::from(matches!(of, Some(RoundedReader::Experts(_))));
        let layer = t
            .name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'));
        let sparse = layer.is_some_and(|(id, _)| branches(id.parse().unwrap()).unwrap().0);
        let exact = [
            "indexer",
            "ffn_gate_inp",
            "ssm_",
            "token_embd",
            "output.",
            "_norm",
            "hc_",
        ];
        if exact.iter().any(|part| t.name.contains(part)) && !t.name.contains("attn_output.")
            || sparse && t.name.contains(".attn_")
        {
            assert_eq!(of, None, "{}", t.name);
        }
    }
    assert_eq!((matrices, banks), (280, 56));
    for name in [
        "blk.40.attn_q.weight",
        "blk.0.attn_q.bias",
        "blk.0.attn_q",
        "attn_q.weight",
    ] {
        assert_eq!(reader(name), None, "{name}");
    }
}

/// **The price of the BF16 plan holds to the byte**, on the card and in the host's memory, and beside the exact plan's it has the
/// wider blocks, the rounded rows, the fault words in front of the scores and the experts' rounded activations.
#[test]
fn the_rounded_plan_is_priced_to_the_byte() {
    let manifest = release_manifest();
    let price =
        |limit, host| tests::seat(4096).required_bytes_rounded(&manifest, GB10, limit, host);
    let (device, host) = price(u64::MAX, u64::MAX).unwrap();
    assert_eq!(price(device, host).unwrap(), (device, host));
    assert!(price(device - 1, host).is_err() && price(device, host - 1).is_err());
    let exact = tests::seat(4096).required_bytes(&manifest, &[u64::MAX], u64::MAX);
    let (exact, exact_host) = exact.unwrap();
    // the products' and the experts' rooms, then the rows of the embedding and of the attention
    let granule = crate::driver::CLASS_GRANULE;
    let rooms = (200 - 24 + 113 - 28) * granule;
    let beside = device - exact[0] - rooms;
    assert!(
        beside <= 4 * granule && beside.is_multiple_of(granule),
        "{beside}"
    );
    let pinned = |pieces: Vec<u64>| pieces.iter().sum::<u64>();
    let own = pinned(tests::seat(4096).registered_pieces_rounded());
    assert_eq!(
        host - own,
        exact_host - pinned(tests::seat(4096).registered_pieces())
    );
    println!(
        "BF16 {device} and {host} bytes, exact {} and {exact_host}",
        exact[0]
    );
}

/// **A pass of several blocks is priced to the byte too**: the experts' and the slices' rooms, the wider room of the attention's
/// answers, and the uploads and fault words of every slice in the host's memory. The exact plan has one block whatever is asked.
#[test]
fn the_rounded_plan_prices_several_blocks_a_pass() {
    let manifest = release_manifest();
    let seat = |slices| NanoSeatPlan {
        slices,
        ..tests::seat(4096)
    };
    let price = |slices, (limit, host)| {
        let own = seat(slices).required_bytes_rounded(&manifest, GB10, limit, host);
        own.map(|(device, host)| {
            let pinned = seat(slices).registered_pieces_rounded().iter().sum::<u64>();
            (device, host, pinned)
        })
    };
    let open = (u64::MAX, u64::MAX);
    let (one, one_host, one_pinned) = price(1, open).unwrap();
    let granule = crate::driver::CLASS_GRANULE;
    for (slices, rooms) in [(4, 410 - 200 + 234 - 113), (8, 620 - 200 + 361 - 113)] {
        let (device, host, pinned) = price(slices, open).unwrap();
        price(slices, (device, host)).unwrap();
        assert!(price(slices, (device - 1, host)).is_err());
        assert!(price(slices, (device, host - 1)).is_err());
        // 128 rows share the room of the answers and not 16
        let answers = device - one - rooms * granule;
        assert!(answers.is_multiple_of(granule));
        assert!((50..64).contains(&(answers / granule)), "{answers}");
        assert!(pinned > one_pinned);
        assert_eq!(host - pinned, one_host - one_pinned);
        println!("{slices} blocks a pass: {device} and {host} bytes");
    }
    let exact = |slices| seat(slices).required_bytes(&manifest, &[u64::MAX], u64::MAX);
    assert_eq!(exact(1).unwrap(), exact(4).unwrap());
}

/// **A request that the BF16 plan does not cover is refused by name while it is priced**, which comes before the first allocation:
/// other weights, another card, a span, a pass of no block or too many and codes beside it.
#[test]
fn the_rounded_plan_refuses_what_it_does_not_cover() {
    let manifest = release_manifest();
    let refused = |manifest: &ExecutionManifest, target, seat: NanoSeatPlan| {
        let own = seat.required_bytes_rounded(manifest, target, u64::MAX, u64::MAX);
        own.unwrap_err().0
    };
    let seat = || tests::seat(4096);
    let why = refused(&made_manifest(BF16), GB10, seat());
    assert!(why.contains("original release"), "{why}");
    for target in [(8, 6), (8, 9)] {
        let why = refused(&manifest, target, seat());
        assert!(why.contains("one GB10"), "{why}");
    }
    let spans = NanoCopies {
        spans: true,
        ..NanoCopies::default()
    };
    for (seat, named) in [
        (
            NanoSeatPlan {
                ends: Some(vec![20, 40]),
                ..seat()
            },
            "one card",
        ),
        (
            NanoSeatPlan {
                ends: Some(vec![40]),
                ..seat()
            },
            "one card",
        ),
        (
            NanoSeatPlan {
                slices: 0,
                ..seat()
            },
            "one to eight blocks",
        ),
        (
            NanoSeatPlan {
                slices: 9,
                ..seat()
            },
            "one to eight blocks",
        ),
        (
            NanoSeatPlan {
                coded_prompt: true,
                ..seat()
            },
            "codes",
        ),
        (
            NanoSeatPlan {
                coded_turns: true,
                ..seat()
            },
            "codes",
        ),
        (
            NanoSeatPlan {
                copies: spans,
                ..seat()
            },
            "codes",
        ),
    ] {
        let why = refused(&manifest, GB10, seat);
        assert!(why.contains(named), "{why}");
    }
    // a matrix of the release that is not as its product reads it
    let at = |manifest: &ExecutionManifest, name: &str| {
        manifest
            .tensors
            .iter()
            .position(|t| t.name == name)
            .unwrap()
    };
    for name in [
        "blk.0.attn_gate.weight",
        "blk.20.ffn_up_exps.weight",
        "blk.20.ffn_latent_up.weight",
    ] {
        let mut other = manifest.clone();
        let own = at(&other, name);
        other.tensors.remove(own);
        assert!(refused(&other, GB10, seat()).contains(name));
        let mut other = manifest.clone();
        other.tensors[own].dimensions.swap(0, 1);
        assert!(refused(&other, GB10, seat()).contains(name));
    }
}

/// **A weight or a scale outside the domain ends the load with the chunk that has it**, wherever the chunk is cut, and values that no
/// rounded product reads are not asked.
#[test]
fn the_domain_is_asked_of_every_chunk() {
    let manifest = release_manifest();
    let domain = super::bf16::Bf16Domain::of(&manifest).unwrap();
    let tensor = |name: &str| manifest.tensors.iter().find(|t| t.name == name).unwrap();
    let words = |values: &[f32]| -> Vec<u8> {
        let halves = values.iter().map(|v| (v.to_bits() >> 16) as u16);
        halves.flat_map(u16::to_le_bytes).collect()
    };
    let asks = |t: &ManifestTensorDescriptor, at: u64, bytes: &[u8]| {
        domain.check(t.span, t.offset + at, bytes)
    };
    let gate = tensor("blk.0.attn_gate.weight");
    let small = f32::from_bits(1 << 16);
    asks(gate, 0, &words(&[63.75, -63.75, 0., -0., small])).unwrap();
    for value in [64., -64., 1e30, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        for (at, row) in [(0, 0), (4096, 2), (gate.length - 6, 1)] {
            let mut values = [0.5; 3];
            values[row] = value;
            let why = asks(gate, at, &words(&values)).unwrap_err().0;
            assert!(why.contains("blk.0.attn_gate.weight"), "{why}");
        }
    }
    asks(gate, 1, &[0; 4]).unwrap_err();
    // the experts bound the scales alone, the first byte of every seventeen
    for (name, most) in [
        ("blk.20.ffn_up_exps.weight", 178),
        ("blk.20.ffn_down_exps.weight", 232),
    ] {
        let bank = tensor(name);
        for first in [0, 1, 16, 17, 40] {
            let block = |scale: u8| -> Vec<u8> {
                let byte = |at: u64| if at.is_multiple_of(17) { scale } else { 255 };
                (first..first + 64).map(byte).collect()
            };
            asks(bank, first, &block(most)).unwrap();
            let why = asks(bank, first, &block(most + 1)).unwrap_err().0;
            assert!(why.contains(name), "{why}");
        }
        asks(bank, 1, &[255; 16]).unwrap();
    }
    // the exact products ask nothing of theirs
    let sparse = every_layer().find(|&id| branches(id).unwrap().0).unwrap();
    let wide = words(&[1e30, f32::NAN]);
    asks(tensor(&format!("blk.{sparse}.attn_q.weight")), 0, &wide).unwrap();
    asks(tensor("output.weight"), 0, &wide).unwrap();
    // a chunk over the end of one tensor and the start of the next
    let next = manifest.tensors.iter().filter(|t| t.span == gate.span);
    let next = next
        .filter(|t| t.offset > gate.offset)
        .min_by_key(|t| t.offset)
        .unwrap();
    assert!(super::bf16::reader(&next.name).is_some(), "{}", next.name);
    let end = next.offset - gate.offset;
    let mut both = vec![0; 64];
    asks(gate, end - 32, &both).unwrap();
    both[32..34].copy_from_slice(&words(&[64.]));
    assert!(
        asks(gate, end - 32, &both)
            .unwrap_err()
            .0
            .contains(&next.name)
    );
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[path = "nano_raw_wide_tests.rs"]
mod wide;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) mod on_a_card {
    use super::*;
    use crate::driver::{Driver, pinned_live_bytes};
    use crate::engine::copy_queue::CopyRefused;
    use crate::nano_attention::POSITIONS;
    use std::hash::{DefaultHasher, Hash, Hasher};
    use tenta_execution_artifact::{
        COMPONENT_CONSTANTS, COMPONENT_METADATA, COMPONENT_WEIGHTS, MAX_CHUNK_BYTES, chunk_hash,
        chunk_leaves, write_tree_hash,
    };
    use tenta_serving::producer::OriginalModelProduction;

    const SEATS: usize = 33;
    const WINDOW: usize = 4096;
    /// Steps of a seat alone. In the rounds of 1 to 33 rows a seat stands 17 times.
    const STEPS: usize = 17;
    const LEAF: usize = TREE_CHUNK_BYTES as usize;

    /// Any 64 bits of a value of a tensor.
    fn any(tensor: u64, at: u64) -> u64 {
        let mixed = (at ^ tensor << 40).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (mixed ^ mixed >> 32).wrapping_mul(0xd6e8_feb8_6659_fd93) >> 8
    }

    /// A number of a matrix: a code of eight bits times this power of two, which both types hold as it is.
    fn exponent(name: &str) -> i32 {
        match name {
            "token_embd.weight" => -7,
            _ if name.ends_with("ffn_down.weight") => -13,
            _ => -12,
        }
    }

    /// A number of a vector or of a matrix in FP32.
    fn small(tensor: &Made, at: u64, any: u64) -> f32 {
        let unit = (any >> 32 & 0xffff) as f32 / 65_536.0;
        let name = tensor.name.as_str();
        let ends = |end: &str| name.ends_with(end);
        if ends("_mix.weight") {
            let own = at.is_multiple_of(4);
            return if own { 0.75 } else { 0.125 } + unit / 16.0;
        }
        if ends("ffn_gate_inp.weight") {
            // BF16 numbers in FP32, as the release's router is written, which the card narrows.
            return f32::from((any >> 16) as i8) / 4096.0;
        }
        if ends("ssm_a.weight") {
            // The logarithm of a decay.
            return -(0.5 + unit) / 8.0;
        }
        if ends("ssm_conv1d.weight") {
            return unit - 0.25;
        }
        if ends("exp_probs_b.bias") {
            return unit / 16.0;
        }
        if ends(".bias") {
            return unit / 2.0 - 0.25;
        }
        0.5 + unit
    }

    /// The bytes of a leaf of a tensor.
    fn leaf(tensor: &Made, id: u64, number: usize) -> Vec<u8> {
        let [bytes, values] = tensor.unit().map(|n| n as usize);
        let start = number * LEAF;
        let end = (start + LEAF).min(tensor.bytes() as usize);
        let first = start / bytes;
        let mut made = Vec::with_capacity(end - first * bytes + bytes);
        let power = 2_f32.powi(exponent(&tensor.name));
        for unit in first..end.div_ceil(bytes) {
            let at = (unit * values) as u64;
            let code = |at: u64| any(id, at) as i8;
            match tensor.ggml {
                0 => made.extend(small(tensor, at, any(id, at)).to_le_bytes()),
                BF16 => {
                    let bits = (f32::from(code(at)) * power).to_bits();
                    assert_eq!(bits & 0xffff, 0);
                    made.extend(((bits >> 16) as u16).to_le_bytes());
                }
                Q8_0 => {
                    made.extend(tenta_quant::f32_to_fp16(power).to_le_bytes());
                    made.extend((0..32).map(|n| code(at + n).cast_unsigned()));
                }
                MXFP4 => {
                    made.push(119 + (any(id, at) % 3) as u8);
                    made.extend((0..16).map(|n| any(id, at + n) as u8));
                }
                other => panic!("type {other}"),
            }
        }
        let skip = start - first * bytes;
        made[skip..skip + end - start].to_vec()
    }

    /// Whole pieces of a tensor in order, each with the digests of its leaves, made and hashed on many threads.
    fn pieces(tensor: &Made, id: u64, mut each: impl FnMut(u64, &[u8], Vec<[u8; 32]>)) {
        const TOGETHER: usize = MAX_CHUNK_BYTES / LEAF;
        let leaves = tensor.bytes().div_ceil(TREE_CHUNK_BYTES) as usize;
        for first in (0..leaves).step_by(TOGETHER) {
            let made: Vec<_> = std::thread::scope(|scope| {
                let own = first..(first + TOGETHER).min(leaves);
                let own = own.map(|number| {
                    scope.spawn(move || {
                        let bytes = leaf(tensor, id, number);
                        let digest = chunk_leaves(&bytes)[0];
                        (bytes, digest)
                    })
                });
                let own: Vec<_> = own.collect();
                own.into_iter().map(|own| own.join().unwrap()).collect()
            });
            let (bytes, digests): (Vec<_>, Vec<_>) = made.into_iter().unzip();
            each((first * LEAF) as u64, &bytes.concat(), digests);
        }
    }

    /// The digests of every leaf of the made file.
    fn leaves(made: &[Made]) -> Vec<Vec<[u8; 32]>> {
        let digests = made.iter().zip(0..).map(|(tensor, id)| {
            let mut digests = Vec::new();
            pieces(tensor, id, |_, _, own| digests.extend(own));
            digests
        });
        digests.collect()
    }

    /// The made file with a trunk of that type under the digests of its own bytes.
    pub(super) fn sealed(trunk: u32) -> (Vec<Made>, Sealed) {
        let made = directory(trunk);
        let sealed = Sealed::of(&made, leaves(&made));
        (made, sealed)
    }

    /// The made file under the identity of the original release, as the plan that rounds a prompt's rows asks for it.
    pub(super) fn sealed_release() -> (Vec<Made>, Sealed) {
        let made = directory(BF16);
        let sealed = Sealed::of_release(&made, leaves(&made));
        (made, sealed)
    }

    /// What the rows of a prompt are multiplied in.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Prompts {
        Exact,
        Coded,
        Rounded,
    }

    /// A request for a target, with the seats of a plan.
    enum Asked {
        Own(NanoSeatPlan),
        Rounded(NanoSeatPlan),
    }

    const HOST: u64 = 8 << 30;

    impl Asked {
        fn of(plan: NanoSeatPlan, prompts: Prompts) -> Self {
            match prompts {
                Prompts::Rounded => Self::Rounded(plan),
                _ => Self::Own(plan),
            }
        }

        /// The bytes that it takes of a card, and those that it registers of the host.
        fn priced(&self, manifest: &ExecutionManifest, limit: u64) -> [u64; 2] {
            let (device, pieces) = match self {
                Self::Own(plan) => {
                    let (cards, _) = plan.required_bytes(manifest, &[limit], HOST).unwrap();
                    (cards[0], plan.registered_pieces())
                }
                Self::Rounded(plan) => {
                    let own = plan.required_bytes_rounded(manifest, GB10, limit, HOST);
                    (own.unwrap().0, plan.registered_pieces_rounded())
                }
            };
            [device, pieces.iter().sum()]
        }

        fn open(
            self,
            (context, metadata): (&ResidentMetadataContext<'_>, &[u8]),
            (card, limit): (&Arc<Card>, u64),
        ) -> NanoTargetUpload {
            let address = context.manifest.unwrap().content_address().unwrap();
            let opened = match self {
                Self::Own(plan) => {
                    let cards = [Arc::clone(card)];
                    NanoTargetUpload::open(
                        context,
                        &address,
                        metadata,
                        &cards,
                        &[limit],
                        HOST,
                        plan,
                    )
                }
                Self::Rounded(plan) => {
                    plan.open_rounded(context, &address, metadata, card, (limit, HOST))
                }
            };
            opened.unwrap()
        }
    }

    /// Put some whole pieces of a made tensor into a load.
    fn put(
        upload: &mut NanoTargetUpload,
        manifest: &ExecutionManifest,
        (tensor, at): (&Made, u64),
        (bytes, digests): (&[u8], &[[u8; 32]]),
    ) -> Result<(), EngineError> {
        let mut known = manifest.tensors.iter();
        let to = known.find(|to| to.name == tensor.name).unwrap();
        let (component, hash) = if tensor.dimensions.len() == 1 {
            (COMPONENT_CONSTANTS, chunk_hash(bytes).unwrap())
        } else {
            let hash = write_tree_hash(bytes.len() as u64, digests).unwrap();
            (COMPONENT_WEIGHTS, hash)
        };
        upload.put(component, to.offset + at, bytes, &hash)
    }

    /// The made target on card 0, and the bytes of the host that its load registers. Nothing where the card lacks the room.
    fn open(file: &(Vec<Made>, Sealed), prompts: Prompts) -> Option<(NanoSpan, u64)> {
        open_for(file, prompts, ([SEATS, WINDOW, 4], 1))
    }

    /// The same with so many seats, positions of each and copies of their records, and up to so many blocks a pass.
    pub(super) fn open_for(
        (made, sealed): &(Vec<Made>, Sealed),
        prompts: Prompts,
        ([seats, positions, copies], slices): ([usize; 3], usize),
    ) -> Option<(NanoSpan, u64)> {
        let card = Driver::load().unwrap().open(0).unwrap();
        let limit = card.free_memory().unwrap();
        const LEAST: u64 = 72;
        if limit >> 30 < LEAST {
            let free = limit >> 30;
            skipped!(
                "nothing was compared, the card has {free} GiB free and the test takes {LEAST}"
            );
            return None;
        }
        let window = positions.div_ceil(POSITIONS);
        let plan = NanoSeatPlan {
            places: NanoSeatPlaces {
                seats,
                window,
                blocks: seats * window,
                copies,
                grows: false,
            },
            slices,
            coded_prompt: prompts == Prompts::Coded,
            copies: NanoCopies {
                turned: true,
                spans: prompts != Prompts::Rounded,
            },
            tries: true,
            ..tests::seat(positions)
        };
        let plan = Asked::of(plan, prompts);
        let [priced, registers] = plan.priced(&sealed.manifest, limit);
        let pinned = pinned_live_bytes();
        let file = (&sealed.context(), sealed.metadata.as_slice());
        let mut upload = plan.open(file, (&card, limit));
        for (tensor, id) in made.iter().zip(0..) {
            pieces(tensor, id, |at, bytes, digests| {
                put(
                    &mut upload,
                    &sealed.manifest,
                    (tensor, at),
                    (bytes, &digests),
                )
                .unwrap();
            });
        }
        let mut span = upload.finish(&sealed.manifest).unwrap();
        let taken = limit - card.free_memory().unwrap();
        let pinned = pinned_live_bytes() - pinned;
        println!("registers {pinned} bytes of the host, priced {registers}");
        assert_eq!(pinned, registers, "registered bytes against their price");
        println!("{prompts:?}: priced {priced}, the card gave {taken}");
        for seat in 0..seats {
            span.take(seat).unwrap();
            let blocks: Vec<_> = (0..window).map(|n| (n * seats + seat) as u32).collect();
            span.place_seat(seat, &blocks).unwrap();
        }
        Some((span, pinned))
    }

    /// The prompt of a seat. Some end behind the position from which the index selects.
    fn prompt(seat: usize) -> Vec<RowToken> {
        let count = if seat % 8 == 1 {
            2049 + 13 * seat
        } else {
            39 + 17 * seat
        };
        let token = |at: usize| (1000 + (at + 977 * seat) * 7919 % 90_000) as u32;
        (0..count).map(|at| RowToken::Id(token(at))).collect()
    }

    /// Consume the prompts of seats that wait together, and answer the pick behind each.
    fn begin(span: &mut NanoSpan, seats: &[usize]) -> Vec<u32> {
        for &seat in seats {
            span.reset(seat).unwrap();
        }
        let tokens: Vec<_> = seats.iter().map(|&seat| prompt(seat)).collect();
        let chunks = seats.iter().zip(&tokens);
        let chunks: Vec<_> = chunks
            .map(|(&seat, tokens)| SeatRows { seat, tokens })
            .collect();
        let scored: Vec<_> = (0..seats.len()).collect();
        assert!(!span.prompt(&chunks, &scored, None).unwrap());
        let picks = span.prompt_picks().unwrap();
        picks.iter().map(|pick| pick[0]).collect()
    }

    /// The pick of each row of a round and a hash of its scores, which are numbers.
    fn round(span: &mut NanoSpan, rows: &[(usize, u32)]) -> Vec<(u32, u64)> {
        let row = |&(seat, token): &(usize, u32)| SpanRow {
            seat,
            position: span.position(seat),
            token: SpanToken::Id(token),
        };
        let rows: Vec<_> = rows.iter().map(row).collect();
        let picks = span.step(&rows).unwrap();
        let of = |(row, pick): (usize, &[u32; 4])| {
            let scores = span.scores(row).unwrap();
            assert!(scores.iter().all(|score| score.is_finite()));
            let mut hasher = DefaultHasher::new();
            for score in &scores {
                score.to_bits().hash(&mut hasher);
            }
            (pick[0], hasher.finish())
        };
        picks.iter().enumerate().map(of).collect()
    }

    /// What a target says: the pick behind the prompt of each seat, and its steps alone.
    type Said = Vec<(u32, Vec<(u32, u64)>)>;

    /// Hold rounds of 1 to 33 rows, and prompts that share their passes, to the same rows alone, and answer those.
    fn holds(span: &mut NanoSpan) -> Said {
        let mut alone = Said::new();
        for seat in 0..SEATS {
            let first = begin(span, &[seat])[0];
            let mut token = first;
            let steps = (0..STEPS).map(|_| {
                let step = round(span, &[(seat, token)])[0];
                token = step.0;
                step
            });
            alone.push((first, steps.collect()));
        }
        let every: Vec<_> = (0..SEATS).collect();
        let together = every.chunks(16).flat_map(|seats| begin(span, seats));
        let together: Vec<_> = together.collect();
        let firsts: Vec<_> = alone.iter().map(|own| own.0).collect();
        assert_eq!(together, firsts, "prompts that share their passes");
        let mut stands = [0; SEATS];
        let mut next = 0;
        for count in 1..=SEATS {
            let seats: Vec<_> = (next..next + count).map(|seat| seat % SEATS).collect();
            next += count;
            let token = |&seat: &usize| match stands[seat] {
                0 => (seat, alone[seat].0),
                step => (seat, alone[seat].1[step - 1].0),
            };
            let rows: Vec<_> = seats.iter().map(token).collect();
            let found = round(span, &rows);
            for (found, seat) in found.iter().zip(seats) {
                let step = stands[seat];
                assert_eq!(
                    *found, alone[seat].1[step],
                    "{count} rows, seat {seat}, step {step}"
                );
                stands[seat] += 1;
            }
        }
        assert_eq!(stands, [STEPS; SEATS]);
        alone
    }

    #[test]
    #[ignore = "opens card 0 and makes a whole target in its memory (58 GB), three times"]
    fn a_raw_trunk_answers_with_the_bits_of_its_numbers() {
        let said = |file: &_, prompts| {
            let began = std::time::Instant::now();
            let (mut span, pinned) = open(file, prompts)?;
            let opened = began.elapsed().as_secs_f64();
            span.reset(0).unwrap();
            let tokens = prompt(0).into_iter().filter_map(|token| match token {
                RowToken::Id(token) => Some(token),
                _ => None,
            });
            let rows: Vec<_> = tokens
                .map(|token| round(&mut span, &[(0, token)])[0])
                .collect();
            assert_eq!(rows.len(), prompt(0).len());
            let said = (holds(&mut span), rows);
            let all = began.elapsed().as_secs_f64();
            println!("{prompts:?}: open in {opened:.1} s, all in {all:.1} s");
            Some((said, pinned))
        };
        let file = sealed(BF16);
        let Some((raw, pinned)) = said(&file, Prompts::Exact) else {
            return;
        };
        let mut picks: Vec<_> = raw
            .0
            .iter()
            .flat_map(|own| &own.1)
            .map(|step| step.0)
            .collect();
        picks.sort_unstable();
        picks.dedup();
        assert!(
            picks.len() > SEATS,
            "a model that says {} words",
            picks.len()
        );
        let blocks = said(&sealed(Q8_0), Prompts::Exact).unwrap();
        assert!(raw == blocks.0, "other bits than the same numbers in Q8_0");
        assert_eq!(pinned, blocks.1, "bytes of the host that a load registers");
        // Under the coded plan the experts alone read codes of a raw trunk's prompt.
        // Its decode rows read none, so they are those of the exact plan.
        let coded = said(&file, Prompts::Coded).unwrap();
        assert!(
            coded.0.1 == raw.1,
            "decode rows under another plan of the prompt"
        );
    }

    /// The published release on card 0 through the server's own reader, with four seats.
    fn release(original: &OriginalModelProduction, prompts: Prompts) -> NanoSpan {
        release_for(original, prompts, ([4, WINDOW], 1))
    }

    /// The same with so many seats of so many positions, and up to so many blocks a pass.
    pub(super) fn release_for(
        original: &OriginalModelProduction,
        prompts: Prompts,
        ([seats, positions], slices): ([usize; 2], usize),
    ) -> NanoSpan {
        let (model, produced) = (original.model().unwrap(), original.produced().unwrap());
        let manifest = produced.manifest();
        let source = AdmittedSourceDescriptor {
            identity: model.source_artifact_hash().unwrap(),
            length: model.source_artifact_length(),
        };
        let binding = BindingSchemaExpectation {
            id: manifest.binding_schema_id.clone(),
            version: manifest.binding_schema_version,
            hash: manifest.binding_schema_hash.clone(),
        };
        let named = |profile: &&ResidentProfile| profile.name == NEMOCHONK_PROFILE_NAME;
        let context = ResidentMetadataContext {
            profile: resident_profiles().unwrap().iter().find(named).unwrap(),
            manifest: Some(manifest),
            admitted_source: &source,
            expected_model_snapshot: &manifest.model_snapshot_hash,
            expected_binding_schema: &binding,
        };
        let card = Driver::load().unwrap().open(0).unwrap();
        let limit = card.free_memory().unwrap();
        let window = positions.div_ceil(POSITIONS);
        let plan = NanoSeatPlan {
            places: NanoSeatPlaces {
                seats,
                window,
                blocks: seats * window,
                copies: 4,
                grows: false,
            },
            slices,
            copies: NanoCopies {
                turned: true,
                spans: false,
            },
            tries: true,
            ..tests::seat(positions)
        };
        let coded = NanoCodeReach::of(&manifest.tensors);
        assert_eq!((coded.projections, coded.spans, coded.turns), (0, 0, 0));
        assert_eq!(coded.experts, 28);
        let plan = Asked::of(plan, prompts);
        let [priced, registers] = plan.priced(manifest, limit);
        let pinned = pinned_live_bytes();
        let mut upload = plan.open((&context, produced.metadata()), (&card, limit));
        produced
            .upload::<tenta_serving::ServingRefusal>(model, |chunk| {
                if chunk.component != COMPONENT_METADATA {
                    let (at, bytes) = (chunk.offset, chunk.bytes);
                    upload.put(chunk.component, at, bytes, &chunk.hash).unwrap();
                }
                Ok(())
            })
            .unwrap();
        let mut span = upload.finish(manifest).unwrap();
        assert_eq!(pinned_live_bytes() - pinned, registers);
        println!("{prompts:?}: priced {priced}, registers {registers}");
        for seat in 0..seats {
            span.take(seat).unwrap();
            let blocks: Vec<_> = (0..window).map(|n| (n * seats + seat) as u32).collect();
            span.place_seat(seat, &blocks).unwrap();
        }
        span
    }

    /// The logarithm of the sum of the exponentials of some scores.
    fn log_sum(scores: &[f32]) -> f64 {
        let most = scores.iter().copied().fold(f32::MIN, f32::max);
        let most = f64::from(most);
        let sum: f64 = scores.iter().map(|x| (f64::from(*x) - most).exp()).sum();
        most + sum.ln()
    }

    /// The greedy pick of a row and its scores, a number for every token of the vocabulary.
    fn kept(span: &NanoSpan, pick: [u32; 4]) -> (u32, Vec<f32>) {
        let scores = span.scores(0).unwrap();
        assert_eq!(scores.len(), 262_144);
        assert!(scores.iter().all(|score| score.is_finite()));
        let best = scores.iter().copied().fold(f32::MIN, f32::max);
        let first = scores.iter().position(|score| *score == best);
        assert_eq!(first, Some(pick[0] as usize), "the scores of another row");
        (pick[0], scores)
    }

    /// A conversation, the tokens of which every road reads.
    const HELLO: [u32; 16] = [
        1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 4,
    ];
    /// A length, the token picked behind it, and the logarithm of the sum over its scores.
    const REFERENCE: [(usize, u32, f64); 3] = [
        (1, 1035, 13.314_596_186),
        (3, 4803, 15.121_605_452),
        (16, 34, 35.501_098_474),
    ];

    /// **The release's own weights answer the reference**, on the exact plan, the only one the release is served with. Sixteen
    /// tokens of a conversation go through the model a decode row at a time and as prompts of every length. The values are those
    /// of an independent run on a CPU in FP64 over the same files.
    #[test]
    #[ignore = "opens card 0 and reads NemoChonk Nano's original release, 63 GB"]
    fn the_release_answers_the_reference() {
        const SECOND: f64 = 16.449_569;
        let mut span = release(&tests::read_target("whole/release"), Prompts::Exact);
        let mut rows = Vec::new();
        for (position, &token) in HELLO.iter().enumerate() {
            let row = SpanRow {
                seat: 0,
                position,
                token: SpanToken::Id(token),
            };
            let pick = span.step(&[row]).unwrap()[0];
            rows.push(kept(&span, pick));
        }
        let second = log_sum(&rows[0].1) - f64::from(rows[0].1[HELLO[1] as usize]);
        println!("second token: {second:.6} for {SECOND}");
        assert!((second - SECOND).abs() < 0.1);
        for (length, pick, sum) in REFERENCE {
            let (own, scores) = &rows[length - 1];
            let found = log_sum(scores);
            println!("{length}: {own} and {found:.6} for {pick} and {sum}");
            assert_eq!(*own, pick);
            assert!((found - sum).abs() < 0.1);
        }
        for length in 1..=HELLO.len() {
            span.reset(1).unwrap();
            let tokens: Vec<_> = HELLO[..length].iter().map(|id| RowToken::Id(*id)).collect();
            let chunk = SeatRows {
                seat: 1,
                tokens: &tokens,
            };
            assert!(!span.prompt(&[chunk], &[0], None).unwrap());
            let picks = span.prompt_picks().unwrap();
            assert_eq!(picks.len(), 1);
            // the kept rows of a call are those that it scored, whatever their seats
            let (pick, scores) = kept(&span, picks[0]);
            let own = &rows[length - 1];
            let pairs = || scores.iter().zip(&own.1);
            let far = pairs().map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            println!(
                "prompt of {length}: {pick} beside {}, scores off by {far}",
                own.0
            );
            assert_eq!(pick, own.0, "a prompt of {length}");
            let other = pairs().filter(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(other.count(), 0, "a prompt of {length} against its rows");
        }
    }

    /// Some seats of a target on one card, which lie as [`open`] and [`release`] place them.
    pub(super) struct Seats {
        pub(super) span: NanoSpan,
        pub(super) count: usize,
        /// The positions of each.
        pub(super) window: usize,
    }

    /// What a prompt leaves of its seat: the pick and the scores behind its last row, the state, and the keys, the values and the
    /// index rows of its positions.
    #[derive(PartialEq)]
    pub(super) struct SeatLeft {
        pub(super) pick: [u32; 4],
        scores: Vec<u32>,
        pub(super) page: Vec<u8>,
        rows: Vec<u8>,
    }

    impl SeatLeft {
        /// Which parts are not those of `other`.
        pub(super) fn apart(&self, other: &Self) -> Vec<&'static str> {
            let parts = [
                ("pick", self.pick == other.pick),
                ("scores", self.scores == other.scores),
                ("state", self.page == other.page),
                ("rows", self.rows == other.rows),
            ];
            let parts = parts.into_iter().filter(|(_, same)| !same);
            parts.map(|(part, _)| part).collect()
        }
    }

    impl Seats {
        pub(super) fn blocks(&self, seat: usize) -> Vec<u32> {
            let window = self.window.div_ceil(POSITIONS);
            let own = (0..window).map(|n| n * self.count + seat);
            own.map(|block| block as u32).collect()
        }

        /// Let a seat begin over blocks with nothing of an earlier life in them.
        pub(super) fn fresh(&mut self, seat: usize) {
            let blocks = self.blocks(seat);
            self.span.place_seat(seat, &blocks).unwrap();
            self.span.reset(seat).unwrap();
            self.span.settle().unwrap();
            let bytes = crate::nano_seats::block_bytes(&every_layer());
            let cache = self.span.cache().unwrap();
            for block in blocks {
                let own = cache.view(block as usize * bytes, bytes).unwrap();
                own.fill(0).unwrap();
            }
        }

        fn rows(&self, blocks: &[u32]) -> Vec<u8> {
            let bytes = crate::nano_seats::block_bytes(&every_layer());
            let cache = self.span.cache().unwrap();
            let mut rows = vec![0; blocks.len() * bytes];
            for (row, &block) in rows.chunks_exact_mut(bytes).zip(blocks) {
                let own = cache.view(block as usize * bytes, bytes).unwrap();
                own.read(row).unwrap();
            }
            rows
        }

        /// What the seat is behind a call whose kept row `row` is its last one.
        pub(super) fn left(&self, seat: usize, (row, pick): (usize, [u32; 4])) -> SeatLeft {
            let scores = self.span.scores(row).unwrap();
            let blocks = self.span.position(seat).div_ceil(POSITIONS);
            SeatLeft {
                pick,
                scores: scores.iter().map(|score| score.to_bits()).collect(),
                page: self.span.page(seat).unwrap(),
                rows: self.rows(&self.blocks(seat)[..blocks]),
            }
        }

        /// Read the next rows of some seats in one call, and answer the pick behind each.
        fn call(&mut self, chunks: &[(usize, &[RowToken])]) -> Vec<[u32; 4]> {
            let rows = chunks
                .iter()
                .map(|&(seat, tokens)| SeatRows { seat, tokens });
            let rows: Vec<_> = rows.collect();
            let scored: Vec<_> = (0..rows.len()).collect();
            assert!(!self.span.prompt(&rows, &scored, None).unwrap());
            self.span.prompt_picks().unwrap()
        }

        /// A sick seat of so many rows is refused by name on every road, for its last state and for the one kept at `kept`.
        pub(super) fn gives_nothing(
            &self,
            (sick, rows): (usize, usize),
            kept: usize,
            [page, store]: [&Arc<PinnedBuffer>; 2],
            what: &str,
        ) {
            let span = &self.span;
            let blocks = self.blocks(sick);
            let blocks = &blocks[..rows.div_ceil(POSITIONS)];
            let out = tenta_pool_runtime::transfer::CopyDirection::Out;
            assert!(!span.stands_whole(sick).unwrap() && !span.has_kept(sick, kept));
            let refused = [
                span.read_page(sick, page).err(),
                span.read_kept_page((sick, kept), page).err(),
                span.page(sick).err(),
                span.kept_page(sick, kept).err(),
                (span.move_seat(sick, blocks, (store, 0), out).err()).map(CopyRefused::into_error),
            ];
            for (road, why) in refused.into_iter().enumerate() {
                let why = why.unwrap_or_else(|| panic!("road {road}, {what}")).0;
                assert!(
                    why.starts_with(crate::nano_cards::NANO_ROAD_REFUSED),
                    "{why}"
                );
            }
        }

        /// A seat that reads its rows alone in calls of so many, from a fresh start.
        pub(super) fn reads(
            &mut self,
            seat: usize,
            tokens: &[RowToken],
            cuts: &[usize],
        ) -> SeatLeft {
            self.fresh(seat);
            self.goes_on(seat, tokens, cuts)
        }

        /// The same from where the seat stands.
        fn goes_on(&mut self, seat: usize, tokens: &[RowToken], cuts: &[usize]) -> SeatLeft {
            assert_eq!(cuts.iter().sum::<usize>(), tokens.len());
            let (mut at, mut pick) = (0, [0; 4]);
            for cut in cuts {
                pick = self.call(&[(seat, &tokens[at..at + cut])])[0];
                at += cut;
            }
            self.left(seat, (0, pick))
        }
    }

    pub(super) fn ids(seat: usize, rows: usize) -> Vec<RowToken> {
        let token = |at: usize| (1000 + (at + 977 * seat) * 7919 % 90_000) as u32;
        (0..rows).map(|at| RowToken::Id(token(at))).collect()
    }

    /// Rows of the longest prompts: a whole block, and some more.
    const LONG: usize = 2100;

    /// A row of a rounded prompt has the same bits in every cut, as a first, a last and a lone row, beside other seats, and behind a
    /// state that another seat left.
    fn holds_cut(seats: &mut Seats) {
        let began = std::time::Instant::now();
        let tokens = ids(0, LONG);
        let whole = seats.reads(0, &tokens, &[LONG]);
        assert!(whole.scores.iter().all(|s| f32::from_bits(*s).is_finite()));
        let ones = |before: &[usize], count: usize| {
            let mut cuts = before.to_vec();
            cuts.extend(vec![1; count]);
            cuts.push(LONG - cuts.iter().sum::<usize>());
            cuts
        };
        let cuts = [
            vec![LONG - 1, 1],
            vec![1, LONG - 1],
            vec![2048, 52],
            vec![2047, 1, 52],
            vec![2047, 2, 51],
            vec![2049, 51],
            vec![1024, 1024, 52],
            vec![333, 1715, 52],
            vec![100; 21],
            ones(&[], 70),
            ones(&[2040], 20),
        ];
        for cuts in &cuts {
            let left = seats.reads(0, &tokens, cuts);
            assert_eq!(left.apart(&whole), [""; 0], "cut {cuts:?}");
        }
        // every short prompt whole, against one that reads a row at a time
        seats.fresh(1);
        let tokens = ids(1, 300);
        for rows in 1..=40 {
            let pick = seats.call(&[(1, &tokens[rows - 1..rows])])[0];
            let lone = seats.left(1, (0, pick));
            let whole = seats.reads(0, &tokens[..rows], &[rows]);
            assert_eq!(whole.apart(&lone), [""; 0], "{rows} rows one by one");
        }
        for rows in [63, 64, 65, 127, 128, 129, 255, 256, 257] {
            let whole = seats.reads(0, &tokens[..rows], &[rows]);
            let left = seats.reads(0, &tokens[..rows], &[rows / 3, rows - rows / 3]);
            assert_eq!(whole.apart(&left), [""; 0], "{rows} rows in two calls");
        }
        println!("cuts held in {:.1} s", began.elapsed().as_secs_f64());

        // neighbours in one call, whatever their order
        let lengths = [700, LONG, 1, 900];
        let prompts: Vec<_> = lengths
            .iter()
            .zip(0..)
            .map(|(&n, seat)| ids(seat, n))
            .collect();
        let alone: Vec<_> = (0..4)
            .map(|seat| seats.reads(seat, &prompts[seat], &[lengths[seat]]))
            .collect();
        for turn in 0..4 {
            let mut order = [0, 1, 2, 3];
            order.rotate_left(turn);
            order.iter().for_each(|&seat| seats.fresh(seat));
            let chunks = order.map(|seat| (seat, prompts[seat].as_slice()));
            let picks = seats.call(&chunks);
            for (row, (&seat, pick)) in order.iter().zip(picks).enumerate() {
                let left = seats.left(seat, (row, pick));
                assert_eq!(
                    left.apart(&alone[seat]),
                    [""; 0],
                    "seat {seat} of {order:?}"
                );
            }
        }

        // another seat goes on from a state that a prompt left behind, or passed
        const AT: usize = 1056;
        let bytes = seats.span.page_bytes();
        let page = Arc::new(seats.span.card(0).unwrap().alloc_pinned(bytes).unwrap());
        seats.fresh(0);
        seats.span.keeps_at(0, Some(AT));
        seats.call(&[(0, &ids(0, LONG))]);
        assert!(seats.span.has_kept(0, AT));
        let copy = seats.span.read_kept_page((0, AT), &page).unwrap();
        copy.wait().unwrap();
        let prefix = seats.reads(0, &ids(0, AT), &[AT]);
        assert!(
            prefix.page == page.as_slice(),
            "the state that a prompt passes"
        );
        let mut shared = seats.blocks(0)[..AT / POSITIONS].to_vec();
        shared.extend(&seats.blocks(2)[AT / POSITIONS..]);
        for queued in [false, true] {
            seats.fresh(2);
            seats.span.place_seat(2, &shared).unwrap();
            seats.span.start_at(2, AT).unwrap();
            if queued {
                seats.span.write_page(2, &page).unwrap().wait().unwrap();
            } else {
                seats.span.put_page(2, page.as_slice()).unwrap();
            }
            let pick = seats.call(&[(2, &ids(0, LONG)[AT..])])[0];
            let left = seats.left(2, (0, pick));
            assert!(left.page == whole.page && left.scores == whole.scores);
            assert!(seats.rows(&shared[..LONG.div_ceil(POSITIONS)]) == whole.rows);
        }
        seats.fresh(2);
        println!("all held in {:.1} s", began.elapsed().as_secs_f64());
    }

    /// Where the prompt of [`loses_alone`] keeps a state, and the rows of it that are spoiled in turn: the first ones, both sides of the
    /// kept state and of a block, and the last one.
    const KEPT: usize = 1056;
    const SPOILED: [usize; 8] = [0, 1, 1055, 1056, 2047, 2048, 2098, LONG - 1];

    /// **A row that the products do not take loses its own seat alone**, and nothing of that seat leaves the card: no pick, no state on
    /// any road, neither the last one nor the kept one, and no byte of a page that was offered for it. The seat's next life is a whole one.
    fn loses_alone(seats: &mut Seats) {
        let began = std::time::Instant::now();
        let card = Arc::clone(seats.span.card(0).unwrap());
        // a picture's row, whose values are no numbers
        const ROW: usize = 2 * 3072;
        let values = [f32::INFINITY, f32::NAN, f32::NEG_INFINITY];
        let halves = values.map(|v| vec![tenta_quant::f32_to_fp16(v).to_le_bytes(); ROW / 2]);
        let rows = card.alloc(values.len() * ROW).unwrap();
        rows.write(&halves.concat().concat()).unwrap();
        let bytes = seats.span.page_bytes();
        let store = seats.span.seat_bytes(LONG.div_ceil(POSITIONS));
        const UNTOUCHED: u8 = 0xa5;
        let offer = |bytes: usize| {
            let mut page = card.alloc_pinned(bytes).unwrap();
            page.as_mut_slice().fill(UNTOUCHED);
            Arc::new(page)
        };
        let untouched = |page: &PinnedBuffer| page.as_slice().iter().all(|&b| b == UNTOUCHED);
        let (mut page, store) = (offer(bytes), offer(store));
        let lengths = [700, LONG, 900];
        let sick = 1;
        let prompts: Vec<_> = lengths
            .iter()
            .zip(0..)
            .map(|(&n, seat)| ids(seat, n))
            .collect();
        let alone: Vec<_> = (0..3)
            .map(|seat| seats.reads(seat, &prompts[seat], &[lengths[seat]]))
            .collect();
        let none = tenta_device::plugin::repr::GreedyPickRepr::of_row(&[f32::NAN]);
        let none = [none.token, none.candidates, none.value, none.reserved];
        let mut turns = 0;
        for (number, &row) in SPOILED.iter().enumerate() {
            for order in [[1, 0, 2], [0, 1, 2], [2, 0, 1]] {
                let what = format!("row {row} of the seat in {order:?}");
                let mut spoiled = prompts[sick].clone();
                let at = (number + turns) % values.len() * ROW;
                spoiled[row] = RowToken::Placed(rows.address() + at as u64);
                order.iter().for_each(|&seat| seats.fresh(seat));
                seats.span.keeps_at(sick, Some(KEPT));
                let chunks = order.map(|seat| SeatRows {
                    seat,
                    tokens: if seat == sick {
                        &spoiled
                    } else {
                        &prompts[seat]
                    },
                });
                assert!(!seats.span.prompt(&chunks, &[0, 1, 2], None).unwrap());
                let picks = |seats: &Seats| {
                    let picks = seats.span.prompt_picks().unwrap();
                    for (row, (&seat, pick)) in order.iter().zip(picks).enumerate() {
                        if seat == sick {
                            assert_eq!(pick, none, "{what}");
                            continue;
                        }
                        let left = seats.left(seat, (row, pick));
                        assert_eq!(
                            left.apart(&alone[seat]),
                            [""; 0],
                            "seat {seat} beside {what}"
                        );
                    }
                };
                // in every other turn nobody has read a word of the pass before a state is asked for
                if turns % 2 == 0 {
                    picks(seats);
                }
                seats.gives_nothing((sick, LONG), KEPT, [&page, &store], &what);
                seats.span.settle().unwrap();
                assert!(untouched(&page) && untouched(&store), "{what}");
                picks(seats);
                // the same page takes a neighbour's state
                let span = &seats.span;
                let healthy = order.into_iter().find(|&seat| seat != sick).unwrap();
                assert!(span.stands_whole(healthy).unwrap());
                let copy = span.read_page(healthy, &page).unwrap();
                copy.wait().unwrap();
                assert!(page.as_slice() == alone[healthy].page, "{what}");
                drop(copy);
                // the next life of the seat, from nothing or from the neighbour's state
                if turns % 3 == 0 {
                    let mut blocks = seats.blocks(healthy);
                    blocks.truncate(lengths[healthy].div_ceil(POSITIONS));
                    seats.fresh(sick);
                    seats.span.place_seat(sick, &blocks).unwrap();
                    seats.span.start_at(sick, lengths[healthy]).unwrap();
                    seats.span.write_page(sick, &page).unwrap().wait().unwrap();
                    assert!(seats.span.page(sick).unwrap() == alone[healthy].page);
                }
                let left = seats.reads(sick, &prompts[sick], &[LONG]);
                assert_eq!(left.apart(&alone[sick]), [""; 0], "behind {what}");
                let own = Arc::get_mut(&mut page).expect("a copy still holds the page");
                own.as_mut_slice().fill(UNTOUCHED);
                turns += 1;
            }
        }
        // a life that ends before anybody reads the word of its row takes the word with it
        for row in SPOILED {
            let mut spoiled = prompts[sick].clone();
            spoiled[row] = RowToken::Placed(rows.address());
            seats.fresh(sick);
            let chunk = SeatRows {
                seat: sick,
                tokens: &spoiled,
            };
            assert!(!seats.span.prompt(&[chunk], &[], None).unwrap());
            seats.span.reset(sick).unwrap();
            let left = seats.reads(sick, &prompts[sick], &[LONG]);
            assert_eq!(
                left.apart(&alone[sick]),
                [""; 0],
                "behind a life with row {row}"
            );
        }
        // a later call finds the seat sick, and so does a decode row
        seats.fresh(sick);
        let mut spoiled = prompts[sick].clone();
        spoiled[5] = RowToken::Placed(rows.address());
        seats.call(&[(sick, &spoiled[..1000])]);
        assert_eq!(seats.call(&[(sick, &spoiled[1000..])]), [none]);
        let row = SpanRow {
            seat: sick,
            position: LONG,
            token: SpanToken::Id(7),
        };
        assert_eq!(seats.span.step(&[row]).unwrap(), [none]);
        assert!(seats.span.read_page(sick, &page).is_err() && untouched(&page));
        // values that are no number in the state of a seat that decodes
        seats.reads(sick, &prompts[sick], &[LONG]);
        seats
            .span
            .ask(move |session| session.seats().spoil(sick))
            .unwrap();
        assert_eq!(seats.span.step(&[row]).unwrap(), [none]);
        assert!(seats.span.read_page(sick, &page).is_err() && untouched(&page));
        seats.fresh(sick);
        println!(
            "{turns} sick rows in {:.1} s",
            began.elapsed().as_secs_f64()
        );
    }

    /// Nothing of a target stays on the card once it is dropped.
    pub(super) fn given_back(seats: Seats, before: u64) {
        let card = Arc::clone(seats.span.card(0).unwrap());
        drop(seats);
        let after = card.free_memory().unwrap();
        println!("free before the load {before}, behind it {after} bytes");
        assert!(after + (2 << 30) > before);
    }

    pub(super) fn free() -> u64 {
        Driver::load()
            .unwrap()
            .open(0)
            .unwrap()
            .free_memory()
            .unwrap()
    }

    /// **A prompt whose products read rounded rows**, on a made target that a card holds whole: the bits of its rows, the loss of a
    /// seat, and the decode rows, which are those of the exact plan.
    #[test]
    #[ignore = "opens card 0 and makes a whole target in its memory (59 GB), twice"]
    fn a_rounded_prompt_has_one_answer_a_row() {
        let file = sealed_release();
        let (before, pinned) = (free(), pinned_live_bytes());
        let Some((span, _)) = open(&file, Prompts::Rounded) else {
            return;
        };
        let mut seats = Seats {
            span,
            count: SEATS,
            window: WINDOW,
        };
        holds_cut(&mut seats);
        loses_alone(&mut seats);
        let began = std::time::Instant::now();
        holds(&mut seats.span);
        println!("rounds held in {:.1} s", began.elapsed().as_secs_f64());
        let rows = |seats: &mut Seats| -> Vec<_> {
            seats.fresh(0);
            let own = 1000..1040;
            own.map(|token| round(&mut seats.span, &[(0, token)])[0])
                .collect()
        };
        let prompt = ids(0, 300);
        let (decoded, left) = (rows(&mut seats), seats.reads(0, &prompt, &[300]));
        given_back(seats, before);
        assert_eq!(pinned_live_bytes(), pinned, "registered bytes that stay");
        let (span, _) = open(&file, Prompts::Exact).unwrap();
        let mut seats = Seats {
            span,
            count: SEATS,
            window: WINDOW,
        };
        assert!(rows(&mut seats) == decoded, "decode rows of another plan");
        let exact = seats.reads(0, &prompt, &[300]);
        assert!(exact.page != left.page && exact.scores != left.scores);
        given_back(seats, before);
    }

    /// **The release's own weights under the plan that rounds a prompt's rows**: each of them lies in the domain, short prompts pick
    /// what the reference does, and the rows have the same bits however they are cut and whoever is beside them.
    #[test]
    #[ignore = "opens card 0 and reads NemoChonk Nano's original release, 63 GB"]
    fn the_release_rounds_its_prompts() {
        let original = tests::read_target("whole/release");
        let before = free();
        let span = release(&original, Prompts::Rounded);
        let mut seats = Seats {
            span,
            count: 4,
            window: WINDOW,
        };
        let hello = HELLO.map(RowToken::Id);
        seats.fresh(1);
        for (position, &token) in HELLO.iter().enumerate() {
            let row = SpanRow {
                seat: 1,
                position,
                token: SpanToken::Id(token),
            };
            let pick = seats.span.step(&[row]).unwrap()[0];
            let (own, exact) = kept(&seats.span, pick);
            let rows = position + 1;
            seats.fresh(0);
            let pick = seats.call(&[(0, &hello[..rows])])[0];
            let (pick, scores) = kept(&seats.span, pick);
            let pairs = scores.iter().zip(&exact);
            let far = pairs.map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let sum = log_sum(&scores);
            println!("{rows}: {pick} beside {own}, scores off by {far}, sum {sum:.6}");
            if let Some((_, known, known_sum)) = REFERENCE.iter().find(|(n, ..)| *n == rows) {
                println!("{rows}: the reference has {known} and {known_sum:.6}");
                assert_eq!(pick, *known);
            }
        }
        holds_cut(&mut seats);
        loses_alone(&mut seats);
        given_back(seats, before);
    }

    /// The forced texts of `evidence/TF-P02-142/apple-release-fp16-20270101.md`, eight ordinary ones and nine of code: the name, the tokens of
    /// the prompt, those scored behind it, and the digest of all of them as decimal numbers between commas.
    pub(super) const TEXTS: [(&str, usize, usize, &str); 17] = [
        (
            "readme",
            512,
            511,
            "a03e05e0869242f5c844e33462a69456e90931a0765d1d07fb2cd87769d0287b",
        ),
        (
            "english",
            1_024,
            512,
            "d57ffa08dea9dcd0b5751a78dc2311d96c4b087bdd739f8eb2c6519c92913dcc",
        ),
        (
            "english",
            3_001,
            512,
            "04b5773f6187bb3e9872e867d950008a764ac693b5d8655b0371e63cc68aba9c",
        ),
        (
            "english",
            8_192,
            512,
            "659b9a212efe7f6aea7b10d6dc0acd6b39f9240b5c89fa32899426909b6ab51f",
        ),
        (
            "rust",
            4_096,
            512,
            "c0772b6cf88572fa282068570e893580dad8c388e591547418c223daad92d644",
        ),
        (
            "tools",
            5_000,
            512,
            "e6a5360b6f27df987c6cadb76d1d2c47bda6f23e89e2bc6905d846030c289504",
        ),
        (
            "polish",
            2_048,
            512,
            "5b627235f17f3c23fdf6f60f4890c385946a69898ef44d72450505c92975daed",
        ),
        (
            "repeat",
            1_024,
            256,
            "bc2caeca88ad683a1a5548e1950f2eacc4b017ae27e3f63fdce77f02dde9f198",
        ),
        (
            "c-python",
            4_096,
            512,
            "1bccb14cca4f90ec183f314dc0e52fd36118fb9cf83a23943b22d290f662a4c3",
        ),
        (
            "c-shell",
            6_144,
            512,
            "0390807bb0ec6de2c4da8a809f30d24bc0ac3e01a0d3e7b3672229d8e0d4923a",
        ),
        (
            "c-web",
            8_192,
            512,
            "ae1e30305b334968a10b43be943f8a7c39d07fa283d551cb142a96edd8a06d7e",
        ),
        (
            "code",
            8_192,
            512,
            "48111b32cffd64ade886dda6bca2b21c3aae1bc029795d65858fd09aec11dedb",
        ),
        (
            "c-jslib",
            10_240,
            512,
            "eb525d04169483d0109b62ac1eb17f127f89c080ab362d5edfa26b69a5b83ee4",
        ),
        (
            "c-c",
            12_288,
            512,
            "38627eac11f610847e6dbb6e8e7eac9a11f5606cca0f0da7bdc4e324b886d2f4",
        ),
        (
            "c-cpp",
            16_384,
            512,
            "11c0aedf8770a3800dd7a58efa94b5c1b48751e831cfa8d9ed29d9e5206cd462",
        ),
        (
            "c-metal",
            20_480,
            512,
            "a1d8eaa1944ca000341e2a0691b703175b2bb995807ce66ba09664f3c5964f1e",
        ),
        (
            "c-rustlong",
            27_648,
            512,
            "4dac8888dade07b0c365d32b6ec06ee5d7576fada47a27f132e4187f3cafb44b",
        ),
    ];
    const ORDINARY: usize = 8;

    /// The tokens of a forced text, held to their digest. Nothing where this tree has no such file.
    pub(super) fn text(
        (name, prompt, scored, digest): (&str, usize, usize, &str),
    ) -> Option<Vec<u32>> {
        use sha2::{Digest, Sha256};
        let raw = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../evidence/TF-P02-142/raw"
        );
        let places = ["quality", "guard-code-texts-20261227"];
        let read = |place: &str| std::fs::read_to_string(format!("{raw}/{place}/{name}.ids")).ok();
        let ids = places.into_iter().find_map(read)?;
        let ids: Vec<_> = ids
            .trim()
            .trim_end_matches(',')
            .split(',')
            .take(prompt + scored)
            .collect();
        let own = Sha256::digest(ids.join(",").as_bytes());
        let own: String = own.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(own, digest, "the tokens of {name}");
        Some(ids.iter().map(|id| id.parse().unwrap()).collect())
    }

    /// What a row says of the token that the text has next.
    #[derive(Clone, Copy)]
    struct Weighed {
        /// The negative logarithm of its probability, in FP64 over every score of the row.
        loss: f64,
        best: u32,
        /// How far the best score lies over the second.
        margin: f32,
    }

    fn weighed(span: &NanoSpan, pick: [u32; 4], next: u32) -> Weighed {
        let (best, scores) = kept(span, pick);
        let others = scores
            .iter()
            .enumerate()
            .filter(|(id, _)| *id != best as usize);
        let second = others.map(|(_, score)| *score).fold(f32::MIN, f32::max);
        let loss = log_sum(&scores) - f64::from(scores[next as usize]);
        assert!(loss.is_finite() && loss > -1e-9, "a loss of {loss}");
        Weighed {
            loss,
            best,
            margin: scores[best as usize] - second,
        }
    }

    /// Read a prompt from a fresh seat, and then the rest of the text a row at a time: as rows of a prompt, or as decode rows.
    fn forced(seats: &mut Seats, ids: &[u32], prompt: usize, decodes: bool) -> Vec<Weighed> {
        let tokens: Vec<_> = ids.iter().map(|&id| RowToken::Id(id)).collect();
        seats.fresh(0);
        let pick = seats.call(&[(0, &tokens[..prompt])])[0];
        let mut rows = vec![weighed(&seats.span, pick, ids[prompt])];
        for position in prompt..ids.len() - 1 {
            let pick = if decodes {
                let token = SpanToken::Id(ids[position]);
                let row = SpanRow {
                    seat: 0,
                    position,
                    token,
                };
                seats.span.step(&[row]).unwrap()[0]
            } else {
                seats.call(&[(0, &tokens[position..=position])])[0]
            };
            rows.push(weighed(&seats.span, pick, ids[position + 1]));
        }
        assert_eq!(seats.span.position(0), ids.len() - 1);
        assert!(seats.span.stands_whole(0).unwrap());
        rows
    }

    /// **What the next token of a text costs behind a prompt of rounded rows**, against the exact plan over the same tokens. Every seat
    /// starts fresh, and the rows behind the prompt are once rows of the prompt and once decode rows. The bar is that of
    /// `ADR-0050-amendment-2026-12-23-nano-matrix-units-by-default.md`: on each of the two sets 0.5 % over the exact sum.
    #[test]
    #[ignore = "opens card 0, reads NemoChonk Nano's original release twice and 8,447 rows of text three times"]
    fn the_release_costs_its_texts_what_exact_rows_do() {
        let texts: Option<Vec<_>> = TEXTS.iter().map(|own| text(*own)).collect();
        let Some(texts) = texts else {
            skipped!("nothing was compared, the forced texts are not in this tree");
            return;
        };
        let original = tests::read_target("whole/release");
        let window = texts.iter().map(Vec::len).max().unwrap();
        let window = window.next_multiple_of(POSITIONS);
        let read = |(prompts, slices): (Prompts, usize),
                    arms: &[(&str, bool)]|
         -> Vec<Vec<Vec<Weighed>>> {
            let span = release_for(&original, prompts, ([1, window], slices));
            let mut seats = Seats {
                span,
                count: 1,
                window,
            };
            let arms = arms.iter().map(|&(arm, decodes)| {
                let own = TEXTS
                    .iter()
                    .zip(&texts)
                    .map(|(&(name, prompt, scored, _), ids)| {
                        let began = std::time::Instant::now();
                        let rows = forced(&mut seats, ids, prompt, decodes);
                        assert_eq!(rows.len(), scored);
                        for (row, own) in rows.iter().enumerate() {
                            let (at, next) = (prompt + row, ids[prompt + row]);
                            let Weighed { loss, best, margin } = own;
                            println!(
                                "row {arm} {name} {prompt} {at} {next} {best} {margin} {loss:.12e}"
                            );
                        }
                        let took = began.elapsed().as_secs_f64();
                        println!("read {arm} {name} {prompt} {scored} in {took:.1} s");
                        rows
                    });
                own.collect()
            });
            arms.collect()
        };
        // one target at a time has room on the card
        // the long prompts run four blocks a pass
        let rounded = read(
            (Prompts::Rounded, 4),
            &[("prompt", false), ("behind", true)],
        );
        let exact = read((Prompts::Exact, 1), &[("exact", true)]);
        let sum = |rows: &[Weighed]| rows.iter().map(|row| row.loss).sum::<f64>();
        let mut over = Vec::new();
        for (arm, rows) in ["prompt", "behind"].into_iter().zip(&rounded) {
            for (set, cases) in [("ordinary", 0..ORDINARY), ("code", ORDINARY..TEXTS.len())] {
                let mut sums = [0.; 2];
                for case in cases {
                    let (name, prompt, scored, _) = TEXTS[case];
                    let own = [sum(&exact[0][case]), sum(&rows[case])];
                    let more = (own[1] / own[0] - 1.) * 100.;
                    println!(
                        "sum {arm} {name} {prompt} {scored} {:.6} {:.6} {more:+.3} %",
                        own[0], own[1]
                    );
                    sums = [sums[0] + own[0], sums[1] + own[1]];
                }
                let more = (sums[1] / sums[0] - 1.) * 100.;
                println!("set {arm} {set} {:.6} {:.6} {more:+.3} %", sums[0], sums[1]);
                over.push((arm, set, more));
            }
        }
        for (arm, set, more) in over {
            assert!(more <= 0.5, "{arm}, {set}: {more} % over the exact rows");
        }
    }

    /// **A weight or a scale outside the products' domain ends the load before anything reads it.** The load takes no chunk behind it and
    /// makes no target, and the card has its memory back. The same values where the exact products read them are taken.
    #[test]
    #[ignore = "opens card 0 and allocates a whole target (59 GB) eight times"]
    fn a_value_outside_the_domain_makes_no_target() {
        let made = directory(BF16);
        let word = |value: f32| ((value.to_bits() >> 16) as u16).to_le_bytes().to_vec();
        let cases: [(&str, bool, Vec<u8>, bool); 8] = [
            ("blk.0.attn_q.weight", false, word(64.), false),
            ("blk.0.attn_q.weight", true, word(-64.), false),
            ("blk.20.ffn_latent_up.weight", true, word(f32::NAN), false),
            ("blk.20.ffn_up_exps.weight", false, vec![179], false),
            ("blk.20.ffn_down_exps.weight", false, vec![233], false),
            ("blk.0.attn_q.weight", true, word(63.75), true),
            ("blk.20.ffn_up_exps.weight", false, vec![178], true),
            ("output.weight", false, word(64.), true),
        ];
        let before = free();
        for (name, last, value, taken) in cases {
            let at = made.iter().position(|t| t.name == name).unwrap();
            let tensor = &made[at];
            // the piece with the value, and one behind it
            let count = tensor.bytes().div_ceil(LEAF as u64) as usize;
            let number = if last { count - 1 } else { 0 };
            let mut bytes = leaf(tensor, at as u64, number);
            let place = if last { bytes.len() - value.len() } else { 0 };
            bytes[place..place + value.len()].copy_from_slice(&value);
            let other = made
                .iter()
                .position(|t| t.name == "blk.1.attn_q.weight")
                .unwrap();
            let next = leaf(&made[other], other as u64, 0);
            let mut leaves = no_leaves(&made);
            leaves[at][number] = chunk_leaves(&bytes)[0];
            leaves[other][0] = chunk_leaves(&next)[0];
            let sealed = Sealed::of_release(&made, leaves.clone());
            let card = Driver::load().unwrap().open(0).unwrap();
            let limit = card.free_memory().unwrap();
            let context = sealed.context();
            let asked = Asked::of(tests::seat(WINDOW), Prompts::Rounded);
            let mut upload = asked.open((&context, &sealed.metadata), (&card, limit));
            let mut give = |at: usize, number: usize, bytes: &[u8]| {
                let place = (number * LEAF) as u64;
                let own = (bytes, &leaves[at][number..=number]);
                put(&mut upload, &sealed.manifest, (&made[at], place), own)
            };
            let found = give(at, number, &bytes);
            let behind = give(other, 0, &next);
            if taken {
                found.unwrap();
                behind.unwrap();
            } else {
                let why = found.unwrap_err().0;
                assert!(why.contains(name) && why.contains("domain"), "{why}");
                assert!(behind.unwrap_err().0.contains("after a refused chunk"));
                let end = upload.finish(&sealed.manifest).err().unwrap();
                assert!(end.0.contains("after a refused chunk"), "{}", end.0);
            }
            drop(card);
        }
        let after = free();
        println!("free before {before}, behind the loads {after} bytes");
        assert!(after + (2 << 30) > before);
    }

    /// The made release under the plan that rounds a prompt's rows, with [`SEATS`] seats in blocks of their own.
    pub(crate) fn rounded_target() -> Option<(NanoSpan, usize)> {
        let (span, _) = open(&sealed_release(), Prompts::Rounded)?;
        Some((span, SEATS))
    }

    /// A load that no program could run asks the card for nothing.
    #[test]
    #[ignore = "opens card 0"]
    fn a_refused_type_takes_no_memory_of_the_card() {
        let mut made = directory(BF16);
        let table = made.iter_mut().find(|t| t.name == "token_embd.weight");
        table.unwrap().ggml = 13;
        let sealed = Sealed::blank(&made);
        let card = Driver::load().unwrap().open(0).unwrap();
        let limit = card.free_memory().unwrap();
        let address = sealed.manifest.content_address().unwrap();
        let refused = NanoTargetUpload::open(
            &sealed.context(),
            &address,
            &sealed.metadata,
            &[Arc::clone(&card)],
            &[u64::MAX],
            u64::MAX,
            tests::seat(WINDOW),
        );
        let refused = refused.err().unwrap().0;
        assert!(
            refused.contains("token_embd.weight in type 13"),
            "{refused}"
        );
        let taken = limit.saturating_sub(card.free_memory().unwrap());
        assert!(taken < 1 << 30, "a refused load took {taken} bytes");
    }
}
