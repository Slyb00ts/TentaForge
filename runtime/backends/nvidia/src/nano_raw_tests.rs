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
    NEMOCHONK_BINDING_ID, NEMOCHONK_PROFILE_NAME, NanoSourceSpan, NemoChonkMetadata,
    ResidentMetadata, ResidentProfile, TREE_CHUNK_BYTES, nemochonk_manifest,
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
        let mut end = 64;
        let spans = made.iter().zip(&leaves).map(|(tensor, leaves)| {
            let offset = end;
            end += tensor.bytes();
            NanoSourceSpan {
                name: tensor.name.clone(),
                dimensions: tensor.dimensions.clone(),
                offset,
                length: tensor.bytes(),
                ggml_type: tensor.ggml,
                digest: source_tree_digest(tensor.bytes(), leaves).unwrap(),
            }
        });
        let spans = spans.collect();
        let members = vec![(end, [6; 32])];
        let snapshot = hash("model-snapshot", 2, [1; 32]);
        let resident =
            nemochonk_resident_metadata(snapshot, NemoChonkMetadata::Gguf(members), spans).unwrap();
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
        let leaves = made.iter().map(|tensor| {
            let count = tensor.bytes().div_ceil(TREE_CHUNK_BYTES);
            vec![[13; 32]; usize::try_from(count).unwrap()]
        });
        Self::of(made, leaves.collect())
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
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod on_a_card {
    use super::*;
    use crate::driver::{Driver, pinned_live_bytes};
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

    /// The made file with a trunk of that type under the digests of its own bytes.
    fn sealed(trunk: u32) -> (Vec<Made>, Sealed) {
        let made = directory(trunk);
        let digests = made.iter().zip(0..).map(|(tensor, id)| {
            let mut digests = Vec::new();
            pieces(tensor, id, |_, _, own| digests.extend(own));
            digests
        });
        let digests = digests.collect();
        let sealed = Sealed::of(&made, digests);
        (made, sealed)
    }

    /// The made target on card 0, and the bytes of the host that its load registers. Nothing where the card lacks the room.
    fn open((made, sealed): &(Vec<Made>, Sealed), coded_prompt: bool) -> Option<(NanoSpan, u64)> {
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
        let window = WINDOW.div_ceil(POSITIONS);
        let plan = NanoSeatPlan {
            places: NanoSeatPlaces {
                seats: SEATS,
                window,
                blocks: SEATS * window,
                copies: 4,
                grows: false,
            },
            coded_prompt,
            copies: COPIES,
            tries: true,
            ..tests::seat(WINDOW)
        };
        let priced = plan.required_bytes(&sealed.manifest, &[limit], 8 << 30);
        let priced = priced.unwrap().0[0];
        let registers: u64 = plan.registered_pieces().iter().sum();
        let pinned = pinned_live_bytes();
        let address = sealed.manifest.content_address().unwrap();
        let mut upload = NanoTargetUpload::open(
            &sealed.context(),
            &address,
            &sealed.metadata,
            &[Arc::clone(&card)],
            &[limit],
            8 << 30,
            plan,
        )
        .unwrap();
        for (tensor, id) in made.iter().zip(0..) {
            let to = sealed.manifest.tensors.iter();
            let to = to.clone().find(|to| to.name == tensor.name).unwrap();
            pieces(tensor, id, |at, bytes, digests| {
                let (component, hash) = if tensor.dimensions.len() == 1 {
                    (COMPONENT_CONSTANTS, chunk_hash(bytes).unwrap())
                } else {
                    let hash = write_tree_hash(bytes.len() as u64, &digests).unwrap();
                    (COMPONENT_WEIGHTS, hash)
                };
                upload.put(component, to.offset + at, bytes, &hash).unwrap();
            });
        }
        let mut span = upload.finish(&sealed.manifest).unwrap();
        let taken = limit - card.free_memory().unwrap();
        let pinned = pinned_live_bytes() - pinned;
        println!("registers {pinned} bytes of the host, priced {registers}");
        assert_eq!(pinned, registers, "registered bytes against their price");
        println!("coded {coded_prompt}: priced {priced}, the card gave {taken}");
        for seat in 0..SEATS {
            span.take(seat).unwrap();
            let blocks: Vec<_> = (0..window).map(|n| (n * SEATS + seat) as u32).collect();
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
        let said = |file: &_, coded| {
            let began = std::time::Instant::now();
            let (mut span, pinned) = open(file, coded)?;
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
            println!("coded {coded}: open in {opened:.1} s, all in {all:.1} s");
            Some((said, pinned))
        };
        let file = sealed(BF16);
        let Some((raw, pinned)) = said(&file, false) else {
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
        let blocks = said(&sealed(Q8_0), false).unwrap();
        assert!(raw == blocks.0, "other bits than the same numbers in Q8_0");
        assert_eq!(pinned, blocks.1, "bytes of the host that a load registers");
        // Under the coded plan the experts alone read codes of a raw trunk's prompt.
        // Its decode rows read none, so they are those of the exact plan.
        let coded = said(&file, true).unwrap();
        assert!(
            coded.0.1 == raw.1,
            "decode rows under another plan of the prompt"
        );
    }

    /// The published release on card 0 through the server's own reader, with four seats, and the bytes that its load took.
    fn release(original: &OriginalModelProduction) -> NanoSpan {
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
        let window = WINDOW.div_ceil(POSITIONS);
        let plan = NanoSeatPlan {
            places: NanoSeatPlaces {
                seats: 4,
                window,
                blocks: 4 * window,
                copies: 4,
                grows: false,
            },
            copies: NanoCopies {
                turned: true,
                spans: false,
            },
            tries: true,
            ..tests::seat(WINDOW)
        };
        let coded = NanoCodeReach::of(&manifest.tensors);
        assert_eq!((coded.projections, coded.spans, coded.turns), (0, 0, 0));
        assert_eq!(coded.experts, 28);
        let priced = plan.required_bytes(manifest, &[limit], 8 << 30).unwrap();
        let registers: u64 = plan.registered_pieces().iter().sum();
        let pinned = pinned_live_bytes();
        let (address, cards) = (manifest.content_address().unwrap(), [Arc::clone(&card)]);
        let metadata = produced.metadata();
        let mut upload = NanoTargetUpload::open(
            &context,
            &address,
            metadata,
            &cards,
            &[limit],
            8 << 30,
            plan,
        )
        .unwrap();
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
        println!("priced {priced:?}, registers {registers}");
        for seat in 0..4 {
            span.take(seat).unwrap();
            let blocks: Vec<_> = (0..window).map(|n| (n * 4 + seat) as u32).collect();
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

    /// **The release's own weights answer the reference**, on the exact plan, the only one the release is served with. Sixteen
    /// tokens of a conversation go through the model a decode row at a time and as prompts of every length. The values are those
    /// of an independent run on a CPU in FP64 over the same files.
    #[test]
    #[ignore = "opens card 0 and reads NemoChonk Nano's original release, 63 GB"]
    fn the_release_answers_the_reference() {
        const HELLO: [u32; 16] = [
            1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 4,
        ];
        /// A length, the token picked behind it, and the logarithm of the sum over its scores.
        const REFERENCE: [(usize, u32, f64); 3] = [
            (1, 1035, 13.314_596_186),
            (3, 4803, 15.121_605_452),
            (16, 34, 35.501_098_474),
        ];
        const SECOND: f64 = 16.449_569;
        let mut span = release(&tests::read_target("whole/release"));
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
