// =============================================================================
// File: release_nemochonk_tests.rs
// Description: Tests of NemoChonk Nano's original release: the map over the published directory, every refusal, the admission of small shards, and the whole release where a machine holds it.
// Example: cargo test -p tenta-model-formats --lib release::nemochonk
// =============================================================================

use super::*;
use crate::release::{ShardBytes, quark_mxfp4_blocks};
use std::path::PathBuf;
use tenta_execution_artifact::{NanoRelease, chunk_leaves, source_tree_digest};

/// A directory of a test's own, removed with it.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("tenta-nano-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, bytes: &[u8]) {
        std::fs::write(self.0.join(name), bytes).unwrap();
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn refusal<T>(result: Result<T, ReleaseError>) -> String {
    match result {
        Ok(_) => panic!("admitted"),
        Err(error) => error.to_string(),
    }
}

/// Every tensor of the published release, laid out over `shards` files in the order the map asks for them.
fn published(shards: usize) -> Vec<Source> {
    let mut sources: Vec<Source> = Vec::new();
    let mut ends = vec![0_u64; shards];
    place_all(&mut |name, dtype, shape| {
        let width = match dtype {
            Dtype::Bf16 => 2,
            Dtype::F32 => 4,
            _ => 1,
        };
        let shard = sources.len() * shards / 60_861;
        let length = shape.iter().product::<u64>() * width;
        let offset = ends[shard];
        ends[shard] += length;
        sources.push(Source {
            name: name.to_owned(),
            shard,
            offset,
            length,
            dtype,
            shape: shape.to_vec(),
        });
        Ok((shard, offset, length))
    })
    .unwrap();
    sources
}

/// **The map asks for the 60,861 tensors and the 63,283,851,710 bytes the published index states**, and gives the 1,048
/// tensors of the profile's directory.
#[test]
fn the_map_covers_the_published_directory() {
    let sources = published(4);
    assert_eq!(sources.len(), 60_861);
    assert_eq!(
        sources.iter().map(|source| source.length).sum::<u64>(),
        63_283_851_710
    );
    let count = |start: &str| sources.iter().filter(|s| s.name.starts_with(start)).count();
    assert_eq!(count("mtp_"), 2_081);
    assert_eq!(
        count("vision_") + count("patch_merger.") + count("pre_mm_"),
        276
    );

    let Streams {
        tensors,
        segments,
        total,
        prediction,
    } = target_of(&sources).unwrap();
    let head = NanoMtpHead::from_release().unwrap();
    assert_eq!(prediction.len(), 27);
    for ((name, start, rows), own) in head.tensors().into_iter().zip(&prediction) {
        assert_eq!(own.segments[0].start, start, "{name}");
        let mut next = start;
        for piece in &own.segments {
            assert_eq!(piece.start, next, "{name}");
            next += piece.length;
        }
        assert_eq!(next - start, rows.bytes(), "{name}");
        assert_eq!(own.length, rows.bytes(), "{name}");
        assert!(own.leaves.is_empty());
    }
    assert_eq!(tensors.len(), 1_048);
    assert!(tensors.is_sorted_by(|a, b| a.name < b.name));
    let mut end = 0;
    for tensor in &tensors {
        assert_eq!(tensor.relative_offset, u64::next_multiple_of(end, 32));
        end = tensor.relative_offset + tensor.byte_len;
        let (block, size) = tensor.quantization.storage();
        let elements = tensor.dimensions.iter().product::<u64>();
        assert_eq!(elements / block * size, tensor.byte_len, "{}", tensor.name);
    }
    assert_eq!(end, total);
    for pair in segments.windows(2) {
        assert!(pair[0].start + pair[0].length <= pair[1].start);
    }
    // the target reads each byte of its sources once: a tensor as long as what it is made of, or widened from it
    let header = GgufHeader {
        version: 3,
        file_len: total,
        data_offset: 0,
        metadata: target_metadata().entries,
        arrays: target_metadata().arrays,
        tensors,
    };
    let why = crate::validate_nemochonk_directory("target", &[&header]).unwrap_err();
    assert_eq!(
        why, "unexpected or missing tokenizer.ggml.model",
        "all before the tokenizer holds"
    );
}

/// **A block's experts carry their mixer's number and a dense feed-forward its own**, read off the pattern by hand.
#[test]
fn blocks_name_the_producers_sublayers() {
    let blocks = sublayers();
    assert_eq!(blocks.len(), 40);
    for (block, sublayers) in [
        (0, (0, 1)),
        (1, (2, 3)),
        (2, (4, 4)),
        (3, (5, 5)),
        (4, (7, 7)),
        (7, (12, 12)),
        (36, (64, 64)),
        (37, (66, 66)),
        (38, (68, 69)),
        (39, (70, 71)),
    ] {
        assert_eq!(blocks[block], sublayers, "block {block}");
    }
    assert!(PARAMETERS.contains(&format!("\"hybrid_layer_pattern\":\"{PATTERN}\"")));
    // the schedule of the profile says the same of every block
    for (block, &(mixer, feed_forward)) in blocks.iter().enumerate() {
        let kinds = PATTERN.as_bytes();
        let [attention, dense, expert] = layer_widths(block);
        assert_eq!(kinds[mixer] == b'*', attention == 1);
        assert_eq!(kinds[feed_forward] == b'-', dense > 0);
        assert_eq!(kinds.get(mixer + 1) == Some(&b'E'), expert > 0);
    }
}

/// **A missing, unknown, repeated, misshapen or mistyped tensor is refused by name**, whether the target reads it or not.
#[test]
fn another_directory_is_refused_by_the_tensor_that_differs() {
    let good = published(4);
    for name in [
        "layers.5.experts.511.w2.weight_scale",
        "layers.0.attention.v_conv1d.weight",
        "layers.5.attention.wq.qscale_weight",
        "mtp_layers.0.experts.0.w1.weight",
        "mtp_linear.weight",
        "vision_encoder.transformer.layers.29.feed_forward.w3.weight",
    ] {
        let at = good.iter().position(|source| source.name == name).unwrap();
        let changed = |change: &dyn Fn(&mut Vec<Source>)| {
            let mut sources = good.clone();
            change(&mut sources);
            refusal(target_of(&sources))
        };
        let missing = changed(&|sources| drop(sources.remove(at)));
        assert_eq!(missing, format!("the release holds no {name:?}"));
        for why in [
            changed(&|sources| sources[at].dtype = Dtype::F16),
            changed(&|sources| sources[at].shape.push(1)),
            changed(&|sources| sources[at].shape[0] += 1),
        ] {
            assert!(why.starts_with(&format!("{name:?} is ")), "{why}");
        }
        let twice = changed(&|sources| sources.push(sources[at].clone()));
        assert_eq!(twice, format!("two shards hold {name:?}"));
    }
    let mut more = good;
    more[0].name.clone_into(&mut String::new());
    more.push(Source {
        name: "layers.6.gate.weight".into(),
        ..more[0].clone()
    });
    let why = refusal(target_of(&more));
    assert_eq!(
        why,
        "the release holds an unknown tensor \"layers.6.gate.weight\""
    );
}

/// **`params.json` is held to the published one, key by key.** Its layout and a number's spelling are free.
#[test]
fn other_parameters_are_refused_by_their_place() {
    check_parameters(PARAMETERS.as_bytes()).unwrap();
    let with = |from: &str, to: &str| {
        assert!(PARAMETERS.contains(from), "{from}");
        check_parameters(PARAMETERS.replacen(from, to, 1).as_bytes())
    };
    with("\"norm_eps\":1e-05", "\"norm_eps\": 0.00001").unwrap();
    for (from, to, why) in [
        (
            "\"max_forget\":0.1",
            "\"max_forget\":0.2",
            "retention: max_forget is not",
        ),
        (
            "\"sharing\":null",
            "\"sharing\":\"off\"",
            "mtp: dsa: sharing is not",
        ),
        (
            "\"experts_fake_quant\":\"mxfp4\"",
            "\"experts_fake_quant\":null",
            "experts_fake_quant is not",
        ),
        (
            "\"tied_embeddings\":false",
            "\"tied_embeddings\":true",
            "tied_embeddings is not",
        ),
        ("\"dim\":3072,", "", "holds no \"dim\""),
        (
            "\"dim\":3072,",
            "\"dim\":3072,\"extra\":null,",
            "holds an unknown key \"extra\"",
        ),
        (
            "\"n_v_heads\":24",
            "\"n_v_heads\":24,\"x\":1",
            "gdp holds an unknown key \"x\"",
        ),
        ("\"dim\":3072,", "\"dim\":3072,\"dim\":3072,", "duplicate"),
        ("\"dim\":3072", "\"dim\":\"3072\"", "dim is not"),
    ] {
        let refused = refusal(with(from, to));
        assert!(refused.to_lowercase().contains(why), "{refused}");
    }
}

/// **A parameter is compared as the decimal number it spells.** Other spellings of one value pass. A value that only
/// rounds to the same `f64` is another one.
#[test]
fn a_parameter_is_compared_without_rounding() {
    let with = |from: &str, to: &str| {
        assert!(PARAMETERS.contains(from), "{from}");
        check_parameters(PARAMETERS.replacen(from, to, 1).as_bytes())
    };
    let (width, forget) = ("\"dim\":3072", "\"max_forget\":0.1");
    for same in ["3072.0", "3.072e3", "3072000E-3", "307.2e+1"] {
        with(width, &format!("\"dim\":{same}")).unwrap();
    }
    for same in ["1e-1", "0.10", "0.01E1", "100e-3"] {
        with(forget, &format!("\"max_forget\":{same}")).unwrap();
    }
    for other in ["3072.0000000000000001", "3071.99999999999999999"] {
        assert_eq!(other.parse::<f64>(), Ok(3072.0));
        let why = refusal(with(width, &format!("\"dim\":{other}")));
        assert!(why.contains("dim is not"), "{why}");
    }
    for other in ["0.100000000000000001", "0.09999999999999999999"] {
        assert_eq!(other.parse::<f64>(), Ok(0.1));
        let why = refusal(with(forget, &format!("\"max_forget\":{other}")));
        assert!(why.contains("max_forget is not"), "{why}");
    }
    for other in ["-0.1", "0", "1", "1e-2", "0.1e99999999999999999999"] {
        let why = refusal(with(forget, &format!("\"max_forget\":{other}")));
        assert!(why.contains("max_forget is not"), "{why}");
    }
    assert_eq!(decimal("-0.0e7"), decimal("0"));
    assert_ne!(decimal("1e400"), decimal("1e401"));
}

/// **Every MXFP4 scale of the published release is a `U8` tensor whose NaN is refused**, and so is a scale whose product
/// with a code could leave binary32.
#[test]
fn every_published_scale_is_checked() {
    let sources = published(4);
    let bytes = || sources.iter().filter(|source| source.dtype == Dtype::U8);
    let scales = bytes().filter(|source| source.name.ends_with(".weight_scale"));
    assert_eq!((bytes().count(), scales.clone().count()), (59_392, 29_696));
    for scale in scales {
        for refused in [0xff, 0xfe, 0xfd] {
            let why = refusal(admit::check_numbers(scale, &[0, refused, 1]));
            assert!(why.contains(&scale.name), "{why}");
        }
        admit::check_numbers(scale, &[0, 0xfc]).unwrap();
    }
}

/// **The index names plain shards, 1 to 64, and nothing else.**
#[test]
fn an_index_outside_its_bounds_is_refused() {
    let of = |body: &str| named_shards(body.as_bytes());
    let good = of(
        r#"{"metadata":{"total_size":0},"weight_map":{"b":"2.safetensors","c":"1.safetensors","a":"2.safetensors"}}"#,
    );
    let two = [
        ("1.safetensors", vec!["c"]),
        ("2.safetensors", vec!["a", "b"]),
    ];
    let two = two.map(|(shard, names)| {
        (
            shard.to_owned(),
            names.iter().map(|n| (*n).to_owned()).collect(),
        )
    });
    assert_eq!(good.unwrap(), Vec::from(two));
    for shard in [
        "../a.safetensors",
        "/a.safetensors",
        "a\\\\b.safetensors",
        ".a.safetensors",
        "a.bin",
        "",
        "c:a.safetensors",
    ] {
        let why = refusal(of(&format!(r#"{{"weight_map":{{"t":"{shard}"}}}}"#)));
        assert!(
            why.contains("no safetensors file of the directory"),
            "{why}"
        );
    }
    for body in [
        r#"{"weight_map":{}}"#,
        "{}",
        r#"{"weight_map":{"a":1}}"#,
        r#"{"weight_map":{"a":"a.safetensors"},"x":1}"#,
        "[]",
        "",
    ] {
        assert!(of(body).is_err(), "{body}");
    }
    let many = |tensors: usize, shards: usize| {
        let entry = |at: usize| format!("\"t{at}\":\"{}.safetensors\"", at % shards);
        let entries = (0..tensors).map(entry).collect::<Vec<_>>().join(",");
        of(&format!("{{\"weight_map\":{{{entries}}}}}"))
    };
    assert_eq!(many(64, 64).unwrap().len(), 64);
    assert!(many(65, 65).is_err());
    assert!(many(INDEX_ENTRIES, 4).is_ok());
    assert!(many(INDEX_ENTRIES + 1, 4).is_err());
}

/// A vocabulary of the release's size: single bytes, then strings of three.
fn tekken(change: &dyn Fn(String) -> String) -> Vec<u8> {
    use std::fmt::Write;
    let encode = |bytes: &[u8]| {
        const DIGITS: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let word = bytes
            .iter()
            .fold(0_u32, |word, byte| word << 8 | u32::from(*byte))
            << (8 * (3 - bytes.len()));
        (0..4)
            .map(|at| {
                if at > bytes.len() {
                    '='
                } else {
                    DIGITS[(word >> (18 - 6 * at) & 63) as usize] as char
                }
            })
            .collect::<String>()
    };
    let mut body = String::from("{\"config\":{\"pattern\":");
    let split = tekken_split().replace('\\', "\\\\");
    write!(
        body,
        "\"{split}\",\"num_vocab_tokens\":262144,\"default_vocab_size\":262144,"
    )
    .unwrap();
    body.push_str("\"default_num_special_tokens\":1000,\"version\":\"v15\"},\"image\":{},\"model_settings_builder\":{},");
    body.push_str("\"special_tokens\":[");
    for id in 0..1_000 {
        let name = match id {
            0 => "<unk>".to_owned(),
            1 => "<s>".to_owned(),
            2 => "</s>".to_owned(),
            11 => "<pad>".to_owned(),
            other => format!("<SPECIAL_{other}>"),
        };
        let comma = if id == 0 { "" } else { "," };
        write!(
            body,
            "{comma}{{\"rank\":{id},\"token_str\":\"{name}\",\"is_control\":{}}}",
            id != 34
        )
        .unwrap();
    }
    body.push_str("],\"vocab\":[");
    for rank in 0..261_144_u32 {
        let bytes = if rank < 256 {
            vec![rank as u8]
        } else {
            rank.to_be_bytes()[1..].to_vec()
        };
        let comma = if rank == 0 { "" } else { "," };
        write!(
            body,
            "{comma}{{\"rank\":{rank},\"token_bytes\":\"{}\",\"token_str\":null}}",
            encode(&bytes)
        )
        .unwrap();
    }
    body.push_str("]}");
    change(body).into_bytes()
}

fn tekken_split() -> String {
    // the published expression, spelled here a second time
    String::from(
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    )
}

/// **The tokenizer's file is read in full or refused.** Every reserved token is a control token, `is_control` or not.
#[test]
fn a_tokenizer_of_another_version_order_or_spelling_is_refused() {
    let read = |change: &dyn Fn(String) -> String| {
        let mut metadata = Metadata::default();
        tekken::tekken_tokenizer(&tekken(change), &mut metadata).map(|()| metadata)
    };
    let good = read(&|body| body).unwrap();
    let array = |key: &str| &good.arrays.iter().find(|(name, _)| name == key).unwrap().1;
    let MetadataArray::Int32(types) = array("tokenizer.ggml.token_type") else {
        panic!("types");
    };
    assert!(
        types[..1_000].iter().all(|kind| *kind == 3)
            && types[1_000..].iter().all(|kind| *kind == 1)
    );
    let MetadataArray::String(tokens) = array("tokenizer.ggml.tokens") else {
        panic!("tokens");
    };
    assert_eq!(tokens.len(), 262_144);
    assert_eq!(
        (&*tokens[2], &*tokens[1_000 + 65]),
        (&b"</s>"[..], &b"A"[..])
    );
    let format = good
        .entries
        .iter()
        .find(|entry| entry.key == "tokenizer.chat_format")
        .unwrap();
    assert_eq!(
        format.value,
        crate::MetadataValue::String("mistral-tekken-v15".into())
    );

    let cases: [(&str, &str, &str); 12] = [
        ("\"version\":\"v15\"", "\"version\":\"v13\"", "version v15"),
        ("{1,2}| ?", "{1,2}|  ?", "tekken-num3 split"),
        (
            "\"num_vocab_tokens\":262144",
            "\"num_vocab_tokens\":262145",
            "vocabulary size",
        ),
        ("\"image\":{},", "", "holds no \"image\""),
        (
            "\"image\":{},",
            "\"image\":{},\"audio\":{},",
            "unknown key \"audio\"",
        ),
        ("<SPECIAL_35>", "<SPECIAL_36>", "reserved token 36"),
        ("\"</s>\"", "\"<eos>\"", "token 2 is not </s>"),
        (
            "{\"rank\":7,\"token_str\"",
            "{\"rank\":8,\"token_str\"",
            "reserved token 7",
        ),
        (
            "{\"rank\":300,\"token_bytes\"",
            "{\"rank\":301,\"token_bytes\"",
            "rank 300",
        ),
        ("\"QQ==\"", "\"Qg==\"", "rank 66's bytes twice"),
        ("\"QQ==\"", "\"QUE=\"", "rank 65 is not a single byte"),
        (
            "\"QQ==\"",
            "\"Q===\"",
            "rank 65 is out of order or not base64",
        ),
    ];
    std::thread::scope(|scope| {
        for (from, to, why) in cases {
            let read = &read;
            scope.spawn(move || {
                let refused = refusal(read(&|body| {
                    assert!(body.contains(from), "{from}");
                    body.replacen(from, to, 1)
                }));
                assert!(refused.contains(why), "{refused}, not {why}");
            });
        }
    });
}

/// Writes the published directory with sparse shards: every header, no tensor's bytes.
fn write_published(directory: &Scratch) {
    use std::io::Write;
    let sources = published(4);
    let mut map = Vec::new();
    for shard in 0..4 {
        let own = sources.iter().filter(|source| source.shard == shard);
        let mut entries = Vec::new();
        let name = format!("consolidated-0000{}-of-00004.safetensors", shard + 1);
        let mut end = 0;
        for source in own {
            let kind = match source.dtype {
                Dtype::Bf16 => "BF16",
                Dtype::F32 => "F32",
                _ => "U8",
            };
            end = source.offset + source.length;
            entries.push(format!(
                "\"{}\":{{\"dtype\":\"{kind}\",\"shape\":{:?},\"data_offsets\":[{},{end}]}}",
                source.name, source.shape, source.offset
            ));
            map.push(format!("\"{}\":\"{name}\"", source.name));
        }
        let header = format!("{{{}}}", entries.join(","));
        let mut file = File::create(directory.0.join(name)).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.set_len(8 + header.len() as u64 + end).unwrap();
    }
    directory.write(
        INDEX,
        format!(
            "{{\"metadata\":{{\"total_size\":1}},\"weight_map\":{{{}}}}}",
            map.join(",")
        )
        .as_bytes(),
    );
    directory.write(PARAMS, PARAMETERS.as_bytes());
    directory.write(TOKENIZER, &tekken(&|body| body));
}

/// **The directory is recognised by what it holds**: the header of the published one is a Nano target; beside a
/// `config.json` it is refused; without one of its three files it is no release.
#[test]
fn the_published_directory_is_recognised_and_a_mixed_one_refused() {
    use crate::{is_release_directory, read_release_header, recognise};
    let directory = Scratch::new("directory");
    write_published(&directory);
    assert!(is_release_directory(&directory.0));
    let header = read_release_header(&directory.0).unwrap();
    let model = recognise(&header).unwrap();
    assert_eq!(model.family, tenta_core_types::ModelFamily::NemoChonkNano);
    assert!(crate::validate_nemochonk_directory("mtp", &[&header]).is_err());
    let mut other = header.clone();
    let router = other
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.3.indexer.proj.weight")
        .unwrap();
    router.quantization = QuantizationType::F32;
    router.byte_len *= 2;
    assert!(
        crate::validate_nemochonk_directory("target", &[&other])
            .unwrap_err()
            .contains("as a release gives it")
    );
    other.data_offset = 64;
    assert!(
        crate::validate_nemochonk_directory("target", &[&other]).is_ok(),
        "a GGUF may store it so"
    );

    directory.write("config.json", b"{}");
    for why in [
        refusal(open(&directory.0).and_then(|_| is_release(&directory.0))),
        refusal(read_release_header(&directory.0)),
        refusal(crate::read_release(&directory.0)),
        refusal(crate::read_release_tokenizer(&directory.0)),
    ] {
        assert!(why.contains("both config.json and params.json"), "{why}");
    }
    std::fs::remove_file(directory.0.join("config.json")).unwrap();

    // a shard longer than its header says, one that holds other tensors than the index places in it, one that is absent
    let shard = |at: usize| {
        directory
            .0
            .join(format!("consolidated-0000{at}-of-00004.safetensors"))
    };
    let last = File::options().write(true).open(shard(4)).unwrap();
    let length = last.metadata().unwrap().len();
    last.set_len(length + 1).unwrap();
    assert!(refusal(open(&directory.0)).contains("consolidated-00004"));
    last.set_len(length).unwrap();
    std::fs::rename(shard(2), shard(9)).unwrap();
    assert!(matches!(open(&directory.0), Err(ReleaseError::Io(..))));
    std::fs::rename(shard(1), shard(2)).unwrap();
    std::fs::rename(shard(9), shard(1)).unwrap();
    assert!(refusal(open(&directory.0)).contains("exactly the tensors the index places"));
    for name in [PARAMS, TOKENIZER, INDEX] {
        let (held, away) = (directory.0.join(name), directory.0.join("away"));
        std::fs::rename(&held, &away).unwrap();
        assert!(!is_release_directory(&directory.0), "without {name}");
        std::fs::rename(&away, &held).unwrap();
    }
}

/// **A file beside the shards is read whole within its bound or refused.**
#[test]
fn a_file_past_its_bound_is_refused() {
    let directory = Scratch::new("bounds");
    directory.write("held", &[b' '; 16]);
    assert_eq!(read_bounded(&directory.0, "held", 16).unwrap().len(), 16);
    assert!(refusal(read_bounded(&directory.0, "held", 15)).contains("longer than 15"));
    directory.write("held", b"");
    assert!(read_bounded(&directory.0, "held", 15).is_err());
    std::fs::create_dir(directory.0.join("inner")).unwrap();
    assert!(refusal(read_bounded(&directory.0, "inner", 15)).contains("regular"));
}

/// A small release: two shards whose tensors take every way of the map, and tensors set aside.
struct Small {
    directory: Scratch,
    shards: [Vec<u8>; 2],
    beside: [Vec<u8>; 3],
}

const SMALL: [(&str, usize, Dtype, u64); 10] = [
    // more than one leaf, and not a whole number of them
    ("stored", 0, Dtype::Bf16, (1 << 20) + 6),
    ("rows", 0, Dtype::Bf16, 72 * 6),
    ("norm", 0, Dtype::Bf16, 24),
    ("logits", 0, Dtype::Bf16, 6),
    ("scales aside", 0, Dtype::F32, 8),
    ("codes 0", 1, Dtype::U8, 96_000 * 16),
    ("codes 0.weight_scale", 1, Dtype::U8, 96_000),
    ("codes 1", 1, Dtype::U8, 96_000 * 16),
    ("codes 1.weight_scale", 1, Dtype::U8, 96_000),
    ("head aside", 1, Dtype::Bf16, 10),
];
const SMALL_HEADERS: [usize; 2] = [40, 17];

impl Small {
    fn new(name: &str) -> Self {
        let mut shards = SMALL_HEADERS.map(|length| vec![b'h'; length]);
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        for (_, shard, dtype, length) in SMALL {
            let bytes = (0..length).map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u8
            });
            let mut bytes = bytes.collect::<Vec<_>>();
            match dtype {
                // no exponent of all ones
                Dtype::Bf16 => bytes
                    .iter_mut()
                    .skip(1)
                    .step_by(2)
                    .for_each(|byte| *byte &= 0xbf),
                Dtype::F32 => bytes
                    .iter_mut()
                    .skip(3)
                    .step_by(4)
                    .for_each(|byte| *byte &= 0xbf),
                // no scale past the largest
                _ => bytes.iter_mut().for_each(|byte| *byte = (*byte).min(0xfc)),
            }
            shards[shard].extend(bytes);
        }
        let beside = [&b"index"[..], b"parameters", b"tokenizer"].map(<[u8]>::to_vec);
        Self {
            directory: Scratch::new(name),
            shards,
            beside,
        }
    }

    fn sources() -> Vec<Source> {
        let mut ends = SMALL_HEADERS.map(|length| length as u64);
        SMALL
            .map(|(name, shard, dtype, length)| {
                let offset = ends[shard];
                ends[shard] += length;
                Source {
                    name: name.into(),
                    shard,
                    offset,
                    length,
                    dtype,
                    shape: Vec::new(),
                }
            })
            .into()
    }

    /// The bytes of a source.
    fn bytes(&self, name: &str) -> &[u8] {
        let own = Self::sources()
            .into_iter()
            .find(|source| source.name == name)
            .unwrap();
        &self.shards[own.shard][own.offset as usize..][..own.length as usize]
    }

    fn parts(&self) -> Parts {
        let mut shards = Vec::new();
        for (at, bytes) in self.shards.iter().enumerate() {
            let name = format!("{at}.safetensors");
            self.directory.write(&name, bytes);
            let (path, file) = open_regular(&self.directory.0, &name).unwrap();
            let length = bytes.len() as u64;
            shards.push(Shard { path, file, length });
        }
        let sources = Self::sources();
        let range = |name: &str| {
            let own = sources.iter().find(|source| source.name == name).unwrap();
            (own.shard, own.offset, own.length)
        };
        let expert = |at: usize| {
            let (codes, scales) = (
                range(&format!("codes {at}")),
                range(&format!("codes {at}.weight_scale")),
            );
            let backing = Backing::FourBit {
                kind: FourBit::Mxfp4,
                codes: (codes.0, codes.1),
                scales: (scales.0, scales.1),
            };
            (codes.2 + scales.2, backing)
        };
        let values = |name: &str, rule: Rule, length: u64| {
            let pieces = vec![range(name)];
            vec![(length, Backing::Values { rule, pieces })]
        };
        let stored = range("stored");
        let placed: [(QuantizationType, Vec<(u64, Backing)>); 5] = [
            (QuantizationType::Mxfp4, vec![expert(0), expert(1)]),
            (QuantizationType::F32, values("logits", Rule::Retention, 36)),
            (QuantizationType::F32, values("norm", Rule::MinusExp, 48)),
            (
                QuantizationType::Bf16,
                vec![(72 * 6, Backing::Joined(by_update(range("rows"), 6)))],
            ),
            (
                QuantizationType::Bf16,
                vec![(
                    stored.2,
                    Backing::Shard {
                        shard: stored.0,
                        offset: stored.1,
                    },
                )],
            ),
        ];
        let (mut tensors, mut segments, mut end) = (Vec::new(), Vec::new(), 0_u64);
        for (at, (quantization, pieces)) in placed.into_iter().enumerate() {
            let start = end.next_multiple_of(32);
            end = start;
            for (length, backing) in pieces {
                segments.push(Segment {
                    start: end,
                    length,
                    backing,
                });
                end += length;
            }
            tensors.push(TensorDescriptor {
                name: format!("t{at}"),
                dimensions: vec![end - start],
                quantization,
                relative_offset: start,
                byte_len: end - start,
            });
        }
        let [index, parameters, tokenizer] = self.beside.clone();
        Parts {
            metadata: Metadata::default(),
            tensors,
            prediction: Vec::new(),
            files: ReleaseFiles {
                shards,
                segments,
                total: end,
                nano: None,
            },
            headers: SMALL_HEADERS
                .iter()
                .zip(&self.shards)
                .map(|(length, shard)| shard[..*length].to_vec())
                .collect(),
            sources,
            beside: [
                (NanoFileRole::Index, index),
                (NanoFileRole::Parameters, parameters),
                (NanoFileRole::Tokenizer, tokenizer),
            ],
        }
    }

    fn admit(&self) -> Result<(GgufDocument, ReleaseFiles), ReleaseError> {
        self.parts().admit()
    }
}

/// **What admission hashed is what the stream gives**, read in pieces of any size, and what the definition gives.
#[test]
fn the_admitted_leaves_are_the_streams_and_the_definitions() {
    let small = Small::new("stream");
    let (document, files) = small.admit().unwrap();
    let release: &NanoRelease = files.nano().unwrap();
    let identity = release.identity().unwrap();
    assert_eq!(
        (document.file_len(), document.digest()),
        (identity.length, *identity.identity.digest())
    );
    assert_eq!(files.try_clone().unwrap().nano(), Some(release));

    let numbers = |name: &str| -> Vec<u16> {
        small
            .bytes(name)
            .as_chunks()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect()
    };
    let words = |rule: Rule, name: &str| {
        numbers(name)
            .into_iter()
            .map(move |x| rule.value(x).unwrap())
    };
    // MXFP4 by its definition: element i is nibble i % 2 of byte i / 2, and lies in ggml's block at nibble i / 16 of byte 1 + i % 16
    let mut experts = Vec::new();
    for expert in 0..2 {
        let codes = small.bytes(&format!("codes {expert}"));
        for (at, scale) in small
            .bytes(&format!("codes {expert}.weight_scale"))
            .iter()
            .enumerate()
        {
            let mut block = [0_u8; 17];
            block[0] = *scale;
            for i in 0..32 {
                let code = codes[at * 16 + i / 2] >> (4 * (i % 2)) & 15;
                block[1 + i % 16] |= code << (4 * (i / 16));
            }
            experts.extend(block);
        }
    }
    let mut mix = [0_u32; 9];
    words(Rule::Retention, "logits")
        .enumerate()
        .for_each(|(at, value)| mix[at * 4] = value);
    let rows = small.bytes("rows").chunks(6).collect::<Vec<_>>();
    let rows = (0..3)
        .flat_map(|update| (0..24).map(move |head| head * 3 + update))
        .flat_map(|row| rows[row].to_vec());
    let expected: [Vec<u8>; 5] = [
        experts,
        mix.iter().flat_map(|word| word.to_le_bytes()).collect(),
        words(Rule::MinusExp, "norm")
            .flat_map(u32::to_le_bytes)
            .collect(),
        rows.collect(),
        small.bytes("stored").to_vec(),
    ];
    for (at, expected) in expected.iter().enumerate() {
        let tensor = &document.tensors()[at];
        assert_eq!(tensor.byte_len, expected.len() as u64);
        assert_eq!(document.tensor_leaves(at).unwrap(), chunk_leaves(expected));
        let digest = source_tree_digest(tensor.byte_len, &chunk_leaves(expected)).unwrap();
        assert_eq!(document.tensor_digest(at), Some(digest));
        for piece in [1_usize << 20, 700_001, 40_961, 7]
            .into_iter()
            .filter(|piece| expected.len() / piece < 5_000)
        {
            let mut read = vec![0; expected.len()];
            for (part, bytes) in read.chunks_mut(piece).enumerate() {
                files
                    .read_exact_at(bytes, tensor.relative_offset + (part * piece) as u64)
                    .unwrap();
            }
            assert!(read == *expected, "tensor {at} in pieces of {piece}");
        }
    }
    let mut end = vec![0; 3];
    assert!(files.shard_read(2, &mut end, 0).is_err());
    assert!(files.read_exact_at(&mut end, files.len() - 2).is_err());
}

/// **A changed byte anywhere changes the identity**: each tensor, used or set aside, each header, each file beside them.
#[test]
fn every_byte_is_bound() {
    let mut small = Small::new("bound");
    let base = small.admit().unwrap().0.digest();
    assert_eq!(
        small.admit().unwrap().0.digest(),
        base,
        "the same files, the same identity"
    );
    let mut places = Small::sources()
        .iter()
        .flat_map(|source| {
            [
                (source.shard, source.offset),
                (source.shard, source.offset + source.length - 2),
            ]
        })
        .collect::<Vec<_>>();
    places.extend([(0, 0), (1, 16)]);
    for (shard, offset) in places {
        small.shards[shard][offset as usize] ^= 2;
        assert_ne!(
            small.admit().unwrap().0.digest(),
            base,
            "shard {shard} byte {offset}"
        );
        small.shards[shard][offset as usize] ^= 2;
    }
    for file in 0..3 {
        small.beside[file][1] ^= 1;
        assert_ne!(small.admit().unwrap().0.digest(), base, "file {file}");
        small.beside[file][1] ^= 1;
    }
    assert_eq!(small.admit().unwrap().0.digest(), base);
}

/// **A number that is not finite is refused by its tensor's name**, in a tensor the target reads and in one set aside.
#[test]
fn an_infinity_or_a_nan_is_refused() {
    let good = Small::new("finite");
    for (name, from_end, bytes) in [
        ("stored", 2, &[0x80, 0x7f][..]),
        ("rows", 200, &[0x80, 0xff]),
        ("norm", 24, &[0xc0, 0x7f]),
        ("scales aside", 4, &[0, 0, 0x80, 0x7f]),
        ("codes 1.weight_scale", 1, &[0xff]),
        ("codes 1.weight_scale", 1, &[0xfd]),
        ("head aside", 2, &[0xff, 0xff]),
    ] {
        let mut small = Small::new(&format!("finite-{}", name.replace(' ', "-")));
        small.shards.clone_from(&good.shards);
        let own = Small::sources()
            .into_iter()
            .find(|source| source.name == name)
            .unwrap();
        let at = (own.offset + own.length) as usize - from_end;
        small.shards[own.shard][at..at + bytes.len()].copy_from_slice(bytes);
        let why = refusal(small.admit());
        assert_eq!(why, format!("{name:?} holds a number that is not finite"));
    }
    // a value that leaves binary32: exp(100)
    let mut small = Small::new("finite-derived");
    let own = Small::sources()
        .into_iter()
        .find(|source| source.name == "norm")
        .unwrap();
    small.shards[0][own.offset as usize..][..2].copy_from_slice(&[0xc8, 0x42]);
    assert!(refusal(small.admit()).contains("the value derived from it"));
    // the largest scale whose every product is a binary32 number
    assert!((6.0 * 2_f32.powi(0xfc - 127)).is_finite());
    assert!((6.0 * 2_f32.powi(0xfd - 127)).is_infinite());
    let mut small = Small::new("finite-scale");
    let own = Small::sources()
        .into_iter()
        .find(|source| source.name == "codes 1.weight_scale")
        .unwrap();
    small.shards[own.shard][(own.offset + own.length) as usize - 1] = 0xfc;
    small.admit().unwrap();
    // codes of all ones are numbers
    let mut small = Small::new("finite-codes");
    let own = Small::sources()
        .into_iter()
        .find(|source| source.name == "codes 0")
        .unwrap();
    small.shards[1][own.offset as usize..][..16].fill(0xff);
    small.admit().unwrap();
}

/// **A shard cut after its header was read is refused**, at admission and at a later read.
#[test]
fn a_shard_that_changes_length_is_refused() {
    let small = Small::new("cut");
    let parts = small.parts();
    let path = small.directory.0.join("1.safetensors");
    let length = small.shards[1].len() as u64;
    let cut = |length: u64| {
        File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(length)
            .unwrap()
    };
    cut(length - 1);
    assert!(matches!(parts.admit(), Err(ReleaseError::Io(..))));
    let (_, files) = small.admit().unwrap();
    files.read_exact_at(&mut [0; 40], 0).unwrap();
    cut(length + 1);
    assert!(files.read_exact_at(&mut [0; 40], 0).is_err());
    assert!(files.check_lengths().is_err());
}

/// A tensor shared between target and prediction would read the shard twice.
#[test]
fn the_head_and_target_cannot_read_the_same_source_twice() {
    let small = Small::new("shared");
    let mut parts = small.parts();
    let last = parts.files.segments.last().unwrap().clone();
    parts.prediction.push(Prediction {
        length: last.length,
        segments: vec![last],
        leaves: Vec::new(),
    });
    assert!(refusal(parts.admit()).contains("is placed twice"));
}

/// The prediction's upload must check its own leaves even when the changed file has the same length.
#[test]
fn the_head_obeys_the_same_admission_as_the_target() {
    use std::io::{Seek, SeekFrom, Write};

    let small = Small::new("prediction");
    let mut parts = small.parts();
    assert!(parts.files.nano_prediction().is_err());
    let source = parts
        .sources
        .iter()
        .find(|own| own.name == "head aside")
        .unwrap();
    let (shard, offset, length) = (source.shard, source.offset, source.length);
    let at = 256;
    let piece = Segment {
        start: at,
        length,
        backing: Backing::Shard { shard, offset },
    };
    parts.prediction.push(Prediction {
        length,
        segments: vec![piece],
        leaves: Vec::new(),
    });
    let (document, files) = parts.admit().unwrap();
    let other = files.try_clone().unwrap();
    let own = &other.nano.as_ref().unwrap().prediction[0];
    assert_eq!(own.leaves, chunk_leaves(small.bytes("head aside")));
    let mut out = vec![0; length as usize];
    own.read_into(&other, at, &mut out).unwrap();
    assert_eq!(out.as_slice(), small.bytes("head aside"));
    assert!(own.read_into(&other, at + 1, &mut out).is_err());
    assert!(own.read_into(&other, at, &mut out[1..]).is_err());
    // The test maps just one tensor. An incomplete image may never leave the reader.
    assert!(other.nano_prediction().is_err());

    let path = small.directory.0.join(format!("{shard}.safetensors"));
    let mut write = File::options().write(true).open(path).unwrap();
    write.seek(SeekFrom::Start(offset)).unwrap();
    write.write_all(&[out[0] ^ 1]).unwrap();
    files.check_lengths().unwrap();
    let why = own.read_into(&other, at, &mut out).unwrap_err();
    assert!(why.to_string().contains("changed since admission"));
    assert_eq!(document.tensors().len(), 5);
}

/// **A source two targets read is refused**: it would be read twice, and hashed once.
#[test]
fn a_source_belongs_to_one_target() {
    let small = Small::new("twice");
    let mut parts = small.parts();
    let first = parts.files.segments[0].backing.clone();
    parts.files.segments[1].backing = first;
    assert!(refusal(parts.admit()).contains("is placed twice"));
}

/// The published release whole: the identity is `nano_release_source.py`'s (`evidence/TF-P02-142`), computed from the
/// decision's text with numpy and decimal arithmetic; the vocabulary is the one every Nano file declares.
#[test]
#[ignore = "reads NemoChonk Nano's original release, 63 GB"]
fn the_published_release_is_admitted_whole() {
    let directory = PathBuf::from(tenta_test_models::path("whole/release"));
    let started = std::time::Instant::now();
    let (document, files) = crate::read_release(&directory).unwrap();
    let admitted = started.elapsed();
    let hex = |digest: &[u8]| {
        digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    let release = files.nano().unwrap();
    for file in release.files() {
        eprintln!(
            "{:?} {} {} {}",
            file.role,
            file.ordinal,
            file.length,
            hex(&file.digest)
        );
    }
    eprintln!(
        "directory {}\nrelease {}",
        hex(release.directory()),
        hex(&document.digest())
    );
    eprintln!("{} stream bytes admitted in {admitted:.1?}", files.len());
    assert_eq!(
        hex(release.directory()),
        "922f59961ed641564cd6d9bcc340688599be506b803706d0cc295ef6da8b8cb0"
    );
    assert_eq!(
        hex(&document.digest()),
        "3edadc5155e296bd5823bb41b4cdaa3a1965bebfcd586efc78f94c42042c411c"
    );
    // Independent expansion of each expert's nibbles and widening of the small BF16 tensors.
    {
        use sha2::{Digest, Sha256};
        let image = files.nano_prediction().unwrap();
        assert_eq!(image.len(), 1_872_623_616);
        assert_eq!(
            hex(&Sha256::digest(&image)),
            "78503737334b47eddbc40ff533cc0b6345ba2a93ba498702c4837adf0eafe5ae"
        );
    }
    let model = crate::recognise(&document).unwrap();
    assert_eq!(model.family, tenta_core_types::ModelFamily::NemoChonkNano);
    let merges = document.array("tokenizer.ggml.merges").unwrap();
    assert!(matches!(merges, MetadataArray::String(merges) if merges.len() == 532_391));

    let started = std::time::Instant::now();
    let mut target = crate::NanoTargetSource::from_release(&document, &files).unwrap();
    assert_eq!(target.tensors().len(), 1_048);
    target.verify_all(&mut vec![0; 1 << 20]).unwrap();
    eprintln!(
        "read a second time through the stream in {:.1?}",
        started.elapsed()
    );
}

/// The shared relay of nibbles is the definition's too: a block whose element `i` is `i % 16`.
#[test]
fn a_block_keeps_its_elements_places() {
    let codes: [u8; 16] =
        std::array::from_fn(|at| (((2 * at) % 16) | (((2 * at + 1) % 16) << 4)) as u8);
    let mut block = [0; 17];
    quark_mxfp4_blocks(&codes, &[127], &mut block);
    let expected: [u8; 16] = std::array::from_fn(|at| (at | at << 4) as u8);
    assert_eq!((block[0], &block[1..]), (127, &expected[..]));
}
