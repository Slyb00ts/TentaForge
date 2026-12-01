// =============================================================================
// File: s6_dispatch_order.rs
// Description: Controls C31 and C13 of the TF-P02-080 S6 packet, device-free: the shared fused
//              rewrite and `dispatch_order` against the S6-0 oracle's independent barrier
//              derivation (YuNet fused and unfused, the 387 S2-C21 graphs, the 39 S1/S2 heads and
//              the three near-miss heads), the near-miss heads staying unfused, the GPU
//              realization table's integer refusals, the two-tier staging figure (C35's host
//              half), and a byte-tag simulation of every dispatch list over the oracle programs
//              and random DAGs (the S6-A review's HIGH-1 control).
// Example: cargo test -p tenta-schedule --test s6_dispatch_order
// =============================================================================

//! The fixtures under `tests/fixtures/s6-onnx/` are byte copies of the S6-0 oracle's
//! `s6-barriers.txt` and of S6-A's near-miss heads (`evidence/TF-P02-080/s6-a-20261013/goldens/`),
//! pinned by their `MANIFEST.sha256`; the S3 heads are the S3 fixtures. No test reads `evidence/`.
//!
//! **What the oracle's table hash covers.** Each `barriers` line carries the SHA-256 of a text
//! that lists, per dispatch, its label, every byte range it reads and writes in the four spaces,
//! and its barrier with the hazards behind it. This test renders the same text from
//! [`fuse`], [`StagingLayout`], [`dispatch_access`] and [`dispatch_order`], so an equal hash means
//! the same dispatch list, the same ranges and the same barriers with the same reasons.

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    OnnxGraphHead, OnnxGraphParseLimits, ProfileDescriptor, decode_onnx_graph_head,
    onnx_graph_body_hash,
};
use tenta_schedule::graph::{
    ByteRange, Dim, DispatchAccess, FusedProgram, FusedStep, FusionSite, GPU_F32_REALIZATIONS,
    GraphNode, GraphOp, GraphProgram, GraphRefusal, Hazard, RealizationTable, Space, StagingLayout,
    admit, dispatch_access, dispatch_order, fuse, host_staging_bytes, plan, program_geometry_bytes,
    program_host_staging_bytes,
};

/// The CPU realization table, which admits the integer graphs too: the barrier derivation is
/// about the program, so the oracle derives it for every accepted graph.
const CPU: RealizationTable = RealizationTable {
    entries: &[
        ("Add", &[66, 80, 98], 1),
        ("Conv", &[66], 1),
        ("MaxPool", &[66], 1),
        ("Relu", &[66], 1),
        ("Sigmoid", &[66], 1),
        ("Reshape", &[66, 80, 98, 100], 1),
        ("Transpose", &[66, 80, 98, 100], 1),
        ("Identity", &[66, 80, 98, 100], 1),
        ("Resize", &[66, 80, 98, 100], 1),
    ],
    weight_dtypes: &[66, 80, 98, 100],
    port_dtypes: &[66, 80, 98, 100],
    profile: 7,
};

fn fixtures(set: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(set)
}

fn read(set: &str, name: &str) -> Vec<u8> {
    std::fs::read(fixtures(set).join(name)).unwrap_or_else(|e| panic!("{set}/{name}: {e}"))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn profile() -> ProfileDescriptor {
    let digest: [u8; 32] = (0..32)
        .map(|i| {
            u8::from_str_radix(
                &"afa11847330fe7f87f9263ab3c3e288fc8a0286196f54df9c8913510db922f92"
                    [2 * i..2 * i + 2],
                16,
            )
            .expect("hex")
        })
        .collect::<Vec<_>>()
        .try_into()
        .expect("32");
    ProfileDescriptor {
        name: "onnx-graph".into(),
        version: 1,
        body_hash: onnx_graph_body_hash().expect("body"),
        schema_ref: ContentHash::new(SchemaId::new("onnx-schema-table", 1).expect("id"), digest),
    }
}

fn decode(bytes: &[u8]) -> OnnxGraphHead {
    decode_onnx_graph_head(bytes, &profile(), &OnnxGraphParseLimits::FIXED)
        .expect("the oracle's heads parse")
        .0
}

/// The entries of a `TFS3PACK` file: label, head, weights.
fn pack(set: &str, name: &str) -> Vec<(String, Vec<u8>, Vec<Vec<u8>>)> {
    let bytes = read(set, name);
    assert_eq!(&bytes[..8], b"TFS3PACK");
    let mut at = 8;
    let mut take = |n: usize| {
        let out = bytes[at..at + n].to_vec();
        at += n;
        out
    };
    let count = u32::from_le_bytes(take(4).try_into().expect("u32"));
    (0..count)
        .map(|_| {
            let n = u16::from_le_bytes(take(2).try_into().expect("u16")) as usize;
            let label = String::from_utf8(take(n)).expect("label");
            let n = u64::from_le_bytes(take(8).try_into().expect("u64")) as usize;
            let head = take(n);
            let weights = u32::from_le_bytes(take(4).try_into().expect("u32"));
            let weights = (0..weights)
                .map(|_| {
                    let n = u64::from_le_bytes(take(8).try_into().expect("u64")) as usize;
                    take(n)
                })
                .collect();
            (label, head, weights)
        })
        .collect()
}

/// The golden `barriers <label> <variant> …` lines, by `(label, variant)`.
fn golden_barriers() -> BTreeMap<(String, String), String> {
    String::from_utf8(read("s6-onnx", "s6-barriers.txt"))
        .expect("utf8")
        .lines()
        .filter(|l| l.starts_with("barriers "))
        .map(|l| {
            let mut words = l.split_whitespace().skip(1);
            let label = words.next().expect("label").to_owned();
            let variant = words.next().expect("variant").to_owned();
            ((label, variant), l.to_owned())
        })
        .collect()
}

fn space(range: &ByteRange) -> &'static str {
    match range.space {
        Space::Input => "in",
        Space::Weights => "w",
        Space::Arena => "arena",
        Space::Output => "out",
    }
}

fn ranges(list: &[ByteRange]) -> String {
    list.iter()
        .map(|r| format!("{}[{},{})", space(r), r.start, r.end))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The oracle's table text (`s6_oracle.py::describe`) for one dispatch list.
fn table(program: &GraphProgram, fused: &FusedProgram, access: &[DispatchAccess]) -> String {
    let barriers: BTreeMap<usize, Vec<(usize, Hazard)>> = dispatch_order(access)
        .into_iter()
        .map(|b| (b.dispatch, b.after))
        .collect();
    fused
        .steps
        .iter()
        .zip(access)
        .enumerate()
        .map(|(k, (step, access))| {
            let label = match step {
                FusedStep::Node { node, .. } => {
                    format!("{node}:{}", program.nodes[*node].op.name())
                }
                FusedStep::PortCopy { port, .. } => format!("port{port}:copy"),
            };
            let why = barriers.get(&k).map(|after| {
                after
                    .iter()
                    .map(|(j, hazard)| {
                        let kind = match hazard {
                            Hazard::Raw => "RAW",
                            Hazard::War => "WAR",
                            Hazard::Waw => "WAW",
                        };
                        format!("{kind}<-{j}")
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            });
            format!(
                "dispatch {k} {label} reads {} writes {} barrier {}{}",
                ranges(&access.reads),
                ranges(&access.writes),
                if why.is_some() { "yes" } else { "no" },
                why.map(|w| format!(" {w}")).unwrap_or_default()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The `barriers` line this crate derives for one program and variant, in the oracle's spelling.
fn derived_line(label: &str, program: &GraphProgram, variant: &str) -> String {
    let fused = fuse(program, variant == "fused").expect("plan");
    let layout = StagingLayout::of(program).expect("layout");
    let access = dispatch_access(program, &layout, &fused).expect("access");
    let set = dispatch_order(&access)
        .iter()
        .map(|b| b.dispatch.to_string())
        .collect::<Vec<_>>();
    let text = table(program, &fused, &access);
    let mut line = format!(
        "barriers {label} {variant} dispatches={} arena={} set={} table_sha256={}",
        fused.steps.len(),
        fused.arena.arena_bytes_per_seat,
        if set.is_empty() {
            "-".to_owned()
        } else {
            set.join(",")
        },
        hex(&Sha256::digest(text.as_bytes()))
    );
    if variant == "fused" {
        let (f1, f2, f3) = fused.site_counts();
        line.push_str(&format!(" fused F1={f1} F2={f2} F3={f3}"));
    }
    line
}

#[test]
fn c0_the_s6_fixtures_match_their_manifest() {
    let manifest = String::from_utf8(read("s6-onnx", "MANIFEST.sha256")).expect("utf8");
    let mut count = 0;
    for line in manifest.lines() {
        let (digest, path) = line.split_once("  ").expect("sha256sum line");
        assert_eq!(
            hex(&Sha256::digest(read("s6-onnx", path))),
            digest,
            "{path}"
        );
        count += 1;
    }
    assert_eq!(count, 3);
}

/// **C31 on YuNet**, both variants: 106 unfused dispatches with 86 barriers over a 13,107,200-byte
/// arena; 71 fused dispatches with 52 barriers over the fused list's own 16,384,000-byte arena,
/// four of them WAR-only (dispatches 37, 39, 43 and 55 — a dispatch writing a reused slot that an
/// unordered earlier dispatch still reads; mutant M9b, a `dispatch_order` without WAR, misses
/// them).
#[test]
fn c31_yunet_has_the_oracles_dispatches_ranges_and_barriers() {
    let golden = golden_barriers();
    let program = admit(1, &decode(&read("s3-onnx", "yunet.bin")), &CPU, 1).expect("admitted");
    for variant in ["unfused", "fused"] {
        assert_eq!(
            derived_line("yunet", &program, variant),
            golden[&("yunet".to_owned(), variant.to_owned())],
            "{variant}"
        );
    }
    let fused = fuse(&program, true).expect("plan");
    let layout = StagingLayout::of(&program).expect("layout");
    let access = dispatch_access(&program, &layout, &fused).expect("access");
    let war_only: Vec<usize> = dispatch_order(&access)
        .into_iter()
        .filter(|b| b.after.iter().all(|(_, hazard)| *hazard == Hazard::War))
        .map(|b| b.dispatch)
        .collect();
    assert_eq!(war_only, [37, 39, 43, 55]);
    assert_eq!(fused.arena.arena_bytes_per_seat, 16_384_000);
    let unfused = fuse(&program, false).expect("plan");
    assert_eq!(unfused.arena.arena_bytes_per_seat, 13_107_200);
    let unfused_access = dispatch_access(&program, &layout, &unfused).expect("access");
    assert_eq!(
        (
            dispatch_order(&access).len(),
            dispatch_order(&unfused_access).len()
        ),
        (52, 86)
    );
}

/// **C31 over every graph the oracle derived**: the 387 `S2-C21` graphs, the 39 S1/S2 heads (the
/// accepted ones) and the three near-miss heads, both variants — 860 programs with YuNet.
#[test]
fn c31_every_oracle_program_has_the_oracles_barriers() {
    let golden = golden_barriers();
    let mut checked = 0;
    for (set, name) in [
        ("s3-onnx", "graphs/c21.pack"),
        ("s3-onnx", "graphs/s1-s2.pack"),
        ("s6-onnx", "near-miss.pack"),
    ] {
        for (label, head, _) in pack(set, name) {
            if !golden.contains_key(&(label.clone(), "unfused".to_owned())) {
                // Refused by S3's admission: the oracle derives no program for it.
                assert!(admit(1, &decode(&head), &CPU, 1).is_err(), "{label}");
                continue;
            }
            let program = admit(1, &decode(&head), &CPU, 1).expect("admitted");
            for variant in ["unfused", "fused"] {
                assert_eq!(
                    derived_line(&label, &program, variant),
                    golden[&(label.clone(), variant.to_owned())],
                    "{label} {variant}"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked + 2, golden.len(), "every golden program is checked");
    assert_eq!(golden.len(), 860);
}

/// **C12's shared half and the fused program's shape**: YuNet's 29 sites (F1 ×15, F2 ×2, F3 ×12,
/// six of them with a Sigmoid) leave 53 Conv, 4 MaxPool, 2 Add-with-gather and 12 port writes —
/// 71 dispatches — and no other node.
#[test]
fn c12_yunet_fuses_into_seventy_one_dispatches() {
    let program = admit(
        1,
        &decode(&read("s3-onnx", "yunet.bin")),
        &GPU_F32_REALIZATIONS,
        1,
    )
    .expect("YuNet is all f32");
    let fused = fuse(&program, true).expect("plan");
    assert_eq!(fused.site_counts(), (15, 2, 12));
    assert_eq!(fused.steps.len(), 71);
    let sigmoids = fused
        .sites
        .iter()
        .filter(|s| {
            matches!(
                s,
                FusionSite::TransposePort {
                    sigmoid: Some(_),
                    ..
                }
            )
        })
        .count();
    assert_eq!(sigmoids, 6);
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    for step in &fused.steps {
        let FusedStep::Node { node, gather, .. } = step else {
            panic!("YuNet has no port copy");
        };
        let name = program.nodes[*node].op.name();
        *kinds.entry(name).or_default() += 1;
        assert_eq!(gather.is_some(), name == "Add", "{name}");
    }
    assert_eq!(
        kinds.into_iter().collect::<Vec<_>>(),
        [("Add", 2), ("Conv", 53), ("MaxPool", 4), ("Transpose", 12)]
    );
    // Unfused: every node is its own dispatch.
    assert_eq!(fuse(&program, false).expect("plan").steps.len(), 106);
}

/// **C13 as program data**: each near-miss head's one candidate site is illegal, so the shared
/// rewrite leaves all three nodes as dispatches with no site (mutant M8, F1 with a second reader,
/// would absorb nm1's Relu); the GPU table admits all three, so the backends can run them.
#[test]
fn c13_the_near_miss_heads_stay_unfused() {
    let entries = pack("s6-onnx", "near-miss.pack");
    assert_eq!(entries.len(), 3);
    for (label, head, _) in entries {
        let program = admit(1, &decode(&head), &GPU_F32_REALIZATIONS, 1).expect("f32 only");
        let fused = fuse(&program, true).expect("plan");
        assert!(fused.sites.is_empty(), "{label}: {:?}", fused.sites);
        assert_eq!(fused, fuse(&program, false).expect("plan"), "{label}");
        assert_eq!(fused.steps.len(), 3, "{label}");
    }
}

/// **C2's integer half on the GPUs, at admission**: the eleven integer cases of S3's corpus refuse
/// `DtypeNotRealized` under the GPU table (decision S6-5), before any plugin call or device
/// allocation, and the 41 f32 cases are admitted.
#[test]
fn c2_the_integer_cases_refuse_dtype_not_realized_on_the_gpu_table() {
    const INTEGER: [&str; 11] = [
        "add06_int32_wraps",
        "add07_int64_wraps",
        "identity02_int64",
        "identity03_uint8",
        "reshape03_int32",
        "reshape04_uint8",
        "resize04_uint8",
        "resize05_int32",
        "resize06_int64",
        "transpose05_uint8",
        "transpose06_int64",
    ];
    let goldens = String::from_utf8(read("s3-onnx", "s3-goldens.txt")).expect("utf8");
    let mut f32_cases = 0;
    for line in goldens.lines().filter(|l| l.starts_with("case ")) {
        let name = line.split_whitespace().nth(1).expect("name");
        let head = decode(&read("s3-onnx", &format!("cases/{name}.head")));
        match admit(1, &head, &GPU_F32_REALIZATIONS, 1) {
            Err(GraphRefusal::DtypeNotRealized { node: 0 }) => {
                assert!(INTEGER.contains(&name), "{name} refused");
            }
            Ok(_) => {
                assert!(!INTEGER.contains(&name), "{name} admitted");
                f32_cases += 1;
            }
            Err(other) => panic!("{name}: {other:?}"),
        }
    }
    assert_eq!(f32_cases, 41);
}

/// **C35's host half** (packet §8 rule 3): YuNet's pinned staging at one seat is 5,472,256 bytes —
/// 4,915,200 input bytes and 537,600 output bytes, each rounded to 4 KiB pages, and 71 × 192
/// kernel-argument bytes rounded to one more page — and a second seat adds one more staging pair.
/// The figure omitting the kernarg page (mutant M18) is 16,384 bytes short. The unfused variant
/// (C32's test build) counts its own 106 dispatches: 20,352 kernarg bytes, five pages.
#[test]
fn c35_yunet_pinned_staging_is_the_packets_figure() {
    let program = admit(
        1,
        &decode(&read("s3-onnx", "yunet.bin")),
        &GPU_F32_REALIZATIONS,
        1,
    )
    .expect("admitted");
    let layout = StagingLayout::of(&program).expect("layout");
    assert_eq!(
        (layout.input_bytes, layout.output_bytes),
        (4_915_200, 537_600)
    );
    assert_eq!(
        program_host_staging_bytes(&program, 1, true),
        Some(5_472_256)
    );
    assert_eq!(
        program_host_staging_bytes(&program, 2, true),
        Some(2 * 5_472_256)
    );
    assert_eq!(
        program_host_staging_bytes(&program, 1, false),
        Some(5_472_256 - 16_384 + 20_480)
    );
    assert_eq!(host_staging_bytes(&layout, 0, 1), Some(5_472_256 - 16_384));
    assert_eq!(host_staging_bytes(&layout, usize::MAX, 1), None);
}

/// **The geometry blocks of a two-tier load** (S6-AMD-2, PM decision (4)): YuNet fused carries 14
/// gather dispatches — twelve port copies of one 256-byte record slot and the two F2 Adds with
/// their Resize maps (80 and 160 entries, four bytes each, 64-byte rounded): 4,544 bytes. Unfused
/// it has the two Resizes, the two Adds, the twelve Transposes and the twelve Reshapes: 8,128.
#[test]
fn yunet_geometry_bytes_are_its_gather_slots() {
    let program = admit(
        1,
        &decode(&read("s3-onnx", "yunet.bin")),
        &GPU_F32_REALIZATIONS,
        1,
    )
    .expect("admitted");
    assert_eq!(
        program_geometry_bytes(&program, true),
        Some(12 * 256 + (256 + 320) + (256 + 640))
    );
    assert_eq!(
        program_geometry_bytes(&program, false),
        Some((256 + 320) + (256 + 640) + 2 * 256 + 12 * 256 + 12 * 256)
    );
}

fn range(space: Space, start: u64, end: u64) -> ByteRange {
    ByteRange { space, start, end }
}

/// **The three hazards, each alone** (mutants M9a/M9b): a reader after a writer (RAW), a writer
/// after a reader of the same slot (WAR), two writers (WAW); disjoint ranges, read-only overlap,
/// another space and an empty range need no barrier, and a barrier closes everything before it.
#[test]
fn dispatch_order_finds_each_hazard_and_only_those() {
    let access = |reads: Vec<ByteRange>, writes: Vec<ByteRange>| DispatchAccess { reads, writes };
    let a = |s, e| range(Space::Arena, s, e);
    // 0 writes [0,64); 1 reads it (RAW).
    let raw = [
        access(vec![], vec![a(0, 64)]),
        access(vec![a(0, 64)], vec![a(64, 128)]),
    ];
    assert_eq!(dispatch_order(&raw)[0].after, [(0, Hazard::Raw)]);
    // 0 reads [0,64); 1 writes into it (WAR).
    let war = [
        access(vec![a(0, 64)], vec![a(64, 128)]),
        access(vec![], vec![a(32, 96)]),
    ];
    let order = dispatch_order(&war);
    assert_eq!(order.len(), 1);
    assert_eq!(order[0].after, [(0, Hazard::War), (0, Hazard::Waw)]);
    let war = [
        access(vec![a(0, 64)], vec![a(64, 128)]),
        access(vec![], vec![a(0, 8)]),
    ];
    assert_eq!(dispatch_order(&war)[0].after, [(0, Hazard::War)]);
    // Read-only overlap, another space, a touching range and an empty range: no barrier.
    let free = [
        access(vec![a(0, 64)], vec![a(64, 128)]),
        access(vec![a(0, 64)], vec![a(128, 192)]),
        access(
            vec![range(Space::Output, 64, 128)],
            vec![range(Space::Input, 64, 128)],
        ),
        access(vec![], vec![a(192, 256)]),
        access(vec![a(100, 100)], vec![a(256, 320)]),
    ];
    assert!(dispatch_order(&free).is_empty());
    // A barrier at 1 orders 0 for 2: 2 conflicts only with 0, so it needs none.
    let closed = [
        access(vec![], vec![a(0, 64)]),
        access(vec![a(0, 64)], vec![a(64, 128)]),
        access(vec![], vec![a(0, 64)]),
    ];
    let order = dispatch_order(&closed);
    assert_eq!(order.len(), 2, "{order:?}");
    assert_eq!(order[1].after, [(1, Hazard::War)]);
}

// ---- Semantic controls: a byte-tag simulation of every dispatch list -------------------------
//
// C31 compares the derivation with the oracle's; these controls check what the derivation must
// mean, on the 860 oracle programs and on random DAGs. The simulation tags every byte range a
// dispatch writes with the value it writes (the input and weight ranges start tagged with their
// own values) and requires every read to find its whole range still tagged with the value it
// reads: no value's bytes are overwritten between its write and its last read. No dispatch may read
// a byte it writes (a kernel racing with itself), and every conflicting pair of dispatches must
// have a barrier between them. Ported from the S6-A review's independent checker.

/// A tag: a value, or an output port a copy filled (`u64::MAX - port`).
type Tag = u64;

/// Retags `[start, end)` of one space, splitting the ranges it covers.
fn retag(tags: &mut Vec<(u64, u64, Tag)>, start: u64, end: u64, tag: Tag) {
    let mut kept = Vec::with_capacity(tags.len() + 2);
    for &(a, b, t) in tags.iter() {
        if b <= start || end <= a {
            kept.push((a, b, t));
            continue;
        }
        if a < start {
            kept.push((a, start, t));
        }
        if end < b {
            kept.push((end, b, t));
        }
    }
    if start < end {
        kept.push((start, end, tag));
    }
    *tags = kept;
}

/// Every violation the simulation finds in one dispatch list, as text (empty: none).
fn semantic_problems(program: &GraphProgram, fused: &FusedProgram) -> Vec<String> {
    let layout = StagingLayout::of(program).expect("layout");
    let access = dispatch_access(program, &layout, fused).expect("access");
    let mut tags: BTreeMap<Space, Vec<(u64, u64, Tag)>> = BTreeMap::new();
    let size = |value: u32| {
        program
            .bytes_with(value, &program.symbol_bounds)
            .expect("size")
    };
    for (k, at) in layout.inputs.iter().enumerate() {
        let tags = tags.entry(Space::Input).or_default();
        retag(tags, *at, at + size(k as u32), k as Tag);
    }
    for (k, at) in layout.weights.iter().enumerate() {
        let value = program.input_count + k as u32;
        let tags = tags.entry(Space::Weights).or_default();
        retag(tags, *at, at + size(value), Tag::from(value));
    }
    let mut problems = Vec::new();
    for (k, (step, access)) in fused.steps.iter().zip(&access).enumerate() {
        let (reads, written): (Vec<u32>, Tag) = match step {
            FusedStep::Node { reads, write, .. } => (reads.clone(), Tag::from(*write)),
            FusedStep::PortCopy { port, value } => (vec![*value], u64::MAX - *port as u64),
        };
        for (value, range) in reads.iter().zip(&access.reads) {
            let covered: u64 = tags
                .get(&range.space)
                .map(|list| {
                    list.iter()
                        .filter(|(a, b, t)| {
                            *t == Tag::from(*value) && *a < range.end && range.start < *b
                        })
                        .map(|(a, b, _)| (*b).min(range.end) - (*a).max(range.start))
                        .sum()
                })
                .unwrap_or(0);
            if covered != range.end - range.start {
                problems.push(format!(
                    "CLOBBER dispatch {k} reads value {value} at {range:?}: only {covered} bytes still hold it"
                ));
            }
            for write in &access.writes {
                if write.overlaps(range) {
                    problems.push(format!(
                        "SELF-ALIAS dispatch {k} reads value {value} at {range:?} and writes {write:?}"
                    ));
                }
            }
        }
        for write in &access.writes {
            retag(
                tags.entry(write.space).or_default(),
                write.start,
                write.end,
                written,
            );
        }
    }
    let barriers: std::collections::BTreeSet<usize> =
        dispatch_order(&access).iter().map(|b| b.dispatch).collect();
    let meets =
        |a: &[ByteRange], b: &[ByteRange]| a.iter().any(|x| b.iter().any(|y| x.overlaps(y)));
    for k in 0..access.len() {
        for j in 0..k {
            let conflict = meets(&access[j].writes, &access[k].reads)
                || meets(&access[j].reads, &access[k].writes)
                || meets(&access[j].writes, &access[k].writes);
            if conflict && !(j + 1..=k).any(|m| barriers.contains(&m)) {
                problems.push(format!("UNORDERED dispatch {j} before {k}"));
            }
        }
    }
    problems
}

/// YuNet and every program of the oracle's packs that S3's admission accepts, labelled.
fn oracle_programs() -> Vec<(String, GraphProgram)> {
    let mut out = vec![(
        "yunet".to_owned(),
        admit(1, &decode(&read("s3-onnx", "yunet.bin")), &CPU, 1).expect("admitted"),
    )];
    for (set, name) in [
        ("s3-onnx", "graphs/c21.pack"),
        ("s3-onnx", "graphs/s1-s2.pack"),
        ("s6-onnx", "near-miss.pack"),
    ] {
        for (label, head, _) in pack(set, name) {
            if let Ok(program) = admit(1, &decode(&head), &CPU, 1) {
                out.push((label, program));
            }
        }
    }
    out
}

/// **Every one of the 860 oracle programs keeps its values**, fused and unfused, and the unfused
/// list's arena is exactly plan v1's (what the CPU runs).
#[test]
fn semantic_every_oracle_program_keeps_its_values() {
    let mut checked = 0;
    for (label, program) in oracle_programs() {
        for variant in [false, true] {
            let fused = fuse(&program, variant).expect("plan");
            let problems = semantic_problems(&program, &fused);
            assert!(problems.is_empty(), "{label} fused={variant}: {problems:?}");
            checked += 1;
        }
        assert_eq!(
            fuse(&program, false).expect("plan").arena,
            plan(&program, |_| 0).expect("plan"),
            "{label}"
        );
    }
    assert_eq!(checked, 860);
}

/// xorshift64, a fixed seed: the random DAGs are the same on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A random program over `[1, c, 4, 4]` f32 values (c ∈ {2, 4, 8}): one or two inputs, a 1×1 Conv
/// weight for every channel pair, 3–14 nodes of the nine executable kinds wired to random earlier
/// values, and output ports naming the last value and up to three random values (inputs among
/// them). Shapes are all equal, so every fusion site the rules allow can arise.
fn random_program(rng: &mut Rng) -> GraphProgram {
    const CHANNELS: [u64; 3] = [2, 4, 8];
    let shape = |c: u64| {
        vec![
            Dim::Static(1),
            Dim::Static(c),
            Dim::Static(4),
            Dim::Static(4),
        ]
    };
    let mut dims: Vec<Vec<Dim>> = Vec::new();
    let mut channels: Vec<u64> = Vec::new();
    let inputs = 1 + rng.below(2) as u32;
    for _ in 0..inputs {
        let c = CHANNELS[rng.below(3) as usize];
        channels.push(c);
        dims.push(shape(c));
    }
    let mut weights = BTreeMap::new();
    for out in CHANNELS {
        for inp in CHANNELS {
            weights.insert((out, inp), dims.len() as u32);
            channels.push(0);
            dims.push(vec![
                Dim::Static(out),
                Dim::Static(inp),
                Dim::Static(1),
                Dim::Static(1),
            ]);
        }
    }
    let weight_count = 9;
    let first = inputs + weight_count;
    let pick = |rng: &mut Rng, count: usize| loop {
        let v = rng.below(count as u64) as u32;
        if v < inputs || v >= first {
            return v;
        }
    };
    let mut nodes = Vec::new();
    for _ in 0..3 + rng.below(12) {
        let a = pick(rng, channels.len());
        let ca = channels[a as usize];
        let (op, operands, c) = match rng.below(7) {
            0 => {
                let co = CHANNELS[rng.below(3) as usize];
                (
                    GraphOp::Conv {
                        group: 1,
                        kernel: [1, 1],
                        pads: [0; 4],
                        strides: [1, 1],
                        dilations: [1, 1],
                    },
                    vec![a, weights[&(co, ca)]],
                    co,
                )
            }
            1 => (GraphOp::Relu, vec![a], ca),
            2 => (GraphOp::Sigmoid, vec![a], ca),
            3 => {
                let same: Vec<u32> = (0..channels.len() as u32)
                    .filter(|v| (*v < inputs || *v >= first) && channels[*v as usize] == ca)
                    .collect();
                let b = same[rng.below(same.len() as u64) as usize];
                (GraphOp::Add, vec![a, b], ca)
            }
            4 => (
                GraphOp::Resize {
                    scales: vec![0x3F80_0000; 4],
                    linear: false,
                },
                vec![a],
                ca,
            ),
            5 => (
                GraphOp::Transpose {
                    perm: vec![0, 1, 2, 3],
                },
                vec![a],
                ca,
            ),
            _ => (GraphOp::Reshape, vec![a], ca),
        };
        let result = dims.len() as u32;
        dims.push(shape(c));
        channels.push(c);
        nodes.push(GraphNode {
            op,
            dtype: 66,
            operands,
            result,
        });
    }
    let mut outputs = vec![dims.len() as u32 - 1];
    for _ in 0..rng.below(4) {
        outputs.push(pick(rng, channels.len()));
    }
    let count = dims.len();
    GraphProgram {
        input_count: inputs,
        weight_count,
        dtypes: vec![66; count],
        dims,
        expressions: Vec::new(),
        nodes,
        outputs,
        input_symbols: (0..inputs).map(|_| vec![0; 4]).collect(),
        symbol_bounds: BTreeMap::new(),
        work_per_request: 0,
    }
}

/// **20,000 random DAGs keep their values**, fused and unfused. 1,995 of the fused lists carry a
/// site (745 F1, 1,153 F2, 198 F3); the seed is fixed, so the counts are pinned.
#[test]
fn semantic_random_dags_keep_their_values() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut programs, mut with_sites, mut sites) = (0, 0, (0, 0, 0));
    for _ in 0..20_000 {
        let program = random_program(&mut rng);
        for variant in [false, true] {
            let fused = fuse(&program, variant).expect("plan");
            let problems = semantic_problems(&program, &fused);
            assert!(
                problems.is_empty(),
                "fused={variant} nodes={:?} outputs={:?}: {problems:?}",
                program
                    .nodes
                    .iter()
                    .map(|n| (n.op.name(), n.operands.clone(), n.result))
                    .collect::<Vec<_>>(),
                program.outputs
            );
            if variant && !fused.sites.is_empty() {
                with_sites += 1;
                let (f1, f2, f3) = fused.site_counts();
                sites = (sites.0 + f1, sites.1 + f2, sites.2 + f3);
            }
        }
        programs += 1;
    }
    println!(
        "random programs={programs} with_sites={with_sites} F1={} F2={} F3={}",
        sites.0, sites.1, sites.2
    );
    assert_eq!(programs, 20_000);
    assert_eq!((with_sites, sites), (1_995, (745, 1_153, 198)));
}

/// **The checker kills the reviewed defect**: the fused dispatches over the unfused plan's
/// offsets (S6-A as first committed) read and write the same bytes on YuNet — 14 of its 15 F1
/// dispatches; of the 430 oracle programs YuNet is the one it breaks — and break 419 of the 20,000
/// random DAGs. C31 alone could not see it: the oracle's revision 1 derived the fused lists from
/// the same unfused plan.
#[test]
fn semantic_check_finds_fused_dispatches_over_the_unfused_offsets() {
    let reused = |program: &GraphProgram| FusedProgram {
        arena: plan(program, |_| 0).expect("plan"),
        ..fuse(program, true).expect("plan")
    };
    let yunet = admit(1, &decode(&read("s3-onnx", "yunet.bin")), &CPU, 1).expect("admitted");
    let problems = semantic_problems(&yunet, &reused(&yunet));
    let self_alias: std::collections::BTreeSet<&str> = problems
        .iter()
        .filter(|p| p.starts_with("SELF-ALIAS"))
        .filter_map(|p| p.split_whitespace().nth(2))
        .collect();
    assert_eq!(self_alias.len(), 14, "{problems:?}");
    let oracle_bad: Vec<String> = oracle_programs()
        .into_iter()
        .filter(|(_, program)| !semantic_problems(program, &reused(program)).is_empty())
        .map(|(label, _)| label)
        .collect();
    assert_eq!(oracle_bad, ["yunet"]);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let bad = (0..20_000)
        .map(|_| random_program(&mut rng))
        .filter(|program| !semantic_problems(program, &reused(program)).is_empty())
        .count();
    println!("defect: yunet problems={} random bad={bad}", problems.len());
    assert_eq!(bad, 419);
}
