// =============================================================================
// File: stored_width.rs
// Description: The stored width of a backend's arena values, device-free (the ADR-0045 amendment of
//              2026-12-02, stored width): a list that states no width is planned as before on every
//              oracle program; a binary16 value takes half the bytes in whole 64-byte slots and first
//              fit packs it; a Slice or Concat copy goes only across one width; a width other than 2
//              or 4, or two widths for one value, is refused by name.
// Example: cargo test -p tenta-schedule --test stored_width
// =============================================================================

use std::collections::BTreeMap;
use std::path::PathBuf;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    OnnxGraphHead, OnnxGraphParseLimits, ProfileDescriptor, decode_onnx_graph_head,
    onnx_graph_body_hash,
};
use tenta_schedule::graph::{
    ArenaPlan, CopyPlacement, Dim, FusedStep, GraphProgram, GraphRefusal, GroupRole, GroupStep,
    NodeStep, PlacedCopy, PlacedStep, RealizationTable, ValueLocation, admit, fold_pads, fuse,
    group_steps, place_copies, plan_stated_steps,
};

// ---- programs of `f32` values -------------------------------------------------------------------

/// A program of `f32` values with these dimensions: value 0 an input port, the last value the one
/// output port, the others arena values (the plan before places them one after another).
fn program_of(dims: &[&[u64]]) -> (GraphProgram, ArenaPlan) {
    let program = GraphProgram {
        input_count: 1,
        weight_count: 0,
        // 66 is the `f32` tensor dtype code
        dtypes: vec![66; dims.len()],
        dims: dims
            .iter()
            .map(|dims| dims.iter().map(|dim| Dim::Static(*dim)).collect())
            .collect(),
        expressions: Vec::new(),
        nodes: Vec::new(),
        outputs: vec![(dims.len() - 1) as u32],
        input_symbols: vec![vec![0; dims[0].len()]],
        symbol_bounds: BTreeMap::new(),
        work_per_request: 0,
    };
    let mut at = 0_u64;
    let locations = (0..dims.len())
        .map(|value| {
            if value == 0 {
                ValueLocation::Input(0)
            } else if value + 1 == dims.len() {
                ValueLocation::Output(0)
            } else {
                let place = ValueLocation::Arena(at);
                at += (dims[value].iter().product::<u64>() * 4).next_multiple_of(64);
                place
            }
        })
        .collect();
    let before = ArenaPlan {
        arena_bytes_per_seat: at,
        steps: 0,
        locations,
        copies: Vec::new(),
    };
    (program, before)
}

fn compute(reads: &[u32], write: u32) -> PlacedStep {
    PlacedStep {
        reads: reads.to_vec(),
        write: Some(write),
        copy: PlacedCopy::None,
        stored_width: None,
    }
}

fn window(source: u32, at: u64, write: u32) -> PlacedStep {
    PlacedStep {
        reads: vec![source],
        write: Some(write),
        copy: PlacedCopy::Window { source, at },
        stored_width: None,
    }
}

fn part(operands: &[u32], position: usize, at: u64, write: u32) -> PlacedStep {
    PlacedStep {
        reads: vec![operands[position]],
        write: Some(write),
        copy: PlacedCopy::Part {
            operand: operands[position],
            at,
        },
        stored_width: None,
    }
}

/// The step stated at width `width`.
fn at(width: u8, step: PlacedStep) -> PlacedStep {
    PlacedStep {
        stored_width: Some(width),
        ..step
    }
}

/// The list with every dispatch that writes one of `values` stated at `width`.
fn stated(steps: &[PlacedStep], values: &[u32], width: u8) -> Vec<PlacedStep> {
    steps
        .iter()
        .map(|step| match step.write {
            Some(value) if values.contains(&value) => at(width, step.clone()),
            _ => step.clone(),
        })
        .collect()
}

fn arena_at(plan: &ArenaPlan, value: u32) -> u64 {
    match plan.locations[value as usize] {
        ValueLocation::Arena(at) => at,
        other => panic!("value {value} is not in the arena: {other:?}"),
    }
}

fn placed(
    program: &GraphProgram,
    before: &ArenaPlan,
    steps: &[PlacedStep],
) -> Option<CopyPlacement> {
    place_copies(program, before, &BTreeMap::new(), steps).expect("planned")
}

// ---- the oracle programs (the S3 and S6 fixtures) -------------------------------------------------

/// The CPU realization table of the S6 control, which admits every oracle program.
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

fn read(set: &str, name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(set)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{set}/{name}: {e}"))
}

fn decode(bytes: &[u8]) -> OnnxGraphHead {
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
    let profile = ProfileDescriptor {
        name: "onnx-graph".into(),
        version: 1,
        body_hash: onnx_graph_body_hash().expect("body"),
        schema_ref: ContentHash::new(SchemaId::new("onnx-schema-table", 1).expect("id"), digest),
    };
    decode_onnx_graph_head(bytes, &profile, &OnnxGraphParseLimits::FIXED)
        .expect("the oracle's heads parse")
        .0
}

/// The heads of a `TFS3PACK` file.
fn pack(set: &str, name: &str) -> Vec<(String, Vec<u8>)> {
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
            for _ in 0..weights {
                let n = u64::from_le_bytes(take(8).try_into().expect("u64")) as usize;
                take(n);
            }
            (label, head)
        })
        .collect()
}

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
        for (label, head) in pack(set, name) {
            if let Ok(program) = admit(1, &decode(&head), &CPU, 1) {
                out.push((label, program));
            }
        }
    }
    out
}

/// A fused list as a backend states it, nothing stated about widths.
fn fused_list(steps: &[FusedStep]) -> Vec<PlacedStep> {
    steps
        .iter()
        .map(|step| match step {
            FusedStep::Node { reads, write, .. } => compute(reads, *write),
            FusedStep::PortCopy { value, .. } => PlacedStep {
                write: None,
                ..compute(&[*value], 0)
            },
        })
        .collect()
}

/// The `f32` arena values a list writes.
fn arena_writes(program: &GraphProgram, before: &ArenaPlan, steps: &[PlacedStep]) -> Vec<u32> {
    steps
        .iter()
        .filter_map(|step| step.write)
        .filter(|value| {
            program.dtypes[*value as usize] == 66
                && matches!(before.locations[*value as usize], ValueLocation::Arena(_))
        })
        .collect()
}

// ---- decision 5: no width, today's plan ---------------------------------------------------------

/// **A list that states no width is today's plan, byte for byte**, on every oracle program (YuNet,
/// the 387 S2-C21 graphs, the S1/S2 heads and the near-miss heads), fused and unfused: stating
/// `f32` for every arena value gives the same plan and the same placement as stating nothing, and
/// YuNet's fused list is planned at its pinned figure. Stated at binary16, every list that had a
/// plan has one, no larger.
#[test]
fn a_list_that_states_no_width_is_planned_as_before() {
    let mut checked = 0;
    for (label, program) in oracle_programs() {
        for variant in [true, false] {
            let fused = fuse(&program, variant).expect("fused");
            let none = fused_list(&fused.steps);
            let values = arena_writes(&program, &fused.arena, &none);
            let wide = stated(&none, &values, 4);
            let views = BTreeMap::new();
            let plan = plan_stated_steps(&program, &fused.arena, &views, &none).expect("planned");
            assert_eq!(
                plan_stated_steps(&program, &fused.arena, &views, &wide).expect("planned"),
                plan,
                "{label} {variant}"
            );
            assert_eq!(
                place_copies(&program, &fused.arena, &views, &wide).expect("planned"),
                place_copies(&program, &fused.arena, &views, &none).expect("planned"),
                "{label} {variant}"
            );
            let half = stated(&none, &values, 2);
            let narrow = plan_stated_steps(&program, &fused.arena, &views, &half).expect("planned");
            assert_eq!(narrow.is_some(), plan.is_some(), "{label} {variant}");
            if let (Some(plan), Some(narrow)) = (&plan, &narrow) {
                assert!(
                    narrow.arena_bytes_per_seat <= plan.arena_bytes_per_seat,
                    "{label} {variant}"
                );
            }
            if label == "yunet" && variant {
                let plan = plan.expect("yunet plans");
                assert_eq!(plan.arena_bytes_per_seat, 16_384_000, "the fused arena");
                let narrow = narrow.expect("yunet plans at half");
                assert_eq!(narrow.arena_bytes_per_seat, 8_192_000, "half of it");
            }
            checked += 1;
        }
    }
    assert!(checked > 800, "{checked}");
}

// ---- decision 3: sized by the stored width --------------------------------------------------------

/// **A binary16 value takes half the bytes, in whole 64-byte slots, and first fit packs it.**
/// 75 elements are 300 bytes (320 in slots) at `f32` and 150 bytes (192 in slots) at binary16. Two
/// half values fit the hole one `f32` value left, where at `f32` the second goes past its
/// neighbour.
///
/// **Mutation.** Size a value by its dtype alone: every figure at binary16 doubles.
#[test]
fn a_half_value_takes_half_the_bytes_in_whole_slots() {
    let odd: &[u64] = &[1, 3, 5, 5];
    let (program, before) = program_of(&[odd, odd, odd, odd]);
    let steps = vec![compute(&[0], 1), compute(&[1], 2), compute(&[2], 3)];
    let plan = |steps: &[PlacedStep]| {
        plan_stated_steps(&program, &before, &BTreeMap::new(), steps)
            .expect("planned")
            .expect("plans")
    };
    let wide = plan(&steps);
    assert_eq!([arena_at(&wide, 1), arena_at(&wide, 2)], [0, 320]);
    assert_eq!(wide.arena_bytes_per_seat, 640);
    let half = plan(&stated(&steps, &[1, 2], 2));
    assert_eq!([arena_at(&half, 1), arena_at(&half, 2)], [0, 192]);
    assert_eq!(half.arena_bytes_per_seat, 384);
    // one half and one f32
    let mixed = plan(&stated(&steps, &[1], 2));
    assert_eq!([arena_at(&mixed, 1), arena_at(&mixed, 2)], [0, 192]);
    assert_eq!(mixed.arena_bytes_per_seat, 512);

    // a (f32) and b (f32) live; c and d (half) take a's place once a is read for the last time
    let plane: &[u64] = &[1, 16, 8, 8];
    let (program, before) = program_of(&[plane, plane, plane, plane, plane, plane]);
    let steps = vec![
        compute(&[0], 1),
        compute(&[1], 2),
        compute(&[2], 3),
        compute(&[2, 3], 4),
        compute(&[4], 5),
    ];
    let plan = |steps: &[PlacedStep]| {
        plan_stated_steps(&program, &before, &BTreeMap::new(), steps)
            .expect("planned")
            .expect("plans")
    };
    let wide = plan(&steps);
    assert_eq!(
        [1, 2, 3, 4].map(|value| arena_at(&wide, value)),
        [0, 4096, 0, 8192]
    );
    assert_eq!(wide.arena_bytes_per_seat, 12_288);
    let half = plan(&stated(&steps, &[3, 4], 2));
    assert_eq!(
        [1, 2, 3, 4].map(|value| arena_at(&half, value)),
        [0, 4096, 0, 2048]
    );
    assert_eq!(half.arena_bytes_per_seat, 8192);
    let all = plan(&stated(&steps, &[1, 2, 3, 4], 2));
    assert_eq!(
        [1, 2, 3, 4].map(|value| arena_at(&all, value)),
        [0, 2048, 0, 4096]
    );
    assert_eq!(all.arena_bytes_per_seat, 6144);
}

// ---- decision 4: a copy goes only across one width ------------------------------------------------

/// **A Slice or a Concat part goes only where it and the bytes it lies in share a width**, its
/// offset counted at that width. `y` is cut into `a` and `b`, `c = f(b)`, `r = concat(a, b, c)`.
/// At one width every copy goes (at binary16 every offset halves); where `y` is `f32` and the rest
/// half, both windows stay dispatches (they convert) and the parts go; where `c` is `f32` and the
/// rest half, its part stays a dispatch.
#[test]
fn a_copy_goes_only_across_one_width() {
    let plane: &[u64] = &[1, 16, 8, 8];
    let (program, before) = program_of(&[
        plane,          // 0 input
        &[1, 32, 8, 8], // 1 y
        plane,          // 2 a = y[:, :16]
        plane,          // 3 b = y[:, 16:]
        plane,          // 4 c = f(b)
        &[1, 48, 8, 8], // 5 r = concat(a, b, c)
        &[1, 48, 8, 8], // 6 z = g(r)
        &[1, 48, 8, 8], // 7 the port
    ]);
    // the offsets as `slice_run` and `concat_part_run` count them, at the dtype's width
    let steps = vec![
        compute(&[0], 1),
        window(1, 0, 2),
        window(1, 4096, 3),
        compute(&[3], 4),
        part(&[2, 3, 4], 0, 0, 5),
        part(&[2, 3, 4], 1, 4096, 5),
        part(&[2, 3, 4], 2, 8192, 5),
        compute(&[5], 6),
        compute(&[6], 7),
    ];
    let unstated = placed(&program, &before, &steps).expect("placed");

    // f32 stated: the plan of the list that states nothing
    let wide = placed(&program, &before, &stated(&steps, &[1, 2, 3, 4, 5, 6], 4));
    assert_eq!(wide.as_ref(), Some(&unstated));
    assert_eq!(unstated.elided, [1, 2, 4, 5, 6]);

    // binary16 throughout: every copy goes, every offset halves
    let half = placed(&program, &before, &stated(&steps, &[1, 2, 3, 4, 5, 6], 2)).expect("placed");
    assert_eq!(half.elided, [1, 2, 4, 5, 6]);
    assert_eq!(
        half.inside,
        BTreeMap::from([(1, (5, 0)), (2, (5, 0)), (3, (5, 2048)), (4, (5, 4096))])
    );
    let r = arena_at(&half.arena, 5);
    assert_eq!(
        [1, 2, 3, 4].map(|value| arena_at(&half.arena, value)),
        [r, r, r + 2048, r + 4096]
    );
    assert_eq!(half.arena.arena_bytes_per_seat, 2 * 6144);

    // y f32, the rest half: the windows convert, so they stay; a, b and c land in r
    let cut = placed(&program, &before, &stated(&steps, &[2, 3, 4, 5, 6], 2)).expect("placed");
    assert_eq!(cut.elided, [4, 5, 6]);
    assert_eq!(
        cut.inside,
        BTreeMap::from([(2, (5, 0)), (3, (5, 2048)), (4, (5, 4096))])
    );

    // c f32, the rest half: c's part converts and stays; y (a and b) lands in r
    let part_stays =
        placed(&program, &before, &stated(&steps, &[1, 2, 3, 5, 6], 2)).expect("placed");
    assert_eq!(part_stays.elided, [1, 2, 4, 5]);
    assert_eq!(
        part_stays.inside,
        BTreeMap::from([(1, (5, 0)), (2, (5, 0)), (3, (5, 2048))])
    );
    // the part that stays writes its own run of r and reads c alone
    let c = arena_at(&part_stays.arena, 4);
    let r = arena_at(&part_stays.arena, 5);
    assert!(c + 4096 <= r || r + 6144 <= c, "c {c} meets r {r}");

    // r f32, its parts half: no part lands in it, and the windows still go inside y
    let parts_stay = placed(&program, &before, &stated(&steps, &[1, 2, 3, 4], 2)).expect("placed");
    assert_eq!(parts_stay.elided, [1, 2]);
    assert_eq!(
        parts_stay.inside,
        BTreeMap::from([(2, (1, 0)), (3, (1, 2048))])
    );
}

// ---- decision 7: a statement the planner cannot place is refused ----------------------------------

/// **A width other than 2 or 4, two widths for one value, or a width on a dispatch that writes no
/// `f32` arena value, is refused by name**, by every entry of the planner, before anything is
/// planned. The refusal names the dispatch and the width, and it is `UNSUPPORTED`.
#[test]
fn a_width_the_planner_cannot_place_is_refused_by_name() {
    let plane: &[u64] = &[1, 16, 8, 8];
    let (program, before) = program_of(&[plane, plane, plane, &[1, 32, 8, 8], &[1, 32, 8, 8]]);
    let steps = vec![
        compute(&[0], 1),
        compute(&[0], 2),
        part(&[1, 2], 0, 0, 3),
        part(&[1, 2], 1, 4096, 3),
        compute(&[3], 4),
    ];
    let none = BTreeMap::new();
    let refused = |steps: &[PlacedStep]| -> GraphRefusal {
        let stated = plan_stated_steps(&program, &before, &none, steps).expect_err("refused");
        assert_eq!(
            place_copies(&program, &before, &none, steps).expect_err("refused"),
            stated
        );
        let grouped: Vec<GroupStep> = steps
            .iter()
            .map(|step| GroupStep {
                step: step.clone(),
                result: step.write,
                role: GroupRole::Elementwise,
            })
            .collect();
        assert_eq!(
            group_steps(&program, &before, &none, &grouped, 8, |_| true).expect_err("refused"),
            stated
        );
        let padded: Vec<NodeStep> = steps
            .iter()
            .map(|step| NodeStep {
                step: step.clone(),
                node: None,
                part: None,
            })
            .collect();
        assert_eq!(
            fold_pads(&program, &before, &none, &padded, |_| true).expect_err("refused"),
            stated
        );
        stated
    };

    // width 3
    let mut three = steps.clone();
    three[1] = at(3, three[1].clone());
    let refusal = refused(&three);
    assert_eq!(refusal, GraphRefusal::StoredWidth { step: 1, width: 3 });
    assert_eq!(refusal.rule(), "StoredWidth");
    assert!(refusal.is_unsupported());

    // two widths for r at its two parts
    let mut two = steps.clone();
    two[2] = at(2, two[2].clone());
    two[3] = at(4, two[3].clone());
    assert_eq!(
        refused(&two),
        GraphRefusal::StoredWidth { step: 3, width: 4 }
    );
    // the same width at both is one statement
    let mut one = steps.clone();
    one[2] = at(2, one[2].clone());
    one[3] = at(2, one[3].clone());
    assert!(plan_stated_steps(&program, &before, &none, &one).is_ok());

    // a width for the output port, and for a dispatch that writes nothing in the plan
    let mut port = steps.clone();
    port[4] = at(2, port[4].clone());
    assert_eq!(
        refused(&port),
        GraphRefusal::StoredWidth { step: 4, width: 2 }
    );
    let mut nothing = steps.clone();
    nothing[4] = PlacedStep {
        write: None,
        stored_width: Some(4),
        ..nothing[4].clone()
    };
    assert_eq!(
        refused(&nothing),
        GraphRefusal::StoredWidth { step: 4, width: 4 }
    );

    // a width for an integer value
    let (mut program, before) = program_of(&[plane, plane, plane]);
    program.dtypes[1] = 98;
    let steps = vec![at(4, compute(&[0], 1)), compute(&[1], 2)];
    assert_eq!(
        plan_stated_steps(&program, &before, &none, &steps).expect_err("refused"),
        GraphRefusal::StoredWidth { step: 0, width: 4 }
    );

    // a view holds its owner's width: a second width for its bytes is two widths
    let (program, before) = program_of(&[plane, plane, plane, plane]);
    let views = BTreeMap::from([(2, 1)]);
    let steps = vec![
        at(2, compute(&[0], 1)),
        at(4, compute(&[0], 2)),
        compute(&[2], 3),
    ];
    assert_eq!(
        plan_stated_steps(&program, &before, &views, &steps).expect_err("refused"),
        GraphRefusal::StoredWidth { step: 1, width: 4 }
    );
}
