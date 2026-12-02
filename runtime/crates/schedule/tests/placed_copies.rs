// =============================================================================
// File: placed_copies.rs
// Description: `place_copies`, device-free: which Slice and Concat dispatches of a backend's list
//              go, where the values that stay live, and that no dispatch of the answer writes a byte
//              another value still holds (the ADR-0045 amendment of 2026-11-30, placed copies); and
//              `plan_stated_steps`, the same plan over a list with nothing elided; and `slice_run`
//              and `concat_part_run`, which say when a Slice or a Concat operand is one run of bytes.
// Example: cargo test -p tenta-schedule --test placed_copies
// =============================================================================

use std::collections::BTreeMap;
use tenta_schedule::graph::{
    ArenaPlan, CopyPlacement, Dim, GraphProgram, PlacedCopy, PlacedStep, ValueLocation,
    concat_part_run, place_copies, plan_stated_steps, slice_run,
};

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
                at += bytes(dims[value]).next_multiple_of(64);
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

fn bytes(dims: &[u64]) -> u64 {
    dims.iter().product::<u64>() * 4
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

fn arena(placement: &CopyPlacement, value: u32) -> u64 {
    match placement.arena.locations[value as usize] {
        ValueLocation::Arena(at) => at,
        other => panic!("value {value} is {other:?}"),
    }
}

/// **Every value of the answer owns its bytes while it is used**: over the dispatches that stay, two
/// arena values that do not share an owner and whose uses (first write to last read or write)
/// overlap never share a byte, and every value lies inside the arena.
fn check_lifetimes(program: &GraphProgram, steps: &[PlacedStep], placement: &CopyPlacement) {
    let kept: Vec<&PlacedStep> = steps
        .iter()
        .enumerate()
        .filter(|(index, _)| !placement.elided.contains(index))
        .map(|(_, step)| step)
        .collect();
    let owner = |value: u32| {
        placement
            .inside
            .get(&value)
            .map_or(value, |(owner, _)| *owner)
    };
    let span = |value: u32| match placement.arena.locations[value as usize] {
        ValueLocation::Arena(at) => {
            let length = program
                .bytes_with(value, &program.symbol_bounds)
                .expect("bytes");
            Some((at, at + length))
        }
        _ => None,
    };
    let mut uses: BTreeMap<u32, (usize, usize)> = BTreeMap::new();
    for (index, step) in kept.iter().enumerate() {
        for value in step.reads.iter().chain(&step.write) {
            if span(*value).is_some() {
                let entry = uses.entry(*value).or_insert((index, index));
                entry.1 = index;
            }
        }
    }
    // a value is held from the first use of anything inside its owner to the last
    let mut held: BTreeMap<u32, (usize, usize)> = BTreeMap::new();
    for (value, (first, last)) in &uses {
        let entry = held.entry(owner(*value)).or_insert((*first, *last));
        entry.0 = entry.0.min(*first);
        entry.1 = entry.1.max(*last);
    }
    for value in uses.keys() {
        let (start, end) = span(*value).expect("an arena value");
        assert!(end <= placement.arena.arena_bytes_per_seat, "value {value}");
        for other in uses.keys() {
            if owner(*other) == owner(*value) {
                continue;
            }
            let (from, to) = span(*other).expect("an arena value");
            let (a, b) = (held[&owner(*value)], held[&owner(*other)]);
            let together = a.0 <= b.1 && b.0 <= a.1;
            assert!(
                !(together && start < to && from < end),
                "values {value} and {other} share bytes while both are held"
            );
        }
    }
}

/// **The dispatches that stay, run over one arena, read what the whole list computes**: every value
/// is a row of tags, one a 64-byte slot (`(value, slot)` where a product writes it, the source's or
/// the operand's where a copy moves it). The whole list gives each value its tags; the list that
/// stays then runs over the arena at the answer's locations, and each dispatch must find, at every
/// value it reads, exactly that value's tags before it writes its own.
fn check_tags(
    program: &GraphProgram,
    views: &BTreeMap<u32, u32>,
    steps: &[PlacedStep],
    placement: &CopyPlacement,
) {
    // a view is its source's bytes
    let of = |value: u32| *views.get(&value).unwrap_or(&value);
    let slots = |value: u32| {
        (program
            .bytes_with(value, &program.symbol_bounds)
            .expect("bytes")
            / 64) as usize
    };
    let mut tags: BTreeMap<u32, Vec<(u32, usize)>> = BTreeMap::new();
    tags.insert(0, (0..slots(0)).map(|slot| (0, slot)).collect());
    for step in steps {
        let write = step.write.expect("a value");
        match step.copy {
            PlacedCopy::None => {
                tags.insert(write, (0..slots(write)).map(|slot| (write, slot)).collect());
            }
            PlacedCopy::Window { source, at } => {
                let from = (at / 64) as usize;
                let row = tags[&of(source)][from..from + slots(write)].to_vec();
                tags.insert(write, row);
            }
            PlacedCopy::Part { operand, at } => {
                let row = tags[&of(operand)].clone();
                let whole = tags
                    .entry(write)
                    .or_insert_with(|| vec![(u32::MAX, 0); slots(write)]);
                let from = (at / 64) as usize;
                whole[from..from + row.len()].copy_from_slice(&row);
            }
        }
    }
    let at = |value: u32| match placement.arena.locations[value as usize] {
        ValueLocation::Arena(at) => Some((at / 64) as usize),
        _ => None,
    };
    let mut arena =
        vec![(u32::MAX, usize::MAX); (placement.arena.arena_bytes_per_seat / 64) as usize];
    for (index, step) in steps.iter().enumerate() {
        if placement.elided.contains(&index) {
            continue;
        }
        let write = step.write.expect("a value");
        let read_bytes: Vec<u32> = match step.copy {
            PlacedCopy::None => step.reads.clone(),
            PlacedCopy::Window { source, .. } => vec![source],
            PlacedCopy::Part { operand, .. } => vec![operand],
        };
        for read in read_bytes {
            if let Some(from) = at(read) {
                assert!(
                    arena[from..from + slots(read)] == tags[&of(read)][..],
                    "dispatch {index} reads value {read}, whose bytes are no longer its own"
                );
            }
        }
        let Some(to) = at(write) else { continue };
        match step.copy {
            PlacedCopy::None => arena[to..to + slots(write)].copy_from_slice(
                &(0..slots(write))
                    .map(|slot| (write, slot))
                    .collect::<Vec<_>>(),
            ),
            PlacedCopy::Window { source, at: from } => {
                let from = (from / 64) as usize;
                let row = tags[&of(source)][from..from + slots(write)].to_vec();
                arena[to..to + slots(write)].copy_from_slice(&row);
            }
            PlacedCopy::Part { operand, at: lands } => {
                let to = to + (lands / 64) as usize;
                let row = tags[&of(operand)].clone();
                arena[to..to + row.len()].copy_from_slice(&row);
            }
        }
    }
}

/// **A split and its Concat cost no copy** (the block of the YOLO detectors: a product, its two
/// halves, a product of the second half, the three joined): both Slices and all three parts go, the
/// product is written where the joined result lies, the second product behind it, and what reads
/// the joined result reads them in place.
///
/// **Mutation.** Place the owner at the result's start instead of the part's offset: the places and
/// the tag run below fail.
#[test]
fn a_split_and_its_concat_cost_no_copy() {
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
    let placement = place_copies(&program, &before, &BTreeMap::new(), &steps)
        .expect("planned")
        .expect("placed");
    assert_eq!(placement.elided, [1, 2, 4, 5, 6]);
    assert_eq!(
        placement.inside,
        BTreeMap::from([(1, (5, 0)), (2, (5, 0)), (3, (5, 4096)), (4, (5, 8192))])
    );
    let r = arena(&placement, 5);
    assert_eq!(
        [1, 2, 3, 4].map(|value| arena(&placement, value)),
        [r, r, r + 4096, r + 8192]
    );
    check_tags(&program, &BTreeMap::new(), &steps, &placement);
    // r and z, where the list before held y, a, b, c, r and z
    assert_eq!(placement.arena.arena_bytes_per_seat, 2 * 12_288);
    assert_eq!(
        placement.arena.locations[7],
        ValueLocation::Output(0),
        "a port stays a port"
    );
    check_lifetimes(&program, &steps, &placement);
}

/// **What stays a copy**: an operand that is an input port or an output port, an operand another
/// result already holds, a part or a window off the 64-byte slots, a value with a symbolic
/// dimension, and a window whose result has a second writer. A list with nothing to place answers
/// `None`.
///
/// **Mutations.** Let a part land off a slot; let a window's result have a second writer: the copy
/// each guards goes.
#[test]
fn a_copy_that_cannot_be_placed_stays() {
    let plane: &[u64] = &[1, 16, 8, 8];
    // an input operand, and an operand two results name: the first result takes it
    let (program, before) = program_of(&[
        plane,          // 0 input
        plane,          // 1 a
        &[1, 32, 8, 8], // 2 r1 = concat(input, a)
        &[1, 32, 8, 8], // 3 r2 = concat(a, b)
        plane,          // 4 b
        &[1, 32, 8, 8], // 5 the port
    ]);
    let steps = vec![
        compute(&[0], 1),
        compute(&[0], 4),
        part(&[0, 1], 0, 0, 2),
        part(&[0, 1], 1, 4096, 2),
        part(&[1, 4], 0, 0, 3),
        part(&[1, 4], 1, 4096, 3),
        compute(&[2, 3], 5),
    ];
    let placement = place_copies(&program, &before, &BTreeMap::new(), &steps)
        .expect("planned")
        .expect("placed");
    assert_eq!(placement.elided, [3, 5], "a in r1, b in r2");
    assert_eq!(placement.inside[&1], (2, 4096));
    assert_eq!(placement.inside[&4], (3, 4096));
    check_lifetimes(&program, &steps, &placement);

    // off the slots: three channels of 5 x 5 are 300 bytes
    let odd: &[u64] = &[1, 3, 5, 5];
    let (program, before) = program_of(&[odd, odd, odd, &[1, 6, 5, 5], &[1, 6, 5, 5]]);
    let steps = vec![
        compute(&[0], 1),
        compute(&[0], 2),
        part(&[1, 2], 0, 0, 3),
        part(&[1, 2], 1, 300, 3),
        compute(&[3], 4),
    ];
    assert_eq!(
        place_copies(&program, &before, &BTreeMap::new(), &steps).expect("planned"),
        None
    );

    // a part that starts off a slot though its operand is whole slots
    let (program, before) = program_of(&[odd, odd, plane, &[1, 19, 8, 8], &[1, 19, 8, 8]]);
    let mixed: &[u64] = &[1, 3, 5, 5];
    assert_eq!(bytes(mixed), 300);
    let steps = vec![
        compute(&[0], 1),
        compute(&[0], 2),
        part(&[1, 2], 0, 0, 3),
        part(&[1, 2], 1, 300, 3),
        compute(&[3], 4),
    ];
    assert_eq!(
        place_copies(&program, &before, &BTreeMap::new(), &steps).expect("planned"),
        None
    );

    // one value twice in a result: its first part takes it, the second copies it
    let (program, before) = program_of(&[plane, plane, &[1, 32, 8, 8], &[1, 32, 8, 8]]);
    let steps = vec![
        compute(&[0], 1),
        part(&[1, 1], 0, 0, 2),
        part(&[1, 1], 1, 4096, 2),
        compute(&[2], 3),
    ];
    let placement = place_copies(&program, &before, &BTreeMap::new(), &steps)
        .expect("planned")
        .expect("placed");
    assert_eq!(placement.elided, [1]);
    check_tags(&program, &BTreeMap::new(), &steps, &placement);

    // a symbolic dimension, and a result with two writers
    let (mut program, before) = program_of(&[plane, &[1, 32, 8, 8], plane, plane]);
    let steps = vec![compute(&[0], 1), window(1, 4096, 2), compute(&[2], 3)];
    assert!(
        place_copies(&program, &before, &BTreeMap::new(), &steps)
            .expect("planned")
            .is_some()
    );
    let twice = vec![
        compute(&[0], 1),
        window(1, 4096, 2),
        compute(&[0], 2),
        compute(&[2], 3),
    ];
    assert_eq!(
        place_copies(&program, &before, &BTreeMap::new(), &twice).expect("planned"),
        None
    );
    program.dims[1][3] = Dim::Expr(0);
    assert_eq!(
        place_copies(&program, &before, &BTreeMap::new(), &steps).expect("planned"),
        None
    );
}

/// **A result inside a result, and a view between them**: the inner Concat's operands land in the
/// outer result through the inner one, a Reshape of the inner result (a view the backend already
/// elided) included, and a part the placement cannot take stays the one copy of its Concat.
#[test]
fn a_result_inside_a_result_carries_its_operands() {
    let plane: &[u64] = &[1, 16, 8, 8];
    let (program, before) = program_of(&[
        plane,          // 0 input
        plane,          // 1 a
        plane,          // 2 b
        &[1, 32, 8, 8], // 3 inner = concat(a, b)
        &[1, 32, 64],   // 4 a view of inner
        &[1, 48, 64],   // 5 outer = concat(view, input as [1, 16, 64])
        &[1, 48, 64],   // 6 the port
    ]);
    let views = BTreeMap::from([(4, 3)]);
    let steps = vec![
        compute(&[0], 1),
        compute(&[1], 2),
        part(&[1, 2], 0, 0, 3),
        part(&[1, 2], 1, 4096, 3),
        part(&[4, 0], 0, 0, 5),
        part(&[4, 0], 1, 8192, 5),
        compute(&[5], 6),
    ];
    let placement = place_copies(&program, &before, &views, &steps)
        .expect("planned")
        .expect("placed");
    assert_eq!(placement.elided, [2, 3, 4], "the input's part stays");
    assert_eq!(
        placement.inside,
        BTreeMap::from([(1, (5, 0)), (2, (5, 4096)), (3, (5, 0)), (4, (5, 0))])
    );
    let outer = arena(&placement, 5);
    assert_eq!(
        [1, 2, 3, 4].map(|value| arena(&placement, value)),
        [outer, outer + 4096, outer, outer]
    );
    assert_eq!(placement.arena.arena_bytes_per_seat, 12_288);
    check_lifetimes(&program, &steps, &placement);
    check_tags(&program, &views, &steps, &placement);
}

/// **Lists drawn at random keep every value's bytes its own**: chains of products, splits and joins
/// over planes of whole slots, with values read again long after they were joined; whatever the
/// placement takes, the lifetime check holds and the dispatches that stay name only placed values.
#[test]
fn random_lists_keep_every_values_bytes() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % bound
    };
    let mut placed_lists = 0;
    for _ in 0..400 {
        // value 0 the input; every value `[1, channels, 4, 4]` with channels a multiple of 4 (64 bytes)
        let mut channels: Vec<u64> = vec![4];
        let mut steps: Vec<PlacedStep> = Vec::new();
        for _ in 0..(6 + next(18)) {
            let have = channels.len() as u32;
            match next(4) {
                0 | 1 => {
                    let read = next(u64::from(have)) as u32;
                    channels.push(4 * (1 + next(4)));
                    steps.push(compute(&[read], have));
                }
                2 => {
                    // the two halves of a value of at least eight channels
                    let wide: Vec<u32> = (1..have).filter(|v| channels[*v as usize] >= 8).collect();
                    let Some(source) = wide.get(next(wide.len().max(1) as u64) as usize) else {
                        continue;
                    };
                    let half = channels[*source as usize] / 8 * 4;
                    let rest = channels[*source as usize] - half;
                    channels.push(half);
                    steps.push(window(*source, 0, have));
                    channels.push(rest);
                    steps.push(window(*source, half * 64, have + 1));
                }
                _ => {
                    let count = 2 + next(3) as usize;
                    let operands: Vec<u32> =
                        (0..count).map(|_| next(u64::from(have)) as u32).collect();
                    let mut at = 0;
                    for position in 0..count {
                        steps.push(part(&operands, position, at, have));
                        at += channels[operands[position] as usize] * 64;
                    }
                    channels.push(at / 64);
                }
            }
        }
        // the port reads the last value
        let last = channels.len() as u32 - 1;
        channels.push(channels[last as usize]);
        steps.push(compute(&[last], last + 1));
        let dims: Vec<Vec<u64>> = channels.iter().map(|c| vec![1, *c, 4, 4]).collect();
        let dims: Vec<&[u64]> = dims.iter().map(Vec::as_slice).collect();
        let (program, before) = program_of(&dims);
        let Some(placement) =
            place_copies(&program, &before, &BTreeMap::new(), &steps).expect("planned")
        else {
            continue;
        };
        placed_lists += 1;
        check_lifetimes(&program, &steps, &placement);
        check_tags(&program, &BTreeMap::new(), &steps, &placement);
        for (index, step) in steps.iter().enumerate() {
            if placement.elided.contains(&index) {
                assert_ne!(step.copy, PlacedCopy::None, "only a copy goes");
                continue;
            }
            for value in step.reads.iter().chain(&step.write) {
                assert_ne!(
                    placement.arena.locations[*value as usize],
                    ValueLocation::Absorbed,
                    "a dispatch that stays names value {value}, which has no place"
                );
            }
        }
    }
    assert!(placed_lists > 200, "{placed_lists} lists placed");
}

/// **A list planned as its backend states it** (`plan_stated_steps`): a product `y = f(x)` followed
/// by `z = g(y)` frees `x` at the product, so `z` takes `x`'s bytes; a backend that will run the two
/// as one dispatch states the second as reading `x` too, and `z` then lies on neither. Views are
/// their sources' bytes, through a chain of them, and a list that reads a value nothing wrote plans
/// nothing.
///
/// **Mutation.** Release a dispatch's reads before its write is placed: the joined step's write lands on
/// `x`, the answer's own check refuses the plan and the second expectation fails (as the random lists do).
#[test]
fn a_stated_list_is_planned_as_stated() {
    let plane: &[u64] = &[1, 16, 8, 8];
    let (program, before) = program_of(&[plane, plane, plane, plane, plane, plane]);
    // 0 input, 1 x, 2 y = f(x), 3 z = g(y), 4 w = h(z), 5 the port
    let apart = vec![
        compute(&[0], 1),
        compute(&[1], 2),
        compute(&[2], 3),
        compute(&[3], 4),
        compute(&[4], 5),
    ];
    let place = |plan: &ArenaPlan, value: usize| match plan.locations[value] {
        ValueLocation::Arena(at) => at,
        other => panic!("value {value} is {other:?}"),
    };
    let checked = |steps: &[PlacedStep], views: &BTreeMap<u32, u32>, arena: ArenaPlan| {
        let placement = CopyPlacement {
            elided: Vec::new(),
            arena,
            inside: views.iter().map(|(view, of)| (*view, (*of, 0))).collect(),
        };
        check_lifetimes(&program, steps, &placement);
        check_tags(&program, views, steps, &placement);
        placement.arena
    };
    let none = BTreeMap::new();
    let plan = plan_stated_steps(&program, &before, &none, &apart)
        .expect("planned")
        .expect("a plan");
    let plan = checked(&apart, &none, plan);
    assert_eq!(place(&plan, 3), place(&plan, 1), "z takes x's bytes");
    assert_eq!(plan.arena_bytes_per_seat, 2 * 4096);
    assert_eq!(plan.locations[5], ValueLocation::Output(0));

    let mut joined = apart.clone();
    joined[2] = compute(&[2, 1], 3);
    let plan = plan_stated_steps(&program, &before, &none, &joined)
        .expect("planned")
        .expect("a plan");
    let plan = checked(&joined, &none, plan);
    assert_ne!(place(&plan, 3), place(&plan, 1));
    assert_ne!(place(&plan, 3), place(&plan, 2));
    assert_eq!(plan.arena_bytes_per_seat, 3 * 4096);

    // 2 a view of x and 3 a view of that view: both are x's bytes, and x lives while they are read
    let views = BTreeMap::from([(2, 1), (3, 2)]);
    let through = vec![compute(&[0], 1), compute(&[3], 4), compute(&[4], 5)];
    let plan = plan_stated_steps(&program, &before, &views, &through)
        .expect("planned")
        .expect("a plan");
    assert_eq!(
        [1, 2, 3].map(|value| place(&plan, value)),
        [place(&plan, 1); 3]
    );
    assert_ne!(place(&plan, 4), place(&plan, 1));

    // a value nothing wrote
    let unwritten = vec![compute(&[0], 1), compute(&[2], 3), compute(&[3], 5)];
    assert_eq!(
        plan_stated_steps(&program, &before, &none, &unwritten).expect("planned"),
        None
    );
    // views that name each other own no bytes
    let cycle = BTreeMap::from([(2, 3), (3, 2)]);
    assert_eq!(
        plan_stated_steps(&program, &before, &cycle, &through).expect("planned"),
        None
    );
}

/// **A list is never planned past the places it was handed**: a small value `a`, two values twice
/// as large (`b = f(a)`, `c = g(b)`) and a Slice of `c`'s first half. The plan before holds `a` in
/// the arena's second slot (a dispatch grouped away before it left the first free), `b` behind it and
/// `c` at the start. Planned from nothing by first fit, `a` takes the first slot, `b` lands one slot
/// in and `c` finds no run of its size below them: the arena grows by a slot (the Apple GPU's
/// recognition graph grew so under `place_copies`). With each value first tried at the place the
/// plan before gave it, the list is planned within that plan, by `place_copies` and by
/// `plan_stated_steps`.
///
/// **Mutation.** Answer the first-fit plan alone in `plan_owned_either`: both arenas are 320 bytes.
#[test]
fn a_list_is_never_planned_past_the_places_it_was_handed() {
    const ROW: &[u64] = &[1, 16];
    const WIDE: &[u64] = &[1, 32];
    // 0 input, 1 a, 2 b = f(a), 3 c = g(b), 4 c's first half, 5 the port
    let (program, loose) = program_of(&[ROW, ROW, WIDE, WIDE, ROW, ROW]);
    let before = ArenaPlan {
        arena_bytes_per_seat: 256,
        locations: vec![
            ValueLocation::Input(0),
            ValueLocation::Arena(64),
            ValueLocation::Arena(128),
            ValueLocation::Arena(0),
            ValueLocation::Arena(128),
            ValueLocation::Output(0),
        ],
        ..loose
    };
    let none = BTreeMap::new();
    let steps = vec![
        compute(&[0], 1),
        compute(&[1], 2),
        compute(&[2], 3),
        window(3, 0, 4),
        compute(&[4], 5),
    ];
    let placement = place_copies(&program, &before, &none, &steps)
        .expect("planned")
        .expect("a copy goes");
    assert_eq!(placement.elided, [3]);
    assert_eq!(placement.arena.arena_bytes_per_seat, 256);
    assert_eq!(
        [1, 2, 3].map(|value| arena(&placement, value)),
        [64, 128, 0]
    );
    check_lifetimes(&program, &steps, &placement);
    check_tags(&program, &none, &steps, &placement);

    let stated = vec![
        compute(&[0], 1),
        compute(&[1], 2),
        compute(&[2], 3),
        compute(&[3], 4),
        compute(&[4], 5),
    ];
    let plan = plan_stated_steps(&program, &before, &none, &stated)
        .expect("planned")
        .expect("a plan");
    assert_eq!(plan.arena_bytes_per_seat, 256);
}

/// **Which copies are one run of bytes** (`slice_run`, `concat_part_run`): a Slice of step one that
/// cuts one axis behind axes of extent one, with the specification's wraps and clamps and through
/// two cuts of one axis; a Concat operand behind axes of extent one. Everything else is `None`.
///
/// **Mutations.** Leave a negative start unwrapped in `slice_run`: the selection from `-6` answers
/// offset zero and the second expectation fails. Let a second cut axis pass: the rows and columns
/// cut together answer an offset.
#[test]
fn runs_of_bytes_are_named() {
    let (program, _) = program_of(&[
        &[1, 8, 4, 4], // 0
        &[1, 2, 4, 4], // 1
        &[1, 8, 2, 4], // 2
        &[2, 8, 4, 4], // 3
        &[1, 6, 4, 4], // 4
        &[1, 8, 4, 4], // 5
        &[1, 1, 8, 4], // 6
        &[1, 1, 2, 4], // 7
        &[1, 1, 6, 4], // 8
        &[1, 1, 2, 2], // 9
        &[2, 2, 4, 4], // 10
        &[1, 8, 4, 4], // 11, the port
    ]);
    // channels 2 and 3 of eight: two planes of sixteen f32 in
    assert_eq!(slice_run(&program, 0, 1, &[(1, 2, 4, 1)]), Some(128));
    assert_eq!(slice_run(&program, 0, 1, &[(-3, -6, -4, 1)]), Some(128));
    // an end past the axis is clamped; the tail of six channels
    assert_eq!(slice_run(&program, 0, 4, &[(1, 2, i64::MAX, 1)]), Some(128));
    // two cuts of one axis: channels 2.., then 1..3 of those
    assert_eq!(
        slice_run(&program, 0, 1, &[(1, 2, 8, 1), (1, 1, 3, 1)]),
        Some(192)
    );
    // the first axis of a batch of two is a run too
    assert_eq!(slice_run(&program, 3, 5, &[(0, 1, 2, 1)]), Some(512));
    // the whole value
    assert_eq!(slice_run(&program, 0, 5, &[(1, 0, 8, 1)]), Some(0));
    // a row cut behind one channel is a run; behind eight it is not
    assert_eq!(slice_run(&program, 6, 7, &[(2, 3, 5, 1)]), Some(48));
    assert_eq!(slice_run(&program, 0, 2, &[(2, 1, 3, 1)]), None);
    // a step, a channel cut behind a batch of two, two axes cut, another result's dimensions, nothing
    assert_eq!(slice_run(&program, 0, 1, &[(1, 2, 6, 2)]), None);
    assert_eq!(slice_run(&program, 3, 10, &[(1, 2, 4, 1)]), None);
    assert_eq!(
        slice_run(&program, 6, 9, &[(2, 3, 5, 1), (3, 0, 2, 1)]),
        None
    );
    assert_eq!(slice_run(&program, 0, 4, &[(1, 2, 4, 1)]), None);
    assert_eq!(slice_run(&program, 0, 1, &[(1, 4, 4, 1)]), None);

    // [1, 2, 4, 4] then [1, 6, 4, 4] joined on the channels
    assert_eq!(concat_part_run(&program, 5, 1, &[1, 4], 0), Some(0));
    assert_eq!(concat_part_run(&program, 5, 1, &[1, 4], 1), Some(128));
    assert_eq!(concat_part_run(&program, 5, -3, &[1, 4], 1), Some(128));
    // rows joined behind one channel are runs; rows joined behind eight are not
    assert_eq!(concat_part_run(&program, 6, 2, &[7, 8], 1), Some(32));
    assert_eq!(concat_part_run(&program, 0, 2, &[2, 2], 1), None);
    // no such operand
    assert_eq!(concat_part_run(&program, 5, 1, &[1, 4], 2), None);
}
