// =============================================================================
// File: stream_plan_tests.rs
// Description: Tests of the one stream plan (stream_plan.rs): a row reads its own blocks in its own order through the window, a shared block is staged once and consecutive blocks make one run, only the written streamed blocks are copied back, the refusals, a step cut into rounds whose windows fit at once, and a seat past the window attended in parts of whole splits by row groups.
// Example: cargo test -p tenta-pool-runtime stream_plan
// =============================================================================

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use crate::stream_plan::*;
use std::ops::Range;

const WINDOW: WindowGeometry = WindowGeometry {
    resident_blocks: 4,
    window_slots: 6,
};

fn row<'a>(table: &'a [u32], used: usize, written: &'a Range<usize>) -> WindowRow<'a> {
    WindowRow {
        table,
        used_blocks: used,
        written,
    }
}

/// The content of block `id` where it lives: the plan never changes it, only where it is read from.
fn content(id: u32) -> u64 {
    0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(u64::from(id) + 1)
}

/// **A row reads, through the plan's table and the staged window, the bytes it reads resident**
/// (rows sharing a prefix, resident and streamed blocks interleaved), entries past the used blocks
/// left as they were. **Mutation caught:** a slot taken for the wrong id, a table entry not
/// rewritten, an entry past the used blocks rewritten, ids reordered.
#[test]
fn rows_read_their_own_blocks_in_their_own_order_through_the_window() {
    let none = 0..0;
    let a = [0_u32, 1, 7, 8, 9, 12, 13, 0];
    let b = [0_u32, 1, 7, 8, 20, 21, 0, 0];
    let c = [9_u32, 2, 0, 0, 0, 0, 0, 0];
    let rows = [row(&a, 7, &none), row(&b, 6, &none), row(&c, 2, &none)];
    let big = WindowGeometry {
        window_slots: 12,
        ..WINDOW
    };
    let plan = window_plan(big, &rows).unwrap();
    let mut pool = vec![0_u64; (big.window_slots + big.resident_blocks + 1) as usize];
    for id in 0..big.resident_blocks {
        pool[id as usize] = content(id);
    }
    for run in &plan.stage_in {
        for at in 0..run.count {
            pool[big.slot_block(run.slot_first + at) as usize] = content(run.store_first + at);
        }
    }
    for (index, row) in rows.iter().enumerate() {
        let want: Vec<u64> = row.table[..row.used_blocks]
            .iter()
            .map(|id| content(*id))
            .collect();
        let read: Vec<u64> = plan.tables[index][..row.used_blocks]
            .iter()
            .map(|entry| pool[*entry as usize])
            .collect();
        assert_eq!(read, want, "row {index}");
        assert_eq!(
            plan.tables[index][row.used_blocks..],
            row.table[row.used_blocks..]
        );
    }
    assert_eq!(plan.tables[0][..2], [0, 1]);
}

/// **A shared block is staged once, consecutive ids make one run, a gap cuts it, and only the
/// streamed blocks a step writes are copied back**, once whatever rows hold them. **Mutation
/// caught:** a slot a row, a run cut at every block or joined across a gap, a resident or read-only
/// block written back.
#[test]
fn a_shared_block_is_staged_once_and_only_written_blocks_go_back() {
    let none = 0..0;
    let a = [5_u32, 6, 7, 9, 10, 0];
    let b = [5_u32, 6, 7, 8, 0, 0];
    let geometry = WindowGeometry {
        resident_blocks: 4,
        window_slots: 8,
    };
    let plan = window_plan(geometry, &[row(&a, 5, &none), row(&b, 4, &none)]).unwrap();
    assert_eq!(plan.staged_blocks, 6, "blocks 5 to 10 once each");
    assert_eq!(
        plan.stage_in,
        [StagedRun {
            store_first: 5,
            slot_first: 0,
            count: 6
        }]
    );
    let gap = [5_u32, 6, 8, 9, 0, 0];
    let plan = window_plan(geometry, &[row(&gap, 4, &none)]).unwrap();
    assert_eq!(plan.stage_in.len(), 2);
    let a = [1_u32, 2, 5, 6, 7, 0];
    let b = [1_u32, 2, 5, 6, 9, 0];
    let (wrote_a, wrote_b) = (3..5, 2..5);
    let plan = window_plan(geometry, &[row(&a, 5, &wrote_a), row(&b, 5, &wrote_b)]).unwrap();
    assert_eq!(
        plan.write_back,
        [
            StagedRun {
                store_first: 5,
                slot_first: 0,
                count: 3
            },
            StagedRun {
                store_first: 9,
                slot_first: 3,
                count: 1
            }
        ]
    );
}

/// **A round past the window and a row outside its table are refused**, the window counted once a
/// block.
#[test]
fn a_round_past_the_window_and_a_row_outside_its_table_are_refused() {
    let none = 0..0;
    let a = [4_u32, 5, 6, 7, 8, 9, 10];
    assert_eq!(
        window_plan(WINDOW, &[row(&a, 7, &none)]).unwrap_err(),
        StreamRefusal::WindowTooSmall {
            needed: 7,
            slots: 6
        }
    );
    let seven = WindowGeometry {
        window_slots: 7,
        ..WINDOW
    };
    assert!(window_plan(seven, &[row(&a, 7, &none), row(&a, 7, &none)]).is_ok());
    assert_eq!(
        window_plan(WINDOW, &[row(&a[..3], 4, &none)]).unwrap_err(),
        StreamRefusal::RowOutsideItsTable { row: 0 }
    );
    let past = 2..9;
    assert_eq!(
        window_plan(WINDOW, &[row(&a, 7, &past)]).unwrap_err(),
        StreamRefusal::RowOutsideItsTable { row: 0 }
    );
}

/// Blocks of 16 positions, a store from id 100, a table of 64 entries a row, splits of 32
/// positions.
fn geometry(window_slots: u32, part_rows: u32) -> StreamGeometry {
    StreamGeometry {
        store_first: 100,
        block_positions: 16,
        window_slots,
        part_rows,
        table_blocks: 64,
        max_rows: 8,
    }
}

fn decode(slot: u32, position: u32, table: &[u32]) -> StreamRow<'_> {
    StreamRow {
        slot,
        position,
        table,
    }
}

/// **A step is cut into rounds whose windows fit at once**: three decode rows, each seat four
/// streamed blocks and a resident tail of two (a span takes every block from its start on, the
/// resident ones too), over a window of twelve slots: seats 0 and 1 share a round, seat 2 opens the
/// next; a wholly resident seat rides the round it falls in and stages nothing; every streamed
/// row's table names its round's slots from its span on, and the block a row writes goes back where
/// it lives. A step of resident seats alone has no plan. **Mutation caught:** one round a seat, the
/// window counted over the whole step, a resident seat staged, a written block not copied back.
#[test]
fn a_step_is_cut_into_rounds_whose_windows_fit_at_once() {
    // six blocks a seat (positions [0, 96)): four on the store, two resident; the row writes 95
    let a = [100_u32, 101, 102, 103, 0, 1];
    let b = [104_u32, 105, 106, 107, 2, 3];
    let c = [108_u32, 109, 110, 111, 4, 5];
    let resident = [6_u32, 7];
    let rows = [
        decode(0, 95, &a),
        decode(1, 95, &b),
        decode(3, 20, &resident),
        decode(2, 95, &c),
    ];
    let plan = KvStreamPlan::of(&rows, geometry(12, 0), |_| 32)
        .unwrap()
        .unwrap();
    assert_eq!(plan.rounds.len(), 2);
    assert_eq!(plan.rounds[0].rows, (0, 3));
    assert_eq!(plan.rounds[1].rows, (3, 4));
    assert!(plan.rounds.iter().all(|round| round.part.is_none()));
    let run = |store_first, slot_first, count| StagedRun {
        store_first,
        slot_first,
        count,
    };
    // ascending ids take ascending slots: the resident tails first, then the store's blocks
    assert_eq!(plan.rounds[0].stage_in, [run(0, 0, 4), run(100, 4, 8)]);
    assert_eq!(plan.rounds[1].stage_in, [run(4, 0, 2), run(108, 2, 4)]);
    assert_eq!(plan.rounds[0].write_back, [run(1, 1, 1), run(3, 3, 1)]);
    assert_eq!(plan.stream_from, [0, 0, NOT_STREAMED, 0]);
    assert_eq!(plan.decode_first_split, [0, 0, NOT_STREAMED, 0]);
    assert_eq!(plan.table[..6], [4, 5, 6, 7, 0, 1]);
    assert_eq!(plan.table[64..70], [8, 9, 10, 11, 2, 3]);
    assert_eq!(plan.table[128..134], [0; 6], "a resident row's entries");
    assert_eq!(plan.table[192..198], [2, 3, 4, 5, 0, 1]);
    let none = [decode(3, 20, &resident)];
    assert_eq!(
        KvStreamPlan::of(&none, geometry(8, 0), |_| 32).unwrap(),
        None
    );
}

/// **A step's loads run layer by layer and alternate the windows**: a plan of two rounds over three
/// attention layers has six loads, every round of a layer before the next layer's first; a load's
/// layer and round are read back from it; consecutive loads never share a window, in a plan of one
/// round too (the next layer's load goes to the other window, which is what lets it be staged
/// behind this layer's compute). **Mutation caught:** the loads ordered round by round, a window
/// that two loads in a row share, the inverse's layer and round swapped.
#[test]
fn a_steps_loads_run_layer_by_layer_and_alternate_the_windows() {
    let a = [100_u32, 101, 102, 103, 0, 1];
    let b = [104_u32, 105, 106, 107, 2, 3];
    let two = KvStreamPlan::of(
        &[decode(0, 95, &a), decode(1, 95, &b)],
        geometry(6, 0),
        |_| 32,
    )
    .unwrap()
    .unwrap();
    assert_eq!(two.rounds.len(), 2);
    let loads: Vec<usize> = (0..3)
        .flat_map(|layer| (0..2).map(move |round| (layer, round)))
        .map(|(layer, round)| two.load_of(layer, round))
        .collect();
    assert_eq!(loads, [0, 1, 2, 3, 4, 5]);
    for (layer, round) in [(0, 0), (0, 1), (1, 0), (2, 1)] {
        assert_eq!(
            two.layer_and_round_of(two.load_of(layer, round)),
            Some((layer, round))
        );
    }
    let one = KvStreamPlan::of(&[decode(0, 95, &a)], geometry(6, 0), |_| 32)
        .unwrap()
        .unwrap();
    assert_eq!(one.rounds.len(), 1);
    for plan in [&one, &two] {
        let windows: Vec<usize> = (0..3)
            .flat_map(|layer| (0..plan.rounds.len()).map(move |round| (layer, round)))
            .map(|(layer, round)| KvStreamPlan::window_of(plan.load_of(layer, round)))
            .collect();
        assert!(windows.iter().all(|window| *window < STREAM_WINDOWS));
        assert!(
            windows.windows(2).all(|pair| pair[0] != pair[1]),
            "{windows:?}"
        );
    }
    assert_eq!(one.layer_and_round_of(2), Some((2, 0)));
}

/// **A seat whose span is past the window is attended in parts of whole splits, by row groups**:
/// ten streamed blocks over a window of four slots and splits of two blocks: parts of four, four
/// and two blocks, the first and the last marked; with two rows a group and three rows of the seat,
/// the second group runs the same parts again and opens fresh. A device that attends no parts
/// refuses by name. **Mutation caught:** a part cut inside a split, the marks swapped, every row in
/// one group.
#[test]
fn a_seat_past_the_window_is_attended_in_parts_by_row_groups() {
    let table: Vec<u32> = (100..110).collect();
    let rows = [
        decode(5, 157, &table),
        decode(5, 158, &table),
        decode(5, 159, &table),
    ];
    let plan = KvStreamPlan::of(&rows, geometry(4, 2), |_| 32)
        .unwrap()
        .unwrap();
    let parts: Vec<(u32, u32, SpanPart, bool)> = plan
        .rounds
        .iter()
        .map(|round| {
            (
                round.rows.0,
                round.rows.1,
                round.part.unwrap(),
                round.fresh_group,
            )
        })
        .collect();
    let part = |first: u32, end: u32| SpanPart {
        first: first * 16,
        end: end * 16,
        is_first: first == 0,
        is_last: end == 10,
    };
    assert_eq!(
        parts,
        [
            (0, 2, part(0, 4), false),
            (0, 2, part(4, 8), false),
            (0, 2, part(8, 10), false),
            (2, 3, part(0, 4), true),
            (2, 3, part(4, 8), false),
            (2, 3, part(8, 10), false),
        ]
    );
    assert_eq!(plan.rounds[1].stage_in[0].store_first, 104);
    // the rows write block 9 (positions 157 to 159): the last part copies it back
    assert_eq!(
        plan.rounds[2].write_back,
        [StagedRun {
            store_first: 109,
            slot_first: 1,
            count: 1
        }]
    );
    assert!(plan.rounds[0].write_back.is_empty());
    let refused = KvStreamPlan::of(&rows, geometry(4, 0), |_| 32).unwrap_err();
    assert_eq!(
        refused,
        StreamRefusal::SpanPastTheWindow {
            slot: 5,
            blocks: 10,
            slots: 4,
            split: 32
        }
    );
    let apart = [
        decode(5, 157, &table),
        decode(6, 3, &table),
        decode(5, 158, &table),
    ];
    assert_eq!(
        KvStreamPlan::of(&apart, geometry(16, 2), |_| 32).unwrap_err(),
        StreamRefusal::SeatRowsApart { slot: 5 }
    );
}

/// **A seat's resident tail is attended in place and takes no slot** (`of_tail_in_place`): five
/// blocks below the device, then six on it, splits of two blocks, a window of four slots. The span
/// ends at the first split boundary past the last streamed block (block 6: the card block that
/// shares the last streamed block's split is staged from the pool with it), in two parts; the five
/// blocks after it are staged by no round and named by no table entry, and the block the row
/// writes, in the tail, is written back by none. `of` stages all eleven in three parts and ends
/// the span at the seat's reach. A streamed block after card blocks moves the tail past it; a
/// boundary at the reach is no tail and the plan is `of`'s; a step that writes inside the span
/// still writes those blocks back.
///
/// **Mutation caught:** the tail begun at the last streamed block and not at its split's end, a
/// tail block given a slot, the span's end left at the reach.
#[test]
fn a_seats_resident_tail_is_attended_in_place_and_takes_no_slot() {
    let table: Vec<u32> = (100..105).chain(1..=6).collect();
    let rows = [decode(5, 170, &table)];
    let whole = KvStreamPlan::of(&rows, geometry(4, 2), |_| 32)
        .unwrap()
        .unwrap();
    assert_eq!((whole.stream_from[0], whole.stream_until[0]), (0, 176));
    assert_eq!(whole.rounds.len(), 3);
    let plan = KvStreamPlan::of_tail_in_place(&rows, geometry(4, 2), |_| 32)
        .unwrap()
        .unwrap();
    assert_eq!((plan.stream_from[0], plan.stream_until[0]), (0, 96));
    let parts: Vec<SpanPart> = plan
        .rounds
        .iter()
        .map(|round| round.part.unwrap())
        .collect();
    assert_eq!(
        parts,
        [
            SpanPart {
                first: 0,
                end: 64,
                is_first: true,
                is_last: false
            },
            SpanPart {
                first: 64,
                end: 96,
                is_first: false,
                is_last: true
            },
        ]
    );
    let staged: Vec<u32> = plan
        .rounds
        .iter()
        .flat_map(|round| &round.stage_in)
        .flat_map(|run| run.store_first..run.store_first + run.count)
        .collect();
    assert_eq!(staged, [100, 101, 102, 103, 1, 104]);
    assert!(plan.rounds.iter().all(|round| round.write_back.is_empty()));
    // the window table names the span's slots and nothing of the tail
    assert_eq!(plan.table[..6], [0, 1, 2, 3, 1, 0]);
    assert!(plan.table[6..].iter().all(|entry| *entry == 0));
    assert_eq!(plan.decode_first_split, whole.decode_first_split);

    // a streamed block after card blocks: the tail begins past the last of them
    let mixed = [1_u32, 100, 2, 101, 3, 4, 5, 6];
    let rows = [decode(5, 127, &mixed)];
    let plan = KvStreamPlan::of_tail_in_place(&rows, geometry(8, 2), |_| 32)
        .unwrap()
        .unwrap();
    assert_eq!((plan.stream_from[0], plan.stream_until[0]), (0, 64));
    assert_eq!(plan.rounds.len(), 1);
    assert!(plan.rounds[0].part.is_none());
    let staged: u32 = plan.rounds[0].stage_in.iter().map(|run| run.count).sum();
    assert_eq!(staged, 4);

    // the boundary at the seat's reach: no tail, the plan `of` makes
    let rows = [decode(5, 90, &table)];
    assert_eq!(
        KvStreamPlan::of_tail_in_place(&rows, geometry(4, 2), |_| 32).unwrap(),
        KvStreamPlan::of(&rows, geometry(4, 2), |_| 32).unwrap()
    );
    // a seat wholly on the device plans nothing either way
    let resident = [1_u32, 2, 3];
    let rows = [decode(5, 40, &resident)];
    assert_eq!(
        KvStreamPlan::of_tail_in_place(&rows, geometry(4, 2), |_| 32).unwrap(),
        None
    );

    // rows that write from inside the span on: the span's written blocks go back, the tail's do not
    let table: Vec<u32> = (100..103).chain(1..=5).collect();
    let rows = [decode(5, 40, &table), decode(5, 120, &table)];
    let plan = KvStreamPlan::of_tail_in_place(&rows, geometry(8, 2), |_| 32)
        .unwrap()
        .unwrap();
    assert_eq!(plan.stream_until, [64, 64]);
    let back: Vec<u32> = plan
        .rounds
        .iter()
        .flat_map(|round| &round.write_back)
        .flat_map(|run| run.store_first..run.store_first + run.count)
        .collect();
    assert_eq!(back, [1, 102]);
}
