// =============================================================================
// File: tests.rs
// Description: The heads of a prompt pass on several cards against the programs that run all heads on one.
// Example: cargo test -p tenta-backend-nvidia --features nvidia nemochonk::block::heads
// =============================================================================

use super::*;

#[test]
fn a_packet_is_a_chains_inputs_and_whole_pieces() {
    assert_eq!(PACKET % 16, 0);
    assert_eq!(INPUTS, COLUMNS / HEADS);
    assert_eq!(RECORD, PAST + 3 * 4 * INPUTS);
}

#[test]
fn a_launch_needs_the_exact_packets() {
    let grid = nano_recurrence_heads_grid;
    for (tokens, heads, runs) in [(1, 6, 1), (8192, 8, 3), (MOST_ROWS, 24, 32)] {
        let bytes = [
            1424 * tokens * heads,
            11_536 * heads,
            16 * runs,
            256 * tokens * heads,
        ];
        let shape = grid(tokens, heads, bytes).unwrap();
        assert_eq!(shape.grid, [2 * heads as u32, runs as u32, 1]);
        for i in 0..4 {
            let mut wrong = bytes;
            wrong[i] -= 1;
            assert!(grid(tokens, heads, wrong).is_none());
        }
        assert!(grid(tokens, heads + 1, bytes).is_none());
        let moved = nano_history_heads_grid(tokens, heads, [bytes[0], bytes[2]]).unwrap();
        assert_eq!(moved.grid, [22 * heads as u32, runs as u32, 1]);
    }
    assert!(
        grid(
            MOST_ROWS + 1,
            1,
            [1424 * (MOST_ROWS + 1), 11_536, 16, 256 * (MOST_ROWS + 1)]
        )
        .is_none()
    );
    assert!(nano_heads_pack_grid(9, 6, [33_792 * 9, 384 * 9, 1424 * 54]).is_some());
    assert!(nano_heads_pack_grid(9, 0, [33_792 * 9, 384 * 9, 0]).is_none());
    assert!(nano_heads_unpack_grid(9, 6, [256 * 54, 6144 * 9]).is_some());
    assert!(nano_heads_unpack_grid(9, 6, [256 * 54, 6144 * 8]).is_none());
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::super::super::tests::card::{bench, same, words};
    use super::*;
    use crate::driver::{Arg, DeviceBuffer};

    /// Whatever the shares of the heads and the owners of the rows, the answers and the records are those of one card that
    /// has all heads: three cards and one with fewer heads than the rest among them.
    #[test]
    #[ignore = "opens card 0"]
    fn shares_of_the_heads_have_the_bits_of_all_heads_on_a_card() {
        let (mut bench, target) = bench();
        let whole = [nano_recurrence_halves(target), nano_history_halves(target)];
        let whole = whole.map(|kernel| bench.load(kernel));
        let share = [
            nano_recurrence_heads(target),
            nano_history_heads(target),
            nano_heads_pack(target),
            nano_heads_unpack(target),
        ];
        let share = share.map(|kernel| bench.load(kernel));
        const STATES: usize = 786_432;
        const ALL: usize = STATES + 202_752;
        let taps = bench.noise(16896 * 4, 0.7);
        let filter = bench.buffer(&taps);
        // The column of the planes that input `i` of a head has.
        let column = |head: usize, i: usize| match i {
            ..512 => 3072 * (i / 128) + 128 * head + i % 128,
            _ => 12288 + 1536 * ((i - 512) / 64) + 64 * head + i % 64,
        };
        let shares: [&[usize]; 5] = [&[24], &[12, 12], &[8, 8, 8], &[10, 10, 4], &[6; 4]];
        for (tokens, runs) in [
            (1, 1),
            (2, 1),
            (9, 2),
            (40, 3),
            (255, 1),
            (1601, 4),
            (2048, 1),
        ] {
            let halves = bench.noise(16896 * tokens, 6.);
            let halves: Vec<u8> = halves
                .iter()
                .flat_map(|&v| tenta_quant::f32_to_fp16(v).to_le_bytes())
                .collect();
            let planes = bench.card.alloc(halves.len()).unwrap();
            planes.write(&halves).unwrap();
            let rates: Vec<f32> = bench
                .noise(96 * tokens, 4.)
                .iter()
                .map(|v| -v.abs())
                .collect();
            let rates = bench.buffer(&rates);
            let start = bench.noise(ALL / 4 * runs, 0.5);
            let table = |records: &DeviceBuffer, record: usize| {
                let entries: Vec<_> = (0..runs)
                    .map(|seat| {
                        let [first, end] = [seat, seat + 1].map(|i| tokens * i / runs);
                        let own = records.view(record * seat, 16).unwrap().address();
                        nano_run(own, [first, end - first].map(|n| n as u32))
                    })
                    .collect();
                let table = bench.card.alloc(RUN * runs).unwrap();
                table.write(entries.as_flattened()).unwrap();
                table
            };
            let count = Arg::U32(tokens as u32);
            let records = bench.buffer(&start);
            let results = bench.buffer(&vec![0.; 1536 * tokens]);
            let runs_of = table(&records, ALL);
            let views = [&planes, &filter, &runs_of, &rates, &results];
            let grid = nano_recurrence_halves_grid(tokens, views.map(DeviceBuffer::len)).unwrap();
            let places = [count, Arg::U64(0), Arg::U64(STATES as u64)];
            let args = [views.map(Arg::Ptr).as_slice(), &places].concat();
            whole[0].launch(&grid, &args, None).unwrap();
            let grid = nano_history_halves_grid(tokens, [planes.len(), runs_of.len()]).unwrap();
            let args = [Arg::Ptr(&planes), Arg::Ptr(&runs_of), count, places[2]];
            whole[1].launch(&grid, &args, None).unwrap();
            let ends: Vec<f32> = words(&records).into_iter().map(f32::from_bits).collect();
            // What a group's record of a head has of the records of all heads.
            let own = |from: &[f32], seat: usize, head: usize| {
                let from = &from[ALL / 4 * seat..][..ALL / 4];
                let mut record = Vec::with_capacity(RECORD as usize / 4);
                for key in 0..128 {
                    record.extend((0..64).map(|row| from[(head * 64 + row) * 128 + key]));
                }
                for lag in 0..3 {
                    let past = &from[STATES / 4 + 16896 * lag..];
                    record.extend((0..704).map(|i| past[column(head, i)]));
                }
                record
            };
            for share_of in shares {
                let out = bench.buffer(&vec![0.; 1536 * tokens]);
                let mut first = 0;
                for &heads in share_of {
                    let case = format!(
                        "{tokens} tokens of {runs} seats, heads {first} and {heads} from it"
                    );
                    let own_heads = first..first + heads;
                    let packets = bench.card.alloc(PACKET as usize * tokens * heads).unwrap();
                    let bytes = [&planes, &rates, &packets].map(DeviceBuffer::len);
                    let grid = nano_heads_pack_grid(tokens, heads, bytes).unwrap();
                    let from = Arg::U32(first as u32);
                    let args = [&planes, &rates, &packets].map(Arg::Ptr);
                    let args = [args.as_slice(), &[count, from]].concat();
                    share[2].launch(&grid, &args, None).unwrap();
                    let mut constants = Vec::new();
                    for head in own_heads.clone() {
                        for i in 0..704 {
                            constants.extend_from_slice(&taps[4 * column(head, i)..][..4]);
                        }
                        constants.extend([0.; 68]);
                    }
                    let constants = bench.buffer(&constants);
                    let seats = |from: &[f32]| -> Vec<f32> {
                        (0..runs)
                            .flat_map(|seat| own_heads.clone().map(move |head| (seat, head)))
                            .flat_map(|(seat, head)| own(from, seat, head))
                            .collect()
                    };
                    let records = bench.buffer(&seats(&start));
                    let runs_of = table(&records, RECORD as usize * heads);
                    let answers = bench.card.alloc(ANSWER as usize * tokens * heads).unwrap();
                    let views = [&packets, &constants, &runs_of, &answers];
                    let bytes = views.map(DeviceBuffer::len);
                    let grid = nano_recurrence_heads_grid(tokens, heads, bytes).unwrap();
                    let places = [count, Arg::U64(0), Arg::U64(PAST.into())];
                    let args = [views.map(Arg::Ptr).as_slice(), &places].concat();
                    share[0].launch(&grid, &args, None).unwrap();
                    let bytes = [packets.len(), runs_of.len()];
                    let grid = nano_history_heads_grid(tokens, heads, bytes).unwrap();
                    let args = [Arg::Ptr(&packets), Arg::Ptr(&runs_of), places[2]];
                    share[1].launch(&grid, &args, None).unwrap();
                    same(
                        &records,
                        &bench.buffer(&seats(&ends)),
                        &format!("records of {case}"),
                    );
                    let bytes = [answers.len(), out.len()];
                    let grid = nano_heads_unpack_grid(tokens, heads, bytes).unwrap();
                    let args = [Arg::Ptr(&answers), Arg::Ptr(&out), count, from];
                    share[3].launch(&grid, &args, None).unwrap();
                    first += heads;
                }
                same(
                    &out,
                    &results,
                    &format!("answers of {tokens} tokens of {runs} seats"),
                );
            }
        }
    }
}
