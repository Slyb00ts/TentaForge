// =============================================================================
// File: argmax_pick_device_tests.rs
// Description: The greedy pick program (ADR-0063) on the card against `GreedyPickRepr::of_row` over adversarial rows, and its selection word against the argmax program's.
// Example: cargo test -p tenta-backend-amd --features amd --lib argmax_pick -- --ignored --nocapture
// =============================================================================

//! **What the pick program promises**: its record is `GreedyPickRepr::of_row` of the row it
//! scanned, word for word, and its selection word is the one `F32Argmax` writes over the same row.
//! The rows are built to break a fold that is wrong about the rule: ties spread across lanes, waves
//! and turns of the loop (the lowest index must win wherever the equals sit), negative and positive
//! zero, infinities, rows of nothing but negative infinity, of nothing but `NaN`, and of both, and
//! lengths that end inside a turn and inside a pass.

use super::program::{Dispatch, Program};
use super::qwen::{DispatchRunner, argmax_arguments, argmax_pick_arguments};
use tenta_device::plugin::repr::GreedyPickRepr;

/// A small deterministic generator.
struct Stir(u64);

impl Stir {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 17
    }
}

/// The rows: every case named, each long enough to cross the program's turn of 8,192 elements
/// unless it is about the tail.
fn rows() -> Vec<(&'static str, Vec<f32>)> {
    const VOCABULARY: usize = 248_320;
    let mut stir = Stir(0x9e37_79b9);
    let mut rows = Vec::new();
    // an ordinary row, distinct values
    rows.push((
        "ordinary",
        (0..VOCABULARY)
            .map(|_| (stir.next() % 100_000) as f32 / 1_000.0 - 50.0)
            .collect(),
    ));
    // a peak tied at indices far apart: in another wave, another turn and the tail
    let mut tied = vec![1.0_f32; VOCABULARY];
    for at in [VOCABULARY - 3, 200_001, 70_000, 9_000, 4_097] {
        tied[at] = 7.5;
    }
    rows.push(("ties-across-turns", tied));
    // every element equal: the lowest index is zero
    rows.push(("all-equal", vec![0.25_f32; VOCABULARY]));
    // every element equal at negative zero, then one positive zero later: equal values, index wins
    let mut zeros = vec![-0.0_f32; VOCABULARY];
    zeros[5] = 0.0;
    zeros[0] = -1.0;
    rows.push(("signed-zeros", zeros));
    // positive zero before negative zero
    let mut zeros = vec![-1.0_f32; VOCABULARY];
    zeros[1_000] = 0.0;
    zeros[999] = -0.0;
    rows.push(("negative-zero-first", zeros));
    // nothing but negative infinity: token zero, no candidate
    rows.push(("all-negative-infinity", vec![f32::NEG_INFINITY; VOCABULARY]));
    // nothing but NaN: no token
    rows.push(("all-nan", vec![f32::NAN; VOCABULARY]));
    // NaN and negative infinity: the first negative infinity
    let mut mixed = vec![f32::NAN; VOCABULARY];
    for at in [123_456, 77_777, 200_000] {
        mixed[at] = f32::NEG_INFINITY;
    }
    rows.push(("nan-and-negative-infinity", mixed));
    // NaN beside numbers, the largest after a NaN
    let mut nan_lead = (0..VOCABULARY)
        .map(|_| (stir.next() % 1_000) as f32 / 10.0)
        .collect::<Vec<_>>();
    nan_lead[0] = f32::NAN;
    nan_lead[1] = 500.0;
    nan_lead[2] = f32::NAN;
    nan_lead[150_000] = 500.0;
    rows.push(("nan-beside-peak", nan_lead));
    // positive infinity twice: the first wins, as a value above every number
    let mut infinite = (0..VOCABULARY)
        .map(|_| (stir.next() % 1_000) as f32 - 500.0)
        .collect::<Vec<_>>();
    infinite[180_000] = f32::INFINITY;
    infinite[60_000] = f32::INFINITY;
    rows.push(("positive-infinity", infinite));
    // a few distinct levels: many ties at the peak, some NaN and negative infinity
    rows.push((
        "levels",
        (0..VOCABULARY)
            .map(|_| match stir.next() % 97 {
                0 => f32::NAN,
                1 => f32::NEG_INFINITY,
                2 | 3 => -0.0,
                word => (word % 13) as f32 / 4.0 - 1.0,
            })
            .collect(),
    ));
    // the tail alone: shorter than one turn, and lengths that end inside a pass
    for length in [1_usize, 7, 255, 257, 8_191, 8_193, 16_385, 151_936] {
        let name: &'static str = Box::leak(format!("length-{length}").into_boxed_str());
        let mut row: Vec<f32> = (0..length)
            .map(|_| (stir.next() % 64) as f32 / 8.0)
            .collect();
        // the peak at the very last element, then tied once earlier when there is room
        row[length - 1] = 100.0;
        if length > 3 {
            row[length / 2] = 100.0;
        }
        rows.push((name, row));
    }
    rows
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn record_of(bytes: &[u8]) -> GreedyPickRepr {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"));
    GreedyPickRepr {
        token: word(0),
        candidates: word(4),
        value: word(8),
        reserved: word(12),
    }
}

#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_pick_program_answers_of_row_and_the_argmax_word() {
    let mut runner = DispatchRunner::open().expect("a card");
    picks_answer_of_row(&mut runner);
}

/// **The pick of 1,024 threads Qwen4-35B-A3B's decode waits on** answers `of_row` and the selection word over the
/// adversarial rows, on the card the qwen4 tests open.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_the_wide_pick_answers_of_row_and_the_argmax_word() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    picks_answer_of_row(&mut runner);
}

/// **The pick spread over workgroups, as Qwen4-35B-A3B's decode dispatches it** (`argmax_pick_spread`): every
/// adversarial row, and rows whose ties, `NaN` runs, negative infinities and signed zeros sit on and across the
/// shares' edges, answer `of_row` and the one workgroup's word and record, one share buffer serving every pick in
/// turn (its counter back at zero after each).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn qwen4_the_spread_pick_answers_of_row_and_the_lone_workgroups_record() {
    use super::qwen::{PICK_SHARE_BYTES, argmax_pick_spread, pick_shares};
    const VOCABULARY: usize = 248_320;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let (workgroups, share) = pick_shares(VOCABULARY);
    assert!(workgroups > 1, "a vocabulary row is spread");
    let mut cases: Vec<(String, Vec<f32>)> = rows()
        .into_iter()
        .map(|(name, row)| (name.to_owned(), row))
        .collect();
    let edges = [share - 1, share, share + 1, 7 * share, VOCABULARY - 1];
    let mut tied = vec![1.0_f32; VOCABULARY];
    for at in edges {
        tied[at] = 7.5;
    }
    cases.push(("ties-on-share-edges".into(), tied));
    let mut late = vec![1.0_f32; VOCABULARY];
    late[VOCABULARY - 1] = 2.0;
    cases.push(("peak-in-the-last-share".into(), late));
    let mut shares_of_nan = vec![f32::NAN; VOCABULARY];
    shares_of_nan[3 * share + 5] = f32::NEG_INFINITY;
    shares_of_nan[5 * share] = f32::NEG_INFINITY;
    cases.push(("nan-shares-one-negative-infinity".into(), shares_of_nan));
    let mut zeros = vec![-1.0_f32; VOCABULARY];
    zeros[2 * share] = -0.0;
    zeros[2 * share + 1] = 0.0;
    zeros[share + 9] = 0.0;
    cases.push(("signed-zeros-across-shares".into(), zeros));
    let mut infinite = vec![f32::NEG_INFINITY; VOCABULARY];
    infinite[6 * share - 1] = f32::INFINITY;
    infinite[9 * share] = f32::INFINITY;
    cases.push(("positive-infinity-in-two-shares".into(), infinite));
    for length in [share - 1, share + 1, 2 * share + 3, 64 * share + 1] {
        let mut row = vec![0.5_f32; length];
        row[length - 1] = 3.0;
        cases.push((format!("length-{length}"), row));
    }
    let shares = runner
        .allocate_device(PICK_SHARE_BYTES as u64)
        .expect("the share buffer");
    let mut wrong = Vec::new();
    for (name, row) in &cases {
        let mut input = runner
            .allocate_device((row.len() * 4) as u64)
            .expect("the row");
        input.write(0, &bytes_of(row)).expect("written");
        let mut words = runner.allocate(4_096).expect("the words");
        words.write(0, &[0xa5; 64]).expect("armed");
        let (spread, arguments) = argmax_pick_spread(
            words.va() + 4,
            input.va(),
            row.len(),
            words.va() + 32,
            shares.va(),
        );
        let plan = [
            Dispatch {
                program: Program::F32ArgmaxPick,
                barrier: true,
                workgroups: 1,
                arguments: argmax_pick_arguments(
                    words.va(),
                    input.va(),
                    row.len(),
                    words.va() + 16,
                ),
            },
            Dispatch {
                program: Program::F32ArgmaxPick,
                barrier: true,
                workgroups: spread,
                arguments,
            },
        ];
        runner.submit(&plan).expect("submitted");
        let mut answered = vec![0_u8; 48];
        words.read(0, &mut answered).expect("read");
        let lone_word = u32::from_le_bytes(answered[0..4].try_into().expect("four"));
        let spread_word = u32::from_le_bytes(answered[4..8].try_into().expect("four"));
        let lone = record_of(&answered[16..32]);
        let record = record_of(&answered[32..48]);
        let expected = GreedyPickRepr::of_row(row);
        println!(
            "spread-pick row={name} length={} workgroups={spread} expected={expected:?} record={record:?}",
            row.len()
        );
        if record != expected || lone != expected || spread_word != lone_word {
            wrong.push(name.clone());
        }
    }
    let mut counter = [0_u8; 4];
    shares.read(0, &mut counter).expect("the counter");
    assert_eq!(counter, [0; 4], "the counter is back at zero");
    assert!(wrong.is_empty(), "rows answered wrongly: {wrong:?}");
}

fn picks_answer_of_row(runner: &mut DispatchRunner) {
    let rows = rows();
    let mut wrong = Vec::new();
    for (name, row) in &rows {
        let mut input = runner
            .allocate_device((row.len() * 4) as u64)
            .expect("the row");
        input.write(0, &bytes_of(row)).expect("written");
        let mut words = runner.allocate(4_096).expect("the words");
        // armed with what neither program writes for a row of numbers
        words.write(0, &[0xa5; 64]).expect("armed");
        let plan = [
            Dispatch {
                program: Program::F32Argmax,
                barrier: true,
                workgroups: 1,
                arguments: argmax_arguments(words.va(), input.va(), row.len()),
            },
            Dispatch {
                program: Program::F32ArgmaxPick,
                barrier: true,
                workgroups: 1,
                arguments: argmax_pick_arguments(
                    words.va() + 4,
                    input.va(),
                    row.len(),
                    words.va() + 16,
                ),
            },
        ];
        runner.submit(&plan).expect("submitted");
        let mut answered = vec![0_u8; 32];
        words.read(0, &mut answered).expect("read");
        let argmax_word = u32::from_le_bytes(answered[0..4].try_into().expect("four"));
        let pick_word = u32::from_le_bytes(answered[4..8].try_into().expect("four"));
        let record = record_of(&answered[16..32]);
        let expected = GreedyPickRepr::of_row(row);
        println!(
            "argmax-pick row={name} length={} expected={expected:?} record={record:?} \
             argmax_word={argmax_word} pick_word={pick_word}",
            row.len()
        );
        if record != expected || pick_word != argmax_word || pick_word != expected.token {
            wrong.push(*name);
        }
        let admitted = record.admit(u32::try_from(row.len()).expect("a row length"));
        if admitted.is_err() {
            wrong.push(*name);
        }
    }
    assert!(wrong.is_empty(), "rows answered wrongly: {wrong:?}");
}

/// **The drafter head's mask** (ADR-0016 amendment of 2026-12-16): `F32MaskWords` over fifteen rows of Gemma 4's
/// vocabulary sets each listed word inside the vocabulary to negative infinity, a word past it left alone, and every
/// other element keeps its bits; each row's pick after it is `of_row` of the row the host masks. The list is longer than
/// a wave and ends inside one, and names each row's own maximum, so the mask moves every pick.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_drafter_mask_answers_the_hosts_rows_and_picks() {
    const VOCABULARY: usize = 262_144;
    const ROWS: usize = 15;
    let mut runner = DispatchRunner::open().expect("a card");
    let mut stir = Stir(0x51ed_270b);
    let mut rows: Vec<Vec<f32>> = (0..ROWS)
        .map(|_| {
            (0..VOCABULARY)
                .map(|_| (stir.next() % 50_000) as f32 / 1_000.0 - 25.0)
                .collect()
        })
        .collect();
    // every row's peak at a listed word, a tie past it at a word the list leaves alone
    let mut list: Vec<u32> = (0..299_u32).map(|word| 2 + word * 877).collect();
    list.push(VOCABULARY as u32 + 5);
    for (row, values) in rows.iter_mut().enumerate() {
        values[list[row * 7] as usize] = 99.0;
        values[list[row * 7] as usize + 1] = 98.5;
    }
    let mut masked = rows.clone();
    for values in &mut masked {
        for word in &list {
            if (*word as usize) < VOCABULARY {
                values[*word as usize] = f32::NEG_INFINITY;
            }
        }
    }
    let mut logits = runner
        .allocate_device((ROWS * VOCABULARY * 4) as u64)
        .expect("the rows");
    logits.write(0, &bytes_of(&rows.concat())).expect("written");
    let mut words = runner.allocate_device(4_096).expect("the list");
    let listed: Vec<u8> = list.iter().flat_map(|word| word.to_le_bytes()).collect();
    words.write(0, &listed).expect("written");
    let mut picks = runner.allocate(4_096).expect("the picks");
    picks.write(0, &[0xa5; 512]).expect("armed");
    let mut plan = vec![Dispatch {
        program: Program::F32MaskWords,
        barrier: true,
        workgroups: ROWS as u32,
        arguments: vec![
            (0, logits.va()),
            (8, words.va()),
            (16, list.len() as u64 | ((VOCABULARY as u64) << 32)),
        ],
    }];
    for row in 0..ROWS {
        plan.push(Dispatch {
            program: Program::F32ArgmaxPick,
            barrier: true,
            workgroups: 1,
            arguments: argmax_pick_arguments(
                picks.va() + (row * 4) as u64,
                logits.va() + (row * VOCABULARY * 4) as u64,
                VOCABULARY,
                picks.va() + 256 + (row * 16) as u64,
            ),
        });
    }
    runner.submit(&plan).expect("submitted");
    let mut answered = vec![0_u8; ROWS * VOCABULARY * 4];
    logits.read(0, &mut answered).expect("read");
    let mut records = vec![0_u8; 512];
    picks.read(0, &mut records).expect("read");
    let mut differing = 0_usize;
    for (row, values) in masked.iter().enumerate() {
        let got = &answered[row * VOCABULARY * 4..(row + 1) * VOCABULARY * 4];
        differing += got
            .as_chunks::<4>()
            .0
            .iter()
            .zip(values)
            .filter(|(bytes, value)| u32::from_le_bytes(**bytes) != value.to_bits())
            .count();
        let record = record_of(&records[256 + row * 16..256 + row * 16 + 16]);
        let word = u32::from_le_bytes(records[row * 4..row * 4 + 4].try_into().expect("four"));
        let expected = GreedyPickRepr::of_row(values);
        println!("mask-words row={row} expected={expected:?} record={record:?} word={word}");
        assert_eq!(record, expected, "row {row}");
        assert_eq!(word, expected.token, "row {row}");
        assert_ne!(word, list[row * 7], "row {row}: the masked peak was picked");
    }
    assert_eq!(
        differing, 0,
        "elements differing from the host's masked rows"
    );
}

/// **The mask at its edges, and the picks it leaves** (the review of 2e765b554, its High 3 and a Medium): the longest
/// list a shape carries (4,096 words) naming word zero and the last word; a row whose peaks are those two, a row of
/// `NaN` alone, a row whose only numbers are listed words (the rest negative infinity), a row whose only numbers are
/// listed words beside `NaN`, and a row of numbers whose listed word zero holds a `NaN` (the review of b2ccfeac1, its
/// High 2: a listed `NaN` stays a `NaN`, as on the Apple GPU and the CPU, so a sampled pick refuses the row on every
/// road and a row of nothing but `NaN` names no token). Every masked row is the host's bit for bit and every record
/// `of_row` of it; the first row proposes a word the list leaves alone, the last its first number (word 1, a `NaN` never
/// wins a greedy scan), and the rows between propose nothing: a masked word is never proposed.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_drafter_mask_at_its_edges_proposes_no_masked_word() {
    const VOCABULARY: usize = 262_144;
    const ROWS: usize = 5;
    let mut runner = DispatchRunner::open().expect("a card");
    let mut list: Vec<u32> = vec![0, VOCABULARY as u32 - 1];
    list.extend((0..4_094_u32).map(|word| 3 + word * 61));
    assert_eq!(list.len(), tenta_execution_artifact::MAX_NEVER_PROPOSED);
    let mut stir = Stir(0x0dd_ba11);
    let mut rows = vec![vec![0.0_f32; VOCABULARY]; ROWS];
    for value in rows[0].iter_mut() {
        *value = (stir.next() % 50_000) as f32 / 1_000.0 - 25.0;
    }
    rows[0][0] = 99.0;
    rows[0][VOCABULARY - 1] = 98.0;
    rows[1].fill(f32::NAN);
    rows[2].fill(f32::NEG_INFINITY);
    rows[3].fill(f32::NAN);
    for word in &list {
        rows[2][*word as usize] = 5.0;
        rows[3][*word as usize] = 5.0;
    }
    rows[4].fill(5.0);
    rows[4][0] = f32::NAN;
    let mut masked = rows.clone();
    for values in &mut masked {
        for word in &list {
            let value = &mut values[*word as usize];
            if !value.is_nan() {
                *value = f32::NEG_INFINITY;
            }
        }
    }
    let mut logits = runner
        .allocate_device((ROWS * VOCABULARY * 4) as u64)
        .expect("the rows");
    logits.write(0, &bytes_of(&rows.concat())).expect("written");
    let mut words = runner.allocate_device(16_384).expect("the list");
    let listed: Vec<u8> = list.iter().flat_map(|word| word.to_le_bytes()).collect();
    words.write(0, &listed).expect("written");
    let mut picks = runner.allocate(4_096).expect("the picks");
    picks.write(0, &[0xa5; 512]).expect("armed");
    let mut plan = vec![Dispatch {
        program: Program::F32MaskWords,
        barrier: true,
        workgroups: ROWS as u32,
        arguments: vec![
            (0, logits.va()),
            (8, words.va()),
            (16, list.len() as u64 | ((VOCABULARY as u64) << 32)),
        ],
    }];
    for row in 0..ROWS {
        plan.push(Dispatch {
            program: Program::F32ArgmaxPick,
            barrier: true,
            workgroups: 1,
            arguments: argmax_pick_arguments(
                picks.va() + (row * 4) as u64,
                logits.va() + (row * VOCABULARY * 4) as u64,
                VOCABULARY,
                picks.va() + 256 + (row * 16) as u64,
            ),
        });
    }
    runner.submit(&plan).expect("submitted");
    let mut answered = vec![0_u8; ROWS * VOCABULARY * 4];
    logits.read(0, &mut answered).expect("read");
    let mut records = vec![0_u8; 512];
    picks.read(0, &mut records).expect("read");
    let mut kept = Vec::new();
    for (row, values) in masked.iter().enumerate() {
        let got = &answered[row * VOCABULARY * 4..(row + 1) * VOCABULARY * 4];
        let differing = got
            .as_chunks::<4>()
            .0
            .iter()
            .zip(values)
            .filter(|(bytes, value)| u32::from_le_bytes(**bytes) != value.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "row {row}: elements differing from the host's masked row"
        );
        let record = record_of(&records[256 + row * 16..256 + row * 16 + 16]);
        let expected = GreedyPickRepr::of_row(values);
        println!("mask-edges row={row} expected={expected:?} record={record:?}");
        assert_eq!(record, expected, "row {row}");
        let proposals = crate::kernels::gemma4::dflash::proposals_of(
            &[[
                record.token,
                record.candidates,
                record.value,
                record.reserved,
            ]],
            VOCABULARY,
        );
        kept.push(proposals);
    }
    assert_eq!(kept[0].len(), 1);
    assert!(!list.contains(&kept[0][0]), "a masked word proposed");
    assert!(
        kept[1..4].iter().all(Vec::is_empty),
        "a row with no proposal proposed: {kept:?}"
    );
    assert_eq!(kept[4], vec![1], "the row beside a listed NaN");
}

/// **Many rows at once, as a step dispatches them**: one dispatch a row into consecutive records,
/// every row random with ties, each record held to `of_row`.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn many_rows_beside_one_another_answer_their_own_records() {
    const ROWS: usize = 64;
    const VOCABULARY: usize = 248_320;
    let mut runner = DispatchRunner::open().expect("a card");
    let mut stir = Stir(7);
    let logits: Vec<f32> = (0..ROWS * VOCABULARY)
        .map(|_| match stir.next() % 1_009 {
            0 => f32::NAN,
            1 => f32::NEG_INFINITY,
            word => (word % 31) as f32 / 2.0,
        })
        .collect();
    let mut input = runner
        .allocate_device((logits.len() * 4) as u64)
        .expect("the rows");
    input.write(0, &bytes_of(&logits)).expect("written");
    let words = runner.allocate(4_096).expect("the words");
    let plan: Vec<Dispatch> = (0..ROWS)
        .map(|row| Dispatch {
            program: Program::F32ArgmaxPick,
            barrier: row == 0 || row == ROWS - 1,
            workgroups: 1,
            arguments: argmax_pick_arguments(
                words.va() + (row * 4) as u64,
                input.va() + (row * VOCABULARY * 4) as u64,
                VOCABULARY,
                words.va() + 1_024 + (row * 16) as u64,
            ),
        })
        .collect();
    runner.submit(&plan).expect("submitted");
    let mut answered = vec![0_u8; 4_096];
    words.read(0, &mut answered).expect("read");
    for row in 0..ROWS {
        let expected = GreedyPickRepr::of_row(&logits[row * VOCABULARY..(row + 1) * VOCABULARY]);
        let record = record_of(&answered[1_024 + row * 16..1_024 + row * 16 + 16]);
        let word = u32::from_le_bytes(answered[row * 4..row * 4 + 4].try_into().expect("four"));
        assert_eq!(record, expected, "row {row}");
        assert_eq!(word, expected.token, "row {row}'s selection word");
    }
    println!("argmax-pick rows={ROWS} every record equal to of_row");
}

/// **The pick over a row that two cards wrote, at the row slot a batch gives it** (the tensor pair's
/// split head): each rank's product writes its share of the vocabulary at its block offset into a
/// buffer of whole rows, and the scan reads the whole row at `row * vocabulary * 4`. Every
/// full-width case of [`rows`], plus ties, NaN, negative infinity and signed zeros that straddle the
/// block boundary, is written in two block-sized shares into row 5 of an 8-row buffer (other rows
/// random), at an even and an odd block boundary, and the record of the pick is held to `of_row`.
/// This runs the same program on the pair's shapes (row width, block offsets, row offset); it does
/// not run two cards.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_pick_program_answers_of_row_over_a_row_written_in_two_blocks() {
    const VOCABULARY: usize = 248_320;
    const SLOTS: usize = 8;
    const SLOT: usize = 5;
    let mut runner = DispatchRunner::open().expect("a card");
    let mut cases: Vec<(String, Vec<f32>)> = rows()
        .into_iter()
        .filter(|(_, row)| row.len() == VOCABULARY)
        .map(|(name, row)| (name.to_owned(), row))
        .collect();
    for block in [VOCABULARY / 2, VOCABULARY / 2 + 1] {
        let mut straddle = vec![1.0_f32; VOCABULARY];
        for at in [block - 1, block, block + 1, VOCABULARY - 1] {
            straddle[at] = 7.5;
        }
        cases.push((format!("tie-across-block-{block}"), straddle));
        let mut zeros = vec![-0.0_f32; VOCABULARY];
        zeros[block] = 0.0;
        zeros[block - 1] = -0.0;
        cases.push((format!("signed-zero-across-block-{block}"), zeros));
        let mut nan = vec![f32::NAN; VOCABULARY];
        nan[block] = f32::NEG_INFINITY;
        nan[block - 1] = f32::NEG_INFINITY;
        cases.push((
            format!("nan-and-negative-infinity-across-block-{block}"),
            nan,
        ));
        let mut second = vec![f32::NAN; VOCABULARY];
        second[block + 3] = 2.0;
        cases.push((format!("only-number-in-second-block-{block}"), second));
    }
    let mut stir = Stir(11);
    let mut wrong = Vec::new();
    for (name, row) in &cases {
        for block in [VOCABULARY / 2, VOCABULARY / 2 + 1] {
            let filler: Vec<f32> = (0..SLOTS * VOCABULARY)
                .map(|_| (stir.next() % 1_000) as f32 / 10.0)
                .collect();
            let mut input = runner
                .allocate_device((SLOTS * VOCABULARY * 4) as u64)
                .expect("the rows");
            input.write(0, &bytes_of(&filler)).expect("filler");
            let base = SLOT * VOCABULARY * 4;
            // rank zero's share, then rank one's share at its block offset
            input
                .write(base, &bytes_of(&row[..block]))
                .expect("first block");
            input
                .write(base + block * 4, &bytes_of(&row[block..]))
                .expect("second block");
            let mut words = runner.allocate(4_096).expect("the words");
            words.write(0, &[0xa5; 64]).expect("armed");
            let plan = [Dispatch {
                program: Program::F32ArgmaxPick,
                barrier: true,
                workgroups: 1,
                arguments: argmax_pick_arguments(
                    words.va(),
                    input.va() + base as u64,
                    VOCABULARY,
                    words.va() + 16,
                ),
            }];
            runner.submit(&plan).expect("submitted");
            let mut answered = vec![0_u8; 32];
            words.read(0, &mut answered).expect("read");
            let word = u32::from_le_bytes(answered[0..4].try_into().expect("four"));
            let record = record_of(&answered[16..32]);
            let expected = GreedyPickRepr::of_row(row);
            if record != expected || word != expected.token {
                println!("block row={name} block={block} expected={expected:?} record={record:?}");
                wrong.push(format!("{name}@{block}"));
            }
        }
    }
    assert!(wrong.is_empty(), "rows answered wrongly: {wrong:?}");
}

/// **One request whose row is all `NaN` among live requests** (ADR-0063, the no-token bug fix): the
/// rows are read back as a step reads them (`read_selected_words`, the readback `read_selection`
/// is) after the real programs scanned them as the engine dispatches them. The `NaN` row answers
/// the no-token word and its own no-token record, every other row answers `GreedyPickRepr::of_row`
/// exactly as it does with no `NaN` request in the pass, and a word nothing vouches for is refused.
mod nan_row_among_live_rows {
    use super::super::program::{Dispatch, Program};
    use super::super::qwen::{DispatchRunner, argmax_arguments, argmax_pick_arguments};
    use super::super::selection::{
        SELECTION_PAGE_BYTES, SELECTION_PAGES, SelectionBuffer, SelectionRead, read_selected_words,
    };
    use super::{Stir, bytes_of};
    use tenta_device::plugin::repr::GreedyPickRepr;

    const VOCABULARY: usize = 248_320;
    const STREAMS: usize = 6;
    /// The stream whose row holds no number, and one of negative infinity and `NaN` (which has a
    /// number: its first negative infinity).
    const NAN_STREAM: usize = 2;
    const MIXED_STREAM: usize = 4;

    fn rows() -> Vec<Vec<f32>> {
        let mut stir = Stir(0x1357_9bdf);
        (0..STREAMS)
            .map(|stream| match stream {
                NAN_STREAM => vec![f32::NAN; VOCABULARY],
                MIXED_STREAM => (0..VOCABULARY)
                    .map(|index| {
                        if index % 7 == 0 {
                            f32::NEG_INFINITY
                        } else {
                            f32::NAN
                        }
                    })
                    .collect(),
                _ => (0..VOCABULARY)
                    .map(|_| (stir.next() % 100_000) as f32 / 1_000.0 - 50.0)
                    .collect(),
            })
            .collect()
    }

    struct Scanned {
        selection: SelectionBuffer,
        logits: crate::memory::MemoryBuffer,
        rows: Vec<Vec<f32>>,
    }

    /// The pass's selection plan as `ScheduleEngine::scan` builds it: the pick program for every
    /// stream (every scan writes its record, ADR-0063 amendment of 2026-11-08), the words and the
    /// records armed first. The streams `dispatched` leaves out are armed and never scanned (a
    /// dispatch that never ran).
    fn scan(runner: &mut DispatchRunner, dispatched: &[bool]) -> Scanned {
        let rows = rows();
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let mut logits = runner
            .allocate_device((flat.len() * 4) as u64)
            .expect("the rows");
        logits.write(0, &bytes_of(&flat)).expect("written");
        let mut selection = SelectionBuffer::new(
            runner
                .allocate((SELECTION_PAGES * SELECTION_PAGE_BYTES) as u64)
                .expect("the pages"),
        )
        .expect("two pages");
        for stream in 0..STREAMS {
            selection.arm(stream).expect("armed");
        }
        selection.arm_records(STREAMS).expect("armed records");
        let plan: Vec<Dispatch> = (0..STREAMS)
            .filter(|stream| dispatched[*stream])
            .enumerate()
            .map(|(order, stream)| {
                let word = selection.va() + (stream * 4) as u64;
                let source = logits.va() + (stream * VOCABULARY * 4) as u64;
                match selection.pick_va(stream) {
                    Some(record) => Dispatch {
                        program: Program::F32ArgmaxPick,
                        barrier: order == 0,
                        workgroups: 1,
                        arguments: argmax_pick_arguments(word, source, VOCABULARY, record),
                    },
                    _ => Dispatch {
                        program: Program::F32Argmax,
                        barrier: order == 0,
                        workgroups: 1,
                        arguments: argmax_arguments(word, source, VOCABULARY),
                    },
                }
            })
            .collect();
        if !plan.is_empty() {
            runner.submit(&plan).expect("submitted");
        }
        Scanned {
            selection,
            logits,
            rows,
        }
    }

    fn read(scanned: &Scanned, leaves_rows: bool) -> std::io::Result<Vec<usize>> {
        read_selected_words(
            &scanned.selection,
            &scanned.logits,
            &SelectionRead {
                vocabulary: VOCABULARY,
                argmax_rows: VOCABULARY,
                leaves_rows,
                sampled: 0,
                speculative: 0,
            },
            STREAMS,
        )
    }

    /// The card that answers the rows (one card, or the first of the pair): every stream a pick.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn a_nan_row_among_picks_answers_its_own_no_token_record() {
        let mut runner = DispatchRunner::open().expect("a card");
        let scanned = scan(&mut runner, &[true; STREAMS]);
        let tokens = read(&scanned, false).expect("the pass is not refused");
        for (stream, row) in scanned.rows.iter().enumerate() {
            let expected = GreedyPickRepr::of_row(row);
            let record = scanned.selection.pick(stream).expect("the record");
            assert_eq!(record, expected, "stream {stream}'s record is of_row's");
            assert!(record.admit(VOCABULARY as u32).is_ok(), "stream {stream}");
            assert_eq!(
                tokens[stream], expected.token as usize,
                "stream {stream}'s word"
            );
        }
        assert_eq!(tokens[NAN_STREAM], GreedyPickRepr::NONE_TOKEN as usize);
        assert_ne!(tokens[MIXED_STREAM], GreedyPickRepr::NONE_TOKEN as usize);
        println!(
            "nan-row picks: stream {NAN_STREAM} no-token, the other {} streams of_row",
            STREAMS - 1
        );
    }

    /// The card that answers no rows (the follower of the pair), and a card answering rows: the
    /// record every scan writes vouches for the no-token word on both, so neither refuses (a NaN
    /// row of a pass's padding, or of a request answered as rows, fences no group).
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn a_nan_row_is_not_refused_on_either_card_or_road() {
        let mut runner = DispatchRunner::open().expect("a card");
        let scanned = scan(&mut runner, &[true; STREAMS]);
        for leaves in [true, false] {
            let tokens = read(&scanned, leaves).expect("the pass is not refused");
            for (stream, row) in scanned.rows.iter().enumerate() {
                assert_eq!(
                    tokens[stream],
                    GreedyPickRepr::of_row(row).token as usize,
                    "stream {stream}, leaves rows {leaves}"
                );
            }
        }
    }

    /// Words nothing vouches for stay refused.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn a_marker_nothing_vouches_for_is_still_refused() {
        let mut runner = DispatchRunner::open().expect("a card");
        // a dispatch that never ran: every word armed with u32::MAX, every record armed
        let never = scan(&mut runner, &[false; STREAMS]);
        for leaves in [false, true] {
            assert!(
                read(&never, leaves).is_err(),
                "armed words, armed records, leaves rows {leaves}"
            );
        }
        // a stream whose word was overwritten with the marker over a row with numbers: its record
        // names a token, so it vouches for nothing
        let mut scanned = scan(&mut runner, &[true; STREAMS]);
        scanned.selection.arm(0).expect("overwritten");
        assert!(
            read(&scanned, false).is_err(),
            "the marker over a record that names a token"
        );
    }
}

/// **T4, the chained greedy step's prologue** (ABI 44 group 41): `ChainIds` on the card against a
/// host model of its rule, over synthetic pages. Every row below the width takes the previous
/// page's word of its source's stream when it has one (zero for a word outside the vocabulary: the
/// no-token marker and a corrupt word alike), its given id when it has none, and a padding row the
/// last real row's; this pass's page is armed for its streams and nothing past them is touched.
mod chain_ids_program {
    use super::super::qwen::DispatchRunner;
    use super::super::schedule::{CHAIN_ROWS, CHAIN_SOURCE_NONE, chain_ids_dispatch};
    use super::super::selection::PICK_RECORDS_OFFSET;
    use super::Stir;

    const VOCABULARY: u32 = 248_320;
    const UNTOUCHED: u32 = 0x5eed_5eed;

    /// The ids the host would have written for `sources` over `given`, by the rule.
    fn host_model(given: &[u32], sources: &[u32], previous: &[u32], width: usize) -> Vec<u32> {
        let rows = sources.len();
        (0..width)
            .map(|row| {
                let source = sources[row.min(rows - 1)];
                if source == CHAIN_SOURCE_NONE {
                    given[row]
                } else {
                    let word = previous[source as usize];
                    if word >= VOCABULARY { 0 } else { word }
                }
            })
            .collect()
    }

    fn words(values: &[u32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn chain_ids_writes_the_hosts_tokens() {
        let mut runner = DispatchRunner::open().expect("a card");
        let mut stir = Stir(0x51ed_270b);
        // the previous pass's page: 512 words, two of them outside the vocabulary
        let mut previous: Vec<u32> = (0..512)
            .map(|_| (stir.next() % u64::from(VOCABULARY)) as u32)
            .collect();
        previous[3] = u32::MAX;
        previous[6] = VOCABULARY + 9;
        let mut page_before = runner.allocate(4_096).expect("the previous page");
        page_before.write(0, &words(&previous)).expect("written");
        let identity: Vec<u32> = (0..8).collect();
        let reversed: Vec<u32> = (0..8).rev().collect();
        let cases: Vec<(&str, Vec<u32>, usize)> = vec![
            ("identity", identity.clone(), 16),
            ("reversed", reversed, 16),
            ("subset", vec![5, 2, 7], 16),
            (
                "given rows",
                vec![CHAIN_SOURCE_NONE, 1, CHAIN_SOURCE_NONE, 4],
                16,
            ),
            ("no-token and corrupt words", vec![3, 0, 6], 16),
            ("last row given", vec![2, 1, CHAIN_SOURCE_NONE], 16),
            ("one row", vec![4], 1),
            ("one given row", vec![CHAIN_SOURCE_NONE], 1),
            (
                "the widest pass",
                (0..CHAIN_ROWS as u32).rev().collect(),
                CHAIN_ROWS,
            ),
            ("padding of 64", (0..33).collect(), 64),
        ];
        let mut checked = 0_usize;
        for (name, sources, width) in cases {
            let rows = sources.len();
            let given: Vec<u32> = (0..width)
                .map(|row| 1_000 + row as u32 * 7 + (stir.next() % 5) as u32)
                .collect();
            let mut ids = runner
                .allocate((2 * CHAIN_ROWS * 4) as u64)
                .expect("the ids and sources");
            ids.write(0, &words(&given)).expect("the given ids");
            ids.write(CHAIN_ROWS * 4, &words(&sources))
                .expect("the sources");
            // this pass's page, filled with a value no arm writes
            let mut page = runner.allocate(4_096).expect("this pass's page");
            page.write(0, &words(&vec![UNTOUCHED; 1_024]))
                .expect("filled");
            let dispatch = chain_ids_dispatch(
                ids.va(),
                ids.va() + (CHAIN_ROWS * 4) as u64,
                page_before.va(),
                page.va(),
                rows,
                width,
                VOCABULARY as usize,
            );
            runner.submit(&[dispatch]).expect("submitted");
            let expected = host_model(&given, &sources, &previous, width);
            for (row, want) in expected.iter().enumerate() {
                let got = ids.read_u32_volatile(row * 4).expect("an id");
                assert_eq!(got, *want, "{name}: row {row} of {width}");
                assert!(got < VOCABULARY, "{name}: row {row} stays in range");
            }
            for stream in 0..512 {
                let word = page.read_u32_volatile(stream * 4).expect("a word");
                let reserved = (stream < 128)
                    .then(|| page.read_u32_volatile(PICK_RECORDS_OFFSET + stream * 16 + 12))
                    .transpose()
                    .expect("a record");
                let armed = stream < rows;
                assert_eq!(
                    word,
                    if armed { u32::MAX } else { UNTOUCHED },
                    "{name}: stream {stream}'s word"
                );
                if let Some(reserved) = reserved {
                    assert_eq!(
                        reserved,
                        if armed { u32::MAX } else { UNTOUCHED },
                        "{name}: stream {stream}'s record"
                    );
                }
            }
            checked += width;
        }
        println!("chain-ids rows_checked={checked}");
    }
}
