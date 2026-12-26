// =============================================================================
// File: stream_attention_device_tests.rs
// Description: The Metal Stream program's slice-4 kernels on the device (TF-P02-140 phase 3): the QSA indexer's
//              selection against the CPU oracle (`tenta_reference::qwen4_exp`) block for block and against the shared
//              rule (`tenta_schedule::qsa`) bit for bit, the attention over the selected blocks and the n-gram layer
//              against the oracle within their bounds, and each row's bits alone equal to its bits in a batch.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu attention_device_tests -- --ignored --test-threads=1
// =============================================================================
//! Every card test is `#[ignore]`d (one GPU process a card at a time). The indexer's selection is integers: its scores
//! are the shared host definition's bits over the device's own turned queries and block keys, its masks the shared
//! rule's over those scores, and on a fixture whose block keys fall in separated levels (one level tied across sixteen
//! blocks, straddling the budget's cut) its masks are the oracle's, ties to the lower block. The oracle sums in its own
//! order and uses the correctly rounded `exp`, so the attention and the n-gram layer are held to it within a bound taken
//! against the operands' magnitudes.

use tenta_ngram::RowEncoding;
use tenta_reference::qwen4_exp::{
    Qwen4ExpConfig, ngram_layer, sparse_attention_attend, sparse_attention_selection,
};
use tenta_schedule::qsa;

use super::StreamKernels;
use super::device_tests::{
    Numbers, bits, bytes, compile, fixture, floats, near, product, upload, words, zeroed,
};
use crate::device::{MetalBuffer, MetalDevice, MetalView, MetalViewMut};
use crate::device_tests::{Opened, open};
use crate::shape::GateShape;
use crate::stream_pass_shape::{
    MaskedAttentionShape, NgramShape, QSA_LANE_BLOCK_BYTES, QSA_PROJECTED, QSA_RING_VALUES,
    QSA_SCORE_ROWS, QsaShape, StreamRows, StreamSeatRun, qsa_turns,
};
use crate::stream_shape::words as word_bytes;

/// The fixture's rotary base (its `rope_theta`).
const THETA: f32 = 1.0e7;
/// Scores and mask words a row of the indexer's passes (past every position the tests step).
const SCORE_STRIDE: usize = 640;
const MASK_STRIDE: usize = 24;
/// Positions of a pool block.
const POOL: usize = 16;

fn run(first_position: usize, rows: usize, record: u32, table: u32) -> StreamSeatRun {
    StreamSeatRun {
        first_position: first_position as u32,
        rows: rows as u32,
        record,
        table,
    }
}

/// The fixture's indexer at the shared rule's figures: four heads of 128 over blocks of four, a budget of 512 blocks,
/// its input the index product's output itself (an identity product, so the oracle and the device read the same bits).
fn qsa_config() -> Qwen4ExpConfig {
    let mut config = fixture();
    config.hidden = QSA_PROJECTED;
    config.indexer_heads = qsa::INDEX_HEADS;
    config.indexer_dim = qsa::INDEX_WIDTH;
    config.token_budget = qsa::BUDGET_BLOCKS * qsa::BLOCK_POSITIONS;
    config.block_tokens = qsa::BLOCK_POSITIONS;
    assert_eq!(config.rotary_dim, 2 * qsa::INDEX_ROTARY_HALF);
    assert_eq!(config.rope_theta, f64::from(THETA));
    config
}

fn identity(size: usize) -> Vec<f32> {
    (0..size * size)
        .map(|at| if at / size == at % size { 1.0 } else { 0.0 })
        .collect()
}

/// The words of the mask of the positions a row attends.
fn mask_of(positions: &[usize], position: usize) -> Vec<u32> {
    let mut mask = vec![0_u32; qsa::mask_words(qsa::attended_blocks(position))];
    for q in positions {
        let block = q / qsa::BLOCK_POSITIONS;
        mask[block / 32] |= 1 << (block % 32);
    }
    mask
}

/// What a pass of the indexer keeps on the device between its passes: the index lane, the seats' rings, the tables.
struct IndexState {
    lane: MetalBuffer,
    ring: MetalBuffer,
    table: MetalBuffer,
    table_words: Vec<u32>,
}

impl IndexState {
    fn new(device: &MetalDevice, pool_blocks: usize, records: usize, table: &[u32]) -> Self {
        Self {
            lane: zeroed(device, pool_blocks * QSA_LANE_BLOCK_BYTES),
            ring: zeroed(device, records * QSA_RING_VALUES * 4),
            table: upload(device, &word_bytes(table)),
            table_words: table.to_vec(),
        }
    }

    /// Block `block`'s key of the seat whose table starts at word `table`, widened from its halves.
    fn key(&self, table: usize, block: usize) -> Vec<f32> {
        let entry = self.table_words[table + block / 4] as usize;
        let at = (entry * 4 + block % 4) * qsa::INDEX_WIDTH * 2;
        let mut key = vec![0.0_f32; qsa::INDEX_WIDTH];
        RowEncoding::F16
            .decode(
                &self.lane.as_bytes()[at..at + qsa::INDEX_WIDTH * 2],
                &mut key,
            )
            .expect("halves");
        key
    }
}

/// What one pass answers: every row's turned queries, and where it selects, its scores and mask words.
struct IndexAnswer {
    queries: Vec<f32>,
    scores: Vec<f32>,
    masks: Vec<u32>,
}

/// One pass of the indexer over `runs` (`projected` their rows of the index product, in pass order): the prep, the
/// rings (by the prep itself where every run is one row, `StreamRows::rings_in_prep`, as the engine runs them), and with
/// `select` the scores and the selection.
fn index_pass(
    opened: &Opened,
    kernels: &StreamKernels,
    state: &mut IndexState,
    runs: &[StreamSeatRun],
    projected: &[f32],
    gains: &[Vec<f32>; 2],
    select: bool,
) -> IndexAnswer {
    let device = &opened.device;
    let rows = StreamRows::new(runs).expect("a pass");
    let count = rows.rows();
    assert_eq!(projected.len(), count * QSA_PROJECTED);
    let shape = QsaShape::new(
        QSA_PROJECTED,
        fixture().epsilon,
        QSA_RING_VALUES,
        SCORE_STRIDE,
        MASK_STRIDE,
    )
    .expect("strides");
    let rows_buffer = upload(device, &rows.bytes());
    let projected_buffer = upload(device, &bytes(projected));
    let turns = upload(device, &bytes(&qsa_turns(&rows, THETA)));
    let query_gain = upload(device, &bytes(&gains[0]));
    let key_gain = upload(device, &bytes(&gains[1]));
    let query_values = count * qsa::INDEX_HEADS * qsa::INDEX_WIDTH;
    let mut queries = zeroed(device, query_values * 4);
    device
        .run(&[kernels
            .qsa_prep(
                shape,
                &rows,
                &rows_buffer,
                &projected_buffer,
                &turns,
                [&query_gain, &key_gain],
                &mut state.ring,
                &state.table,
                &mut queries,
                &mut state.lane,
            )
            .expect("a prep")])
        .expect("ran");
    // as the engine runs it: a pass of one-row runs has its rings written by the prep
    if !rows.rings_in_prep() {
        device
            .run(&[kernels
                .qsa_ring(
                    shape,
                    &rows,
                    &rows_buffer,
                    &projected_buffer,
                    &mut state.ring,
                )
                .expect("the rings")])
            .expect("ran");
    }
    let query_answer = floats(&queries, query_values);
    if !select {
        return IndexAnswer {
            queries: query_answer,
            scores: Vec::new(),
            masks: Vec::new(),
        };
    }
    let mut scores = zeroed(device, count * SCORE_STRIDE * 4);
    device
        .run(&[kernels
            .qsa_scores(
                shape,
                &rows,
                &rows_buffer,
                &queries,
                &state.lane,
                &state.table,
                &mut scores,
            )
            .expect("the scores")])
        .expect("ran");
    let mut mask = zeroed(device, count * MASK_STRIDE * 4);
    device
        .run(&[kernels
            .qsa_select(shape, &rows, &rows_buffer, &scores, &mut mask)
            .expect("a selection")])
        .expect("ran");
    IndexAnswer {
        queries: query_answer,
        scores: floats(&scores, count * SCORE_STRIDE),
        masks: words(&mask, count * MASK_STRIDE),
    }
}

/// Rows `from .. to` of seat `seat`'s index product.
fn seat_rows(inputs: &[Vec<f32>], seat: usize, from: usize, to: usize) -> &[f32] {
    &inputs[seat][from * QSA_PROJECTED..to * QSA_PROJECTED]
}

/// The host reference of a row's turned queries.
fn host_queries(row: &[f32], gain: &[f32], position: usize, epsilon: f32) -> Vec<f32> {
    row[..qsa::INDEX_HEADS * qsa::INDEX_WIDTH]
        .chunks(qsa::INDEX_WIDTH)
        .flat_map(|head| {
            let mut head = qsa::norm(head, gain, epsilon);
            qsa::rotate(&mut head, position, THETA);
            head
        })
        .collect()
}

/// **The selection is the oracle's, block for block, ties to the lower block**: queries whose only scored element is
/// unturned, and block keys at separated levels (503 above, sixteen tied at one level across the budget's cut, five
/// below, two of them scoring zero), so every row's top 512 is the oracle's whatever the rounding; every row's mask is
/// also the shared rule's over the device's own scores.
#[test]
#[ignore = "runs on the Metal device"]
fn the_indexer_selects_the_oracles_blocks_ties_to_the_lower_block() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let kernels = compile(&opened);
    let config = qsa_config();
    let last = 2_097_usize;
    let positions = last + 1;
    let mut numbers = Numbers(0x5eed_0400);
    let query_w = numbers.values(qsa::INDEX_WIDTH, 0.1);
    let key_w = numbers.values(qsa::INDEX_WIDTH, 0.1);
    let gains = [
        query_w.iter().map(|w| 1.0 + w).collect::<Vec<f32>>(),
        key_w.iter().map(|w| 1.0 + w).collect::<Vec<f32>>(),
    ];
    let tied = |block: usize| block % 33 == 7;
    let level = |block: usize| -> f32 {
        if tied(block) {
            0.2
        } else if [3, 299, 520].contains(&block) {
            0.05
        } else if [150, 450].contains(&block) {
            -0.5
        } else {
            0.3 + 0.6 * ((block * 37) % 503) as f32 / 503.0
        }
    };
    let mut inputs = vec![0.0_f32; positions * QSA_PROJECTED];
    for (position, row) in inputs.chunks_mut(QSA_PROJECTED).enumerate() {
        let (queries, key) = row.split_at_mut(qsa::INDEX_HEADS * qsa::INDEX_WIDTH);
        for head in queries.chunks_mut(qsa::INDEX_WIDTH) {
            for value in head.iter_mut() {
                *value = numbers.value(1.0);
            }
            head[64] = 3.0;
            head[65] = 0.0;
        }
        let cosine = level(position / qsa::BLOCK_POSITIONS);
        key[64] = cosine;
        key[65] = (1.0 - cosine * cosine).sqrt();
    }
    let want =
        sparse_attention_selection(&config, &identity(QSA_PROJECTED), &query_w, &key_w, &inputs);
    // the fixture's cut: the last row keeps the 503 blocks above and the nine lowest of the sixteen tied
    let tied_blocks: Vec<usize> = (0..qsa::visible_blocks(last))
        .filter(|block| tied(*block))
        .collect();
    assert_eq!(tied_blocks.len(), 16);
    let final_mask = mask_of(&want[last], last);
    let bit = |mask: &[u32], block: usize| mask[block / 32] >> (block % 32) & 1 == 1;
    assert!(
        tied_blocks[..9]
            .iter()
            .all(|block| bit(&final_mask, *block))
    );
    assert!(
        !tied_blocks[9..]
            .iter()
            .any(|block| bit(&final_mask, *block))
    );
    // one seat, its table the pool blocks in reverse
    let entries = positions.div_ceil(POOL);
    let table: Vec<u32> = (0..entries as u32).rev().collect();
    let mut state = IndexState::new(&opened.device, entries, 1, &table);
    let answer = index_pass(
        &opened,
        &kernels,
        &mut state,
        &[run(0, positions, 0, 0)],
        &inputs,
        &gains,
        true,
    );
    for (position, selected) in want.iter().enumerate() {
        let used = qsa::mask_words(qsa::attended_blocks(position));
        let got = &answer.masks[position * MASK_STRIDE..(position + 1) * MASK_STRIDE];
        assert_eq!(
            &got[..used],
            &mask_of(selected, position)[..],
            "the row at {position} against the oracle"
        );
        assert!(
            got[used..].iter().all(|word| *word == 0),
            "row {position}'s unused words"
        );
        let visible = qsa::visible_blocks(position);
        let scores = &answer.scores[position * SCORE_STRIDE..position * SCORE_STRIDE + visible];
        assert_eq!(
            &got[..used],
            &qsa::select_words(scores, position)[..],
            "the row at {position} against the shared rule"
        );
    }
}

/// **The scores are the same bits a row or eight a threadgroup** (`qsa_scores_in_groups`; the host picks the tiling by
/// the grid's width, `QsaShape::score_rows`): random block keys and queries; a 136-row prompt tail at 2,048, a one-row
/// decode step at 5,000, and a pass of 300 rows of one seat at 4,700 beside 13 rows of another at 3,000 (groups of eight
/// across the two seats). Each pass scored in groups of one and of eight: the scores bit-equal to each other and to the
/// shared definition (`qsa::score`), the selections bit-equal to each other and to the shared rule.
#[test]
#[ignore = "runs on the Metal device"]
fn the_scores_are_the_same_bits_a_row_or_eight_a_threadgroup() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let kernels = compile(&opened);
    let mut numbers = Numbers(0x5eed_0410);
    let seat_tables = [0_usize, 5_008_usize.div_ceil(POOL)];
    let pool_blocks = seat_tables[1] + 3_016_usize.div_ceil(POOL);
    let table: Vec<u32> = (0..pool_blocks)
        .map(|i| (i * 11 % pool_blocks) as u32)
        .collect();
    let lane_halves: Vec<u16> = (0..pool_blocks * QSA_LANE_BLOCK_BYTES / 2)
        .map(|_| half_of(((numbers.next() % 1025) as f32 - 512.0) / 256.0))
        .collect();
    let lane = upload(
        device,
        &lane_halves
            .iter()
            .flat_map(|half| half.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let table_buffer = upload(device, &word_bytes(&table));
    let key = |seat: usize, block: usize| -> Vec<f32> {
        let entry = table[seat_tables[seat] + block / 4] as usize;
        let at = (entry * 4 + block % 4) * qsa::INDEX_WIDTH;
        let mut key = vec![0.0_f32; qsa::INDEX_WIDTH];
        let raw: Vec<u8> = lane_halves[at..at + qsa::INDEX_WIDTH]
            .iter()
            .flat_map(|half| half.to_le_bytes())
            .collect();
        RowEncoding::F16.decode(&raw, &mut key).expect("halves");
        key
    };
    let score_stride = qsa::visible_blocks(5_000).next_multiple_of(32);
    let mask_stride = qsa::mask_words(qsa::attended_blocks(5_000));
    let shape = QsaShape::new(
        QSA_PROJECTED,
        fixture().epsilon,
        QSA_RING_VALUES,
        score_stride,
        mask_stride,
    )
    .expect("strides");
    let row_values = qsa::INDEX_HEADS * qsa::INDEX_WIDTH;
    let passes: [&[(usize, usize, usize)]; 3] = [
        &[(0, 2_048, 136)],
        &[(0, 5_000, 1)],
        &[(0, 4_700, 300), (1, 3_000, 13)],
    ];
    for pass in passes {
        let runs: Vec<StreamSeatRun> = pass
            .iter()
            .map(|&(seat, first, rows)| run(first, rows, seat as u32, seat_tables[seat] as u32))
            .collect();
        let rows = StreamRows::new(&runs).expect("a pass");
        let count = rows.rows();
        let rows_buffer = upload(device, &rows.bytes());
        let queries = numbers.values(count * row_values, 1.0);
        let query_buffer = upload(device, &bytes(&queries));
        let scored = |group_rows: usize| -> (Vec<f32>, Vec<u32>) {
            let mut scores = zeroed(device, count * score_stride * 4);
            device
                .run(&[kernels
                    .qsa_scores_in_groups(
                        shape,
                        &rows,
                        (&rows_buffer, &query_buffer, &lane, &table_buffer),
                        &mut scores,
                        group_rows,
                    )
                    .expect("the scores")])
                .expect("ran");
            let mut mask = zeroed(device, count * mask_stride * 4);
            device
                .run(&[kernels
                    .qsa_select(shape, &rows, &rows_buffer, &scores, &mut mask)
                    .expect("a selection")])
                .expect("ran");
            (
                floats(&scores, count * score_stride),
                words(&mask, count * mask_stride),
            )
        };
        let (one_scores, one_masks) = scored(1);
        let (eight_scores, eight_masks) = scored(QSA_SCORE_ROWS);
        let mut row = 0;
        for &(seat, first, length) in pass {
            for position in first..first + length {
                let visible = qsa::visible_blocks(position);
                let span = row * score_stride..row * score_stride + visible;
                assert_eq!(
                    bits(&one_scores[span.clone()]),
                    bits(&eight_scores[span.clone()]),
                    "seat {seat}'s row at {position}: a row against eight a threadgroup"
                );
                let query = &queries[row * row_values..(row + 1) * row_values];
                for block in 0..visible {
                    assert_eq!(
                        one_scores[span.start + block].to_bits(),
                        qsa::score(query, &key(seat, block)).to_bits(),
                        "seat {seat}'s row at {position}, block {block}, against the shared definition"
                    );
                }
                let mask_len = qsa::mask_words(qsa::attended_blocks(position));
                let masks = row * mask_stride..row * mask_stride + mask_len;
                assert_eq!(
                    one_masks[masks.clone()],
                    eight_masks[masks.clone()],
                    "seat {seat}'s row at {position}: the selections"
                );
                assert_eq!(
                    one_masks[masks],
                    qsa::select_words(&one_scores[span], position)[..],
                    "seat {seat}'s row at {position} against the shared rule"
                );
                row += 1;
            }
        }
    }
}

/// **A pass left unscored where no row selects keeps every mask** (the engine's own rule: the several-seat road's
/// `crate::hybrid::stream::index_scored_pass` over each run's `index_scored_rows`): passes of one row at 2,049 to 2,052, two seats side by side across 2,050 and 2,051, and runs of
/// several rows ending at 2,050 and at 2,051. Each pass's scores are launched only where the rule says (else the score rows
/// hold a poison of NaN), then selected; every mask is the one a pass with its scores always launched writes, and every
/// row's mask is the same alone and in any pass (a row's queries are a function of its seat and position). The rule
/// leaves the scores out exactly of the passes whose rows all stand at or before `qsa::DENSE_LAST_POSITION`.
///
/// **Mutations.** Let the rule read the run's first row instead of its last: the run from 2,040 to 2,051, whose last row
/// selects, is left unscored, and this fails. Let the pass's predicate ask every run (`all`) instead of any: the pass of
/// seats at 2,050 and 2,051 is left unscored, and this fails.
#[test]
#[ignore = "runs on the Metal device"]
fn a_pass_left_unscored_where_no_row_selects_keeps_every_mask() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let kernels = compile(&opened);
    let mut numbers = Numbers(0x5eed_0412);
    let last = 2_052_usize;
    let per_seat = (last + 1).div_ceil(POOL);
    let pool_blocks = 2 * per_seat;
    let seat_tables = [0_usize, per_seat];
    let table: Vec<u32> = (0..pool_blocks)
        .map(|i| (i * 7 % pool_blocks) as u32)
        .collect();
    let lane_halves: Vec<u16> = (0..pool_blocks * QSA_LANE_BLOCK_BYTES / 2)
        .map(|_| half_of(((numbers.next() % 1025) as f32 - 512.0) / 256.0))
        .collect();
    let lane = upload(
        device,
        &lane_halves
            .iter()
            .flat_map(|half| half.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let table_buffer = upload(device, &word_bytes(&table));
    let score_stride = qsa::visible_blocks(last).next_multiple_of(32);
    let mask_stride = qsa::mask_words(qsa::attended_blocks(last));
    let shape = QsaShape::new(
        QSA_PROJECTED,
        fixture().epsilon,
        QSA_RING_VALUES,
        score_stride,
        mask_stride,
    )
    .expect("strides");
    let row_values = qsa::INDEX_HEADS * qsa::INDEX_WIDTH;
    let query_of = |seat: usize, position: usize| -> Vec<f32> {
        Numbers(0x5eed_0413 ^ ((seat as u64) << 32) ^ position as u64).values(row_values, 1.0)
    };
    let passes: [&[(usize, usize, usize)]; 9] = [
        &[(0, 2_049, 1)],
        &[(0, 2_050, 1)],
        &[(1, 2_051, 1)],
        &[(1, 2_052, 1)],
        &[(0, 2_050, 1), (1, 2_051, 1)],
        &[(0, 2_049, 2), (1, 2_048, 3)],
        &[(0, 2_040, 11)],
        &[(0, 2_040, 12)],
        &[(1, 2_051, 2), (0, 2_049, 1)],
    ];
    let mut seen: std::collections::HashMap<(usize, usize), Vec<u32>> =
        std::collections::HashMap::new();
    for pass in passes {
        let runs: Vec<StreamSeatRun> = pass
            .iter()
            .map(|&(seat, first, rows)| run(first, rows, seat as u32, seat_tables[seat] as u32))
            .collect();
        let rows = StreamRows::new(&runs).expect("a pass");
        let count = rows.rows();
        let rows_buffer = upload(device, &rows.bytes());
        let queries: Vec<f32> = pass
            .iter()
            .flat_map(|&(seat, first, length)| {
                (first..first + length).flat_map(move |position| query_of(seat, position))
            })
            .collect();
        let query_buffer = upload(device, &bytes(&queries));
        // the several-seat road's own predicate over the pass's runs
        let scored = crate::hybrid::stream::index_scored_pass(
            pass.iter().map(|&(_, first, length)| (first, length)),
        );
        let selects = pass
            .iter()
            .any(|&(_, first, length)| (first..first + length).any(qsa::selects));
        assert_eq!(scored, selects, "{pass:?}: the rule against the rows");
        let masked = |launch: bool| -> Vec<u32> {
            let mut scores = upload(device, &vec![0xff_u8; count * score_stride * 4]);
            if launch {
                device
                    .run(&[kernels
                        .qsa_scores(
                            shape,
                            &rows,
                            &rows_buffer,
                            &query_buffer,
                            &lane,
                            &table_buffer,
                            &mut scores,
                        )
                        .expect("the scores")])
                    .expect("ran");
            }
            let mut mask = zeroed(device, count * mask_stride * 4);
            device
                .run(&[kernels
                    .qsa_select(shape, &rows, &rows_buffer, &scores, &mut mask)
                    .expect("a selection")])
                .expect("ran");
            words(&mask, count * mask_stride)
        };
        let (ruled, always) = (masked(scored), masked(true));
        let mut row = 0;
        for &(seat, first, length) in pass {
            for position in first..first + length {
                let used = qsa::mask_words(qsa::attended_blocks(position));
                let mask = ruled[row * mask_stride..row * mask_stride + used].to_vec();
                assert_eq!(
                    mask,
                    always[row * mask_stride..row * mask_stride + used],
                    "{pass:?}: seat {seat}'s row at {position} against its scores always launched"
                );
                if let Some(before) = seen.get(&(seat, position)) {
                    assert_eq!(
                        &mask, before,
                        "{pass:?}: seat {seat}'s row at {position} alone and in a pass"
                    );
                }
                seen.insert((seat, position), mask);
                row += 1;
            }
        }
    }
    assert!(!crate::hybrid::stream::index_scored_rows(2_040, 11));
    assert!(crate::hybrid::stream::index_scored_rows(2_040, 12));
}

/// **Two seats in one batch**: every block key within half precision of the shared host reference and every query
/// within a bound of it; every score the shared definition's bits over the device's own queries and keys, every mask the
/// shared rule's; and every row stepped alone (a pass of one row, its block's earlier keys read from the ring) answers
/// the batch's queries, scores, masks and index lane bit for bit.
#[test]
#[ignore = "runs on the Metal device"]
fn the_indexer_answers_the_shared_rule_and_a_row_its_own_bits() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let kernels = compile(&opened);
    let epsilon = fixture().epsilon;
    let lengths = [2_100_usize, 2_061];
    let firsts = [2_048_usize, 2_040];
    let tables = [0_usize, 256];
    let mut numbers = Numbers(0x5eed_0401);
    let inputs: Vec<Vec<f32>> = lengths
        .iter()
        .map(|length| numbers.values(length * QSA_PROJECTED, 1.0))
        .collect();
    let gains = [
        numbers
            .values(qsa::INDEX_WIDTH, 0.1)
            .iter()
            .map(|w| 1.0 + w)
            .collect::<Vec<f32>>(),
        numbers
            .values(qsa::INDEX_WIDTH, 0.1)
            .iter()
            .map(|w| 1.0 + w)
            .collect::<Vec<f32>>(),
    ];
    // seat 0's pool blocks are the even ones, seat 1's the odd
    let mut table = vec![0_u32; tables[1] + lengths[1].div_ceil(POOL)];
    for (seat, length) in lengths.iter().enumerate() {
        for entry in 0..length.div_ceil(POOL) {
            table[tables[seat] + entry] = (2 * entry + seat) as u32;
        }
    }
    let pool_blocks = 2 * lengths[0].div_ceil(POOL);
    let rows_of = |seat: usize, from: usize, to: usize| seat_rows(&inputs, seat, from, to);
    let seat_run = |seat: usize, from: usize, to: usize| {
        run(from, to - from, seat as u32, tables[seat] as u32)
    };
    // the batch: both seats' heads in one pass, both tails in the next
    let mut batch = IndexState::new(&opened.device, pool_blocks, 2, &table);
    let head: Vec<f32> = [rows_of(0, 0, firsts[0]), rows_of(1, 0, firsts[1])].concat();
    index_pass(
        &opened,
        &kernels,
        &mut batch,
        &[seat_run(0, 0, firsts[0]), seat_run(1, 0, firsts[1])],
        &head,
        &gains,
        false,
    );
    let tail: Vec<f32> = [
        rows_of(0, firsts[0], lengths[0]),
        rows_of(1, firsts[1], lengths[1]),
    ]
    .concat();
    let tails = index_pass(
        &opened,
        &kernels,
        &mut batch,
        &[
            seat_run(0, firsts[0], lengths[0]),
            seat_run(1, firsts[1], lengths[1]),
        ],
        &tail,
        &gains,
        true,
    );
    // every row of the tails: its keys, scores and mask by the shared definitions
    let tail_rows: Vec<(usize, usize)> = (0..2)
        .flat_map(|seat| (firsts[seat]..lengths[seat]).map(move |position| (seat, position)))
        .collect();
    let query_values = qsa::INDEX_HEADS * qsa::INDEX_WIDTH;
    for (row, &(seat, position)) in tail_rows.iter().enumerate() {
        let queries = &tails.queries[row * query_values..(row + 1) * query_values];
        near(
            &format!("seat {seat}'s queries at {position}"),
            queries,
            &host_queries(
                rows_of(seat, position, position + 1),
                &gains[0],
                position,
                epsilon,
            ),
            1e-5,
        );
        let visible = qsa::visible_blocks(position);
        let scores = &tails.scores[row * SCORE_STRIDE..row * SCORE_STRIDE + visible];
        for (block, score) in scores.iter().enumerate() {
            let key = batch.key(tables[seat], block);
            assert_eq!(
                score.to_bits(),
                qsa::score(queries, &key).to_bits(),
                "seat {seat}, row at {position}, block {block}"
            );
        }
        let used = qsa::mask_words(qsa::attended_blocks(position));
        assert_eq!(
            &tails.masks[row * MASK_STRIDE..row * MASK_STRIDE + used],
            &qsa::select_words(scores, position)[..],
            "seat {seat}'s mask at {position}"
        );
    }
    // every closed block's key against the host reference
    for (seat, length) in lengths.iter().enumerate() {
        for block in 0..qsa::visible_blocks(length - 1) {
            let raw: Vec<&[f32]> = (0..qsa::BLOCK_POSITIONS)
                .map(|i| {
                    let row = rows_of(seat, 4 * block + i, 4 * block + i + 1);
                    &row[query_values..]
                })
                .collect();
            let want = qsa::block_key(
                [raw[0], raw[1], raw[2], raw[3]],
                &gains[1],
                epsilon,
                block,
                THETA,
            );
            near(
                &format!("seat {seat}'s block key {block}"),
                &batch.key(tables[seat], block),
                &want,
                1e-3,
            );
        }
    }
    // each row alone: the heads seat by seat, then the tails a row a pass
    let mut alone = IndexState::new(&opened.device, pool_blocks, 2, &table);
    for (seat, first) in firsts.iter().enumerate() {
        index_pass(
            &opened,
            &kernels,
            &mut alone,
            &[seat_run(seat, 0, *first)],
            rows_of(seat, 0, *first),
            &gains,
            false,
        );
    }
    let mut answers = std::collections::BTreeMap::new();
    for seat in 0..2 {
        for position in firsts[seat]..lengths[seat] {
            let answer = index_pass(
                &opened,
                &kernels,
                &mut alone,
                &[seat_run(seat, position, position + 1)],
                rows_of(seat, position, position + 1),
                &gains,
                true,
            );
            answers.insert((seat, position), answer);
        }
    }
    for (row, key) in tail_rows.iter().enumerate() {
        let (seat, position) = *key;
        let answer = &answers[key];
        assert_eq!(
            bits(&answer.queries),
            bits(&tails.queries[row * query_values..(row + 1) * query_values]),
            "seat {seat}'s queries at {position} alone"
        );
        let visible = qsa::visible_blocks(position);
        assert_eq!(
            bits(&answer.scores[..visible]),
            bits(&tails.scores[row * SCORE_STRIDE..row * SCORE_STRIDE + visible]),
            "seat {seat}'s scores at {position} alone"
        );
        assert_eq!(
            answer.masks,
            tails.masks[row * MASK_STRIDE..(row + 1) * MASK_STRIDE].to_vec(),
            "seat {seat}'s mask at {position} alone"
        );
    }
    assert!(
        alone.lane.as_bytes() == batch.lane.as_bytes(),
        "the index lane of rows stepped alone"
    );
}

// ---- the attention over the selected blocks ----

/// `value`, an exact normal half (or zero), as its bits.
fn half_of(value: f32) -> u16 {
    if value == 0.0 {
        return 0;
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    assert!(
        (1..31).contains(&exponent) && mantissa & 0x1fff == 0,
        "{value} is no exact normal half"
    );
    sign | ((exponent as u16) << 10) | (mantissa >> 13) as u16
}

/// `stream_masked_attention_f16` then `stream_masked_combine_f32` over `rows`, into `output`; each output gated by
/// `gate`'s values where the shape is gated (`MaskedAttentionShape::gated`), the query bound in its place otherwise.
fn masked_attention(
    device: &MetalDevice,
    stream_kernels: &StreamKernels,
    (shape, passed, rows_buffer): (MaskedAttentionShape, &StreamRows, &MetalBuffer),
    (query, cache, table, mask): (&MetalBuffer, [&MetalBuffer; 2], &MetalBuffer, &MetalBuffer),
    output: &mut MetalBuffer,
    gate: Option<MetalView<'_>>,
) {
    let gate =
        gate.unwrap_or_else(|| MetalView::new(query, 0, query.byte_len()).expect("the query"));
    let mut partials = zeroed(device, shape.partial_bytes(passed.rows()).max(4));
    device
        .run(&[stream_kernels
            .masked_attention(
                shape,
                passed,
                rows_buffer,
                query,
                cache,
                table,
                mask,
                (&mut *output, &mut partials),
                gate,
            )
            .expect("an attention")])
        .expect("ran");
    device
        .run(&[stream_kernels
            .masked_combine(shape, passed, rows_buffer, &partials, output, gate)
            .expect("a combine")])
        .expect("ran");
}

/// **The attention over a row's selected blocks** (then the kernel set's `sigmoid_gate_f32`) against the oracle's
/// `attend` over the positions of the same blocks, for rows of two seats under random masks and one every-ones mask
/// (the dense attention), and a row at position zero; and every row alone its bits in the batch. The same attention
/// gated inside its writes (`MaskedAttentionShape::gated`: the second seat's rows written by the attention in one split,
/// the first seat's by the combine of eight) answers the gate launch's bits in every pass, its gates read as the engine
/// lays them out (each head's gate beside its query, at twice the head width, from the plane's second half-row), NaN
/// gates among them. The walk of every attended block with its mask unread (`MaskedAttentionShape::every_block`, the
/// pass none of whose rows selects) answers the walk under a mask of every block a row attends; and on passes at
/// position zero, at 2,050 and across 2,050/2,051 the engine's rule (`index_scored_pass`, the mask the selection
/// writes) answers the masked walk. Mutations: let `masked_gated` add where it multiplies, let `every_block` skip the
/// row's open block, or let the rule leave every pass unselected, and this fails.
#[test]
#[ignore = "runs on the Metal device"]
fn the_masked_attention_answers_the_oracle_and_a_row_its_own_bits() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let stream_kernels = compile(&opened);
    let config = fixture();
    let (heads, width) = (config.query_heads, config.head_dim);
    let kv_width = config.kv_heads * width;
    let row_values = heads * width;
    // the first seat's rows walk their blocks in the most splits, the second's in one
    let lengths = [2_600_usize, 150];
    let tables = [0_usize, 200];
    let mut numbers = Numbers(0x5eed_0402);
    // the pool blocks dealt by a stride coprime to their count
    let entries: Vec<usize> = lengths.iter().map(|length| length.div_ceil(POOL)).collect();
    let pool_blocks = entries[0] + entries[1];
    let mut table = vec![0_u32; tables[1] + entries[1]];
    let mut dealt = (0..pool_blocks).map(|i| (i * 7 % pool_blocks) as u32);
    for seat in 0..2 {
        for entry in 0..entries[seat] {
            table[tables[seat] + entry] = dealt.next().expect("a block");
        }
    }
    // every position's key and value, exact halves
    let mut cache = [
        vec![0_u16; pool_blocks * POOL * kv_width],
        vec![0_u16; pool_blocks * POOL * kv_width],
    ];
    let mut host: Vec<[Vec<f32>; 2]> = Vec::new();
    for seat in 0..2 {
        let mut seat_host = [Vec::new(), Vec::new()];
        for (part, values) in seat_host.iter_mut().enumerate() {
            for position in 0..lengths[seat] {
                let row = (table[tables[seat] + position / POOL] as usize) * POOL + position % POOL;
                for element in 0..kv_width {
                    let value = ((numbers.next() % 1025) as f32 - 512.0) / 256.0;
                    cache[part][row * kv_width + element] = half_of(value);
                    values.push(value);
                }
            }
        }
        host.push(seat_host);
    }
    let cache_bytes =
        |part: &[u16]| -> Vec<u8> { part.iter().flat_map(|half| half.to_le_bytes()).collect() };
    let keys = upload(device, &cache_bytes(&cache[0]));
    let values = upload(device, &cache_bytes(&cache[1]));
    let table_buffer = upload(device, &word_bytes(&table));
    let mask_stride = 21;
    let shape =
        MaskedAttentionShape::new(heads, config.kv_heads, width, mask_stride).expect("a shape");
    // ten rows of each seat at its end, the first under an every-ones mask
    // and a last row, the second seat's first position, run alone
    let mut rows: Vec<(usize, usize)> = (0..2)
        .flat_map(|seat| (lengths[seat] - 10..lengths[seat]).map(move |position| (seat, position)))
        .collect();
    let batch_rows = rows.len();
    rows.push((1, 0));
    let queries = numbers.values(rows.len() * row_values, 1.0);
    // the gates as the engine lays them out: each head's query and gate side by side, the gate the second half
    let plane_values = 2 * row_values;
    let plane = numbers.values(rows.len() * plane_values, 3.0);
    let gate_at = |row: usize, value: usize| {
        row * plane_values + (value / width) * 2 * width + width + value % width
    };
    let gates: Vec<f32> = (0..rows.len() * row_values)
        .map(|index| plane[gate_at(index / row_values, index % row_values)])
        .collect();
    let mut salted = plane.clone();
    for (row, value) in [
        (0, 0),
        (3, width + 5),
        (12, row_values - 1),
        (batch_rows, 7),
    ] {
        salted[gate_at(row, value)] = f32::NAN;
    }
    let mut masks = vec![0_u32; rows.len() * mask_stride];
    for (row, &(_, position)) in rows.iter().enumerate() {
        let attended = qsa::attended_blocks(position);
        for block in 0..attended {
            let set = row == 0 || block + 1 == attended || numbers.next() & 1 == 1;
            if set {
                masks[row * mask_stride + block / 32] |= 1 << (block % 32);
            }
        }
    }
    let attend =
        |runs: &[StreamSeatRun], span: std::ops::Range<usize>, plane: &[f32]| -> Vec<f32> {
            let passed = StreamRows::new(runs).expect("a pass");
            let count = span.len();
            let rows_buffer = upload(device, &passed.bytes());
            let query = upload(
                device,
                &bytes(&queries[span.start * row_values..span.end * row_values]),
            );
            let gate = upload(
                device,
                &bytes(&plane[span.start * plane_values..span.end * plane_values]),
            );
            let gated_shape = shape.gated(2 * width).expect("a gated shape");
            let gate_view =
                MetalView::new(&gate, width * 4, gated_shape.gate_bytes(count)).expect("the gates");
            let mask = upload(
                device,
                &word_bytes(&masks[span.start * mask_stride..span.end * mask_stride]),
            );
            let mut output = zeroed(device, count * row_values * 4);
            masked_attention(
                device,
                &stream_kernels,
                (shape, &passed, &rows_buffer),
                (&query, [&keys, &values], &table_buffer, &mask),
                &mut output,
                None,
            );
            let mut gated = zeroed(device, count * row_values * 4);
            masked_attention(
                device,
                &stream_kernels,
                (gated_shape, &passed, &rows_buffer),
                (&query, [&keys, &values], &table_buffer, &mask),
                &mut gated,
                Some(gate_view),
            );
            let gate_shape =
                GateShape::new((count * heads) as u32, width as u32, (2 * width) as u32)
                    .expect("a gate");
            device
                .run(&[opened
                    .kernels
                    .sigmoid_gate_f32(gate_shape, gate_view, &mut output)
                    .expect("a gate")])
                .expect("ran");
            let output = floats(&output, count * row_values);
            assert_eq!(
                bits(&floats(&gated, count * row_values)),
                bits(&output),
                "the attention gated inside its writes over rows {span:?}"
            );
            output
        };
    let both = [
        run(lengths[0] - 10, 10, 0, tables[0] as u32),
        run(lengths[1] - 10, 10, 1, tables[1] as u32),
    ];
    let zero = [run(0, 1, 1, tables[1] as u32)];
    let batch = [
        attend(&both, 0..batch_rows, &plane),
        attend(&zero, batch_rows..rows.len(), &plane),
    ]
    .concat();
    // NaN gates: the gated writes answer the gate launch's bits there too
    attend(&both, 0..batch_rows, &salted);
    attend(&zero, batch_rows..rows.len(), &salted);
    // the walk of every attended block with its mask unread (`every_block`, a mask of zeros bound) is the walk under a
    // mask of every block a row attends (what the selection writes a row that selects nothing), bit for bit, in eight
    // splits and in one
    let query = upload(device, &bytes(&queries[..batch_rows * row_values]));
    let mut every = vec![0_u32; batch_rows * mask_stride];
    for (row, &(_, position)) in rows[..batch_rows].iter().enumerate() {
        for block in 0..qsa::attended_blocks(position) {
            every[row * mask_stride + block / 32] |= 1 << (block % 32);
        }
    }
    let walk =
        |runs: &[StreamSeatRun], query: &MetalBuffer, shape: MaskedAttentionShape, mask: &[u32]| {
            let passed = StreamRows::new(runs).expect("a pass");
            let rows_buffer = upload(device, &passed.bytes());
            let mask = upload(device, &word_bytes(mask));
            let mut output = zeroed(device, passed.rows() * row_values * 4);
            masked_attention(
                device,
                &stream_kernels,
                (shape, &passed, &rows_buffer),
                (query, [&keys, &values], &table_buffer, &mask),
                &mut output,
                None,
            );
            bits(&floats(&output, passed.rows() * row_values))
        };
    assert_eq!(
        walk(
            &both,
            &query,
            shape.every_block(),
            &vec![0_u32; batch_rows * mask_stride]
        ),
        walk(&both, &query, shape, &every),
        "every attended block, its mask unread"
    );
    // the engine's rule on passes at position zero, at 2,050 and across 2,050/2,051: a pass that selects reads the
    // masks the selection writes (every block a row attends where it selects nothing, a part of them past 2,050), one
    // that does not walks every block with its mask unread; either answers the masked walk
    for (seat, first, count, selects) in [
        (1_usize, 0_usize, 1_usize, false),
        (0, 2_050, 1, false),
        (0, 2_049, 3, true),
    ] {
        let runs = [run(first, count, seat as u32, tables[seat] as u32)];
        assert_eq!(
            crate::hybrid::stream::index_scored_pass([(first, count)]),
            selects,
            "the rule over {count} rows from {first}"
        );
        let query = upload(device, &bytes(&numbers.values(count * row_values, 1.0)));
        let mut written = vec![0_u32; count * mask_stride];
        for row in 0..count {
            let position = first + row;
            let attended = qsa::attended_blocks(position);
            for block in 0..attended {
                let set =
                    !qsa::selects(position) || block + 1 == attended || numbers.next() & 1 == 1;
                if set {
                    written[row * mask_stride + block / 32] |= 1 << (block % 32);
                }
            }
        }
        let (served, bound) = if selects {
            (shape, written.clone())
        } else {
            (shape.every_block(), vec![0_u32; count * mask_stride])
        };
        assert_eq!(
            walk(&runs, &query, served, &bound),
            walk(&runs, &query, shape, &written),
            "{count} rows from {first} under the engine's rule"
        );
    }
    for (row, &(seat, position)) in rows.iter().enumerate() {
        let mask = &masks[row * mask_stride..(row + 1) * mask_stride];
        let selected: Vec<usize> = (0..=position)
            .filter(|q| mask[q / 4 / 32] >> (q / 4 % 32) & 1 == 1)
            .collect();
        let want = sparse_attention_attend(
            &config,
            &queries[row * row_values..(row + 1) * row_values],
            &gates[row * row_values..(row + 1) * row_values],
            &host[seat][0],
            &host[seat][1],
            &selected,
        );
        near(
            &format!("seat {seat}'s attention at {position}"),
            &batch[row * row_values..(row + 1) * row_values],
            &want,
            1e-5,
        );
        let alone = attend(
            &[run(position, 1, seat as u32, tables[seat] as u32)],
            row..row + 1,
            &plane,
        );
        assert_eq!(
            bits(&alone),
            bits(&batch[row * row_values..(row + 1) * row_values]),
            "seat {seat}'s row at {position} alone"
        );
    }
}

/// **The prompt's attention of a QSA layer on the matrix units** (`attention_prompt_selected`, then `sigmoid_gate_f32`):
/// one seat's last 96 prompt rows over a 2,112-position cache, from position 2,016, so the first 35 rows run as causal
/// attention (before `SELECTED_LIST_FROM`, their masks every block they attend, as the rule gives them) and the rest each
/// walk their own list; and a 200-row prompt from position 0, every row causal (four tiles, the last part filled). The
/// selected rows' masks are of three kinds in turn: the budget (the newest 512 complete blocks), about seven blocks in
/// sixteen, about one in sixteen; each with the open block. Each row against the oracle's `attend` (`f32`) within
/// 1e-3 (half queries and half weights against `f32`), its causal and its selected rows no farther from it than the walk
/// these kernels replaced (`WALK_BEFORE`: the rows' worst and mean `|d|`), and against the bitmap form (`stream_masked_attention_f16`) within
/// 1e-3; each row alone, and the rows cut in launches off every grid (at 13, at the selected rows' first, and at 13,
/// 47 and 50), their bits in the one launch. Under a mask of every block, a selected row past the list's room is NaN, and
/// a causal row (its mask unread) keeps its bits. A third case, 4 rows from position 262,143 under the budget's masks,
/// crosses block 65,536: the kernel's list holds a block's number in 32 bits (the review of 2026-12-14: a 16-bit list
/// wrapped the open block to the sequence's start past 262,144 positions); its rows are bound by the oracle and the
/// bitmap (the walk before never ran there).
#[test]
#[ignore = "runs on the Metal device"]
fn the_selected_prompt_attention_answers_the_oracle_the_bitmap_and_a_row_its_own_bits() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let stream_kernels = compile(&opened);
    let unbound = [(f32::INFINITY, f64::INFINITY); 2];
    for (length, prompt, seed, bounds, budget_only) in [
        (
            2_112_usize,
            96_usize,
            0x5eed_0403_u64,
            WALK_BEFORE[0],
            false,
        ),
        (200, 200, 0x5eed_0404, WALK_BEFORE[1], false),
        (262_147, 4, 0x5eed_0405, unbound, true),
    ] {
        selected_prompt_attention_case(
            &opened,
            &stream_kernels,
            (length, prompt, seed),
            bounds,
            budget_only,
        );
    }
}

/// **The distances to the oracle the walk these kernels replaced answered on the same inputs** (`1aa6c0b80`'s
/// `attention_prompt_shallow_paged`, which ran every row before 4,096 under its mask in chunks of 64 positions, each
/// chunk's probabilities in half; M5 Max, 2026-12-13): of each case of
/// `the_selected_prompt_attention_answers_the_oracle_the_bitmap_and_a_row_its_own_bits`, for its causal rows and its
/// selected rows, the largest of the rows' worst `|d|` and the mean of the rows' mean `|d|`. The kernels are bound by
/// them, never less accurate than the walk they replaced: the half probabilities of a step of 32 keys alone gave the
/// causal rows of the first case a worst of 2.42e-5 (more than 2.23e-5), so both kernels feed the probabilities as their
/// half and its remainder (1.45e-5 and 5.64e-5 there, 2.23e-4 for the second case's rows).
const WALK_BEFORE: [[(f32, f64); 2]; 2] = [
    [(2.229e-5, 2.897e-6), (8.592e-5, 5.442e-6)],
    [(4.589e-4, 1.475e-5), (0.0, 0.0)],
];

#[allow(clippy::too_many_lines)]
fn selected_prompt_attention_case(
    opened: &Opened,
    stream_kernels: &StreamKernels,
    (length, prompt, seed): (usize, usize, u64),
    bounds: [(f32, f64); 2],
    budget_only: bool,
) {
    let device = &opened.device;
    let config = fixture();
    let (heads, kv_heads, width) = (config.query_heads, config.kv_heads, config.head_dim);
    let kv_width = kv_heads * width;
    let row_values = heads * width;
    let history = length - prompt;
    let mut numbers = Numbers(seed);
    let pool_blocks = length.div_ceil(POOL);
    let table: Vec<u32> = (0..pool_blocks)
        .map(|i| (i * 7 % pool_blocks) as u32)
        .collect();
    let mut cache = [
        vec![0_u16; pool_blocks * POOL * kv_width],
        vec![0_u16; pool_blocks * POOL * kv_width],
    ];
    let mut host = [Vec::new(), Vec::new()];
    for (part, values) in host.iter_mut().enumerate() {
        for position in 0..length {
            let row = (table[position / POOL] as usize) * POOL + position % POOL;
            for element in 0..kv_width {
                let value = ((numbers.next() % 1025) as f32 - 512.0) / 256.0;
                cache[part][row * kv_width + element] = half_of(value);
                values.push(value);
            }
        }
    }
    let cache_bytes =
        |part: &[u16]| -> Vec<u8> { part.iter().flat_map(|half| half.to_le_bytes()).collect() };
    let keys = upload(device, &cache_bytes(&cache[0]));
    let values = upload(device, &cache_bytes(&cache[1]));
    let table_buffer = upload(device, &word_bytes(&table));
    let paging = crate::shape::KvPaging::new(kv_width as u32, POOL as u32, pool_blocks as u32)
        .expect("a paging");
    let mask_stride = qsa::mask_words(qsa::attended_blocks(length - 1));
    let queries = numbers.values(prompt * row_values, 1.0);
    let gates = numbers.values(prompt * row_values, 3.0);
    let mut masks = vec![0_u32; prompt * mask_stride];
    for row in 0..prompt {
        let attended = qsa::attended_blocks(history + row);
        let selected = history + row >= crate::kernels::SELECTED_LIST_FROM as usize;
        let complete = qsa::visible_blocks(history + row);
        for block in 0..attended {
            let set = !selected
                || block + 1 == attended
                || match if budget_only { 0 } else { row % 3 } {
                    0 => block + qsa::BUDGET_BLOCKS >= complete,
                    1 => numbers.next() % 16 < 7,
                    _ => numbers.next().is_multiple_of(16),
                };
            if set {
                masks[row * mask_stride + block / 32] |= 1 << (block % 32);
            }
        }
    }
    let gated = |output: &mut MetalBuffer, span: std::ops::Range<usize>| -> Vec<f32> {
        let count = span.len();
        let gate = upload(
            device,
            &bytes(&gates[span.start * row_values..span.end * row_values]),
        );
        let gate_shape =
            GateShape::new(count as u32, row_values as u32, row_values as u32).expect("a gate");
        device
            .run(&[opened
                .kernels
                .sigmoid_gate_f32(gate_shape, &gate, &mut *output)
                .expect("a gate")])
            .expect("ran");
        floats(output, count * row_values)
    };
    // a span's rows in the launches the engine gives them: the causal ones, then the selected ones
    let selected_under = |masks: &[u32], span: std::ops::Range<usize>| -> Vec<f32> {
        let count = span.len();
        let query = upload(
            device,
            &bytes(&queries[span.start * row_values..span.end * row_values]),
        );
        let mut output = zeroed(device, count * row_values * 4);
        let causal = crate::kernels::causal_prompt_rows((history + span.start) as u32, count as u32)
            as usize;
        for (from, rows) in [(0, causal), (causal, count - causal)] {
            if rows == 0 {
                continue;
            }
            let first = span.start + from;
            let shape = crate::shape::AttentionShape::new(
                heads as u32,
                kv_heads as u32,
                width as u32,
                rows as u32,
                (history + first) as u32,
                1.0 / (width as f32).sqrt(),
            )
            .expect("a shape");
            let mask = upload(
                device,
                &word_bytes(&masks[first * mask_stride..(first + rows) * mask_stride]),
            );
            let values_at = from * row_values * 4;
            device
                .run(&[opened
                    .kernels
                    .attention_prompt_selected(
                        shape,
                        paging,
                        (
                            MetalView::new(&query, values_at, rows * row_values * 4)
                                .expect("a view"),
                            &table_buffer,
                            &mask,
                        ),
                        (&keys, &values),
                        MetalViewMut::new(&mut output, values_at, rows * row_values * 4)
                            .expect("a view"),
                        mask_stride,
                    )
                    .expect("an attention")])
                .expect("ran");
        }
        gated(&mut output, span)
    };
    let selected = |span: std::ops::Range<usize>| selected_under(&masks, span);
    let bitmap = {
        let shape =
            MaskedAttentionShape::new(heads, kv_heads, width, mask_stride).expect("a shape");
        let passed = StreamRows::new(&[run(history, prompt, 0, 0)]).expect("a pass");
        let rows_buffer = upload(device, &passed.bytes());
        let query = upload(device, &bytes(&queries));
        let mask = upload(device, &word_bytes(&masks));
        let mut output = zeroed(device, prompt * row_values * 4);
        masked_attention(
            device,
            stream_kernels,
            (shape, &passed, &rows_buffer),
            (&query, [&keys, &values], &table_buffer, &mask),
            &mut output,
            None,
        );
        gated(&mut output, 0..prompt)
    };
    let batch = selected(0..prompt);
    // the same launch again: a destination tensor rescaled in a branch once gave a row twice its value in some launches
    for again in 0..4 {
        assert_eq!(
            bits(&selected(0..prompt)),
            bits(&batch),
            "the launch from {history} again ({again})"
        );
    }
    let causal_rows = crate::kernels::causal_prompt_rows(history as u32, prompt as u32) as usize;
    for cuts in [vec![13], vec![causal_rows], vec![13, 47, 50]] {
        let mut edges = vec![0];
        edges.extend(cuts.iter().filter(|&&cut| cut > 0 && cut < prompt));
        edges.push(prompt);
        let pieces: Vec<f32> = edges
            .windows(2)
            .flat_map(|edge| selected(edge[0]..edge[1]))
            .collect();
        assert_eq!(
            bits(&pieces),
            bits(&batch),
            "the rows cut in launches at {cuts:?}"
        );
    }
    let (mut worst_oracle, mut worst_bitmap) = (0.0_f32, 0.0_f32);
    // of the causal rows and the selected rows: the largest of the rows' worst |d|, the sum of their mean |d|, the rows
    let mut kinds = [(0.0_f32, 0.0_f64, 0_usize); 2];
    for row in 0..prompt {
        let position = history + row;
        let mask = &masks[row * mask_stride..(row + 1) * mask_stride];
        let chosen: Vec<usize> = (0..=position)
            .filter(|q| mask[q / 4 / 32] >> (q / 4 % 32) & 1 == 1)
            .collect();
        let want = sparse_attention_attend(
            &config,
            &queries[row * row_values..(row + 1) * row_values],
            &gates[row * row_values..(row + 1) * row_values],
            &host[0],
            &host[1],
            &chosen,
        );
        let got = &batch[row * row_values..(row + 1) * row_values];
        let against_bitmap = &bitmap[row * row_values..(row + 1) * row_values];
        let (mut row_worst, mut row_sum) = (0.0_f32, 0.0_f64);
        for ((g, w), b) in got.iter().zip(&want).zip(against_bitmap) {
            row_worst = row_worst.max((g - w).abs());
            row_sum += f64::from((g - w).abs());
            worst_bitmap = worst_bitmap.max((g - b).abs());
        }
        worst_oracle = worst_oracle.max(row_worst);
        let kind = &mut kinds[usize::from(position >= crate::kernels::SELECTED_LIST_FROM as usize)];
        kind.0 = kind.0.max(row_worst);
        kind.1 += row_sum / row_values as f64;
        kind.2 += 1;
        near(&format!("the row at {position}"), got, &want, 1e-3);
        near(
            &format!("the row at {position} against the bitmap"),
            got,
            against_bitmap,
            1e-3,
        );
        let alone = selected(row..row + 1);
        assert_eq!(bits(&alone), bits(got), "the row at {position} alone");
    }
    eprintln!(
        "the QSA prompt attention from {history}: the worst distance {worst_oracle:e} to the oracle, {worst_bitmap:e} to the bitmap"
    );
    for ((name, (worst, sum, rows)), (worst_before, mean_before)) in
        ["causal", "selected"].iter().zip(kinds).zip(bounds)
    {
        if rows == 0 {
            continue;
        }
        let mean = sum / rows as f64;
        eprintln!(
            "  {rows} {name} rows: worst |d| {worst:e} (the walk before {worst_before:e}), mean |d| {mean:e} ({mean_before:e})"
        );
        assert!(
            worst <= worst_before && mean <= mean_before,
            "the {name} rows from {history}: worst |d| {worst:e} and mean |d| {mean:e} past the walk before's \
             {worst_before:e} and {mean_before:e}"
        );
    }
    // a mask of every block: a selected row past the list's room is NaN, never a short walk; a causal row's mask is
    // not read
    let every = vec![u32::MAX; prompt * mask_stride];
    let poisoned = selected_under(&every, 0..prompt);
    for row in 0..prompt {
        let got = &poisoned[row * row_values..(row + 1) * row_values];
        let position = history + row;
        if position < crate::kernels::SELECTED_LIST_FROM as usize {
            assert_eq!(
                bits(got),
                bits(&batch[row * row_values..(row + 1) * row_values]),
                "the causal row at {position} under every block"
            );
        } else if qsa::attended_blocks(position) > qsa::BUDGET_BLOCKS + 1 {
            assert!(
                got.iter().all(|value| value.is_nan()),
                "the row at {position} under every block is not NaN"
            );
        } else {
            assert!(
                got.iter().all(|value| value.is_finite()),
                "the row at {position} under its every block"
            );
        }
    }
}

// ---- the n-gram layer ----

/// The n-gram layer's weights at the fixture's shape.
struct NgramWeights {
    key: Vec<f32>,
    value: Vec<f32>,
    /// The stored gains `w` of `norm_key`, `norm_query` and `norm_conv`.
    norms: [Vec<f32>; 3],
    conv: Vec<f32>,
}

/// One pass of the n-gram layer over `runs`: the host's products of `embedded`, then the gate, the convolution into
/// `streams` and the histories. Answers the streams after.
#[allow(clippy::too_many_arguments)]
fn ngram_pass(
    opened: &Opened,
    kernels: &StreamKernels,
    config: &Qwen4ExpConfig,
    weights: &NgramWeights,
    history: &mut MetalBuffer,
    runs: &[StreamSeatRun],
    streams: &[f32],
    embedded: &[f32],
) -> Vec<f32> {
    let device = &opened.device;
    let rows = StreamRows::new(runs).expect("a pass");
    let count = rows.rows();
    let shape = NgramShape::new(
        config.hidden,
        config.branches,
        config.ple_conv_kernel,
        config.ngram_size,
        config.epsilon,
    )
    .expect("a layer");
    let width = shape.width();
    let rows_buffer = upload(device, &rows.bytes());
    let keys = upload(
        device,
        &bytes(&product(&weights.key, config.ple_dim, embedded)),
    );
    let values = upload(
        device,
        &bytes(&product(&weights.value, config.ple_dim, embedded)),
    );
    let gains: Vec<MetalBuffer> = weights
        .norms
        .iter()
        .map(|norm| {
            upload(
                device,
                &bytes(&norm.iter().map(|w| 1.0 + w).collect::<Vec<f32>>()),
            )
        })
        .collect();
    let conv = upload(device, &bytes(&weights.conv));
    let mut stream = upload(device, &bytes(streams));
    let mut gated = zeroed(device, count * width * 4);
    let mut normed = zeroed(device, count * width * 4);
    device
        .run(&[kernels
            .ngram_gate(
                shape,
                &rows,
                &stream,
                &keys,
                &values,
                [&gains[0], &gains[1], &gains[2]],
                &mut gated,
                &mut normed,
            )
            .expect("a gate")])
        .expect("ran");
    device
        .run(&[kernels
            .ngram_conv(
                shape,
                &rows,
                &rows_buffer,
                &normed,
                &gated,
                &*history,
                &conv,
                &mut stream,
            )
            .expect("a convolution")])
        .expect("ran");
    device
        .run(&[kernels
            .ngram_keep(shape, &rows, &rows_buffer, &normed, history)
            .expect("the histories")])
        .expect("ran");
    floats(&stream, count * width)
}

/// **The n-gram layer** (gate, convolution over the dilated history, the stream's addition) against the oracle's
/// `Ple::mix` row after row for two seats cut in two passes (the second reading the first's rows from the histories),
/// and every row stepped alone its bits in the batch.
#[test]
#[ignore = "runs on the Metal device"]
fn the_ngram_layer_answers_the_oracle_and_a_row_its_own_bits() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let kernels = compile(&opened);
    let config = fixture();
    let width = config.stream_width();
    let ple = config.ple_dim;
    let taps = config.ple_conv_kernel;
    let mut numbers = Numbers(0x5eed_0403);
    let weights = NgramWeights {
        key: numbers.values(width * ple, 0.1),
        value: numbers.values(config.hidden * ple, 0.1),
        norms: [
            numbers.values(width, 0.2),
            numbers.values(width, 0.2),
            numbers.values(width, 0.2),
        ],
        conv: numbers.values(width * taps, 0.5),
    };
    let lengths = [14_usize, 7];
    let cuts = [6_usize, 3];
    let streams: Vec<Vec<f32>> = lengths
        .iter()
        .map(|length| numbers.values(length * width, 1.5))
        .collect();
    let embedded: Vec<Vec<f32>> = lengths
        .iter()
        .map(|length| numbers.values(length * ple, 1.0))
        .collect();
    // the oracle, a row at a time
    let want: Vec<Vec<f32>> = (0..2)
        .map(|seat| {
            let mut history = Vec::new();
            (0..lengths[seat])
                .flat_map(|position| {
                    let stream = &streams[seat][position * width..(position + 1) * width];
                    let added = ngram_layer(
                        &config,
                        &weights.key,
                        &weights.value,
                        [&weights.norms[0], &weights.norms[1], &weights.norms[2]],
                        &weights.conv,
                        &mut history,
                        &embedded[seat][position * ple..(position + 1) * ple],
                        stream,
                    );
                    stream
                        .iter()
                        .zip(added)
                        .map(|(value, added)| value + added)
                        .collect::<Vec<f32>>()
                })
                .collect()
        })
        .collect();
    let shape = NgramShape::new(
        config.hidden,
        config.branches,
        taps,
        config.ngram_size,
        1e-6,
    )
    .expect("a layer");
    let span =
        |values: &[f32], per: usize, from: usize, to: usize| values[from * per..to * per].to_vec();
    // the batch: both seats' heads, then both tails
    let mut history = zeroed(device, 2 * shape.history_stride() * 4);
    let mut batch: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    for (from, to) in [([0, 0], cuts), (cuts, lengths)] {
        let runs: Vec<StreamSeatRun> = (0..2)
            .map(|seat| run(from[seat], to[seat] - from[seat], seat as u32, 0))
            .collect();
        let stream_rows: Vec<f32> = (0..2)
            .flat_map(|seat| span(&streams[seat], width, from[seat], to[seat]))
            .collect();
        let embedded_rows: Vec<f32> = (0..2)
            .flat_map(|seat| span(&embedded[seat], ple, from[seat], to[seat]))
            .collect();
        let out = ngram_pass(
            &opened,
            &kernels,
            &config,
            &weights,
            &mut history,
            &runs,
            &stream_rows,
            &embedded_rows,
        );
        let first = (to[0] - from[0]) * width;
        batch[0].extend_from_slice(&out[..first]);
        batch[1].extend_from_slice(&out[first..]);
    }
    // each row alone, seat by seat
    let mut history = zeroed(device, 2 * shape.history_stride() * 4);
    for seat in 0..2 {
        near(
            &format!("seat {seat}'s streams"),
            &batch[seat],
            &want[seat],
            1e-5,
        );
        for position in 0..lengths[seat] {
            let alone = ngram_pass(
                &opened,
                &kernels,
                &config,
                &weights,
                &mut history,
                &[run(position, 1, seat as u32, 0)],
                &span(&streams[seat], width, position, position + 1),
                &span(&embedded[seat], ple, position, position + 1),
            );
            assert_eq!(
                bits(&alone),
                bits(&batch[seat][position * width..(position + 1) * width]),
                "seat {seat}'s row at {position} alone"
            );
        }
    }
}

/// **The selected attention's device time at 1K and after 32K** (diagnostic, never a gate): one decode row of Qwen4's
/// shape (16 query heads over 2 key heads of 256) over a dealt pool: at position 1,024 over every block it attends (a
/// row that selects nothing, `every_block`), and at 32,768 over 512 random blocks and the open block. 32 attentions a
/// command buffer, then their 32 combines where a row has several splits; prints the median of 32 runs a
/// dispatch pair (1K twice, the first warming the device) and a digest of the outputs' bits, which a schedule change must keep.
#[test]
#[ignore = "runs on the Metal device; a diagnostic rate"]
fn the_masked_attention_rates() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let stream_kernels = compile(&opened);
    let (heads, kv_heads, width) = (16_usize, 2_usize, 256_usize);
    for (position, every) in [(1_024_usize, true), (32_768, false), (1_024, true)] {
        let pool_blocks = position / POOL + 1;
        let kv_width = kv_heads * width;
        let mut numbers = Numbers(0x5eed_0777);
        let table: Vec<u32> = (0..pool_blocks)
            .map(|i| ((i * 7) % pool_blocks) as u32)
            .collect();
        let cache: Vec<u8> = (0..pool_blocks * POOL * kv_width)
            .flat_map(|_| half_of(((numbers.next() % 1025) as f32 - 512.0) / 256.0).to_le_bytes())
            .collect();
        let keys = upload(device, &cache);
        let values = upload(device, &cache);
        let table_buffer = upload(device, &word_bytes(&table));
        let attended = qsa::attended_blocks(position);
        let mask_stride = qsa::mask_words(attended);
        let mut mask = vec![0_u32; mask_stride];
        let mut chosen = 0;
        while !every && chosen < 512 {
            let block = (numbers.next() as usize) % (attended - 1);
            if mask[block / 32] >> (block % 32) & 1 == 0 {
                mask[block / 32] |= 1 << (block % 32);
                chosen += 1;
            }
        }
        mask[(attended - 1) / 32] |= 1 << ((attended - 1) % 32);
        let mut shape =
            MaskedAttentionShape::new(heads, kv_heads, width, mask_stride).expect("a shape");
        if every {
            shape = shape.every_block();
        }
        let splits = shape.most_splits().min(attended.div_ceil(64)).max(1);
        let passed = StreamRows::new(&[run(position, 1, 0, 0)]).expect("a pass");
        let rows_buffer = upload(device, &passed.bytes());
        let query = upload(device, &bytes(&numbers.values(heads * width, 1.0)));
        let mask_buffer = upload(device, &word_bytes(&mask));
        let copies = 32;
        let mut outputs: Vec<MetalBuffer> = (0..copies)
            .map(|_| zeroed(device, heads * width * 4))
            .collect();
        let mut partials: Vec<MetalBuffer> = (0..copies)
            .map(|_| zeroed(device, shape.partial_bytes(1).max(4)))
            .collect();
        let mut times = Vec::new();
        for round in 0..40 {
            let dispatches: Vec<_> = outputs
                .iter_mut()
                .zip(partials.iter_mut())
                .map(|(output, part)| {
                    stream_kernels
                        .masked_attention(
                            shape,
                            &passed,
                            &rows_buffer,
                            &query,
                            [&keys, &values],
                            &table_buffer,
                            &mask_buffer,
                            (output, part),
                            &query,
                        )
                        .expect("an attention")
                })
                .collect();
            let mut seconds = device.run(&dispatches).expect("ran").gpu_seconds;
            if splits > 1 {
                let dispatches: Vec<_> = outputs
                    .iter_mut()
                    .zip(partials.iter())
                    .map(|(output, part)| {
                        stream_kernels
                            .masked_combine(shape, &passed, &rows_buffer, part, output, &query)
                            .expect("a combine")
                    })
                    .collect();
                seconds += device.run(&dispatches).expect("ran").gpu_seconds;
            }
            if round >= 8 {
                times.push(seconds * 1e6 / copies as f64);
            }
        }
        times.sort_by(f64::total_cmp);
        let digest = bits(&floats(&outputs[0], heads * width))
            .iter()
            .fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
            });
        eprintln!(
            "MASKEDRATE attention at {position} ({splits} splits{}): {:.1} us a dispatch pair, median of {}, digest {digest:016x} (diagnostic)",
            if every { ", every block" } else { "" },
            times[times.len() / 2],
            times.len()
        );
    }
}

/// **The QSA prompt attention at Qwen4-35B-A3B's shape, timed** (`attention_prompt_selected`): sixteen query heads over
/// two key heads of 256; the 2,051 causal rows from position 0 (every row before `SELECTED_LIST_FROM`, its mask every
/// block it attends), 1,024 selected rows from 7,168 (an 8K prompt's depth) and 512 from 30,208 (a 32K prompt's last
/// pass), each walking its own list. A selected row's mask is one shared draw of the budget's 512 complete blocks and
/// the block it stands in while that is incomplete, so neighbouring rows read the same cache rows as a served prompt's
/// mostly do. Prints the best of sixty launches and a digest of the output, the bits a schedule change must keep. A
/// diagnostic, not a check.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn selected_prompt_attention_walk_speed() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let (heads, kv_heads, width) = (16_usize, 2_usize, 256_usize);
    let kv_width = kv_heads * width;
    let row_values = heads * width;
    for (history, prompt) in [(0_usize, 2_051_usize), (7_168, 1_024), (30_208, 512)] {
        let length = history + prompt;
        let mut numbers = Numbers(0x5eed_0d1e);
        let pool_blocks = length.div_ceil(POOL);
        let table: Vec<u32> = (0..pool_blocks)
            .map(|i| (i * 7 % pool_blocks) as u32)
            .collect();
        let cache: Vec<Vec<u8>> = (0..2)
            .map(|_| {
                (0..pool_blocks * POOL * kv_width)
                    .flat_map(|_| {
                        half_of(((numbers.next() % 1025) as f32 - 512.0) / 256.0).to_le_bytes()
                    })
                    .collect()
            })
            .collect();
        let keys = upload(device, &cache[0]);
        let values = upload(device, &cache[1]);
        let table_buffer = upload(device, &word_bytes(&table));
        let paging = crate::shape::KvPaging::new(kv_width as u32, POOL as u32, pool_blocks as u32)
            .expect("a paging");
        let mask_stride = qsa::mask_words(qsa::attended_blocks(length - 1));
        // one draw of the budget's blocks among the first row's complete ones, every row's own open block beside it
        let complete = qsa::visible_blocks(history);
        let mut chosen: Vec<usize> = (0..complete).collect();
        let budget = qsa::BUDGET_BLOCKS.min(complete);
        for i in 0..budget {
            let j = i + (numbers.next() as usize) % (complete - i);
            chosen.swap(i, j);
        }
        chosen.truncate(budget);
        let mut masks = vec![0_u32; prompt * mask_stride];
        for row in 0..prompt {
            // the block the row stands in, only while it is incomplete (a complete one would be a 513th of the budget)
            let position = history + row;
            if !qsa::selects(position) {
                // a row that sees no more complete blocks than the budget takes every block it attends
                for block in 0..qsa::attended_blocks(position) {
                    masks[row * mask_stride + block / 32] |= 1 << (block % 32);
                }
                continue;
            }
            let open_block = (qsa::attended_blocks(position) > qsa::visible_blocks(position))
                .then(|| qsa::attended_blocks(position) - 1);
            for &block in chosen.iter().chain(open_block.iter()) {
                masks[row * mask_stride + block / 32] |= 1 << (block % 32);
            }
        }
        let query = upload(device, &bytes(&numbers.values(prompt * row_values, 1.0)));
        let mask = upload(device, &word_bytes(&masks));
        let shape = crate::shape::AttentionShape::new(
            heads as u32,
            kv_heads as u32,
            width as u32,
            prompt as u32,
            history as u32,
            1.0 / (width as f32).sqrt(),
        )
        .expect("a shape");
        let mut output = zeroed(device, prompt * row_values * 4);
        let mut best = f64::MAX;
        for _ in 0..60 {
            let report = device
                .run(&[opened
                    .kernels
                    .attention_prompt_selected(
                        shape,
                        paging,
                        (&query, &table_buffer, &mask),
                        (&keys, &values),
                        &mut output,
                        mask_stride,
                    )
                    .expect("an attention")])
                .expect("ran");
            best = best.min(report.gpu_seconds);
        }
        let digest = bits(&floats(&output, prompt * row_values))
            .iter()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, word| {
                (hash ^ u64::from(*word)).wrapping_mul(0x0000_0100_0000_01b3)
            });
        eprintln!(
            "SELECTED rows={prompt} from={history}: {:.1} us, fnv={digest:016x}",
            best * 1e6
        );
    }
}

/// **The attention over heads of 256 is the kernel of any width, word for word**: at position zero, inside a block, where a row walks one
/// split and where it walks two, over every block with the mask unread and under random masks, gated and ungated. Mutation: let the wide walk take a
/// position past the row's own, or its columns in another order, and this fails.
#[test]
#[ignore = "runs on the Metal device"]
fn the_attention_over_heads_of_256_is_the_any_width_kernels_words() {
    let opened = match open() {
        Some(opened) => opened,
        None => return,
    };
    let device = &opened.device;
    let stream_kernels = compile(&opened);
    let (heads, kv_heads, width) = (16_usize, 2_usize, 256_usize);
    let (kv_width, row_values) = (kv_heads * width, heads * width);
    let mut numbers = Numbers(0x5eed_2256);
    for (first, count, every) in [
        (0_usize, 1_usize, true),
        (3, 6, true),
        (250, 6, true),
        (1_021, 6, true),
        (2_600, 6, false),
    ] {
        let pool_blocks = (first + count) / POOL + 1;
        let table: Vec<u32> = (0..pool_blocks).rev().map(|block| block as u32).collect();
        let cache: Vec<u8> = (0..pool_blocks * POOL * kv_width)
            .flat_map(|_| half_of(((numbers.next() % 1025) as f32 - 512.0) / 256.0).to_le_bytes())
            .collect();
        let (keys, values) = (upload(device, &cache), upload(device, &cache[..]));
        let table = upload(device, &word_bytes(&table));
        let mask_stride = qsa::mask_words(qsa::attended_blocks(first + count - 1));
        let mut mask = vec![0_u32; count * mask_stride];
        for row in 0..count {
            let attended = qsa::attended_blocks(first + row);
            for block in 0..attended {
                if block + 1 == attended || numbers.next() & 1 == 1 {
                    mask[row * mask_stride + block / 32] |= 1 << (block % 32);
                }
            }
        }
        let mask = upload(device, &word_bytes(&mask));
        let passed = StreamRows::new(&[run(first, count, 0, 0)]).expect("a pass");
        let rows_buffer = upload(device, &passed.bytes());
        let query = upload(device, &bytes(&numbers.values(count * row_values, 1.0)));
        let gate = upload(device, &bytes(&numbers.values(count * row_values, 3.0)));
        let mut shape =
            MaskedAttentionShape::new(heads, kv_heads, width, mask_stride).expect("a shape");
        if every {
            shape = shape.every_block();
        }
        for gated in [false, true] {
            let shape = if gated {
                shape.gated(width).expect("a gated shape")
            } else {
                shape
            };
            let answers = [false, true].map(|any| {
                crate::stream_kernels::ANY_WIDTH.with(|asked| asked.set(any));
                let mut output = zeroed(device, count * row_values * 4);
                masked_attention(
                    device,
                    &stream_kernels,
                    (shape, &passed, &rows_buffer),
                    (&query, [&keys, &values], &table, &mask),
                    &mut output,
                    gated.then(|| MetalView::new(&gate, 0, gate.byte_len()).expect("the gates")),
                );
                bits(&floats(&output, count * row_values))
            });
            crate::stream_kernels::ANY_WIDTH.with(|asked| asked.set(false));
            assert_eq!(
                answers[0], answers[1],
                "{count} rows from {first}, gated {gated}"
            );
            assert!(
                answers[0]
                    .iter()
                    .all(|word| f32::from_bits(*word).is_finite()),
                "{count} rows from {first}: finite rows"
            );
        }
    }
}
