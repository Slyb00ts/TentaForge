// =============================================================================
// File: sparse_tests.rs
// Description: The definitions of NemoChonk's sparse attention, which its card programs and the host's rows are held to, and the host's rows against them. No card is opened.
// Example: cargo test -p tenta-backend-amd --features amd --lib kernels::nemochonk::sparse_tests
// =============================================================================

use super::block::{SCORE_BYTES, UNIT_ROWS, chosen_at_once};
use super::host::{Attended, QueryNorm, fold_row, turned_row};
use super::plan_tests::{Noise, same};
use super::price::index_room;
use super::sparse::{
    Choice, HEADS, INDEX_WORDS, LIST_BYTES, LedPlanes, Listed, ListedAttention,
    NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, NANO_INDEX_HEADS, NANO_MATCHED_ROWS, NANO_SUM_RUN,
    PAIR_PARTS, SCORED_POSITIONS, SeatsSeen, Sought, listed_at, scored_words,
};
use super::{BLOCK_ROWS, QUERY_WORDS, STREAM_WORDS, WINDOW};
use std::f32::consts::LOG2_E;
use std::sync::LazyLock;
use tenta_tensor_parallel::nemochonk::{selected_positions, selected_rows};

/// Columns of a head of the attention.
pub(super) const COLUMNS: usize = 256;

/// The number of an E4M3 code that is one.
fn e4m3_value(code: u8) -> f32 {
    static VALUES: LazyLock<[f32; 256]> = LazyLock::new(|| {
        std::array::from_fn(|code| {
            let (power, part) = (code as i32 >> 3 & 15, (code & 7) as f32);
            let size = match power {
                0 => part * 2f32.powi(-9),
                _ => (8. + part) * 2f32.powi(power - 10),
            };
            if code & 0x80 == 0 { size } else { -size }
        })
    });
    VALUES[usize::from(code)]
}

/// Numbers of many sizes.
pub(super) fn wide(noise: &mut Noise, words: usize) -> Vec<f32> {
    let rows = noise.row(words, 1.);
    rows.into_iter()
        .map(|x| x * 2_f32.powi((noise.next() % 9) as i32 - 6))
        .collect()
}

/// E4M3 codes that are numbers.
pub(super) fn codes(noise: &mut Noise, count: usize) -> Vec<u8> {
    (0..count)
        .map(|_| {
            let code = noise.next() as u8;
            if code & 0x7f == 0x7f { code - 1 } else { code }
        })
        .collect()
}

fn tree<T: Copy + std::ops::Add<Output = T>>(mut lanes: [T; 32]) -> T {
    for step in [16, 8, 4, 2, 1] {
        lanes = std::array::from_fn(|lane| lanes[lane] + lanes[lane ^ step]);
    }
    lanes[0]
}

/// The definition of `NanoSparseNorm`.
pub(super) fn normed(x: &[f32], gain: &[f32], bias: &[f32]) -> Vec<f32> {
    let share = 1. / x.len() as f64;
    let mut lanes = [0f64; 32];
    for (i, &x) in x.iter().enumerate() {
        lanes[i % 32] += f64::from(x);
    }
    let mean = tree(lanes) * share;
    let mut lanes = [0f64; 32];
    for (i, &x) in x.iter().enumerate() {
        let far = f64::from(x) - mean;
        lanes[i % 32] = far.mul_add(far, lanes[i % 32]);
    }
    let scale = 1. / ((tree(lanes) * share + 1e-6) as f32).sqrt();
    let rows = x.iter().zip(gain).zip(bias);
    rows.map(|((&x, gain), &bias)| (((f64::from(x) - mean) as f32) * scale).mul_add(*gain, bias))
        .collect()
}

/// The definition of `NanoSparseTurn`: `[heads][columns]` as `[columns][heads]`.
pub(super) fn turned(row: &[f32], heads: usize) -> Vec<f32> {
    let columns = row.len() / heads;
    let place = |i: usize| row[i % heads * columns + i / heads];
    (0..row.len()).map(place).collect()
}

fn chain(query: &[f32], codes: &[u8]) -> f32 {
    let values = query.iter().zip(codes);
    values.fold(0., |sum, (q, &code)| q.mul_add(e4m3_value(code), sum))
}

/// One over the root of 512, by which a dot of the index is scaled.
const INDEX_SCALE: f32 = f32::from_bits(0x3d35_04f3);
/// The score of a position no number came out for.
pub(super) const NO_SCORE: f32 = f32::from_bits(0x7fc0_0000);

/// The definition of `NanoSparseScores`.
pub(super) fn score(query: &[f32], weights: &[f32], key: &[u8]) -> f32 {
    let mut score = 0f32;
    for (query, weight) in query.chunks(NANO_INDEX_COLUMNS).zip(weights) {
        let dot = chain(query, key);
        if !dot.is_finite() {
            return NO_SCORE;
        }
        score = dot.max(0.).mul_add(INDEX_SCALE * weight, score);
    }
    if score.is_finite() {
        score + 0.
    } else {
        NO_SCORE
    }
}

/// The definition of `NanoSparseSeek`: the codes of a row's query, and the factors of its heads' dots.
pub(super) fn sought(query: &[f32], weights: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let heads = query.chunks(NANO_INDEX_COLUMNS).zip(weights);
    let heads = heads.map(|(head, weight)| {
        if !weight.is_finite() || head.iter().any(|q| !q.is_finite()) {
            return (vec![0; NANO_INDEX_COLUMNS], NO_SCORE);
        }
        let peak = head.iter().fold(0f32, |a, q| a.max(q.abs()));
        // the power of two that brings the peak into [128, 256)
        let power = if peak == 0. {
            0
        } else {
            let (mut peak, mut power) = (f64::from(peak), 0);
            while peak < 128. {
                (peak, power) = (peak * 2., power + 1);
            }
            while peak >= 256. {
                (peak, power) = (peak / 2., power - 1);
            }
            power
        };
        let mut row = [0f32; 640];
        for (to, &q) in row.iter_mut().zip(head) {
            *to = (f64::from(q) * 2f64.powi(power)) as f32;
        }
        let codes = tenta_numerics::nano_cache::target_row(&row).unwrap();
        let factor =
            f64::from(INDEX_SCALE * weight) * 2f64.powi(if peak == 0. { -8 } else { -power });
        (codes[..NANO_INDEX_COLUMNS].to_vec(), factor as f32)
    });
    let (codes, factors) = heads.unzip::<_, _, Vec<_>, Vec<_>>();
    (codes.concat(), factors)
}

/// The score of `NanoSparseMatch` over exact dots, and how far the one of a card may lie from it: the rounding of the matrix
/// unit's sums is the card's own, at most two of them for each product, and that of the chain over the heads.
pub(super) fn matched(codes: &[u8], factors: &[f32], key: &[u8]) -> (f64, f64) {
    let (mut score, mut size) = (0f64, 0f64);
    for (codes, &factor) in codes.chunks(NANO_INDEX_COLUMNS).zip(factors) {
        let products = codes.iter().zip(key);
        let products = products.map(|(&q, &k)| f64::from(e4m3_value(q)) * f64::from(e4m3_value(k)));
        let (dot, all) = products.fold((0., 0.), |(dot, all), p| (dot + p, all + p.abs()));
        score += dot.max(0.) * f64::from(factor);
        size += all * f64::from(factor.abs());
    }
    (score, size * 16. * f64::from(f32::EPSILON))
}

/// The definition of `NanoSparseSelect`: each card's list.
pub(super) fn choice(scores: &[f32]) -> [Vec<u32>; 2] {
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(NANO_CHOSEN_POSITIONS);
    order.sort_unstable();
    let on = |card: usize| {
        let own = order.iter().filter(|&&at| at / 16 % 2 == card);
        own.map(|&at| (at / 32 * 16 + at % 16) as u32).collect()
    };
    [on(0), on(1)]
}

fn exp2(x: f32) -> f32 {
    const TERMS: [u32; 7] = [
        0x3931_b86a,
        0x3ab0_1a1e,
        0x3c1d_7e51,
        0x3d63_561d,
        0x3e75_fe0f,
        0x3f31_721a,
        0x3f80_0000,
    ];
    let x = x.max(-200.);
    let whole = x.round_ties_even();
    let part = x - whole;
    let terms = TERMS.map(f32::from_bits);
    let value = terms[1..]
        .iter()
        .fold(terms[0], |sum, term| sum.mul_add(part, *term));
    (f64::from(value) * 2f64.powi(whole as i32)) as f32
}

/// The definition of `NanoSparseDots` for one head: its dots with the listed keys, [`COLUMNS`] codes each.
pub(super) fn dots<'a>(query: &[f32], keys: impl Iterator<Item = &'a [u8]>) -> Vec<f32> {
    keys.map(|key| chain(query, key) * 0.0625).collect()
}

/// The definition of `NanoSparseShares` for one head: the weights of its dots, then its peak and its mass.
pub(super) fn shares(dots: &[f32]) -> (Vec<f32>, [f32; 2]) {
    let peak = dots.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let shares = dots.iter().map(|dot| exp2((dot - peak) * LOG2_E));
    let shares = shares.collect::<Vec<_>>();
    let mut lanes = [0f32; 32];
    for (i, share) in shares.iter().enumerate() {
        lanes[i % 32] += share;
    }
    (shares, [peak, tree(lanes)])
}

/// One run of the definition of `NanoSparseSums` for one head: the weighted sum of at most [`NANO_SUM_RUN`] listed values.
pub(super) fn run_sum<'a>(shares: &[f32], values: impl Iterator<Item = &'a [u8]>) -> Vec<f32> {
    let mut run = vec![0f32; COLUMNS];
    for (codes, share) in values.zip(shares) {
        for (sum, &code) in run.iter_mut().zip(codes) {
            *sum = share.mul_add(e4m3_value(code), *sum);
        }
    }
    run
}

fn listed<'a>(plane: &'a [u8], list: &'a [u32]) -> impl Iterator<Item = &'a [u8]> {
    list.iter()
        .map(|&at| &plane[at as usize * COLUMNS..][..COLUMNS])
}

/// A value the matrix unit has rounded beside the exact one: how far it may lie from it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Within {
    pub(super) exact: f64,
    pub(super) bound: f64,
}

impl Within {
    pub(super) fn holds(self, card: f32) -> bool {
        let card = f64::from(card);
        card == self.exact || (card - self.exact).abs() <= self.bound
    }
}

/// The nearest BF16 value, the larger one of two that are as near.
pub(super) fn bf16(value: f32) -> f32 {
    f32::from_bits(value.to_bits().wrapping_add(0x8000) & 0xffff_0000)
}

/// What `NanoSparseWeigh` and `NanoSparseGather` leave of a row over a card's listed positions, in exact numbers over the BF16
/// query, and how far those of a card may lie from them: a head's sums, its peak and its mass. The rounding of the unit's
/// sums is the card's own, at most two of them for each product, and that of a weight is half of the last of BF16's eight places.
pub(super) fn weighed(
    query: &[f32],
    keys: &[u8],
    values: &[u8],
    list: &[u32],
) -> (Vec<Within>, Vec<Within>) {
    let last = f64::from(f32::EPSILON);
    let (mut sums, mut marks) = (Vec::new(), Vec::new());
    for query in query.chunks(COLUMNS) {
        let dots = listed(keys, list).map(|key| {
            let products = query.iter().zip(key);
            let products =
                products.map(|(&q, &k)| f64::from(bf16(q)) * f64::from(e4m3_value(k)) / 16.);
            products.fold((0., 0.), |(dot, all): (f64, f64), p| {
                (dot + p, all + p.abs())
            })
        });
        let dots = dots.collect::<Vec<_>>();
        let peak = { dots.iter() }.fold(f64::NEG_INFINITY, |peak, dot| peak.max(dot.0));
        let off = dots.iter().fold(0f64, |off, dot| off.max(dot.1)) * 16. * last;
        // Both a dot and the peak may lie so far away, and a difference of them is rounded twice before the power.
        let share = |dot: f64| {
            let away = (dot - peak).abs();
            let weight = (dot - peak).exp();
            (
                weight,
                weight * ((2. * off + 4. * last * (1. + away)).exp_m1()),
            )
        };
        let shares = dots.iter().map(|dot| share(dot.0)).collect::<Vec<_>>();
        let mass = shares.iter().map(|share| share.0).sum::<f64>();
        let loose = shares.iter().map(|share| share.1).sum::<f64>();
        marks.push(Within {
            exact: peak,
            bound: off,
        });
        marks.push(Within {
            exact: mass,
            bound: loose + mass * 128. * last,
        });
        let mut own = vec![
            Within {
                exact: 0.,
                bound: 0.
            };
            COLUMNS
        ];
        for (codes, (weight, loose)) in listed(values, list).zip(shares) {
            for (sum, &code) in own.iter_mut().zip(codes) {
                let value = f64::from(e4m3_value(code));
                sum.exact += weight * value;
                // A weight this small is no BF16 number any more, or is none of the card's.
                sum.bound += (loose + weight * (1. / 256. + 32. * last) + 1e-37) * value.abs();
            }
        }
        sums.extend(own);
    }
    (sums, marks)
}

/// What the three programs leave of a row over a card's listed positions: a head's sums, its peak and its mass.
pub(super) fn attended(
    query: &[f32],
    keys: &[u8],
    values: &[u8],
    list: &[u32],
) -> (Vec<f32>, Vec<f32>) {
    let (mut sums, mut marks) = (Vec::new(), Vec::new());
    for query in query.chunks(COLUMNS) {
        let (shares, peak_and_mass) = shares(&dots(query, listed(keys, list)));
        marks.extend(peak_and_mass);
        let mut row = vec![0f32; COLUMNS];
        for (list, shares) in list.chunks(NANO_SUM_RUN).zip(shares.chunks(NANO_SUM_RUN)) {
            let run = run_sum(shares, listed(values, list));
            for (sum, run) in row.iter_mut().zip(run) {
                *sum += run;
            }
        }
        sums.extend(row);
    }
    (sums, marks)
}

/// The definition of `NanoRowsFold` over the cards' sums and marks.
pub(super) fn folded(cards: &[(Vec<f32>, Vec<f32>)]) -> Vec<f32> {
    let mut out = Vec::new();
    for head in 0..HEADS {
        let peaks = cards.iter().map(|(_, marks)| marks[2 * head]);
        let largest = peaks.clone().fold(f32::NEG_INFINITY, f32::max);
        let mut row = vec![0f32; COLUMNS];
        let mut total = 0f32;
        for ((sums, marks), peak) in cards.iter().zip(peaks) {
            let weight = ((peak - largest) * LOG2_E).exp2();
            total = weight.mul_add(marks[2 * head + 1], total);
            for (value, sum) in row.iter_mut().zip(&sums[head * COLUMNS..]) {
                *value = weight.mul_add(*sum, *value);
            }
        }
        out.extend(row.into_iter().map(|value| value * total.recip()));
    }
    out
}

/// The choice is the shared one, a tie to the earlier position.
#[test]
fn a_choice_is_the_shared_selection() {
    let mut noise = Noise(0x5e1ec7);
    for (visible, kinds) in [(1, 4000), (2048, 9), (2049, 4000), (5003, 4000), (7000, 3)] {
        let keys = codes(&mut noise, kinds * NANO_INDEX_COLUMNS);
        let query = wide(&mut noise, INDEX_WORDS);
        let weights = wide(&mut noise, NANO_INDEX_HEADS);
        let key = |at: usize| &keys[at * 7919 % kinds * NANO_INDEX_COLUMNS..][..NANO_INDEX_COLUMNS];
        let scores = (0..visible)
            .map(|at| score(&query, &weights, key(at)))
            .collect::<Vec<_>>();
        let mut cards = [Vec::new(), Vec::new()];
        for (at, &score) in scores.iter().enumerate() {
            cards[at / 16 % 2].push(score);
        }
        let shared = selected_positions(&cards.each_ref().map(Vec::as_slice), visible).unwrap();
        let lists = selected_rows(&shared, visible, 2).unwrap();
        assert_eq!(
            choice(&scores)[..],
            lists[..],
            "{visible} positions of {kinds} keys"
        );
    }
    assert!(score(&[f32::NAN; INDEX_WORDS], &[1.; 4], &[8; 128]).is_nan());
    assert!(score(&[1.; INDEX_WORDS], &[-1.; 4], &[8; 128]) < 0.);
}

/// A query in E4M3 at its own power of two scores as the FP32 one within the rounding of its codes, whatever its size.
#[test]
fn a_coded_query_scores_as_its_numbers() {
    let mut noise = Noise(0xe4a3);
    let key = codes(&mut noise, NANO_INDEX_COLUMNS);
    for size in [1e-30, 1e-6, 1., 3e4] {
        let query = noise.row(INDEX_WORDS, size);
        let weights = noise.row(NANO_INDEX_HEADS, 1.);
        let (codes, factors) = sought(&query, &weights);
        let (coded, bound) = matched(&codes, &factors, &key);
        let exact = f64::from(score(&query, &weights, &key));
        // a code is at most a sixteenth off, or half its smallest step
        let far = query
            .chunks(NANO_INDEX_COLUMNS)
            .zip(&weights)
            .map(|(head, weight)| {
                let peak = head.iter().fold(0f32, |a, q| a.max(q.abs()));
                let of = |(&q, &k): (&f32, &u8)| {
                    f64::from((q.abs() / 16.).max(peak * 2f32.powi(-17)) * e4m3_value(k).abs())
                };
                head.iter().zip(&key).map(of).sum::<f64>() * f64::from(INDEX_SCALE * weight.abs())
            });
        let far = far.sum::<f64>() + bound;
        assert!((coded - exact).abs() <= far, "{size}: {coded} for {exact}");
        assert!(far < 1e30 * f64::from(size));
    }
    let (codes, factors) = sought(&[0.; INDEX_WORDS], &[1.; 4]);
    assert!(codes.iter().all(|&code| code == 0) && factors.iter().all(|f| f.is_finite()));
    let mut ill = vec![1.; INDEX_WORDS];
    ill[NANO_INDEX_COLUMNS] = f32::INFINITY;
    let factors = sought(&ill, &[1.; 4]).1;
    assert!(factors[0].is_finite() && factors[1].is_nan() && factors[2].is_finite());
}

/// The rows the host norms, turns and folds for a step have the bits of the programs that do it for a block.
#[test]
fn the_hosts_rows_follow_the_definitions() {
    let mut noise = Noise(0x4057);
    let [gain, bias] = [(); 2].map(|()| wide(&mut noise, STREAM_WORDS));
    let norm = QueryNorm::checked(gain.clone(), bias.clone()).unwrap();
    for size in [1e-20, 1e-4, 1., 300.] {
        let x = wide(&mut noise, STREAM_WORDS);
        let x = x.iter().map(|x| (x + 0.25) * size).collect::<Vec<_>>();
        let mut row = vec![f32::NAN; STREAM_WORDS];
        norm.normed(&x, &mut row).unwrap();
        assert!(same(&row, &normed(&x, &gain, &bias)), "a row of {size}");
    }
    let mut row = vec![0.; STREAM_WORDS];
    assert!(norm.normed(&gain[1..], &mut row).is_none());
    assert!(norm.normed(&[f32::NAN; STREAM_WORDS], &mut row).is_none());
    assert!(QueryNorm::checked(gain[1..].to_vec(), bias.clone()).is_err());
    assert!(QueryNorm::checked(gain, vec![f32::INFINITY; STREAM_WORDS]).is_err());
    for (heads, words) in [(HEADS, QUERY_WORDS), (NANO_INDEX_HEADS, INDEX_WORDS)] {
        let x = noise.row(words, 1.);
        let mut row = vec![f32::NAN; words];
        turned_row(&x, heads, &mut row).unwrap();
        assert!(same(&row, &turned(&x, heads)));
        assert!(turned_row(&x[1..], heads, &mut row[1..]).is_none());
        assert!(turned_row(&x, heads, &mut row[1..]).is_none());
    }
    let room = 700;
    let planes = [(); 2].map(|()| codes(&mut noise, room * COLUMNS));
    for counts in [[1, 0], [0, 40], [129, 700], [700, 33]] {
        let query = wide(&mut noise, QUERY_WORDS);
        // peaks far apart leave a card without weight
        let query = query.iter().enumerate().map(|(i, q)| {
            q * if (i / COLUMNS).is_multiple_of(5) {
                400.
            } else {
                1.
            }
        });
        let query = query.collect::<Vec<_>>();
        let lists = counts.map(|count| (0..count).collect::<Vec<u32>>());
        let whole = lists
            .each_ref()
            .map(|list| attended(&query, &planes[0], &planes[1], list));
        let want = folded(&whole);
        let left = |of: &[(Vec<f32>, Vec<f32>); 2], row: &mut [f32]| {
            let parts = of
                .each_ref()
                .map(|(sums, marks)| Attended::of(marks, sums).unwrap());
            fold_row(&parts, row)
        };
        let mut row = vec![f32::NAN; QUERY_WORDS];
        left(&whole, &mut row).unwrap();
        assert!(same(&row, &want), "the rows of {counts:?}");
        // a word that is no number, wherever it lies, and a row no card has a position of
        for (marks, word, value) in [
            (true, 0, f32::NAN),
            (true, 1, f32::NAN),
            (false, 7, f32::INFINITY),
            (false, QUERY_WORDS - 1, f32::NAN),
        ] {
            let card = usize::from(counts[0] == 0);
            let mut bad = whole.clone();
            let (sums, own) = &mut bad[card];
            (if marks { own } else { sums })[word] = value;
            assert!(left(&bad, &mut row).is_none(), "{word}: {value}");
        }
    }
    let none = [f32::NEG_INFINITY, 0.].repeat(HEADS);
    let sums = [0.; QUERY_WORDS];
    let whole = Attended::of(&none, &sums).unwrap();
    let mut row = vec![0.; QUERY_WORDS];
    assert!(fold_row(&[whole, whole], &mut row).is_none() && fold_row(&[], &mut row).is_none());
    assert!(Attended::of(&none, &[]).is_none() && Attended::of(&none, &sums[1..]).is_none());
    assert!(
        Attended::of(&none, &sums.repeat(2)).is_none() && Attended::of(&none[1..], &sums).is_none()
    );
}

/// The lists, the counts, what the index is asked with and the scores of the longest seat's row share the activations
/// with nothing, and what a choice answers fits where an attention's results do.
#[test]
fn the_planes_of_a_led_attention_do_not_touch() {
    let [lists, counts] = LedPlanes::lists(0);
    let [visible, weights, sought] = LedPlanes::asked(0);
    assert_eq!(lists, BLOCK_ROWS * NANO_CHOSEN_POSITIONS * HEADS);
    assert_eq!(LedPlanes::lists(BLOCK_ROWS)[0], counts);
    assert_eq!(LedPlanes::lists(BLOCK_ROWS)[1], visible);
    assert_eq!(
        LedPlanes::asked(BLOCK_ROWS)[..2],
        [weights, weights + BLOCK_ROWS * NANO_INDEX_HEADS]
    );
    assert_eq!(weights + BLOCK_ROWS * NANO_INDEX_HEADS, sought);
    assert_eq!(
        LedPlanes::chosen_at_once(NANO_CHOSEN_POSITIONS + 1),
        BLOCK_ROWS
    );
    assert!(LedPlanes::chosen_at_once(WINDOW) >= 1);
    for rows in [1, 2, 16, 17, BLOCK_ROWS] {
        assert!(listed_at(rows) >= rows && listed_at(rows).is_multiple_of(16));
    }
    assert_eq!(
        [
            1,
            NANO_SUM_RUN,
            NANO_SUM_RUN + 1,
            5 * NANO_SUM_RUN,
            NANO_CHOSEN_POSITIONS
        ]
        .map(ListedAttention::parts),
        [1, 1, 2, 8, NANO_CHOSEN_POSITIONS / NANO_SUM_RUN]
    );
}

/// Room for the scores is taken once, by the window a seat is served with. No pass of it may ask for more, wherever it
/// starts: a pass is any run of rows up to a block, and what it scores is told by the positions its last row sees.
#[test]
fn no_start_of_a_pass_outgrows_the_scores() {
    let listed = Listed {
        lists: 0,
        stride: LIST_BYTES,
        counts: 0,
    };
    let sought = Sought::Codes {
        codes: 0,
        factors: 0,
    };
    let odd = [NANO_CHOSEN_POSITIONS + 1, 49_152, 100_000, WINDOW - 1];
    for window in (12..=20).map(|log| 1 << log).chain(odd) {
        let stride = index_room(window);
        let most = chosen_at_once(stride);
        assert!(most >= NANO_MATCHED_ROWS && most * scored_words(stride) * 4 <= SCORE_BYTES);
        for width in [1024, 2048, UNIT_ROWS] {
            // the longest choice of such a pass, and the shorter one behind it
            for rows in [width.min(most), (width - 1) % most + 1, 1] {
                let choice = Choice {
                    index: 0,
                    entries: 0,
                    seen: SeatsSeen::OneSeat,
                    sought,
                    scores: 0,
                    stride,
                    visible: 0,
                    lists: [listed; 2],
                    parts: PAIR_PARTS,
                    fault: 0,
                    rows,
                };
                let bands = rows.div_ceil(NANO_MATCHED_ROWS);
                for seen in 1..=window {
                    let groups = sought.groups(rows, seen);
                    let runs = groups / bands;
                    assert!(groups == runs * bands && runs * SCORED_POSITIONS >= seen);
                    assert!(runs * SCORED_POSITIONS <= stride, "{window} {rows} {seen}");
                    if seen % SCORED_POSITIONS <= 1 {
                        let (scores, _) = choice.packets(seen).unwrap();
                        assert_eq!([scores.len(), scores[0].workgroups as usize], [1, groups]);
                    }
                }
                assert!(choice.packets(stride + 1).is_err());
            }
        }
    }
    // the exact chain sizes its choice by the pass itself
    for seen in NANO_CHOSEN_POSITIONS + 1..=WINDOW {
        assert!((1..=BLOCK_ROWS).contains(&LedPlanes::chosen_at_once(seen)));
    }
}
