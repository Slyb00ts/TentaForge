// =============================================================================
// File: coarse_rows.rs
// Description: The coarse copy of an output matrix that a drafter picks its candidates by: a sign for every weight and one
//              scale a row, the readout's codes beside it, and the rule that names the candidates. One definition for every
//              backend.
// Example: coarse_rows::lay([262_144, 3_072], decode, &mut copy)?; let best = coarse_rows::candidates(&copy, 3_072, &readout);
// =============================================================================

//! **A drafter's token need not be the best of its whole row**: the target verifies it, so a token missed costs a draft and
//! no text. A head whose block is small spends most of a pass on the whole output matrix. This copy of it holds
//! `width / 8 + 4` bytes a row, and the candidates it names are multiplied whole.
//!
//! **The copy.** [`BAND`] rows lie together: for every 32 columns a word of each row, bit `c` set where the weight of column
//! `c` is negative, then each row's scale, the mean of its weights' magnitudes. A device reads a band with a lane a row.
//!
//! **The readout** is coded in eight bits against its own greatest magnitude ([`codes`]).
//!
//! **The candidates** are the [`KEPT`] best rows of every [`POOL`], the lower one of two that are equal, in ascending order
//! ([`candidates`]). Two of 64 miss a fifth of the tokens that one of 32 misses, 2 of 978 on NemoChonk Nano's own head
//! (`evidence/TF-P02-142/apple-matrix-units-20261223.md`).
//! This list is for a device whose pass answers one readout or a few: it misses the least, and a few readouts read little of
//! the matrix.
//!
//! **A short list** holds fewer of them for a device whose passes answer many readouts: a whole product reads every row it
//! names once a readout, so with the list above thirty-two readouts read as many bytes as the matrix has. Its rows are the
//! [`LISTED`] best of those that lead their [`RANKED`] ([`short_list`]).

/// The rows that lie together.
pub const BAND: usize = 32;
/// The rows that stand against one another for a candidate's place: whole bands.
pub const POOL: usize = 2 * BAND;
/// The candidates of a pool.
pub const KEPT: usize = 2;

/// The rows of which a short list looks at one: whole bands.
pub const RANKED: usize = 4 * BAND;
/// The rows of a short list.
pub const LISTED: usize = 512;

/// How many candidates a copy of `rows` rows names.
#[must_use]
pub const fn count(rows: usize) -> usize {
    rows / POOL * KEPT
}

/// The bytes of the copy of `rows` rows of `width` columns.
#[must_use]
pub const fn bytes(rows: usize, width: usize) -> usize {
    rows.div_ceil(BAND) * band_words(width) * 4
}

const fn band_words(width: usize) -> usize {
    BAND * (width / 32 + 1)
}

/// **Lays the copy of a matrix of `[rows, width]`** into `out`, a band a time over the machine's threads. `decode` writes a row's
/// weights. `None` where the shape is no whole number of pools and words, `out` is of another size, or `decode` has no row.
pub fn lay(
    [rows, width]: [usize; 2],
    decode: impl Fn(usize, &mut [f32]) -> Option<()> + Sync,
    out: &mut [u8],
) -> Option<()> {
    let whole = rows > 0 && rows.is_multiple_of(POOL) && width > 0 && width.is_multiple_of(32);
    if !whole || out.len() != bytes(rows, width) {
        return None;
    }
    let band = band_words(width) * 4;
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let share = (rows / BAND).div_ceil(threads);
    let decode = &decode;
    std::thread::scope(|scope| {
        let runs = out.chunks_mut(share * band).enumerate().map(|(at, own)| {
            scope.spawn(move || {
                let mut values = vec![0.; width];
                own.chunks_exact_mut(band)
                    .enumerate()
                    .try_for_each(|(band, own)| {
                        (0..BAND).try_for_each(|lane| {
                            decode((at * share + band) * BAND + lane, &mut values)?;
                            lay_row(&values, lane, own);
                            Some(())
                        })
                    })
            })
        });
        let runs = runs.collect::<Vec<_>>().into_iter();
        runs.map(|own| own.join().ok().flatten())
            .collect::<Option<()>>()
    })
}

fn lay_row(values: &[f32], lane: usize, band: &mut [u8]) {
    let words = band.as_chunks_mut::<4>().0;
    let mut own = words.iter_mut().skip(lane).step_by(BAND);
    let mut sum = 0_f64;
    for (values, word) in values.as_chunks::<32>().0.iter().zip(own.by_ref()) {
        let signs = values.iter().enumerate();
        let signs = signs.fold(0_u32, |bits, (at, value)| {
            bits | u32::from(*value < 0.) << at
        });
        *word = signs.to_le_bytes();
        sum += values
            .iter()
            .map(|value| f64::from(value.abs()))
            .sum::<f64>();
    }
    if let Some(scale) = own.next() {
        *scale = ((sum / values.len() as f64) as f32).to_le_bytes();
    }
}

/// **A readout in eight bits**: every value by its share of 127 of the greatest magnitude, half to even. A readout that holds
/// no number has codes that say nothing; who asks for a token looks at the numbers first.
#[must_use]
pub fn codes(readout: &[f32]) -> Vec<i8> {
    let most = readout.iter().fold(0_f32, |most, own| most.max(own.abs()));
    let back = 127. / most.max(1e-20);
    let codes = readout.iter();
    codes
        .map(|own| (own * back).round_ties_even() as i8)
        .collect()
}

/// The score of every row: its scale by the sum of the readout's codes under its signs.
fn scores(copy: &[u8], width: usize, readout: &[f32]) -> Vec<f32> {
    let codes = codes(readout);
    let word = |band: &[u8], at: usize| {
        let own = band.get(at * 4..).and_then(<[u8]>::first_chunk::<4>);
        own.copied().map_or(0, u32::from_le_bytes)
    };
    let bands = copy.chunks_exact(band_words(width) * 4);
    let scores = bands.flat_map(|band| {
        let score = |lane: usize| {
            let signed = codes.iter().enumerate().map(|(column, code)| {
                let negative = word(band, column / 32 * BAND + lane) >> (column % 32) & 1 == 1;
                i32::from(*code) * if negative { -1 } else { 1 }
            });
            f32::from_bits(word(band, width / 32 * BAND + lane)) * signed.sum::<i32>() as f32
        };
        (0..BAND).map(score).collect::<Vec<_>>()
    });
    scores.collect()
}

/// The `most` best of some rows, of two that are equal the one that stands before, in ascending order.
fn best(mut rows: Vec<(f32, u32)>, most: usize) -> Vec<u32> {
    // a stable order, so of two equal rows the lower one stands before
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut rows = rows.iter().take(most).map(|own| own.1).collect::<Vec<_>>();
    rows.sort_unstable();
    rows
}

/// **The candidates of a readout**: the rows of every pool whose signs and scale answer the most, ascending.
#[must_use]
pub fn candidates(copy: &[u8], width: usize, readout: &[f32]) -> Vec<u32> {
    let scores = scores(copy, width, readout);
    let pools = scores.as_chunks::<POOL>().0.iter();
    let kept = pools.zip((0_u32..).step_by(POOL)).flat_map(|(own, first)| {
        let rows = own.iter().copied().zip(first..).collect();
        best(rows, KEPT)
    });
    kept.collect()
}

/// **The short list of a readout**: of the best row of every [`RANKED`] the [`LISTED`] that answer the most, ascending, the
/// lower one of two that are equal.
#[must_use]
pub fn short_list(copy: &[u8], width: usize, readout: &[f32]) -> Vec<u32> {
    let scores = scores(copy, width, readout);
    let runs = scores.as_chunks::<RANKED>().0.iter();
    let leaders = runs
        .zip((0_u32..).step_by(RANKED))
        .filter_map(|(own, first)| {
            let rows = own.iter().copied().zip(first..);
            rows.reduce(|best, own| {
                if own.0.total_cmp(&best.0).is_gt() {
                    own
                } else {
                    best
                }
            })
        });
    best(leaders.collect(), LISTED)
}

/// **How far a device's [`share`] may lie from this one**, as a part of it.
pub const SHARE_BOUND: f64 = 1e-4;

/// **How sure a head is of its best candidate**: that candidate's part of the softmax over the scores of all of them. A score of
/// negative infinity has no part in it, and candidates without a number have a share without one.
///
/// A device adds up in an order of its own and takes the exponential it has, within [`SHARE_BOUND`]. A share only says how long
/// a draft becomes, never which token a text gets, so its bits have to be the same alone and beside other seats, not on
/// every device.
#[must_use]
pub fn share(scores: &[f32]) -> f64 {
    let top = f64::from(scores.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let parts = scores.iter().map(|own| (f64::from(*own) - top).exp());
    1. / parts.sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 96;
    const ROWS: usize = 4 * BAND;

    /// A row that points along the readout, among rows of noise.
    fn matrix(best: usize) -> (Vec<f32>, Vec<f32>) {
        let mut state = 7_u64;
        let mut draw = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / 8_388_608.) - 1.
        };
        let readout = (0..WIDTH).map(|_| draw()).collect::<Vec<_>>();
        let rows = (0..ROWS * WIDTH).map(|at| {
            let noise = draw();
            if at / WIDTH == best {
                readout[at % WIDTH] + 0.3 * noise
            } else {
                noise
            }
        });
        let rows = rows.collect();
        (rows, readout)
    }

    #[test]
    fn a_row_along_the_readout_is_a_candidate_of_its_pool() {
        for best in [0, 31, 32, 77, ROWS - 1] {
            let (rows, readout) = matrix(best);
            let decode = |row: usize, out: &mut [f32]| {
                out.copy_from_slice(rows.get(row * WIDTH..)?.get(..WIDTH)?);
                Some(())
            };
            let mut copy = vec![0; bytes(ROWS, WIDTH)];
            assert_eq!(lay([ROWS, WIDTH], decode, &mut copy), Some(()));
            let own = candidates(&copy, WIDTH, &readout);
            assert_eq!(own.len(), count(ROWS));
            let pools = own.iter().zip(0..);
            assert!(
                pools
                    .clone()
                    .all(|(&row, at)| row as usize / POOL == at / KEPT)
            );
            assert!(own.is_sorted() && own.contains(&(best as u32)));
        }
    }

    #[test]
    fn of_equal_rows_the_lower_ones_stand() {
        let same = |_: usize, out: &mut [f32]| {
            out.fill(0.5);
            Some(())
        };
        let mut copy = vec![0; bytes(ROWS, WIDTH)];
        assert_eq!(lay([ROWS, WIDTH], same, &mut copy), Some(()));
        assert_eq!(candidates(&copy, WIDTH, &[1.; WIDTH]), [0, 1, 64, 65]);
        assert_eq!(short_list(&copy, WIDTH, &[1.; WIDTH]), [0]);
    }

    #[test]
    fn a_short_list_has_the_best_of_the_rows_that_lead_their_run() {
        const RUNS: usize = LISTED + 88;
        let rows = RUNS * RANKED;
        // Every row points along the readout, and by its scale the runs stand in an order of their own. At the list's
        // end stand 91 equal ones for its last three places.
        let place = |run: usize| (run * 7 % RUNS).max(RUNS - LISTED + 2);
        let decode = |row: usize, out: &mut [f32]| {
            let lead = row % RANKED == (row / RANKED * 5) % RANKED;
            out.fill(1. + place(row / RANKED) as f32 * if lead { 1. } else { 0.5 });
            Some(())
        };
        let mut copy = vec![0; bytes(rows, 32)];
        assert_eq!(lay([rows, 32], decode, &mut copy), Some(()));
        let own = short_list(&copy, 32, &[1.; 32]);
        assert_eq!(own.len(), LISTED);
        assert!(own.is_sorted());
        let mut runs = (0..RUNS).collect::<Vec<_>>();
        runs.sort_by_key(|run| (RUNS - place(*run), *run));
        let mut wanted = runs[..LISTED]
            .iter()
            .map(|run| (run * RANKED + run * 5 % RANKED) as u32)
            .collect::<Vec<_>>();
        wanted.sort_unstable();
        assert_eq!(own, wanted);
    }

    #[test]
    fn a_shape_of_no_whole_bands_or_a_row_that_is_not_there_is_no_copy() {
        let some = |_: usize, _: &mut [f32]| Some(());
        let mut copy = vec![0; bytes(ROWS, WIDTH)];
        assert_eq!(lay([ROWS - 1, WIDTH], some, &mut copy), None);
        assert_eq!(lay([ROWS, WIDTH - 1], some, &mut copy), None);
        assert_eq!(lay([ROWS, WIDTH], some, &mut copy[4..]), None);
        let none = |row: usize, _: &mut [f32]| (row != 40).then_some(());
        assert_eq!(lay([ROWS, WIDTH], none, &mut copy), None);
    }

    #[test]
    fn codes_are_shares_of_the_greatest() {
        assert_eq!(codes(&[2., -1., 0.5, 0.]), [127, -64, 32, 0]);
        assert_eq!(codes(&[0.; 3]), [0; 3]);
    }

    /// Two candidates that score alike share evenly, one far ahead has all of it, one that is none takes no part, and a row
    /// without a number has no share.
    ///
    /// **Mutation:** count a score of negative infinity as a candidate: the pair has a third each.
    #[test]
    fn a_share_is_the_best_candidates_part() {
        assert_eq!(share(&[3., 3.]), 0.5);
        assert_eq!(share(&[3., f32::NEG_INFINITY, 3.]), 0.5);
        assert!(share(&[90., 1., -4.]) > 0.999_999);
        assert!((share(&[2_f32.ln(), 0.]) - 2. / 3.).abs() < 1e-6);
        assert!(share(&[1., f32::NAN]).is_nan());
        assert!(share(&[f32::NEG_INFINITY; 2]).is_nan());
    }
}
