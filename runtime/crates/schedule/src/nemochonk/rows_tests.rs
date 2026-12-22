// =============================================================================
// File: rows_tests.rs
// Description: Differential Nano prompt blocks against one-row steps of a small stateful target.
// Example: cargo test -p tenta-schedule --lib nemochonk::rows
// =============================================================================

//! The one-row oracle is `target_hidden` with `expert_route` and
//! `routed_output`. Both roads share one toy seat with the real stream width,
//! layer order, 512 experts and latent width. Its recurrence, convolution
//! lags, FP8 rows and top-k threshold keep the real dependencies at reduced
//! sizes. All arithmetic is binary32 in a fixed order, so a wrong dependency
//! or a wrong reduction order changes bits.

use super::super::{routed_output, target_hidden};
use super::*;
use std::collections::BTreeMap;
use tenta_numerics::nano_cache::{read_target, target_row};

const FIXTURE_HEADS: usize = 2;
const KEY: usize = 8;
const VALUE: usize = 4;
const LANES: usize = FIXTURE_HEADS * (4 * KEY + 3 * VALUE);
const RATES: usize = 4 * FIXTURE_HEADS;
const GATED: usize = FIXTURE_HEADS * VALUE;
const QUERY: usize = 256;
const CACHED: usize = 640;
const TOP: usize = 5;
const PROMPT: usize = 11;
const DECODED: usize = 2;

/// Deliberate defects. Each must change bits, or the comparison is blind.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    /// A sparse row reads the rows stored behind it in the same block.
    Future,
    /// The block's first row decides that nobody needs a selection.
    Threshold,
    /// Convolution lags come from the saved history alone.
    History,
    /// Delta corrections of the block run from its last row.
    Reversed,
    /// Expert outputs are summed by ascending expert.
    ExpertOrder,
    /// A headless block leaves the last recurrence untouched.
    Headless,
}

fn coefficient(seed: usize, out: usize, column: usize) -> f32 {
    let mut x = ((seed as u64) << 42) ^ ((out as u64) << 21) ^ column as u64;
    x = (x ^ 0x9e37_79b9_7f4a_7c15).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 40) as f32 / (1u32 << 23) as f32 - 1.
}

/// A sampled matrix. Each weight is read once for all rows and each row keeps
/// its own accumulator, in the same column order at every row count.
fn product(seed: usize, outputs: usize, width: usize, x: &[f32]) -> Vec<f32> {
    let rows = x.len() / width;
    let samples = width.min(4);
    let mut y = vec![0.; rows * outputs];
    let mut sums = vec![0f32; rows];
    for out in 0..outputs {
        sums.fill(0.);
        for sample in 0..samples {
            let column = (31 * out + sample * (width / samples)) % width;
            let weight = coefficient(seed, out, column);
            for (sum, row) in sums.iter_mut().zip(x.chunks_exact(width)) {
                *sum = row[column].mul_add(weight, *sum);
            }
        }
        for (row, sum) in y.chunks_exact_mut(outputs).zip(&sums) {
            row[out] = *sum;
        }
    }
    y
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0., |sum, (x, y)| x.mul_add(*y, sum))
}

fn gains() -> BTreeMap<(usize, &'static str), Vec<f32>> {
    let mut table = BTreeMap::new();
    for id in 0..=LAYERS {
        let mut add = |key: &'static str, n: usize, base: f32, spread: f32| {
            let salt = key
                .bytes()
                .fold(id, |sum, b| (131 * sum + usize::from(b)) % 1_048_573);
            let row = (0..n).map(|i| base + spread * coefficient(salt, i, n));
            table.insert((id, key), row.collect::<Vec<_>>());
        };
        if id == LAYERS {
            add("hc_head_read.weight", 3, 0.4, 0.3);
            add("output_norm.weight", STREAM_WIDTH, 1., 0.5);
            continue;
        }
        for key in [
            "hc_attn_read.weight",
            "hc_ffn_read.weight",
            "hc_moe_read.weight",
            "hc_attn_write.weight",
            "hc_ffn_write.weight",
        ] {
            add(key, 3, 0.4, 0.3);
        }
        for key in ["hc_attn_mix.weight", "hc_ffn_mix.weight"] {
            add(key, 9, 0.2, 0.5);
        }
        for key in [
            "attn_norm.weight",
            "ffn_norm.weight",
            "ffn_pre_exp_norm.weight",
        ] {
            add(key, STREAM_WIDTH, 1., 0.5);
        }
        add("exp_probs_b.bias", EXPERTS, 0., 0.05);
        add("ffn_routed_norm.weight", LATENT, 1., 0.5);
    }
    table
}

#[derive(Clone)]
struct Seat {
    matrix: Vec<f32>,
    /// Newest row first, as the resident convolution keeps it.
    history: Vec<f32>,
    cache: Vec<Vec<[f32; CACHED]>>,
    position: usize,
}

impl Seat {
    fn new() -> Self {
        Self {
            matrix: vec![0.; LAYERS * FIXTURE_HEADS * VALUE * KEY],
            history: vec![0.; LAYERS * 3 * LANES],
            cache: vec![Vec::new(); LAYERS],
            position: 0,
        }
    }

    fn bits(&self) -> Vec<u32> {
        let cache = self.cache.iter().flatten().flatten();
        let state = self.matrix.iter().chain(&self.history).chain(cache);
        state.map(|x| x.to_bits()).collect()
    }

    fn recurrent(&mut self, id: usize, x: &[f32], wanted: Range<usize>, fault: Fault) -> Vec<f32> {
        let rows = x.len() / STREAM_WIDTH;
        if fault == Fault::Headless && id + 1 == LAYERS {
            return vec![0.; wanted.len() * STREAM_WIDTH];
        }
        let input = product(10 * id, LANES + RATES + GATED, STREAM_WIDTH, x);
        let input = input
            .as_chunks::<{ LANES + RATES + GATED }>()
            .0
            .iter()
            .collect::<Vec<_>>();
        let history = &mut self.history[3 * LANES * id..][..3 * LANES];
        let mut mixed = Vec::new();
        for t in 0..rows {
            let mut row = (0..LANES)
                .map(|lane| {
                    let z = (0..4).fold(0f32, |sum, lag| {
                        let inside = lag <= t && (lag == 0 || fault != Fault::History);
                        let value = if inside {
                            input[t - lag][lane]
                        } else {
                            history[(lag - 1).saturating_sub(t) * LANES + lane]
                        };
                        value.mul_add(coefficient(10 * id + 1, lane, lag), sum)
                    });
                    z / (1. + (-z).exp())
                })
                .collect::<Vec<_>>();
            for unit in row[..4 * FIXTURE_HEADS * KEY].as_chunks_mut::<KEY>().0 {
                let scale = (dot(unit, unit) + 1e-6).sqrt();
                unit.iter_mut().for_each(|v| *v /= scale);
            }
            mixed.push(row);
        }
        let saved = history.to_vec();
        for (lag, row) in history.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
            row.copy_from_slice(match (rows - 1).checked_sub(lag) {
                Some(t) => &input[t][..LANES],
                None => &saved[(lag - rows) * LANES..][..LANES],
            });
        }
        let matrix =
            &mut self.matrix[FIXTURE_HEADS * VALUE * KEY * id..][..FIXTURE_HEADS * VALUE * KEY];
        let mut answers = vec![0.; rows * GATED];
        let mut order = (0..rows).collect::<Vec<_>>();
        if fault == Fault::Reversed {
            order.reverse();
        }
        for t in order {
            let (rates, gate) = input[t][LANES..].split_at(RATES);
            for (cell, state) in matrix.as_chunks_mut::<KEY>().0.iter_mut().enumerate() {
                let (h, v) = (cell / VALUE, cell % VALUE);
                let decay = (-0.1 * rates[h].abs()).exp();
                state.iter_mut().for_each(|s| *s *= decay);
                for step in 0..3 {
                    let key = &mixed[t][KEY * (FIXTURE_HEADS * (step + 1) + h)..][..KEY];
                    let value =
                        mixed[t][4 * FIXTURE_HEADS * KEY + VALUE * (FIXTURE_HEADS * step + h) + v];
                    let beta = (1. + (-rates[FIXTURE_HEADS * (step + 1) + h]).exp()).recip();
                    let error = (value - dot(state, key)) * beta;
                    for (s, k) in state.iter_mut().zip(key) {
                        *s = k.mul_add(error, *s);
                    }
                }
                let answer = dot(state, &mixed[t][KEY * h..][..KEY]);
                answers[t * GATED + cell] = answer * gate[cell];
            }
        }
        let answers = &answers[GATED * wanted.start..GATED * wanted.end];
        product(10 * id + 2, STREAM_WIDTH, GATED, answers)
    }

    fn sparse(&mut self, id: usize, x: &[f32], wanted: Range<usize>, fault: Fault) -> Vec<f32> {
        const INPUT: usize = QUERY + CACHED + 128;
        let input = product(10 * id, INPUT, STREAM_WIDTH, x);
        let input = input.as_chunks::<INPUT>().0.iter().collect::<Vec<_>>();
        let cache = &mut self.cache[id];
        assert_eq!(cache.len(), self.position);
        for row in &input {
            let row = row[QUERY..][..CACHED].try_into().unwrap();
            cache.push(read_target(&target_row(row).unwrap()).unwrap());
        }
        let mut answers = Vec::new();
        for t in wanted {
            let visible = match fault {
                Fault::Future => cache.len(),
                _ => self.position + t + 1,
            };
            let decisive = match fault {
                Fault::Threshold => self.position + 1,
                _ => visible,
            };
            let mut chosen = (0..visible).collect::<Vec<_>>();
            if decisive > TOP {
                let query = &input[t][QUERY + CACHED..];
                let scores = cache[..visible]
                    .iter()
                    .map(|row| dot(query, &row[512..]))
                    .collect::<Vec<_>>();
                chosen.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]).then(i.cmp(&j)));
                chosen.truncate(TOP);
                chosen.sort_unstable();
            }
            let weights = chosen
                .iter()
                .map(|&p| (dot(&input[t][..QUERY], &cache[p][..QUERY]) / 16.).exp())
                .collect::<Vec<_>>();
            let mass = weights.iter().sum::<f32>();
            answers.extend((0..QUERY).map(|lane| {
                chosen
                    .iter()
                    .zip(&weights)
                    .fold(0f32, |sum, (&p, w)| cache[p][QUERY + lane].mul_add(*w, sum))
                    / mass
            }));
        }
        product(10 * id + 2, STREAM_WIDTH, QUERY, &answers)
    }

    fn attend(
        &mut self,
        id: usize,
        sparse: bool,
        x: &[f32],
        wanted: Range<usize>,
        fault: Fault,
    ) -> Vec<f32> {
        if sparse {
            self.sparse(id, x, wanted, fault)
        } else {
            self.recurrent(id, x, wanted, fault)
        }
    }
}

fn dense(id: usize, x: &[f32]) -> Vec<f32> {
    let mut mid = product(10 * id + 3, 16, STREAM_WIDTH, x);
    mid.iter_mut().for_each(|v| *v *= v.max(0.));
    product(10 * id + 4, STREAM_WIDTH, 16, &mid)
}

fn expert(id: usize, expert: usize, latents: &[f32]) -> Vec<f32> {
    let seed = 1000 * (id + 1) + expert;
    let mut mid = product(seed, 4, LATENT, latents);
    mid.iter_mut().for_each(|v| *v *= v.max(0.));
    product(seed + 600, LATENT, 4, &mid)
}

type Table = BTreeMap<(usize, &'static str), Vec<f32>>;

fn embed(positions: Range<usize>) -> Vec<f32> {
    positions
        .flat_map(|p| (0..STREAM_WIDTH).map(move |i| coefficient(77, p, i)))
        .collect()
}

/// One complete step of the committed one-row schedule.
fn step(table: &Table, seat: &mut Seat) -> Vec<f32> {
    let hidden = target_hidden(
        &embed(seat.position..seat.position + 1),
        |id, key| {
            let row = table.get(&(id.unwrap_or(LAYERS), key));
            row.map(Vec::as_slice).ok_or("vector")
        },
        |id, sparse, x| Ok(seat.attend(id, sparse, x, 0..1, Fault::None)),
        |id, x, shortcut| {
            let shared = dense(id, x);
            let Some(route) = shortcut else {
                return Ok(shared);
            };
            let scores = product(10 * id + 5, EXPERTS, STREAM_WIDTH, route);
            let latent = product(10 * id + 6, LATENT, STREAM_WIDTH, route);
            let (order, weights) =
                expert_route(&scores, &table[&(id, "exp_probs_b.bias")]).unwrap();
            let rows = order.map(|e| expert(id, e, &latent));
            let out = routed_output(
                &weights,
                &rows.each_ref().map(Vec::as_slice),
                &table[&(id, "ffn_routed_norm.weight")],
                &shared,
                |x| Ok(product(10 * id + 7, STREAM_WIDTH, LATENT, x)),
                || "routed",
            )?;
            Ok(out.to_vec())
        },
        || "invalid",
    )
    .unwrap();
    seat.position += 1;
    hidden.to_vec()
}

/// One block of the layer-major schedule. Returns the requested rows.
fn block(
    space: Option<&mut RowSpace>,
    table: &Table,
    seat: &mut Seat,
    rows: usize,
    readout: Range<usize>,
    fault: Fault,
) -> Vec<f32> {
    let input = embed(seat.position..seat.position + rows);
    let vector = |id: Option<usize>, key: &'static str| {
        let row = table.get(&(id.unwrap_or(LAYERS), key));
        row.map(Vec::as_slice).ok_or("vector")
    };
    let attention = |id, sparse, x: &[f32], wanted| Ok(seat.attend(id, sparse, x, wanted, fault));
    let feed_forward = |id, x: &[f32], shortcut: Option<&[f32]>| {
        let shared = dense(id, x);
        let Some(route) = shortcut else {
            return Ok(shared);
        };
        let scores = product(10 * id + 5, EXPERTS, STREAM_WIDTH, route);
        let latents = product(10 * id + 6, LATENT, STREAM_WIDTH, route);
        let bias = &table[&(id, "exp_probs_b.bias")];
        let (mut weights, mut plan) = route_rows(&scores, bias, 3).ok_or("route")?;
        let mut outputs = Vec::new();
        for work in &plan.work {
            let positions = work.first as usize..(work.first + work.count) as usize;
            let inputs = plan.order[positions]
                .iter()
                .flat_map(|&slot| &latents[slot as usize / PICKS * LATENT..][..LATENT])
                .copied()
                .collect::<Vec<_>>();
            outputs.extend(expert(id, work.expert as usize, &inputs));
        }
        if fault == Fault::ExpertOrder {
            for (slots, weights) in plan
                .slot_of
                .as_chunks_mut::<PICKS>()
                .0
                .iter_mut()
                .zip(&mut weights)
            {
                let mut pairs = slots.iter().copied().zip(*weights).collect::<Vec<_>>();
                pairs.sort_by_key(|pair| pair.0);
                for (i, (slot, weight)) in pairs.into_iter().enumerate() {
                    (slots[i], weights[i]) = (slot, weight);
                }
            }
            // Isolate summation order while keeping the permutation valid.
            for (slot, &position) in plan.slot_of.iter().enumerate() {
                plan.order[position as usize] = slot as u32;
            }
        }
        routed_rows(
            &weights,
            &plan,
            &outputs,
            &table[&(id, "ffn_routed_norm.weight")],
            shared,
            |x| Ok(product(10 * id + 7, STREAM_WIDTH, LATENT, x)),
            || "routed",
        )
    };
    let hidden = match space {
        Some(space) => {
            let mut operators = Owned {
                attention,
                feed_forward,
                answer: Vec::new(),
            };
            advance_rows(
                &Scattered,
                space,
                &input,
                readout,
                vector,
                &mut operators,
                || "invalid",
            )
        }
        None => target_rows(
            &input,
            readout,
            vector,
            attention,
            feed_forward,
            || "invalid",
        ),
    }
    .unwrap();
    seat.position += rows;
    hidden
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|x| x.to_bits()).collect()
}

struct Oracle {
    table: Table,
    /// Hidden rows of the prompt, then of the decoded steps.
    hidden: Vec<Vec<u32>>,
    prompt: Vec<u32>,
    decoded: Vec<u32>,
}

impl Oracle {
    fn new() -> Self {
        let table = gains();
        let mut seat = Seat::new();
        let mut hidden = Vec::new();
        for _ in 0..PROMPT {
            hidden.push(bits(&step(&table, &mut seat)));
        }
        let prompt = seat.bits();
        for _ in 0..DECODED {
            hidden.push(bits(&step(&table, &mut seat)));
        }
        Self {
            table,
            hidden,
            prompt,
            decoded: seat.bits(),
        }
    }

    /// Write the prompt from `seated` one-row steps on, then decode. `true`
    /// when every readout, both states and the decoded rows keep their bits.
    fn agrees(
        &self,
        mut space: Option<RowSpace>,
        seated: usize,
        most: usize,
        headless: bool,
        fault: Fault,
    ) -> bool {
        let mut seat = Seat::new();
        for _ in 0..seated {
            step(&self.table, &mut seat);
        }
        let mut same = true;
        for cut in prompt_cuts(seated..PROMPT, most).unwrap() {
            assert_eq!(cut.start, seat.position);
            let rows = cut.len();
            let readout = match (headless, cut.end == PROMPT) {
                (false, _) => 0..rows,
                (true, false) => 0..0,
                (true, true) => rows - 1..rows,
            };
            let hidden = block(
                space.as_mut(),
                &self.table,
                &mut seat,
                rows,
                readout.clone(),
                fault,
            );
            assert_eq!(hidden.len(), readout.len() * STREAM_WIDTH);
            for (row, at) in hidden.as_chunks::<STREAM_WIDTH>().0.iter().zip(readout) {
                same &= bits(row) == self.hidden[cut.start + at];
            }
        }
        same &= seat.bits() == self.prompt;
        for expected in &self.hidden[PROMPT..] {
            same &= &bits(&step(&self.table, &mut seat)) == expected;
        }
        same & (seat.bits() == self.decoded)
    }
}

#[test]
fn every_cut_keeps_the_bits_of_one_row_steps_and_every_defect_shows() {
    use Fault::{ExpertOrder, Future, Headless, History, None, Reversed, Threshold};
    let oracle = Oracle::new();
    // A headless two-part block crosses the selection threshold. Reuse its
    // storage for the short tail, compare both state planes and continue decoding.
    assert!(oracle.agrees(Some(RowSpace::default()), 0, ABREAST + 1, true, None));
    assert!(oracle.agrees(Some(RowSpace::default()), 0, PROMPT, false, None));
    let cases = [
        // One-row blocks, cuts across the lags and across the top-k threshold.
        (0, 1, false, None),
        (0, 2, false, None),
        (0, 3, true, None),
        (0, TOP, true, None),
        (0, 8, false, None),
        (0, PROMPT, false, None),
        (0, PROMPT, true, None),
        // A resumed prefix enters the absolute grid inside a block.
        (2, 4, true, None),
        (0, PROMPT, false, Future),
        (0, PROMPT, false, Threshold),
        (0, PROMPT, false, History),
        (0, PROMPT, false, Reversed),
        (0, PROMPT, false, ExpertOrder),
        (0, 8, true, Headless),
    ];
    std::thread::scope(|scope| {
        let runs = cases.map(|(seated, most, headless, fault)| {
            let oracle = &oracle;
            let run =
                scope.spawn(move || oracle.agrees(Option::None, seated, most, headless, fault));
            (run, (seated, most, headless, fault))
        });
        for (run, case) in runs {
            assert_eq!(run.join().unwrap(), case.3 == None, "{case:?}");
        }
    });
}

#[test]
fn cuts_cover_the_unseen_prompt_once_on_the_absolute_grid() {
    let cuts = |unseen, most| prompt_cuts(unseen, most).unwrap().collect::<Vec<_>>();
    assert_eq!(cuts(0..9, 4), [0..4, 4..8, 8..9]);
    assert_eq!(cuts(3..9, 4), [3..4, 4..8, 8..9]);
    for most in [4, usize::MAX] {
        assert_eq!(cuts(5..7, most), vec![5..7; 1]);
    }
    let end = usize::MAX;
    assert_eq!(cuts(end - 3..end, 2), [end - 3..end - 1, end - 1..end]);
    assert!(prompt_cuts(0..1, 0).is_none());
    assert!(prompt_cuts(4..4, 2).is_none());
}

#[test]
fn a_block_routes_each_row_alone_and_gives_each_rank_one_run_of_positions() {
    let rows = 37;
    let bias = (0..EXPERTS)
        .map(|e| 0.1 * coefficient(1, e, 0))
        .collect::<Vec<_>>();
    // Few distinct leaders, so experts repeat across rows and fill tiles.
    let scores = (0..rows * EXPERTS)
        .map(|i| 3. * coefficient(2, i / EXPERTS % 5, i % EXPERTS) + coefficient(3, i, 1))
        .collect::<Vec<_>>();
    let (weights, plan) = route_rows(&scores, &bias, 4).unwrap();
    assert_eq!((weights.len(), plan.order.len()), (rows, rows * PICKS));
    let mut expert_of = vec![0; plan.order.len()];
    let mut next = 0;
    for work in &plan.work {
        assert_eq!(work.first, next);
        assert!((1..=4).contains(&work.count));
        next += work.count;
        let slots = &plan.order[work.first as usize..next as usize];
        assert!(slots.windows(2).all(|s| s[0] / 10 < s[1] / 10));
        for &slot in slots {
            expert_of[slot as usize] = work.expert as usize;
        }
    }
    assert_eq!(next as usize, plan.order.len());
    assert!(plan.work.len() < plan.order.len());
    for (row, scores) in scores.as_chunks::<EXPERTS>().0.iter().enumerate() {
        let (order, weight) = expert_route(scores, &bias).unwrap();
        assert_eq!(expert_of[row * PICKS..][..PICKS], order);
        assert_eq!(weights[row], weight);
    }
    for (slot, &position) in plan.slot_of.iter().enumerate() {
        assert_eq!(plan.order[position as usize] as usize, slot);
    }
    // Whole-expert rank cuts, as `floor_partition` makes them.
    for ranks in 1..=4 {
        let mut covered = 0;
        for rank in 0..ranks {
            let [a, b] = [rank, rank + 1].map(|r| plan.offsets[r * EXPERTS / ranks] as usize);
            assert_eq!(a, covered);
            covered = b;
            for &slot in &plan.order[a..b] {
                let owner = expert_of[slot as usize];
                assert!((rank * EXPERTS / ranks..(rank + 1) * EXPERTS / ranks).contains(&owner));
            }
        }
        assert_eq!(covered, plan.order.len());
    }
    assert!(route_rows(&[], &bias, 4).is_none());
    assert!(route_rows(&scores[1..], &bias, 4).is_none());
    assert!(route_rows(&scores, &bias, 0).is_none());
    #[cfg(target_pointer_width = "64")]
    assert!(route_rows(&scores, &bias, 1_usize << 32).is_none());
    assert!(route_rows(&[f32::NAN; EXPERTS], &bias, 4).is_none());
}

#[test]
fn malformed_blocks_start_nothing_and_an_error_stops_later_layers() {
    let table = gains();
    let run = |rows: Vec<f32>, readout: Range<usize>, short: Option<usize>, fail: Option<usize>| {
        let mut visits = Vec::new();
        let result = target_rows(
            &rows,
            readout,
            |id, key| Ok(table[&(id.unwrap_or(LAYERS), key)].as_slice()),
            |id, _, _, wanted| {
                visits.push(id);
                if fail == Some(id) {
                    return Err("attention");
                }
                let cut = usize::from(short == Some(id));
                Ok(vec![1.; wanted.len() * STREAM_WIDTH - cut])
            },
            |_, x, _| Ok(vec![1.; x.len()]),
            || "invalid",
        );
        (result.map(|rows| rows.len()), visits)
    };
    for readout in [0..0, 1..2] {
        let result = target_rows(
            &embed(0..2),
            readout,
            |id, key| Ok(table[&(id.unwrap_or(LAYERS), key)].as_slice()),
            |id, _, _, wanted| {
                let mut out = vec![1.; wanted.len() * STREAM_WIDTH];
                if id + 1 == LAYERS && wanted.contains(&0) {
                    out[0] = f32::NAN;
                }
                Ok(out)
            },
            |_, x, _| Ok(vec![1.; x.len()]),
            || "invalid",
        );
        assert_eq!(result, Err("invalid"));
    }
    let two = || embed(0..2);
    #[allow(clippy::reversed_empty_ranges)]
    for (rows, readout) in [
        (Vec::new(), 0..0),
        (embed(0..2)[1..].to_vec(), 0..1),
        (two(), 0..3),
        (two(), 2..1),
    ] {
        assert_eq!(run(rows, readout, None, None), (Err("invalid"), vec![]));
    }
    assert_eq!(
        run(two(), 0..2, None, Some(2)),
        (Err("attention"), vec![0, 1, 2])
    );
    assert_eq!(
        run(two(), 0..2, Some(1), None),
        (Err("invalid"), vec![0, 1])
    );
    let whole = (0..LAYERS).collect::<Vec<_>>();
    assert_eq!(run(two(), 0..0, None, None), (Ok(0), whole.clone()));
    assert_eq!(run(two(), 1..2, None, None), (Ok(STREAM_WIDTH), whole));
}

#[test]
fn a_block_reduction_refuses_wrong_shapes_before_it_expands() {
    let scores = (0..2 * EXPERTS)
        .map(|i| coefficient(4, i, 2))
        .collect::<Vec<_>>();
    let (weights, plan) = route_rows(&scores, &[0.; EXPERTS], 8).unwrap();
    let outputs = vec![1.; 2 * PICKS * LATENT];
    let gain = vec![1.; LATENT];
    let shared = vec![0.; 2 * STREAM_WIDTH];
    for case in 0..3 {
        let (_, mut bad) = route_rows(&scores, &[0.; EXPERTS], 8).unwrap();
        match case {
            0 => bad.slot_of[1] = bad.slot_of[0],
            1 => bad.slot_of[0] = u32::MAX,
            _ => bad.order.swap(0, 1),
        }
        assert_eq!(
            routed_rows(
                &weights,
                &bad,
                &outputs,
                &gain,
                shared.clone(),
                |_| panic!("invalid expert permutation reached expansion"),
                || "invalid",
            ),
            Err("invalid")
        );
    }
    let call = |outputs: &[f32], gain: &[f32], shared: Vec<f32>, expanded: Option<usize>| {
        routed_rows(
            &weights,
            &plan,
            outputs,
            gain,
            shared,
            |x| {
                assert_eq!(x.len(), 2 * LATENT);
                expanded.map(|n| vec![2.; n]).ok_or("device")
            },
            || "invalid",
        )
    };
    let whole = Some(2 * STREAM_WIDTH);
    assert_eq!(
        call(&outputs, &gain, shared.clone(), whole),
        Ok(vec![2.; 2 * STREAM_WIDTH])
    );
    assert_eq!(call(&outputs, &gain, shared.clone(), None), Err("device"));
    let short = &outputs[1..];
    assert_eq!(call(short, &gain, shared.clone(), whole), Err("invalid"));
    assert_eq!(
        call(&outputs, &gain[1..], shared.clone(), whole),
        Err("invalid")
    );
    assert_eq!(
        call(&outputs, &gain, shared[1..].to_vec(), whole),
        Err("invalid")
    );
    assert_eq!(call(&outputs, &gain, shared, Some(1)), Err("invalid"));
    let bad = vec![f32::NAN; 2 * STREAM_WIDTH];
    assert_eq!(call(&outputs, &gain, bad, whole), Err("invalid"));
}

/// Starts a thread for every task, the last task first.
struct Scattered;

impl Crew for Scattered {
    fn each(&self, tasks: usize, work: &(dyn Fn(usize) + Sync)) {
        std::thread::scope(|scope| {
            for task in (0..tasks).rev() {
                scope.spawn(move || work(task));
            }
        });
    }
}

/// Takes every task but the first.
struct Late;

impl Crew for Late {
    fn each(&self, tasks: usize, work: &(dyn Fn(usize) + Sync)) {
        (1..tasks).for_each(work);
    }
}

/// Operators without a state, each row on its own.
fn plain_attention(layer: usize, x: &[f32]) -> Vec<f32> {
    let shift = 0.01 * layer as f32;
    x.iter().map(|v| 0.7 * v + shift).collect()
}

fn plain_forward(y: &[f32], shortcut: Option<&[f32]>) -> Vec<f32> {
    match shortcut {
        Some(shortcut) => y.iter().zip(shortcut).map(|(a, b)| a - 0.4 * b).collect(),
        None => y.iter().map(|v| 1.25 * v).collect(),
    }
}

/// The plain operators over a block. `spoiled` names a word of one layer's attention that is no number.
struct Plain {
    spoiled: Option<(usize, usize)>,
    answer: Vec<f32>,
}

impl RowOperators<&'static str> for Plain {
    fn attention(&mut self, layer: usize, _: bool, x: &[f32]) -> Result<&[f32], &'static str> {
        self.answer = plain_attention(layer, x);
        if let Some((_, word)) = self.spoiled.filter(|&(at, _)| at == layer) {
            self.answer[word] = f32::NAN;
        }
        Ok(&self.answer)
    }
    fn feed_forward(
        &mut self,
        _: usize,
        y: &[f32],
        shortcut: Option<&[f32]>,
    ) -> Result<&[f32], &'static str> {
        self.answer = plain_forward(y, shortcut);
        Ok(&self.answer)
    }
}

/// One space serves blocks of any size in turn. Every row keeps the bits of its one-row step, on one thread and
/// on many, and one word that is no number refuses the block wherever its row lies.
#[test]
fn a_crew_and_a_used_space_keep_the_bits_of_one_row_steps() {
    let table = gains();
    let vector = |id: Option<usize>, key: &'static str| {
        let row = table.get(&(id.unwrap_or(LAYERS), key));
        row.map(Vec::as_slice).ok_or("vector")
    };
    let most = 2 * ABREAST + 1;
    let embeddings = embed(0..most);
    let known = embeddings
        .as_chunks::<STREAM_WIDTH>()
        .0
        .iter()
        .map(|row| {
            let hidden = target_hidden(
                row,
                vector,
                |id, _, x| Ok(plain_attention(id, x)),
                |_, y, shortcut| Ok(plain_forward(y, shortcut)),
                || "invalid",
            );
            bits(&hidden.unwrap())
        })
        .collect::<Vec<_>>();
    let mut space = RowSpace::default();
    for rows in [most, 1, ABREAST - 1, ABREAST, ABREAST + 1, most] {
        let mut run = |scattered: bool, readout: Range<usize>, spoiled| {
            let block = &embeddings[..rows * STREAM_WIDTH];
            let answer = Vec::new();
            let mut plain = Plain { spoiled, answer };
            let (space, plain, invalid) = (&mut space, &mut plain, || "invalid");
            if scattered {
                advance_rows(&Scattered, space, block, readout, vector, plain, invalid)
            } else {
                advance_rows(&Alone, space, block, readout, vector, plain, invalid)
            }
        };
        for scattered in [false, true] {
            let hidden = run(scattered, 0..rows, None).unwrap();
            assert_eq!(bits(&hidden), known[..rows].concat(), "{rows} rows");
            let last = run(scattered, rows - 1..rows, None).unwrap();
            assert_eq!(bits(&last), known[rows - 1], "the last of {rows} rows");
            for (layer, word) in [(0, 0), (LAYERS - 1, rows * STREAM_WIDTH - 1)] {
                let refused = run(scattered, 0..0, Some((layer, word)));
                assert_eq!(refused, Err("invalid"), "{rows} rows, layer {layer}");
            }
        }
    }
    let mut plain = Plain {
        spoiled: None,
        answer: Vec::new(),
    };
    let block = &embeddings[..STREAM_WIDTH];
    let skipped = advance_rows(
        &Late,
        &mut space,
        block,
        0..1,
        vector,
        &mut plain,
        || "invalid",
    );
    assert_eq!(skipped, Err("invalid"));
}

#[test]
fn every_part_is_handed_out_once_or_refused() {
    for parts in [0, 1, 2, 9] {
        let mut words = vec![0; 3 * parts];
        let fill = |part: usize, words: &mut [usize]| {
            words.iter_mut().for_each(|word| *word += part + 1);
            Some(())
        };
        assert!(hand_out(&Alone, words.chunks_mut(3), fill).is_some());
        assert!(hand_out(&Scattered, words.chunks_mut(3), fill).is_some());
        assert!(words.iter().enumerate().all(|(i, &w)| w == 2 * (i / 3 + 1)));
        let refused = hand_out(&Scattered, 0..parts, |_, part| {
            (part + 1 != parts).then_some(())
        });
        assert_eq!(refused.is_none(), parts > 0);
        let skipped = hand_out(&Late, 0..parts, |_, _| Some(()));
        assert_eq!(skipped.is_none(), parts > 0);
    }
}

#[test]
fn row_space_stays_inside_the_largest_block() {
    let mut space = super::RowSpace::default();
    for count in [255, 256, 1, 256] {
        let width = super::STREAM_WIDTH;
        space.prepare(count * width).unwrap();
        assert!(space.streams.capacity() <= 3 * 256 * width);
        assert!(space.read.capacity() <= 256 * width);
        assert!(space.shortcut.capacity() <= 256 * width);
    }
}
